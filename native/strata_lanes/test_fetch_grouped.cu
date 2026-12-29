// Standalone test of the production byte-copy helper; no model or engine link.
// Default/--cpu checks only host indexing and flag parsing, without CUDA calls.
// --gpu additionally checks device and mapped-pinned source copies and graphs.
// nvcc -std=c++17 -arch=sm_86 -I tmp/strata-v234-lanes-src/engine/src/kernels/cuda
//      native/strata_lanes/test_fetch_grouped.cu -o tmp/test_fetch_grouped.exe
#include "fetch_grouped.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace detail = strata::kernels::detail;
namespace {
constexpr int kBlocks = 384, kThreads = 256;
constexpr size_t kGuard = 64;
using Pointer = unsigned long long;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void ck(cudaError_t value) {
    if (value != cudaSuccess) throw std::runtime_error(cudaGetErrorString(value));
}

void cpu_coverage() {
    require(!detail::fetch_grouped_requested(nullptr), "unset flag enabled");
    for (const char* v : {"", "0", "01", "10", "true", " 1", "1 "})
        require(!detail::fetch_grouped_requested(v), "non-1 flag enabled");
    require(detail::fetch_grouped_requested("1"), "flag 1 disabled");
    size_t cases = 0;
    for (int count : {-1, 0, 1, 2, 3, 8, 17, 64, 383, 384, 385, 769})
        for (int blocks : {1, 3, 17, kBlocks})
            for (int threads : {1, 7, kThreads})
                for (long long per : {0LL, 1LL, 17LL, 255LL, 256LL, 257LL, 1025LL}) {
                    std::vector<unsigned char> writes((size_t) std::max(0, count) * per, 0);
                    for (int block = 0; block < blocks; ++block) {
                        const auto p = detail::fetch_group_partition(count, blocks, block);
                        if (count <= 0) {
                            require(p.group_count == 0, "empty count formed a partition");
                            continue;
                        }
                        require(p.group_count > 0 && p.group < p.group_count && p.block_within < p.blocks_for_group,
                                "partition bounds");
                        for (long long group = p.group; group < count; group += p.group_count)
                            for (int lane = 0; lane < threads; ++lane)
                                for (long long off = (long long) p.block_within * threads + lane; off < per;
                                     off += (long long) p.blocks_for_group * threads) {
                                    const size_t index = (size_t) group * per + off;
                                    require(index < writes.size(), "copy index out of bounds");
                                    require(writes[index]++ == 0, "multiple writers for one uint4");
                                }
                    }
                    require(std::all_of(writes.begin(), writes.end(), [](unsigned char n) { return n == 1; }),
                            "unwritten uint4");
                    ++cases;
                }
    // Exercise 64-bit offsets without allocating multi-gigabyte buffers.
    for (int count : {1, 3, 17, 385, 769}) {
        const long long per = (1LL << 33) + 257;
        for (int group = 0; group < count; ++group) {
            const int first_block = group % std::min(count, kBlocks);
            const auto p = detail::fetch_group_partition(count, kBlocks, first_block);
            const long long stride = (long long) p.blocks_for_group * kThreads;
            for (long long off : {0LL, (1LL << 31) - 1, (1LL << 32), per - 1}) {
                const long long residue = off % stride;
                const int block_within = (int) (residue / kThreads), lane = (int) (residue % kThreads);
                const int owner = first_block + block_within * p.group_count;
                const auto q = detail::fetch_group_partition(count, kBlocks, owner);
                require(owner < kBlocks && q.group == first_block && q.block_within == block_within,
                        "large-offset owner outside grid");
                require(((long long) q.block_within * kThreads + lane + (off / stride) * stride) == off,
                        "large-offset truncation");
            }
        }
    }
    std::printf("PASS: CPU coverage %zu partitions; every uint4 has exactly one writer, including n>384 and 64-bit offsets.\n", cases);
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { ck(cudaMalloc((void**) &p, std::max<size_t>(count, 1) * sizeof(T))); }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Mapped {
    unsigned char* host = nullptr;
    unsigned char* device = nullptr;
    explicit Mapped(size_t bytes) {
        ck(cudaHostAlloc((void**) &host, bytes, cudaHostAllocMapped));
        ck(cudaHostGetDevicePointer((void**) &device, host, 0));
    }
    ~Mapped() { if (host) cudaFreeHost(host); }
};
struct Stream {
    cudaStream_t s = nullptr;
    Stream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { if (s) cudaStreamDestroy(s); }
};
struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
};

// Independent unchanged legacy reference from verify_kernels.cu.
__global__ void legacy_fetch(const Pointer* __restrict__ src, const int32_t* __restrict__ n,
                             uint4* __restrict__ dst, long long per, const Pointer* __restrict__ dst2) {
    const long long total = (long long) *n * per;
    long long kd = -1;
    uint4* d = nullptr;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        if (k != kd) {
            kd = k;
            d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) dst2[k] : dst + k * per;
        }
        d[off] = ((const uint4*) src[k])[off];
    }
}

void gpu_case(int capacity, long long per, bool mapped, bool alternate, bool graph_test = false) {
    const size_t blob = (size_t) per * sizeof(uint4);
    const size_t bytes = 2 * kGuard + ((size_t) std::max(capacity, 1) + 1) * blob;
    std::vector<unsigned char> input(bytes);
    for (size_t i = 0; i < bytes; ++i) input[i] = (unsigned char) ((i * 131 + i / 251 + 17) & 255);
    std::unique_ptr<Device<unsigned char>> device_source;
    std::unique_ptr<Mapped> host_source;
    unsigned char* source = nullptr;
    if (mapped) {
        host_source = std::make_unique<Mapped>(bytes);
        std::memcpy(host_source->host, input.data(), bytes);
        source = host_source->device;
    } else {
        device_source = std::make_unique<Device<unsigned char>>(bytes);
        ck(cudaMemcpy(device_source->p, input.data(), bytes, cudaMemcpyHostToDevice));
        source = device_source->p;
    }
    Device<unsigned char> output(bytes), extra(bytes);
    Device<Pointer> src(std::max(capacity, 1)), dst2(std::max(capacity, 1));
    Device<int32_t> n(1);
    std::vector<Pointer> sources(std::max(capacity, 1), 0), targets(std::max(capacity, 1), 0);
    for (int g = 0; g < capacity; ++g) {
        // Reverse source blobs, with duplicate source pointers on every fifth
        // group; destinations remain disjoint as required by the native plan.
        const int source_slot = g % 5 == 0 ? 0 : capacity - 1 - g;
        sources[g] = (Pointer) (source + kGuard + source_slot * blob);
        if (alternate && (g % 3 != 0)) targets[g] = (Pointer) (extra.p + kGuard + (capacity - 1 - g) * blob);
    }
    ck(cudaMemcpy(src.p, sources.data(), sources.size() * sizeof(Pointer), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dst2.p, targets.data(), targets.size() * sizeof(Pointer), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(n.p, &capacity, sizeof(capacity), cudaMemcpyHostToDevice));
    Stream stream;
    auto prepare = [&] {
        ck(cudaMemsetAsync(output.p, 0xcd, bytes, stream.s));
        ck(cudaMemsetAsync(extra.p, 0xa7, bytes, stream.s));
    };
    auto validate = [&](int count) {
        std::vector<unsigned char> want(bytes, 0xcd), want_extra(bytes, 0xa7), got(bytes), got_extra(bytes);
        for (int g = 0; g < count; ++g) {
            const int source_slot = g % 5 == 0 ? 0 : capacity - 1 - g;
            const bool use_extra = alternate && g % 3 != 0;
            auto& destination = use_extra ? want_extra : want;
            const int destination_slot = use_extra ? capacity - 1 - g : g;
            std::memcpy(destination.data() + kGuard + destination_slot * blob,
                        input.data() + kGuard + source_slot * blob, blob);
        }
        ck(cudaStreamSynchronize(stream.s));
        ck(cudaMemcpy(got.data(), output.p, bytes, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(got_extra.data(), extra.p, bytes, cudaMemcpyDeviceToHost));
        require(got == want && got_extra == want_extra, "byte copy or destination guards differ");
    };
    for (bool grouped : {false, true}) {
        prepare();
        if (grouped) detail::fetch_blobs_grouped_kernel<<<kBlocks, kThreads, 0, stream.s>>>(
            src.p, n.p, (uint4*) (output.p + kGuard), per, alternate ? dst2.p : nullptr);
        else legacy_fetch<<<kBlocks, kThreads, 0, stream.s>>>(
            src.p, n.p, (uint4*) (output.p + kGuard), per, alternate ? dst2.p : nullptr);
        ck(cudaGetLastError());
        validate(capacity);
    }
    if (graph_test) {
        Graph graph;
        ck(cudaStreamBeginCapture(stream.s, cudaStreamCaptureModeThreadLocal));
        detail::fetch_blobs_grouped_kernel<<<kBlocks, kThreads, 0, stream.s>>>(
            src.p, n.p, (uint4*) (output.p + kGuard), per, alternate ? dst2.p : nullptr);
        ck(cudaStreamEndCapture(stream.s, &graph.graph));
        ck(cudaGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0));
        for (int count : {capacity, 0, 1, capacity}) {
            prepare();
            ck(cudaMemcpyAsync(n.p, &count, sizeof(count), cudaMemcpyHostToDevice, stream.s));
            ck(cudaGraphLaunch(graph.exec, stream.s));
            validate(count);
        }
    }
    std::vector<unsigned char> unchanged(bytes);
    if (mapped) std::memcpy(unchanged.data(), host_source->host, bytes);
    else ck(cudaMemcpy(unchanged.data(), device_source->p, bytes, cudaMemcpyDeviceToHost));
    require(unchanged == input, "source bytes changed");
}

void gpu_checks() {
    ck(cudaSetDeviceFlags(cudaDeviceMapHost));
    size_t cases = 0;
    for (bool mapped : {false, true})
        for (bool alternate : {false, true})
            for (int count : {0, 1, 2, 3, 8, 17, 64, 383, 384, 385, 769})
                for (long long per : {1LL, 257LL, 1025LL}) {
                    gpu_case(count, per, mapped, alternate, count == 17 && per == 257);
                    ++cases;
                }
    // The actual IQ4_XS gate/up + Q4_K down blob (1,703,936 bytes).
    for (bool mapped : {false, true}) {
        gpu_case(3, 106496, mapped, true, true);
        ++cases;
    }
    std::printf("PASS: CUDA %zu legacy/grouped byte checks, device and mapped pinned sources, alternate targets, guarded gaps, dynamic-count graph replay.\n", cases);
}
}  // namespace

int main(int argc, char** argv) {
    const bool gpu = argc == 2 && std::strcmp(argv[1], "--gpu") == 0;
    if (argc > 2 || (argc == 2 && !gpu && std::strcmp(argv[1], "--cpu") != 0)) {
        std::fprintf(stderr, "usage: test_fetch_grouped [--cpu|--gpu]\n");
        return 1;
    }
    try {
        cpu_coverage();
        if (gpu) gpu_checks();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 2;
    }
}
