// Standalone synthetic check: no model, engine library, or large allocations.
// nvcc -std=c++17 -arch=sm_86 -I tmp/strata-v234-lanes-src/engine/src/kernels/cuda
//      native/strata_lanes/test_direct_rows.cu -o tmp/test_direct_rows.exe
// The included header is the production helper used by verify_kernels.cu.
#include "mapped_expert_rows.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
void ck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool okay, const char* message) {
    if (!okay) throw std::runtime_error(message);
}
template <typename T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { ck(cudaMalloc(&p, count * sizeof(T))); }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
template <typename T> struct Mapped {
    T* h = nullptr;
    T* d = nullptr;
    explicit Mapped(size_t count) {
        ck(cudaHostAlloc(&h, count * sizeof(T), cudaHostAllocMapped));
        ck(cudaHostGetDevicePointer(&d, h, 0));
    }
    ~Mapped() { if (h) cudaFreeHost(h); }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
};
struct Stream {
    cudaStream_t s = nullptr;
    Stream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { if (s) cudaStreamDestroy(s); }
};
void publish(unsigned* address, unsigned value) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *reinterpret_cast<volatile unsigned*>(address) = value;
}
bool wait_ring(const unsigned* address, unsigned value) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (*reinterpret_cast<const volatile unsigned*>(address) < value) {
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}
bool stream_ready(cudaStream_t stream, int milliseconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(milliseconds);
    do {
        const auto status = cudaStreamQuery(stream);
        if (status == cudaSuccess) return true;
        if (status != cudaErrorNotReady) ck(status);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < end);
    return false;
}
void submit(cudaStream_t stream) {
    // WDDM may batch a launch until a CUDA query. This is nonblocking and does
    // not make host publication checks depend on device synchronization.
    const auto status = cudaStreamQuery(stream);
    if (status != cudaErrorNotReady) ck(status);
}

constexpr int kGuard = 8, kCanary = 0x31415926, kExperts = 256, kX = 513;
constexpr float kUntouched = -9876.5f;
int pointer_offset(int cap) { return (6 + 3 * cap) & ~1; }
int plan_size(int cap) { return pointer_offset(cap) + 5 * cap + 1; }

// Build an independent, first-occurrence ordered host plan and compare every
// populated entry, including routes 31/32/63, invalid IDs, and allocation guards.
void plan_case(int n, int k, int cap, int mode, bool offsets, unsigned ring) {
    std::vector<int> ids(n), resident(kExperts, -1);
    std::vector<unsigned long long> off(16);
    for (int s = 0; s < 16; ++s) off[s] = (15 - s) * 128ull;
    for (int e = 0; e < kExperts; ++e) {
        if (mode == 0 || mode == 3 || (mode == 1 && (e & 1) == 0)) resident[e] = e % 16;
    }
    for (int r = 0; r < n; ++r) ids[r] = mode == 3 ? r : (r * 17) % 37;
    if (n > 1) ids[n - 1] = 255;
    if (mode != 3 && n > 32) ids[0] = ids[31] = ids[32] = ids[n - 1] = 2;
    if ((mode == 1 || mode == 2) && n > 5) ids[5] = -1;
    if ((mode == 1 || mode == 2) && n > 17) ids[17] = kExperts;
    std::vector<float> x(kX);
    for (int i = 0; i < kX; ++i) x[i] = i * 0.25f + ring;
    std::vector<int> plan(plan_size(cap) + 2 * kGuard, kCanary);
    Device<int> d_ids(n), d_res(kExperts), d_plan(plan.size());
    Device<unsigned long long> d_off(off.size());
    Device<unsigned char> d_base(4096);
    Device<float> d_x(kX);
    Mapped<int> host_ids(n + 2 * kGuard);
    Mapped<float> host_x(kX);
    Mapped<unsigned> seq(1);
    Stream stream;
    std::fill(host_ids.h, host_ids.h + n + 2 * kGuard, kCanary);
    std::fill(host_x.h, host_x.h + kX, kUntouched);
    publish(seq.h, 0);
    ck(cudaMemcpy(d_ids.p, ids.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_res.p, resident.data(), kExperts * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_plan.p, plan.data(), plan.size() * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_off.p, off.data(), off.size() * sizeof(off[0]), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_x.p, x.data(), kX * sizeof(float), cudaMemcpyHostToDevice));
    dispatch_resident_rows(d_ids.p, n, k, d_res.p, kExperts, d_base.p,
                           offsets ? d_off.p : nullptr, 128, d_plan.p + kGuard, cap,
                           stream.s, d_x.p, kX, host_x.d, host_ids.d + kGuard, seq.d, ring);
    ck(cudaGetLastError());
    submit(stream.s);
    require(wait_ring(seq.h, ring), "plan publication timed out");
    // Check host-visible data before any CUDA synchronization: the doorbell
    // must mean that all ids and every activation element have been published.
    bool any_miss = false;
    for (int r = 0; r < n; ++r) {
        require(host_ids.h[kGuard + r] == ids[r], "published route mismatch");
        any_miss |= (unsigned) ids[r] >= kExperts || resident[ids[r]] < 0;
    }
    for (int i = 0; i < kX; ++i) {
        require(host_x.h[i] == (any_miss ? x[i] : kUntouched), "activation publication mismatch");
    }
    ck(cudaStreamSynchronize(stream.s));
    ck(cudaMemcpy(plan.data(), d_plan.p, plan.size() * sizeof(int), cudaMemcpyDeviceToHost));
    const int* p = plan.data() + kGuard;
    const int* starts = p + 4;
    const int* dst = starts + cap + 1;
    const int* tok = dst + cap;
    const int po = pointer_offset(cap);
    std::vector<int> groups;
    int count = 0;
    for (int r = 0; r < n; ++r) {
        const int e = ids[r];
        const bool miss = (unsigned) e >= kExperts || resident[e] < 0;
        require(p[po + 2 * cap + r] == int(miss), "miss flag mismatch");
        if (!miss && std::find(groups.begin(), groups.end(), e) == groups.end()) groups.push_back(e);
    }
    for (size_t group = 0; group < groups.size(); ++group) {
        require(starts[group] == count, "group start mismatch");
        unsigned long long actual = 0;
        std::memcpy(&actual, p + po + group * 2, sizeof(actual));
        const auto slot = resident[groups[group]];
        const auto expected = (unsigned long long) d_base.p + (offsets ? off[slot] : 128ull * slot);
        require(actual == expected, "expert pointer mismatch");
        for (int r = 0; r < n; ++r) if (ids[r] == groups[group]) {
            require(dst[count] == r && tok[count] == r / k, "grouped route mismatch");
            ++count;
        }
    }
    require(p[0] == int(groups.size()) && p[1] == count && p[2] == 0, "plan counts mismatch");
    require(starts[groups.size()] == count && p[po + 4 * cap] == count, "plan terminator mismatch");
    for (int i = 0; i < kGuard; ++i) {
        require(plan[i] == kCanary && plan[plan.size() - 1 - i] == kCanary, "plan guard changed");
        require(host_ids.h[i] == kCanary && host_ids.h[n + kGuard + i] == kCanary, "id guard changed");
    }
}

void collect_case(int mode, int width, unsigned step, bool host_plan, bool unaligned) {
    constexpr int rows = 9, cap = 16;
    const int shift = unaligned ? 1 : 0;
    std::vector<int> plan(plan_size(cap), 0), destinations;
    std::vector<float> initial(rows * width + 8, kUntouched), result(initial.size());
    Device<int> d_plan(plan.size()), d_dst(rows), d_count(1);
    Device<float> parts(initial.size());
    Mapped<float> host(initial.size());
    Mapped<unsigned> done(1);
    Stream stream;
    for (int r = 0; r < rows; ++r) {
        const bool miss = mode == 2 || (mode == 1 && (r & 1));
        plan[pointer_offset(cap) + 2 * cap + r] = miss;
        if (!miss) destinations.push_back(r);
        for (int i = 0; i < width; ++i) host.h[shift + r * width + i] = 1000.f + r * width + i;
    }
    const int count = int(destinations.size());
    ck(cudaMemcpy(d_plan.p, plan.data(), plan.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (count) ck(cudaMemcpy(d_dst.p, destinations.data(), count * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_count.p, &count, sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(parts.p, initial.data(), initial.size() * sizeof(float), cudaMemcpyHostToDevice));
    publish(done.h, 0);
    if (host_plan) {
        collect_host_plan(parts.p + shift, host.d + shift, d_dst.p, d_count.p, rows, width, stream.s);
    } else {
        collect_mapped_rows(d_plan.p, cap, done.d, step, parts.p + shift, host.d + shift,
                            rows, width, stream.s);
    }
    ck(cudaGetLastError());
    const bool must_wait = !host_plan && (mode != 0 || step == 1);
    const bool ready = stream_ready(stream.s, must_wait ? 25 : 2000);
    // Always release the kernel, including when the wait assertion fails.
    publish(done.h, step);
    ck(cudaStreamSynchronize(stream.s));
    require(ready != must_wait, "collector completion violated the host fence");
    ck(cudaMemcpy(result.data(), parts.p, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) for (int i = 0; i < width; ++i) {
        const int at = shift + r * width + i;
        const bool miss = plan[pointer_offset(cap) + 2 * cap + r] != 0;
        require(result[at] == (miss ? host.h[at] : kUntouched), "collector overwrote or missed a row");
    }
    for (size_t i = 0; i < result.size(); ++i) if (i < size_t(shift) || i >= size_t(shift + rows * width)) {
        require(result[i] == kUntouched, "collector guard changed");
    }
}

void ring_case() {
    constexpr int slots = 5, n = 64, cap = 80;
    std::vector<int> ids(slots * n), resident(kExperts, 0), plan(plan_size(cap), 0);
    for (int slot = 0; slot < slots; ++slot) for (int r = 0; r < n; ++r) {
        ids[slot * n + r] = (slot * 37 + r) % kExperts;
    }
    resident[255] = -1;
    ids[(slots - 1) * n + 63] = 255;
    std::vector<float> x(kX, 73.25f);
    Device<int> d_ids(ids.size()), d_res(kExperts), d_plan(plan.size());
    Device<float> d_x(kX);
    Device<unsigned char> d_base(128);
    Mapped<int> ring_ids(ids.size());
    Mapped<float> host_x(kX);
    Mapped<unsigned> seq(1);
    Stream stream;
    std::fill(ring_ids.h, ring_ids.h + ids.size(), kCanary);
    std::fill(host_x.h, host_x.h + kX, kUntouched);
    ck(cudaMemcpy(d_ids.p, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_res.p, resident.data(), kExperts * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_x.p, x.data(), kX * sizeof(float), cudaMemcpyHostToDevice));
    publish(seq.h, 0);
    // The host deliberately does not serve early hit-only rings. When the last
    // layer publishes, it must still be able to reconstruct every earlier id list.
    for (int slot = 0; slot < slots; ++slot) {
        dispatch_resident_rows(d_ids.p + slot * n, n, 8, d_res.p, kExperts, d_base.p,
                               nullptr, 0, d_plan.p, cap, stream.s, d_x.p, kX,
                               host_x.d, ring_ids.d + slot * n, seq.d, slot + 1);
    }
    ck(cudaGetLastError());
    submit(stream.s);
    require(wait_ring(seq.h, slots), "id ring publication timed out");
    for (size_t i = 0; i < ids.size(); ++i) require(ring_ids.h[i] == ids[i], "earlier id ring was overwritten");
    for (int i = 0; i < kX; ++i) require(host_x.h[i] == x[i], "last miss activation was not published");
    ck(cudaStreamSynchronize(stream.s));
}
}  // namespace

int main() {
    try {
        ck(cudaSetDeviceFlags(cudaDeviceMapHost));
        cudaDeviceProp device{};
        ck(cudaGetDeviceProperties(&device, 0));
        require(device.canMapHostMemory != 0, "device cannot map host memory");
        unsigned ring = 1;
        int plans = 0, collects = 0;
        for (int n : {1, 10, 32, 33, 64}) for (int mode = 0; mode < 3; ++mode) {
            for (bool offsets : {false, true}) {
                const int k = n == 64 ? 8 : n == 33 ? 3 : n == 32 ? 4 : n == 10 ? 10 : 1;
                plan_case(n, k, offsets ? 80 : n, mode, offsets, ring++);
                ++plans;
            }
        }
        for (bool offsets : {false, true}) {
            plan_case(64, 8, offsets ? 80 : 64, 3, offsets, ring++);
            ++plans;
        }
        for (int mode = 0; mode < 3; ++mode) for (int width : {7, 260}) {
            collect_case(mode, width, 1, false, false); ++collects;
            collect_case(mode, width, 3, false, false); ++collects;
            collect_case(mode, width, 3, true, false); ++collects;
            collect_case(mode, width, 3, true, true); ++collects;
        }
        ring_case();
        std::printf("PASS: %d routing plans, %d row collectors, first-layer fence and delayed id-ring service (%s).\n",
                    plans, collects, device.name);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
