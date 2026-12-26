// Standalone, model-free check of the verification KV reuse path.
// Build with nvcc -O3 -std=c++17 (same floating-point flags as the engine).
#include "../../tools/dory_strata/native/attention.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> static T *alloc(size_t count) {
    T *p; check(cudaMalloc(&p, count * sizeof(T))); return p;
}
__device__ unsigned noise(unsigned i) {
    i ^= i >> 16; i *= 0x7feb352du; i ^= i >> 15;
    i *= 0x846ca68bu; return i ^ (i >> 16);
}
__global__ void initialize(signed char *bytes, half *scales, int n, float *query, int qn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) bytes[i] = signed(noise(i) % 255) - 127;
    if (i < n/32) scales[i] = __float2half(.003f + float(noise(i+17) % 100) * .0001f);
    if (i < qn) query[i] = (signed(noise(i+137) % 2001) - 1000) * .002f;
}
static void run(bool reused, int nt, dory::Cache kv, const int *pos, const float *q,
                float *scratch, float *out, cudaStream_t stream) {
    const dim3 grid(dory::max_parts, dory::kv_heads);
    if (reused) {
        switch (nt) {
            case 2: dory::verified_partials<2><<<grid,64,0,stream>>>(kv,pos,q,128,scratch); break;
            case 3: dory::verified_partials<3><<<grid,96,0,stream>>>(kv,pos,q,128,scratch); break;
            case 4: dory::verified_partials<4><<<grid,128,0,stream>>>(kv,pos,q,128,scratch); break;
            case 5: dory::verified_partials<5><<<grid,160,0,stream>>>(kv,pos,q,128,scratch); break;
            default: throw std::runtime_error("Unsupported shared-KV test shape");
        }
    } else dory::partials<<<dim3(grid.x/dory::warps,grid.y,nt),128,0,stream>>>(kv,pos,q,128,scratch);
    dory::combine<<<nt*dory::heads,128,0,stream>>>(scratch,128,out);
    check(cudaGetLastError());
}

int main(int argc, char **argv) {
    try {
        int device = argc > 1 ? std::atoi(argv[1]) : 0;
        check(cudaSetDevice(device));
        cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop, device));
        printf("GPU %s\n",prop.name);
        constexpr int capacity=98304, n=2*8*capacity*128, qn=17*24*128;
        auto bytes=alloc<signed char>(n);
        auto scales=alloc<half>(n/32);
        auto q=alloc<float>(qn);
        auto scratch=alloc<float>(17*24*128*132);
        auto before=alloc<float>(qn), after=alloc<float>(qn);
        auto pos=alloc<int>(1);
        cudaStream_t stream; check(cudaStreamCreate(&stream));
        initialize<<<(n+255)/256,256,0,stream>>>(bytes,scales,n,q,qn);
        dory::Cache kv{reinterpret_cast<char4*>(bytes),scales,capacity};
        std::vector<float> reference(qn), actual(qn);
        int cases=0; float worst=0;
        for(int nt=2;nt<=5;++nt) {
            for(int base: {0,1,7,126,127,128,511,715,2048,8192,32768,capacity-5}) {
                check(cudaMemcpyAsync(pos,&base,sizeof(base),cudaMemcpyHostToDevice,stream));
                run(false,nt,kv,pos,q,scratch,before,stream);
                run(true,nt,kv,pos,q,scratch,after,stream);
                check(cudaMemcpyAsync(reference.data(),before,nt*24*128*sizeof(float),cudaMemcpyDeviceToHost,stream));
                check(cudaMemcpyAsync(actual.data(),after,nt*24*128*sizeof(float),cudaMemcpyDeviceToHost,stream));
                check(cudaStreamSynchronize(stream));
                for(int i=0;i<nt*24*128;++i) {
                    float diff=std::abs(reference[i]-actual[i]); worst=std::max(worst,diff);
                    if(!std::isfinite(actual[i]) || reference[i]!=actual[i]) {
                        printf("FAIL nt=%d pos=%d i=%d reference=%.9g actual=%.9g diff=%.9g\n",nt,base,i,reference[i],actual[i],diff);
                        return 2;
                    }
                }
                ++cases;
            }
        }
        // Exercise actual dispatch at wider windows, including 17 positions
        // which would otherwise enter the FP16 prefill kernel. Append identical
        // KV first so the baseline and public entry point see the same history.
        auto cache=alloc<unsigned char>(std::size_t(capacity)*2176);
        dory::Cache full{reinterpret_cast<char4*>(cache),
            reinterpret_cast<half*>(cache+2*8*capacity*128),capacity};
        check(cudaMemcpyAsync(full.data,bytes,n,cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(full.scales,scales,n/32*sizeof(half),cudaMemcpyDeviceToDevice,stream));
        for(int nt:{6,7,8,9,13,16,17}) for(int base:{0,127,715,8192,capacity-17}) {
            check(cudaMemcpyAsync(pos,&base,sizeof(base),cudaMemcpyHostToDevice,stream));
            dory::append_kv<<<dim3(nt,8,2),128,0,stream>>>(full,pos,q,q);
            run(false,nt,full,pos,q,scratch,before,stream);
            dory::attention(stream,nt,pos,capacity,q,q,q,cache,scratch,after,true);
            check(cudaMemcpyAsync(reference.data(),before,nt*24*128*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(actual.data(),after,nt*24*128*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if(std::memcmp(reference.data(),actual.data(),nt*24*128*sizeof(float)))
                throw std::runtime_error("Wide verification attention mismatch");
            ++cases;
        }
        // Independent speculative tail must match the same causal sequence
        // evaluated in the main cache, without modifying accepted-prefix bytes.
        auto branch=alloc<unsigned char>(std::size_t(17)*2176);
        auto untouched=alloc<unsigned char>(std::size_t(capacity)*2176);
        for(int nt:{2,4,9,17}) for(int base:{0,127,715,capacity-17}) {
            check(cudaMemcpyAsync(untouched,cache,std::size_t(capacity)*2176,cudaMemcpyDeviceToDevice,stream));
            check(cudaMemcpyAsync(pos,&base,sizeof(base),cudaMemcpyHostToDevice,stream));
            dory::attention(stream,nt,pos,capacity,q,q,q,cache,scratch,before,true);
            dory::attention_branch(stream,nt,base,capacity,q,q,q,untouched,branch,17,scratch,after);
            check(cudaMemcpyAsync(reference.data(),before,nt*24*128*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(actual.data(),after,nt*24*128*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if(std::memcmp(reference.data(),actual.data(),nt*24*128*sizeof(float)))
                throw std::runtime_error("Shared-prefix branch attention mismatch");
            dory::attention_commit(stream,base,nt,capacity,untouched,branch,17);
            // A later query checks every committed plane including the scales.
            run(false,nt,dory::cache_view(untouched,capacity),pos,q,scratch,after,stream);
            check(cudaMemcpyAsync(actual.data(),after,nt*24*128*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if(std::memcmp(reference.data(),actual.data(),nt*24*128*sizeof(float)))
                throw std::runtime_error("Branch KV commit mismatch");
            ++cases;
        }
        check(cudaFree(branch)); check(cudaFree(untouched));
        // Capture both paths, then replay with changing device positions as the
        // engine does. This also checks short/long causal boundaries after rollback.
        cudaGraph_t graph; cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        dory::append_kv<<<dim3(17,8,2),128,0,stream>>>(full,pos,q,q);
        run(false,17,full,pos,q,scratch,before,stream);
        dory::attention(stream,17,pos,capacity,q,q,q,cache,scratch,after,true);
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        for(int base: {8192,1,128,capacity-17,715}) {
            check(cudaMemcpyAsync(pos,&base,sizeof(base),cudaMemcpyHostToDevice,stream));
            check(cudaGraphLaunch(exec,stream));
            check(cudaMemcpyAsync(reference.data(),before,qn*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(actual.data(),after,qn*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if(std::memcmp(reference.data(),actual.data(),qn*sizeof(float))) throw std::runtime_error("Graph replay mismatch");
            ++cases;
        }
        printf("PASS %d attention cases, exact outputs, max error %.9g\n",cases,worst);
        check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph));
        if(argc>2 && std::strcmp(argv[2],"--timing")==0) {
            cudaEvent_t start,stop; check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
            constexpr int count=20;
            for(int base: {715,8192,32768}) for(int nt=2;nt<=5;++nt) {
                check(cudaMemcpyAsync(pos,&base,sizeof(base),cudaMemcpyHostToDevice,stream));
                float timing[2];
                for(int mode=0;mode<2;++mode) {
                    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                    run(mode,nt,kv,pos,q,scratch,after,stream);
                    check(cudaStreamEndCapture(stream,&graph));
                    check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
                    for(int i=0;i<3;++i) check(cudaGraphLaunch(exec,stream));
                    check(cudaEventRecord(start,stream));
                    for(int i=0;i<count;++i) check(cudaGraphLaunch(exec,stream));
                    check(cudaEventRecord(stop,stream)); check(cudaEventSynchronize(stop));
                    check(cudaEventElapsedTime(&timing[mode],start,stop)); timing[mode]*=1000.0f/count;
                    check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph));
                }
                printf("pos=%d nt=%d old_us=%.2f reused_us=%.2f ratio=%.3f\n",base,nt,timing[0],timing[1],timing[1]/timing[0]);
            }
            check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
        }
        check(cudaStreamDestroy(stream));
        void *buffers[]={bytes,scales,q,scratch,before,after,pos,cache};
        for(void *p: buffers) check(cudaFree(p));
        return 0;
    } catch(const std::exception &e) { fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
}
