// Link to the patched CUDA sampler object. Only synthetic logits are used.
#include <cuda_runtime.h>
#include "strata/kernels/sampler.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cstdint>
using namespace strata::kernels;

static void check(cudaError_t rc) {
    if(rc != cudaSuccess) {
        std::fprintf(stderr,"%s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}
int main() {
    constexpr int n=16,vocab=8192,h=9;
    const int depths[n]={0,1,1,2,3,2,3,4,4,5,6,6,7,8,9,10};
    float *dev;
    int *hist,*out;
    check(cudaMalloc(&dev,n*vocab*sizeof(float)));
    check(cudaMalloc(&hist,n*h*sizeof(int)));
    check(cudaMalloc(&out,2*n*sizeof(int)));
    std::mt19937 gen(15217);
    std::vector<float> logits(n*vocab);
    std::vector<int> history(n*h);
    for(auto& f:logits) f=float(int(gen()%20001)-10000)/1800.f;
    for(auto& i:history) i=gen()%vocab;
    check(cudaMemcpy(dev,logits.data(),logits.size()*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaMemcpy(hist,history.data(),history.size()*sizeof(int),cudaMemcpyHostToDevice));
    for(int trial=0;trial<48;++trial) {
        SamplerParams p{};
        p.seed=gen(); p.counter=9871+trial; p.temperature=.99f;
        p.top_p=.95f; p.top_k=20; p.gumbel=trial%2!=0;
        p.penalty_last_n=trial%4>=2?h:0;
        p.penalty_repeat=1.1f;
        const uint64_t base=p.counter;
        for(int j=0;j<n;++j) p.lane_depths |= uint64_t(depths[j])<<(4*j);
        sample_tokens(dev,n,vocab,hist,h,p,out,nullptr);
        p.lane_depths=0;
        for(int j=0;j<n;++j) {
            p.counter=base+depths[j];
            sample_tokens(dev+j*vocab,1,vocab,hist+j*h,h,p,out+n+j,nullptr);
        }
        int result[2*n];
        check(cudaMemcpy(result,out,sizeof(result),cudaMemcpyDeviceToHost));
        for(int j=0;j<n;++j) if(result[j]!=result[n+j]) {
            std::fprintf(stderr,"mismatch at trial %d row %d\n",trial,j);
            return 1;
        }
    }
    check(cudaFree(dev)); check(cudaFree(hist)); check(cudaFree(out));
    std::puts("768 branch samples matched serial CUDA samples.");
}
