// Exercise the linked CUDA sampler with known post-filter policies. No model.
#include <cuda_runtime.h>
#include "strata/kernels/sampler.hpp"
#include "strata/spec/lanes_v2.hpp"
#include <vector>
#include <cassert>
#include <cstdlib>
#include <cstdio>
using namespace strata::kernels;
namespace b=strata::spec::v2;
static void ck(cudaError_t x) {
    if(x!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(x));std::exit(2);}
}
static double uniform(uint64_t seed,uint64_t counter) {
    uint32_t a=uint32_t(counter),b=uint32_t(counter>>32),c=uint32_t(seed),d=uint32_t(seed>>32);
    for(unsigned t=0;t<10;++t) {
        const auto x=uint64_t(a)*0x9e3779b9u,y=uint64_t(c)*0xbb67ae85u;
        a=uint32_t(y>>32)^b^t; b=uint32_t(y); c=uint32_t(x>>32)^d; d=uint32_t(x);
    }
    return (a>>8)/16777216.;
}
int main() {
    _putenv_s("PANDORA_QWEN_LANES_V2","1");
    constexpr int V=8192,S=strata::core::kSpecQStride;
    std::vector<float> logits(16*V,-99.f);
    std::vector<int> q(16*S,-1);
    float* dev; int *dq,*dx,*out,*hist;
    ck(cudaMalloc(&dev,16*V*4));ck(cudaMalloc(&dq,16*S*4));ck(cudaMalloc(&out,64));
    ck(cudaMalloc(&dx,64));ck(cudaMalloc(&hist,64));
    int h[16],x[16]{},y[16],kept=0,rejected=0;
    for(int i=0;i<16;++i) {
        logits[i*V+5]=1.0f;logits[i*V+6]=0.f; h[i]=5;
        q[i*S]=5;q[i*S+1]=6;
        float weights[2]={.625f,.375f};
        std::memcpy(q.data()+i*S+64,weights,8);
    }
    ck(cudaMemcpy(dev,logits.data(),16*V*4,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dq,q.data(),16*S*4,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(hist,h,64,cudaMemcpyHostToDevice));
    for(int trial=0;trial<256;++trial) {
        int T=2+trial%15;
        SamplerParams p{};
        p.top_k=2;p.top_p=trial%5==0?.6f:1.f;p.temperature=1.f;
        p.penalty_last_n=1;p.penalty_freq=(trial&1)?.75f:0.f;
        p.counter=173+trial;p.seed=167+353*trial;
        double p5=1./(1.+std::exp(double(p.penalty_freq)-1.));
        if(p5>=p.top_p)p5=1.;
        double prefix=1.;
        int tau=0,bonus=0;
        for(int i=0;i<T;++i) {
            const bool last=i+1==T;
            double a=std::max(0.,prefix*p5-(last?0.:.625));
            double c=std::max(0.,prefix*(1.-p5)-(last?0.:.375));
            if(!i || uniform(p.seed,b::counter(p.counter,i,9))<b::chance(prefix,a+c)){
                tau=i; bonus=uniform(p.seed,b::counter(p.counter,i,10))*(a+c)<a?5:6;
            }
            if(!last) {
                x[i]=b::draft_uniform(p.seed,p.counter,i)<10485760?5:6;
                prefix=std::min(1.,prefix*(x[i]==5?p5/.625:(1.-p5)/.375));
            }
        }
        ck(cudaMemcpy(dx,x,64,cudaMemcpyHostToDevice));
        if(!sample_tokens_spec(dev,T,V,hist,1,p,dx,dq,T-1,out,nullptr)) return 3;
        ck(cudaMemcpy(y,out,64,cudaMemcpyDeviceToHost));
        for(int i=0;i<=tau;++i) {
            int expected=i<tau?x[i]:bonus;
            if(y[i]!=expected) { std::fprintf(stderr,"Block %d @%d got %d want %d\n",trial,i,y[i],expected);return 1; }
        }
        kept+=tau;rejected+=tau<T-1;
    }
    ck(cudaFree(dev));ck(cudaFree(dq));ck(cudaFree(dx));ck(cudaFree(hist));ck(cudaFree(out));
    std::printf("256 CUDA blocks matched CPU acceptance & corrections (%d kept, %d rejections).\n",kept,rejected);
}
