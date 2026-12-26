// Standalone CUDA check; not part of the shipping engine or startup path.
// Compile with nvcc -std=c++17 -O3 -arch=sm_86 -I tools/dory_strata
// tests/native/dory_linear_check.cu -lcublas -o dory_linear_check.exe
#include "../../tools/dory_strata/native/linear.cu"
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

void checked(cudaError_t x) { if(x!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }
template<class F> float measure(cudaStream_t s, F f) {
    cudaEvent_t begin,end; checked(cudaEventCreate(&begin)); checked(cudaEventCreate(&end));
    for(int i=0;i<3;++i) f();
    checked(cudaEventRecord(begin,s));
    for(int i=0;i<12;++i) f();
    checked(cudaEventRecord(end,s)); checked(cudaEventSynchronize(end));
    float ms; checked(cudaEventElapsedTime(&ms,begin,end));
    checked(cudaEventDestroy(begin)); checked(cudaEventDestroy(end)); return ms/12;
}
int main(int argc,char **argv) {
    try {
        checked(cudaSetDevice(argc>1 ? std::atoi(argv[1]) : 0));
        const bool timing = argc < 3 || std::string(argv[2]) != "--check-only";
        cudaStream_t s; checked(cudaStreamCreate(&s));
        std::mt19937 random(17);
        for(auto shape: {std::pair<int,int>{3072,12288},{12288,3072},{3072,131072},{3072,3072},{3072,512}}) {
            const int width=shape.first, rows=shape.second, n=width*rows;
            std::vector<signed char> w(n),x(width*8);
            std::vector<__half> ws(n/32);
            std::vector<float> xs(width*8/32);
            for(auto &v:w) v=int(random()%255)-127;
            for(auto &v:x) v=int(random()%255)-127;
            for(auto &v:ws) v=__float2half(float(1+random()%100)/10000.f);
            for(auto &v:xs) v=__half2float(__float2half(float(1+random()%100)/10000.f));
            // Exercise signed extremes, exact-zero rows, and zero group scales.
            for(int k=0;k<32;++k) {w[k]=(k&1)?-127:127;x[k]=(k&2)?-127:127;}
            std::fill(w.begin()+width,w.begin()+2*width,0); xs[3]=0.f;
            signed char *dw,*scratch; __half *ds; float *ref,*out;
            checked(cudaMalloc(&dw,n)); checked(cudaMalloc(&ds,ws.size()*2));
            checked(cudaMalloc(&scratch,x.size()+xs.size()*4));
            checked(cudaMalloc(&ref,rows*8*sizeof(float))); checked(cudaMalloc(&out,(rows*8+32)*sizeof(float)));
            checked(cudaMemcpy(dw,w.data(),n,cudaMemcpyHostToDevice));
            checked(cudaMemcpy(ds,ws.data(),ws.size()*2,cudaMemcpyHostToDevice));
            for(int nt:{3,4,5,8}) {
                checked(cudaMemcpy(scratch,x.data(),nt*width,cudaMemcpyHostToDevice));
                checked(cudaMemcpy(scratch+nt*width,xs.data(),nt*width/32*4,cudaMemcpyHostToDevice));
                auto old=[&](){ if(nt<=4)dory::launch_matvec<4>(s,width,rows,dw,ds,ref,scratch,nt);
                               else dory::launch_matvec<8>(s,width,rows,dw,ds,ref,scratch,nt); };
                auto next=[&](){dory::launch_matmul_few(s,width,rows,dw,ds,out,scratch,nt);};
                checked(cudaMemset(out,0xa5,(rows*8+32)*sizeof(float)));
                old();next();checked(cudaStreamSynchronize(s));
                std::vector<float> a(nt*rows),b(nt*rows);
                checked(cudaMemcpy(a.data(),ref,a.size()*4,cudaMemcpyDeviceToHost));
                checked(cudaMemcpy(b.data(),out,b.size()*4,cudaMemcpyDeviceToHost));
                unsigned guard[32];checked(cudaMemcpy(guard,out+b.size(),sizeof(guard),cudaMemcpyDeviceToHost));
                for(auto v:guard) if(v!=0xa5a5a5a5u) throw std::runtime_error("Padded output write");
                double error=0,energy=0;float maxerr=0,peak=0;
                for(size_t i=0;i<a.size();++i) {
                    if(!std::isfinite(a[i])||!std::isfinite(b[i])) throw std::runtime_error("Nonfinite result");
                    const double delta=double(a[i])-b[i];error+=delta*delta;energy+=double(a[i])*a[i];
                    maxerr=std::max(maxerr,float(std::abs(delta)));peak=std::max(peak,std::abs(a[i]));
                }
                for(int token=0;token<nt;++token) for(int row:{0,1,7,15,rows/2,rows-1}) {
                    double expected=0;
                    for(int group=0;group<width/32;++group) {
                        int dot=0;for(int k=0;k<32;++k) dot+=int(w[row*width+group*32+k])*int(x[token*width+group*32+k]);
                        expected+=double(dot)*float(__half2float(ws[row*(width/32)+group])*xs[token*(width/32)+group]);
                    }
                    if(std::abs(expected-b[token*rows+row])>2e-5*(1+std::abs(expected))) throw std::runtime_error("CPU integer reference mismatch");
                }
                if(std::sqrt(error/std::max(energy,1e-30))>2e-6 || maxerr>2e-5*(1+peak))
                    throw std::runtime_error("Projection tolerance exceeded");
                if(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))!=0)
                    throw std::runtime_error("Projection differs from single-token reduction order");
                if(timing) {
                    const float before=measure(s,old),after=measure(s,next);
                    std::printf("in=%d out=%d n=%d dp4a=%.4fms mma=%.4fms ratio=%.3f nrms=%.2g max=%.2g\n",
                        width,rows,nt,before,after,after/before,std::sqrt(error/std::max(energy,1e-30)),maxerr);
                } else std::printf("in=%d out=%d n=%d nrms=%.2g max=%.2g checks passed\n",
                    width,rows,nt,std::sqrt(error/std::max(energy,1e-30)),maxerr);
                std::fflush(stdout);
            }
            checked(cudaFree(dw));checked(cudaFree(ds));checked(cudaFree(scratch));checked(cudaFree(ref));checked(cudaFree(out));
        }
        checked(cudaStreamDestroy(s)); std::puts("Q8 projection checks passed");return 0;
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
