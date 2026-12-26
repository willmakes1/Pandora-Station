// Model-free wide-window parity and GDP rollback check; not shipped at runtime.
// Link this translation unit with native/gdp.cu and cuBLAS.
#include "../../tools/dory_strata/native/linear.cu"
#include "../../tools/dory_strata/native/memory.hpp"
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

namespace dory {
void gdp(cudaStream_t,int,const float*,const float*,const float*,const float*,const float*,const float*,
         const float*,const float*,const float*,const float*,float*,float*,float*,float*,float*,int);
}
static void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> static T *alloc(std::size_t n) {
    T *p=nullptr; check(cudaMalloc(&p,n*sizeof(T))); return p;
}
static void equal(const float *a,const float *b,std::size_t n,cudaStream_t s,const char *why) {
    std::vector<float> x(n),y(n);
    check(cudaMemcpyAsync(x.data(),a,n*4,cudaMemcpyDeviceToHost,s));
    check(cudaMemcpyAsync(y.data(),b,n*4,cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    if(std::memcmp(x.data(),y.data(),n*4)) throw std::runtime_error(why);
    for(float v:x) if(!std::isfinite(v)) throw std::runtime_error("Nonfinite verifier result");
}

int main(int argc,char **argv) {
    try {
        check(cudaSetDevice(argc>1?std::atoi(argv[1]):0));
        cudaDeviceProp device{}; check(cudaGetDeviceProperties(&device,argc>1?std::atoi(argv[1]):0));
        const bool tensor=dory::memory::int8_tensor_cores(device.major,device.minor);
        cudaStream_t stream; check(cudaStreamCreate(&stream));
        std::mt19937 rng(83);
        int cases=0;
        for(auto shape:{std::pair<int,int>{256,3072},{3072,5120},{12288,3072}}) {
            const int width=shape.first,rows=shape.second,n=width*rows;
            std::vector<unsigned char> packed(std::size_t(n)+n/16);
            for(int i=0;i<n;++i) packed[i]=static_cast<signed char>(int(rng()%255)-127);
            for(int i=0;i<n/32;++i) {
                const __half scale=__float2half(float(1+rng()%100)*.0001f);
                std::memcpy(packed.data()+n+2*i,&scale,2);
            }
            std::vector<float> input(17*width),side(input.size());
            for(auto &v:input) v=(int(rng()%2001)-1000)*.003f;
            for(auto &v:side) v=(int(rng()%2001)-1000)*.001f;
            auto weight=alloc<unsigned char>(packed.size());
            auto x=alloc<float>(input.size()),add=alloc<float>(side.size());
            auto scratch=alloc<unsigned char>(dory::memory::scratch_bytes);
            auto actual=alloc<float>(17*rows+32),expected=alloc<float>(17*rows);
            check(cudaMemcpyAsync(weight,packed.data(),packed.size(),cudaMemcpyHostToDevice,stream));
            check(cudaMemcpyAsync(x,input.data(),input.size()*4,cudaMemcpyHostToDevice,stream));
            check(cudaMemcpyAsync(add,side.data(),side.size()*4,cudaMemcpyHostToDevice,stream));
            for(auto mode:{dory::Activation::plain,dory::Activation::add,dory::Activation::adapter,dory::Activation::squared_relu})
            for(int count:{5,9,17}) {
                for(int t=0;t<count;++t) {
                    const float *tile_side=mode==dory::Activation::add?add+t*width:add;
                    dory::linear(stream,nullptr,1,width,rows,weight,x+t*width,expected+t*rows,
                                 scratch,nullptr,mode,tile_side,false,true);
                }
                check(cudaMemsetAsync(actual,0xa5,(17*rows+32)*4,stream));
                dory::linear(stream,nullptr,count,width,rows,weight,x,actual,scratch,nullptr,mode,add,tensor,true);
                equal(expected,actual,count*rows,stream,"Wide projection differs from single-token order");
                unsigned guard[32]; check(cudaMemcpy(guard,actual+count*rows,sizeof(guard),cudaMemcpyDeviceToHost));
                for(auto v:guard) if(v!=0xa5a5a5a5u) throw std::runtime_error("Wide projection wrote padded rows");
                ++cases;
            }
            void *buffers[]={weight,x,add,scratch,actual,expected};
            for(void *p:buffers) check(cudaFree(p));
        }

        constexpr int nt=17,channels=11264,cols=3072,raw_width=14720;
        constexpr int state_count=64*cols+3*channels,stride=state_count+128;
        std::vector<float> raw(nt*raw_width),initial(state_count),a(96,-.1f),dt(96,.05f),conv(4*channels),norm(cols,.5f);
        for(auto &v:raw) v=(int(rng()%2001)-1000)*.0001f;
        for(auto &v:initial) v=(int(rng()%2001)-1000)*.000001f;
        for(auto &v:conv) v=(int(rng()%2001)-1000)*.0001f;
        auto q=alloc<float>(raw.size()),state=alloc<float>(state_count),reference=alloc<float>(state_count);
        auto da=alloc<float>(96),ddt=alloc<float>(96),dw=alloc<float>(conv.size()),dn=alloc<float>(cols);
        auto scratch=alloc<float>(nt*16384),out=alloc<float>(nt*cols),expected=alloc<float>(nt*cols);
        auto saved=alloc<float>((nt-1)*stride),expected_states=alloc<float>(nt*state_count);
        for(auto pair:{std::pair<float*,const std::vector<float>*>{q,&raw},{da,&a},{ddt,&dt},{dw,&conv},{dn,&norm}})
            check(cudaMemcpyAsync(pair.first,pair.second->data(),pair.second->size()*4,cudaMemcpyHostToDevice,stream));
        auto run=[&](int count,const float *row,float *s,float *result,float *history) {
            dory::gdp(stream,count,row,row+512,row+2048,row+11264,row+14336,row+14432,
                      da,ddt,dw,dn,s,s+64*cols,scratch,result,history,stride);
        };
        check(cudaMemcpyAsync(reference,initial.data(),state_count*4,cudaMemcpyHostToDevice,stream));
        for(int t=0;t<nt;++t) {
            run(1,q+t*raw_width,reference,expected+t*cols,nullptr);
            check(cudaMemcpyAsync(expected_states+t*state_count,reference,state_count*4,cudaMemcpyDeviceToDevice,stream));
        }
        for(int count:{5,9,17}) {
            check(cudaMemcpyAsync(state,initial.data(),state_count*4,cudaMemcpyHostToDevice,stream));
            check(cudaMemsetAsync(saved,0xa5,(nt-1)*stride*4,stream));
            run(count,q,state,out,saved);
            equal(expected,out,count*cols,stream,"Wide GDP output differs from single-token order");
            equal(expected_states+(count-1)*state_count,state,state_count,stream,"Wide GDP final state mismatch");
            for(int t=0;t<count-1;++t) {
                equal(expected_states+t*state_count,saved+t*stride,state_count,stream,"GDP rollback snapshot mismatch");
                unsigned guard[128];check(cudaMemcpy(guard,saved+t*stride+state_count,sizeof(guard),cudaMemcpyDeviceToHost));
                for(auto v:guard) if(v!=0xa5a5a5a5u) throw std::runtime_error("GDP snapshot crossed state boundary");
                ++cases;
            }
            for(int kept:{1,count/2,count-1}) {
                check(cudaMemcpyAsync(state,saved+(kept-1)*stride,state_count*4,cudaMemcpyDeviceToDevice,stream));
                run(count-kept,q+kept*raw_width,state,out,nullptr);
                equal(expected+kept*cols,out,(count-kept)*cols,stream,"GDP replay after rollback mismatch");
                equal(expected_states+(count-1)*state_count,state,state_count,stream,"GDP rollback final state mismatch");
                ++cases;
            }
            ++cases;
        }
        void *buffers[]={q,state,reference,da,ddt,dw,dn,scratch,out,expected,saved,expected_states};
        for(void *p:buffers) check(cudaFree(p));
        check(cudaStreamDestroy(stream));
        std::printf("PASS %d wide-window projection/state checks (exact outputs and rollback).\n",cases);
        return 0;
    } catch(const std::exception &e) {std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
