// Small standalone correctness check. No model loading or live state.
// Optional second argument --timing compares the exact path with old 8-row splits.
// nvcc -std=c++17 -O3 -arch=sm_86 tests/native/dory_q4_check.cu -lcublas -o q4_check.exe
#include "../../tools/dory_strata/native/linear.cu"
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

void checked(cudaError_t value) {
    if(value!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(value));
}
unsigned short halfbits(float value) { return __half_as_ushort(__float2half_rn(value)); }
float halffloat(unsigned short value) { return __half2float(__ushort_as_half(value)); }

// Independent scalar definition of conventional Q4_0 conversion.
std::vector<unsigned char> reference_quant(const std::vector<unsigned char> &raw) {
    std::vector<unsigned char> result(raw.size()/34*18);
    for(size_t b=0;b<raw.size()/34;++b) {
        unsigned short bits; std::memcpy(&bits,&raw[b*34],2);
        const float scale=halffloat(bits);
        const auto q=reinterpret_cast<const signed char *>(&raw[b*34+2]);
        int peak=0;
        for(int i=0;i<32;++i) {
            if(std::abs(int(q[i]))>std::abs(peak)) peak=q[i];
        }
        const float d=float(peak)*scale/-8.f;
        bits=halfbits(d); std::memcpy(&result[b*18],&bits,2);
        for(int i=0;i<16;++i) {
            const int low=std::max(0,std::min(15,int(std::floor(peak?8.5-8.0*double(q[i])/peak:8.5))));
            const int high=std::max(0,std::min(15,int(std::floor(peak?8.5-8.0*double(q[i+16])/peak:8.5))));
            result[b*18+2+i]=static_cast<unsigned char>(low|(high<<4));
        }
    }
    return result;
}

float decoded(const std::vector<unsigned char> &raw,int i) {
    const int b=i/32,k=i%32;
    unsigned short scale; std::memcpy(&scale,&raw[b*18],2);
    const unsigned packed=raw[b*18+2+k%16];
    return float(int((packed>>(k<16?0:4))&15)-8)*halffloat(scale);
}

float transformed(const std::vector<float> &x,const std::vector<float> &side,int i,dory::Activation mode) {
    float value=x[i];
    if(mode==dory::Activation::add) return value+side[i];
    if(mode==dory::Activation::adapter) return value*side[i%256];
    if(mode==dory::Activation::squared_relu) { value=std::max(value,0.f); return value*value; }
    return value;
}

void timing_checks(cudaStream_t stream,cublasHandle_t blas,void *scratch) {
    std::mt19937 random(90317);
    for(auto shape:{std::pair<int,int>{3072,12288},{12288,3072},{3072,131072}}) {
        const int width=shape.first,rows=shape.second;
        const size_t count=size_t(width)*rows;
        std::vector<unsigned char> weights(count/2+count/32*2);
        for(size_t i=0;i<count/2;++i) weights[i]=static_cast<unsigned char>(random());
        for(size_t i=0;i<count/32;++i) {
            const unsigned short scale=halfbits(.001f*(1+random()%10));
            std::memcpy(weights.data()+count/2+i*2,&scale,2);
        }
        std::vector<float> inputs(68*width);
        for(auto &v:inputs) v=float(int(random()%2001)-1000)/700.f;
        void *w; float *x,*output,*old;
        checked(cudaMalloc(&w,weights.size())); checked(cudaMalloc(&x,inputs.size()*4));
        checked(cudaMalloc(&output,size_t(68)*rows*4)); checked(cudaMalloc(&old,size_t(68)*rows*4));
        checked(cudaMemcpyAsync(w,weights.data(),weights.size(),cudaMemcpyHostToDevice,stream));
        checked(cudaMemcpyAsync(x,inputs.data(),inputs.size()*4,cudaMemcpyHostToDevice,stream));
        for(int nt:{20,68}) {
            auto run=[&](int method) {
                if(method==0) for(int t=0;t<nt;t+=8)
                    dory::linear_q4(stream,blas,std::min(8,nt-t),width,rows,w,x+t*width,old+t*rows,
                        scratch,nullptr,dory::Activation::plain,nullptr,true,true);
                else dory::linear_q4(stream,blas,nt,width,rows,w,x,output,scratch,nullptr,
                    dory::Activation::plain,nullptr,true,true);
            };
            run(0); run(1); checked(cudaStreamSynchronize(stream));
            std::vector<float> baseline(size_t(nt)*rows),result(baseline.size());
            checked(cudaMemcpy(baseline.data(),old,baseline.size()*4,cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(result.data(),output,result.size()*4,cudaMemcpyDeviceToHost));
            if(std::memcmp(baseline.data(),result.data(),result.size()*4))
                throw std::runtime_error("Wider Q4 differs from old 8-token split");
            float elapsed[2]={};
            cudaEvent_t start,stop; checked(cudaEventCreate(&start)); checked(cudaEventCreate(&stop));
            for(int method=0;method<2;++method) {
                for(int i=0;i<3;++i) run(method);
                checked(cudaEventRecord(start,stream));
                for(int i=0;i<12;++i) run(method);
                checked(cudaEventRecord(stop,stream)); checked(cudaEventSynchronize(stop));
                checked(cudaEventElapsedTime(&elapsed[method],start,stop)); elapsed[method]/=12.f;
            }
            checked(cudaEventDestroy(start)); checked(cudaEventDestroy(stop));
            std::printf("Q4 timing %d x %d nt=%d: old8 %.3f ms, wide16 %.3f ms, %.2fx\n",
                width,rows,nt,elapsed[0],elapsed[1],elapsed[0]/elapsed[1]);
        }
        for(void *ptr:{w,static_cast<void*>(x),static_cast<void*>(output),static_cast<void*>(old)}) checked(cudaFree(ptr));
    }
}

int main(int argc,char **argv) {
    try {
        checked(cudaSetDevice(argc>1?std::atoi(argv[1]):0));
        cudaStream_t stream; checked(cudaStreamCreate(&stream));
        cublasHandle_t blas;
        if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS create");
        if(cublasSetStream(blas,stream)!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS stream");
        void *scratch; checked(cudaMalloc(&scratch,96*1024*1024));
        std::mt19937 random(84321);
        int cases=0;
        for(auto shape:{std::pair<int,int>{256,32},{512,64},{3072,128},{12288,32},{3072,3072},{12288,3072}}) {
            const int width=shape.first,rows=shape.second,count=width*rows,maxnt=68;
            std::vector<unsigned char> raw(count/32*34);
            for(int b=0;b<count/32;++b) {
                const unsigned short scale=halfbits(float(1+random()%100)/10000.f);
                std::memcpy(&raw[b*34],&scale,2);
                for(int i=0;i<32;++i) raw[b*34+2+i]=static_cast<unsigned char>(int(random()%255)-127);
            }
            // Zero groups, both extremum signs and tie ordering.
            for(int b=0;b<4;++b) for(int i=0;i<32;++i)
                raw[b*34+2+i]=b==0?0:static_cast<unsigned char>((i&1)?127:-127);
            const auto expected=reference_quant(raw);
            std::vector<unsigned char> cpu(expected.size());
            dory::quantize_q8_q4_host(width,rows,raw.data(),cpu.data());
            if(cpu!=expected) throw std::runtime_error("Host Q4 conversion differs from reference");
            unsigned char *d_raw,*d_q4,*d_packed,*d_packed2;
            float *d_x,*d_side,*d_out,*d_single,*d_unpacked;
            __half *d_expanded;
            checked(cudaMalloc(&d_raw,raw.size())); checked(cudaMalloc(&d_q4,expected.size()));
            checked(cudaMalloc(&d_packed,expected.size())); checked(cudaMalloc(&d_packed2,expected.size()));
            checked(cudaMalloc(&d_x,maxnt*width*4)); checked(cudaMalloc(&d_side,maxnt*width*4));
            checked(cudaMalloc(&d_out,(maxnt*rows+32)*4)); checked(cudaMalloc(&d_single,maxnt*rows*4));
            checked(cudaMalloc(&d_unpacked,count*4)); checked(cudaMalloc(&d_expanded,count*2));
            checked(cudaMemcpyAsync(d_raw,raw.data(),raw.size(),cudaMemcpyHostToDevice,stream));
            dory::quantize_q8_q4_raw(stream,width,rows,d_raw,d_q4);
            dory::quantize_q8_q4(stream,width,rows,d_raw,d_packed);
            dory::pack_q4_linear(stream,width,rows,d_q4,d_packed2);
            checked(cudaStreamSynchronize(stream));
            std::vector<unsigned char> gpu(expected.size()),packed(expected.size()),packed2(expected.size());
            checked(cudaMemcpy(gpu.data(),d_q4,gpu.size(),cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(packed.data(),d_packed,packed.size(),cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(packed2.data(),d_packed2,packed2.size(),cudaMemcpyDeviceToHost));
            if(gpu!=expected || packed!=packed2) throw std::runtime_error("GPU Q4 packing/conversion mismatch");
            dory::expand_q4_linear(stream,width,rows,d_packed,d_expanded);
            checked(cudaStreamSynchronize(stream));
            std::vector<__half> expanded(count);
            checked(cudaMemcpy(expanded.data(),d_expanded,count*2,cudaMemcpyDeviceToHost));
            for(int i=0;i<count;++i)
                if(__half_as_ushort(expanded[i])!=halfbits(decoded(expected,i)))
                    throw std::runtime_error("Q4 FP16 expansion mismatch");
            if(width==3072) {
                const int embed_rows=std::min(rows,512);
                dory::unpack_q4_rows(stream,embed_rows,width,d_q4,d_unpacked);
                checked(cudaStreamSynchronize(stream));
                std::vector<float> values(embed_rows*width);
                checked(cudaMemcpy(values.data(),d_unpacked,values.size()*4,cudaMemcpyDeviceToHost));
                for(size_t i=0;i<values.size();++i) if(values[i]!=decoded(expected,int(i)))
                    throw std::runtime_error("Q4 embedding expansion mismatch");
            }
            std::vector<float> x(maxnt*width),side(maxnt*width);
            for(auto &v:x) v=float(int(random()%2001)-1000)/700.f;
            for(auto &v:side) v=float(int(random()%2001)-1000)/900.f;
            checked(cudaMemcpyAsync(d_x,x.data(),x.size()*4,cudaMemcpyHostToDevice,stream));
            checked(cudaMemcpyAsync(d_side,side.data(),side.size()*4,cudaMemcpyHostToDevice,stream));
            for(auto mode:{dory::Activation::plain,dory::Activation::add,dory::Activation::adapter,dory::Activation::squared_relu}) {
                for(int nt:{1,2,3,4,5,8,9,16,17,32,33,68}) {
                    checked(cudaMemsetAsync(d_out,0xa5,(maxnt*rows+32)*4,stream));
                    dory::linear_q4(stream,blas,nt,width,rows,d_packed,d_x,d_out,scratch,nullptr,mode,d_side,true,true);
                    for(int t=0;t<nt;++t) dory::linear_q4(stream,blas,1,width,rows,d_packed,d_x+t*width,
                        d_single+t*rows,scratch,nullptr,mode,mode==dory::Activation::add?d_side+t*width:d_side,false,true);
                    checked(cudaStreamSynchronize(stream));
                    std::vector<float> values(nt*rows),singles(nt*rows);
                    checked(cudaMemcpy(values.data(),d_out,values.size()*4,cudaMemcpyDeviceToHost));
                    checked(cudaMemcpy(singles.data(),d_single,singles.size()*4,cudaMemcpyDeviceToHost));
                    if(std::memcmp(values.data(),singles.data(),values.size()*4))
                        throw std::runtime_error("Q4 verification differs from direct decode");
                    unsigned guards[32]; checked(cudaMemcpy(guards,d_out+nt*rows,sizeof(guards),cudaMemcpyDeviceToHost));
                    for(unsigned v:guards) if(v!=0xa5a5a5a5u) throw std::runtime_error("Padded Q4 output write");
                    for(int token=0;token<nt;++token) for(int row:{0,1,rows/2,rows-1}) {
                        double ref=0;
                        for(int b=0;b<width/32;++b) {
                            float peak=0; float inputs[32];
                            for(int j=0;j<32;++j) {
                                inputs[j]=transformed(x,side,token*width+b*32+j,mode);
                                peak=std::max(peak,std::abs(inputs[j]));
                            }
                            const float d=peak/127.f,rounded=halffloat(halfbits(d));
                            unsigned short wb; std::memcpy(&wb,&expected[(row*(width/32)+b)*18],2);
                            int dot=0;
                            for(int j=0;j<32;++j) {
                                int q=d>0.f?int(std::round(inputs[j]/d)):0;
                                const unsigned packed=expected[(row*(width/32)+b)*18+2+j%16];
                                const int w=int((packed>>(j<16?0:4))&15)-8;
                                dot+=q*w;
                            }
                            ref+=double(dot)*float(rounded*halffloat(wb));
                        }
                        if(!std::isfinite(values[token*rows+row]) || std::abs(values[token*rows+row]-ref)>4e-5*(1+std::abs(ref)))
                            throw std::runtime_error("Q4 DP4A differs from independent reference");
                    }
                    ++cases;
                }
                // The prefill path intentionally uses FP16 inputs/weights.
                const int nt=16;
                dory::linear_q4(stream,blas,nt,width,rows,d_packed,d_x,d_out,scratch,nullptr,mode,d_side,true,false);
                checked(cudaStreamSynchronize(stream));
                std::vector<float> values(nt*rows);
                checked(cudaMemcpy(values.data(),d_out,values.size()*4,cudaMemcpyDeviceToHost));
                for(int token=0;token<nt;++token) for(int row:{0,rows/2,rows-1}) {
                    double ref=0,magnitude=0;
                    for(int j=0;j<width;++j) {
                        const double product=double(halffloat(halfbits(transformed(x,side,token*width+j,mode))))*
                            halffloat(halfbits(decoded(expected,row*width+j)));
                        ref+=product; magnitude+=std::abs(product);
                    }
                    // FP32 GEMM and scalar FP64 accumulation differ most under
                    // cancellation; scale its roundoff bound by summed magnitude.
                    const double tolerance=2e-5*(1+std::abs(ref))+5e-7*magnitude;
                    if(!std::isfinite(values[token*rows+row]) || std::abs(values[token*rows+row]-ref)>tolerance)
                        throw std::runtime_error("Q4 prefill differs from independent FP16 reference: width="+
                            std::to_string(width)+" row="+std::to_string(row)+" actual="+
                            std::to_string(values[token*rows+row])+" expected="+std::to_string(ref));
                }
                ++cases;
            }
            for(void *ptr:std::vector<void*>{d_raw,d_q4,d_packed,d_packed2,d_x,d_side,d_out,d_single,d_unpacked,d_expanded}) checked(cudaFree(ptr));
            std::printf("Q4 shape %d x %d passed\n",width,rows);
        }
        if(argc>2 && std::strcmp(argv[2],"--timing")==0) timing_checks(stream,blas,scratch);
        checked(cudaFree(scratch)); cublasDestroy(blas); checked(cudaStreamDestroy(stream));
        std::printf("Q4 conversion, embedding, exact-batch and prefill checks passed: %d projection cases\n",cases);
        return 0;
    } catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
