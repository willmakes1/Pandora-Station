// Independent raw/packed Q4_K/Q6_K checks. No model loading or live state.
// nvcc -std=c++17 -O3 -arch=sm_86 tests/native/dory_k_check.cu -lcublas -o dory_k_check.exe
#ifdef DORY_K_EXTERNAL_OBJECT
#include "../../tools/dory_strata/native/projections.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#else
#include "../../tools/dory_strata/native/linear.cu"
#endif
#include <cstdio>
#include <cstring>
#include <cmath>
#include <map>
#include <random>
#include <vector>

namespace {
struct PrefillErrors {
    int dots=0,operand_checks=0;
    double max_bound_fraction=0.,max_relative_error=0.,max_absolute_error=0.;
};
std::map<std::pair<int,int>,PrefillErrors> prefill_errors;

void checked(cudaError_t error) {
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
unsigned short halfbits(float value) { return __half_as_ushort(__float2half_rn(value)); }
float halffloat(unsigned short value) { return __half2float(__ushort_as_half(value)); }
float readhalf(const unsigned char *p) {
    unsigned short bits; std::memcpy(&bits,p,2); return halffloat(bits);
}
void writehalf(unsigned char *p,float value) {
    const unsigned short bits=halfbits(value); std::memcpy(p,&bits,2);
}

std::vector<unsigned char> make_weights(int width,int rows,int type,std::mt19937 &random) {
    const int block_bytes=type==12?144:210;
    std::vector<unsigned char> raw(size_t(width)*rows/256*block_bytes);
    for(auto &value:raw) value=static_cast<unsigned char>(random());
    for(size_t block=0;block<raw.size()/block_bytes;++block) {
        auto bytes=raw.data()+block*block_bytes;
        if(type==12) {
            writehalf(bytes,float(int(random()%31)+1)/32000.f);
            writehalf(bytes+2,float(random()%29)/45000.f);
        } else writehalf(bytes+208,float(int(random()%31)+1)/70000.f);
    }
    writehalf(raw.data()+(type==12?0:208),0.f);
    if(type==12) writehalf(raw.data()+2,0.f);
    writehalf(raw.data()+block_bytes+(type==12?0:208),-.0007f);
    return raw;
}

void check_identical(cudaStream_t stream,const float *device,const std::vector<float> &expected,
                     const char *why) {
    checked(cudaStreamSynchronize(stream));
    std::vector<float> actual(expected.size());
    checked(cudaMemcpy(actual.data(),device,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
    if(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float))) {
        for(size_t index=0;index<actual.size();++index) {
            unsigned a,b; std::memcpy(&a,&actual[index],4); std::memcpy(&b,&expected[index],4);
            if(a!=b) {
                std::fprintf(stderr,"%s at index %zu: actual=%08x expected=%08x\n",why,index,a,b);
                break;
            }
        }
        throw std::runtime_error(why);
    }
}

// Scalar GGUF block definitions, independent of CUDA group addressing.
std::vector<float> reference_decode(const std::vector<unsigned char> &raw,int type) {
    const int bytes=type==12?144:210;
    std::vector<float> values(raw.size()/bytes*256);
    for(size_t b=0;b<raw.size()/bytes;++b) {
        const auto block=raw.data()+b*bytes;
        auto out=values.data()+b*256;
        if(type==12) {
            const float d=readhalf(block),minimum=readhalf(block+2);
            const auto scale=block+4;
            auto codes=block+16;
            for(int group=0;group<8;++group) {
                const int ds=group<4?scale[group]&63:(scale[group+4]&15)|((scale[group-4]>>6)<<4);
                const int ms=group<4?scale[group+4]&63:(scale[group+4]>>4)|((scale[group]>>6)<<4);
                const float weight_scale=d*float(ds),weight_min=minimum*float(ms);
                for(int i=0;i<32;++i) {
                    const int q=group&1?codes[i]>>4:codes[i]&15;
                    volatile float product=weight_scale*float(q);
                    out[group*32+i]=product-weight_min;
                }
                if(group&1) codes+=32;
            }
        } else {
            const float d=readhalf(block+208);
            auto low=block; auto high=block+128;
            auto scales=reinterpret_cast<const signed char *>(block+192);
            for(int half=0;half<2;++half) {
                for(int i=0;i<32;++i) {
                    const int q0=((low[i]&15)|(((high[i]>>0)&3)<<4))-32;
                    const int q1=((low[i+32]&15)|(((high[i]>>2)&3)<<4))-32;
                    const int q2=((low[i]>>4)|(((high[i]>>4)&3)<<4))-32;
                    const int q3=((low[i+32]>>4)|(((high[i]>>6)&3)<<4))-32;
                    out[i]=d*float(scales[i/16])*float(q0);
                    out[i+32]=d*float(scales[i/16+2])*float(q1);
                    out[i+64]=d*float(scales[i/16+4])*float(q2);
                    out[i+96]=d*float(scales[i/16+6])*float(q3);
                }
                out+=128; low+=64; high+=32; scales+=8;
            }
        }
    }
    return values;
}

float transformed(const std::vector<float> &x,const std::vector<float> &side,int i,dory::Activation mode) {
    const float value=x[i];
    if(mode==dory::Activation::add) return value+side[i];
    if(mode==dory::Activation::adapter) return value*side[i%256];
    if(mode==dory::Activation::squared_relu) return std::fmax(value,0.f)*std::fmax(value,0.f);
    return value;
}

void check_scalar_dot(const std::vector<float> &weights,const std::vector<float> &inputs,
                       const std::vector<float> &side,const std::vector<float> &result,
                       int width,int rows,int stride,int nt,dory::Activation mode,bool half,
                       int type,bool cached=false) {
    for(int token:{0,nt/2,nt-1}) for(int row:{0,1,rows/2,rows-1}) {
        double sum=0.,magnitude=0.;
        float sequential=0.f;
        for(int group=0;group<width;group+=32) {
            float values[32],peak=0.f;
            for(int i=0;i<32;++i) {
                values[i]=transformed(inputs,side,token*width+group+i,mode);
                peak=std::fmax(peak,std::abs(values[i]));
            }
            const float d=peak/127.f,rounded=halffloat(halfbits(d));
            for(int i=0;i<32;++i) {
                const float w=weights[row*width+group+i];
                const double value=half?double(halffloat(halfbits(w)))*halffloat(halfbits(values[i])):
                    double(w)*(d>0.f?std::round(values[i]/d):0.f)*double(rounded);
                sum+=value; magnitude+=std::abs(value);
                sequential+=float(value);
            }
        }
        const float actual=result[16+token*stride+row];
        // Products of finite binary16 operands fit exactly in binary32.
        // Any FP32 reduction with at most width additions on a term's path
        // therefore has absolute error <= gamma_width * sum_abs, where
        // gamma_k=k*u/(1-k*u), u=2^-24. Include the much smaller binary64
        // reference-sum bound as well. Operand bits are checked separately.
        const double ku=double(width)*std::ldexp(1.,-24);
        const double reference_ku=double(width)*std::ldexp(1.,-53);
        const double gamma=ku/(1.-ku),reference_gamma=reference_ku/(1.-reference_ku);
        const double bound=(gamma+reference_gamma)/(1.-reference_gamma)*magnitude;
        const double error=std::abs(double(actual)-sum);
        const double tolerance=half?bound:1e-5+8e-6*magnitude;
        if(half) {
            auto &stats=prefill_errors[{type,width}]; ++stats.dots;
            if(bound>0.) stats.max_bound_fraction=std::max(stats.max_bound_fraction,error/bound);
            if(magnitude>0.) stats.max_relative_error=std::max(stats.max_relative_error,error/magnitude);
            stats.max_absolute_error=std::max(stats.max_absolute_error,error);
        }
        if(!std::isfinite(actual) || error>tolerance) {
            std::fprintf(stderr,
                "K scalar mismatch: type=%d width=%d rows=%d nt=%d mode=%d token=%d row=%d half=%d cached=%d\n"
                "  actual=%.12g double_reference=%.12g float_reference=%.12g abs_sum=%.12g\n"
                "  gpu_error=%.12g cpu_float_error=%.12g tolerance=%.12g gamma_k_bound=%.12g\n",
                type,width,rows,nt,int(mode),token,row,int(half),int(cached),
                double(actual),sum,double(sequential),magnitude,error,
                std::abs(double(sequential)-sum),tolerance,bound);
            throw std::runtime_error("K-quant projection disagrees with independent scalar reference");
        }
    }
}

void check_prefill_operands(const std::vector<float> &reference,const std::vector<float> &inputs,
                            const std::vector<float> &side,int width,int rows,int nt,
                            dory::Activation mode,const void *scratch,const __half *expanded,
                            int type,bool cached) {
    // linear_k leaves transformed inputs at the front of scratch. These test
    // matrices fit in one bounded prefill tile, so the following half matrix
    // is also the exact uncached matrix consumed by cuBLAS.
    const int tile=(80*1024*1024/(int(sizeof(__half))*width))&~31;
    if(rows>tile) throw std::runtime_error("Prefill operand diagnostic needs one weight tile");
    std::vector<unsigned short> actual_inputs(size_t(nt)*width),actual_weights(size_t(rows)*width);
    checked(cudaMemcpy(actual_inputs.data(),scratch,actual_inputs.size()*2,cudaMemcpyDeviceToHost));
    const auto matrix=cached?expanded:static_cast<const __half *>(scratch)+nt*width;
    checked(cudaMemcpy(actual_weights.data(),matrix,actual_weights.size()*2,cudaMemcpyDeviceToHost));
    for(size_t i=0;i<actual_inputs.size();++i) {
        const auto expected=halfbits(transformed(inputs,side,int(i),mode));
        if(actual_inputs[i]!=expected) {
            std::fprintf(stderr,"Half input mismatch type=%d mode=%d nt=%d cached=%d index=%zu GPU=%04x CPU=%04x\n",
                type,int(mode),nt,int(cached),i,unsigned(actual_inputs[i]),unsigned(expected));
            throw std::runtime_error("GPU prefill activation differs from independent CPU FP16 conversion");
        }
    }
    for(size_t i=0;i<actual_weights.size();++i)
        if(actual_weights[i]!=halfbits(reference[i]))
            throw std::runtime_error("GPU prefill weight differs from independent CPU FP16 conversion");
    ++prefill_errors[{type,width}].operand_checks;
}

void check_sentinels(const std::vector<float> &values,int rows,int stride,int nt) {
    for(size_t index=0;index<values.size();++index) {
        const auto relative=index>=16?index-16:values.size();
        if(relative<size_t(nt)*stride && relative%stride<size_t(rows)) continue;
        unsigned actual; std::memcpy(&actual,&values[index],4);
        if(actual!=0xa5a5a5a5u) throw std::runtime_error("K-quant projection wrote outside strided output rows");
    }
}

int check_shared_mixed(cudaStream_t stream,cublasHandle_t blas,void *scratch,std::mt19937 &random) {
    // One input preparation must survive both projection parts, either order,
    // with distinct formats, packed/raw layouts, row offsets and output gaps.
    constexpr int width=512,maxnt=68,stride=160;
    const int types[2]={12,14},rows[2]={32,64},offsets[2]={0,48};
    unsigned char *raw[2],*packed[2];
    float *x,*side,*out;
    for(int part=0;part<2;++part) {
        const auto weights=make_weights(width,rows[part],types[part],random);
        checked(cudaMalloc(&raw[part],weights.size()));
        checked(cudaMalloc(&packed[part],dory::packed_k_bytes(width,rows[part],types[part])));
        checked(cudaMemcpyAsync(raw[part],weights.data(),weights.size(),cudaMemcpyHostToDevice,stream));
        dory::pack_k_linear(stream,width,rows[part],types[part],raw[part],packed[part]);
        checked(cudaStreamSynchronize(stream));
    }
    std::vector<float> inputs(size_t(maxnt)*width),sides(inputs.size());
    for(auto &value:inputs) value=float(int(random()%2001)-1000)/719.f;
    for(auto &value:sides) value=float(int(random()%2001)-1000)/911.f;
    for(int i=0;i<32;++i) inputs[i]=sides[i]=0.f;
    const size_t output_bytes=(size_t(maxnt)*stride+32)*sizeof(float);
    checked(cudaMalloc(&x,inputs.size()*sizeof(float)));
    checked(cudaMalloc(&side,sides.size()*sizeof(float)));
    checked(cudaMalloc(&out,output_bytes));
    checked(cudaMemcpyAsync(x,inputs.data(),inputs.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    checked(cudaMemcpyAsync(side,sides.data(),sides.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    int cases=0;
    for(auto mode:{dory::Activation::plain,dory::Activation::add,dory::Activation::adapter,dory::Activation::squared_relu})
        for(int nt:{1,2,3,4,5,6,7,8,9,16,17,68}) {
            checked(cudaMemsetAsync(out,0xa5,output_bytes,stream));
            for(int part=0;part<2;++part)
                dory::linear_k(stream,blas,nt,width,rows[part],types[part],raw[part],x,
                    out+16+offsets[part],scratch,nullptr,mode,side,true,stride);
            checked(cudaStreamSynchronize(stream));
            std::vector<float> expected(output_bytes/sizeof(float));
            checked(cudaMemcpy(expected.data(),out,output_bytes,cudaMemcpyDeviceToHost));
            for(size_t index=0;index<expected.size();++index) {
                const size_t relative=index>=16?index-16:expected.size();
                const size_t row=relative%stride;
                if(relative<size_t(nt)*stride && (row<32 || (row>=48 && row<112))) continue;
                unsigned bits; std::memcpy(&bits,&expected[index],sizeof(bits));
                if(bits!=0xa5a5a5a5u) throw std::runtime_error("Mixed raw K projection overwrote output gap");
            }
            for(int layouts=0;layouts<4;++layouts) for(bool reversed:{false,true}) {
                checked(cudaMemsetAsync(out,0xa5,output_bytes,stream));
                dory::linear_k_prepare(stream,nt,width,x,scratch,mode,side,true);
                for(int step=0;step<2;++step) {
                    const int part=reversed?1-step:step;
                    const bool is_packed=(layouts&(1<<part))!=0;
                    dory::linear_k_prepared(stream,nt,width,rows[part],types[part],
                        is_packed?packed[part]:raw[part],out+16+offsets[part],scratch,stride,is_packed);
                }
                check_identical(stream,out,expected,"Shared mixed K preparation changed output or gaps");
                ++cases;
            }
        }
    for(void *pointer:{static_cast<void *>(raw[0]),static_cast<void *>(raw[1]),
        static_cast<void *>(packed[0]),static_cast<void *>(packed[1]),
        static_cast<void *>(x),static_cast<void *>(side),static_cast<void *>(out)}) checked(cudaFree(pointer));
    return cases;
}
} // namespace

int main(int argc,char **argv) {
    try {
        checked(cudaSetDevice(argc>1?std::atoi(argv[1]):0));
        cudaStream_t stream; checked(cudaStreamCreate(&stream));
        cublasHandle_t blas;
        if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS || cublasSetStream(blas,stream)!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Could not create cuBLAS check handle");
        void *scratch; checked(cudaMalloc(&scratch,96*1024*1024));
        std::mt19937 random(391721);
        int projections=0,formats=0;
        for(int type:{12,14}) for(auto shape:{std::pair<int,int>{256,32},{512,64},{3072,544},{12288,32}}) {
            const int width=shape.first,rows=shape.second,maxnt=width==256?512:68,stride=rows+64;
            const int count=width*rows;
            const auto raw=make_weights(width,rows,type,random);
            const auto reference=reference_decode(raw,type);
            unsigned char *device_raw,*device_packed;
            float *device_x,*device_side,*device_out,*device_single,*device_decoded;
            __half *device_half;
            checked(cudaMalloc(&device_raw,raw.size()));
            const size_t packed_bytes=dory::packed_k_bytes(width,rows,type);
            if(packed_bytes!=size_t(count/256)*(type==12?148:210))
                throw std::runtime_error("Unexpected packed K storage size");
            checked(cudaMalloc(&device_packed,packed_bytes));
            checked(cudaMalloc(&device_x,size_t(maxnt)*width*4));
            checked(cudaMalloc(&device_side,size_t(maxnt)*width*4));
            checked(cudaMalloc(&device_out,(size_t(maxnt)*stride+32)*4));
            checked(cudaMalloc(&device_single,size_t(maxnt)*rows*4));
            checked(cudaMalloc(&device_decoded,size_t(count)*4));
            checked(cudaMalloc(&device_half,size_t(count)*2));
            checked(cudaMemcpyAsync(device_raw,raw.data(),raw.size(),cudaMemcpyHostToDevice,stream));
            dory::pack_k_linear(stream,width,rows,type,device_raw,device_packed);
            dory::expand_k_linear(stream,width,rows,type,device_raw,device_half);
            const int embed_rows=std::min(rows,512);
            dory::unpack_k_rows(stream,embed_rows,width,type,device_raw,device_decoded);
            checked(cudaStreamSynchronize(stream));
            std::vector<__half> expanded(count);
            std::vector<float> decoded(embed_rows*width);
            std::vector<unsigned char> unchanged(raw.size());
            checked(cudaMemcpy(unchanged.data(),device_raw,unchanged.size(),cudaMemcpyDeviceToHost));
            if(unchanged!=raw) throw std::runtime_error("K packing modified original GGUF blocks");
            checked(cudaMemcpy(expanded.data(),device_half,size_t(count)*2,cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(decoded.data(),device_decoded,decoded.size()*4,cudaMemcpyDeviceToHost));
            if(std::memcmp(decoded.data(),reference.data(),decoded.size()*4))
                throw std::runtime_error("Raw K-quant embedding decode differs from scalar GGUF definition");
            for(int index=0;index<count;++index)
                if(__half_as_ushort(expanded[index])!=halfbits(reference[index]))
                    throw std::runtime_error("Raw K-quant FP16 expansion differs from scalar GGUF definition");
            dory::expand_k_linear(stream,width,rows,type,device_packed,device_half,true);
            checked(cudaStreamSynchronize(stream));
            std::vector<__half> packed_expanded(count);
            checked(cudaMemcpy(packed_expanded.data(),device_half,size_t(count)*2,cudaMemcpyDeviceToHost));
            if(std::memcmp(expanded.data(),packed_expanded.data(),size_t(count)*2))
                throw std::runtime_error("Packed K-quant FP16 expansion differs from raw");
            ++formats;
            std::vector<float> inputs(size_t(maxnt)*width),side(inputs.size());
            for(auto &value:inputs) value=float(int(random()%2001)-1000)/719.f;
            for(auto &value:side) value=float(int(random()%2001)-1000)/911.f;
            for(int i=0;i<32;++i) inputs[i]=side[i]=0.f;
            checked(cudaMemcpyAsync(device_x,inputs.data(),inputs.size()*4,cudaMemcpyHostToDevice,stream));
            checked(cudaMemcpyAsync(device_side,side.data(),side.size()*4,cudaMemcpyHostToDevice,stream));
            for(auto mode:{dory::Activation::plain,dory::Activation::add,dory::Activation::adapter,dory::Activation::squared_relu}) {
                std::vector<int> lengths={1,2,3,4,5,6,7,8,9,16,17,68};
                if(width==256 && mode==dory::Activation::plain) lengths.push_back(512);
                for(int nt:lengths) {
                    checked(cudaMemsetAsync(device_out,0xa5,(size_t(maxnt)*stride+32)*4,stream));
                    dory::linear_k(stream,blas,nt,width,rows,type,device_raw,device_x,device_out+16,
                                   scratch,nullptr,mode,device_side,true,stride);
                    for(int token=0;token<nt;++token)
                        dory::linear_k(stream,blas,1,width,rows,type,device_raw,device_x+token*width,
                            device_single+token*rows,scratch,nullptr,mode,
                            mode==dory::Activation::add?device_side+token*width:device_side,true);
                    checked(cudaStreamSynchronize(stream));
                    std::vector<float> values(size_t(maxnt)*stride+32),singles(size_t(nt)*rows);
                    checked(cudaMemcpy(values.data(),device_out,values.size()*4,cudaMemcpyDeviceToHost));
                    checked(cudaMemcpy(singles.data(),device_single,singles.size()*4,cudaMemcpyDeviceToHost));
                    for(int token=0;token<nt;++token)
                        if(std::memcmp(values.data()+16+token*stride,singles.data()+token*rows,rows*4))
                            throw std::runtime_error("K-quant verification changed single-token reduction order");
                    check_sentinels(values,rows,stride,nt);
                    check_scalar_dot(reference,inputs,side,values,width,rows,stride,nt,mode,false,type);
                    ++projections;
                    checked(cudaMemsetAsync(device_out,0xa5,values.size()*4,stream));
                    dory::linear_k(stream,blas,nt,width,rows,type,device_packed,device_x,device_out+16,
                        scratch,nullptr,mode,device_side,true,stride,true);
                    check_identical(stream,device_out,values,"Packed K verification differs from raw");
                    ++projections;
                    for(bool need_sums:{true,false}) {
                        if(!need_sums && type==12) continue;
                        // Poison stale data so Q6 cannot accidentally rely on sums
                        // left by the preceding full preparation.
                        if(!need_sums) checked(cudaMemsetAsync(scratch,0xa5,size_t(nt)*width*2,stream));
                        dory::linear_k_prepare(stream,nt,width,device_x,scratch,mode,device_side,need_sums);
                        for(bool packed:{false,true}) {
                            checked(cudaMemsetAsync(device_out,0xa5,values.size()*4,stream));
                            dory::linear_k_prepared(stream,nt,width,rows,type,
                                packed?device_packed:device_raw,device_out+16,scratch,stride,packed);
                            check_identical(stream,device_out,values,
                                "Prepared K verification or sum-free Q6 differs from raw");
                            ++projections;
                        }
                    }
                }
                for(int nt:{9,17}) {
                    std::vector<float> baseline;
                    for(bool packed:{false,true}) for(bool cached:{false,true}) {
                        checked(cudaMemsetAsync(device_out,0xa5,(size_t(maxnt)*stride+32)*4,stream));
                        dory::linear_k(stream,blas,nt,width,rows,type,packed?device_packed:device_raw,
                            device_x,device_out+16,scratch,cached?device_half:nullptr,mode,device_side,false,stride,packed);
                        checked(cudaStreamSynchronize(stream));
                        std::vector<float> values(size_t(maxnt)*stride+32);
                        checked(cudaMemcpy(values.data(),device_out,values.size()*4,cudaMemcpyDeviceToHost));
                        check_sentinels(values,rows,stride,nt);
                        check_prefill_operands(reference,inputs,side,width,rows,nt,mode,scratch,device_half,type,cached);
                        check_scalar_dot(reference,inputs,side,values,width,rows,stride,nt,mode,true,type,cached);
                        if(!baseline.empty() && std::memcmp(values.data(),baseline.data(),values.size()*4))
                            throw std::runtime_error("Packed K-quant or prefill cache changed projection output");
                        if(baseline.empty()) baseline=std::move(values);
                        ++projections;
                    }
                }
            }
            for(void *pointer:{static_cast<void *>(device_raw),static_cast<void *>(device_packed),static_cast<void *>(device_x),
                static_cast<void *>(device_side),static_cast<void *>(device_out),static_cast<void *>(device_single),
                static_cast<void *>(device_decoded),static_cast<void *>(device_half)}) checked(cudaFree(pointer));
            std::printf("K-quant type %d shape %d x %d passed\n",type,width,rows);
            const auto &errors=prefill_errors.at({type,width});
            std::printf("  FP16 operand checks=%d, reference dots=%d, max error/gamma_bound=%.9g, "
                        "max error/sum_abs=%.9g, max absolute error=%.9g\n",
                errors.operand_checks,errors.dots,errors.max_bound_fraction,
                errors.max_relative_error,errors.max_absolute_error);
        }
        const int shared_cases=check_shared_mixed(stream,blas,scratch,random);
        projections+=shared_cases;
        std::printf("Shared mixed Q4_K/Q6_K preparation passed: %d projection cases\n",shared_cases);
        checked(cudaFree(scratch)); cublasDestroy(blas); checked(cudaStreamDestroy(stream));
        std::printf("K-quant checks passed: %d format/shape cases, %d projection cases\n",formats,projections);
        return 0;
    } catch(const std::exception &error) {
        std::fprintf(stderr,"K-quant check failed: %s\n",error.what()); return 1;
    }
}
