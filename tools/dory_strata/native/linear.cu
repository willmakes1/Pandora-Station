// Dory 2.0 Q8_0 and Q4_0 projections. All pointers are device pointers. Scratch and
// weights belong to the calling engine and live across CUDA graph replays.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "projections.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>
#include <algorithm>

namespace dory {
namespace {

using byte_t = signed char;
constexpr int group = 32;
constexpr int threads = 128;

// GGUF stores each 32 signed bytes behind an interleaved FP16 scale.
// Split once at load time, without changing the numerical values or size.
// The result is a contiguous [out,in] byte matrix, then [out,in/32] scales.
__global__ void pack_blocks(const unsigned short * __restrict__ src,
                            unsigned short * __restrict__ dst,
                            unsigned short * __restrict__ scales, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int b = i / 16;
    dst[i] = src[i + b + 1];
    if ((i & 15) == 0) scales[b] = src[i + b];
}

// Apply an element-wise transform just before the conversion that already
// reads every activation. Keep the intermediate in FP32 as in the old kernels.
template<Activation mode>
__device__ __forceinline__ float input_value(const float *x, const float *side, int i) {
    float v=x[i];
    if constexpr (mode == Activation::add) return v + side[i];
    if constexpr (mode == Activation::adapter) return v * side[i % 256];
    if constexpr (mode == Activation::squared_relu) {
        v=fmaxf(v,0.f); return v*v;
    }
    return v;
}

// One warp quantizes one input group. An input vector is shared by all
// output rows. Keep its scale rounded to FP16, consistent with Q8_1.
template<Activation mode>
__global__ void quantize_vector(const float * __restrict__ x, byte_t * __restrict__ quant,
                                float * __restrict__ scales, int width, const float *side) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const float v = input_value<mode>(x,side,i);
    float peak = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
    const float d = peak / 127.f;
    quant[i] = d > 0.f ? static_cast<byte_t>(roundf(v / d)) : 0;
    if ((i & 31) == 0) scales[i / group] = __half2float(__float2half_rn(d));
}

// One warp owns a weight row. Decode, verification and short prefixes use
// the same register-resident weights and follow the single-token dot order.
// For the 4/8 specializations nt is the tile capacity, active is the actual
// input count. Do not round the input allocation or store padded output rows.
template<int width, int nt>
__global__ void matvec(const byte_t * __restrict__ w, const __half * __restrict__ ws,
                       const byte_t * __restrict__ x, const float * __restrict__ xs,
                       float * __restrict__ dst, int rows, int active) {
    using pack_t = std::conditional_t<width == 256, int2, int4>;
    constexpr int chunk = sizeof(pack_t);
    constexpr int iters = width / (32 * chunk);
    static_assert(width % (32 * chunk) == 0, "incomplete vector tile");
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    float result[nt] = {};
    // Larger token tiles already have independent accumulators. Avoid
    // unrolling many columns into registers and spilling to local memory.
    constexpr int unroll_steps = nt <= 2 ? 3 : (nt == 4 ? 2 : 1);
    #pragma unroll unroll_steps
    for (int step = 0; step < iters; ++step) {
        const int col = (step * 32 + lane) * chunk;
        const int offset = row * width + col;
        const pack_t a = *reinterpret_cast<const pack_t *>(w + offset);
        const float weight_scale = __half2float(ws[offset / group]);
        #pragma unroll
        for (int t = 0; t < nt; ++t) {
            if constexpr (nt > 2) {
                if (t >= active) continue;
            }
            const int i = t * width + col;
            const pack_t b = *reinterpret_cast<const pack_t *>(x + i);
            int dot = __dp4a(a.x, b.x, 0);
            dot = __dp4a(a.y, b.y, dot);
            if constexpr (chunk == 16) {
                dot = __dp4a(a.z, b.z, dot);
                dot = __dp4a(a.w, b.w, dot);
            }
            const float scale = weight_scale * xs[i / group];
            result[t] = fmaf(float(dot), scale, result[t]);
        }
    }
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        #pragma unroll
        for (int t = 0; t < nt; ++t)
            result[t] += __shfl_down_sync(0xffffffffu, result[t], offset);
    }
    #pragma unroll
    for (int t = 0; t < nt; ++t) {
        if constexpr (nt > 2) {
            if (t >= active) continue;
        }
        if (lane == 0) dst[t * rows + row] = result[t];
    }
}

template<Activation mode>
__global__ void half_inputs(const float *x, __half2 *out, int pairs, const float *side) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) out[i] = __floats2half2_rn(input_value<mode>(x,side,2*i),input_value<mode>(x,side,2*i+1));
}

// Sixteen warps split K for one 16-row tile. Each warp keeps the two
// 16-element halves of its Q8 group separate. Those are exactly the partial
// sums of lanes 2*warp and 2*warp+1 in the DP4A path, with the same fmaf order.
// The final warp reduction also follows DP4A's lane order. This matters when
// verification must reproduce the single-token decoder over many layers.
template<int width>
__global__ void matmul_few(const byte_t * __restrict__ w, const __half * __restrict__ ws,
                           const byte_t * __restrict__ x, const float * __restrict__ xs,
                           float * __restrict__ dst, int rows, int active) {
    constexpr int splits = 16;
    // Padding makes the final 32-lane gather use distinct shared-memory banks.
    __shared__ float sums[splits][2][16 * 8 + 1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int r = lane / 4, c = lane % 4;
    const int first = blockIdx.x * 16;
    float total[2][4] = {};
    #pragma unroll 2
    for (int b = warp; b < width / group; b += splits) {
        const int col = b * group + c * 4;
        const int a0 = *reinterpret_cast<const int *>(w + (first + r) * width + col);
        const int a1 = *reinterpret_cast<const int *>(w + (first + r + 8) * width + col);
        const int a2 = *reinterpret_cast<const int *>(w + (first + r) * width + col + 16);
        const int a3 = *reinterpret_cast<const int *>(w + (first + r + 8) * width + col + 16);
        const int b0 = r < active ? *reinterpret_cast<const int *>(x + r * width + col) : 0;
        const int b1 = r < active ? *reinterpret_cast<const int *>(x + r * width + col + 16) : 0;
        int dot[2][4] = {};
#if __CUDA_ARCH__ >= 800
        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
            : "=r"(dot[0][0]), "=r"(dot[0][1]), "=r"(dot[0][2]), "=r"(dot[0][3])
            : "r"(a0), "r"(a1), "r"(b0), "r"(0));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
            : "=r"(dot[1][0]), "=r"(dot[1][1]), "=r"(dot[1][2]), "=r"(dot[1][3])
            : "r"(a2), "r"(a3), "r"(b1), "r"(0));
#else
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1}, {%2}, {%3}, {%0,%1};"
            : "+r"(dot[0][0]), "+r"(dot[0][1]) : "r"(a0), "r"(b0));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1}, {%2}, {%3}, {%0,%1};"
            : "+r"(dot[0][2]), "+r"(dot[0][3]) : "r"(a1), "r"(b0));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1}, {%2}, {%3}, {%0,%1};"
            : "+r"(dot[1][0]), "+r"(dot[1][1]) : "r"(a2), "r"(b1));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1}, {%2}, {%3}, {%0,%1};"
            : "+r"(dot[1][2]), "+r"(dot[1][3]) : "r"(a3), "r"(b1));
#endif
        const float s0 = __half2float(ws[(first + r) * (width / group) + b]);
        const float s1 = __half2float(ws[(first + r + 8) * (width / group) + b]);
        const float t0 = 2*c < active ? xs[(2*c) * (width / group) + b] : 0.f;
        const float t1 = 2*c+1 < active ? xs[(2*c+1) * (width / group) + b] : 0.f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            total[half][0] = fmaf(float(dot[half][0]), s0 * t0, total[half][0]);
            total[half][1] = fmaf(float(dot[half][1]), s0 * t1, total[half][1]);
            total[half][2] = fmaf(float(dot[half][2]), s1 * t0, total[half][2]);
            total[half][3] = fmaf(float(dot[half][3]), s1 * t1, total[half][3]);
        }
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        sums[warp][half][r * 8 + 2*c] = total[half][0];
        sums[warp][half][r * 8 + 2*c+1] = total[half][1];
        sums[warp][half][(r+8) * 8 + 2*c] = total[half][2];
        sums[warp][half][(r+8) * 8 + 2*c+1] = total[half][3];
    }
    __syncthreads();
    for (int token = 0; token < active; ++token) {
        float value = sums[lane/2][lane%2][warp * 8 + token];
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            value += __shfl_down_sync(0xffffffffu,value,offset);
        if (lane == 0) dst[token * rows + first + warp] = value;
    }
}

void launch_matmul_few(cudaStream_t stream, int width, int rows, const byte_t *w,
                       const __half *ws, float *out, void *scratch, int active) {
    const int n = active * width;
    auto q = static_cast<byte_t *>(scratch);
    auto d = reinterpret_cast<float *>(q + n);
    if (width == 3072)
        matmul_few<3072><<<rows / 16, 512, 0, stream>>>(w, ws, q, d, out, rows, active);
    else if (width == 12288)
        matmul_few<12288><<<rows / 16, 512, 0, stream>>>(w, ws, q, d, out, rows, active);
}

template<Activation mode>
void convert(cudaStream_t stream, int nt, int width, const float *x, const float *side, void *scratch) {
    const int n=nt*width;
    if (nt<=8) {
        auto q=static_cast<byte_t*>(scratch);
        auto scales=reinterpret_cast<float*>(q+n);
        quantize_vector<mode><<<n/threads,threads,0,stream>>>(x,q,scales,n,side);
    } else {
        half_inputs<mode><<<(n/2+255)/256,256,0,stream>>>(x,static_cast<__half2*>(scratch),n/2,side);
    }
}

template<int nt>
void launch_matvec(cudaStream_t stream, int in_dim, int rows, const byte_t *w,
                   const __half *ws, float *out, void *scratch, int active) {
    const int n = active * in_dim;
    auto q = static_cast<byte_t *>(scratch);
    auto d = reinterpret_cast<float *>(q + n);
    const int warps = rows <= 512 ? 2 : 4;
    const int grid = rows / warps;
    switch (in_dim) {
        case 256:   matvec<256, nt>  <<<grid, warps * 32, 0, stream>>>(w, ws, q, d, out, rows, active); break;
        case 512:   matvec<512, nt>  <<<grid, warps * 32, 0, stream>>>(w, ws, q, d, out, rows, active); break;
        case 3072:  matvec<3072, nt> <<<grid, warps * 32, 0, stream>>>(w, ws, q, d, out, rows, active); break;
        case 12288: matvec<12288, nt><<<grid, warps * 32, 0, stream>>>(w, ws, q, d, out, rows, active); break;
    }
}

__global__ void half_weights(const char4 * __restrict__ w, const __half * __restrict__ scales,
                             uint2 * __restrict__ out, int quads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= quads) return;
    const char4 bytes = w[i];
    const __half2 d = __half2half2(scales[i / 8]);
    const __half2 a=__hmul2(__floats2half2_rn(float(bytes.x),float(bytes.y)),d);
    const __half2 b=__hmul2(__floats2half2_rn(float(bytes.z),float(bytes.w)),d);
    out[i]=make_uint2(__half_as_ushort(a.x) | (unsigned(__half_as_ushort(a.y))<<16),
                      __half_as_ushort(b.x) | (unsigned(__half_as_ushort(b.y))<<16));
}

void check_shape(int in_dim, int out_dim) {
    if ((in_dim != 256 && in_dim != 512 && in_dim != 3072 && in_dim != 12288)
            || out_dim <= 0 || out_dim > 131072 || (out_dim & 31))
        throw std::invalid_argument("Unsupported Dory projection shape");
}

} // namespace

void pack_linear(cudaStream_t stream, int in_dim, int out_dim, const void *raw, void *packed) {
    check_shape(in_dim, out_dim);
    if (!raw || !packed || raw == packed) throw std::invalid_argument("Invalid Dory projection buffers");
    const int pairs = in_dim * out_dim / 2;
    auto dst = static_cast<unsigned short *>(packed);
    pack_blocks<<<(pairs + 255) / 256, 256, 0, stream>>>(
        static_cast<const unsigned short *>(raw), dst, dst + pairs, pairs);
}

void expand_linear(cudaStream_t stream, int in_dim, int out_dim, const void *weight, void *expanded) {
    check_shape(in_dim,out_dim);
    const int n=in_dim*out_dim;
    auto scales=reinterpret_cast<const __half*>(static_cast<const byte_t*>(weight)+n);
    half_weights<<<(n/4+255)/256,256,0,stream>>>(static_cast<const char4*>(weight),scales,
                                                 static_cast<uint2*>(expanded),n/4);
}

void linear(cudaStream_t stream, cublasHandle_t handle, int nt, int in_dim, int out_dim,
            const void *weight, const float *x, float *out, void *scratch,
            const void *expanded, Activation mode, const float *side, bool tensor_cores, bool exact) {
    check_shape(in_dim, out_dim);
    if (nt < 1 || nt > 512) throw std::invalid_argument("Invalid Dory projection batch");
    // Wider speculative windows must keep the single-token Q8 arithmetic.
    // Reuse the proven short-batch kernels instead of entering FP16 prefill;
    // each tile preserves per-row dot/reduction order and uses the same stream.
    if (exact && nt > 8) {
        for (int first=0;first<nt;first+=8) {
            const int count=std::min(8,nt-first);
            const float *tile_side=side && mode==Activation::add?side+first*in_dim:side;
            linear(stream,handle,count,in_dim,out_dim,weight,x+first*in_dim,
                   out+first*out_dim,scratch,expanded,mode,tile_side,tensor_cores,true);
        }
        return;
    }
    // Fused projections use the same layout: concatenate all weight rows
    // first, then all corresponding scale rows, in projection order.
    const auto w = static_cast<const byte_t *>(weight);
    const auto scales = reinterpret_cast<const __half *>(w + in_dim * out_dim);
    switch(mode) {
        case Activation::plain: convert<Activation::plain>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::add: convert<Activation::add>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::adapter: convert<Activation::adapter>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::squared_relu: convert<Activation::squared_relu>(stream,nt,in_dim,x,side,scratch); break;
    }
    // Ampere short-batch path. Keep small adapters and one/two-token decode
    // on DP4A: a padded eight-column MMA costs more for those shapes. For
    // three rows the longer reduction pays off, but the wide head does not.
    // Device capability is resolved once by the owning engine, not here.
    if (tensor_cores && nt >= 3 && nt <= 8 && out_dim >= 3072 &&
            (in_dim == 12288 || (in_dim == 3072 && nt >= 4)))
        return launch_matmul_few(stream, in_dim, out_dim, w, scales, out, scratch, nt);
    if (nt == 1) return launch_matvec<1>(stream, in_dim, out_dim, w, scales, out, scratch, nt);
    if (nt == 2) return launch_matvec<2>(stream, in_dim, out_dim, w, scales, out, scratch, nt);
    if (nt <= 4) return launch_matvec<4>(stream, in_dim, out_dim, w, scales, out, scratch, nt);
    if (nt <= 8) return launch_matvec<8>(stream, in_dim, out_dim, w, scales, out, scratch, nt);

    // Up to 12 MiB of inputs and 80 MiB of dequantized weights. Only a
    // single projection is expanded at a time, never the entire model.
    auto inputs = static_cast<__half *>(scratch);
    auto weights = inputs + nt * in_dim;
    const int tile = (80 * 1024 * 1024 / (int(sizeof(__half)) * in_dim)) & ~31;
    const float alpha = 1.f, beta = 0.f;
    // The caller sets the handle's stream and host scalar mode once.
    // Row-major X W^T maps to column-major W^T X with stride out_dim.
    for (int first = 0; first < out_dim; first += tile) {
        const int count = out_dim - first < tile ? out_dim - first : tile;
        const int offset = first * in_dim;
        const int quads = count * in_dim / 4;
        if (!expanded)
            half_weights<<<(quads + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const char4 *>(w + offset), scales + offset / group,
                reinterpret_cast<uint2 *>(weights), quads);
        const auto matrix=expanded ? static_cast<const __half *>(expanded)+offset : weights;
        const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, count, nt, in_dim,
            &alpha, matrix, CUDA_R_16F, in_dim, inputs, CUDA_R_16F, in_dim,
            &beta, out + first, CUDA_R_32F, out_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Dory prefill matrix multiplication failed (" + std::to_string(status) + ")");
    }
}

namespace {

// Keep Q4 storage compact throughout decode: no resident Q8 expansion. Each
// group stores q[0:16] in the low nibbles and q[16:32] in the high nibbles.
__host__ __device__ inline void q4_group(const unsigned short *raw, unsigned short &scale,
                                        unsigned char *nibbles) {
    const float source_scale=__half2float(__ushort_as_half(raw[0]));
    const auto values=reinterpret_cast<const signed char *>(raw+1);
    int signed_peak=0;
    for(int i=0;i<32;++i) {
        const int value=values[i];
        if(abs(value)>abs(signed_peak)) signed_peak=value;
    }
    const float d=float(signed_peak)*source_scale/-8.f;
    scale=__half_as_ushort(__float2half_rn(d));
    // The Q8 scale cancels when computing Q4 coefficients. Integer ratios
    // implement floor(8.5 - 8*q/signed_peak) exactly, including ties, so host
    // and GPU startup conversion cannot diverge due to fused operations.
    const int peak=abs(signed_peak),sign=signed_peak<0?-1:1;
    for(int i=0;i<16;++i) {
        int a=peak?(17*peak-16*int(values[i])*sign)/(2*peak):8;
        int b=peak?(17*peak-16*int(values[i+16])*sign)/(2*peak):8;
        a=a<0?0:(a>15?15:a); b=b<0?0:(b>15?15:b);
        nibbles[i]=static_cast<unsigned char>(a|(b<<4));
    }
}

template<bool raw_output>
__global__ void q4_convert_blocks(const unsigned short *src,unsigned char *dst,int groups) {
    const int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=groups) return;
    unsigned char values[16]; unsigned short scale;
    q4_group(src+b*17,scale,values);
    unsigned char *bytes=dst+(raw_output?b*18+2:b*16);
    for(int i=0;i<16;++i) bytes[i]=values[i];
    auto scales=reinterpret_cast<unsigned short *>(raw_output?dst+b*18:dst+groups*16);
    scales[raw_output?0:b]=scale;
}

__global__ void q4_pack_blocks(const unsigned char *src,unsigned char *dst,int groups) {
    const int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=groups) return;
    for(int i=0;i<16;++i) dst[b*16+i]=src[b*18+2+i];
    reinterpret_cast<unsigned short *>(dst+groups*16)[b]=
        *reinterpret_cast<const unsigned short *>(src+b*18);
}

__device__ __forceinline__ int q4_signed_bytes(unsigned packed) {
    // Toggle the Q4 zero point then sign-extend each nibble independently.
    // Multiplying bit 3 by 31 stays inside each byte, with no cross-byte carry.
    const unsigned nibble=(packed&0x0f0f0f0fu)^0x08080808u;
    return int(nibble|((nibble&0x08080808u)*31u));
}

template<int width,int nt>
__global__ void q4_matvec(const unsigned char * __restrict__ w,const __half * __restrict__ ws,
                          const byte_t * __restrict__ x,const float * __restrict__ xs,
                          float * __restrict__ out,int rows,int active) {
    const int lane=threadIdx.x&31;
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=rows) return;
    float result[nt]={};
    #pragma unroll 1
    for(int b=lane;b<width/32;b+=32) {
        const int index=row*(width/32)+b;
        const uint4 q=*reinterpret_cast<const uint4 *>(w+size_t(index)*16);
        const int4 lo=make_int4(q4_signed_bytes(q.x),q4_signed_bytes(q.y),
                               q4_signed_bytes(q.z),q4_signed_bytes(q.w));
        const int4 hi=make_int4(q4_signed_bytes(q.x>>4),q4_signed_bytes(q.y>>4),
                               q4_signed_bytes(q.z>>4),q4_signed_bytes(q.w>>4));
        const float weight_scale=__half2float(ws[index]);
        #pragma unroll
        for(int t=0;t<nt;++t) {
            if(t>=active) continue;
            const int offset=t*width+b*32;
            const int4 a=*reinterpret_cast<const int4 *>(x+offset);
            const int4 c=*reinterpret_cast<const int4 *>(x+offset+16);
            int dot=__dp4a(lo.x,a.x,0);
            dot=__dp4a(lo.y,a.y,dot); dot=__dp4a(lo.z,a.z,dot); dot=__dp4a(lo.w,a.w,dot);
            dot=__dp4a(hi.x,c.x,dot); dot=__dp4a(hi.y,c.y,dot);
            dot=__dp4a(hi.z,c.z,dot); dot=__dp4a(hi.w,c.w,dot);
            result[t]=fmaf(float(dot),weight_scale*xs[t*(width/32)+b],result[t]);
        }
    }
    #pragma unroll
    for(int step=16;step;step>>=1)
        #pragma unroll
        for(int t=0;t<nt;++t) result[t]+=__shfl_down_sync(0xffffffffu,result[t],step);
    #pragma unroll
    for(int t=0;t<nt;++t) if(t<active && lane==0) out[t*rows+row]=result[t];
}

template<int nt>
void q4_launch_matvec_quantized(cudaStream_t stream,int width,int rows,const unsigned char *w,
                                const __half *scales,const byte_t *x,const float *d,
                                float *out,int active) {
    const int warps=rows<=512?2:4,grid=rows/warps;
    switch(width) {
        case 256: q4_matvec<256,nt><<<grid,warps*32,0,stream>>>(w,scales,x,d,out,rows,active); break;
        case 512: q4_matvec<512,nt><<<grid,warps*32,0,stream>>>(w,scales,x,d,out,rows,active); break;
        case 3072: q4_matvec<3072,nt><<<grid,warps*32,0,stream>>>(w,scales,x,d,out,rows,active); break;
        case 12288: q4_matvec<12288,nt><<<grid,warps*32,0,stream>>>(w,scales,x,d,out,rows,active); break;
    }
}

template<int nt>
void q4_launch_matvec(cudaStream_t stream,int width,int rows,const unsigned char *w,
                      const __half *scales,float *out,void *scratch,int active) {
    auto x=static_cast<byte_t *>(scratch);
    auto d=reinterpret_cast<float *>(x+active*width);
    q4_launch_matvec_quantized<nt>(stream,width,rows,w,scales,x,d,out,active);
}

// Two independent group partitions per warp reproduce the 32-lane DP4A
// reduction. Combine the two 16-element MMA dots as integers before scaling;
// summing their scaled floats would change single-token rounding.
template<int width,int tiles=1>
__global__ void q4_matmul_few(const unsigned char * __restrict__ w,const __half * __restrict__ ws,
                             const byte_t * __restrict__ x,const float * __restrict__ xs,
                             float * __restrict__ out,int active) {
    __shared__ float sums[32][16*8+1];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int r=lane/4,c=lane%4,first=blockIdx.x*16;
    const int first_token=blockIdx.y*(8*tiles);
    float total[2][tiles][4]={};
    #pragma unroll 1
    for(int base=warp;base<width/32;base+=32) {
        #pragma unroll
        for(int part=0;part<2;++part) {
            const int b=base+part*16,col=b*32+c*4;
            const unsigned q0=*reinterpret_cast<const unsigned *>(w+(first+r)*(width/2)+b*16+c*4);
            const unsigned q1=*reinterpret_cast<const unsigned *>(w+(first+r+8)*(width/2)+b*16+c*4);
            const int a0=q4_signed_bytes(q0),a1=q4_signed_bytes(q1);
            const int a2=q4_signed_bytes(q0>>4),a3=q4_signed_bytes(q1>>4);
            const float s0=__half2float(ws[(first+r)*(width/32)+b]);
            const float s1=__half2float(ws[(first+r+8)*(width/32)+b]);
            #pragma unroll
            for(int tile=0;tile<tiles;++tile) {
                const int token=first_token+tile*8+r;
                const int b0=token<active?*reinterpret_cast<const int *>(x+token*width+col):0;
                const int b1=token<active?*reinterpret_cast<const int *>(x+token*width+col+16):0;
                int dot[2][4]={};
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                : "=r"(dot[0][0]), "=r"(dot[0][1]), "=r"(dot[0][2]), "=r"(dot[0][3])
                : "r"(a0), "r"(a1), "r"(b0), "r"(0));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                : "=r"(dot[1][0]), "=r"(dot[1][1]), "=r"(dot[1][2]), "=r"(dot[1][3])
                : "r"(a2), "r"(a3), "r"(b1), "r"(0));
#else
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                : "+r"(dot[0][0]), "+r"(dot[0][1]) : "r"(a0), "r"(b0));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                : "+r"(dot[0][2]), "+r"(dot[0][3]) : "r"(a1), "r"(b0));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                : "+r"(dot[1][0]), "+r"(dot[1][1]) : "r"(a2), "r"(b1));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                : "+r"(dot[1][2]), "+r"(dot[1][3]) : "r"(a3), "r"(b1));
#endif
                const int token0=first_token+tile*8+2*c,token1=token0+1;
                const float t0=token0<active?xs[token0*(width/32)+b]:0.f;
                const float t1=token1<active?xs[token1*(width/32)+b]:0.f;
                total[part][tile][0]=fmaf(float(dot[0][0]+dot[1][0]),s0*t0,total[part][tile][0]);
                total[part][tile][1]=fmaf(float(dot[0][1]+dot[1][1]),s0*t1,total[part][tile][1]);
                total[part][tile][2]=fmaf(float(dot[0][2]+dot[1][2]),s1*t0,total[part][tile][2]);
                total[part][tile][3]=fmaf(float(dot[0][3]+dot[1][3]),s1*t1,total[part][tile][3]);
            }
        }
    }
    #pragma unroll
    for(int tile=0;tile<tiles;++tile) {
        // Reuse one 16.5 KiB reduction buffer, rather than scaling shared
        // memory with token width and reducing device occupancy further.
        if constexpr (tiles>1) __syncthreads();
        #pragma unroll
        for(int part=0;part<2;++part) {
            sums[warp+part*16][r*8+2*c]=total[part][tile][0];
            sums[warp+part*16][r*8+2*c+1]=total[part][tile][1];
            sums[warp+part*16][(r+8)*8+2*c]=total[part][tile][2];
            sums[warp+part*16][(r+8)*8+2*c+1]=total[part][tile][3];
        }
        __syncthreads();
        const int count=min(8,active-first_token-tile*8);
        for(int token=0;token<count;++token) {
            float value=sums[lane][warp*8+token];
            #pragma unroll
            for(int step=16;step;step>>=1) value+=__shfl_down_sync(0xffffffffu,value,step);
            if(lane==0) out[(first_token+tile*8+token)*gridDim.x*16+first+warp]=value;
        }
    }
}

void q4_launch_matmul_quantized(cudaStream_t stream,int width,int rows,const unsigned char *w,
                                const __half *ws,const byte_t *x,const float *d,float *out,int nt) {
    if(width==3072) q4_matmul_few<3072><<<rows/16,512,0,stream>>>(w,ws,x,d,out,nt);
    else if(width==12288) q4_matmul_few<12288><<<rows/16,512,0,stream>>>(w,ws,x,d,out,nt);
}

void q4_launch_matmul_few(cudaStream_t stream,int width,int rows,const unsigned char *w,
                          const __half *ws,float *out,void *scratch,int nt) {
    auto x=static_cast<byte_t *>(scratch);
    auto d=reinterpret_cast<float *>(x+nt*width);
    q4_launch_matmul_quantized(stream,width,rows,w,ws,x,d,out,nt);
}

template<int tiles>
void q4_launch_wide(cudaStream_t stream,int width,int rows,const unsigned char *w,
                     const __half *ws,const byte_t *x,const float *d,float *out,int nt) {
    const dim3 grid(rows/16,(nt+tiles*8-1)/(tiles*8));
    if(width==3072) q4_matmul_few<3072,tiles><<<grid,512,0,stream>>>(w,ws,x,d,out,nt);
    else if(width==12288) q4_matmul_few<12288,tiles><<<grid,512,0,stream>>>(w,ws,x,d,out,nt);
}

template<Activation mode>
void q4_convert_exact(cudaStream_t stream,int nt,int width,const float *x,const float *side,void *scratch) {
    const int n=nt*width;
    auto q=static_cast<byte_t *>(scratch);
    auto scales=reinterpret_cast<float *>(q+n);
    quantize_vector<mode><<<n/threads,threads,0,stream>>>(x,q,scales,n,side);
}

void q4_exact_batch(cudaStream_t stream,int nt,int width,int rows,const void *weight,
                    const float *x,float *out,void *scratch,Activation mode,const float *side,bool tensor_cores) {
    switch(mode) {
        case Activation::plain: q4_convert_exact<Activation::plain>(stream,nt,width,x,side,scratch); break;
        case Activation::add: q4_convert_exact<Activation::add>(stream,nt,width,x,side,scratch); break;
        case Activation::adapter: q4_convert_exact<Activation::adapter>(stream,nt,width,x,side,scratch); break;
        case Activation::squared_relu: q4_convert_exact<Activation::squared_relu>(stream,nt,width,x,side,scratch); break;
    }
    const auto w=static_cast<const unsigned char *>(weight);
    const auto scales=reinterpret_cast<const __half *>(w+size_t(width)*rows/2);
    const auto q=static_cast<const byte_t *>(scratch);
    const auto d=reinterpret_cast<const float *>(q+nt*width);
    int first=0;
    // Sixteen rows reuse weights without the register/occupancy cost of a
    // 32-row tile. Keep the established kernels for small projections/tails.
    if(tensor_cores && rows>=3072 && (width==3072 || width==12288) && nt>=16) {
        first=(nt/16)*16;
        q4_launch_wide<2>(stream,width,rows,w,scales,q,d,out,first);
    }
    for(;first<nt;first+=8) {
        const int count=std::min(8,nt-first);
        const auto inputs=q+first*width;
        const auto input_scales=d+first*(width/32);
        auto output=out+first*rows;
        if(tensor_cores && count>=3 && rows>=3072 && (width==12288 || (width==3072 && count>=4)))
            q4_launch_matmul_quantized(stream,width,rows,w,scales,inputs,input_scales,output,count);
        else if(count==1) q4_launch_matvec_quantized<1>(stream,width,rows,w,scales,inputs,input_scales,output,count);
        else if(count==2) q4_launch_matvec_quantized<2>(stream,width,rows,w,scales,inputs,input_scales,output,count);
        else if(count<=4) q4_launch_matvec_quantized<4>(stream,width,rows,w,scales,inputs,input_scales,output,count);
        else q4_launch_matvec_quantized<8>(stream,width,rows,w,scales,inputs,input_scales,output,count);
    }
}

__global__ void q4_half_weights(const unsigned char *w,const __half *scales,__half *out,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const int b=i/32,part=i%32;
    const unsigned q=w[b*16+part%16];
    const int value=int((q>>(part<16?0:4))&15)-8;
    out[i]=__float2half_rn(float(value)*__half2float(scales[b]));
}

__global__ void q4_unpack_rows(const unsigned char *raw,float *out,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const int b=i/32,part=i%32;
    const unsigned char *block=raw+b*18;
    const auto scale=*reinterpret_cast<const unsigned short *>(block);
    const int value=int((block[2+part%16]>>(part<16?0:4))&15)-8;
    out[i]=float(value)*__half2float(__ushort_as_half(scale));
}

void q4_check_buffers(int in_dim,int out_dim,const void *source,void *dest) {
    check_shape(in_dim,out_dim);
    if(!source || !dest || source==dest)
        throw std::invalid_argument("Invalid Dory Q4 projection buffers");
}

} // namespace

void quantize_q8_q4(cudaStream_t stream,int in_dim,int out_dim,const void *raw,void *packed) {
    q4_check_buffers(in_dim,out_dim,raw,packed);
    const int groups=in_dim*out_dim/32;
    q4_convert_blocks<false><<<(groups+255)/256,256,0,stream>>>(
        static_cast<const unsigned short *>(raw),static_cast<unsigned char *>(packed),groups);
}

void quantize_q8_q4_raw(cudaStream_t stream,int in_dim,int out_dim,const void *source,void *dest) {
    q4_check_buffers(in_dim,out_dim,source,dest);
    const int groups=in_dim*out_dim/32;
    q4_convert_blocks<true><<<(groups+255)/256,256,0,stream>>>(
        static_cast<const unsigned short *>(source),static_cast<unsigned char *>(dest),groups);
}

void quantize_q8_q4_host(int in_dim,int out_dim,const void *source,void *dest) {
    q4_check_buffers(in_dim,out_dim,source,dest);
    const auto src=static_cast<const unsigned short *>(source);
    auto dst=static_cast<unsigned char *>(dest);
    for(int b=0;b<in_dim*out_dim/32;++b) {
        unsigned short scale;
        q4_group(src+b*17,scale,dst+b*18+2);
        *reinterpret_cast<unsigned short *>(dst+b*18)=scale;
    }
}

void pack_q4_linear(cudaStream_t stream,int in_dim,int out_dim,const void *raw,void *packed) {
    q4_check_buffers(in_dim,out_dim,raw,packed);
    const int groups=in_dim*out_dim/32;
    q4_pack_blocks<<<(groups+255)/256,256,0,stream>>>(static_cast<const unsigned char *>(raw),
                                                 static_cast<unsigned char *>(packed),groups);
}

void expand_q4_linear(cudaStream_t stream,int in_dim,int out_dim,const void *weight,void *expanded) {
    q4_check_buffers(in_dim,out_dim,weight,expanded);
    const int count=in_dim*out_dim;
    const auto bytes=static_cast<const unsigned char *>(weight);
    const auto scales=reinterpret_cast<const __half *>(bytes+count/2);
    q4_half_weights<<<(count+255)/256,256,0,stream>>>(bytes,scales,static_cast<__half *>(expanded),count);
}

void unpack_q4_rows(cudaStream_t stream,int nt,int width,const void *raw,float *out) {
    if(nt<1 || nt>512 || width!=3072 || !raw || !out)
        throw std::invalid_argument("Invalid Dory Q4 embedding rows");
    const int count=nt*width;
    q4_unpack_rows<<<(count+255)/256,256,0,stream>>>(static_cast<const unsigned char *>(raw),out,count);
}

void linear_q4(cudaStream_t stream,cublasHandle_t handle,int nt,int in_dim,int out_dim,
               const void *weight,const float *x,float *out,void *scratch,const void *expanded,
               Activation mode,const float *side,bool tensor_cores,bool exact) {
    check_shape(in_dim,out_dim);
    if(nt<1 || nt>512) throw std::invalid_argument("Invalid Dory Q4 projection batch");
    if(!weight || !x || !out || !scratch || (mode!=Activation::plain && mode!=Activation::squared_relu && !side))
        throw std::invalid_argument("Invalid Dory Q4 projection buffers");
    // All speculative lanes use the same Q4/Q8 DP4A reduction as direct decode.
    // The target distribution is unchanged by the number of verification rows.
    if(exact && nt>8) {
        q4_exact_batch(stream,nt,in_dim,out_dim,weight,x,out,scratch,mode,side,tensor_cores);
        return;
    }
    const auto w=static_cast<const unsigned char *>(weight);
    const auto scales=reinterpret_cast<const __half *>(w+size_t(in_dim)*out_dim/2);
    switch(mode) {
        case Activation::plain: convert<Activation::plain>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::add: convert<Activation::add>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::adapter: convert<Activation::adapter>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::squared_relu: convert<Activation::squared_relu>(stream,nt,in_dim,x,side,scratch); break;
    }
    if(tensor_cores && nt>=3 && nt<=8 && out_dim>=3072 &&
            (in_dim==12288 || (in_dim==3072 && nt>=4)))
        return q4_launch_matmul_few(stream,in_dim,out_dim,w,scales,out,scratch,nt);
    if(nt==1) return q4_launch_matvec<1>(stream,in_dim,out_dim,w,scales,out,scratch,nt);
    if(nt==2) return q4_launch_matvec<2>(stream,in_dim,out_dim,w,scales,out,scratch,nt);
    if(nt<=4) return q4_launch_matvec<4>(stream,in_dim,out_dim,w,scales,out,scratch,nt);
    if(nt<=8) return q4_launch_matvec<8>(stream,in_dim,out_dim,w,scales,out,scratch,nt);

    auto inputs=static_cast<__half *>(scratch);
    auto weights=inputs+nt*in_dim;
    const int tile=(80*1024*1024/(int(sizeof(__half))*in_dim))&~31;
    const float alpha=1.f,beta=0.f;
    for(int first=0;first<out_dim;first+=tile) {
        const int rows=std::min(out_dim-first,tile),offset=first*in_dim;
        if(!expanded) q4_half_weights<<<(rows*in_dim+255)/256,256,0,stream>>>(
            w+offset/2,scales+offset/32,weights,rows*in_dim);
        const auto matrix=expanded?static_cast<const __half *>(expanded)+offset:weights;
        const auto status=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,nt,in_dim,
            &alpha,matrix,CUDA_R_16F,in_dim,inputs,CUDA_R_16F,in_dim,&beta,out+first,
            CUDA_R_32F,out_dim,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if(status!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Dory Q4 prefill multiplication failed ("+std::to_string(status)+")");
    }
}

namespace {

// Raw K-quants use the published GGUF layout. Q4_K has eight affine
// 32-value groups in each 144-byte block; Q6_K has sixteen signed 16-value
// groups in each 210-byte block. In particular, a Q6_K V/output projection
// is never requantized to the Q4 format used by its neighboring matrices.
template<int type> constexpr int k_block_bytes=type==12?144:210;

// GPU matrices separate codes and metadata once at load time. Q4_K retains
// all nibble values, expands only its 6-bit scale/minimum metadata to bytes,
// and retains both original binary16 factors (148 bytes per 256 weights).
// Q6_K retains its original 210 bytes, in aligned low/high/scale/d planes.
// Embedding rows stay raw; no second resident weight copy is needed.

__device__ __forceinline__ unsigned k_load4(const unsigned char *p) {
    // Q6_K blocks have only two-byte alignment. Do not issue misaligned
    // 32-bit/vector loads, including on odd-numbered blocks.
    return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
}

__device__ __forceinline__ void k_scale_min(const unsigned char *scales,int group,
                                            int &scale,int &minimum) {
    if(group<4) { scale=scales[group]&63; minimum=scales[group+4]&63; }
    else {
        scale=(scales[group+4]&15)|((scales[group-4]>>6)<<4);
        minimum=(scales[group+4]>>4)|((scales[group]>>6)<<4);
    }
}

__device__ __forceinline__ int k_q6_bytes(unsigned low,unsigned high,int low_shift,int high_shift) {
    const unsigned codes=((low>>low_shift)&0x0f0f0f0fu)|(((high>>high_shift)&0x03030303u)<<4);
    const unsigned signed_codes=codes^0x20202020u;
    return int(signed_codes|((signed_codes&0x20202020u)*7u));
}

template<int type>
__device__ __forceinline__ float k_value(const unsigned char *raw,int index) {
    const auto block=raw+size_t(index/256)*k_block_bytes<type>;
    const int part=index%256;
    if constexpr(type==12) {
        const int group=part/32;
        int scale,minimum; k_scale_min(block+4,group,scale,minimum);
        const unsigned code=(block[16+(group/2)*32+part%32]>>(4*(group&1)))&15;
        const float d=__half2float(*reinterpret_cast<const __half *>(block))*float(scale);
        const float m=__half2float(*reinterpret_cast<const __half *>(block+2))*float(minimum);
        return __fsub_rn(__fmul_rn(d,float(code)),m);
    } else {
        const int half=part/128,quarter=(part%128)/32,lane=part%32;
        const int low=block[half*64+(quarter&1)*32+lane]>>(4*(quarter/2));
        const int high=block[128+half*32+lane]>>(2*quarter);
        const int code=((low&15)|((high&3)<<4))-32;
        const int scale=static_cast<signed char>(block[192+part/16]);
        const float d=__half2float(*reinterpret_cast<const __half *>(block+208))*float(scale);
        return __fmul_rn(d,float(code));
    }
}

template<int type>
__global__ void k_pack(const unsigned char *raw,unsigned char *packed,int blocks) {
    const int group=blockIdx.x*blockDim.x+threadIdx.x;
    if(group>=blocks*8) return;
    const int b=group/8,local=group%8;
    const auto src=raw+size_t(b)*k_block_bytes<type>;
    if constexpr(type==12) {
        const auto codes=src+16+(local/2)*32;
        const int shift=4*(local&1);
        #pragma unroll
        for(int i=0;i<16;++i)
            packed[size_t(group)*16+i]=((codes[i]>>shift)&15)|(((codes[i+16]>>shift)&15)<<4);
        int scale,minimum; k_scale_min(src+4,local,scale,minimum);
        packed[size_t(blocks)*128+group]=static_cast<unsigned char>(scale);
        packed[size_t(blocks)*136+group]=static_cast<unsigned char>(minimum);
        if(local==0) {
            auto factors=reinterpret_cast<unsigned short *>(packed+size_t(blocks)*144);
            factors[2*b]=*reinterpret_cast<const unsigned short *>(src);
            factors[2*b+1]=*reinterpret_cast<const unsigned short *>(src+2);
        }
    } else {
        #pragma unroll
        for(int i=0;i<16;++i) packed[size_t(b)*128+local*16+i]=src[local*16+i];
        #pragma unroll
        for(int i=0;i<8;++i) packed[size_t(blocks)*128+size_t(b)*64+local*8+i]=src[128+local*8+i];
        packed[size_t(blocks)*192+2*group]=src[192+local*2];
        packed[size_t(blocks)*192+2*group+1]=src[193+local*2];
        if(local==0)
            reinterpret_cast<unsigned short *>(packed+size_t(blocks)*208)[b]=
                *reinterpret_cast<const unsigned short *>(src+208);
    }
}

template<int type>
__device__ __forceinline__ float k_packed_value(const unsigned char *packed,int index,int blocks) {
    const int b=index/256,part=index%256;
    if constexpr(type==12) {
        const int g=part/32,lane=part%32;
        const unsigned code=(packed[size_t(b)*128+g*16+lane%16]>>(lane<16?0:4))&15;
        const auto factors=reinterpret_cast<const __half *>(packed+size_t(blocks)*144);
        const float d=__half2float(factors[2*b])*float(packed[size_t(blocks)*128+b*8+g]);
        const float m=__half2float(factors[2*b+1])*float(packed[size_t(blocks)*136+b*8+g]);
        return __fsub_rn(__fmul_rn(d,float(code)),m);
    } else {
        const int half=part/128,quarter=(part%128)/32,lane=part%32;
        const unsigned low=packed[size_t(b)*128+half*64+(quarter&1)*32+lane]>>(4*(quarter/2));
        const unsigned high=packed[size_t(blocks)*128+size_t(b)*64+half*32+lane]>>(2*quarter);
        const int code=((low&15)|((high&3)<<4))-32;
        const int scale=static_cast<signed char>(packed[size_t(blocks)*192+b*16+part/16]);
        const auto factors=reinterpret_cast<const __half *>(packed+size_t(blocks)*208);
        return __fmul_rn(__half2float(factors[b])*float(scale),float(code));
    }
}

// Activation sums are shared across output rows. Q4_K's affine minimum
// therefore costs one multiply per group rather than eight extra DP4As.
template<Activation mode,bool need_sums>
__global__ void k_quantize_vector(const float *x,byte_t *quant,float *scales,int *sums,
                                   int count,const float *side) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const float value=input_value<mode>(x,side,i);
    float peak=fabsf(value);
    #pragma unroll
    for(int offset=16;offset;offset>>=1)
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,offset));
    const float d=peak/127.f;
    const byte_t q=d>0.f?static_cast<byte_t>(roundf(value/d)):0;
    quant[i]=q;
    if constexpr(need_sums) {
        int sum=int(q);
        #pragma unroll
        for(int offset=16;offset;offset>>=1)
            sum+=__shfl_down_sync(0xffffffffu,sum,offset);
        if((i&31)==0) sums[i/32]=sum;
    }
    if((i&31)==0) scales[i/32]=__half2float(__float2half_rn(d));
}

template<int type,int width,int nt,bool packed=false,bool full=false>
__global__ void k_matvec(const unsigned char * __restrict__ raw,const byte_t * __restrict__ x,
                         const float * __restrict__ xs,const int * __restrict__ sums,
                         float * __restrict__ out,int rows,int active,int stride) {
    const int lane=threadIdx.x&31;
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=rows) return;
    const int first=blockIdx.y*nt;
    const int blocks=rows*(width/256);
    float result[nt]={};
    #pragma unroll 1
    for(int group=lane;group<width/32;group+=32) {
        const auto block=raw+(size_t(row)*(width/256)+group/8)*k_block_bytes<type>;
        int weights[8];
        float scale0,scale1=0.f,minimum=0.f;
        if constexpr(packed && type==12) {
            const int b=row*(width/256)+group/8,local=group%8;
            const uint4 a=*reinterpret_cast<const uint4 *>(raw+size_t(b)*128+local*16);
            weights[0]=int(a.x&0x0f0f0f0fu); weights[1]=int(a.y&0x0f0f0f0fu);
            weights[2]=int(a.z&0x0f0f0f0fu); weights[3]=int(a.w&0x0f0f0f0fu);
            weights[4]=int((a.x>>4)&0x0f0f0f0fu); weights[5]=int((a.y>>4)&0x0f0f0f0fu);
            weights[6]=int((a.z>>4)&0x0f0f0f0fu); weights[7]=int((a.w>>4)&0x0f0f0f0fu);
            const auto factors=reinterpret_cast<const __half *>(raw+size_t(blocks)*144);
            scale0=__half2float(factors[2*b])*float(raw[size_t(blocks)*128+b*8+local]);
            minimum=__half2float(factors[2*b+1])*float(raw[size_t(blocks)*136+b*8+local]);
        } else if constexpr(packed && type==14) {
            const int b=row*(width/256)+group/8,local=group%8,half=local/4,quarter=local%4;
            const auto low=reinterpret_cast<const uint4 *>(raw+size_t(b)*128+half*64+(quarter&1)*32);
            const auto high=reinterpret_cast<const uint4 *>(raw+size_t(blocks)*128+size_t(b)*64+half*32);
            const uint4 a=low[0],b1=low[1],c=high[0],d1=high[1];
            const int ls=4*(quarter/2),hs=2*quarter;
            weights[0]=k_q6_bytes(a.x,c.x,ls,hs); weights[1]=k_q6_bytes(a.y,c.y,ls,hs);
            weights[2]=k_q6_bytes(a.z,c.z,ls,hs); weights[3]=k_q6_bytes(a.w,c.w,ls,hs);
            weights[4]=k_q6_bytes(b1.x,d1.x,ls,hs); weights[5]=k_q6_bytes(b1.y,d1.y,ls,hs);
            weights[6]=k_q6_bytes(b1.z,d1.z,ls,hs); weights[7]=k_q6_bytes(b1.w,d1.w,ls,hs);
            const float d=__half2float(reinterpret_cast<const __half *>(raw+size_t(blocks)*208)[b]);
            scale0=d*float(static_cast<signed char>(raw[size_t(blocks)*192+b*16+local*2]));
            scale1=d*float(static_cast<signed char>(raw[size_t(blocks)*192+b*16+local*2+1]));
        } else if constexpr(type==12) {
            const int local=group%8,shift=4*(local&1);
            const auto codes=block+16+(local/2)*32;
            const uint4 a=*reinterpret_cast<const uint4 *>(codes);
            const uint4 b=*reinterpret_cast<const uint4 *>(codes+16);
            weights[0]=int((a.x>>shift)&0x0f0f0f0fu);
            weights[1]=int((a.y>>shift)&0x0f0f0f0fu);
            weights[2]=int((a.z>>shift)&0x0f0f0f0fu);
            weights[3]=int((a.w>>shift)&0x0f0f0f0fu);
            weights[4]=int((b.x>>shift)&0x0f0f0f0fu);
            weights[5]=int((b.y>>shift)&0x0f0f0f0fu);
            weights[6]=int((b.z>>shift)&0x0f0f0f0fu);
            weights[7]=int((b.w>>shift)&0x0f0f0f0fu);
            int scale,min; k_scale_min(block+4,local,scale,min);
            scale0=__half2float(*reinterpret_cast<const __half *>(block))*float(scale);
            minimum=__half2float(*reinterpret_cast<const __half *>(block+2))*float(min);
        } else {
            const int local=group%8,half=local/4,quarter=local%4;
            const auto low=block+half*64+(quarter&1)*32;
            const auto high=block+128+half*32;
            #pragma unroll
            for(int i=0;i<8;++i)
                weights[i]=k_q6_bytes(k_load4(low+i*4),k_load4(high+i*4),4*(quarter/2),2*quarter);
            const float d=__half2float(*reinterpret_cast<const __half *>(block+208));
            scale0=d*float(static_cast<signed char>(block[192+local*2]));
            scale1=d*float(static_cast<signed char>(block[193+local*2]));
        }
        #pragma unroll
        for(int t=0;t<nt;++t) {
            if constexpr(!full) { if(first+t>=active) continue; }
            const int offset=(first+t)*width+group*32;
            const int4 a=*reinterpret_cast<const int4 *>(x+offset);
            const int4 b=*reinterpret_cast<const int4 *>(x+offset+16);
            int dot0=__dp4a(weights[0],a.x,0);
            dot0=__dp4a(weights[1],a.y,dot0); dot0=__dp4a(weights[2],a.z,dot0);
            dot0=__dp4a(weights[3],a.w,dot0);
            int dot1=__dp4a(weights[4],b.x,0);
            dot1=__dp4a(weights[5],b.y,dot1); dot1=__dp4a(weights[6],b.z,dot1);
            dot1=__dp4a(weights[7],b.w,dot1);
            const int scale_index=(first+t)*(width/32)+group;
            const float d=xs[scale_index];
            if constexpr(type==12) {
                result[t]=fmaf(float(dot0+dot1),scale0*d,result[t]);
                result[t]=fmaf(-float(sums[scale_index]),minimum*d,result[t]);
            } else {
                result[t]=fmaf(float(dot0),scale0*d,result[t]);
                result[t]=fmaf(float(dot1),scale1*d,result[t]);
            }
        }
    }
    // No batch-dependent tree: all verification widths use direct decode's
    // group assignment, accumulation and warp reduction order.
    #pragma unroll
    for(int offset=16;offset;offset>>=1)
        #pragma unroll
        for(int t=0;t<nt;++t) result[t]+=__shfl_down_sync(0xffffffffu,result[t],offset);
    #pragma unroll
    for(int t=0;t<nt;++t)
        if(lane==0 && (full || first+t<active)) out[(first+t)*stride+row]=result[t];
}

template<int type,int nt,bool packed=false,bool full=false>
void k_launch_matvec(cudaStream_t stream,int width,int rows,const unsigned char *raw,
                      const byte_t *x,const float *d,const int *sums,float *out,int count,int stride) {
    const int warps=rows<=512?2:4;
    const dim3 grid(rows/warps,(count+nt-1)/nt);
    switch(width) {
        case 256: k_matvec<type,256,nt,packed,full><<<grid,warps*32,0,stream>>>(raw,x,d,sums,out,rows,count,stride); break;
        case 512: k_matvec<type,512,nt,packed,full><<<grid,warps*32,0,stream>>>(raw,x,d,sums,out,rows,count,stride); break;
        case 3072: k_matvec<type,3072,nt,packed,full><<<grid,warps*32,0,stream>>>(raw,x,d,sums,out,rows,count,stride); break;
        case 12288: k_matvec<type,12288,nt,packed,full><<<grid,warps*32,0,stream>>>(raw,x,d,sums,out,rows,count,stride); break;
    }
}

template<int type,bool packed=false>
void k_launch_batch(cudaStream_t stream,int width,int rows,const unsigned char *raw,
                     const byte_t *x,const float *d,const int *sums,float *out,int count,int stride) {
    if constexpr(packed) {
        // Match short verification batches exactly: no padded accumulators or
        // per-group tail branches. Weight loads remain shared across tokens,
        // and every token retains single-decode's dot/reduction order.
        switch(count) {
            case 1: return k_launch_matvec<type,1,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
            case 2: return k_launch_matvec<type,2,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
            case 3: return k_launch_matvec<type,3,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
            case 4: return k_launch_matvec<type,4,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
            case 5: return k_launch_matvec<type,5,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
            case 6: return k_launch_matvec<type,6,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
            case 7: return k_launch_matvec<type,7,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
        }
        if(count%8==0) return k_launch_matvec<type,8,true,true>(stream,width,rows,raw,x,d,sums,out,count,stride);
        return k_launch_matvec<type,8,true,false>(stream,width,rows,raw,x,d,sums,out,count,stride);
    } else {
        if(count==1) k_launch_matvec<type,1>(stream,width,rows,raw,x,d,sums,out,count,stride);
        else if(count==2) k_launch_matvec<type,2>(stream,width,rows,raw,x,d,sums,out,count,stride);
        else if(count<=4) k_launch_matvec<type,4>(stream,width,rows,raw,x,d,sums,out,count,stride);
        else k_launch_matvec<type,8>(stream,width,rows,raw,x,d,sums,out,count,stride);
    }
}

template<int type,class Output>
__global__ void k_unpack(const unsigned char *raw,Output *out,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        const float value=k_value<type>(raw,i);
        if constexpr(std::is_same_v<Output,__half>) out[i]=__float2half_rn(value);
        else out[i]=value;
    }
}

template<class Output>
__global__ void k_unpack_packed(const unsigned char *packed,Output *out,int count,int blocks,int first,int type) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        const float value=type==12?k_packed_value<12>(packed,first+i,blocks):k_packed_value<14>(packed,first+i,blocks);
        if constexpr(std::is_same_v<Output,__half>) out[i]=__float2half_rn(value);
        else out[i]=value;
    }
}

template<class Output>
void k_launch_unpack(cudaStream_t stream,int type,const void *raw,Output *out,int count,
                     bool packed=false,int blocks=0,int first=0) {
    const auto bytes=static_cast<const unsigned char *>(raw);
    if(packed) {
        k_unpack_packed<<<(count+255)/256,256,0,stream>>>(bytes,out,count,blocks,first,type);
        return;
    }
    if(type==12) k_unpack<12><<<(count+255)/256,256,0,stream>>>(bytes,out,count);
    else k_unpack<14><<<(count+255)/256,256,0,stream>>>(bytes,out,count);
}

void k_check_type(int type) {
    if(type!=12 && type!=14) throw std::invalid_argument("Unsupported direct Dory K-quant format");
}

template<bool need_sums>
void k_prepare(cudaStream_t stream,int count,const float *x,void *scratch,Activation mode,const float *side) {
    auto quant=static_cast<byte_t *>(scratch);
    auto scales=reinterpret_cast<float *>(quant+count);
    auto sums=reinterpret_cast<int *>(scales+count/32);
    switch(mode) {
        case Activation::plain: return k_quantize_vector<Activation::plain,need_sums><<<count/threads,threads,0,stream>>>(x,quant,scales,sums,count,side);
        case Activation::add: return k_quantize_vector<Activation::add,need_sums><<<count/threads,threads,0,stream>>>(x,quant,scales,sums,count,side);
        case Activation::adapter: return k_quantize_vector<Activation::adapter,need_sums><<<count/threads,threads,0,stream>>>(x,quant,scales,sums,count,side);
        case Activation::squared_relu: return k_quantize_vector<Activation::squared_relu,need_sums><<<count/threads,threads,0,stream>>>(x,quant,scales,sums,count,side);
    }
    throw std::invalid_argument("Unsupported direct Dory activation");
}

} // namespace

size_t packed_k_bytes(int in_dim,int out_dim,int type) {
    check_shape(in_dim,out_dim); k_check_type(type);
    return size_t(in_dim)*out_dim/256*(type==12?148:210);
}

void pack_k_linear(cudaStream_t stream,int in_dim,int out_dim,int type,const void *raw,void *packed) {
    check_shape(in_dim,out_dim); k_check_type(type);
    if(!raw || !packed || raw==packed) throw std::invalid_argument("Invalid direct Dory K-quant packing buffers");
    const int blocks=in_dim*out_dim/256,groups=blocks*8;
    const auto src=static_cast<const unsigned char *>(raw);
    auto dst=static_cast<unsigned char *>(packed);
    if(type==12) k_pack<12><<<(groups+255)/256,256,0,stream>>>(src,dst,blocks);
    else k_pack<14><<<(groups+255)/256,256,0,stream>>>(src,dst,blocks);
}

void expand_k_linear(cudaStream_t stream,int in_dim,int out_dim,int type,const void *raw,void *expanded,bool packed) {
    check_shape(in_dim,out_dim); k_check_type(type);
    if(!raw || !expanded || raw==expanded) throw std::invalid_argument("Invalid direct Dory K-quant buffers");
    k_launch_unpack(stream,type,raw,static_cast<__half *>(expanded),in_dim*out_dim,packed,in_dim*out_dim/256);
}

void unpack_k_rows(cudaStream_t stream,int nt,int width,int type,const void *raw,float *out) {
    check_shape(width,32); k_check_type(type);
    if(nt<1 || nt>512 || !raw || !out || raw==out)
        throw std::invalid_argument("Invalid direct Dory K-quant embedding rows");
    k_launch_unpack(stream,type,raw,out,nt*width);
}

void linear_k_prepare(cudaStream_t stream,int nt,int in_dim,const float *x,void *scratch,
                      Activation mode,const float *side,bool need_sums) {
    check_shape(in_dim,32);
    if(nt<1 || nt>512 || !x || !scratch ||
            (mode!=Activation::plain && mode!=Activation::squared_relu && !side))
        throw std::invalid_argument("Invalid direct Dory activation preparation");
    if(need_sums) k_prepare<true>(stream,nt*in_dim,x,scratch,mode,side);
    else k_prepare<false>(stream,nt*in_dim,x,scratch,mode,side);
}

void linear_k_prepared(cudaStream_t stream,int nt,int in_dim,int out_dim,int type,const void *raw,
                       float *out,const void *scratch,int output_stride,bool packed) {
    check_shape(in_dim,out_dim); k_check_type(type);
    const int stride=output_stride?output_stride:out_dim;
    if(nt<1 || nt>512 || stride<out_dim || stride>131072 || !raw || !out || !scratch)
        throw std::invalid_argument("Invalid prepared Dory K-quant projection");
    const int count=nt*in_dim;
    const auto quant=static_cast<const byte_t *>(scratch);
    const auto scales=reinterpret_cast<const float *>(quant+count);
    const auto sums=reinterpret_cast<const int *>(scales+count/32);
    const auto bytes=static_cast<const unsigned char *>(raw);
    if(packed) {
        if(type==12) k_launch_batch<12,true>(stream,in_dim,out_dim,bytes,quant,scales,sums,out,nt,stride);
        else k_launch_batch<14,true>(stream,in_dim,out_dim,bytes,quant,scales,sums,out,nt,stride);
    } else {
        if(type==12) k_launch_batch<12>(stream,in_dim,out_dim,bytes,quant,scales,sums,out,nt,stride);
        else k_launch_batch<14>(stream,in_dim,out_dim,bytes,quant,scales,sums,out,nt,stride);
    }
}

void linear_k(cudaStream_t stream,cublasHandle_t handle,int nt,int in_dim,int out_dim,int type,
               const void *raw,const float *x,float *out,void *scratch,const void *expanded,
               Activation mode,const float *side,bool exact,int output_stride,bool packed) {
    check_shape(in_dim,out_dim); k_check_type(type);
    const int stride=output_stride?output_stride:out_dim;
    if(nt<1 || nt>512 || stride<out_dim || stride>131072)
        throw std::invalid_argument("Invalid direct Dory K-quant projection shape");
    if(!raw || !x || !out || !scratch || (mode!=Activation::plain && mode!=Activation::squared_relu && !side))
        throw std::invalid_argument("Invalid direct Dory K-quant projection buffers");
    const int count=nt*in_dim;
    if(exact || nt<=8) {
        linear_k_prepare(stream,nt,in_dim,x,scratch,mode,side,type==12);
        linear_k_prepared(stream,nt,in_dim,out_dim,type,raw,out,scratch,stride,packed);
        return;
    }
    switch(mode) {
        case Activation::plain: convert<Activation::plain>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::add: convert<Activation::add>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::adapter: convert<Activation::adapter>(stream,nt,in_dim,x,side,scratch); break;
        case Activation::squared_relu: convert<Activation::squared_relu>(stream,nt,in_dim,x,side,scratch); break;
    }
    auto inputs=static_cast<__half *>(scratch);
    auto weights=inputs+count;
    const int tile=(80*1024*1024/(int(sizeof(__half))*in_dim))&~31;
    const int block_bytes=type==12?144:210;
    const float alpha=1.f,beta=0.f;
    for(int first=0;first<out_dim;first+=tile) {
        const int rows=std::min(out_dim-first,tile),offset=first*in_dim;
        if(!expanded) {
            if(packed) k_launch_unpack(stream,type,raw,weights,rows*in_dim,true,in_dim*out_dim/256,offset);
            else k_launch_unpack(stream,type,
                static_cast<const unsigned char *>(raw)+size_t(offset/256)*block_bytes,weights,rows*in_dim);
        }
        const auto matrix=expanded?static_cast<const __half *>(expanded)+offset:weights;
        const auto status=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,nt,in_dim,
            &alpha,matrix,CUDA_R_16F,in_dim,inputs,CUDA_R_16F,in_dim,&beta,out+first,
            CUDA_R_32F,stride,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if(status!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Direct Dory K-quant prefill multiplication failed ("+std::to_string(status)+")");
    }
}

} // namespace dory
