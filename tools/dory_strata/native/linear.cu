// Dory 2.0 Q8_0 projections. All pointers are device pointers. Scratch and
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

} // namespace dory
