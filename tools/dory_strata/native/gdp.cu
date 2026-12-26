// Native Dory 2 gated delta path. One stream orders all updates to a layer's
// recurrent state and causal convolution history. No per-call allocations.
#include <cuda_runtime.h>
#include <stdexcept>
#include "memory.hpp"

namespace dory {
namespace {
constexpr int heads = 96, columns = 3072, keys = 512;
constexpr int steps = 3, channels = steps * columns + (steps + 1) * keys;
constexpr int stride = channels + (steps + 1) * heads;
// Q/K/V/Z/alpha/beta point to their columns in the first fused projection
// row. All token reads advance by the same width, including verification.
constexpr int projection_stride = channels + columns + (steps + 1) * heads;
static_assert(projection_stride == 14720, "Unexpected fused GDP projection width");
static_assert(stride <= 16384, "GDP temporary buffer too small");

template<int width>
__device__ __forceinline__ float sum_group(float x) {
#pragma unroll
    for (int d = width / 2; d > 0; d /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, d, width);
    return x;
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.f + expf(-x));
}

// Convolution channels in the checkpoint are ordered V0..2, K0..2, Q.
// History holds raw inputs, oldest first, in three consecutive slots per channel.
__device__ __forceinline__ float sample(
    const float *q, const float *k, const float *v, const float *history, int c, int t) {
    if (t < 0) return history[c * 3 + t + 3];
    const int base = t * projection_stride;
    if (c < steps * columns) return v[base + c];
    c -= steps * columns;
    if (c < steps * keys) return k[base + c];
    return q[base + c - steps * keys];
}

template<bool single>
__global__ void prepare(const float *q, const float *k, const float *v,
                        const float *alpha, const float *beta, const float *a, const float *dt,
                        const float *conv_w, float *history, float *scratch) {
    const int t = blockIdx.y, i = threadIdx.x;
    float *m = scratch + t * stride;
    if (blockIdx.x == channels / 256) {
        if (i >= heads) return;
        const float x = alpha[t * projection_stride + i] + dt[i];
        const float sp = x > 20.f ? x : log1pf(expf(x));
        m[channels + i] = expf(a[i] * sp);
#pragma unroll
        for (int j = 0; j < steps; ++j)
            m[channels + (j + 1) * heads + i] =
                1.f / (1.f + expf(-beta[t * projection_stride + j * heads + i]));
        return;
    }
    const int first = blockIdx.x * 256 + (i / 32) * 64 + i % 32;
    float pair[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = first + j * 32;
        const float x0 = sample(q, k, v, history, c, t - 3);
        const float x1 = sample(q, k, v, history, c, t - 2);
        const float x2 = sample(q, k, v, history, c, t - 1);
        const float x3 = sample(q, k, v, history, c, t);
        const float4 w = reinterpret_cast<const float4 *>(conv_w)[c];
        pair[j] = silu(x0 * w.x + x1 * w.y + x2 * w.z + x3 * w.w);
        if (single) {
            history[c * 3] = x1;
            history[c * 3 + 1] = x2;
            history[c * 3 + 2] = x3;
        }
    }
    if (first >= steps * columns) {
        const float sq = sum_group<32>(pair[0] * pair[0] + pair[1] * pair[1]);
        const float inv = rsqrtf(sq + 1e-6f);
        pair[0] *= inv;
        pair[1] *= inv;
    }
    m[first] = pair[0];
    m[first + 32] = pair[1];
}

// During prefill all token blocks must read the previous history before it shifts.
template<bool checkpoint>
__global__ void shift(int nt, const float *q, const float *k, const float *v,
                      float *history, float *after_first, int snapshot_stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float x0, x1;
    if constexpr (checkpoint) {
        // For [a,b,c] + [d,e,...], save [b,c,d], then [c,d,e], etc.
        // The final row stays in the live state when every proposal matches.
        x0 = history[c * 3 + 1];
        x1 = history[c * 3 + 2];
        for (int t = 0; t < nt - 1; ++t) {
            const float next = sample(q, k, v, history, c, t);
            float *saved = after_first + t * snapshot_stride + 64 * columns + c * 3;
            saved[0] = x0;
            saved[1] = x1;
            saved[2] = next;
            x0 = x1;
            x1 = next;
        }
    } else {
        x0 = sample(q, k, v, history, c, nt - 3);
        x1 = sample(q, k, v, history, c, nt - 2);
    }
    const float x2 = sample(q, k, v, history, c, nt - 1);
    history[c * 3] = x0;
    history[c * 3 + 1] = x1;
    history[c * 3 + 2] = x2;
}

// Eight lanes own a state column. Keep its 64 rows resident across the
// whole batch. Each set of twelve adjacent heads shares its keys and query.
template<bool checkpoint>
__global__ void recurrent(int nt, const float *scratch, float *state, float *out,
                          float *after_first, int snapshot_stride) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    const int lane = threadIdx.x & 7, h = col / 32;
    const int row = (h / 12) * 64 + lane;
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = state[col * 64 + lane + 8 * i];
    for (int t = 0; t < nt; ++t) {
        const float *m = scratch + t * stride;
#pragma unroll
        for (int j = 0; j < steps; ++j) {
            const float *key = m + steps * columns + j * keys + row;
            const float decay = j == 0 ? m[channels + h] : 1.f;
            const float b = m[channels + (j + 1) * heads + h];
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += s[i] * key[8 * i];
            const float delta = (m[j * columns + col] - decay * sum_group<8>(dot)) * b;
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = decay * s[i] + key[8 * i] * delta;
        }
        const float *query = m + steps * (columns + keys) + row;
        float y = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) y += s[i] * query[8 * i];
        y = sum_group<8>(y);
        if (lane == 0) out[t * columns + col] = y * 0.125f;
        if constexpr (checkpoint) {
            if (t < nt - 1) {
                float *saved = after_first + t * snapshot_stride;
#pragma unroll
                for (int i = 0; i < 8; ++i) saved[col * 64 + lane + 8 * i] = s[i];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) state[col * 64 + lane + 8 * i] = s[i];
}

__global__ void gate_norm(const float *z, const float *norm_w, float *out) {
    __shared__ float partial[12];
    const int i = threadIdx.x, col = blockIdx.x * 384 + i;
    const int idx = blockIdx.y * columns + col;
    const float x = out[idx] * silu(z[blockIdx.y * projection_stride + col]);
    const float ss = sum_group<32>(x * x);
    if ((i & 31) == 0) partial[i / 32] = ss;
    __syncthreads();
    if (i < 32) {
        const float sq = sum_group<32>(i < 12 ? partial[i] : 0.f);
        if (i == 0) partial[0] = rsqrtf(sq / 384.f + 1e-5f);
    }
    __syncthreads();
    out[idx] = x * partial[0] * norm_w[col];
}
} // namespace

void gdp(cudaStream_t stream, int nt, const float *q, const float *k, const float *v,
         const float *z, const float *alpha, const float *beta, const float *a, const float *dt,
         const float *conv_w, const float *norm_w, float *state, float *history,
         float *scratch, float *out, float *after_first, int snapshot_stride) {
    if (nt <= 0) return;
    if (after_first && (nt < 2 || nt > std::max(memory::max_drafts,memory::max_lookahead)+1 ||
                       snapshot_stride < 64 * columns + 3 * channels))
        throw std::invalid_argument("Invalid Dory verification snapshot layout");
    const dim3 grid(channels / 256 + 1, nt);
    if (nt == 1) {
        prepare<true><<<grid, 128, 0, stream>>>(q,k,v,alpha,beta,a,dt,conv_w,history,scratch);
    } else {
        prepare<false><<<grid, 128, 0, stream>>>(q,k,v,alpha,beta,a,dt,conv_w,history,scratch);
    }
    if (after_first) {
        shift<true><<<channels / 256, 256, 0, stream>>>(nt,q,k,v,history,after_first,snapshot_stride);
        recurrent<true><<<columns * 8 / 128, 128, 0, stream>>>(nt,scratch,state,out,after_first,snapshot_stride);
    } else {
        if (nt > 1) shift<false><<<channels / 256, 256, 0, stream>>>(nt,q,k,v,history,nullptr,0);
        recurrent<false><<<columns * 8 / 128, 128, 0, stream>>>(nt,scratch,state,out,nullptr,0);
    }
    gate_norm<<<dim3(8, nt), 384, 0, stream>>>(z,norm_w,out);
}
} // namespace dory
