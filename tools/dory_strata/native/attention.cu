// Causal grouped-query attention for Dory 2.0 4B. The position stays on the
// device so a captured decode graph can be replayed throughout a sequence.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
#include "memory.hpp"

namespace dory {
namespace {
constexpr int dim = 128, kv_heads = 8, group = 3, heads = kv_heads * group;
constexpr float scale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr unsigned mask = 0xffffffffu;

// The bytes and scales of each Q8_0 block live in separate planes. A warp
// reads an entire head with one aligned char4 per lane. Rows are head-major.
struct Cache {
    char4 *data;
    half *scales;
    int capacity;

    __device__ int row(int plane, int h, int t) const {
        return (plane * kv_heads + h) * capacity + t;
    }

    __device__ float4 load(int r, int lane) const {
        const char4 x = data[r * 32 + lane];
        const float s = __half2float(scales[r * 4 + lane / 8]);
        return make_float4(x.x*s, x.y*s, x.z*s, x.w*s);
    }
};

__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x = fmaxf(x, __shfl_xor_sync(mask, x, d));
    return x;
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(mask, x, d);
    return x;
}

__global__ void append_kv(Cache cache, const int *pos, const float *k, const float *v) {
    // Four warps per token and head. Each warp quantizes one group of 32.
    const int t = blockIdx.x, h = blockIdx.y, plane = blockIdx.z;
    const int i = threadIdx.x;
    const float x = (plane == 0 ? k : v)[(t * kv_heads + h) * dim + i];
    const float d = warp_max(fabsf(x)) / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    const int r = cache.row(plane, h, *pos + t);
    if ((i & 31) == 0) cache.scales[4 * r + i / 32] = __float2half(d);
    reinterpret_cast<signed char *>(cache.data)[dim * r + i] = (signed char)roundf(x * inv);
}

// Small batches: distribute one context over many independent warps, sharing
// every K and V load across the three queries. Merge using the softmax identity
// rather than averaging normalized outputs with different denominators.
constexpr int stride = dim + 4;
constexpr int max_parts = 128;
constexpr int warps = 4;
constexpr int verify_rows = 5;
// Wide verification retains the exact 128-partition single-token order.
// Its partials reuse the shared workspace; no per-round allocation is needed.
static_assert((memory::max_drafts+1) * max_parts * stride * heads * sizeof(float) <= memory::scratch_bytes);
static_assert((memory::max_lookahead+1) * max_parts * stride * heads * sizeof(float) <=
              memory::lane_scratch_bytes(memory::max_lookahead));

__global__ void partials(Cache cache, const int *pos, const float *q, int parts, float *partial) {
    const int lane = threadIdx.x % 32, part = blockIdx.x * warps + threadIdx.x / 32;
    const int h = blockIdx.y, t = blockIdx.z;
    const int row = (t * kv_heads + h) * group;
    const int n = *pos + t + 1;
    float4 query[group], sum[group];
    float high[group], denom[group];
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        query[j] = reinterpret_cast<const float4 *>(q)[(row + j) * 32 + lane];
        high[j] = -CUDART_INF_F;
        denom[j] = 0.0f;
        sum[j] = make_float4(0, 0, 0, 0);
    }
    for (int b = part; b < n; b += parts) {
        const float4 key = cache.load(cache.row(0, h, b), lane);
        const float4 value = cache.load(cache.row(1, h, b), lane);
        #pragma unroll
        for (int j = 0; j < group; ++j) {
            const float4 u = query[j];
            const float s = warp_sum(u.x*key.x + u.y*key.y + u.z*key.z + u.w*key.w) * scale;
            const float next = fmaxf(high[j], s);
            const float keep = __expf(high[j] - next), add = __expf(s - next);
            high[j] = next;
            denom[j] = denom[j] * keep + add;
            sum[j].x = sum[j].x * keep + add * value.x;
            sum[j].y = sum[j].y * keep + add * value.y;
            sum[j].z = sum[j].z * keep + add * value.z;
            sum[j].w = sum[j].w * keep + add * value.w;
        }
    }
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        float *p = partial + ((row + j) * parts + part) * stride;
        reinterpret_cast<float4 *>(p)[lane] = sum[j];
        if (lane == 0) {
            p[dim] = high[j];
            p[dim + 1] = denom[j];
        }
    }
}

// Each block owns one key partition and one warp per verification token.
// Load a short KV tile once into shared memory; query warps consume it with
// the original per-query arithmetic and causal mask. The tile bounds register
// use independently of draft length and keeps every context position available.
template<int nt>
__global__ void verified_partials(Cache cache, const int *pos, const float *q,
                                  int parts, float *partial) {
    constexpr int keys = 8;
    __shared__ float4 key_tile[keys][32], value_tile[keys][32];
    const int lane = threadIdx.x % 32, t = threadIdx.x / 32;
    const int h = blockIdx.y, part = blockIdx.x, begin = *pos;
    const int row = (t * kv_heads + h) * group;
    float4 query[group], sum[group];
    float high[group], denom[group];
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        query[j] = reinterpret_cast<const float4 *>(q)[(row + j) * 32 + lane];
        high[j] = -CUDART_INF_F;
        denom[j] = 0.0f;
        sum[j] = make_float4(0, 0, 0, 0);
    }
    for (int first = part; first < begin + nt; first += parts * keys) {
        #pragma unroll
        for (int i = t; i < keys; i += nt) {
            const int b = first + i * parts;
            if (b < begin + nt) {
                key_tile[i][lane] = cache.load(cache.row(0, h, b), lane);
                value_tile[i][lane] = cache.load(cache.row(1, h, b), lane);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < keys; ++i) {
            const int b = first + i * parts;
            if (b > begin + t) continue;
            const float4 key = key_tile[i][lane];
            const float4 value = value_tile[i][lane];
            #pragma unroll
            for (int j = 0; j < group; ++j) {
                const float4 u = query[j];
                const float s = warp_sum(u.x*key.x + u.y*key.y + u.z*key.z + u.w*key.w) * scale;
                const float next = fmaxf(high[j], s);
                const float keep = __expf(high[j] - next), add = __expf(s - next);
                high[j] = next;
                denom[j] = denom[j] * keep + add;
                sum[j].x = sum[j].x * keep + add * value.x;
                sum[j].y = sum[j].y * keep + add * value.y;
                sum[j].z = sum[j].z * keep + add * value.z;
                sum[j].w = sum[j].w * keep + add * value.w;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        float *p = partial + ((row + j) * parts + part) * stride;
        reinterpret_cast<float4 *>(p)[lane] = sum[j];
        if (lane == 0) {
            p[dim] = high[j];
            p[dim + 1] = denom[j];
        }
    }
}

__global__ void combine(const float *partial, int parts, float *out) {
    __shared__ float coeff[max_parts], inverse;
    const int i = threadIdx.x;
    const float *p = partial + blockIdx.x * parts * stride;
    if (i < 32) {
        float high = -CUDART_INF_F;
        for (int b = i; b < parts; b += 32)
            high = fmaxf(high, p[b * stride + dim]);
        high = warp_max(high);
        float denom = 0;
        for (int b = i; b < parts; b += 32) {
            const float weight = __expf(p[b * stride + dim] - high);
            coeff[b] = weight;
            denom += weight * p[b * stride + dim + 1];
        }
        denom = warp_sum(denom);
        if (i == 0) inverse = 1.0f / denom;
    }
    __syncthreads();
    float sum = 0;
    for (int b = 0; b < parts; ++b) sum += coeff[b] * p[b * stride + i];
    out[blockIdx.x * dim + i] = sum * inverse;
}

// Prefill: pack [token,group] into query rows for each KV head. Each block
// streams 32x32 score tiles. Memory is constant even with a long prefix.
constexpr int tile = 32, pitch = dim + 8;
namespace wmma = nvcuda::wmma;
using F32 = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
using Left = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
using Right = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major>;
using Transposed = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;

__device__ void unpack(half *buf, Cache cache, int plane, int h, int base, int stop) {
    const int lane = threadIdx.x % 32;
    for (int r = threadIdx.x / 32; r < tile; r += warps) {
        const float4 x = base + r < stop ? cache.load(cache.row(plane, h, base + r), lane)
                                         : make_float4(0, 0, 0, 0);
        half2 *dst = reinterpret_cast<half2 *>(buf + r * pitch + lane * 4);
        dst[0] = __floats2half2_rn(x.x, x.y);
        dst[1] = __floats2half2_rn(x.z, x.w);
    }
}

__global__ void prefill(Cache cache, const int *pos, const float *q, int nt, float *out) {
    __shared__ __align__(32) half query[tile * pitch], kv[tile * pitch], prob[tile * tile];
    __shared__ __align__(32) float score[tile * tile], result[tile * dim];
    __shared__ float highest[tile], denom[tile], keep[tile];
    const int i = threadIdx.x, lane = i % 32, w = i / 32, h = blockIdx.y;
    const int first = blockIdx.x * tile;
    const int begin = *pos;
    const int stop = begin + min(nt, (first + tile + group - 1) / group);
    if (i < tile) {
        highest[i] = -CUDART_INF_F;
        denom[i] = 0.0f;
    }
    #pragma unroll
    for (int r = 0; r < tile; ++r) {
        const int index = first + r;
        const int src = (index / group * heads + h * group + index % group) * dim;
        query[r * pitch + i] = __float2half(index < nt * group ? q[src + i] : 0.0f);
        result[r * dim + i] = 0;
    }
    for (int base = 0; base < stop; base += tile) {
        unpack(kv, cache, 0, h, base, stop);
        __syncthreads();
        const int row = (w / 2) * 16, col = (w % 2) * 16;
        F32 dots;
        wmma::fill_fragment(dots, 0.0f);
        #pragma unroll
        for (int k = 0; k < dim; k += 16) {
            Left a;
            Transposed b;
            wmma::load_matrix_sync(a, query + row * pitch + k, pitch);
            wmma::load_matrix_sync(b, kv + col * pitch + k, pitch);
            wmma::mma_sync(dots, a, b, dots);
        }
        wmma::store_matrix_sync(score + row * tile + col, dots, tile, wmma::mem_row_major);
        __syncthreads();
        unpack(kv, cache, 1, h, base, stop);
        for (int r = w; r < tile; r += warps) {
            const int last = begin + (first + r) / group;
            const float s = base + lane <= last && base + lane < stop
                          ? score[r * tile + lane] * scale : -CUDART_INF_F;
            const float prev = highest[r];
            const float next = fmaxf(prev, warp_max(s));
            const float weight = __expf(s - next);
            prob[r * tile + lane] = __float2half(weight);
            const float sum = warp_sum(weight);
            if (lane == 0) {
                const float factor = __expf(prev - next);
                highest[r] = next;
                denom[r] = denom[r] * factor + sum;
                keep[r] = factor;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < tile; ++r) result[r * dim + i] *= keep[r];
        __syncthreads();
        // Four warps, each responsible for 32 output columns.
        #pragma unroll
        for (int r = 0; r < tile; r += 16) {
            #pragma unroll
            for (int c = 0; c < 32; c += 16) {
                const int x = w * 32 + c;
                F32 sums;
                wmma::load_matrix_sync(sums, result + r * dim + x, dim, wmma::mem_row_major);
                #pragma unroll
                for (int b = 0; b < tile; b += 16) {
                    Left a;
                    Right v;
                    wmma::load_matrix_sync(a, prob + r * tile + b, tile);
                    wmma::load_matrix_sync(v, kv + b * pitch + x, pitch);
                    wmma::mma_sync(sums, a, v, sums);
                }
                wmma::store_matrix_sync(result + r * dim + x, sums, dim, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }
    for (int r = 0; r < tile && first + r < nt * group; ++r) {
        const int index = first + r;
        const int dst = (index / group * heads + h * group + index % group) * dim;
        out[dst + i] = result[r * dim + i] / denom[r];
    }
}
__global__ void append_tail(Cache cache, const float *k, const float *v) {
    // Four warps per token and head. Each warp quantizes one group of 32.
    const int t = blockIdx.x, h = blockIdx.y, plane = blockIdx.z;
    const int i = threadIdx.x;
    const float x = (plane == 0 ? k : v)[(t * kv_heads + h) * dim + i];
    const float d = warp_max(fabsf(x)) / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    const int r = cache.row(plane, h, t);
    if ((i & 31) == 0) cache.scales[4 * r + i / 32] = __float2half(d);
    reinterpret_cast<signed char *>(cache.data)[dim * r + i] = (signed char)roundf(x * inv);
}

__global__ void branch_partials(Cache prefix, Cache tail, int begin, const int *position, const float *q, int parts, float *partial) {
    if(position) begin=*position;
    const int lane = threadIdx.x % 32, part = blockIdx.x * warps + threadIdx.x / 32;
    const int h = blockIdx.y, t = blockIdx.z;
    const int row = (t * kv_heads + h) * group;
    const int n = begin + t + 1;
    float4 query[group], sum[group];
    float high[group], denom[group];
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        query[j] = reinterpret_cast<const float4 *>(q)[(row + j) * 32 + lane];
        high[j] = -CUDART_INF_F;
        denom[j] = 0.0f;
        sum[j] = make_float4(0, 0, 0, 0);
    }
    for (int b = part; b < n; b += parts) {
        const float4 key = b < begin ? prefix.load(prefix.row(0, h, b), lane) : tail.load(tail.row(0, h, b-begin), lane);
        const float4 value = b < begin ? prefix.load(prefix.row(1, h, b), lane) : tail.load(tail.row(1, h, b-begin), lane);
        #pragma unroll
        for (int j = 0; j < group; ++j) {
            const float4 u = query[j];
            const float s = warp_sum(u.x*key.x + u.y*key.y + u.z*key.z + u.w*key.w) * scale;
            const float next = fmaxf(high[j], s);
            const float keep = __expf(high[j] - next), add = __expf(s - next);
            high[j] = next;
            denom[j] = denom[j] * keep + add;
            sum[j].x = sum[j].x * keep + add * value.x;
            sum[j].y = sum[j].y * keep + add * value.y;
            sum[j].z = sum[j].z * keep + add * value.z;
            sum[j].w = sum[j].w * keep + add * value.w;
        }
    }
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        float *p = partial + ((row + j) * parts + part) * stride;
        reinterpret_cast<float4 *>(p)[lane] = sum[j];
        if (lane == 0) {
            p[dim] = high[j];
            p[dim + 1] = denom[j];
        }
    }
}


// A branch never writes the immutable accepted prefix. Only the committed
// causal tail is copied, after authoritative target sampling has selected it.
__global__ void commit_tail(Cache prefix, Cache tail, int begin) {
    const int t=blockIdx.x, h=blockIdx.y, plane=blockIdx.z, i=threadIdx.x;
    const int from=tail.row(plane,h,t), to=prefix.row(plane,h,begin+t);
    prefix.data[to*32+i]=tail.data[from*32+i];
    if(i<4) prefix.scales[to*4+i]=tail.scales[from*4+i];
}
Cache cache_view(void *data,int capacity) {
    return {static_cast<char4*>(data),reinterpret_cast<half*>(static_cast<char*>(data)+
            size_t(2)*kv_heads*capacity*dim),capacity};
}

} // namespace

void attention(cudaStream_t stream, int nt, const int *position, int capacity,
               const float *q, const float *k, const float *v, void *cache,
               float *scratch, float *out, bool verification=false) {
    if (verification && (nt < 2 || nt > memory::max_drafts+1))
        throw std::invalid_argument("Invalid Dory attention verification batch");
    Cache kv{static_cast<char4 *>(cache),
             reinterpret_cast<half *>(static_cast<char *>(cache) + 2 * kv_heads * capacity * dim),
             capacity};
    append_kv<<<dim3(nt, kv_heads, 2), dim, 0, stream>>>(kv, position, k, v);
    if (verification || nt <= 16) {
        // Identical key partitions and reduction order for plain and verified decode.
        const int parts = verification || nt <= verify_rows ? max_parts : nt <= 8 ? 16 : 8;
        const dim3 grid(parts, kv_heads);
        // At two positions, the shared-memory staging does not amortize its
        // barriers. Keep that shape on the original low-overhead path.
        switch (nt) {
            case 3: verified_partials<3><<<grid, 32 * 3, 0, stream>>>(kv, position, q, parts, scratch); break;
            case 4: verified_partials<4><<<grid, 32 * 4, 0, stream>>>(kv, position, q, parts, scratch); break;
            case 5: verified_partials<5><<<grid, 32 * 5, 0, stream>>>(kv, position, q, parts, scratch); break;
            default: partials<<<dim3(parts / warps, kv_heads, nt), 32 * warps, 0, stream>>>
                         (kv, position, q, parts, scratch); break;
        }
        combine<<<nt * heads, dim, 0, stream>>>(scratch, parts, out);
    } else {
        prefill<<<dim3((nt * group + tile - 1) / tile, kv_heads), 32 * warps, 0, stream>>>
            (kv, position, q, nt, out);
    }
}

// Each lane has a small private tail and reads the same full accepted prefix.
// Queries use the same partitions/reduction order as ordinary exact decoding.
void attention_branch(cudaStream_t stream,int nt,int begin,int capacity,
                      const float *q,const float *k,const float *v,void *prefix,
                      void *tail,int tail_capacity,float *scratch,float *out) {
    if(nt<1 || nt>memory::max_lookahead+1 || nt>tail_capacity || begin<0 || begin+nt>capacity)
        throw std::invalid_argument("Invalid Dory branch attention range");
    Cache base=cache_view(prefix,capacity), branch=cache_view(tail,tail_capacity);
    append_tail<<<dim3(nt,kv_heads,2),dim,0,stream>>>(branch,k,v);
    branch_partials<<<dim3(max_parts/warps,kv_heads,nt),32*warps,0,stream>>>
        (base,branch,begin,nullptr,q,max_parts,scratch);
    combine<<<nt*heads,dim,0,stream>>>(scratch,max_parts,out);
}
// Device position lets graph replays use the current accepted prefix. The
// engine validates the host range before staging this pointer.
void attention_branch(cudaStream_t stream,int nt,const int *position,int capacity,
                      const float *q,const float *k,const float *v,void *prefix,
                      void *tail,int tail_capacity,float *scratch,float *out) {
    if(nt<1 || nt>memory::max_lookahead+1 || nt>tail_capacity || !position)
        throw std::invalid_argument("Invalid Dory branch attention shape");
    Cache base=cache_view(prefix,capacity), branch=cache_view(tail,tail_capacity);
    append_tail<<<dim3(nt,kv_heads,2),dim,0,stream>>>(branch,k,v);
    branch_partials<<<dim3(max_parts/warps,kv_heads,nt),32*warps,0,stream>>>
        (base,branch,0,position,q,max_parts,scratch);
    combine<<<nt*heads,dim,0,stream>>>(scratch,max_parts,out);
}
void attention_commit(cudaStream_t stream,int begin,int count,int capacity,
                      void *prefix,void *tail,int tail_capacity) {
    if(count<0 || count>tail_capacity || begin<0 || begin+count>capacity)
        throw std::invalid_argument("Invalid Dory branch commit range");
    if(count) commit_tail<<<dim3(count,kv_heads,2),32,0,stream>>>
        (cache_view(prefix,capacity),cache_view(tail,tail_capacity),begin);
}

} // namespace dory
