// Sampling stays on the device until a token is selected. The host retains
// the pinned Strata RNG; unusual filters, ties and numerical boundaries use
// the unchanged reference sampler without consuming a random draw.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include "vendor/nc_sampling.hpp"
#include "sampling.hpp"
#include <cfloat>
#include <cstring>
#include <climits>
#include <limits>
#include <stdexcept>
#include <string>

namespace dory {
namespace {
constexpr size_t scratch_bytes = 96u * 1024 * 1024;
constexpr int threads = 256;
enum { invalid = sample_invalid, fallback = sample_fallback, nonfinite = sample_nonfinite };
using Result=SampleChoice;
static_assert(sizeof(Result)*sampling_max_rows == 256);

void checked(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Dory sampling: ") + cudaGetErrorString(result));
}
void validate(const float *logits, int n, const void *scratch, const void *host) {
    if (n <= 0 || n > 131072 || !logits || !scratch || !host)
        throw std::invalid_argument("Invalid Dory sampling buffers");
}

struct Maximum { float value; int id, bad; };
struct MaxFirst {
    __device__ Maximum operator()(Maximum a, Maximum b) const {
        const int bad = a.bad | b.bad;
        if (b.value > a.value || (b.value == a.value && b.id < a.id)) a = b;
        a.bad = bad;
        return a;
    }
};
__global__ void maxima(const float *logits, int n, Maximum *out) {
    using Reduce = cub::BlockReduce<Maximum, threads>;
    __shared__ typename Reduce::TempStorage temp;
    int i = blockIdx.x * threads + threadIdx.x;
    Maximum item{-CUDART_INF_F, INT_MAX, 0};
    if (i < n) {
        float v = logits[i];
        item = {isnan(v) ? -CUDART_INF_F : v, i, int(isnan(v) || v == CUDART_INF_F)};
    }
    auto result = Reduce(temp).Reduce(item, MaxFirst{});
    if (!threadIdx.x) out[blockIdx.x] = result;
}
__global__ void best_token(const Maximum *parts, int n, Result *out) {
    using Reduce = cub::BlockReduce<Maximum, threads>;
    __shared__ typename Reduce::TempStorage temp;
    Maximum item{-CUDART_INF_F, INT_MAX, 0};
    for (int i = threadIdx.x; i < n; i += threads) item = MaxFirst{}(item, parts[i]);
    auto best = Reduce(temp).Reduce(item, MaxFirst{});
    if (!threadIdx.x) *out = {best.id, (best.bad ? invalid : 0) | (isfinite(best.value) ? 0 : nonfinite), 0, 0};
}

__global__ void device_choice(const Result *result,int *token,int *status) {
    if (!threadIdx.x) {
        *status=result->status;
        *token=result->status & invalid ? 0 : result->token;
    }
}

__global__ void initialize(int *ids, int n, Result *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = i;
    if (!i) *out = {-1, 0, 0, 0};
}
__global__ void weights(const float *sorted, int n, float inv_t, double *out, Result *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value = sorted[i];
    if (isnan(value) || value == CUDART_INF_F) atomicOr(&result->status, invalid);
    // Match the reference's float subtraction/multiplication before its
    // double exponential, including the min_p=0 masking threshold.
    out[i] = value >= -1e30f && isfinite(value) && isfinite(sorted[0])
        ? exp(double(__fmul_rn(__fsub_rn(value, sorted[0]), inv_t))) : 0.0;
}
__device__ int lower_bound(const double *prefix, int count, double value) {
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (prefix[mid] < value) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
__global__ void choose(const float *sorted, const int *ids, const double *prefix,
                       int n, float top_p, double unit, Result *out) {
    if (!threadIdx.x && !out->status) {
        const double sum = prefix[n - 1];
        if (!(sum > 0.0) || !isfinite(sum)) out->status = fallback;
        else {
            const int last = lower_bound(prefix, n, double(top_p) * sum);
            if (last >= n) out->status = fallback;
            else {
                out->cutoff = last;
                const double draw = unit * prefix[last];
                const int selected = lower_bound(prefix, last + 1, draw);
                // Device exponentiation and the parallel scan can differ by
                // rounding from the sequential host distribution. Fall back
                // near either decision boundary; never silently shift a
                // top-p cutoff or a random selection at that boundary.
                const double guard = 64.0 * n * DBL_EPSILON;
                bool close = fabs(prefix[last] / sum - double(top_p)) <= guard;
                if (last) close |= fabs(prefix[last - 1] / sum - double(top_p)) <= guard;
                if (selected > last) close = true;
                else {
                    close |= fabs((prefix[selected] - draw) / sum) <= guard;
                    if (selected) close |= fabs((prefix[selected - 1] - draw) / sum) <= guard;
                    out->token = ids[selected];
                }
                if (close) out->status = fallback;
            }
        }
    }
    __syncthreads();
    if (out->status & invalid) return;
    // std::sort tie order is implementation-specific. Check the retained
    // prefix including its boundary with the first excluded candidate.
    for (int i = threadIdx.x; i <= out->cutoff && i + 1 < n; i += blockDim.x)
        if (sorted[i] == sorted[i + 1]) atomicOr(&out->status, fallback);
}
Result download(cudaStream_t stream, const Result *device, void *host) {
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(host, device, sizeof(Result), cudaMemcpyDeviceToHost, stream));
    checked(cudaStreamSynchronize(stream));
    Result result;
    std::memcpy(&result, host, sizeof(result));
    if (result.status & invalid) throw std::runtime_error("Invalid Dory logits");
    return result;
}

bool top_p_supported(const strata::nemochonk::NcSamplingParams &params) {
    return params.temp > 0.f && std::isfinite(params.temp) && params.top_k == 0 && params.min_p == 0.f &&
           params.top_p > 0.f && params.top_p < 1.f && std::isfinite(1.f/params.temp);
}

void enqueue_top_p(cudaStream_t stream,const float *logits,int n,void *scratch,
                   const strata::nemochonk::NcSamplingParams &params,double unit,Result *result) {
    const float inv_t=1.f/params.temp;
    // The first 256 bytes hold all candidate results. Sort/scan workspaces
    // are reused in stream order without overwriting earlier result rows.
    const size_t stride = (sizeof(float) * n + 255) & ~size_t(255);
    auto base = static_cast<unsigned char *>(scratch);
    auto ids = reinterpret_cast<int *>(base + 256);
    auto sorted_ids = reinterpret_cast<int *>(base + 256 + stride);
    auto values = reinterpret_cast<float *>(base + 256 + 2 * stride);
    auto probs = reinterpret_cast<double *>(base + 256 + 3 * stride);
    auto prefix = reinterpret_cast<double *>(base + 256 + 5 * stride);
    const size_t offset = 256 + 7 * stride;
    size_t available = scratch_bytes - offset;
    initialize<<<(n + threads - 1) / threads, threads, 0, stream>>>(ids, n, result);
    checked(cub::DeviceRadixSort::SortPairsDescending(
        base + offset, available, logits, values, ids, sorted_ids, n, 0, 32, stream));
    weights<<<(n + threads - 1) / threads, threads, 0, stream>>>(values, n, inv_t, probs, result);
    available = scratch_bytes - offset;
    checked(cub::DeviceScan::InclusiveSum(base + offset, available, probs, prefix, n, stream));
    choose<<<1, threads, 0, stream>>>(values, sorted_ids, prefix, n, params.top_p, unit, result);
}
} // namespace

void greedy_device(cudaStream_t stream,const float *logits,int n,void *scratch,
                   int *token,int *status) {
    validate(logits,n,scratch,token);
    if (!status) throw std::invalid_argument("Invalid Dory device sample status");
    auto result=static_cast<Result *>(scratch);
    auto parts=reinterpret_cast<Maximum *>(static_cast<unsigned char *>(scratch)+256);
    int count=(n+threads-1)/threads;
    maxima<<<count,threads,0,stream>>>(logits,n,parts);
    best_token<<<1,threads,0,stream>>>(parts,count,result);
    device_choice<<<1,1,0,stream>>>(result,token,status);
}

int greedy_token(cudaStream_t stream, const float *logits, int n, void *scratch,
                 void *pinned_result, bool require_finite) {
    validate(logits, n, scratch, pinned_result);
    auto result = static_cast<Result *>(scratch);
    auto parts = reinterpret_cast<Maximum *>(static_cast<unsigned char *>(scratch) + 256);
    int count = (n + threads - 1) / threads;
    maxima<<<count, threads, 0, stream>>>(logits, n, parts);
    best_token<<<1, threads, 0, stream>>>(parts, count, result);
    auto got = download(stream, result, pinned_result);
    if (require_finite && (got.status & nonfinite)) throw std::runtime_error("No finite Dory logits");
    return got.token;
}

bool sample_top_p(cudaStream_t stream, const float *logits, int n, void *scratch,
                  void *pinned_result, const strata::nemochonk::NcSamplingParams &params,
                  std::mt19937_64 &rng, int &token) {
    validate(logits, n, scratch, pinned_result);
    if (!top_p_supported(params)) return false;
    auto result = static_cast<Result *>(scratch);
    // Copying this small state preserves the precise host generator and
    // lets a fallback execute its original draw, without skipping RNG steps.
    auto next_rng = rng;
    const double unit = std::uniform_real_distribution<double>(0.0, 1.0)(next_rng);
    enqueue_top_p(stream,logits,n,scratch,params,unit,result);
    auto got = download(stream, result, pinned_result);
    if (got.status & fallback) return false;
    if (got.token < 0 || got.token >= n) throw std::runtime_error("Invalid Dory sample");
    token = got.token;
    rng = next_rng;
    return true;
}

bool sample_batch(cudaStream_t stream,const float *logits,int rows,int n,void *scratch,
                  void *pinned_result,const strata::nemochonk::NcSamplingParams &params,
                  const std::mt19937_64 &rng,SampleChoice *out,std::mt19937_64 *after_rows) {
    validate(logits,n,scratch,pinned_result);
    if(rows<1 || rows>sampling_max_rows || !out || !after_rows)
        throw std::invalid_argument("Invalid Dory sample batch");
    const bool greedy=params.temp<=0.f;
    if(!greedy && !top_p_supported(params)) return false;
    auto results=static_cast<Result *>(scratch);
    auto parts=reinterpret_cast<Maximum *>(static_cast<unsigned char *>(scratch)+256);
    auto forecast=rng;
    for(int row=0;row<rows;++row) {
        const auto source=logits+size_t(row)*n;
        if(greedy) {
            const int count=(n+threads-1)/threads;
            maxima<<<count,threads,0,stream>>>(source,n,parts);
            best_token<<<1,threads,0,stream>>>(parts,count,results+row);
        } else {
            const double unit=std::uniform_real_distribution<double>(0.0,1.0)(forecast);
            enqueue_top_p(stream,source,n,scratch,params,unit,results+row);
        }
        after_rows[row]=forecast;
    }
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(pinned_result,results,rows*sizeof(Result),cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    // Leave flags uninterpreted until the caller reaches each row. A later
    // rejected branch may contain invalid logits and must not fail the prefix.
    std::memcpy(out,pinned_result,rows*sizeof(Result));
    return true;
}
} // namespace dory
