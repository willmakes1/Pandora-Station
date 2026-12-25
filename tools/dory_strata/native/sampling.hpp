#pragma once

#include <cuda_runtime.h>
#include "../vendor/nc_sampling.hpp"

namespace dory {
enum SampleStatus { sample_invalid=1, sample_fallback=2, sample_nonfinite=4 };
struct SampleChoice { int token, status, cutoff, reserved; };
constexpr int sampling_max_rows=16;
constexpr int sampling_result_bytes=sizeof(SampleChoice)*sampling_max_rows;

int greedy_token(cudaStream_t,const float*,int,void*,void*,bool);
bool sample_top_p(cudaStream_t,const float*,int,void*,void*,
                  const strata::nemochonk::NcSamplingParams&,std::mt19937_64&,int&);

// Queue a draft argmax without a host transfer. Invalid logits yield a safe
// token zero and set sample_invalid; the caller must reject that proposal.
void greedy_device(cudaStream_t,const float*,int,void*,int*,int*);

// Logit rows are contiguous; pinned_result holds sampling_result_bytes bytes.
// Returns choices/status and forecast RNG states without changing the RNG.
// The caller consumes rows lazily and handles flags only for a reached row;
// discarded speculative rows must never cause an error or consume RNG.
// false requests the unchanged sequential sampler for unsupported filters.
bool sample_batch(cudaStream_t,const float*,int,int,void*,void*,
                  const strata::nemochonk::NcSamplingParams&,const std::mt19937_64&,
                  SampleChoice*,std::mt19937_64*);
}
