#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstddef>

namespace dory {
enum class Activation { plain, add, adapter, squared_relu };
void pack_linear(cudaStream_t,int,int,const void*,void*);
void expand_linear(cudaStream_t,int,int,const void*,void*);
void linear(cudaStream_t,cublasHandle_t,int,int,int,const void*,const float*,float*,void*,
            const void*,Activation,const float*,bool tensor_cores=false,bool exact=false);
// Q4_0 matrices use contiguous nibble bytes followed by FP16 group scales.
// Raw embedding rows retain the GGUF layout: FP16 scale, then 16 nibble bytes.
void quantize_q8_q4(cudaStream_t,int,int,const void*,void*);
void quantize_q8_q4_raw(cudaStream_t,int,int,const void*,void*);
void quantize_q8_q4_host(int,int,const void*,void*);
void pack_q4_linear(cudaStream_t,int,int,const void*,void*);
void expand_q4_linear(cudaStream_t,int,int,const void*,void*);
void unpack_q4_rows(cudaStream_t,int,int,const void*,float*);
void linear_q4(cudaStream_t,cublasHandle_t,int,int,int,const void*,const float*,float*,void*,
               const void*,Activation,const float*,bool tensor_cores=false,bool exact=false);
// Direct K-quants preserve GGUF values: Q4_K (12), Q6_K (14). Packed matrices
// store the same codes/scales in aligned planes; embedding rows remain raw.
// A nonzero output stride supports mixed-format fused projection groups.
std::size_t packed_k_bytes(int,int,int);
void pack_k_linear(cudaStream_t,int,int,int,const void*,void*);
void expand_k_linear(cudaStream_t,int,int,int,const void*,void*,bool packed=false);
void unpack_k_rows(cudaStream_t,int,int,int,const void*,float*);
// Prepare once for the same batch, input width and activation. Scratch retains
// quantized bytes, FP32 scales and (when needed) Q4_K sums at its usual offsets.
// Set need_sums when any prepared consumer is Q4_K.
// Reuse it only until another operation writes scratch, on the same stream.
void linear_k_prepare(cudaStream_t,int,int,const float*,void*,Activation,const float*,bool need_sums);
void linear_k_prepared(cudaStream_t,int,int,int,int,const void*,float*,const void*,
                       int output_stride=0,bool packed=false);
void linear_k(cudaStream_t,cublasHandle_t,int,int,int,int,const void*,const float*,float*,void*,
              const void*,Activation,const float*,bool exact=false,int output_stride=0,bool packed=false);
}
