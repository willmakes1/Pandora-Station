#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace dory {
enum class Activation { plain, add, adapter, squared_relu };
void pack_linear(cudaStream_t,int,int,const void*,void*);
void expand_linear(cudaStream_t,int,int,const void*,void*);
void linear(cudaStream_t,cublasHandle_t,int,int,int,const void*,const float*,float*,void*,
            const void*,Activation,const float*,bool tensor_cores=false,bool exact=false);
}
