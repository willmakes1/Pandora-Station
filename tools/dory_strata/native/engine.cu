// Native single-device Strata backend for the NVIDIA Dory 2.0 4B Q8_0 checkpoint.
// One physical set of weights; each invocation of a recurrent layer has a
// distinct convolution, delta state or attention history. No llama/ggml APIs.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include "projections.hpp"
#include "dory_sampling.hpp"
#include "sampling.hpp"
#include "memory.hpp"
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <cstring>
#include <cmath>

namespace dory {
void attention(cudaStream_t,int,const int*,int,const float*,const float*,const float*,void*,float*,float*,bool);
void gdp(cudaStream_t,int,const float*,const float*,const float*,const float*,const float*,const float*,
         const float*,const float*,const float*,const float*,float*,float*,float*,float*,float*,int);
namespace {
using namespace strata::nemochonk;
using std::string;
constexpr int D=memory::width, V=memory::vocabulary, B=memory::batch, row_size=memory::row_bytes;
constexpr int delta=memory::delta, recurrent=memory::recurrent;
constexpr const auto &pattern=memory::layers;
constexpr int pre=memory::first_recurrent, end=memory::last_recurrent;
constexpr int blocks=memory::blocks, max_drafts=memory::max_drafts;
__global__ void back_up(int *pos,int n) { *pos-=n; }

constexpr int device_drafts=4;
struct DraftBatch {
    int anchor=0, base=0, eos=-1, count=0, stopped=0, invalid=0;
    int ids[device_drafts]={}, status[device_drafts]={};
};
__global__ void draft_input(const unsigned char *embedding,unsigned char *row,int *position,
                            const DraftBatch *batch,int step) {
    // Remaining graph steps after EOS use a safe row and are rolled back.
    // They cannot turn a valid shorter proposal into an error.
    const int id=batch->stopped?0:(step?batch->ids[step-1]:batch->anchor);
    for(int i=threadIdx.x;i<row_size;i+=blockDim.x) row[i]=embedding[size_t(id)*row_size+i];
    if(!threadIdx.x) *position=batch->base+step;
}
__global__ void draft_result(DraftBatch *batch,int step) {
    if(!threadIdx.x && !batch->stopped) {
        if((batch->status[step]&sample_invalid) || batch->ids[step]<0 || batch->ids[step]>=V) {
            batch->invalid=batch->stopped=1;
        } else {
            batch->count=step+1;
            if(batch->ids[step]==batch->eos) batch->stopped=1;
        }
    }
}

// All proposal positions are selected together. No target RNG and no host
// round trip per token; ties use the lowest token ID, as in greedy decode.
__global__ void proposal_argmax(const float *logits,int *ids) {
    __shared__ float values[256];
    __shared__ int indices[256], invalid[256];
    int t=threadIdx.x, best=V, bad=0;
    float value=-CUDART_INF_F;
    const float *row=logits+size_t(blockIdx.x)*V;
    for(int i=t;i<V;i+=256) {
        float v=row[i];
        bad|=isnan(v) || v==CUDART_INF_F;
        if(v>value || (v==value && i<best)) { value=v; best=i; }
    }
    values[t]=value; indices[t]=best; invalid[t]=bad;
    __syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(t<stride) {
            float v=values[t+stride]; int id=indices[t+stride];
            if(v>values[t] || (v==values[t] && id<indices[t])) {
                values[t]=v; indices[t]=id;
            }
            invalid[t]|=invalid[t+stride];
        }
        __syncthreads();
    }
    if(!t) ids[blockIdx.x]=invalid[0] || !isfinite(values[0])?-1:indices[0];
}

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(string("Dory CUDA: ")+cudaGetErrorString(rc));
}
void require(bool ok,const string &message) {
    if (!ok) throw std::runtime_error(message);
}
__global__ void unpack(const unsigned short *raw,float *out) {
    int i=blockIdx.x*256+threadIdx.x;
    auto p=raw+(i/32)*17;
    out[i]=__half2float(__ushort_as_half(*p))*reinterpret_cast<const signed char*>(p+1)[i%32];
}
__global__ void embed_condition(float *dst,float progress,float budget) {
    int i=threadIdx.x;
    float v=(i<256?progress:budget)*100.f*expf((-logf(100.f)/128)*(i%128));
    dst[i]=i%256<128?cosf(v):sinf(v);
}
__global__ void bias(float *x,const float *add,float shift,bool silu) {
    int i=blockIdx.x*256+threadIdx.x;
    float y=x[i]+add[i]+shift;
    x[i]=silu?y/(1+expf(-y)):y;
}
__global__ void normalize(const float *x,const float *w,float *out,const float *gamma=nullptr,
                          const float *beta=nullptr,const float *mix=nullptr,const float *skip=nullptr) {
    __shared__ float sums[8];
    int t=threadIdx.x, base=blockIdx.x*D;
    float sum=0.f;
    #pragma unroll
    for (int j=t;j<D;j+=256) {
        float v=x[base+j]; sum+=v*v;
    }
    for(int d=16;d;d>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,d);
    if (!(t%32)) sums[t/32]=sum;
    __syncthreads();
    if (t<32) {
        float total=t<8?sums[t]:0.f;
        for (int d=16;d;d>>=1) total+=__shfl_xor_sync(0xffffffffu,total,d);
        if (!t) sums[0]=rsqrtf(total/D+1.e-5f);
    }
    __syncthreads();
    for (int j=t;j<D;j+=256) {
        float v=x[base+j]*sums[0]*w[j];
        if (gamma) v=v*gamma[j]+beta[j];
        if (mix) v+=mix[j]*skip[base+j];
        out[base+j]=v;
    }
}
__global__ void add(float *dst,const float *a,const float *b,const float *gate=nullptr) {
    int i=blockIdx.x*256+threadIdx.x;
    dst[i]=a[i]+b[i]*(gate?gate[i%D]:1.f);
}
// Attention consumes contiguous Q, K, V planes. GDP reads packed rows directly.
__global__ void split_attention(const float *src,float *dst,int n) {
    constexpr int total=5120;
    int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    if(i>=total) return;
    const int offset=i<D?0:(i<D+1024?D:D+1024);
    const int width=i<D?D:1024;
    dst[offset*n+t*width+i-offset]=src[t*total+i];
}
__global__ void update_state(float *state,const float *y,const float *b,const float *bias,
                             const float *alpha,const float *gate) {
    int i=blockIdx.x*256+threadIdx.x, j=i%D;
    float a=alpha[j];
    float beta=(a>20.f?a:log1pf(expf(a)))/(1.f+expf(-(b[i]+bias[j])));
    float prev=state[i], next=prev+beta*(y[i]-prev);
    state[i]=prev+gate[j]*(next-prev);
}

struct Weight { void *data; int in,out,type; void *prefill=nullptr; };
struct Mod { float *gamma=nullptr,*beta=nullptr,*gate=nullptr,*adapter=nullptr; };
struct Loop { float *gamma=nullptr,*beta=nullptr,*mix=nullptr,*exit=nullptr; };
struct Path {
    int loops=0, pos=0, bytes=0;
    float *states=nullptr, *constants=nullptr, *logits=nullptr;
    std::vector<void*> kv;
    Loop cond[4];
    Mod layers[124];
    cudaGraphExec_t exec[max_drafts+1]={};
    cudaGraphExec_t block_exec[max_drafts+1]={}, proposal_exec[memory::max_parallel+1]={};
    cudaGraphExec_t draft_exec[2][device_drafts]={};
    float *history=nullptr;
    float *snapshot(int i) { return history+size_t(i)*(bytes/sizeof(float)); }
    void drop() {
        for(auto &e:exec) if(e) { cudaGraphExecDestroy(e); e=nullptr; }
        for(auto &e:block_exec) if(e) { cudaGraphExecDestroy(e); e=nullptr; }
        for(auto &e:proposal_exec) if(e) { cudaGraphExecDestroy(e); e=nullptr; }
        for(auto &row:draft_exec) for(auto &e:row) if(e) { cudaGraphExecDestroy(e); e=nullptr; }
    }
};

struct Engine {
    cudaStream_t stream=nullptr;
    cudaEvent_t staged=nullptr;
    cublasHandle_t blas=nullptr;
    std::vector<void*> allocations;
    std::map<string,Weight> weights;
    std::vector<unsigned char> embedding;
    unsigned char *host=nullptr;
    unsigned char *device_embedding=nullptr;
    DraftBatch *draft_batch=nullptr;
    void *sample_result=nullptr;
    size_t prefill_bytes=0;
    unsigned short *rows=nullptr;
    int *position=nullptr;
    float *scratch=nullptr,*arena=nullptr,*tape=nullptr;
    float *proposal_states=nullptr,*proposal_logits=nullptr;
    int *proposal_ids=nullptr,*proposal_host=nullptr;
    std::vector<float> scores=std::vector<float>(V);
    NcSamplingParams params;
    NcSamplingDist dist;
    pandora_dory::Workspace sample_buf;
    std::mt19937_64 rng;
    SampleChoice draw_cache[max_drafts]={};
    std::mt19937_64 forecast_rng[max_drafts], consumed_rng[max_drafts];
    int guesses[max_drafts]={}, matched=0;
    bool sample_cache_attempted=false, sample_cache_valid=false;
    Path shared,target,draft;
    int capacity=0, limit=0, depth=0, proposed=0, drawn=0;
    int parallel_window=0;
    bool block_verified=false;
    bool verified=false, ready=false, tensor_cores=false;
    bool drafting() const { return depth>0 && target.loops>1; }

    ~Engine() {
        if(stream) cudaStreamSynchronize(stream);
        shared.drop(); target.drop(); draft.drop();
        if (blas) cublasDestroy(blas);
        if (host) cudaFreeHost(host);
        if (sample_result) cudaFreeHost(sample_result);
        if (proposal_host) cudaFreeHost(proposal_host);
        for (auto p:allocations) cudaFree(p);
        if(staged) cudaEventDestroy(staged);
        if(stream) cudaStreamDestroy(stream);
    }
    [[noreturn]] void memory_error(const char *purpose,size_t bytes,bool planned=false) {
        size_t free=0,total=0;
        const bool known=cudaMemGetInfo(&free,&total)==cudaSuccess;
        const auto needed=(bytes+memory::mib-1)/memory::mib;
        throw std::runtime_error(string("Dory GPU memory: ")+(planned?"needs at least ":"could not allocate ")+
            std::to_string(needed)+" MiB for "+purpose+
            (known?"; "+std::to_string(free/memory::mib)+" MiB currently free":"")+
            " (context "+std::to_string(capacity)+", loops "+std::to_string(limit)+
            ", draft tokens "+std::to_string(depth)+"). Close other GPU apps or choose a GPU/context that fits in Agent Config. Settings were not changed.");
    }
    void check_allocation(cudaError_t rc,size_t bytes,const char *purpose) {
        if(rc==cudaErrorMemoryAllocation) memory_error(purpose,bytes);
        check(rc);
    }
    template<class T> T *alloc(size_t n) {
        T *p=nullptr;
        check_allocation(cudaMalloc(&p,n*sizeof(T)),n*sizeof(T),"model and runtime buffers");
        allocations.push_back(p); return p;
    }
    void init(int loops,int length,int count) {
        require(loops>=1 && loops<=4 && length>0 && length<=262144,"Invalid Dory capacity");
        require(count>=0 && count<=max_drafts,"Invalid Dory draft count");
        capacity=length; limit=loops; depth=loops>1?count:0;
        int device=0; cudaDeviceProp properties{};
        check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&properties,device));
        require(memory::supported(properties.major,properties.minor,properties.warpSize,
                                  properties.maxThreadsPerBlock,properties.sharedMemPerBlock),
                "Dory CUDA requires an NVIDIA GPU with compute capability 7.5 or newer, "
                "512 threads per block and at least 40 KiB shared memory. Select a supported GPU or another engine in Agent Config.");
        // Resolve a baseline kernel before uploading several GiB of weights.
        // This also exercises the forward-compatible PTX route on a newer GPU.
        cudaFuncAttributes kernel{};
        const auto kernel_status=cudaFuncGetAttributes(&kernel,back_up);
        require(kernel_status==cudaSuccess,
                string("Dory CUDA startup kernel check: ")+cudaGetErrorString(kernel_status)+
                ". If the GPU is supported, update its NVIDIA driver or rebuild the Dory CUDA runtime for it.");
        tensor_cores=memory::int8_tensor_cores(properties.major,properties.minor);
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&staged,cudaEventDisableTiming));
        require(cublasCreate(&blas)==CUBLAS_STATUS_SUCCESS &&
                cublasSetStream(blas,stream)==CUBLAS_STATUS_SUCCESS,"Could not start Dory cuBLAS");
    }
    void upload(const string &name,int in,int out,int type,const void *src,size_t n) {
        require(!ready && !weights.count(name) && src && in>0 && in<=12288 && out>0 && out<=V &&
                ((type==8 && !(in%32) && n==size_t(in)*out/32*34) ||
                 (type==0 && n==size_t(in)*out*4)),"Invalid Dory weight: "+name);
        // The embedding lookup reads only the selected rows from system RAM.
        if (name=="token_embd.weight") {
            require(in==D && out==V && type==8,"Wrong embedding format");
            embedding.resize(n); memcpy(embedding.data(),src,n); return;
        }
        void *dst=alloc<unsigned char>(n);
        if (type==8) {
            void *tmp=nullptr; check_allocation(cudaMalloc(&tmp,n),n,"temporary model upload");
            try {
                check(cudaMemcpyAsync(tmp,src,n,cudaMemcpyHostToDevice,stream));
                pack_linear(stream,in,out,tmp,dst);
                check(cudaStreamSynchronize(stream));
            } catch(...) { cudaFree(tmp); throw; }
            check(cudaFree(tmp));
        } else check(cudaMemcpy(dst,src,n,cudaMemcpyHostToDevice));
        weights.emplace(name,Weight{dst,in,out,type});
    }
    const float *vec(const string &name,int x=D,int y=1) {
        const auto &w=weights.at(name);
        require(w.type==0 && w.in==x && w.out==y,"Wrong Dory vector: "+name);
        return static_cast<float*>(w.data);
    }
    void mm(const string &name,int n,const float *x,float *dst,int in=D,int out=D,
            Activation mode=Activation::plain,const float *side=nullptr,bool exact=false) {
        const auto &w=weights.at(name+".weight");
        require(w.type==8 && w.in==in && w.out==out,"Wrong Dory matrix: "+name);
        linear(stream,blas,n,in,out,w.data,x,dst,scratch,w.prefill,mode,side,tensor_cores,exact);
    }
    void project(const string &name,const float *x,float *out,int width=D,float shift=0.f,int in=256,bool act=false) {
        mm(name,1,x,out,in,width);
        bias<<<width/256,256,0,stream>>>(out,vec(name+".bias",width),shift,act);
    }
    void reserve(Path &p,int loops) {
        const bool front=&p==&shared;
        const auto kind=front?memory::Part::shared:(&p==&draft?memory::Part::draft:memory::Part::target);
        const auto plan=memory::path(kind,loops,capacity,depth,parallel_window);
        for(int i=0;i<plan.caches;++i) p.kv.push_back(alloc<unsigned char>(plan.cache_bytes));
        p.bytes=int(plan.state);
        p.states=alloc<float>(plan.state/sizeof(float));
        if(plan.history) p.history=alloc<float>(plan.history/sizeof(float));
        if (front) return;
        p.constants=alloc<float>(plan.constants/sizeof(float));
        p.logits=alloc<float>(plan.logits/sizeof(float));
    }
    void configure(Path &p,int loops) {
        if (p.loops==loops) return;
        check(cudaStreamSynchronize(stream));
        p.drop();
        float *next=p.constants;
        auto store=[&](const string &name,float shift=0.f,int width=D){
            auto ptr=next; next+=width;
            project(name,arena+768,ptr,width,shift);
            return ptr;
        };
        int j=pre;
        for(int k=0;k<loops;++k) {
            embed_condition<<<1,512,0,stream>>>(arena,float(k+1)/loops,float(loops)/4);
            project("loop_cond_up",arena,arena+512,256,0,512,true);
            project("loop_cond_down",arena+512,arena+768,256);
            Loop &c=p.cond[k];
            if(k) {
                c.gamma=store("loop_entry_gamma",1); c.beta=store("loop_entry_beta");
                c.mix=store("loop_input_mix");
            }
            c.exit=store("loop_exit_gate",k?0.f:1.f);
            for(int i=pre;i<(k+1==loops?blocks:end);++i) {
                auto key="blk."+std::to_string(i)+".loop_";
                auto &z=p.layers[j++];
                z.gamma=store(key+"gamma",1); z.beta=store(key+"beta");
                z.gate=store(key+"gate",1); z.adapter=store(key+"adapter_gate",0,256);
            }
        }
        check(cudaStreamSynchronize(stream));
        p.loops=loops;
    }
    // Combine projections of the same activation once at load time. Each
    // projection formerly quantized the same input and launched separately.
    // Keep the existing Q8 bytes and scales, with no second resident copy.
    void fuse(int index) {
        bool recurrent_layer=pattern[index]=='M';
        string prefix="blk."+std::to_string(index)+".";
        const char *names[]={"attn_q","attn_k","attn_v","attn_gate","ssm_alpha","ssm_beta"};
        const int widths[]={512,1536,9216,D,96,288}, attn[]={D,1024,1024};
        int total=recurrent_layer?14720:5120, offset=0;
        auto merged=alloc<unsigned char>(row_size*total);
        for(int i=0;i<(recurrent_layer?6:3);++i) {
            auto name=prefix+names[i]+".weight";
            auto w=weights.at(name);
            require(w.type==8 && w.in==D && w.out==(recurrent_layer?widths[i]:attn[i]),"Invalid projection: "+name);
            auto src=static_cast<unsigned char*>(w.data);
            check(cudaMemcpyAsync(merged+offset*D,src,D*w.out,cudaMemcpyDeviceToDevice,stream));
            check(cudaMemcpyAsync(merged+total*D+offset*D/16,src+D*w.out,D*w.out/16,cudaMemcpyDeviceToDevice,stream));
            check(cudaStreamSynchronize(stream));
            auto it=std::find(allocations.begin(),allocations.end(),w.data);
            require(it!=allocations.end(),"Unknown Dory projection");
            check(cudaFree(w.data)); allocations.erase(it); weights.erase(name);
            offset+=w.out;
        }
        weights.emplace(prefix+"fused.weight",Weight{merged,D,total,8});
    }
    // Optional raw Q8 lookup: keep context/state first and preserve headroom.
    // Host lookup remains available on cards where the extra table cannot fit.
    void cache_embedding() {
        if(!depth) return;
        size_t free_bytes=0,total=0;
        check(cudaMemGetInfo(&free_bytes,&total));
        if(!memory::fits_optional_embedding(free_bytes,sizeof(DraftBatch))) return;
        void *ptr=nullptr;
        auto rc=cudaMalloc(&ptr,memory::embedding_bytes+sizeof(DraftBatch));
        if(rc==cudaErrorMemoryAllocation) { cudaGetLastError(); return; }
        check(rc);
        allocations.push_back(ptr);
        device_embedding=static_cast<unsigned char*>(ptr);
        draft_batch=reinterpret_cast<DraftBatch*>(device_embedding+memory::embedding_bytes);
        check(cudaMemcpyAsync(device_embedding,embedding.data(),embedding.size(),cudaMemcpyHostToDevice,stream));
    }
    // Keep selected recurrent projections in the same FP16 format used by
    // cuBLAS. This is a bounded, disposable GPU cache, never a second model.
    // Reserve all sequence state first and keep at least 2 GiB free. A small
    // card can stay entirely on the existing tile-at-a-time conversion path.
    void cache_recurrent() {
        if (limit<2) return;
        constexpr size_t mib=memory::mib, reserve_bytes=memory::optional_reserve_bytes;
        size_t free_bytes=0,total=0;
        check(cudaMemGetInfo(&free_bytes,&total));
        if (free_bytes<=reserve_bytes) return;
        const size_t budget=std::min(2048*mib,free_bytes-reserve_bytes);
        for (const char *suffix:{"ffn_up","ffn_down","fused","ssm_out","attn_output"}) {
            for (int i=pre;i<end;++i) {
                auto it=weights.find("blk."+std::to_string(i)+"."+suffix+".weight");
                if(it==weights.end()) continue;
                Weight &w=it->second;
                size_t bytes=size_t(w.in)*w.out*sizeof(__half);
                if(bytes>budget-prefill_bytes) continue;
                void *ptr=nullptr;
                auto result=cudaMalloc(&ptr,bytes);
                if(result==cudaErrorMemoryAllocation) { cudaGetLastError(); return; }
                check(result);
                allocations.push_back(ptr);
                expand_linear(stream,w.in,w.out,w.data,ptr);
                check(cudaGetLastError());
                w.prefill=ptr;
                prefill_bytes+=bytes;
            }
        }
    }
    void finish() {
        require(!ready && weights.size()==773 && !embedding.empty(),"Incomplete Dory model");
        // Weights are already resident. Check remaining mandatory allocations
        // before building KV/state; optional prefill cache is deliberately absent.
        // This is a lower bound: fragmentation/driver work can still cause OOM,
        // which the allocation path reports without changing any model setting.
        size_t free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        const size_t needed=memory::required_after_upload(limit,capacity,depth,parallel_window);
        if(free<needed) memory_error("context, state and workspace",needed,true);
        for(int i=0;i<blocks;++i) if(pattern[i]!='-') fuse(i);
        check(cudaMallocHost(&host,B*row_size+sizeof(int)));
        check(cudaMallocHost(&sample_result,sampling_result_bytes));
        rows=alloc<unsigned short>(B*row_size/2);
        position=alloc<int>(1);
        scratch=alloc<float>(memory::scratch_bytes/sizeof(float));
        arena=alloc<float>(memory::arena_bytes/sizeof(float));
        reserve(shared,1);
        reserve(target,limit);
        configure(target,limit);
        if (depth) {
            reserve(draft,1);
            // Row before tape carries an accepted last token into the next draft.
            tape=alloc<float>((depth+2)*D)+D;
            configure(draft,1);
        }
        if(parallel_window) {
            proposal_states=alloc<float>((shared.bytes+draft.bytes)/sizeof(float));
            proposal_logits=alloc<float>(size_t(parallel_window)*V);
            proposal_ids=alloc<int>(parallel_window);
            check(cudaMallocHost(&proposal_host,parallel_window*sizeof(int)));
        }
        cache_embedding();
        cache_recurrent();
        check(cudaStreamSynchronize(stream));
        ready=true;
    }

    // The first 14 blocks have no loop conditioning. The suffix reads their
    // activations without mutating them, so both depths can consume the same rows.
    void forward(Path &p,int n,int outputs,bool exact=false,bool save_states=false,float *destination=nullptr) {
        // Proposal logits may have many rows without being a verification.
        // Explicit destination opts out of implicit legacy verification mode.
        const bool verification=exact || (outputs>1 && !destination);
        const bool history=save_states || (outputs>1 && !destination);
        auto matrix=[&](const string &name,int count,const float *x,float *dst,int in=D,int out=D,
                        Activation mode=Activation::plain,const float *side=nullptr) {
            mm(name,count,x,dst,in,out,mode,side,verification);
        };
        const int span=n*D, grids=span/256;
        float *input=arena,*state=input+span,*start=state+span,*cur=start+span;
        float *u=cur+span,*small=u+span,*tmp=small+256*n,*out=tmp+span;
        float *q=out+span,*aux=q+14720*n;
        int m=0,h=0,j=&p==&shared?0:pre;
        auto layer=[&](int i,float *x) {
            const auto &modes=p.layers[j++];
            auto key="blk."+std::to_string(i)+".";
            normalize<<<n,256,0,stream>>>(x,vec(key+"attn_norm.weight"),u,modes.gamma,modes.beta);
            if(modes.gamma) {
                matrix(key+"loop_adapter_down",n,u,small,D,256);
                matrix(key+"loop_adapter_up",n,small,tmp,256,D,Activation::adapter,modes.adapter);
            }
            auto mode=modes.gamma?Activation::add:Activation::plain;
            if(pattern[i]=='-') {
                matrix(key+"ffn_up",n,u,q,D,12288,mode,tmp);
                matrix(key+"ffn_down",n,q,out,12288,D,Activation::squared_relu);
            } else if(pattern[i]=='*') {
                auto k=q+span,v=k+1024*n;
                matrix(key+"fused",n,u,n==1?q:aux,D,5120,mode,tmp);
                if(n>1) split_attention<<<dim3(20,n),256,0,stream>>>(aux,q,n);
                attention(stream,n,position,capacity,q,k,v,p.kv.at(h++),scratch,tmp,verification);
                matrix(key+"attn_output",n,tmp,out);
            } else {
                matrix(key+"fused",n,u,q,D,14720,mode,tmp);
                auto mem=p.states+m*recurrent;
                gdp(stream,n,q,q+512,q+2048,q+11264,q+14336,q+14432,vec(key+"ssm_a",96),vec(key+"ssm_dt.bias",96),
                    vec(key+"ssm_conv1d.weight",4,11264),vec(key+"ssm_norm.weight"),
                    mem,mem+delta,aux,tmp,history?p.history+m*recurrent:nullptr,p.bytes/sizeof(float));
                ++m;
                matrix(key+"ssm_out",n,tmp,out);
            }
            add<<<grids,256,0,stream>>>(x,x,out,modes.gate);
        };
        if (&p==&shared) {
            unpack<<<grids,256,0,stream>>>(rows,input);
            for (int i=0;i<pre;i++) layer(i,input);
            return;
        }
        const int bytes=span*sizeof(float);
        check(cudaMemcpyAsync(state,input,bytes,cudaMemcpyDeviceToDevice,stream));
        for (int k=0;k<p.loops;++k) {
            const auto &c=p.cond[k];
            add<<<grids,256,0,stream>>>(start,state,input);
            if(k) normalize<<<n,256,0,stream>>>(start,vec("loop_entry_norm.weight"),cur,c.gamma,c.beta,c.mix,input);
            else check(cudaMemcpyAsync(cur,start,bytes,cudaMemcpyDeviceToDevice,stream));
            for(int i=pre;i<end;++i) layer(i,cur);
            matrix("state_update",n,start,tmp);
            update_state<<<grids,256,0,stream>>>(state,cur,tmp,vec("state_update.bias"),vec("state_alpha.weight"),c.exit);
        }
        for(int i=end;i<blocks;++i) layer(i,state);
        if (!outputs) return;
        normalize<<<outputs,256,0,stream>>>(state+(n-outputs)*D,vec("output_norm.weight"),u);
        int last=&p==&target?depth:0;
        matrix("output",outputs,u,destination?destination:p.logits+(last+1-outputs)*V,D,V);
    }
    void stage(const int *ids,int n,int pos) {
        require(ready && n>0 && n<=B && pos>=0 && pos+n<=capacity,"Invalid Dory evaluation range");
        check(cudaEventSynchronize(staged));
        for(int i=0;i<n;++i) {
            require(ids[i]>=0 && ids[i]<V,"Invalid Dory token");
            memcpy(host+i*row_size,embedding.data()+size_t(ids[i])*row_size,row_size);
        }
        memcpy(host+B*row_size,&pos,sizeof(int));
        check(cudaMemcpyAsync(position,host+B*row_size,sizeof(int),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(rows,host,n*row_size,cudaMemcpyHostToDevice,stream));
        check(cudaEventRecord(staged,stream));
    }
    template<typename F> void launch(cudaGraphExec_t &exec,F fn) {
        if (!exec) {
            cudaGraph_t graph=nullptr;
            check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            try { fn(); }
            catch(...) {
                cudaStreamEndCapture(stream,&graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            check(cudaStreamEndCapture(stream,&graph));
            auto status=cudaGraphInstantiate(&exec,graph,0);
            cudaGraphDestroy(graph);
            check(status);
        }
        check(cudaGraphLaunch(exec,stream));
    }
    void eval(const int *ids,int n,bool output) {
        require(!proposed && (!drafting() || draft.pos==target.pos),"Dory prefill out of step");
        stage(ids,n,target.pos);
        auto both=[&]() {
            forward(shared,n,0);
            forward(target,n,output?1:0);
            if (drafting()) forward(draft,n,0);
        };
        if (output && n==1) launch(target.exec[0],both);
        else { both(); check(cudaGetLastError()); }
        target.pos+=n;
        if (drafting()) draft.pos=target.pos;
    }
    void device_copy(void *dst,const void *src,size_t n) {
        check(cudaMemcpyAsync(dst,src,n,cudaMemcpyDeviceToDevice,stream));
    }
    void front(int token) {
        stage(&token,1,target.pos+proposed);
        launch(shared.exec[0],[&](){ forward(shared,1,0); });
        device_copy(tape+proposed*D,arena,D*sizeof(float));
    }
    int propose(int token) {
        int lag=target.pos+proposed-draft.pos;
        require(drafting() && !verified && proposed<depth && target.pos>0 &&
                (lag==0 || (lag==1 && !proposed)),"Dory draft out of step");
        front(token);
        device_copy(shared.snapshot(proposed),shared.states,shared.bytes);
        // If every guess matched, batch the final accepted row with this one.
        // Only the one-loop suffix still needs to consume that row.
        launch(draft.exec[lag],[&]() {
            if (lag) {
                back_up<<<1,1,0,stream>>>(position,1);
                device_copy(arena,tape-D,2*D*sizeof(float));
            }
            forward(draft,1+lag,1);
        });
        if (proposed+1<depth) device_copy(draft.snapshot(proposed),draft.states,draft.bytes);
        draft.pos=target.pos+(++proposed);
        const int result=sample(draft);
        guesses[proposed-1]=result;
        return result;
    }
    int propose_many(int anchor,int count,int eos,int *out) {
        const int lag=target.pos-draft.pos;
        require(drafting() && !verified && !proposed && target.pos>0 && out &&
                count>=1 && count<=device_drafts && count<=depth &&
                anchor>=0 && anchor<V && eos>=-1 && eos<V && (lag==0 || lag==1),
                "Invalid Dory draft sequence");
        require(target.pos+count<=capacity,"Dory draft sequence exceeds context");
        if(!device_embedding) {
            int token=anchor,n=0;
            do { token=out[n++]=propose(token); } while(n<count && token!=eos);
            return n;
        }
        check(cudaEventSynchronize(staged));
        DraftBatch init{};
        init.anchor=anchor; init.base=target.pos; init.eos=eos;
        memcpy(host,&init,sizeof(init));
        check(cudaMemcpyAsync(draft_batch,host,sizeof(init),cudaMemcpyHostToDevice,stream));
        check(cudaEventRecord(staged,stream));
        // Mark speculative mutation before launch, including failure paths.
        // An invalid proposal must not leave an apparently reusable prefix.
        proposed=count;
        draft.pos=target.pos+count;
        launch(draft.draft_exec[lag][count-1],[&]() {
            for(int step=0;step<count;++step) {
                draft_input<<<1,256,0,stream>>>(device_embedding,reinterpret_cast<unsigned char*>(rows),
                                               position,draft_batch,step);
                forward(shared,1,0);
                device_copy(tape+step*D,arena,D*sizeof(float));
                device_copy(shared.snapshot(step),shared.states,shared.bytes);
                if(!step && lag) {
                    back_up<<<1,1,0,stream>>>(position,1);
                    device_copy(arena,tape-D,2*D*sizeof(float));
                }
                forward(draft,1+(!step && lag),1);
                if(step+1<depth) device_copy(draft.snapshot(step),draft.states,draft.bytes);
                greedy_device(stream,draft.logits,V,scratch,draft_batch->ids+step,draft_batch->status+step);
                draft_result<<<1,1,0,stream>>>(draft_batch,step);
            }
        });
        copy(host,draft_batch,sizeof(DraftBatch),cudaMemcpyDeviceToHost);
        DraftBatch result{};
        memcpy(&result,host,sizeof(result));
        require(!result.invalid && result.count>0 && result.count<=count,"Invalid Dory logits");
        if(result.count<count) {
            device_copy(shared.states,shared.snapshot(result.count-1),shared.bytes);
            device_copy(draft.states,draft.snapshot(result.count-1),draft.bytes);
        }
        proposed=result.count;
        draft.pos=target.pos+proposed;
        std::copy(result.ids,result.ids+proposed,guesses);
        std::copy(result.ids,result.ids+proposed,out);
        return proposed;
    }
    void parallel_propose(int anchor,const int *seeds,int count,int passes,int *out) {
        require(parallel_window && drafting() && !proposed && !verified && target.pos>0 &&
                count>0 && count<=parallel_window && passes>=1 && passes<=4 && seeds && out,
                "Invalid Dory parallel proposal");
        require(target.pos+count<=capacity,"Parallel proposal exceeds context");
        std::vector<int> inputs(count), guesses(seeds,seeds+count);
        for(int id:guesses) require(id>=0 && id<V,"Invalid parallel seed token");
        require(anchor>=0 && anchor<V,"Invalid parallel anchor");
        // The fixed fast path may leave one accepted row in the draft tape.
        // Align once before snapshotting, without replaying the shared prefix.
        if(draft.pos+1==target.pos) {
            stage(&anchor,1,draft.pos);
            device_copy(arena,tape-D,D*sizeof(float));
            forward(draft,1,0);
            draft.pos=target.pos;
        }
        require(draft.pos==target.pos,"Parallel draft prefix out of step");
        device_copy(proposal_states,shared.states,shared.bytes);
        device_copy(proposal_states+shared.bytes/sizeof(float),draft.states,draft.bytes);
        auto restore=[&]() {
            device_copy(shared.states,proposal_states,shared.bytes);
            device_copy(draft.states,proposal_states+shared.bytes/sizeof(float),draft.bytes);
        };
        try {
            for(int pass=0;pass<passes;++pass) {
                restore();
                inputs[0]=anchor;
                for(int i=1;i<count;++i) inputs[i]=guesses[i-1];
                stage(inputs.data(),count,target.pos);
                auto sweep=[&]() {
                    forward(shared,count,0);
                    forward(draft,count,count,false,false,proposal_logits);
                    proposal_argmax<<<count,256,0,stream>>>(proposal_logits,proposal_ids);
                };
                // Cache only the policy's small growth ladder (at most five
                // graphs), not every shortened tail near the output budget.
                const bool regular=count==4 || count==8 || count==16 || count==32 || count==64;
                if(regular) launch(draft.proposal_exec[count],sweep);
                else { sweep(); check(cudaGetLastError()); }
                copy(proposal_host,proposal_ids,count*sizeof(int),cudaMemcpyDeviceToHost);
                for(int i=0;i<count;++i) {
                    require(proposal_host[i]>=0,"Invalid parallel proposal logits");
                    guesses[i]=proposal_host[i];
                }
            }
            restore();
            check(cudaStreamSynchronize(stream));
            std::copy(guesses.begin(),guesses.end(),out);
        } catch(...) { restore(); cudaStreamSynchronize(stream); throw; }
    }
    void parallel_verify(int anchor,const int *guesses,int count) {
        require(parallel_window && drafting() && !proposed && !verified && guesses && count>0 &&
                count<=depth && draft.pos==target.pos,"Parallel verification out of step");
        std::vector<int> inputs(count+1);
        inputs[0]=anchor;
        std::copy(guesses,guesses+count,inputs.begin()+1);
        stage(inputs.data(),count+1,target.pos);
        // Dedicated graphs: legacy verifier graph slots have different inputs
        // and leave the draft one row behind after complete acceptance.
        launch(target.block_exec[count],[&]() {
            forward(shared,count+1,0,true,true);
            // Keep exact shared activations for the accepted-only draft
            // catch-up. Proposal activations are approximate and never reused
            // by the target or its committed recurrent state.
            device_copy(tape,arena,(count+1)*D*sizeof(float));
            forward(target,count+1,count+1,true,true);
        });
        proposed=count;
        std::copy(guesses,guesses+count,this->guesses);
        clear_draw_cache();
        verified=block_verified=true;
    }
    void verify(int last,int count) {
        require(drafting() && !verified && proposed && count==proposed &&
                draft.pos==target.pos+count,"Dory verify out of step");
        front(last);
        launch(target.exec[count],[&]() {
            back_up<<<1,1,0,stream>>>(position,count);
            device_copy(arena,tape,(count+1)*D*sizeof(float));
            forward(target,count+1,count+1);
        });
        clear_draw_cache();
        verified=true;
    }
    void clear_draw_cache() {
        drawn=matched=0;
        sample_cache_attempted=sample_cache_valid=false;
    }
    int draw(int index) {
        require(verified && index==drawn && index<proposed,"Dory draw out of step");
        if(!sample_cache_attempted) {
            sample_cache_attempted=true;
            sample_cache_valid=sample_batch(stream,target.logits+(depth-proposed)*V,proposed,V,
                                            scratch,sample_result,params,rng,draw_cache,forecast_rng);
        }
        int token=-1;
        if(sample_cache_valid) {
            const auto &choice=draw_cache[index];
            require(!(choice.status&sample_invalid),"Invalid Dory logits");
            if(params.temp<=0) require(!(choice.status&sample_nonfinite),"No finite Dory logits");
            if(choice.status&sample_fallback) sample_cache_valid=false;
            else {
                require(choice.token>=0 && choice.token<V,"Invalid Dory sample");
                token=choice.token;
                rng=forecast_rng[index];
            }
        }
        // Unsupported filters or numerically ambiguous sampling retain the
        // original sampler. Only reached rows consume RNG or surface errors.
        if(token<0) token=sample(target,proposed-index);
        consumed_rng[index]=rng;
        if(index==matched && token==guesses[index]) ++matched;
        ++drawn;
        return token;
    }
    void commit(int kept,bool settling=false) {
        require(verified && kept>0 && (settling?(kept<=drawn && kept<=matched+1):
                (kept==drawn || (kept==proposed+1 && drawn==proposed))),
                "Invalid Dory committed prefix");
        // Causal attention ignores KV rows at and beyond the new position.
        // Rewind all recurrent histories to the last verified input, together.
        if(block_verified) {
            if(kept<=proposed) {
                device_copy(shared.states,shared.snapshot(kept-1),shared.bytes);
                device_copy(target.states,target.snapshot(kept-1),target.bytes);
            }
            // The draft still owns the committed prefix. Advance it only over
            // inputs that survived target verification, reusing the shared
            // activations rather than replaying them or computing draft logits.
            // The position buffer still contains this block's starting offset.
            launch(draft.block_exec[kept-1],[&]() {
                device_copy(arena,tape,kept*D*sizeof(float));
                forward(draft,kept,0,kept>1);
            });
            draft.pos=target.pos+kept;
        } else if (kept<=proposed) {
            device_copy(shared.states,shared.snapshot(kept-1),shared.bytes);
            device_copy(target.states,target.snapshot(kept-1),target.bytes);
            if (kept<proposed) device_copy(draft.states,draft.snapshot(kept-1),draft.bytes);
            draft.pos=target.pos+kept;
        } else device_copy(tape-D,tape+proposed*D,D*sizeof(float));
        if(settling) rng=consumed_rng[kept-1];
        target.pos+=kept;
        proposed=0; clear_draw_cache(); verified=block_verified=false;
    }
    int settle(int consumed) {
        require(ready && consumed>0,"Invalid Dory settled prefix");
        if(proposed) {
            // The most recently delivered token remains an unevaluated
            // boundary. Retain only inputs belonging to the emitted prefix.
            const int kept=consumed-target.pos;
            require(verified && kept>0 && kept<=proposed,"Dory prefix cannot be settled exactly");
            commit(kept,true);
        }
        require(consumed==target.pos,"Dory settled prefix differs from evaluated input");
        if(drafting() && draft.pos+1==target.pos) {
            // Full acceptance leaves the one-loop suffix one row behind.
            // Reuse its exact shared activation; never replay shared/target.
            check(cudaEventSynchronize(staged));
            memcpy(host+B*row_size,&draft.pos,sizeof(int));
            check(cudaMemcpyAsync(position,host+B*row_size,sizeof(int),cudaMemcpyHostToDevice,stream));
            check(cudaEventRecord(staged,stream));
            device_copy(arena,tape-D,D*sizeof(float));
            forward(draft,1,0);
            draft.pos=target.pos;
        }
        require(!drafting() || draft.pos==target.pos,"Dory settled draft prefix differs");
        check(cudaStreamSynchronize(stream));
        return target.pos;
    }
    void copy(void *dst,const void *src,size_t n,cudaMemcpyKind kind) {
        check(cudaMemcpyAsync(dst,src,n,kind,stream)); check(cudaStreamSynchronize(stream));
    }
    int sample(Path &p,int back=0) {
        require(p.pos>0,"No Dory logits");
        const float *src=p.logits+((&p==&target?depth:0)-back)*V;
        if(&p==&draft || params.temp<=0)
            return greedy_token(stream,src,V,scratch,sample_result,&p==&target);
        int token;
        if(sample_top_p(stream,src,V,scratch,sample_result,params,rng,token)) return token;
        copy(scores.data(),src,V*sizeof(float),cudaMemcpyDeviceToHost);
        auto logits=scores.data();
        for(int i=0;i<V;++i)
            if(std::isnan(logits[i]) || logits[i]==std::numeric_limits<float>::infinity())
                throw std::runtime_error("Invalid Dory logits");
        pandora_dory::distribution(logits,V,params,dist,sample_buf);
        require(!dist.ids.empty() && std::isfinite(logits[dist.ids.front()]),"No finite Dory logits");
        return nc_sample_dist(dist,rng);
    }
    int checkpoint(void *buffer,int size,int keep=0) {
        // Prompt points cover all recurrent paths. KV stays on this device
        // and the caller checks the token prefix and loop depth before reuse.
        int bytes=shared.bytes+target.bytes+(drafting()?draft.bytes:0);
        if (!buffer && !keep) return bytes;
        require(buffer && size==bytes && keep>=0 && keep<=target.pos &&
                (!keep?(!proposed && (!drafting() || target.pos==draft.pos)):
                       (!drafting() || keep<=draft.pos)),"Invalid Dory checkpoint");
        auto row=static_cast<unsigned char*>(buffer);
        for (Path *p:{&shared,&target,&draft}) {
            if (p==&draft && !drafting()) break;
            if (keep) check(cudaMemcpyAsync(p->states,row,p->bytes,cudaMemcpyHostToDevice,stream));
            else check(cudaMemcpyAsync(row,p->states,p->bytes,cudaMemcpyDeviceToHost,stream));
            row+=p->bytes;
        }
        check(cudaStreamSynchronize(stream));
        if (keep) {
            proposed=0; clear_draw_cache(); verified=block_verified=false;
            target.pos=keep; draft.pos=drafting()?keep:0;
        }
        return bytes;
    }
    void reset(int loops,int resume) {
        require(ready && loops>=1 && loops<=limit,"Invalid Dory depth");
        if(resume) {
            require(!proposed && loops==target.loops && resume==target.pos &&
                    (!drafting() || resume==draft.pos),"Invalid Dory continuation");
            return;
        }
        configure(target,loops);
        target.pos=draft.pos=proposed=0; clear_draw_cache(); verified=block_verified=false;
        check(cudaMemsetAsync(shared.states,0,shared.bytes,stream));
        check(cudaMemsetAsync(target.states,0,target.bytes,stream));
        if (drafting()) check(cudaMemsetAsync(draft.states,0,draft.bytes,stream));
    }
};
thread_local string error;
template<typename Fn> int guarded(Fn fn) {
    try { return fn(); }
    catch(const std::exception &e) { error=e.what(); return -1; }
    catch(...) { error="Unknown Dory CUDA failure"; return -1; }
}
} // namespace
} // namespace dory

using namespace dory;
#define DORY_API extern "C" __declspec(dllexport)
DORY_API const char *ds_error() { return error.c_str(); }
DORY_API int ds_max_draft_tokens() { return max_drafts; }
DORY_API int ds_parallel_window() { return memory::max_parallel; }
DORY_API int ds_enable_parallel(Engine *s,int window) {
    return guarded([&](){
        require(!s->ready && s->depth>0 && (window==16 || window==32 || window==64),
                "Invalid Dory parallel configuration");
        s->parallel_window=window; return 0;
    });
}
DORY_API Engine *ds_create_multi(int loops,int capacity,int draft) {
    std::unique_ptr<Engine> s;
    if (guarded([&](){ s=std::make_unique<Engine>(); s->init(loops,capacity,draft); return 0; })<0)
        return nullptr;
    return s.release();
}
DORY_API void ds_close(Engine *s) { delete s; }
DORY_API int ds_upload(Engine *s,const char *key,int in,int out,int type,const void *src,size_t size) {
    return guarded([&](){ s->upload(key,in,out,type,src,size); return 0; });
}
DORY_API int ds_ready(Engine *s) { return guarded([&](){s->finish();return 0;}); }
DORY_API int ds_prefill_mib(Engine *s) { return int(s->prefill_bytes/(1024*1024)); }
DORY_API int ds_device_draft_mib(Engine *s) {
    return s->device_embedding?int(memory::embedding_bytes/memory::mib):0;
}
DORY_API int ds_reset(Engine *s,uint64_t seed,float t,float p,float minp,int k,int loops,int resume) {
    return guarded([&](){
        s->reset(loops,resume); s->rng.seed(seed); s->params={t,p,minp,k}; return 0;
    });
}
DORY_API int ds_eval(Engine *s,const int *ids,int n) {
    return guarded([&](){s->eval(ids,n,true);return 0;});
}
DORY_API int ds_prefill(Engine *s,const int *ids,int n,bool final) {
    return guarded([&](){s->eval(ids,n,final);return 0;});
}
DORY_API int ds_sample(Engine *s) {
    return guarded([&](){
        require(!s->proposed,"Pending Dory verification");
        return s->sample(s->target);
    });
}
DORY_API int ds_sync(Engine *s) {
    return guarded([&](){check(cudaStreamSynchronize(s->stream));return 0;});
}
DORY_API int ds_logits(Engine *s,float *out,int count) {
    return guarded([&](){
        require(s->target.pos>0 && count==V,"Invalid Dory logits request");
        s->copy(out,s->target.logits+s->depth*V,V*sizeof(float),cudaMemcpyDeviceToHost); return V;
    });
}
DORY_API int ds_checkpoint(Engine *s,void *dst,int size) {
    return guarded([&](){return s->checkpoint(dst,size);});
}
DORY_API int ds_restore(Engine *s,void *src,int size,int keep) {
    return guarded([&](){
        require(keep>0,"Invalid Dory prefix");
        s->checkpoint(src,size,keep);
        return keep;
    });
}
DORY_API int ds_draft(Engine *s,int token) {
    return guarded([&](){return s->propose(token);});
}
DORY_API int ds_draft_many(Engine *s,int anchor,int count,int eos,int *out) {
    return guarded([&](){return s->propose_many(anchor,count,eos,out);});
}
DORY_API int ds_verify(Engine *s,int last,int count) {
    return guarded([&](){s->verify(last,count);return 0;});
}
DORY_API int ds_draw(Engine *s,int index) {
    return guarded([&](){return s->draw(index);});
}
DORY_API int ds_commit(Engine *s,int kept) {
    return guarded([&](){s->commit(kept);return 0;});
}
DORY_API int ds_settle(Engine *s,int consumed) {
    return guarded([&](){return s->settle(consumed);});
}
DORY_API int ds_parallel_propose(Engine *s,int anchor,const int *seeds,int count,int passes,int *out) {
    return guarded([&](){s->parallel_propose(anchor,seeds,count,passes,out);return 0;});
}
DORY_API int ds_parallel_verify(Engine *s,int anchor,const int *guesses,int count) {
    return guarded([&](){s->parallel_verify(anchor,guesses,count);return 0;});
}
