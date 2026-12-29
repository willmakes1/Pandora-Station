// Focused synthetic parity and timing harness for the optional Q8 load port.
// Run separate processes with STRATA_SM86_Q8_PAIR=1/5 for the wide-load candidate.
// Modes 0/1/2/3 remain available for the original narrow dense/HC checks.
// Dense windows also compare directly with independent one-column launches.
// Kernel source: https://github.com/KyokoTanaami/strata-relic/blob/main/patches/custom-strata-vs-v0.2.37.patch
// Adapted only for local dispatch and arithmetic; this independent test uses synthetic data.
// Dense dimensions are listed in shapes below; HC uses compiled q4_lite N=2048, HC=4, LR=256.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

namespace K = strata::kernels;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc(&p, n)); ck(cudaMemset(p, 0, n)); }
    ~Buffer() { cudaFree(p); }
    template<class T> T* as(size_t bytes = 0) { return reinterpret_cast<T*>(static_cast<char*>(p) + bytes); }
};
std::vector<uint8_t> q8(size_t n, std::mt19937& r) {
    std::vector<uint8_t> v(n / 32 * 34);
    for (size_t b = 0; b < n / 32; ++b) {
        uint16_t h = uint16_t((7 + r() % 4) << 10 | (r() & 1023));
        std::memcpy(v.data() + b * 34, &h, 2);
        for (int j = 0; j < 32; ++j) v[b * 34 + 2 + j] = uint8_t(r());
    }
    return v;
}
std::vector<float> values(size_t n, std::mt19937& r, float scale = 1.f) {
    std::vector<float> v(n);
    for (float& x : v) x = (float(int(r() % 20001) - 10000) / 10000.f) * scale;
    return v;
}
template<class T> void upload(Buffer& b, const std::vector<T>& v, size_t off = 0) {
    ck(cudaMemcpy(b.as<char>(off), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
void dump(std::ofstream& f, const void* p, size_t n, bool floating = false) {
    std::vector<uint8_t> v(n);
    ck(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost));
    if (floating) for (size_t i = 0; i < n; i += 4) {
        float x; std::memcpy(&x, v.data() + i, 4);
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite output");
    }
    f.write(reinterpret_cast<const char*>(v.data()), n);
}
template<class F> float timed(F&& run, cudaStream_t s, int iters) {
    for (int i = 0; i < 10; ++i) run();
    cudaEvent_t a, b; ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    ck(cudaEventRecord(a, s));
    for (int i = 0; i < iters; ++i) run();
    ck(cudaEventRecord(b, s)); ck(cudaEventSynchronize(b));
    float ms = 0; ck(cudaEventElapsedTime(&ms, a, b));
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    return ms * 1000.f / iters;
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: test_sm86_q8_pair output.bin");
    std::ofstream out(argv[1], std::ios::binary);
    if (!out) throw std::runtime_error("cannot create output");
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaStream_t s; ck(cudaStreamCreate(&s));
    cudaDeviceProp prop; ck(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU=%s SM=%d%d mode=%s\n", prop.name, prop.major, prop.minor,
                std::getenv("STRATA_SM86_Q8_PAIR") ? std::getenv("STRATA_SM86_Q8_PAIR") : "0");
    K::native_mmvq_set_multi_exact(true);
    int dense_cases = 0, hc_cases = 0;
    const int shapes[][2] = {{128,1},{160,17},{256,511},{512,512},{2048,2048},{2048,4096},{4096,2048},{8192,2048}};
    for (const auto& sh : shapes) for (int T : {1,2,3,4,5,6,7,8}) for (int off : {0,4}) {
        const int ni = sh[0], no = sh[1];
        std::mt19937 r(1049 + ni + no * 5 + T * 17);
        auto w = q8(size_t(ni) * no, r); auto x = values(size_t(ni) * T, r);
        Buffer dw(w.size() + off), dx(x.size() * 4), xq(K::native_q8_1_bytes(ni,T));
        Buffer dy(size_t(no) * T * 4), ref(size_t(no) * T * 4);
        upload(dw,w,off); upload(dx,x);
        K::native_quantize_q8_1(dx.as<float>(), xq.p, ni, T, s);
        auto run = [&] { K::native_q8_0_mmvq(dw.as<char>(off), xq.p, dy.as<float>(), ni, no, T, s); };
        run();
        const size_t stride = K::native_q8_1_bytes(ni,1);
        for (int t=0;t<T;++t) K::native_q8_0_mmvq(dw.as<char>(off),xq.as<char>(t*stride),ref.as<float>()+t*no,ni,no,1,s);
        ck(cudaStreamSynchronize(s));
        std::vector<uint8_t> a(size_t(no)*T*4),b(a.size());
        ck(cudaMemcpy(a.data(),dy.p,a.size(),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(b.data(),ref.p,b.size(),cudaMemcpyDeviceToHost));
        if (a != b) throw std::runtime_error("dense T-column vs one-column mismatch");
        if (T == 6 && off == 0) {
            cudaGraph_t graph = nullptr; cudaGraphExec_t replay = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            run();
            ck(cudaStreamEndCapture(s, &graph));
            ck(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
            ck(cudaGraphLaunch(replay, s)); ck(cudaGraphLaunch(replay, s));
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(b.data(),dy.p,b.size(),cudaMemcpyDeviceToHost));
            if (a != b) throw std::runtime_error("dense T6 captured replay mismatch");
            ck(cudaGraphExecDestroy(replay)); ck(cudaGraphDestroy(graph));
        }
        dump(out,dy.p,a.size(),true); ++dense_cases;
        if (off == 0 && (T == 2 || T == 3 || T == 6) && no >= 512)
            std::printf("dense ni=%d no=%d T=%d us=%.3f\n",ni,no,T,timed(run,s,300));
    }
    constexpr auto g = strata::core::kCompiledGeometry;
    const int N=g.n_embd, HC=g.hc, LR=g.hc_lr, D=N*HC;
    if (N != 2048 || HC != 4 || LR != 256) throw std::runtime_error("harness requires q4_lite geometry");
    for (int T : {1,2,3,4,8}) for (int apply : {0,1}) for (int injection : {0,1,2}) for (int fuse : {0,1}) for (int off : {0,4}) {
        std::mt19937 r(7331+T*97+apply*7+injection);
        auto wd=q8(size_t(LR)*D,r), wu=q8(size_t(D)*LR,r), wi=q8(size_t(HC)*D,r);
        auto R=values(size_t(T)*D,r), bo=values(size_t(T)*N,r,.5f), ip=values(size_t(T)*HC,r);
        auto wn=values(D,r,.3f); for(float& v:wn) v+=1.f;
        std::vector<uint16_t> wib(size_t(HC)*D);
        for(auto& v:wib) v=uint16_t(0x3c00u | (r()&127u) | ((r()&1u)<<15));
        Buffer dwd(wd.size()+off), dwu(wu.size()), dwi(wi.size()+off), dwib(wib.size()*2);
        Buffer dR(R.size()*4), dRo(R.size()*4), dbo(bo.size()*4), dip(ip.size()*4), dwn(wn.size()*4);
        Buffer lo(size_t(T)*LR*4), rs(size_t(T)*HC*4), io(size_t(T)*HC*4), mix(size_t(T)*N*4);
        Buffer scratch(size_t(T)*D*4), qm(size_t(T)*(N/32)*36), cnt(size_t(N/32)*4);
        upload(dwd,wd,off); upload(dwu,wu); upload(dwi,wi,off); upload(dwib,wib);
        upload(dR,R); upload(dbo,bo); upload(dip,ip); upload(dwn,wn);
        K::FusedGrArgs a[8];
        for(int t=0;t<T;++t) {
            a[t].R=dR.as<float>()+t*D; a[t].R_out=dRo.as<float>()+t*D; a[t].apply=apply!=0;
            a[t].bo_prev=dbo.as<float>()+t*N; a[t].inj_prev=dip.as<float>()+t*HC; a[t].w_norm=dwn.as<float>();
            a[t].q8_down=dwd.as<uint8_t>(off); a[t].q8_up=dwu.as<uint8_t>();
            a[t].q8_inject=injection==1?dwi.as<uint8_t>(off):nullptr;
            a[t].w_inject=injection==2?dwib.as<uint16_t>():nullptr;
            a[t].lo=lo.as<float>()+t*LR; a[t].rs=rs.as<float>()+t*HC;
            a[t].inject_out=io.as<float>()+t*HC; a[t].mixed=mix.as<float>()+t*N;
            if(fuse) { a[t].q8_mixed=qm.as<uint8_t>()+size_t(t)*(N/32)*36; a[t].q8_cnt=cnt.as<unsigned>(); }
        }
        auto run = [&] { K::fused_gr_read_multi(a,T,scratch.as<float>(),s); };
        run(); ck(cudaStreamSynchronize(s));
        dump(out,dRo.p,R.size()*4,true); dump(out,lo.p,size_t(T)*LR*4,true);
        dump(out,rs.p,size_t(T)*HC*4,true); dump(out,io.p,size_t(T)*HC*4,true);
        dump(out,mix.p,size_t(T)*N*4,true); dump(out,qm.p,size_t(T)*(N/32)*36);
        ++hc_cases;
        if(off==0 && injection==1 && fuse==0 && (T==2 || T==3))
            std::printf("hc T=%d apply=%d us=%.3f\n",T,apply,timed(run,s,500));
    }
    ck(cudaStreamDestroy(s));
    std::printf("PASS dense=%d HC=%d; compare byte dumps between modes/builds\n",dense_cases,hc_cases);
    return 0;
} catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
