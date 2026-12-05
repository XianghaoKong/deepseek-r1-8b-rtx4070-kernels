#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
cudaError_t r1_flash_launch(const float *, const float *, float *, unsigned, float, cudaStream_t);
cudaError_t r1_aligned_launch(const float *, const float *, float *, unsigned, float, cudaStream_t);

namespace {
constexpr unsigned width = 4096;
// Private, sequential, single-stream replay runner only. Reserve disjoint output for aliasing calls.
float * alias_buffer;
unsigned long long dispatch_count[2], alias_count[2];
uint32_t fp_bits(float f) {uint32_t u; std::memcpy(&u,&f,4); return u;}
uint32_t ordered_bits(float f) { const auto u=fp_bits(f); return u >> 31 ? ~u : u ^ 0x80000000u; }
bool overlaps(const float *a,const float *b,size_t bytes) {
    auto u=reinterpret_cast<uintptr_t>(a),v=reinterpret_cast<uintptr_t>(b);
    return u<v ? v-u<bytes : u-v<bytes;
}
struct Errors {
    uint64_t changed=0, fail=0, nonfinite=0;
    uint32_t max_ulp=0;
    double max_abs=0, sse=0;
    void observe(float ref,float value) {
        if (!std::isfinite(ref) || !std::isfinite(value)) { ++nonfinite; return; }
        if (fp_bits(ref)!=fp_bits(value)) ++changed;
        auto a=ordered_bits(ref),b=ordered_bits(value);
        max_ulp=std::max(max_ulp,a>b?a-b:b-a);
        double d=std::abs(double(value)-ref);
        max_abs=std::max(max_abs,d); sse+=d*d;
        if (d>1e-6+1e-6*std::abs(double(ref))) ++fail;
    }
};
template<class Launch> void benchmark(Launch launch, unsigned rows, unsigned index,
                                     const char *weight, cudaStream_t s) {
    constexpr int nodes=96, rounds=18;
    constexpr int orders[6][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    cudaGraphExec_t execs[3];
    for (int mode=0;mode<3;++mode) {
        launch(mode,s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<nodes;++i) launch(mode,s);
        CUDA_CHECK(cudaStreamEndCapture(s,&graph));
        CUDA_CHECK(cudaGraphInstantiate(&execs[mode],graph,0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        for(int i=0;i<5;++i) CUDA_CHECK(cudaGraphLaunch(execs[mode],s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    auto measure=[&](int mode) {
        CUDA_CHECK(cudaEventRecord(start,s));
        CUDA_CHECK(cudaGraphLaunch(execs[mode],s));
        CUDA_CHECK(cudaEventRecord(stop,s)); CUDA_CHECK(cudaEventSynchronize(stop));
        float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
        return ms*1000/nodes;
    };
    for(int i=0;i<rounds;++i) {
        float us[3];
        for(int k:orders[i%6]) us[k]=measure(k);
        std::fprintf(stderr,"[timing],%u,%u,%s,%d,%.6f,%.6f,%.6f\n",rows,index,weight,i,us[0],us[1],us[2]);
    }
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    for(auto e:execs) CUDA_CHECK(cudaGraphExecDestroy(e));
}
template<class Baseline> bool r1_compare_norm(const float *x,const float *w,float *dst,unsigned rows,
        float eps,cudaStream_t s,const char *weight,Baseline baseline) {
    static const char *mode=std::getenv("R1_NORM_MODE");
    if (!mode) return false;
    const unsigned bucket=rows==1?0:1;
    const unsigned index=(unsigned)dispatch_count[bucket]++;
    const size_t n=size_t(rows)*width,bytes=n*sizeof(float);
    const bool alias=overlaps(x,dst,bytes);
    if(alias) ++alias_count[bucket];
    if(*mode=='F' || *mode=='M') {
        float *out=alias ? alias_buffer : dst;
        if(!out) std::abort();
        CUDA_CHECK(*mode=='F' ? r1_flash_launch(x,w,out,rows,eps,s) : r1_aligned_launch(x,w,out,rows,eps,s));
        if(alias) CUDA_CHECK(cudaMemcpyAsync(dst,out,bytes,cudaMemcpyDeviceToDevice,s));
        return true;
    }
    if(*mode!='C' || index>=(rows==1?219u:73u)) return false;
    // Run diagnostics against a shared, unchanged live input; the real model still advances using baseline outputs.
    std::array<float *,3> gpu;
    for(auto &ptr:gpu) { CUDA_CHECK(cudaMalloc(&ptr,bytes)); CUDA_CHECK(cudaMemsetAsync(ptr,0xff,bytes,s)); }
    auto launch=[&](int k,cudaStream_t stream) {
        if(k==0) baseline(gpu[0],stream);
        else if(k==1) CUDA_CHECK(r1_flash_launch(x,w,gpu[1],rows,eps,stream));
        else CUDA_CHECK(r1_aligned_launch(x,w,gpu[2],rows,eps,stream));
    };
    for(int k=0;k<3;++k) launch(k,s);
    std::vector<float> a(n),b(n),c(n),hx(n),hw(width);
    std::array<float *,3> host={a.data(),b.data(),c.data()};
    for(int k=0;k<3;++k) CUDA_CHECK(cudaMemcpyAsync(host[k],gpu[k],bytes,cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaMemcpyAsync(hx.data(),x,bytes,cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaMemcpyAsync(hw.data(),w,width*sizeof(float),cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    Errors stock,matched; double max_oracle_a=0,max_oracle_b=0;
    for(unsigned row=0;row<rows;++row) {
        size_t base=size_t(row)*width;
        double sum=0;
        for(unsigned j=0;j<width;++j) {double v=hx[base+j];sum+=v*v;}
        double inv=1.0/std::sqrt(sum/width+double(eps));
        for(unsigned j=0;j<width;++j) {
            const size_t i=base+j;
            double ref=hx[i]*inv*hw[j];
            max_oracle_a=std::max(max_oracle_a,std::abs(a[i]-ref));
            max_oracle_b=std::max(max_oracle_b,std::abs(b[i]-ref));
            stock.observe(a[i],b[i]); matched.observe(a[i],c[i]);
        }
    }
    std::fprintf(stderr,"[check],%u,%u,%s,%.9g,%d,%llu,%llu,%llu,%llu,%u,%.10g,%.10g,%llu,%llu,%u,%.10g,%.10g,%.10g\n",
        rows,index,weight,eps,int(alias),(unsigned long long)n,stock.changed,stock.fail,stock.nonfinite,stock.max_ulp,stock.max_abs,stock.sse,
        matched.changed,matched.nonfinite+matched.fail,matched.max_ulp,matched.max_abs,max_oracle_a,max_oracle_b);
    if(index==1 || index==22 || index==55) {
        cudaStream_t timer; CUDA_CHECK(cudaStreamCreateWithFlags(&timer,cudaStreamNonBlocking));
        benchmark(launch,rows,index,weight,timer);
        CUDA_CHECK(cudaStreamDestroy(timer));
    }
    for(auto ptr:gpu) CUDA_CHECK(cudaFree(ptr));
    return false;
}
}
extern "C" __declspec(dllexport) void r1_norm_prepare() {
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&alias_buffer,128ull*width*sizeof(float)));
}
extern "C" __declspec(dllexport) void r1_norm_finish() {
    std::fprintf(stderr,"[dispatch],%llu,%llu,%llu,%llu\n",dispatch_count[0],alias_count[0],dispatch_count[1],alias_count[1]);
    CUDA_CHECK(cudaFree(alias_buffer));
}
