// Used only by the sequential, graph-disabled diagnostic replay.
namespace {
void run_separate(ggml_backend_cuda_context &ctx,const ResidualSite &p) {
    ggml_tensor a=*p.add->src[0], b=*p.add->src[1], add=*p.add, norm=*p.rms, mul=*p.mul;
    a.data=p.a;
    b.data=p.b;
    add.src[0]=&a;
    add.src[1]=&b;
    add.data=p.carry;
    norm.src[0]=&add;
    norm.data=p.out;
    mul.src[p.mul->src[0]==p.rms ? 0 : 1]=&norm;
    mul.data=p.out;
    ggml_cuda_op_add(ctx,&add);
    ggml_cuda_op_rms_norm_fused(ctx,&norm,&mul);
}
ResidualSite bind_slot(const ResidualSite &live,float *a,float *b,float *carry,float *out) {
    ResidualSite p=live;
    p.a=a; p.b=b;
    p.carry=live.carry==live.a?a:live.carry==live.b?b:carry;
    p.out=live.out==live.a?a:live.out==live.b?b:out;
    return p;
}
void time_site(ggml_backend_cuda_context &ctx,const ResidualSite &live) {
    constexpr int slots=32, rounds=18;
    constexpr int orders[][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    const size_t n=live.bytes()/sizeof(float), total=n*slots;
    float *banks=nullptr;
    CUDA_CHECK(cudaMalloc(&banks,6*total*sizeof(float)));
    auto s=ctx.stream();
    for(int j=0;j<slots;++j) {
        CUDA_CHECK(cudaMemcpyAsync(banks+4*total+j*n,live.a,live.bytes(),cudaMemcpyDeviceToDevice,s));
        CUDA_CHECK(cudaMemcpyAsync(banks+5*total+j*n,live.b,live.bytes(),cudaMemcpyDeviceToDevice,s));
    }
    auto restore=[&]{
        CUDA_CHECK(cudaMemcpyAsync(banks,banks+4*total,2*total*sizeof(float),cudaMemcpyDeviceToDevice,s));
    };
    auto launch=[&](int mode,int j){
        float *base=banks+j*n;
        auto p=bind_slot(live,base,base+total,base+2*total,base+3*total);
        if(!mode) run_separate(ctx,p);
        else run_fused(mode==1?'F':'M',p,s);
    };
    cudaGraphExec_t programs[3];
    for(int mode=0;mode<3;mode++) {
        restore(); launch(mode,0);
        CUDA_CHECK(cudaStreamSynchronize(s));
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int j=0;j<slots;j++) launch(mode,j);
        CUDA_CHECK(cudaStreamEndCapture(s,&graph));
        CUDA_CHECK(cudaGraphInstantiate(&programs[mode],graph,0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        for(int j=0;j<3;j++){restore();CUDA_CHECK(cudaGraphLaunch(programs[mode],s));}
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    const int copies=std::min(stage_cost(live,live.a,live.b),stage_cost(live,live.b,live.a));
    for(int round=0;round<rounds;round++) {
        float us[3];
        for(int mode:orders[round%6]){
            restore(); // Input restoration is identical and outside the measured interval.
            CUDA_CHECK(cudaEventRecord(start,s));
            CUDA_CHECK(cudaGraphLaunch(programs[mode],s));
            CUDA_CHECK(cudaEventRecord(stop,s));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            us[mode]=1000*ms/slots;
        }
        fprintf(stderr,"[op_speed],%u,%s,%d,%d,%.6f,%.6f,%.6f\n",
            live.rows,live.add->name,copies,round,us[0],us[1],us[2]);
    }
    for(auto prog:programs) CUDA_CHECK(cudaGraphExecDestroy(prog));
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(banks));
}
struct ResidualError {
    uint64_t changed=0, outside=0, nonfinite=0;
    uint32_t max_ulp=0;
    double max_abs=0;
    static uint32_t bits(float x){uint32_t u;memcpy(&u,&x,sizeof(u));return u;}
    static uint32_t order(uint32_t u){return (u >>31)?~u:u^0x80000000u;}
    void add(float ref,float actual) {
        if(!std::isfinite(ref) || !std::isfinite(actual)) {nonfinite++;return;}
        auto u=bits(ref),v=bits(actual);
        if(u!=v) changed++;
        u=order(u);v=order(v);
        max_ulp=std::max(max_ulp,u>v?u-v:v-u);
        double d=std::abs(double(ref)-actual);
        max_abs=std::max(max_abs,d);
        if(d>1e-6+1e-6*std::abs(double(ref))) outside++;
    }
};
}
static void inspect_residual(ggml_backend_cuda_context &ctx,const ResidualSite &live,long long call) {
    constexpr const char *bench_names[]={"ffn_inp-0","l_out-0","ffn_inp-18","l_out-18"};
    static bool timed[2][4]={};
    for(int j=0;j<4;j++) {
        bool &done=timed[live.rows==1?0:1][j];
        if(!done && !strcmp(live.add->name,bench_names[j])){
            time_site(ctx,live);
            done=true;
        }
    }
    const auto s=ctx.stream();
    const size_t bytes=live.bytes(),n=bytes/sizeof(float);
    float *mem=nullptr;
    CUDA_CHECK(cudaMalloc(&mem,4*bytes));
    std::vector<float> ref(2*n), candidate(2*n);
    for(int variant=0;variant<3;variant++) {
        auto p=bind_slot(live,mem,mem+n,mem+2*n,mem+3*n);
        CUDA_CHECK(cudaMemcpyAsync(p.a,live.a,bytes,cudaMemcpyDeviceToDevice,s));
        CUDA_CHECK(cudaMemcpyAsync(p.b,live.b,bytes,cudaMemcpyDeviceToDevice,s));
        if(!variant) run_separate(ctx,p);
        else run_fused(variant==1?'F':'M',p,s);
        auto &host=variant?candidate:ref;
        CUDA_CHECK(cudaMemcpyAsync(host.data(),p.carry,bytes,cudaMemcpyDeviceToHost,s));
        CUDA_CHECK(cudaMemcpyAsync(host.data()+n,p.out,bytes,cudaMemcpyDeviceToHost,s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        if(variant){
            for(int output=0;output<2;output++){
                ResidualError e;
                for(size_t j=output*n;j<(output+1)*n;j++) e.add(ref[j],candidate[j]);
                fprintf(stderr,"[op_check],%u,%lld,%s,%c,%s,%zu,%llu,%llu,%llu,%u,%.9g\n",
                    live.rows,call,live.add->name,variant==1?'F':'M',output?"norm":"residual",n,
                    e.changed,e.outside,e.nonfinite,e.max_ulp,e.max_abs);
            }
        }
    }
    CUDA_CHECK(cudaFree(mem));
}
