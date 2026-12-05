#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
cudaError_t r1_stock(float *, float *, float *, unsigned, float, cudaStream_t);
cudaError_t r1_matched(const float *, const float *, float *, float *, float *, unsigned, float, cudaStream_t);
namespace {
char res_mode='A';
struct Accounting { long long sites=0, projections=0, staged=0, one_copy=0, two_copies=0; };
Accounting accounting[2];
struct ResidualSite {
    ggml_tensor *add,*rms,*mul,*weight;
    float *a,*b,*out,*carry;
    unsigned rows;
    float eps;
    size_t bytes() const {return size_t(rows)*4096*sizeof(float);}
};
bool disjoint(const float *a,size_t n,const float *b,size_t m) {
    const uintptr_t u=(uintptr_t)a,v=(uintptr_t)b;
    return u<v ? v-u>=n : u-v>=m;
}
bool find_site(ggml_cgraph *g,int i,ResidualSite &p) {
    if(i+2>=g->n_nodes) return false;
    ggml_tensor *add=g->nodes[i], *rms=g->nodes[i+1], *mul=g->nodes[i+2];
    if(add->op!=GGML_OP_ADD || rms->op!=GGML_OP_RMS_NORM || mul->op!=GGML_OP_MUL ||
       rms->src[0]!=add || (strncmp(add->name,"ffn_inp-",8) && strncmp(add->name,"l_out-",6))) return false;
    if(!ggml_can_fuse_subgraph(g,i,{GGML_OP_ADD,GGML_OP_RMS_NORM,GGML_OP_MUL},{i,i+2})) return false;
    ggml_tensor *weight=mul->src[0]==rms ? mul->src[1] : mul->src[1]==rms ? mul->src[0] : nullptr;
    auto a=add->src[0], b=add->src[1];
    if(!weight || !a || !b || add->ne[0]!=4096 || add->ne[1]<1 || add->ne[1]>128 ||
       add->ne[2]!=1 || add->ne[3]!=1 || weight->ne[0]!=4096 || ggml_nrows(weight)!=1) return false;
    for(auto t:{a,b,add,rms,mul,weight}) {
        if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || !t->data || (uintptr_t(t->data)%16)!=0) return false;
        if(t!=weight && !ggml_are_same_shape(t,add)) return false;
    }
    p={add,rms,mul,weight,(float*)a->data,(float*)b->data,(float*)mul->data,(float*)add->data,
       (unsigned)add->ne[1],ggml_get_op_params_f32(rms,0)};
    const size_t n=p.bytes();
    if(!disjoint(p.a,n,p.b,n) || !disjoint(p.out,n,p.carry,n)) return false;
    for(auto dst:{p.carry,p.out}) {
        if(!disjoint(dst,n,(float*)weight->data,4096*sizeof(float))) return false;
        for(auto src:{p.a,p.b}) if(src!=dst && !disjoint(src,n,dst,n)) return false;
    }
    return true;
}
int stage_cost(const ResidualSite &p,const float *for_carry,const float *for_out) {
    if(p.carry==for_out || p.out==for_carry) return 3;
    return int(p.carry!=for_carry)+int(p.out!=for_out);
}
int run_fused(char variant,const ResidualSite &p,cudaStream_t s) {
    auto w=(float*)p.weight->data;
    if(variant=='M' || variant=='H'){
        CUDA_CHECK(r1_matched(p.a,p.b,p.out,p.carry,w,p.rows,p.eps,s));
        return 0;
    }
    const float *a=p.a, *b=p.b;
    if(stage_cost(p,b,a)<stage_cost(p,a,b)) std::swap(a,b);
    const int copies=stage_cost(p,a,b);
    GGML_ASSERT(copies<=2);
    if(p.carry!=a) CUDA_CHECK(cudaMemcpyAsync(p.carry,a,p.bytes(),cudaMemcpyDeviceToDevice,s));
    if(p.out!=b) CUDA_CHECK(cudaMemcpyAsync(p.out,b,p.bytes(),cudaMemcpyDeviceToDevice,s));
    CUDA_CHECK(r1_stock(p.out,p.carry,w,p.rows,p.eps,s));
    return copies;
}
}
#include "diagnostics.inc"
static int r1_try(ggml_backend_cuda_context &ctx,ggml_cgraph *g,int i) {
    auto n=g->nodes[i];
    if(n->op!=GGML_OP_ADD && n->op!=GGML_OP_MUL_MAT) return -1;
    if(!ctx.stream_context().concurrent_events.empty()) return -1;
    if(n->op==GGML_OP_MUL_MAT) {
        if(res_mode=='N' || res_mode=='H' || n->ne[1]!=1 || i+3>=g->n_nodes || g->nodes[i+1]->op!=GGML_OP_ADD) return -1;
        ResidualSite next;
        if(!find_site(g,i+1,next) ||
           (next.add->src[0]!=n && next.add->src[1]!=n) ||
           !ggml_can_fuse(g,i,{GGML_OP_MUL_MAT,GGML_OP_ADD}) ||
           !(ggml_cuda_should_fuse_mul_mat_vec_q(n) || ggml_cuda_should_fuse_mul_mat_vec_f(n))) return -1;
        accounting[0].projections++;
        // Let the original standalone projection run; the next dispatch owns the ADD.
        return 0;
    }
    ResidualSite p;
    if(!find_site(g,i,p)) return -1;
    auto &stats=accounting[p.rows==1?0:1];
    ++stats.sites;
    if(res_mode=='C') { inspect_residual(ctx,p,stats.sites); return -1; }
    int copies=run_fused(res_mode,p,ctx.stream());
    stats.staged+=copies;
    stats.one_copy+=copies==1;
    stats.two_copies+=copies==2;
    return 2;
}
extern "C" __declspec(dllexport) void r1_norm_prepare() {
    const char *mode=getenv("R1_NORM_MODE");
    if(mode && strchr("AFMCNH",mode[0])) res_mode=mode[0];
}
extern "C" __declspec(dllexport) void r1_norm_finish() {
    for(int i=0;i<2;i++){
        const auto &s=accounting[i];
        fprintf(stderr,"[dispatch],%c,%d,%lld,%lld,%lld,%lld,%lld\n",
                res_mode,i?64:1,s.sites,s.projections,s.staged,s.one_copy,s.two_copies);
    }
}
