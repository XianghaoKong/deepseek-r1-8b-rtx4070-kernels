// Private, single-device/single-context fixed-token replay. Enable reuse only within
// one forward call, on the very same stream and immutable input tensor, for this Q/K pair.
#include <array>
#include <cstdlib>
#include <cstring>
#include <string>
namespace {
constexpr int qk_layers=36, qk_width=4096;
constexpr size_t packed_size=qk_width / QK8_1 * sizeof(block_q8_1);
static_assert(packed_size==4608);
enum class Role {none,query,key};
struct Pair {Role role=Role::none; int layer=-1;};
struct Producer {
    const ggml_tensor *input=nullptr;
    const void *address=nullptr;
    const ggml_backend_cuda_context *context=nullptr;
    cudaStream_t stream=nullptr;
    bool valid=false;
};
struct AuditRow {
    std::array<unsigned char,qk_width*sizeof(float)> fp32;
    std::array<unsigned char,packed_size> packed;
};
char qk_mode='A';
int qk_position=0;
char *qk_scratch=nullptr;
std::array<Producer,qk_layers> qk_producers{};
std::array<AuditRow,qk_layers> qk_queries{};
FILE *pair_log=nullptr,*projection_log=nullptr;
size_t q_quantized=0,k_quantized=0,k_reused=0,unpaired=0;
bool auditing(){return qk_mode=='D'||qk_mode=='E';}
bool private_buffer(){return qk_mode=='B'||qk_mode=='P'||qk_mode=='E';}

Pair identify_qk(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
                 const ggml_tensor *dst,const ggml_tensor *ids,const ggml_cuda_mm_fusion_args_host *fusion,
                 size_t bytes) {
    if(qk_mode=='A' || qk_position<=0 || ctx.device!=0 || ctx.curr_stream_no!=0 ||
       bytes!=packed_size || ids || fusion || w->type!=GGML_TYPE_Q4_K || x->type!=GGML_TYPE_F32 ||
       x->ne[0]!=qk_width || ggml_nrows(x)!=1 || !ggml_is_contiguous(x) ||
       w->ne[0]!=qk_width || (w->ne[1]!=4096 && w->ne[1]!=1024) || !ggml_is_contiguous(w) ||
       ggml_nrows(dst)!=1 || dst->ne[0]!=w->ne[1] || dst->type!=GGML_TYPE_F32 ||
       !ggml_is_contiguous(dst) || std::strncmp(w->name,"blk.",4)) return {};
    char *end=nullptr;
    long layer=std::strtol(w->name+4,&end,10);
    if(end==w->name+4 || layer<0 || layer>=qk_layers) return {};
    Role role;
    if(!std::strcmp(end,".attn_q.weight") && w->ne[1]==4096) role=Role::query;
    else if(!std::strcmp(end,".attn_k.weight") && w->ne[1]==1024) role=Role::key;
    else return {};
    char expected[40];
    std::snprintf(expected,sizeof(expected),"attn_norm-%ld",layer);
    return !std::strcmp(x->name,expected)?Pair{role,(int)layer}:Pair{};
}
bool matches(const Producer &p,ggml_backend_cuda_context &ctx,const ggml_tensor *x,cudaStream_t s) {
    return p.valid && p.input==x && p.address==x->data && p.context==&ctx && p.stream==s;
}
template<class Bytes> size_t byte_differences(const Bytes &a,const Bytes &b) {
    size_t different=0;
    for(size_t i=0;i<a.size();i++) different+=a[i]!=b[i];
    return different;
}
void audit_packed(Pair p,const Producer &q,const ggml_tensor *x,const char *bytes,cudaStream_t s,bool same) {
    AuditRow key;
    auto &v=p.role==Role::query?qk_queries[p.layer]:key;
    CUDA_CHECK(cudaMemcpyAsync(v.fp32.data(),x->data,v.fp32.size(),cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaMemcpyAsync(v.packed.data(),bytes,v.packed.size(),cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if(p.role==Role::key){
        const auto &old=qk_queries[p.layer];
        std::fprintf(pair_log,"%d,%d,%p,%p,%d,%zu,%zu,%zu,%zu\n",qk_position,p.layer,q.address,x->data,
            int(same),v.fp32.size(),byte_differences(old.fp32,v.fp32),v.packed.size(),byte_differences(old.packed,v.packed));
    }
}
template<class Quantize>
char *quantize_qk(Pair p,ggml_backend_cuda_context &ctx,const ggml_tensor *x,
                  ggml_cuda_pool_alloc<char> &local,size_t bytes,cudaStream_t s,Quantize quantize) {
    if(p.role==Role::none){
        char *out=local.alloc(bytes);
        quantize(out);
        return out;
    }
    auto &q=qk_producers[p.layer];
    bool paired=p.role==Role::key && matches(q,ctx,x,s);
    bool in_slot=private_buffer() && (p.role==Role::query || paired);
    char *out=in_slot?qk_scratch+p.layer*packed_size:local.alloc(bytes);
    if(paired && (qk_mode=='B' || qk_mode=='E')){
        ++k_reused;
    }else{
        quantize(out);
        if(p.role==Role::query) ++q_quantized; else ++k_quantized;
    }
    if(p.role==Role::query) q={x,x->data,&ctx,s,true};
    if(auditing()) audit_packed(p,q,x,out,s,paired);
    if(p.role==Role::key){unpaired+=!paired; q.valid=false;}
    return out;
}
void audit_projection(Pair p,const ggml_tensor *dst,cudaStream_t s) {
    if(!auditing() || p.role==Role::none) return;
    std::array<float,4096> data;
    const uint32_t n=(uint32_t)dst->ne[0];
    const uint32_t header[]={(uint32_t)qk_position,(uint32_t)p.layer,p.role==Role::query?1u:2u,n};
    CUDA_CHECK(cudaMemcpyAsync(data.data(),dst->data,n*sizeof(float),cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    GGML_ASSERT(std::fwrite(header,sizeof(uint32_t),4,projection_log)==4);
    GGML_ASSERT(std::fwrite(data.data(),sizeof(float),n,projection_log)==n);
}
}
extern "C" __declspec(dllexport) void r1_qk_prepare(const char *prefix) {
    if(const char *env=std::getenv("R1_QK_MODE")) qk_mode=env[0];
    GGML_ASSERT(std::strchr("ABPDE",qk_mode));
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&qk_scratch,qk_layers*packed_size));
    if(auditing()) {
        pair_log=std::fopen((std::string(prefix)+"-pairs.csv").c_str(),"wb");
        projection_log=std::fopen((std::string(prefix)+"-projections.bin").c_str(),"wb");
        GGML_ASSERT(pair_log && projection_log);
        std::fprintf(pair_log,"position,layer,q_input_addr,k_input_addr,same_tensor_address_context_stream,fp32_bytes,fp32_different_bytes,q8_bytes,q8_different_bytes\n");
    }
}
extern "C" __declspec(dllexport) void r1_qk_step(int position) {
    qk_position=position;
    qk_producers.fill(Producer{});
}
extern "C" __declspec(dllexport) void r1_qk_finish() {
    std::fprintf(stderr,"[qk],%c,%zu,%zu,%zu,%zu\n",qk_mode,q_quantized,k_quantized,k_reused,unpaired);
    if(pair_log){std::fclose(pair_log);std::fclose(projection_log);}
    CUDA_CHECK(cudaFree(qk_scratch));
}
