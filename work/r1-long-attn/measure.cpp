#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point start) {return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
static void require(bool yes,const char *message){if(!yes)throw std::runtime_error(message);}
static void profiler(bool start){
    static auto lib=LoadLibraryW(L"cudart64_13.dll");
    using Fn=int(WINAPI*)();
    static auto begin=lib?(Fn)GetProcAddress(lib,"cudaProfilerStart"):nullptr;
    static auto end=lib?(Fn)GetProcAddress(lib,"cudaProfilerStop"):nullptr;
    require(begin&&end,"cudaProfiler API unavailable");
    require((start?begin:end)()==0,"cudaProfiler API returned an error");
}
struct ShapeLog {int prefix=0,step=0;std::ofstream *out=nullptr;};
static bool inspect_shape(ggml_tensor *t,bool ask,void *opaque){
    const auto &s=*static_cast<ShapeLog *>(opaque);
    if(ask && s.step==32 && t->op==GGML_OP_FLASH_ATTN_EXT){
        auto q=t->src[0],k=t->src[1],v=t->src[2];
        *s.out<<s.prefix<<','<<s.step<<','<<t->name<<','<<q->ne[1]<<','<<q->ne[2]<<','<<k->ne[1]<<','
              <<k->ne[2]<<','<<k->ne[0]<<','<<v->ne[0]<<','<<ggml_type_name(k->type)<<','<<ggml_type_name(v->type)<<'\n';
    }
    return false;
}
int main(int argc,char **argv)try{
    require(argc==6,"usage: measure MODEL TEXT PREFIX-OF-FILES {speed|trace|counters|shape} L");
    const std::string base=argv[3],task=argv[4];
    const int requested=std::stoi(argv[5]);
    require(task=="speed"||task=="trace"||task=="counters"||task=="shape","unknown task");
    ggml_backend_load_all();llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    require((bool)model,"model load failed");
    auto vocab=llama_model_get_vocab(model.get());
    std::ifstream input(argv[2],std::ios::binary);require(bool(input),"cannot open source text");
    const std::string text((std::istreambuf_iterator<char>(input)),{});
    std::vector<llama_token> corpus(text.size()+16);
    const int count=llama_tokenize(vocab,text.data(),(int)text.size(),corpus.data(),(int)corpus.size(),false,false);
    require(count>=8256,"source document has fewer than 8256 tokens");corpus.resize(count);
    std::ofstream steps(base+"-steps.csv"),prefills(base+"-prefill.csv"),shapes(base+"-shape.csv"),ctrl(base+"-control.txt");
    require(steps.good()&&prefills.good()&&shapes.good()&&ctrl.good(),"cannot open output");
    steps<<"round,prefix,step,previous_kv,visible_kv,token_id,wall_ms\n"<<std::fixed<<std::setprecision(6);
    prefills<<"round,prefix,tokens,prefill_ms\n"<<std::fixed<<std::setprecision(6);
    shapes<<"prefix,step,op_name,query_rows,query_heads,kv_tensor_rows,kv_heads,k_dim,v_dim,k_type,v_type\n";
    ShapeLog shape{0,0,&shapes};
    auto cp=llama_context_default_params();cp.n_ctx=9216;cp.n_batch=512;cp.n_ubatch=512;cp.n_seq_max=1;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
    if(task=="shape"){cp.cb_eval=inspect_shape;cp.cb_eval_user_data=&shape;}
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    require((bool)ctx,"context creation failed");
    auto mem=llama_get_memory(ctx.get());require(mem&&llama_n_ctx_seq(ctx.get())>=8256,"insufficient context");
    ctrl<<"document_tokens="<<count<<"\ncapacity="<<llama_n_ctx(ctx.get())<<"\ncontinuation_offset=8192\n";
    auto evaluate=[&](llama_token *tokens,int n){
        auto batch=llama_batch_get_one(tokens,n);
        require(llama_decode(ctx.get(),batch)==0,"llama_decode failed");
    };
    auto measure=[&](int l,int round,int decode_steps,bool capture){
        shape.prefix=l;shape.step=0;
        llama_synchronize(ctx.get());llama_memory_clear(mem,false);
        require(llama_memory_seq_pos_max(mem,0)==-1,"KV was not empty");
        auto t=Clock::now();
        for(int pos=0;pos<l;pos+=512)evaluate(corpus.data()+pos,std::min(512,l-pos));
        llama_synchronize(ctx.get());
        double pf=ms(t);
        require(llama_memory_seq_pos_min(mem,0)==0 && llama_memory_seq_pos_max(mem,0)==l-1,"incorrect populated prefix");
        prefills<<round<<','<<l<<','<<l<<','<<pf<<'\n';
        for(int j=1;j<=decode_steps;j++){
            shape.step=j;
            if(capture && ((task=="trace" && j==1)||(task=="counters" && j==32)))profiler(true);
            auto next=corpus[8192+j-1];
            t=Clock::now();evaluate(&next,1);llama_synchronize(ctx.get());double elapsed=ms(t);
            if(capture && ((task=="trace" && j==decode_steps)||(task=="counters" && j==32)))profiler(false);
            require(llama_memory_seq_pos_max(mem,0)==l+j-1,"incorrect KV during decode");
            steps<<round<<','<<l<<','<<j<<','<<l+j-1<<','<<l+j<<','<<next<<','<<elapsed<<'\n';
        }
        prefills.flush();steps.flush();shapes.flush();
        std::printf("%s round=%d prefix=%d steps=%d prefill=%.1f ms\n",task.c_str(),round,l,decode_steps,pf);std::fflush(stdout);
    };
    const std::array<int,4> lengths{512,2048,4096,8192};
    if(task=="speed"){
        for(int n:lengths)measure(n,-1,8,false);
        constexpr int orders[8][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1},{1,2,0,3},{0,1,3,2},{3,0,2,1},{2,3,1,0}};
        for(int r=0;r<8;r++)for(int index:orders[r])measure(lengths[index],r,64,false);
    }else if(task=="shape"){
        for(int n:lengths)measure(n,0,32,false);
    }else{
        require(std::find(lengths.begin(),lengths.end(),requested)!=lengths.end(),"unexpected history length");
        measure(requested,0,task=="trace"?64:32,true);
    }
    ctx.reset();model.reset();llama_backend_free();return 0;
}catch(const std::exception &e){std::fprintf(stderr,"MEASURE ERROR %s\n",e.what());return 8;}
