#include "llama.h"
#include "ggml-backend.h"
#include "httplib.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" __declspec(dllimport) void r1_qk_prepare(const char *);
extern "C" __declspec(dllimport) void r1_qk_step(int);
extern "C" __declspec(dllimport) void r1_qk_finish();
using json=nlohmann::json;

static std::vector<llama_token> tokenize(const llama_vocab *v,const std::string &text,bool special) {
    std::vector<llama_token> ids(text.size()+8);
    const int n=llama_tokenize(v,text.data(),(int)text.size(),ids.data(),(int)ids.size(),special,true);
    if(n<1) throw std::runtime_error("tokenization failed");
    ids.resize(n);
    return ids;
}
static std::string token_bytes(const llama_vocab *v,llama_token token) {
    std::array<char,512> piece_buffer;
    int n=llama_token_to_piece(v,token,piece_buffer.data(),(int)piece_buffer.size(),0,true);
    if(n>=0) return {piece_buffer.data(),(size_t)n};
    std::string large(-n,'\0');
    if(llama_token_to_piece(v,token,large.data(),(int)large.size(),0,true)!=(int)large.size())
        throw std::runtime_error("invalid token piece");
    return large;
}
static std::string hex(const std::string &bytes) {
    constexpr char digits[]="0123456789abcdef";
    std::string out;
    out.reserve(bytes.size()*2);
    for(unsigned char b:bytes){out+=digits[b>>4];out+=digits[b&15];}
    return out;
}
static bool send_line(httplib::DataSink &sink,const json &event) {
    const auto line=event.dump()+"\n";
    return sink.write(line.data(),line.size());
}
static bool generate(llama_context *ctx,const llama_vocab *v,const std::vector<llama_token> &stops,
                     const std::string &question,uint32_t seed,int cap,httplib::DataSink &sink) {
    auto mem=llama_get_memory(ctx);
    llama_memory_clear(mem,false);
    if(llama_memory_seq_pos_max(mem,0)!=-1) throw std::runtime_error("KV sequence was not empty");
    // Exact rendering of the installed Ollama template for one user, no system
    // message and no explicit think override. The client verifies the template digest.
    auto ids=tokenize(v,u8"<｜User｜>"+question+u8"<｜Assistant｜>",true);
    if(ids.size()+(size_t)cap>llama_n_ctx(ctx)) throw std::runtime_error("context limit exceeded");
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_k(40));
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_temp(0.6f));
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_p(0.95f,1));
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_dist(seed));
    r1_qk_step(0);
    for(size_t off=0;off<ids.size();off+=128){
        auto batch=llama_batch_get_one(ids.data()+off,(int)std::min<size_t>(128,ids.size()-off));
        if(llama_decode(ctx,batch)) throw std::runtime_error("prefill failed");
    }
    int emitted=0;
    std::string stop="length";
    llama_token stop_id=LLAMA_TOKEN_NULL;
    while(emitted<cap){
        llama_token token=llama_sampler_sample(sampler.get(),ctx,-1);
        if(llama_vocab_is_eog(v,token) || std::find(stops.begin(),stops.end(),token)!=stops.end()){
            stop="stop";stop_id=token;break;
        }
        ++emitted;
        if(!send_line(sink,{{"i",emitted},{"id",token},{"bytes",hex(token_bytes(v,token))}})) return false;
        if(emitted<cap){
            r1_qk_step(emitted);
            auto batch=llama_batch_get_one(&token,1);
            if(llama_decode(ctx,batch)) throw std::runtime_error("decode failed");
        }
    }
    if(!send_line(sink,{{"done",true},{"reason",stop},{"stop_id",stop_id},
                        {"input",ids.size()},{"n",emitted},{"initial_kv_empty",true}})) return false;
    sink.done();
    return true;
}
int main(int argc,char **argv) {
    if(argc!=3) return 2;
    ggml_backend_load_all(); llama_backend_init(); r1_qk_prepare("chat");
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 3;
    auto v=llama_model_get_vocab(model);
    auto cp=llama_context_default_params();cp.n_ctx=4096;cp.n_batch=128;cp.n_ubatch=128;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx) return 4;
    std::vector<llama_token> stops;
    for(const auto &t:{u8"<｜begin▁of▁sentence｜>",u8"<｜end▁of▁sentence｜>",u8"<｜User｜>",u8"<｜Assistant｜>"}){
        auto ids=tokenize(v,t,false);
        if(ids.size()!=1) return 5;
        stops.push_back(ids[0]);
    }
    const std::string key=argv[2];
    httplib::Server server;
    server.new_task_queue=[](){return new httplib::ThreadPool(1,1);};
    server.set_tcp_nodelay(true);
    server.set_keep_alive_timeout(60);
    server.set_write_timeout(60);
    server.set_payload_max_length(8192);
    server.Post("/chat",[&](const httplib::Request &req,httplib::Response &res){
        if(req.get_header_value("X-Bench-Key")!=key){res.status=403;return;}
        const auto j=json::parse(req.body);
        const auto &messages=j.at("messages");
        if(messages.size()!=1 || messages[0].at("role")!="user"){res.status=400;return;}
        auto question=messages[0].at("content").get<std::string>();
        auto seed=j.at("seed").get<uint32_t>();
        int cap=j.at("max_tokens").get<int>();
        if(cap<1 || cap>2048 || question.empty()){res.status=400;return;}
        res.set_chunked_content_provider("application/x-ndjson; charset=utf-8",
            [&,question,seed,cap](size_t,httplib::DataSink &sink) {
                try{return generate(ctx,v,stops,question,seed,cap,sink);}
                catch(const std::exception &ex){
                    send_line(sink,{{"error",ex.what()}});sink.done();return true;
                }
            });
    });
    server.Post("/shutdown",[&](const httplib::Request &req,httplib::Response &res){
        if(req.get_header_value("X-Bench-Key")!=key){res.status=403;return;}
        res.set_content("ok","text/plain");server.stop();
    });
    const int port=server.bind_to_any_port("127.0.0.1");
    if(port<1) return 6;
    std::printf("READY %d\n",port);std::fflush(stdout);
    const bool ok=server.listen_after_bind();
    llama_free(ctx);llama_model_free(model);r1_qk_finish();llama_backend_free();
    return ok?0:7;
}
