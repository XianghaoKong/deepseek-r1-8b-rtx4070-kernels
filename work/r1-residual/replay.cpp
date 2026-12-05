#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" __declspec(dllimport) void r1_norm_prepare();
extern "C" __declspec(dllimport) void r1_norm_finish();
using Clock=std::chrono::steady_clock;
int main(int argc,char **argv) {
    if(argc!=5) return 2;
    const std::string task=argv[2], dir=argv[3], prefix=dir+"/"+argv[4];
    const bool record=task=="record", check=task=="check", validate=task=="validate";
    const int steps=check?4:96;
    ggml_backend_load_all();
    llama_backend_init();
    r1_norm_prepare();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=99;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 3;
    auto vocab=llama_model_get_vocab(model);
    const int nv=llama_vocab_n_tokens(vocab);
    auto cp=llama_context_default_params(); cp.n_ctx=4096; cp.n_batch=128; cp.n_ubatch=128;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx) return 4;
    std::string sentence="Explain what happens inside a graphics processor when it generates one token of text. Give a concrete example of summing squares and then normalizing one row. ";
    std::string prompt=sentence+sentence+sentence+sentence;
    std::vector<llama_token> tokens(1024);
    int np=llama_tokenize(vocab,prompt.data(),(int)prompt.size(),tokens.data(),(int)tokens.size(),true,false);
    if(np<64) return 5;
    tokens.resize(64);
    std::ifstream gold_tokens, gold_logits;
    std::ofstream save_tokens, save_logits;
    if(record) {
        save_tokens.open(dir+"/tokens.bin",std::ios::binary);
        save_logits.open(dir+"/gold.bin",std::ios::binary);
        if(!save_tokens || !save_logits) return 6;
    } else if (!check) {
        gold_tokens.open(dir+"/tokens.bin",std::ios::binary);
        if(!gold_tokens) return 7;
        if(validate) {gold_logits.open(dir+"/gold.bin",std::ios::binary); if(!gold_logits) return 8;}
    }
    std::ofstream timings(prefix+".csv");
    timings<<"position,tokens,wall_ms\n";
    std::ofstream quality;
    if(validate) { quality.open(prefix+"-quality.csv"); quality<<"position,reference_top1,candidate_top1,max_abs,nrmse\n"; }
    std::vector<float> ref(nv);
    uint64_t bit_changes=0, nonfinite=0, top_mismatch=0;
    double max_abs=0, sse=0, sref=0, max_row_nrmse=0;
    llama_token next=0;
    for(int i=0;i<=steps;++i) {
        auto batch=i==0?llama_batch_get_one(tokens.data(),(int)tokens.size()):llama_batch_get_one(&next,1);
        auto start=Clock::now();
        if(llama_decode(ctx,batch)) return 9;
        llama_synchronize(ctx);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        timings<<i<<','<<(i==0?64:1)<<','<<ms<<'\n';
        if (record || validate || check) {
            auto logits=llama_get_logits_ith(ctx,-1);
            if(!logits) return 10;
            next=(llama_token)(std::max_element(logits,logits+nv)-logits);
            if(record) {
                save_logits.write((char *)logits,sizeof(float)*nv);
                save_tokens.write((char *)&next,sizeof(next));
            }
            if(validate) {
                if(!gold_logits.read((char *)ref.data(),sizeof(float)*nv)) return 11;
                if(next!=std::max_element(ref.begin(),ref.end())-ref.begin()) ++top_mismatch;
                double err=0,den=0,row_abs=0;
                for(int j=0;j<nv;++j) {
                    if(!std::isfinite(logits[j]) || !std::isfinite(ref[j])) {++nonfinite; continue;}
                    if(std::memcmp(&logits[j],&ref[j],sizeof(float))) ++bit_changes;
                    double d=double(logits[j])-ref[j];row_abs=std::max(row_abs,std::abs(d));err+=d*d;den+=double(ref[j])*ref[j];
                }
                const double row_nrmse=std::sqrt(err/den);
                sse+=err; sref+=den; max_abs=std::max(max_abs,row_abs); max_row_nrmse=std::max(max_row_nrmse,row_nrmse);
                quality<<i<<','<<(std::max_element(ref.begin(),ref.end())-ref.begin())<<','<<next<<','<<row_abs<<','<<row_nrmse<<'\n';
            }
        }
        if(!record && !check && !gold_tokens.read((char *)&next,sizeof(next))) return 12;
    }
    if(task=="perf") {
        // Reset sequence metadata between identical prompts. CUDA work is synchronized inside the interval.
        std::ofstream prefills(prefix+"-prefill.csv");
        prefills<<"repeat,tokens,wall_ms\n";
        for(int repeat=0;repeat<13;repeat++) {
            llama_memory_clear(llama_get_memory(ctx),false);
            auto batch=llama_batch_get_one(tokens.data(),(int)tokens.size());
            auto start=Clock::now();
            if(llama_decode(ctx,batch)) return 9;
            llama_synchronize(ctx);
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            prefills<<repeat<<",64,"<<ms<<'\n';
        }
    }
    if(validate) std::printf("[logits],%d,%d,%llu,%llu,%llu,%.10g,%.10g,%.10g\n",
        steps+1,nv,bit_changes,nonfinite,top_mismatch,max_abs,std::sqrt(sse/sref),max_row_nrmse);
    r1_norm_finish();
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
