#include "llama.h"
#include "ggml-backend.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr int prefix = 64, steps = 16, layers = 36, width = 4096, inner = 12288;
static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
static void profile(bool start) {
    using Control = int (WINAPI *)();
    static HMODULE dll = LoadLibraryW(L"cudart64_13.dll");
    check(dll != nullptr, "Missing CUDA runtime");
    auto control = reinterpret_cast<Control>(GetProcAddress(dll, start ? "cudaProfilerStart" : "cudaProfilerStop"));
    check(control && control() == 0, "CUDA capture control failed");
}

// Only the audit process installs this callback. The model speed and logits use ordinary evaluation.
struct Audit {
    bool active = false, reference = false;
    int inputs = 0, outputs = 0;
    ggml_tensor *last_input = nullptr;
    std::fstream baseline;
    std::ofstream result;
    std::array<float,width> input{}, checked{};
    std::array<float,inner> output{};

    static bool observe(ggml_tensor *t, bool ask, void *user) {
        auto &s = *static_cast<Audit *>(user);
        if (!s.active) return ask ? false : true;
        std::string name(t->name);
        bool is_input = name.rfind("ffn_norm-",0) == 0;
        bool is_output = name.rfind("ffn_swiglu-",0) == 0;
        if (ask) return is_input || is_output;
        check((is_input || is_output) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "Unexpected audit node");
        if (is_input) {
            const int layer = s.inputs % layers;
            check(s.inputs == s.outputs && name == "ffn_norm-"+std::to_string(layer) &&
                  ggml_nelements(t) == width, "Input shape or order changed");
            if (s.reference) {
                ggml_backend_tensor_get(t,s.input.data(),0,sizeof(s.input));
                s.baseline.write(reinterpret_cast<const char*>(s.input.data()),sizeof(s.input));
            } else {
                s.baseline.read(reinterpret_cast<char*>(s.input.data()),sizeof(s.input));
                ggml_backend_tensor_set(t,s.input.data(),0,sizeof(s.input));
                ggml_backend_tensor_get(t,s.checked.data(),0,sizeof(s.checked));
                check(std::memcmp(s.input.data(),s.checked.data(),sizeof(s.input)) == 0,"Input replay mismatch");
            }
            check(s.baseline.good(),"Activation file I/O failed");
            s.last_input=t;
            ++s.inputs;
        } else {
            const int layer = s.outputs % layers;
            check(s.inputs == s.outputs+1 && name == "ffn_swiglu-"+std::to_string(layer) &&
                  ggml_nelements(t) == inner && t->src[0] && t->src[1], "Output shape or order changed");
            auto expected = s.reference ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K;
            for (int k=0; k<2; ++k) {
                auto *mat = t->src[k];
                check(mat->op == GGML_OP_MUL_MAT && mat->src[1] == s.last_input && mat->src[0]->type == expected,
                    "Projection does not use the verified activation and expected weights");
            }
            ggml_backend_tensor_get(t,s.output.data(),0,sizeof(s.output));
            s.result.write(reinterpret_cast<const char*>(s.output.data()),sizeof(s.output));
            check(s.result.good(),"Cannot write operator output");
            ++s.outputs;
        }
        return true;
    }
};

int main(int argc, char **argv) try {
    check(argc==7,"Usage: measure MODEL TOKENS OUT_DIR A|B TASK REPEAT");
    const fs::path out=argv[3];
    const std::string arm=argv[4], task=argv[5], repeat=argv[6];
    check(arm=="A" || arm=="B","Unknown arm");
    check(task=="speed" || task=="precision" || task=="trace" || task=="ncu" || task=="audit","Unknown task");
    std::array<llama_token,prefix+steps> ids{};
    std::ifstream fixture(argv[2]);
    for (auto &id : ids) check(bool(fixture >> id) && id>=0 && id<151936,"Invalid fixture");
    int extra;
    check(!(fixture >> extra),"Unexpected token count");

    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    check(bool(model) && llama_vocab_n_tokens(llama_model_get_vocab(model.get()))==151936,"Invalid model");
    auto cp=llama_context_default_params();
    cp.n_ctx=256;
    cp.n_batch=cp.n_ubatch=prefix;
    cp.n_seq_max=1;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    Audit audit;
    if (task=="audit") {
        audit.reference=arm=="A";
        audit.baseline.open(out/"input-A.f32",std::ios::binary | (audit.reference ? std::ios::out | std::ios::trunc : std::ios::in));
        audit.result.open(out/("operator-"+arm+".f32"),std::ios::binary);
        check(audit.baseline.good() && audit.result.good(),"Cannot open audit files");
        cp.cb_eval=Audit::observe;
        cp.cb_eval_user_data=&audit;
    }
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    check(bool(ctx),"Cannot create context");
    auto prefill = [&] {
        auto mem=llama_get_memory(ctx.get());
        llama_memory_clear(mem,false);
        check(llama_memory_seq_pos_max(mem,0)==-1,"KV reset failed");
        check(llama_decode(ctx.get(),llama_batch_get_one(ids.data(),prefix))==0,"Prefill failed");
        llama_synchronize(ctx.get());
        check(llama_memory_seq_pos_max(mem,0)==prefix-1,"Unexpected prefill length");
    };
    auto decode = [&](int j) {
        auto batch=llama_batch_get_one(ids.data()+prefix+j,1);
        auto start=Clock::now();
        check(llama_decode(ctx.get(),batch)==0,"Decode failed");
        llama_synchronize(ctx.get());
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        check(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==prefix+j,"Unexpected decode length");
        return ms;
    };
    prefill();
    for (int j=0;j<steps;++j) decode(j);
    prefill();
    std::ofstream logits;
    if (task=="precision") logits.open(out/("logits-"+arm+".f32"),std::ios::binary);
    auto save = [&] {
        auto *v=llama_get_logits_ith(ctx.get(),-1);
        check(v!=nullptr,"Missing logits");
        logits.write(reinterpret_cast<const char*>(v),151936*sizeof(float));
        check(logits.good(),"Cannot write logits");
    };
    if (task=="precision") save();
    audit.active=task=="audit";
    if (task=="trace" || task=="ncu") profile(true);
    std::array<double,steps> times{};
    for (int j=0;j<(task=="ncu" ? 1 : steps);++j) {
        times[j]=decode(j);
        if (task=="precision") save();
    }
    if (task=="trace" || task=="ncu") profile(false);
    if (task=="audit") check(audit.inputs==layers*steps && audit.outputs==audit.inputs,"Missing per-layer audit samples");
    if (task=="speed") {
        std::ofstream csv(out/("speed-"+repeat+"-"+arm+".csv"));
        csv<<"step,ms\n"<<std::fixed<<std::setprecision(7);
        for (int j=0;j<steps;++j) csv<<j+1<<','<<times[j]<<'\n';
        csv.close();
        check(csv.good(),"Cannot save timings");
    }
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
