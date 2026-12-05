#include "bench-common.hpp"
#include <vector>

// Validate three independent contexts against the separate-process logits, then rotate
// their execution order for every measured token while sharing one copy of the base model.
int main(int argc, char **argv) try {
    check(argc == 4,"Expected MODEL TOKENS OUT_DIR");
    const fs::path out = argv[3];
    constexpr int vocab = 151936, rounds = 12;
    const std::string orders[] = {"ABC","BAC","BCA","CBA","CAB","ACB"};
    std::array<llama_token,prefix+steps> ids{};
    std::ifstream fixture(argv[2]);
    for (auto &id : ids) check(bool(fixture>>id) && id>=0 && id<vocab,"Invalid fixture");
    int extra;
    check(!(fixture>>extra),"Unexpected fixture length");

    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    check(bool(model) && llama_vocab_n_tokens(llama_model_get_vocab(model.get()))==vocab,"Model load failed");
    auto dll=GetModuleHandleW(L"ggml-cuda.dll");
    check(dll!=nullptr,"Missing backend");
    auto init=reinterpret_cast<int(*)(char,const char*)>(GetProcAddress(dll,"r1_residual_init"));
    auto select=reinterpret_cast<void(*)(char)>(GetProcAddress(dll,"r1_residual_select"));
    auto release=reinterpret_cast<void(*)()>(GetProcAddress(dll,"r1_residual_free"));
    check(init && select && release && init('B',(out.parent_path()/"residuals.bin").string().c_str())==0,"Backend init failed");
    auto cp=llama_context_default_params();
    cp.n_ctx=256;
    cp.n_batch=cp.n_ubatch=prefix;
    cp.n_seq_max=1;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::vector<std::unique_ptr<llama_context,decltype(&llama_free)>> contexts;
    for (int a=0;a<3;++a) {
        select(char('A'+a));
        contexts.emplace_back(llama_init_from_model(model.get(),cp),llama_free);
        check(bool(contexts.back()),"Context init failed");
    }
    auto prefill = [&](int a) {
        select(char('A'+a));
        auto *ctx=contexts[a].get();
        auto mem=llama_get_memory(ctx);
        llama_memory_clear(mem,false);
        check(llama_memory_seq_pos_max(mem,0)==-1,"Cache reset failed");
        check(llama_decode(ctx,llama_batch_get_one(ids.data(),prefix))==0,"Prefill failed");
        llama_synchronize(ctx);
        check(llama_memory_seq_pos_max(mem,0)==prefix-1,"Prefill length mismatch");
    };
    auto decode = [&](int a,int j) {
        select(char('A'+a));
        auto *ctx=contexts[a].get();
        auto batch=llama_batch_get_one(ids.data()+prefix+j,1);
        auto start=Clock::now();
        check(llama_decode(ctx,batch)==0,"Decode failed");
        llama_synchronize(ctx);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        check(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==prefix+j,"Decode length mismatch");
        return ms;
    };
    std::vector<float> expected(vocab);
    for (int a=0;a<3;++a) {
        prefill(a);
        for (int j=0;j<steps;++j) decode(a,j);
        prefill(a);
        std::ifstream gold(out/(std::string("logits-")+char('A'+a)+".f32"),std::ios::binary);
        for(int j=-1;j<steps;++j) {
            if (j>=0) decode(a,j);
            auto logits=llama_get_logits_ith(contexts[a].get(),-1);
            check(logits && bool(gold.read(reinterpret_cast<char*>(expected.data()),expected.size()*sizeof(float))),"Missing reference logits");
            check(std::memcmp(logits,expected.data(),expected.size()*sizeof(float))==0,"Interleaved context logits mismatch");
        }
    }
    std::ofstream csv(out/"interleaved-steps.csv");
    csv<<"round,step,order,arm,ms\n"<<std::fixed<<std::setprecision(7);
    for (int r=0;r<rounds;++r) {
        for (char arm : orders[r%6]) prefill(arm-'A');
        for (int j=0;j<steps;++j) {
            const auto &order=orders[(r+j)%6];
            std::array<double,3> times{};
            for (char arm : order) times[arm-'A']=decode(arm-'A',j);
            for (char arm : order) csv << r+1 << ',' << j+1 << ',' << order << ',' << arm << ',' << times[arm-'A'] << '\n';
        }
    }
    csv.close();
    check(csv.good(),"Timing output failed");
    contexts.clear();
    release();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
