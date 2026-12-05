#include "llama.h"
#include "ggml-backend.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
constexpr int prefix = 64;
constexpr int steps = 16;
static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static void profile(bool begin) {
    using Control = int(WINAPI *)();
    static HMODULE dll = LoadLibraryW(L"cudart64_13.dll");
    require(dll != nullptr, "Missing CUDA runtime");
    static auto start = reinterpret_cast<Control>(GetProcAddress(dll, "cudaProfilerStart"));
    static auto stop = reinterpret_cast<Control>(GetProcAddress(dll, "cudaProfilerStop"));
    require(start && stop && (begin ? start : stop)() == 0, "CUDA capture control failed");
}

int main(int argc, char **argv) try {
    require(argc == 6, "Usage: measure MODEL DOCUMENT {speed|trace|precision|audit|stock} OUT_DIR ORDER");
    const std::string task = argv[3], out = argv[4], order = argv[5];
    require(task == "speed" || task == "trace" || task == "precision" || task == "audit" || task == "stock", "Unknown task");
    require(order.size() == 3 && order.find('A') != std::string::npos &&
        order.find('B') != std::string::npos && order.find('C') != std::string::npos, "Invalid order");
    ggml_backend_load_all();
    llama_backend_init();
    auto cuda = GetModuleHandleW(L"ggml-cuda.dll");
    require(cuda != nullptr, "Private CUDA backend did not load");
    auto set_mode = reinterpret_cast<void (*)(char)>(GetProcAddress(cuda, "r1_set_ffn_read_mode"));
    require(task == "stock" || set_mode != nullptr, "Missing test dispatch");
    auto mode = [&](char c) { if (set_mode) set_mode(c); };
    mode('A');

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(bool(model), "Cannot load model");
    const auto *vocab = llama_model_get_vocab(model.get());
    const int nv = llama_vocab_n_tokens(vocab);
    require(nv == 151936, "Unexpected vocabulary");
    std::ifstream file(argv[2], std::ios::binary);
    std::array<char, 2048> excerpt{};
    file.read(excerpt.data(), excerpt.size());
    const int bytes = int(file.gcount());
    require(bytes > 0, "Missing input text");
    std::vector<llama_token> ids(bytes + 32);
    int count = llama_tokenize(vocab, excerpt.data(), bytes, ids.data(), int(ids.size()), false, false);
    require(count >= prefix + steps, "Input too short");
    ids.resize(prefix + steps);
    std::ofstream fixture(out + "/tokens.txt");
    for (auto id : ids) fixture << id << '\n';
    fixture.close();
    require(fixture.good(), "Cannot save input tokens");

    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = prefix;
    cp.n_seq_max = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    const int nctx = task == "audit" || task == "stock" ? 1 : 3;
    std::vector<Context> contexts;
    for (int i = 0; i < nctx; ++i) {
        contexts.emplace_back(llama_init_from_model(model.get(), cp), llama_free);
        require(bool(contexts.back()), "Cannot create context");
    }

    auto prefill = [&](int i) {
        auto *ctx = contexts[i].get();
        mode('A');
        auto mem = llama_get_memory(ctx);
        llama_memory_clear(mem, false);
        require(llama_memory_seq_pos_max(mem, 0) == -1, "KV reset failed");
        require(llama_decode(ctx, llama_batch_get_one(ids.data(), prefix)) == 0, "Prefill failed");
        llama_synchronize(ctx);
        require(llama_memory_seq_pos_max(mem, 0) == prefix - 1, "Wrong prompt length");
    };
    auto step_time = [&](int i, int step) {
        auto *ctx = contexts[i].get();
        auto batch = llama_batch_get_one(ids.data() + prefix + step, 1);
        auto start = Clock::now();
        require(llama_decode(ctx, batch) == 0, "Decode failed");
        llama_synchronize(ctx);
        const double ms = std::chrono::duration<double,std::milli>(Clock::now() - start).count();
        require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == prefix + step, "Wrong decode position");
        return ms;
    };
    // Each variant gets its own CUDA graph and KV cache for the timing run.
    for (int i = 0; i < nctx; ++i) {
        prefill(i);
        mode(char('A' + i));
        for (int j = 0; j < steps; ++j) step_time(i, j);
    }
    if (task == "speed") {
        std::ofstream timings(out + "/speed.csv");
        timings << "round,mode,step,wall_ms\n" << std::fixed << std::setprecision(7);
        const char *orders[] = {"ABC","BCA","CAB","CBA","ACB","BAC","BAC","ACB","CBA","CAB","BCA","ABC"};
        for (int r = 0; r < 12; ++r) for (char c : std::string(orders[r])) {
            const int i = c-'A';
            prefill(i);
            mode(c);
            std::array<double, steps> times;
            for (int j = 0; j < steps; ++j) times[j] = step_time(i, j);
            for (int j = 0; j < steps; ++j) timings << r+1 << ',' << c << ',' << j+1 << ',' << times[j] << '\n';
        }
        timings.close();
        require(timings.good(), "Cannot write speed results");
    } else if (task == "trace") {
        for (int i = 0; i < nctx; ++i) prefill(i);
        profile(true);
        for (char c : order) {
            mode(c);
            for (int j = 0; j < steps; ++j) step_time(c-'A', j);
        }
        profile(false);
    } else if (task == "audit") {
        prefill(0);
        mode('D');
        for (int j = 0; j < steps; ++j) step_time(0,j);
    } else {
        for (int i = 0; i < nctx; ++i) {
            const char c = char('A'+i);
            prefill(i);
            std::ofstream scores(out + "/" + (task == "stock" ? std::string("stock") : std::string(1,c)) + ".f32", std::ios::binary);
            auto save = [&]() {
                const float *v = llama_get_logits_ith(contexts[i].get(), -1);
                require(v != nullptr, "Missing logits");
                scores.write(reinterpret_cast<const char *>(v), sizeof(float)*nv);
            };
            save();
            mode(c);
            for (int j = 0; j < steps; ++j) { step_time(i,j); save(); }
            scores.close();
            require(scores.good(), "Cannot save logits");
        }
    }
    mode('A');
    contexts.clear();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
