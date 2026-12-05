#include "llama.h"
#include "ggml-backend.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "memory.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int prefix_length = 8192;
constexpr int decode_steps = 64;
constexpr int batch_size = 512;

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static double elapsed_ms(Clock::time_point since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}
static void profiler(bool begin) {
    static HMODULE runtime = LoadLibraryW(L"cudart64_13.dll");
    using Control = int(WINAPI *)();
    static auto start = runtime ? (Control)GetProcAddress(runtime, "cudaProfilerStart") : nullptr;
    static auto stop = runtime ? (Control)GetProcAddress(runtime, "cudaProfilerStop") : nullptr;
    check(start && stop && (begin ? start : stop)() == 0, "CUDA profiler control failed");
}

int main(int argc, char **argv) try {
    check(argc == 6, "usage: measure MODEL DOCUMENT OUTPUT_PREFIX {speed|trace|precision|memory} {f16|q8_0}");
    const std::string output = argv[3], task = argv[4];
    const bool trace = task == "trace", precision = task == "precision";
    const std::string kv_type = argv[5];
    check(kv_type == "f16" || kv_type == "q8_0", "unknown KV format");
    check(trace || precision || task == "speed" || task == "memory", "unknown measurement");
    std::unique_ptr<VramSamples> vram;
    if (task == "memory") {
        vram = std::make_unique<VramSamples>(output);
        vram->sample("empty");
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    check(bool(model), "could not load model");
    if (vram) vram->sample("weights");
    const auto *vocab = llama_model_get_vocab(model.get());
    const int vocab_size = llama_vocab_n_tokens(vocab);
    std::ifstream input(argv[2], std::ios::binary);
    check(input.good(), "could not open input document");
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    std::vector<llama_token> tokens(text.size() + 16);
    const int count = llama_tokenize(vocab, text.data(), (int)text.size(), tokens.data(), (int)tokens.size(), false, false);
    check(count >= prefix_length + decode_steps + 1, "insufficient text for forced continuation");
    tokens.resize(count);

    auto params = llama_context_default_params();
    params.n_ctx = 9216;
    params.n_batch = params.n_ubatch = batch_size;
    params.n_seq_max = 1;
    params.type_k = params.type_v = kv_type == "f16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), params), llama_free);
    check(bool(ctx), "could not create context");
    if (vram) vram->sample("context");
    auto mem = llama_get_memory(ctx.get());
    check(mem && llama_n_ctx_seq(ctx.get()) >= prefix_length + decode_steps, "invalid KV capacity");
    auto decode = [&](int start, int n) {
        auto batch = llama_batch_get_one(tokens.data() + start, n);
        check(llama_decode(ctx.get(), batch) == 0, "llama_decode failed");
    };
    auto prefill = [&]() {
        llama_synchronize(ctx.get());
        llama_memory_clear(mem, false);
        check(llama_memory_seq_pos_max(mem, 0) == -1, "KV did not reset");
        const auto start = Clock::now();
        for (int i = 0; i < prefix_length; i += batch_size) decode(i, batch_size);
        llama_synchronize(ctx.get());
        const auto duration = elapsed_ms(start);
        check(llama_memory_seq_pos_min(mem, 0) == 0 && llama_memory_seq_pos_max(mem, 0) == prefix_length - 1,
              "wrong KV range after prefill");
        return duration;
    };
    // Warm the same model, KV shape and decode graph before each measured run.
    prefill();
    if (vram) vram->sample("warm_prefill");
    for (int i = 0; i < 8; i++) {
        decode(prefix_length + i, 1);
        llama_synchronize(ctx.get());
    }
    if (vram) vram->sample("warm_decode");
    const double prefill_ms = prefill();
    if (vram) vram->sample("prefill");
    std::ofstream logits;
    if (precision) {
        logits.open(output + ".f32", std::ios::binary);
        check(logits.good(), "could not open logits output");
    }
    auto save_logits = [&]() {
        const float *scores = llama_get_logits_ith(ctx.get(), -1);
        check(scores != nullptr, "missing full-vocabulary logits");
        logits.write(reinterpret_cast<const char *>(scores), sizeof(float) * vocab_size);
        check(logits.good(), "could not write logits");
    };
    if (precision) save_logits(); // Row 0 predicts the first continuation token.
    std::array<double, decode_steps> timings{};
    if (trace) profiler(true);
    for (int i = 0; i < decode_steps; i++) {
        const auto start = Clock::now();
        decode(prefix_length + i, 1);
        llama_synchronize(ctx.get());
        timings[i] = elapsed_ms(start);
        if (vram) vram->sample("decode", i + 1);
        check(llama_memory_seq_pos_max(mem, 0) == prefix_length + i, "wrong decode position");
        if (precision) save_logits();
    }
    if (trace) profiler(false);
    std::ofstream steps(output + "-steps.csv");
    steps << "step,visible_kv,input_token,next_token,wall_ms\n" << std::fixed << std::setprecision(6);
    for (int i = 0; i < decode_steps; i++) {
        steps << i + 1 << ',' << prefix_length + i + 1 << ',' << tokens[prefix_length + i] << ','
              << tokens[prefix_length + i + 1] << ',' << timings[i] << '\n';
    }
    std::ofstream meta(output + "-meta.txt");
    meta << "vocab=" << vocab_size << "\ncorpus_tokens=" << count << "\nprefix=" << prefix_length
         << "\nsteps=" << decode_steps << "\ncontext_capacity=" << llama_n_ctx(ctx.get())
         << "\nkv_type=" << kv_type << "\nprefill_ms=" << std::fixed << std::setprecision(6) << prefill_ms << '\n';
    steps.close();
    meta.close();
    check(steps.good() && meta.good(), "could not write measurement outputs");
    if (precision) { logits.close(); check(logits.good(), "could not flush logits"); }
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Measurement failed: " << e.what() << '\n';
    return 1;
}
