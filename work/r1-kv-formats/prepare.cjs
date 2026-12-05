const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
// Reuse the exact 8K driver, warm-up, data and timing boundaries of the split experiment.
let driver = fs.readFileSync(path.resolve(__dirname,'../r1-attn-splits/measure.cpp'),'utf8').replaceAll('\r\n','\n');
function edit(from,to) {
    assert.equal(driver.split(from).length,2,'missing/ambiguous driver source: '+from);
    driver=driver.replace(from,()=>to);
}
edit('#include <windows.h>', '#include <windows.h>\n#include "memory.hpp"');
edit('argc == 5, "usage: measure MODEL DOCUMENT OUTPUT_PREFIX {speed|trace|precision}"',
    'argc == 6, "usage: measure MODEL DOCUMENT OUTPUT_PREFIX {speed|trace|precision|memory} {f16|q8_0}"');
edit('check(trace || precision || task == "speed", "unknown measurement");',
    `const std::string kv_type = argv[5];
    check(kv_type == "f16" || kv_type == "q8_0", "unknown KV format");
    check(trace || precision || task == "speed" || task == "memory", "unknown measurement");
    std::unique_ptr<VramSamples> vram;
    if (task == "memory") {
        vram = std::make_unique<VramSamples>(output);
        vram->sample("empty");
    }`);
edit('    const auto *vocab =', '    if (vram) vram->sample("weights");\n    const auto *vocab =');
edit('params.type_k = params.type_v = GGML_TYPE_F16;',
     'params.type_k = params.type_v = kv_type == "f16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;');
edit('    auto mem = llama_get_memory', '    if (vram) vram->sample("context");\n    auto mem = llama_get_memory');
edit('    prefill();\n    for', '    prefill();\n    if (vram) vram->sample("warm_prefill");\n    for');
edit('    const double prefill_ms = prefill();', '    if (vram) vram->sample("warm_decode");\n    const double prefill_ms = prefill();\n    if (vram) vram->sample("prefill");');
edit('        timings[i] = elapsed_ms(start);','        timings[i] = elapsed_ms(start);\n        if (vram) vram->sample("decode", i + 1);');
edit('"\\nkv_type=f16\\nprefill_ms="','"\\nkv_type=" << kv_type << "\\nprefill_ms="');
fs.writeFileSync(path.join(__dirname,'measure.cpp'),driver);
