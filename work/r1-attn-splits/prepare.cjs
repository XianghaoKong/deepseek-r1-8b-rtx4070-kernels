const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

const source = path.resolve(__dirname, '../r1-fusion-b12734/llama.cpp/ggml/src/ggml-cuda');
const generated = path.join(__dirname, 'generated');
fs.mkdirSync(generated, {recursive: true});
function load(file) {
    return fs.readFileSync(path.join(source, file), 'utf8').replaceAll('\r\n', '\n');
}
function replaceOnce(input, from, to) {
    assert.equal(input.split(from).length, 2, 'Expected one occurrence of ' + from);
    return input.replace(from, () => to);
}
let common = replaceOnce(load('fattn-common.cuh'), '#include <cstdint>', '#include <cstdint>\n#include <cstdlib>');
// The original function template also exists in other CUDA objects. Give the
// F16 test copy private linkage so the linker cannot select a different copy.
common = replaceOnce(common, 'void launch_fattn(', 'static void experiment_launch_fattn(');
const anchor = '        blocks_num.x = ntiles_x;';
const override = `        if constexpr (DV == 128 && ncols1 == 1 && ncols2 == 1) {
            if (Q->ne[1] == 1 && Q->ne[2] == 32 && Q->ne[3] == 1 &&
                K->ne[2] == 8 && n_kv_cols == 8448 &&
                K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
                static const int requested = [] {
                    const char * value = std::getenv("R1_ATTN_SPLITS");
                    return value ? std::atoi(value) : 17;
                }();
                GGML_ASSERT(requested == 8 || requested == 17 || requested == 34);
                GGML_ASSERT(parallel_blocks == 17 && requested <= ntiles_KV);
                if (requested != 17) {
                    parallel_blocks = requested;
                }
            }
        }
`;
common = replaceOnce(common, anchor, override + '\n' + anchor);
const vec = replaceOnce(load('fattn-vec.cuh'), '    launch_fattn<', '    experiment_launch_fattn<');
const unitName = 'fattn-vec-instance-f16-f16.cu';
const unit = replaceOnce(load('template-instances/' + unitName), '"../fattn-vec.cuh"', '"fattn-vec.cuh"');
for (const [file, contents] of [['fattn-common.cuh', common], ['fattn-vec.cuh', vec], [unitName, unit]]) {
    fs.writeFileSync(path.join(generated, file), contents);
}
