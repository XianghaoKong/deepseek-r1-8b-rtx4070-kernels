const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '../r1-fusion-b12734/llama.cpp/ggml/src/ggml-cuda');
let src = fs.readFileSync(path.join(root, 'mmvq.cu'), 'utf8').replaceAll('\r\n', '\n');
function once(oldText, newText) {
    if (src.split(oldText).length !== 2) throw Error('Unexpected source: ' + oldText);
    src = src.replace(oldText, () => newText);
}
once('#include <cstdio>', '#include <cstdio>\n#include <cmath>\n#include <cstdlib>\n#include <vector>\n#include <algorithm>');
once('bool halve_iters = false>\n__launch_bounds__', 'bool halve_iters = false, bool warp_per_row = false>\n__launch_bounds__');
once('constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);', 'constexpr int nwarps = warp_per_row ? 1 : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);');
once('const     int tid = warp_size*threadIdx.y + threadIdx.x;\n    const     int row0 = rows_per_cuda_block*blockIdx.x;', 'const int tid = warp_per_row ? threadIdx.x : warp_size*threadIdx.y + threadIdx.x;\n    const int row0 = warp_per_row ? blockDim.y*blockIdx.x + threadIdx.y : rows_per_cuda_block*blockIdx.x;');
once('if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&', 'if (threadIdx.x < rows_per_cuda_block && (warp_per_row || threadIdx.y == 0) &&');
const begin = src.indexOf('    if (threadIdx.y > 0) {', src.indexOf('__shared__ float tmp_shared_gate'));
const end = src.indexOf('\n\n    dst +=', begin);
if (begin < 0 || end < 0) throw Error('Missing block reduction');
const block = src.slice(begin, end);
once(block, '    if constexpr (!warp_per_row) {\n' + block.split('\n').map(x => x.startsWith('#') || !x ? x : '    ' + x).join('\n') + '\n    }');
const traceBegin = src.indexOf('            if (type == GGML_TYPE_Q4_K && c_ncols_dst == 1 && !small_k && !halve_iters &&');
const traceEnd = src.indexOf('            ggml_cuda_kernel_launch(', traceBegin);
if (traceBegin < 0 || traceEnd < 0) throw Error('Missing launch site');
const dispatch = fs.readFileSync(path.join(__dirname, 'dispatch.inc'), 'utf8').trimEnd();
once(src.slice(traceBegin, traceEnd), dispatch + '\n');
fs.writeFileSync(path.join(__dirname, 'mmvq.cu'), src);
