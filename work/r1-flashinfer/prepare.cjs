const fs = require('node:fs');
const path = require('node:path');
const git = require('node:child_process');
const here = __dirname;
const fork = path.join(here, 'flashinfer');
const commit = git.execFileSync('git', ['-C', fork, 'rev-parse', 'HEAD'], {encoding:'utf8'}).trim();
if (commit !== 'ebf047a43bf84a2d0a635d25c697b51f4addded9') throw Error('Unexpected FlashInfer revision');
const source = fs.readFileSync(path.join(fork, 'include/flashinfer/norm.cuh'), 'utf8').replaceAll('\r\n','\n');
const begin = source.indexOf('template <uint32_t VEC_SIZE, typename T>\n__global__ void RMSNormKernel');
const end = source.indexOf('template <uint32_t VEC_SIZE, typename T, typename O>',begin);
if (begin<0 || end<0) throw Error('RMSNorm definitions not found');
// Take the official GPU kernel and its host wrapper, excluding unrelated quantization/TRT dependencies.
const imports = '#include <numeric>\n#include <algorithm>\n#include <flashinfer/math.cuh>\n#include <flashinfer/utils.cuh>\n#include <flashinfer/vec_dtypes.cuh>\n';
fs.writeFileSync(path.join(here,'fi_rms.cuh'), source.slice(0, source.indexOf('#ifndef')) + imports +
    'namespace flashinfer { namespace norm {\n' + source.slice(begin,end) + '} }\n');
const originalLoop = /#pragma unroll\n    for \(uint32_t j = 0; j < VEC_SIZE; j\+\+\) \{\n      sum_sq \+= float\(input_vec\[j\]\) \* float\(input_vec\[j\]\);\n    \}/;
let diagnostic = source.slice(begin,source.indexOf('template <typename T>\ncudaError_t RMSNorm',begin));
if(!originalLoop.test(diagnostic)) throw Error('Unexpected local reduction');
diagnostic=diagnostic.replace('void RMSNormKernel(', 'void R1MatchedLocalKernel(').replace(originalLoop,
    'static_assert(VEC_SIZE == 4);\n    const float a=input_vec[0], b=input_vec[1], c=input_vec[2], d4=input_vec[3];\n' +
    '    // GGML sm_89 SASS rounds b*b before FMA(a,a,...) for a float4.\n' +
    '    float local = __fmul_rn(b,b);\n    local = __fmaf_rn(a,a,local);\n    local = __fmaf_rn(c,c,local);\n' +
    '    sum_sq += __fmaf_rn(d4,d4,local);');
fs.writeFileSync(path.join(here,'aligned.cuh'), 'namespace flashinfer { namespace norm {\n'+diagnostic+'} }\n');
const ggml = path.resolve(here,'../r1-fusion-b12734/llama.cpp/ggml/src/ggml-cuda/norm.cu');
let norm=fs.readFileSync(ggml,'utf8').replaceAll('\r\n','\n');
const hook='    const int n4 = ncols / 4;';
if(norm.split(hook).length!==2) throw Error('Unexpected ggml dispatch');
norm=norm.replace('#include <cstdint>', '#include <cstdint>\n#include "compare.cuh"')
         .replace(hook,()=>fs.readFileSync(path.join(here,'norm_hook.inc'),'utf8')+'\n'+hook);
fs.writeFileSync(path.join(here,'norm.cu'),norm);
