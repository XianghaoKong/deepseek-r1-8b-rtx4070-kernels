const fs = require('node:fs');
const path = require('node:path');
const root = __dirname;
const read = f => fs.readFileSync(path.resolve(root,f),'utf8').replaceAll('\r\n','\n');
const save = (f,s) => fs.writeFileSync(path.join(root,f),s);
function replaceOnce(s, search, replacement) {
    if (s.split(search).length !== 2) throw Error('Unexpected source: '+search);
    return s.replace(search,()=>replacement);
}
const probe = process.argv[2]==='probe';
let src=read('../r1-fusion-b12734/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu');
const begin='static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {';
src=replaceOnce(src,begin,'#include "'+(probe?'probe.inc':'residual.inc')+'"\n'+begin);
if(probe){
    const marker='int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);';
    src=replaceOnce(src,marker,marker+'\n                r1_probe(cgraph,i,nodes_to_skip);');
} else {
    const marker='    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&';
    src=replaceOnce(src,marker,'    if (res_mode != \'A\') {\n        const int decision = r1_try(*cuda_ctx,cgraph,i);\n        if (decision >= 0) return decision;\n    }\n\n'+marker);
    require('./extract.cjs');
}
save('ggml-cuda.cu',src);
