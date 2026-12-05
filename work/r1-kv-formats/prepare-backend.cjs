const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const src=path.resolve(__dirname,'../r1-fusion-b12734/llama.cpp/ggml/src/ggml-cuda');
const dst=path.join(__dirname,'generated');
fs.mkdirSync(dst,{recursive:true});
function from(name) {return fs.readFileSync(path.join(src,name),'utf8').replaceAll('\r\n','\n');}
function replaceOnce(text,from,to) {
    assert.equal(text.split(from).length,2,from);
    return text.replace(from,()=>to);
}
let common=replaceOnce(from('fattn-common.cuh'),'void launch_fattn(','static void kv17_launch_fattn(');
const mark='        blocks_num.x = ntiles_x;';
common=replaceOnce(common,mark,`        // Match the F16 control's split count for the 8K single-token measurement.
        if constexpr (DV == 128 && ncols1 == 1 && ncols2 == 1) {
            if (Q->ne[1] == 1 && Q->ne[2] == 32 && Q->ne[3] == 1 &&
                K->ne[2] == 8 && n_kv_cols == 8448 &&
                K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
                GGML_ASSERT(ntiles_KV >= 17);
                parallel_blocks = 17;
            }
        }
`+'\n'+mark);
const unit='fattn-vec-instance-q8_0-q8_0.cu';
for (const [name,text] of [['fattn-common.cuh',common],
    ['fattn-vec.cuh',replaceOnce(from('fattn-vec.cuh'),'    launch_fattn<','    kv17_launch_fattn<')],
    [unit,replaceOnce(from('template-instances/'+unit),'"../fattn-vec.cuh"','"fattn-vec.cuh"')]]) {
    fs.writeFileSync(path.join(dst,name),text);
}
