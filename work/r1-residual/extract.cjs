// Generate the untouched upstream kernel and the two-output, matched-order variant.
const fs=require('node:fs'), path=require('node:path'), cp=require('node:child_process');
const dir=path.resolve(__dirname,'../r1-flashinfer/flashinfer');
const commit=cp.execFileSync('git',['-C',dir,'rev-parse','HEAD'],{encoding:'utf8'}).trim();
if(commit!=='ebf047a43bf84a2d0a635d25c697b51f4addded9') throw Error('Unexpected FlashInfer revision');
const norm=fs.readFileSync(path.join(dir,'include/flashinfer/norm.cuh'),'utf8').replaceAll('\r\n','\n');
const start=norm.indexOf('template <uint32_t VEC_SIZE, typename T>\n__global__ void FusedAddRMSNormKernel');
const wrapper=norm.indexOf('template <typename T>\ncudaError_t FusedAddRMSNorm(',start);
const end=norm.indexOf('template <uint32_t VEC_SIZE, typename T, typename O>',wrapper);
if(start<0||wrapper<0||end<0) throw Error('Missing upstream definitions');
const imports='#include <numeric>\n#include <algorithm>\n#include <flashinfer/math.cuh>\n#include <flashinfer/utils.cuh>\n#include <flashinfer/vec_dtypes.cuh>\n';
function subst(s,from,to){if(s.split(from).length!==2)throw Error('Unexpected code: '+from);return s.replace(from,()=>to);}
let ours=norm.slice(start,wrapper);
ours=subst(ours,'FusedAddRMSNormKernel(T* __restrict__ input, T* __restrict__ residual,','R1FusedResidual(const T* input, const T* residual, T* out, T* carry,');
ours=subst(ours,'      sum_sq += x * x;\n','');
ours=subst(ours,'    if ((i * num_threads + thread_id) * VEC_SIZE < d) {\n      residual_vec.store(residual',[
    '    static_assert(VEC_SIZE == 4);',
    '    const float a=x_vec[0], b=x_vec[1], c=x_vec[2], d4=x_vec[3];',
    '    float local=__fmul_rn(b,b);',
    '    local=__fmaf_rn(a,a,local);',
    '    local=__fmaf_rn(c,c,local);',
    '    sum_sq+=__fmaf_rn(d4,d4,local);',
    '    if ((i * num_threads + thread_id) * VEC_SIZE < d) {',
    '      residual_vec.store(carry'].join('\n'));
ours=subst(ours,'input_vec.store(input','input_vec.store(out');
fs.writeFileSync(path.join(__dirname,'fi_fused.cuh'),norm.slice(0,norm.indexOf('#ifndef'))+imports+
    'namespace flashinfer { namespace norm {\n'+norm.slice(start,end)+ours+'} }\n');
