const fs=require('node:fs'),path=require('node:path');
const original=path.resolve(__dirname,'../r1-fusion-b12734/llama.cpp/ggml/src/ggml-cuda/mmvq.cu');
let source=fs.readFileSync(original,'utf8').replaceAll('\r\n','\n');
function replace(from,to){
    if(source.split(from).length!==2)throw Error('Source changed: '+from);
    source=source.replace(from,()=>to);
}
replace('void ggml_cuda_mul_mat_vec_q(\n','#include "qk.inc"\n\nvoid ggml_cuda_mul_mat_vec_q(\n');
replace('    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);\n    {',
    '    const size_t packed_bytes=ne13*ne12*ne11*ne10_padded*sizeof(block_q8_1)/QK8_1;\n'+
    '    ggml_cuda_pool_alloc<char> local(ctx.pool());\n'+
    '    const Pair pair=identify_qk(ctx,src0,src1,dst,ids,fusion,packed_bytes);\n'+
    '    char *packed=quantize_qk(pair,ctx,src1,local,packed_bytes,stream,[&](char *buffer){');
replace('        quantize_row_q8_1_cuda(src1_d, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);\n    }',
    '        quantize_row_q8_1_cuda(src1_d, buffer, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);\n    });');
replace('src0->data, src0->type, src1_q8_1.get(), ids_d, fusion_local, dst_d, ne00,','src0->data, src0->type, packed, ids_d, fusion_local, dst_d, ne00,');
replace('ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);\n}', 'ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);\n    audit_projection(pair,dst,stream);\n}');
fs.writeFileSync(path.join(__dirname,'mmvq.cu'),source);
