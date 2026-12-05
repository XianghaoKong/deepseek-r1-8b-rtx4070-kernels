const assert=require('node:assert/strict');
const {DatabaseSync}=require('node:sqlite');
function traceSteps(file,format,expectedSplit=17) {
    const db=new DatabaseSync(file,{readOnly:true});
    let kernels;
    try {
        kernels=db.prepare(`select k.start,k.end,k.streamId stream,k.gridX gx,k.gridY gy,k.gridZ gz,
            k.blockX bx,k.blockY by_,k.blockZ bz,s.value name from CUPTI_ACTIVITY_KIND_KERNEL k
            join StringIds s on k.demangledName=s.id where k.deviceId=0 order by k.start`).all();
    } finally {db.close();}
    const quant=format==='q8_0', type=quant?8:1;
    const rows=[], streams=new Set();
    const blank=()=>({main:0,combine:0,rotation:0,write:0,total:0,mains:0,merges:0,rotations:0,writes:0,count:0});
    let step=blank();
    for (const k of kernels) {
        const duration=k.end-k.start;
        step.total+=duration;
        step.count++;
        streams.add(k.stream);
        if (k.name.includes('flash_attn_ext_vec<')) {
            assert.ok(k.name.includes('(int)128, (int)1, (ggml_type)'+type+', (ggml_type)'+type+', (bool)0>'),k.name);
            assert.deepEqual([k.gx,k.gy,k.gz,k.bx,k.by_,k.bz],[1,expectedSplit,32,32,4,1]);
            assert.equal(step.mains,step.merges);
            step.main+=duration;
            step.mains++;
        } else if (k.name.includes('flash_attn_combine_results<')) {
            assert.deepEqual([k.gx,k.gy,k.gz,k.bx,k.by_,k.bz],[1,32,1,128,1,1]);
            assert.equal(step.mains,step.merges+1);
            step.combine+=duration;
            step.merges++;
        } else if (k.name.includes('flash_attn')) {
            throw Error('Unexpected Attention kernel '+k.name);
        } else if (k.name.includes('fwht_cuda<')) {
            step.rotation+=duration;
            step.rotations++;
        } else if (/\bk_set_rows(?:_quant)?</.test(k.name)) {
            assert.ok(quant?k.name.includes('block_q8_0'):k.name.includes('__half>'),k.name);
            step.write+=duration;
            step.writes++;
        }
        if (k.gx===151936 && k.name.includes('mul_mat_vec_q<')) {
            assert.deepEqual([step.mains,step.merges],[36,36]);
            const core=step.main+step.combine, extended=core+step.rotation+step.write;
            rows.push({step:rows.length+1,visible_kv:8193+rows.length,grid_y:expectedSplit,
                main_ms:step.main/1e6,combine_ms:step.combine/1e6,attention_ms:core/1e6,
                rotation_ms:step.rotation/1e6,explicit_kv_write_ms:step.write/1e6,
                attention_plus_cache_ops_ms:extended/1e6,other_gpu_ms:(step.total-extended)/1e6,
                all_gpu_ms:step.total/1e6,main_kernels:step.mains,combine_kernels:step.merges,
                rotations:step.rotations,explicit_kv_writes:step.writes,all_kernels:step.count});
            step=blank();
        }
    }
    assert.equal(step.count,0);
    assert.equal(rows.length,64);
    assert.equal(streams.size,1);
    return rows;
}
module.exports={traceSteps};
