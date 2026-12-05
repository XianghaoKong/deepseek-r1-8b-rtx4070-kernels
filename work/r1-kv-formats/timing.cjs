const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const {data,output,median,mean,records,saveCsv,readMeta}=require('./results.cjs');
const {traceSteps}=require('./trace.cjs');
const ref=require('../../outputs/R1-Long-Context-Attention/baseline.json');
const formats=['f16','q8_0'],speedRows=[],speedRounds=[],traceRows=[],traceRounds=[];
const traceKeys=['main_ms','combine_ms','attention_ms','rotation_ms','explicit_kv_write_ms','attention_plus_cache_ops_ms','other_gpu_ms','all_gpu_ms'];
for (const format of formats) {
    for (let round=1;round<=12;round++) {
        const name='speed-r'+round+'-'+format,meta=readMeta(name);
        assert.equal(meta.kv_type,format);
        assert.deepEqual([+meta.prefix,+meta.steps,+meta.context_capacity],[8192,64,9216]);
        const rows=records(path.join(data,name+'-steps.csv'));
        assert.deepEqual(rows.map(r=>+r.input_token),ref.tokenIds);
        const times=rows.map(r=>+r.wall_ms);
        rows.forEach(r=>speedRows.push({format,round,...r}));
        speedRounds.push({format,round,tpot_ms:median(times),mean_ms:mean(times),sustained_tok_s:1000/mean(times),
            after_four_ms:median(times.slice(4)),prefill_ms:+meta.prefill_ms});
    }
    for (let round=1;round<=6;round++) {
        const name='trace-r'+round+'-'+format;
        const rows=traceSteps(path.join(data,name+'.sqlite'),format);
        for (const r of rows) {
            assert.deepEqual([r.rotations,r.explicit_kv_writes],format==='f16'?[0,36]:[144,72]);
            traceRows.push({format,round,...r});
        }
        const stats={format,round};
        for (const k of traceKeys) stats[k]=median(rows.map(r=>r[k]));
        stats.all_kernels_per_step=median(rows.map(r=>r.all_kernels));
        traceRounds.push(stats);
    }
}
function summarize(input,keys,format) {
    const rows=input.filter(r=>r.format===format);
    return Object.fromEntries(keys.map(k=>[k,median(rows.map(r=>r[k]))]));
}
function paired(input,keys) {
    const pairs=[];
    for (const f of input.filter(r=>r.format==='f16')) {
        const q=input.find(r=>r.format==='q8_0'&&r.round===f.round);
        const row={round:f.round};
        for (const k of keys) {
            row[k+'_q8_minus_f16']=q[k]-f[k];
            if (f[k]>0) row[k+'_change_pct']=100*(q[k]-f[k])/f[k];
        }
        pairs.push(row);
    }
    return pairs;
}
const speedKeys=['tpot_ms','mean_ms','sustained_tok_s','after_four_ms','prefill_ms'];
const speedPairs=paired(speedRounds,speedKeys),tracePairs=paired(traceRounds,traceKeys);
const summary=formats.map(format=>({format,...summarize(speedRounds,speedKeys,format),
    ...summarize(traceRounds,[...traceKeys,'all_kernels_per_step'],format)}));
function describePairs(pairs) {
    const keys=Object.keys(pairs[0]).filter(k=>k!=='round');
    return Object.fromEntries(keys.map(k=>{
        const x=pairs.map(r=>r[k]).toSorted((a,b)=>a-b);
        return [k,{median:median(x),min:x[0],max:x.at(-1),negative:x.filter(v=>v<0).length,positive:x.filter(v=>v>0).length,
            middle_low:x.length===12?x[2]:x[1],middle_high:x.length===12?x[9]:x.at(-2)}];
    }));
}
const controls={model:'DeepSeek-R1-0528-Qwen3-8B Q4_K_M',gpu:'RTX 4070 12 GB',driver:'621.14',nsys:'2026.6.1',
    engine:'llama.cpp',backend:'CUDA',llamaRevision:ref.llamaRevision,corpus:ref.corpus,corpusSHA256:ref.corpusSHA256,
    tokenIds:ref.tokenIds,modelBlob:'e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d',
    prefix:8192,steps:64,capacity:9216,n_batch:512,decode_batch:1,query_heads:32,kv_heads:8,head_dimension:128,layers:36,
    speed_rounds:12,nsys_rounds:6,decode_splits:17};
const stockProbe=traceSteps(path.join(data,'probe-q8_0.sqlite'),'q8_0',11);
assert.equal(stockProbe.length,64);
assert.equal(speedRows.length,1536);
assert.equal(traceRows.length,768);
for (const [name,rows] of [['speed-steps.csv',speedRows],['speed-rounds.csv',speedRounds],['speed-paired.csv',speedPairs],
    ['nsys-steps.csv',traceRows],['nsys-rounds.csv',traceRounds],['nsys-paired.csv',tracePairs],['timing-summary.csv',summary]]) saveCsv(name,rows);
const outputData={controls,summary,paired_speed:describePairs(speedPairs),paired_nsys:describePairs(tracePairs)};
fs.writeFileSync(path.join(output,'timing.json'),JSON.stringify(outputData,null,2)+'\n');
console.table(summary);
