const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {data,output,mean,median,steps,saveCsv} = require('./results.cjs');
const {traceSteps} = require('./trace.cjs');
const baseline = require('../../outputs/R1-Long-Context-Attention/baseline.json');
const splits=[8,17,34];
const speedRows=[], speedRounds=[], traceRows=[], traceRounds=[], pairs=[];
const speedCount=12, traceCount=6;
for (const split of splits) {
    for (let round=1; round<=speedCount; round++) {
        const name='speed-r'+round+'-s'+split;
        const raw=steps(name), times=raw.map(r=>r.wall_ms);
        assert.deepEqual(raw.map(r=>r.input_token),baseline.tokenIds);
        const meta=fs.readFileSync(path.join(data,name+'-meta.txt'),'utf8');
        assert.match(meta,/kv_type=f16/);
        assert.match(meta,/prefix=8192/);
        const prefill=Number(meta.match(/^prefill_ms=([\d.]+)/m)[1]);
        raw.forEach(r=>speedRows.push({split,round,...r}));
        speedRounds.push({split,round,median_ms:median(times),mean_ms:mean(times),sustained_tok_s:1000/mean(times),
            median_after_4_ms:median(times.slice(4)),prefill_ms:prefill});
    }
    for (let round=1; round<=traceCount; round++) {
        const stem='trace-r'+round+'-s'+split;
        const raw=steps(stem);
        assert.deepEqual(raw.map(r=>r.input_token),baseline.tokenIds);
        const trace=traceSteps(path.join(data,stem+'.sqlite'),split);
        trace.forEach((r,i)=>traceRows.push({split,round,...r,visible_kv:raw[i].visible_kv}));
        const row={split,round};
        for (const key of ['main_ms','combine_ms','attention_ms','all_gpu_ms','other_gpu_ms']) {
            row[key]=median(trace.map(r=>r[key]));
        }
        traceRounds.push(row);
    }
}
function runMedian(rows,field) {return median(rows.map(r=>r[field]));}
const comparison=[];
for (const split of [8,34]) {
    for (let round=1;round<=speedCount;round++) {
        const test=speedRounds.find(r=>r.split===split&&r.round===round);
        const ref=speedRounds.find(r=>r.split===17&&r.round===round);
        pairs.push({split,round,tpot_delta_ms:test.median_ms-ref.median_ms,
            tpot_reduction_pct:100*(ref.median_ms-test.median_ms)/ref.median_ms,
            sustained_change_tok_s:test.sustained_tok_s-ref.sustained_tok_s,
            sustained_change_pct:100*(test.sustained_tok_s/ref.sustained_tok_s-1)});
    }
    const subset=pairs.filter(r=>r.split===split);
    const sorted=subset.map(r=>r.tpot_reduction_pct).sort((a,b)=>a-b);
    // Sign-based median interval for n=12: [third, tenth] has 96.14% nominal coverage.
    const attDelta=[], mainDelta=[], combineDelta=[];
    for (let round=1;round<=traceCount;round++) {
        const ref=traceRounds.find(r=>r.split===17&&r.round===round);
        const test=traceRounds.find(r=>r.split===split&&r.round===round);
        attDelta.push(test.attention_ms-ref.attention_ms);
        mainDelta.push(test.main_ms-ref.main_ms);
        combineDelta.push(test.combine_ms-ref.combine_ms);
    }
    comparison.push({split,reference:17,paired_tpot_delta_ms:runMedian(subset,'tpot_delta_ms'),
        paired_tpot_reduction_pct:median(sorted),paired_tpot_reduction_low_pct:sorted[2],
        paired_tpot_reduction_high_pct:sorted[9],wins:sorted.filter(p=>p>0).length,rounds:subset.length,
        paired_sustained_tok_s:runMedian(subset,'sustained_change_tok_s'),
        paired_sustained_pct:runMedian(subset,'sustained_change_pct'),trace_paired_delta_ms:median(attDelta),
        trace_delta_min_ms:Math.min(...attDelta),trace_delta_max_ms:Math.max(...attDelta),
        trace_main_delta_ms:median(mainDelta),trace_combine_delta_ms:median(combineDelta)});
}
const summary=splits.map(split=>{
    const speed=speedRounds.filter(r=>r.split===split), trace=traceRounds.filter(r=>r.split===split);
    const tpot=runMedian(speed,'median_ms');
    const attention=runMedian(trace,'attention_ms');
    const refAttention=runMedian(traceRounds.filter(r=>r.split===17),'attention_ms');
    return {split, tpot_ms:tpot, typical_toks_per_s:1000/tpot,
        sustained_toks_per_s:runMedian(speed,'sustained_tok_s'),mean_step_ms:runMedian(speed,'mean_ms'),
        round_tpot_min:Math.min(...speed.map(r=>r.median_ms)),round_tpot_max:Math.max(...speed.map(r=>r.median_ms)),
        after4_tpot_ms:runMedian(speed,'median_after_4_ms'),prefill_ms:runMedian(speed,'prefill_ms'),
        main_ms:runMedian(trace,'main_ms'),combine_ms:runMedian(trace,'combine_ms'),attention_ms:attention,
        attention_vs_17_pct:100*(attention/refAttention-1),other_gpu_ms:runMedian(trace,'other_gpu_ms'),
        trace_attention_min:Math.min(...trace.map(r=>r.attention_ms)),trace_attention_max:Math.max(...trace.map(r=>r.attention_ms))};
});
assert.equal(speedRows.length,2304);
assert.equal(traceRows.length,1152);
assert.equal(new Set(traceRows.map(r=>r.all_kernels)).size,1);
const inputMetadata={model:'DeepSeek-R1-0528-Qwen3-8B Q4_K_M',modelBlob:'e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d',
    corpus:baseline.corpus,corpusSHA256:baseline.corpusSHA256,llamaRevision:baseline.llamaRevision,
    tokenIds:baseline.tokenIds,prefix:8192,contextCapacity:9216,steps:64,kvType:'F16',vocab:151936,
    gpu:'NVIDIA GeForce RTX 4070 12 GB',unprofiledRounds:speedCount,traceRounds:traceCount};
for (const [name,rows] of [['timing-summary.csv',summary],['paired-comparisons.csv',comparison],
    ['paired-rounds.csv',pairs],['speed-rounds.csv',speedRounds],['speed-steps.csv',speedRows],
    ['trace-rounds.csv',traceRounds],['trace-steps.csv',traceRows]]) saveCsv(name,rows);
fs.writeFileSync(path.join(output,'timing.json'),JSON.stringify({inputMetadata,summary,comparison},null,2)+'\n');
console.table(summary.map(x=>({split:x.split,tpot:x.tpot_ms,tok_s:x.sustained_toks_per_s,main:x.main_ms,
    combine:x.combine_ms,attention:x.attention_ms,range:[x.trace_attention_min,x.trace_attention_max].join('/')})));
console.table(comparison);
