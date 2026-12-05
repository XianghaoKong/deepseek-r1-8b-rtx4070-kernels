const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const {data,output,median,records,saveCsv}=require('./results.cjs');
const MiB=1024**2,formats=['f16','q8_0'],samples=[],rounds=[];
const mib=v=>v===''?null:Number(v)/MiB;
function optionalMedian(values) {
    const available=values.filter(Number.isFinite);
    return available.length?median(available):null;
}
for (const format of formats) {
    for (let round=1;round<=4;round++) {
        const name='memory-r'+round+'-'+format;
        const log=fs.readFileSync(path.join(data,name+'-backend.log'),'utf8');
        const match=log.match(/size =\s*([\d.]+) MiB\s+\(\s*(\d+) cells,\s*(\d+) layers,[^\n]+?\), K \((\w+)\):\s*([\d.]+) MiB, V \((\w+)\):\s*([\d.]+) MiB/);
        assert.ok(match,'Missing KV allocation in '+name);
        const [,kv,capacity,layers,kt,k,vt,v]=match;
        assert.deepEqual([+capacity,+layers,kt,vt],[9216,36,format,format]);
        const model=Number(log.match(/CUDA0 model buffer size\s*=\s*([\d.]+) MiB/)[1]);
        const compute=Number(log.match(/CUDA0 compute buffer size\s*=\s*([\d.]+) MiB/)[1]);
        const rotation=Number(log.match(/CUDA0 rotation buffer size\s*=\s*([\d.]+) MiB/)?.[1]??0);
        assert.ok(log.includes('offloaded 37/37 layers to GPU'));
        const rows=records(path.join(data,name+'-memory.csv')).map(r=>({format,round,stage:r.stage,step:+r.step,
            process_local_mib:mib(r.process_local_bytes),process_nonlocal_mib:mib(r.process_nonlocal_bytes),
            adapter_used_mib:mib(r.adapter_used_bytes)}));
        samples.push(...rows);
        const decode=rows.filter(r=>r.stage==='decode');
        assert.deepEqual(decode.map(r=>r.step),Array.from({length:64},(_,i)=>i+1));
        const stage=label=>rows.find(r=>r.stage===label);
        const stable=median(decode.map(r=>r.process_local_mib));
        assert.ok(stable>model,'DXGI did not report process-local VRAM');
        assert.equal(+k + +v,+kv);
        const bytesPerHead=format==='f16'?128*2:128/32*34;
        const payloadPerToken=2*8*36*bytesPerHead;
        assert.equal(9216*payloadPerToken/MiB,+kv);
        rounds.push({format,round,capacity_tokens:+capacity,k_mib:+k,v_mib:+v,allocated_kv_mib:+kv,
            logical_kv_at_8192_mib:8192*payloadPerToken/MiB,logical_kv_at_8256_mib:8256*payloadPerToken/MiB,
            logged_model_mib:model,logged_compute_mib:compute,logged_rotation_mib:rotation,
            process_empty_mib:stage('empty').process_local_mib,process_weights_mib:stage('weights').process_local_mib,
            process_context_mib:stage('context').process_local_mib,process_prefill_mib:stage('prefill').process_local_mib,
            process_decode_mib:stable,process_decode_min_mib:Math.min(...decode.map(r=>r.process_local_mib)),
            process_decode_max_mib:Math.max(...decode.map(r=>r.process_local_mib)),
            proc_nonlocal_decode_mib:optionalMedian(decode.map(r=>r.process_nonlocal_mib)),
            whole_card_empty_mib:stage('empty').adapter_used_mib,
            whole_card_decode_mib:optionalMedian(decode.map(r=>r.adapter_used_mib))});
    }
}
const keys=Object.keys(rounds[0]).filter(k=>k!=='round'&&k!=='format');
const summary=formats.map(format=>({format,...Object.fromEntries(keys.map(k=>[k,
    optionalMedian(rounds.filter(r=>r.format===format).map(r=>r[k]))]))}));
const paired=[];
for(let j=1;j<=4;j++) {
    const a=rounds.find(r=>r.format==='f16'&&r.round===j),b=rounds.find(r=>r.format==='q8_0'&&r.round===j);
    paired.push({round:j,kv_saved_mib:a.allocated_kv_mib-b.allocated_kv_mib,
        process_decode_saved_mib:a.process_decode_mib-b.process_decode_mib,
        process_decode_saved_pct:100*(a.process_decode_mib-b.process_decode_mib)/a.process_decode_mib});
}
saveCsv('memory-snapshots.csv',samples);
saveCsv('memory-rounds.csv',rounds);
saveCsv('memory-paired.csv',paired);
saveCsv('memory-summary.csv',summary);
fs.writeFileSync(path.join(output,'memory.json'),JSON.stringify({unit:'MiB',summary,paired},null,2)+'\n');
console.table(summary.map(r=>({format:r.format,kv:r.allocated_kv_mib,logical8192:r.logical_kv_at_8192_mib,
    weights:r.process_weights_mib,decode:r.process_decode_mib,card:r.whole_card_decode_mib})));
