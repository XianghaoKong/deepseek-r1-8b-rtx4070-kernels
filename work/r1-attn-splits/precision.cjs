const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {data,output,mean,steps,saveCsv} = require('./results.cjs');
const reference = fs.readFileSync(path.join(data,'precision-17.f32'));
const input = steps('precision-17');
const header = fs.readFileSync(path.join(data,'precision-17-meta.txt'),'utf8');
const vocab = Number(header.match(/^vocab=(\d+)/m)[1]);
const rowBytes = vocab*4;
const count = input.length;
assert.equal(count,64);
assert.equal(reference.length,(count+1)*rowBytes);

function values(buffer, position) {
    return new Float32Array(buffer.buffer,buffer.byteOffset+position*rowBytes,vocab);
}
function top5(row) {
    const best = [];
    for (let i=0;i<row.length;i++) {
        const v = row[i];
        if (!Number.isFinite(v)) throw Error('Non-finite logit at vocabulary ID '+i);
        if (best.length === 5 && v <= row[best[4]]) continue;
        let j=best.length;
        while (j>0 && row[best[j-1]]<v) j--;
        best.splice(j,0,i);
        if (best.length>5) best.pop();
    }
    return best;
}
function partition(row,maximum) {
    let total=0;
    for (const v of row) total+=Math.exp(v-maximum);
    return maximum+Math.log(total);
}
const prepared=input.map((_,i) => {
    const row=values(reference,i+1), top=top5(row);
    const logZ=partition(row,row[top[0]]);
    return {row,top,logZ,prob:Float64Array.from(row,x=>Math.exp(x-logZ))};
});
const allRows=[], summaries=[];
for (const label of ['stock','17-repeat','8','34']) {
    const id='precision-'+label;
    const candidate=fs.readFileSync(path.join(data,id+'.f32'));
    assert.equal(candidate.length,reference.length);
    assert.deepEqual(steps(id).map(r=>[r.step,r.input_token,r.next_token]), input.map(r=>[r.step,r.input_token,r.next_token]));
    const prefillEqual=candidate.subarray(0,rowBytes).equals(reference.subarray(0,rowBytes));
    let prefillMax=0;
    const preA=values(reference,0),preB=values(candidate,0);
    for (let i=0;i<vocab;i++) prefillMax=Math.max(prefillMax,Math.abs(preA[i]-preB[i]));
    const rows=[], errors=new Float32Array(vocab*count);
    let absTotal=0, squaredTotal=0, refSquared=0, different=0, maxAbs=0, maxStep=0, maxId=0;
    for (let p=0;p<count;p++) {
        const {row,top,logZ,prob}=prepared[p], alt=values(candidate,p+1), ranked=top5(alt);
        const otherZ=partition(alt,alt[ranked[0]]);
        let abs=0,sq=0,weighted=0,largest=0,largestId=0,changes=0;
        for (let j=0;j<vocab;j++) {
            const delta=row[j]-alt[j], e=Math.abs(delta);
            errors[p*vocab+j]=e;
            abs+=e;
            sq+=delta*delta;
            weighted+=prob[j]*delta;
            refSquared+=row[j]*row[j];
            if (delta!==0) changes++;
            if (e>largest) { largest=e; largestId=j; }
        }
        absTotal+=abs;
        squaredTotal+=sq;
        different+=changes;
        if (largest>maxAbs) { maxAbs=largest; maxStep=p+1; maxId=largestId; }
        const target=input[p].next_token;
        const rowStart=(p+1)*rowBytes;
        const rowEnd=rowStart+rowBytes;
        const sample={
            candidate:label,step:p+1,input_token:input[p].input_token,target_next_token:target,
            bitwise_equal:candidate.subarray(rowStart,rowEnd).equals(reference.subarray(rowStart,rowEnd)),
            different_values:changes, reference_top1:top[0], candidate_top1:ranked[0],
            top1_match:top[0]===ranked[0], top5_overlap:top.filter(x=>ranked.includes(x)).length,
            reference_top1_margin:row[top[0]]-row[top[1]], candidate_top1_margin:alt[ranked[0]]-alt[ranked[1]],
            reference_gap_to_candidate_top1:row[top[0]]-row[ranked[0]],
            mae:abs/vocab, rmse:Math.sqrt(sq/vocab), max_abs:largest, max_abs_token:largestId,
            kl_reference_to_candidate:Math.max(0,weighted+(otherZ-logZ)),
            next_nll_reference:logZ-row[target], next_nll_candidate:otherZ-alt[target],
            next_nll_delta:(otherZ-alt[target])-(logZ-row[target]),
        };
        rows.push(sample);
        allRows.push(sample);
    }
    if (different) errors.sort();
    summaries.push({
        candidate:label,reference:'17',steps:count,vocab,decode_logits:vocab*count,
        prefill_bitwise_equal:prefillEqual,prefill_max_abs:prefillMax,
        decode_bitwise_equal_steps:rows.filter(x=>x.bitwise_equal).length,different_values:different,
        top1_matches:rows.filter(x=>x.top1_match).length,
        top5_mean_overlap:mean(rows.map(x=>x.top5_overlap)),
        mae:absTotal/errors.length,rmse:Math.sqrt(squaredTotal/errors.length),
        relative_l2:Math.sqrt(squaredTotal/refSquared),p99_abs:errors[Math.ceil(.99*errors.length)-1],
        max_abs:maxAbs,max_abs_step:maxStep,max_abs_token:maxId,
        mean_kl:mean(rows.map(x=>x.kl_reference_to_candidate)),max_kl:Math.max(...rows.map(x=>x.kl_reference_to_candidate)),
        mean_target_nll_reference:mean(rows.map(x=>x.next_nll_reference)),
        mean_target_nll_candidate:mean(rows.map(x=>x.next_nll_candidate)),
        mean_target_nll_delta:mean(rows.map(x=>x.next_nll_delta)),
        mismatching_steps:rows.filter(x=>!x.top1_match).map(x=>x.step).join('|'),
    });
}
saveCsv('precision-steps.csv',allRows);
saveCsv('precision-summary.csv',summaries);
fs.writeFileSync(path.join(output,'precision.json'),JSON.stringify(summaries,null,2)+'\n');
console.table(summaries.map(x=>({comparison:x.candidate,prefill:x.prefill_bitwise_equal,identical_steps:x.decode_bitwise_equal_steps,
    top1:x.top1_matches,mae:x.mae,rmse:x.rmse,p99:x.p99_abs,max:x.max_abs,mean_kl:x.mean_kl,flips:x.mismatching_steps})));
