const assert=require('node:assert/strict'), crypto=require('node:crypto');
const fs=require('node:fs'), path=require('node:path');
const {data,output,records,saveCsv,readMeta,mean}=require('./results.cjs');
const meta=readMeta('precision-r1-f16'), count=+meta.steps, vocab=+meta.vocab;
assert.equal(count,64);
assert.equal(vocab,151936);
const rowBytes=vocab*4;
const load=name=>fs.readFileSync(path.join(data,'precision-'+name+'.f32'));
const bytesF=load('r1-f16'), bytesQ=load('r1-q8_0');
const steps=records(path.join(data,'precision-r1-f16-steps.csv'));
assert.equal(bytesF.length,(count+1)*rowBytes);
assert.equal(bytesQ.length,bytesF.length);
for (const f of ['r2-f16','r1-q8_0','r2-q8_0']) {
    assert.deepEqual(records(path.join(data,'precision-'+f+'-steps.csv')).map(r=>[r.input_token,r.next_token]),
        steps.map(r=>[r.input_token,r.next_token]));
}
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const controls=[];
for (const [name,a,b] of [
    ['f16_repeat',bytesF,load('r2-f16')],['q8_0_repeat',bytesQ,load('r2-q8_0')]]) {
    controls.push({name,bytes:a.length,bitwise_equal:a.equals(b),first_sha256:hash(a),second_sha256:hash(b)});
}
const previousDigest='123c69d07202b7f9bd558f2ac457e6bd8030b5aea63545ab25199238a099d7bc';
const previous=path.resolve(__dirname,'../r1-attn-splits/data/precision-17.f32');
if (fs.existsSync(previous)) assert.equal(hash(fs.readFileSync(previous)),previousDigest);
const current=hash(bytesF);
controls.push({name:'f16_previous_17',bytes:bytesF.length,bitwise_equal:current===previousDigest,first_sha256:current,second_sha256:previousDigest});
function topFive(row) {
    const best=[];
    for (let i=0;i<row.length;i++) {
        const value=row[i];
        if (!Number.isFinite(value)) throw Error('Nonfinite logit at '+i);
        if (best.length===5 && value<=row[best[4]]) continue;
        let p=best.length;
        while (p>0 && row[best[p-1]]<value) p--;
        best.splice(p,0,i);
        if (best.length>5) best.pop();
    }
    return best;
}
const errors=new Float32Array(vocab*count), rows=[];
let sumAbs=0,sumSquared=0,refSquared=0;
for (let step=0;step<=count;step++) {
    const a=new Float32Array(bytesF.buffer,bytesF.byteOffset+step*rowBytes,vocab);
    const b=new Float32Array(bytesQ.buffer,bytesQ.byteOffset+step*rowBytes,vocab);
    const ar=topFive(a),br=topFive(b),amax=a[ar[0]],bmax=b[br[0]];
    let za=0,zb=0,weighted=0,abs=0,squared=0,norm=0,max=0,maxId=0,changes=0;
    for (let j=0;j<vocab;j++) {
        const d=a[j]-b[j], e=Math.abs(d), w=Math.exp(a[j]-amax);
        za+=w;
        zb+=Math.exp(b[j]-bmax);
        weighted+=w*d;
        abs+=e;
        squared+=d*d;
        norm+=a[j]*a[j];
        changes+=Number(d!==0);
        if (e>max) {max=e;maxId=j;}
        if (step>0) errors[(step-1)*vocab+j]=e;
    }
    const logZa=amax+Math.log(za),logZb=bmax+Math.log(zb);
    const target=+(step===0?steps[0].input_token:steps[step-1].next_token);
    rows.push({stage:step===0?'prefill':'decode',step,target,f16_top1:ar[0],q8_top1:br[0],top1_match:ar[0]===br[0],
        top5_overlap:ar.filter(x=>br.includes(x)).length,f16_top1_margin:a[ar[0]]-a[ar[1]],q8_top1_margin:b[br[0]]-b[br[1]],
        f16_gap_to_q8_top1:a[ar[0]]-a[br[0]],different_values:changes,mae:abs/vocab,rmse:Math.sqrt(squared/vocab),
        max_abs:max,max_abs_token:maxId,kl_f16_to_q8:Math.max(0,weighted/za+(logZb-logZa)),
        f16_next_nll:logZa-a[target],q8_next_nll:logZb-b[target]});
    if (step>0) {sumAbs+=abs;sumSquared+=squared;refSquared+=norm;}
}
const decoded=rows.slice(1), n=count*vocab;
errors.sort();
const largest=decoded.reduce((a,b)=>a.max_abs>b.max_abs?a:b);
const fNll=mean(decoded.map(r=>r.f16_next_nll)),qNll=mean(decoded.map(r=>r.q8_next_nll));
const summary={steps:count,vocab,decode_logits:n,top1_matches:decoded.filter(r=>r.top1_match).length,
    mismatching_steps:decoded.filter(r=>!r.top1_match).map(r=>r.step),
    mean_top5_overlap:mean(decoded.map(r=>r.top5_overlap)),mae:sumAbs/n,rmse:Math.sqrt(sumSquared/n),
    relative_l2:Math.sqrt(sumSquared/refSquared),p99_abs:errors[Math.ceil(.99*n)-1],max_abs:largest.max_abs,
    max_abs_step:largest.step,max_abs_token:largest.max_abs_token,mean_kl:mean(decoded.map(r=>r.kl_f16_to_q8)),
    mean_target_nll_f16:fNll,mean_target_nll_q8:qNll,mean_target_nll_delta:qNll-fNll};
saveCsv('precision-steps.csv',rows);
saveCsv('precision-summary.csv',[{...summary,mismatching_steps:summary.mismatching_steps.join('|')}]);
saveCsv('repeat-checks.csv',controls);
fs.writeFileSync(path.join(output,'precision.json'),JSON.stringify({summary,prefill:rows[0],controls},null,2)+'\n');
console.log(JSON.stringify({summary,prefill:rows[0],controls:controls.map(x=>[x.name,x.bitwise_equal])}));
