const fs = require('node:fs');
const path = require('node:path');
const work = path.join(__dirname, 'verified');
const dest = process.argv[2] || path.resolve(__dirname, '../../outputs/R1-FlashInfer-RMSNorm');
fs.mkdirSync(dest, {recursive:true});
const lines = file => fs.readFileSync(path.join(work, file), 'utf8').trim().split(/\r?\n/);
const sum = v => v.reduce((a,b)=>a+b,0);
const mean = v => sum(v)/v.length;
function median(v) {
    const a = [...v].sort((x,y)=>x-y);
    return (a[(a.length-1)>>1]+a[a.length>>1])/2;
}
function csv(name, header, values) {
    fs.writeFileSync(path.join(dest,name),[header, ...values.map(r=>r.join(',')), ''].join('\n'));
}
function assert(b, msg) { if(!b) throw Error(msg); }
function extract(all,tag) {
    return all.filter(x=>x.startsWith('['+tag+'],')).map(x=>x.split(',').slice(1));
}
const log = lines('check.log');
const checks = extract(log,'check'), times = extract(log,'timing');
assert(checks.length===290 && times.length===108,'Incomplete operator check');
csv('operator-errors.csv','rows,index,weight,epsilon,alias,elements,stock_changed,stock_failed_tolerance,stock_nonfinite,stock_max_ulp,stock_max_abs,stock_sum_squared_error,aligned_changed,aligned_failed_or_nonfinite,aligned_max_ulp,aligned_max_abs,ggml_max_abs_vs_fp64,stock_max_abs_vs_fp64',checks);
csv('operator-speed.csv','rows,index,weight,round,ggml_us,stock_us,aligned_us',times);
const result = {operator:{},logits:{},decode:{},pairedDecode:{}};
for(const rows of [1,64]) {
    const t=times.filter(x=>+x[0]===rows);
    const c=checks.filter(x=>+x[0]===rows);
    const nums=(a,i)=>a.map(x=>+x[i]);
    const names=['ggml','stock','aligned'];
    const entry={
        timings:t.length, matchedInputs:c.length,
        elements:sum(nums(c,5)), stockChanged:sum(nums(c,6)), stockFailed:sum(nums(c,7)), stockNonfinite:sum(nums(c,8)),
        stockMaxUlp:Math.max(...nums(c,9)), stockMaxAbs:Math.max(...nums(c,10)),
        stockRmse:Math.sqrt(sum(nums(c,11))/sum(nums(c,5))), alignedChanged:sum(nums(c,12)),
        alignedFailedOrNonfinite:sum(nums(c,13)), alignedMaxUlp:Math.max(...nums(c,14)),
        alignedMaxAbs:Math.max(...nums(c,15)), ggmlMaxVsDouble:Math.max(...nums(c,16)), stockMaxVsDouble:Math.max(...nums(c,17)),
        medianUs:{}, cells:[]
    };
    for(let i=0;i<3;i++) entry.medianUs[names[i]]=median(nums(t,4+i));
    for(const index of [...new Set(t.map(x=>x[1]))]) {
        const cell=t.filter(x=>x[1]===index);
        entry.cells.push({index:+index,weight:cell[0][2],us:names.map((_,i)=>median(nums(cell,4+i)))});
    }
    result.operator[rows]=entry;
}
const logfile=[];
for(const n of ['repeat','stock','localorder']) {
    const q=extract(lines(n+'.stdout'),'logits')[0].map(Number);
    result.logits[n]={positions:q[0],vocab:q[1],changed:q[2],nonfinite:q[3],top1Changed:q[4],
                      maxAbs:q[5],relativeL2:q[6],maxPositionRelativeL2:q[7]};
    const byStep=lines(n+'-quality.csv').slice(1).map(s=>s.split(','));
    assert(byStep.length===97 && q[0]===97,'Incomplete quality replay');
    for(const row of byStep) logfile.push([n,...row]);
}
csv('logits-by-position.csv','variant,position,reference_top1,candidate_top1,max_abs,relative_l2',logfile);
const runs=[],byStep=[];
for(let block=0;block<6;block++) {
    for(const mode of ['A','F','M']) {
        const filename='speed-'+String(block).padStart(2,'0')+'-'+mode+'.csv';
        const data=lines(filename).slice(1).map(s=>s.split(',').map(Number));
        assert(data.length===97 && data[96][0]===96,'Incomplete performance run');
        const decode=data.filter(r=>r[0]>=17).map(r=>r[2]);
        assert(decode.length===80,'Incomplete steady-state decode');
        runs.push([block,mode,mean(decode),median(decode)]);
        for(const r of data) byStep.push([block,mode,...r]);
    }
}
csv('decode-runs.csv','block,variant,mean_ms_per_token,median_step_ms',runs);
csv('decode-steps.csv','block,variant,position,tokens,wall_ms',byStep);
for(const mode of ['A','F','M']) {
    const series=runs.filter(x=>x[1]===mode).map(x=>x[2]);
    result.decode[mode]={medianRunMs:median(series),minRunMs:Math.min(...series),maxRunMs:Math.max(...series)};
    if(mode!=='A') {
        const delta=series.map((v,i)=>v-runs.filter(x=>x[1]==='A')[i][2]);
        result.pairedDecode[mode]={medianMs:median(delta),fasterBlocks:delta.filter(v=>v<0).length,
                                    minMs:Math.min(...delta),maxMs:Math.max(...delta)};
    }
}
fs.writeFileSync(path.join(dest,'results.json'),JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(result,null,2));
