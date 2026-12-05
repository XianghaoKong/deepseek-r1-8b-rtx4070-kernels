const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {DatabaseSync} = require('node:sqlite');
const output = __dirname;
const data = path.resolve(output, '../../work/r1-ffn-wide/data');
const variants = ['A','B','C'];
const orders = ['ABC','BCA','CAB'];
const layers = 36, steps = 16, vocab = 151936;
const median = values => {
    const sorted = [...values].sort((a,b) => a-b);
    return (sorted[Math.floor((sorted.length-1)/2)] + sorted[Math.floor(sorted.length/2)])/2;
};
const mean = xs => xs.reduce((a,b) => a+b,0) / xs.length;
const lines = name => fs.readFileSync(path.join(data,name),'utf8').trim().split(/\r?\n/);
const saveCsv = (name,rows) => {
    const cols = Object.keys(rows[0]);
    fs.writeFileSync(path.join(output,name),[cols.join(','),...rows.map(r=>cols.map(c=>r[c]).join(','))].join('\n')+'\n');
};

const timings = lines('speed.csv').slice(1).map(line => {
    const [r,v,j,ms] = line.split(',');
    return {round:+r, mode:v, step:+j, wall_ms:+ms};
});
assert.equal(timings.length,12*3*steps);
const speed = [];
for (let round=1;round<=12;++round) for (const mode of variants) {
    const rows = timings.filter(r=>r.round===round && r.mode===mode);
    assert.deepEqual(rows.map(r=>r.step), Array.from({length:steps},(_,i)=>i+1));
    const t = rows.map(r=>r.wall_ms);
    speed.push({round, mode, tpot_ms:median(t), sustained_tok_s:1000/mean(t)});
}
saveCsv('speed-steps.csv',timings);
saveCsv('speed-rounds.csv',speed);

const traces=[], traceRounds=[];
const regs = {};
const commonKernels = new Map();
for (const order of orders) {
    const db=new DatabaseSync(path.join(data,'trace-'+order+'.sqlite'),{readOnly:true});
    const rows=db.prepare(`select k.start,k.end,k.streamId stream,k.gridX gx,k.gridY gy,k.gridZ gz,k.blockX bx,
        k.blockY by_,k.blockZ bz,k.registersPerThread regs,k.localMemoryPerThread local,n.value name
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.demangledName where k.deviceId=0 order by k.start`).all();
    db.close();
    let stepIndex=0, group=[];
    const variantStreams=new Map();
    for (const k of rows) {
        group.push(k);
        if (k.gx!==vocab || !k.name.includes('mul_mat_vec_q<')) continue;
        const mode=order[Math.floor(stepIndex/steps)], step=stepIndex%steps+1;
        const stepStreams=new Set(group.map(x=>x.stream));
        assert.equal(stepStreams.size,1);
        if (!variantStreams.has(mode)) variantStreams.set(mode,k.stream);
        assert.equal(variantStreams.get(mode),k.stream);
        const target=group.filter(x=>x.gx===12288 && /mul_mat_vec_q<|r1_ffn_weight_read</.test(x.name));
        assert.equal(target.length,layers);
        const label=mode==='A'?'mul_mat_vec_q<(ggml_type)12, (int)1, (bool)1':
            'r1_ffn_weight_read<(bool)'+(mode==='B'?'0':'1')+'>';
        for (const x of target) {
            assert.ok(x.name.includes(label), x.name+' in '+mode);
            assert.deepEqual([x.gy,x.gz,x.bx,x.by_,x.bz],[1,1,32,4,1]);
            assert.equal(x.local,0);
            if (regs[mode]===undefined) regs[mode]=x.regs;
            assert.equal(regs[mode],x.regs);
        }
        const targetSet=new Set(target);
        const other=group.filter(x=>!targetSet.has(x)).map(x=>[x.name,x.gx,x.gy,x.gz,x.bx,x.by_,x.bz].join('|')).join('\n');
        if (!commonKernels.has(step)) commonKernels.set(step,other);
        assert.ok(other===commonKernels.get(step),'Non-FFN kernel listing changed, step '+step);
        const total=target.reduce((n,x)=>n+x.end-x.start,0)/1e6;
        traces.push({order,mode,step,calls:target.length,ffn_ms:total,all_kernels:group.length});
        stepIndex++;
        group=[];
    }
    assert.equal(group.length,0);
    assert.equal(stepIndex,3*steps);
    assert.equal(variantStreams.size,3);
    for (const mode of variants) {
        const matched=traces.filter(x=>x.order===order && x.mode===mode);
        traceRounds.push({order,mode,ffn_ms:median(matched.map(x=>x.ffn_ms))});
    }
}
saveCsv('trace-steps.csv',traces);
saveCsv('trace-rounds.csv',traceRounds);
const pair = (table, a,b,key,groups,groupKey) => {
    const changes=groups.map(g=>{
        const x=table.find(r=>r[groupKey]===g && r.mode===a)[key];
        const y=table.find(r=>r[groupKey]===g && r.mode===b)[key];
        return {ms:x-y,pct:100*(x-y)/x};
    });
    return {median_saved_ms:median(changes.map(x=>x.ms)),median_saved_percent:median(changes.map(x=>x.pct)),
        min_saved_ms:Math.min(...changes.map(x=>x.ms)),max_saved_ms:Math.max(...changes.map(x=>x.ms)),
        faster:changes.filter(x=>x.ms>0).length,rounds:groups.length};
};
const timing={}, pairings={};
for (const mode of variants) {
    const ft=median(traceRounds.filter(x=>x.mode===mode).map(x=>x.ffn_ms));
    const s=speed.filter(x=>x.mode===mode);
    timing[mode]={ffn_ms:ft, layer_us:ft*1000/layers,tpot_ms:median(s.map(x=>x.tpot_ms)),
        sustained_tok_s:median(s.map(x=>x.sustained_tok_s)),registers_per_thread:regs[mode]};
}
for (const [a,b] of [['A','B'],['B','C'],['A','C']]) pairings[a+'-'+b]={
    operator:pair(traceRounds,a,b,'ffn_ms',orders,'order'),
    model:pair(speed,a,b,'tpot_ms',Array.from({length:12},(_,i)=>i+1),'round')};

const audit=lines('audit-output.txt').filter(l=>l.startsWith('FFN_AUDIT,')).map((l,i)=>{
    const [,name,ab,bc,bad,max,sq,refSq]=l.split(',');
    assert.equal(name,'blk.'+(i%layers)+'.ffn_up.weight');
    return {step:Math.floor(i/layers)+1,layer:i%layers,elements:12288,ab_different_bits:+ab,
        bc_different_bits:+bc,nonfinite:+bad,max_abs_ab:+max,squared_error_ab:+sq,reference_squared:+refSq};
});
assert.equal(audit.length,layers*steps);
const sum = (rs,k) => rs.reduce((n,x)=>n+x[k],0);
const operatorPrecision = {elements:sum(audit,'elements'),ab_different_bits:sum(audit,'ab_different_bits'),
    bc_different_bits:sum(audit,'bc_different_bits'),nonfinite:sum(audit,'nonfinite'),
    ab_max_abs:Math.max(...audit.map(x=>x.max_abs_ab)),ab_relative_l2:Math.sqrt(sum(audit,'squared_error_ab')/sum(audit,'reference_squared'))};
assert.equal(operatorPrecision.nonfinite,0);
assert.equal(operatorPrecision.bc_different_bits,0);
saveCsv('operator-precision.csv',audit);
const buffers=Object.fromEntries(['stock',...variants].map(x=>[x,fs.readFileSync(path.join(data,x+'.f32'))]));
for (const b of Object.values(buffers)) assert.equal(b.length,(steps+1)*vocab*4);
assert.ok(buffers.A.equals(buffers.stock),'A differs from the stock DLL');
assert.ok(buffers.B.equals(buffers.C),'B and C logits differ');
assert.ok(buffers.A.subarray(0,4*vocab).equals(buffers.C.subarray(0,4*vocab)),'Prefill changed');
const floats = b=>new Float32Array(b.buffer,b.byteOffset,b.length/4);
const a=floats(buffers.A), c=floats(buffers.C);
const precision=[];
for(let j=1;j<=steps;j++){
    let xbest=0,ybest=0,max=0,squared=0,ref=0,bits=0;
    const base=j*vocab;
    for(let t=0;t<vocab;t++){
        const x=a[base+t],y=c[base+t];
        assert.ok(Number.isFinite(x)&&Number.isFinite(y));
        if(x>a[base+xbest]) xbest=t;
        if(y>c[base+ybest]) ybest=t;
        if(!Object.is(x,y)) bits++;
        const d=x-y;max=Math.max(max,Math.abs(d));squared+=d*d;ref+=x*x;
    }
    precision.push({step:j,reference_top1:xbest,candidate_top1:ybest,bit_differences:bits,max_abs:max,squared_error:squared,reference_squared:ref});
}
saveCsv('logits-precision.csv',precision);
const logits={positions:steps,values:vocab*steps,ab_top1_equal:precision.filter(x=>x.reference_top1===x.candidate_top1).length,
    ab_max_abs:Math.max(...precision.map(x=>x.max_abs)),ab_rmse:Math.sqrt(sum(precision,'squared_error')/(steps*vocab)),
    ab_relative_l2:Math.sqrt(sum(precision,'squared_error')/sum(precision,'reference_squared')),ab_different_bits:sum(precision,'bit_differences'),
    bc_bitwise_equal:true,stock_and_a_bitwise_equal:true,prefill_bitwise_equal:true};
const summary={prompt_tokens:64,fixed_decode_tokens:16,layers,decode_speed_rounds:12,systems_rounds:orders.length,
    timing,pairings,operator_precision:operatorPrecision,logits};
fs.writeFileSync(path.join(output,'results.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary,null,2));
