const fs=require('node:fs'),path=require('node:path');
const root=__dirname;
const dest=process.argv[2] || path.resolve(root,'../../outputs/R1-FlashInfer-Residual');
fs.mkdirSync(dest,{recursive:true});
const lines=f=>fs.readFileSync(path.join(root,f),'utf8').trim().split(/\r?\n/);
const tab=(f,tag)=>lines(f).filter(l=>l.startsWith('['+tag+'],')).map(l=>l.split(',').slice(1));
const csv=(name,header,body)=>fs.writeFileSync(path.join(dest,name),[header,...body.map(r=>r.join(',')),''].join('\n'));
const median=v=>{const s=v.slice().sort((a,b)=>a-b);return (s[s.length>>1]+s[(s.length-1)>>1])/2;};
const sum=v=>v.reduce((a,b)=>a+b,0);
function check(b,msg){if(!b)throw Error(msg);}
const stats=v=>({median:median(v),min:Math.min(...v),max:Math.max(...v)});
const result={model:'DeepSeek-R1-0528-Qwen3-8B',fileType:'Q4_K_M',gpu:'RTX 4070',endToEnd:{},isolated:{},correctness:{},dispatch:{}};
const rounds=[],raw=[],tactics={full:'compare_decode_fusion_placements',natural:'keep_existing_projection_fusion'};
for(const [dir,variants] of [['full','AFM'],['natural','ANH']]){
    const policy=tactics[dir];
    const lat={};
    const out=result.endToEnd[dir]={};
    for(const mode of variants){
        lat[mode]={decode:[],prefill:[]};
        for(let round=0;round<6;round++){
            const name=dir+'/speed-0'+round+'-'+mode;
            for(const stage of ['decode','prefill']){
                const data=lines(name+(stage==='decode'?'.csv':'-prefill.csv')).slice(1).map(x=>x.split(',').map(Number));
                check(data.length===(stage==='decode'?97:13),'Unexpected sample count: '+name);
                const kept=data.filter(([i,rows])=>stage==='decode'?i>=17 && rows===1:i>=2 && rows===64);
                check(kept.length===(stage==='decode'?80:11) && kept.every(x=>Number.isFinite(x[2]) && x[2]>0),'Invalid timings: '+name);
                const med=median(kept.map(row=>row[2]));
                rounds.push([policy,mode,round,stage,kept.length,med]);
                lat[mode][stage].push(med);
                kept.forEach(([pos,rows,ms])=>raw.push([policy,mode,round,stage,pos,rows,ms]));
            }
        }
        out[mode]={};
        for(const stage of ['decode','prefill']){
            const m=lat[mode][stage], a=lat.A[stage];
            const delta=m.map((x,j)=>100*(x/a[j]-1));
            out[mode][stage]={ms:stats(m),tokPerSec:(stage==='decode'?1000:64000)/median(m),
                pairedLatencyChangePercent:stats(delta),fasterRounds:delta.filter(x=>x<0).length,pairedChanges:delta};
        }
    }
}
csv('model-speed.csv','comparison,variant,round,stage,kept_samples,median_ms',rounds);
csv('model-speed-raw.csv','comparison,variant,round,stage,position_or_repeat,tokens,wall_ms',raw);
const micro=tab('full/check.log','op_speed');
check(micro.length===2*4*18,'Missing operator timings: '+micro.length);
csv('operator-speed.csv','rows,residual_node,official_d2d_copies,round,separate_ggml_us,official_flashinfer_us,matched_flashinfer_us',micro);
for(const rows of [1,64]){
    const s=result.isolated[rows]={};
    const data=micro.filter(r=>+r[0]===rows);
    for(const [key,subset] of [['all',data],['noCopy',data.filter(r=>+r[2]===0)],['oneCopy',data.filter(r=>+r[2]===1)]]){
        if(!subset.length) continue;
        const group=s[key]={samples:subset.length,nodes:[...new Set(subset.map(r=>r[1]))]};
        for(const [j,name] of ['A','F','M'].entries()) group[name]=stats(subset.map(r=>+r[4+j]));
    }
}
const errors=tab('full/check.log','op_check');
check(errors.length>250 && errors.length%4===0,'Missing correctness samples');
csv('operator-precision.csv','rows,call,residual_node,variant,output,elements,changed,outside_tolerance,nonfinite,max_ulp,max_abs',errors);
for(const mode of ['F','M']){
    const out=result.correctness[mode]={};
    for(const output of ['norm','residual']){
        const samples=errors.filter(r=>r[3]===mode && r[4]===output);
        out[output]={calls:samples.length,elements:sum(samples.map(r=>+r[5])),changed:sum(samples.map(r=>+r[6])),
            outsideTolerance:sum(samples.map(r=>+r[7])),nonfinite:sum(samples.map(r=>+r[8])),
            maxULP:Math.max(...samples.map(r=>+r[9])),maxAbs:Math.max(...samples.map(r=>+r[10]))};
    }
}
const qualities=[];
for(const [name,mode] of [['repeat','A'],['stock','F'],['localorder','M'],['naturalStock','N'],['naturalMatched','H']]){
    const rows=tab('full/'+name+'.stdout','logits');
    check(rows.length===1,'Missing logits: '+mode);
    const [positions,vocab,changed,nonfinite,topMismatch,maxAbs,relativeL2,maxRowRelativeL2]=rows[0].map(Number);
    check(positions===97 && vocab===151936,'Unexpected model output size');
    result.correctness[mode]??={};
    result.correctness[mode].model={positions,vocab,changed,nonfinite,topMismatch,maxAbs,relativeL2,maxRowRelativeL2};
    qualities.push([mode,...rows[0]]);
}
csv('model-precision.csv','variant,positions,vocab,changed_logits,nonfinite,top1_mismatches,max_abs,relative_l2,max_position_relative_l2',qualities);
for(const mode of ['F','M','N','H']){
    const d=tab('full/count-'+mode+'.log','dispatch');
    check(d.length===2 && d.every(r=>r[0]===mode),'Missing graph-disabled counters '+mode);
    result.dispatch[mode]=d.map(r=>{const [rows,sites,splitProjections,copies,oneCopy,twoCopies]=r.slice(1).map(Number);
        return {rows,sites,splitProjections,copies,oneCopy,twoCopies};});
}
fs.writeFileSync(path.join(dest,'summary.json'),JSON.stringify(result,null,2)+'\n');
console.log(dest);
