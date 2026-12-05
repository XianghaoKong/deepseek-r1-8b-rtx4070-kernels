const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {DatabaseSync}=require('node:sqlite');
const work=path.join(__dirname,'data'), dest=path.resolve(__dirname,'../../outputs/R1-Long-Context-Attention');
fs.mkdirSync(dest,{recursive:true});
const lengths=[512,2048,4096,8192],sum=x=>x.reduce((a,b)=>a+b,0);
function stats(vals){
    const x=vals.slice().sort((a,b)=>a-b),n=x.length;assert.ok(n>0);
    return {n,median:(x[(n-1)>>1]+x[n>>1])/2,min:x[0],max:x[n-1],mean:sum(x)/n};
}
function load(name){
    const [h,...lines]=fs.readFileSync(path.join(work,name),'utf8').trim().split(/\r?\n/);
    const fields=h.split(',');
    return lines.map(line=>Object.fromEntries(line.split(',').map((c,i)=>[fields[i],c])));
}
function csv(file,header,rows){
    fs.writeFileSync(path.join(dest,file),[header,...rows.map(r=>r.map(v=>{
        const s=String(v);return /[,\n"]/.test(s)?'"'+s.replaceAll('"','""')+'"':s;
    }).join(',')),''].join('\r\n'));
}
const steps=load('speed-steps.csv').filter(r=>+r.round>=0),pre=load('speed-prefill.csv').filter(r=>+r.round>=0);
const shapes=load('shape-shape.csv');
const tokenIds=steps.filter(r=>+r.prefix===512&&+r.round===0).map(r=>+r.token_id);
assert.equal(steps.length,8*64*4);assert.equal(shapes.length,4*36);assert.equal(pre.length,8*4);assert.equal(tokenIds.length,64);
const roundRows=[],profileRows=[],speed={},systems={},geom={},shapeSamples={};
for(const l of lengths){
    const times=[],timeNoFirst=[],pf=[];
    for(let r=0;r<8;r++){
        const rows=steps.filter(s=>+s.round===r&&+s.prefix===l);
        assert.deepEqual(rows.map(s=>+s.token_id),tokenIds);
        rows.forEach((s,i)=>{assert.equal(+s.step,i+1);assert.equal(+s.previous_kv,l+i);assert.equal(+s.visible_kv,l+i+1);assert.ok(+s.wall_ms>0);});
        const t=stats(rows.map(s=>+s.wall_ms)),steady=stats(rows.slice(4).map(s=>+s.wall_ms));
        const prec=pre.find(p=>+p.round===r&&+p.prefix===l);assert.ok(prec);
        times.push(t.median);timeNoFirst.push(steady.median);pf.push(+prec.prefill_ms);
        roundRows.push([l,r,t.median,t.mean,steady.median,prec.prefill_ms]);
    }
    speed[l]={tokenMs:stats(times),afterFourMs:stats(timeNoFirst),prefillMs:stats(pf),tokPerSec:1000/stats(times).median};
    const sh=shapes.filter(s=>+s.prefix===l);
    assert.equal(sh.length,36);assert.equal(new Set(sh.map(s=>s.op_name)).size,36);
    sh.forEach(s=>{
        assert.deepEqual([+s.step,+s.query_rows,+s.query_heads,+s.kv_heads,+s.k_dim,+s.v_dim,s.k_type,s.v_type],[32,1,32,8,128,128,'f16','f16']);
        assert.equal(+s.kv_tensor_rows,Math.ceil((l+32)/256)*256);
    });
    shapeSamples[l]={visibleAtCapture:l+32,kvTensorRows:+sh[0].kv_tensor_rows,layers:sh.map(s=>s.op_name)};
    const db=new DatabaseSync(path.join(work,'trace-'+l+'.sqlite'),{readOnly:true});
    const kernels=db.prepare('select k.start,k.end,k.streamId stream,k.gridX gx,k.gridY gy,k.gridZ gz,k.blockX bx,k.blockY by,k.blockZ bz,s.value name from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where k.deviceId=0 order by k.start').all();
    db.close();
    const traceSteps=load('trace-'+l+'-steps.csv');assert.deepEqual(traceSteps.map(s=>+s.token_id),tokenIds);
    const grouped=[];let current=[];
    for(const k of kernels){
        current.push(k);
        if(k.gx===151936 && k.name.includes('mul_mat_vec_q<')){grouped.push(current);current=[];}
    }
    assert.equal(grouped.length,64);assert.equal(current.length,0);
    const timesByGroup={mainUs:[],mergeUs:[],extraUs:[],attnMs:[],otherMs:[],allMs:[],spanMs:[],gpuSharePct:[]};
    const dims=new Set(),mergeDims=new Set(),streams=new Set(),counts=new Set();
    grouped.forEach((list,index)=>{
        let main=0,merge=0,extra=0,all=0,totalNa=0,countMain=0,countMerge=0;
        const paired=[];
        for(const k of list){
            const ns=k.end-k.start;all+=ns;streams.add(k.stream);
            if(/\bflash_attn_ext_(?:vec|tile|mma)/.test(k.name)){
                countMain++;main+=ns;paired.push('main');
                dims.add([k.name.split('>(')[0]+'>',k.gx,k.gy,k.gz,k.bx,k.by,k.bz].join('|'));
            }else if(/\bflash_attn_(?:combine_results|stream_k_fixup)/.test(k.name)){
                countMerge++;merge+=ns;paired.push('merge');
                mergeDims.add([k.name.split('>(')[0]+'>',k.gx,k.gy,k.gz,k.bx,k.by,k.bz].join('|'));
            }else if(k.name.includes('flash_attn')){extra+=ns;totalNa++;}
        }
        assert.equal(countMain,36);assert.equal(countMerge,36);assert.equal(totalNa,0);
        assert.ok(paired.every((k,j)=>k===(j%2?'merge':'main')));
        const att=main+merge+extra,span=list.at(-1).end-list[0].start;
        const row=[main/1e3,merge/1e3,extra/1e3,att/1e6,(all-att)/1e6,all/1e6,span/1e6,100*att/all];
        Object.keys(timesByGroup).forEach((key,j)=>timesByGroup[key].push(row[j]));
        profileRows.push([l,index+1,l+index+1,list.length,countMain,countMerge,totalNa,...row]);
        counts.add(list.length);
    });
    assert.equal(dims.size,1);assert.equal(mergeDims.size,1);assert.equal(streams.size,1);
    systems[l]=Object.fromEntries(Object.entries(timesByGroup).map(([k,v])=>[k,stats(v)]));
    geom[l]={main:[...dims][0],merge:[...mergeDims][0],kernelCounts:[...counts],streams:[...streams]};
    systems[l].attnToWallPct=100*systems[l].attnMs.median/speed[l].tokenMs.median;
    systems[l].attnCutRequiredForFivePctWall=5*speed[l].tokenMs.median/systems[l].attnMs.median;
}
const modelIncrease=speed[8192].tokenMs.median-speed[512].tokenMs.median;
const gpuIncrease=systems[8192].allMs.median-systems[512].allMs.median;
const attnIncrease=systems[8192].attnMs.median-systems[512].attnMs.median;
const control=fs.readFileSync(path.join(work,'speed-control.txt'),'utf8').trim();
const textFile=path.resolve(__dirname,'../r1-fusion-b12734/llama.cpp/tools/server/README.md');
const out={lengths,rounds:8,positions:64,nCtx:9216,corpus:'llama.cpp/tools/server/README.md',
    llamaRevision:'52f6e0247a5a7b0aecaa8e70ac128f6942899c4c',corpusSHA256:crypto.createHash('sha256').update(fs.readFileSync(textFile)).digest('hex'),
    control,tokenIds,speed,systems,geom,shapeSamples,
    delta512to8192:{modelIncrease,gpuIncrease,attnIncrease,traceDeltaRatio:attnIncrease/gpuIncrease,acrossRunsRatio:attnIncrease/modelIncrease}};
fs.writeFileSync(path.join(dest,'baseline.json'),JSON.stringify(out,null,2)+'\n');
csv('timing-rounds.csv','prefix,round,median_ms_per_token,mean_ms_per_token,median_excluding_first_four_ms,prefill_ms',roundRows);
csv('systems-per-token.csv','prefix,step,visible_kv,all_kernels,main_kernels,merge_kernels,other_attention_kernels,main_us,merge_us,other_attention_us,attention_ms,other_kernel_ms,all_kernel_ms,gpu_span_ms,attention_gpu_pct',profileRows);
for(const f of ['speed-steps.csv','shape-shape.csv'])fs.copyFileSync(path.join(work,f),path.join(dest,f));
for(const l of lengths)console.log(l,'token_ms',speed[l].tokenMs.median.toFixed(4),'attention_ms',systems[l].attnMs.median.toFixed(4),'gpu_share',systems[l].gpuSharePct.median.toFixed(2),'main/merge_us',systems[l].mainUs.median.toFixed(1),systems[l].mergeUs.median.toFixed(1),'shape',geom[l].main.substring(0,92));
