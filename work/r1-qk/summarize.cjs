const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {DatabaseSync}=require('node:sqlite');
const dir=path.join(__dirname,'data');
const dest=path.resolve(__dirname,'../../outputs/R1-QK-Quantization');
fs.mkdirSync(dest,{recursive:true});
const contents=file=>fs.readFileSync(path.join(dir,file),'utf8');
const lines=file=>contents(file).trim().split(/\r?\n/);
const median=a=>{const s=a.slice().sort((x,y)=>x-y);return(s[(s.length-1)>>1]+s[s.length>>1])/2;};
const overview=a=>({median:median(a),min:Math.min(...a),max:Math.max(...a)});
const csv=(file,header,rows)=>fs.writeFileSync(path.join(dest,file),[header,...rows.map(v=>v.join(',')),''].join('\n'));
function getTrace(mode){
    const db=new DatabaseSync(path.join(dir,'trace-'+mode+'.sqlite'),{readOnly:true});
    const heads=db.prepare("select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where k.gridX=151936 and s.value like '%mul_mat_vec_q<%' order by k.start").all();
    assert.equal(heads.length,9,'Expected one prefill head and eight decode heads');
    const work=db.prepare('select s.value name,k.gridX gx,k.gridY gy,k.end-k.start ns from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where k.start>=? and k.start<=? order by k.start');
    const result=[];
    const isQuant=x=>/\bquantize_q8_1(?:<|\()/.test(x.name);
    for(let p=1;p<heads.length;p++){
        const kernels=work.all(heads[p-1].end,heads[p].start);
        assert.ok(kernels[kernels.length-1].gx===151936);
        const quants=kernels.filter(isQuant);
        let keys=0,keyQuants=0;
        const rest=new Map();
        kernels.forEach((k,i)=>{
            if(!isQuant(k)){
                const spec=k.name+'|'+k.gx+'|'+k.gy;rest.set(spec,(rest.get(spec)||0)+1);
            }
            if(k.name.includes('mul_mat_vec_q<') && k.gx===1024 && k.gy===1){
                keys++;if(i&&isQuant(kernels[i-1]))keyQuants++;
            }
        });
        assert.equal(keys,36);
        assert.equal(keyQuants,mode==='A'?36:0);
        result.push({mode,position:p,kernels:kernels.length,quantize:quants.length,keyMatvec:keys,
            keyQuantize:keyQuants,quantizeUs:quants.reduce((n,r)=>n+r.ns,0)/1000,others:[...rest].sort()});
    }
    db.close();return result;
}
const aTrace=getTrace('A'),bTrace=getTrace('B'),traces=[...aTrace,...bTrace];
for(let j=0;j<8;j++){
    assert.deepEqual(aTrace[j].others,bTrace[j].others);
    assert.equal(aTrace[j].kernels-bTrace[j].kernels,36);assert.equal(aTrace[j].quantize-bTrace[j].quantize,36);
}
csv('graph-kernels.csv','variant,decode_position,all_kernels,quantize_q8_1,K_projection_matvec,quantize_immediately_before_K,total_quantize_gpu_us',
    traces.map(r=>[r.mode,r.position,r.kernels,r.quantize,r.keyMatvec,r.keyQuantize,r.quantizeUs]));
const perRound=[],raw=[],series={A:[],P:[],B:[]},quality={};
for(let r=0;r<12;r++){
    const time={};
    for(const mode of ['A','P','B']){
        const name='speed-'+String(r).padStart(2,'0')+'-'+mode;
        const rows=lines(name+'.csv').slice(1).map(l=>l.split(',').map(Number));
        assert.equal(rows.length,97);
        const measured=rows.filter(row=>row[0]>=17&&row[1]===1);assert.equal(measured.length,80);
        assert.ok(measured.every(x=>Number.isFinite(x[2])&&x[2]>0));
        time[mode]=median(measured.map(row=>row[2]));
        series[mode].push(time[mode]);measured.forEach(row=>raw.push([r,mode,...row]));
    }
    perRound.push([r,time.A,time.P,time.B,(time.A-time.B)*1000,100*(1-time.B/time.A),(time.P-time.B)*1000]);
}
csv('decode-speed.csv','round,native_A_ms,repeated_in_same_buffer_P_ms,shared_B_ms,A_minus_B_us,latency_reduction_vs_A_pct,P_minus_B_us',perRound);
csv('decode-speed-raw.csv','round,variant,decode_position,token_count,ms',raw);
for(const [mode,name] of Object.entries({A:'repeat',P:'placement',B:'shared'})){
    const line=lines(name+'.stdout').find(l=>l.startsWith('[logits],'));
    assert.ok(line);
    const [positions,vocab,floatDifferences,nonfinite,top1Mismatches,maxAbs,relL2]=line.split(',').slice(1).map(Number);
    assert.deepEqual([positions,vocab],[97,151936]);
    quality[mode]={positions,vocab,floatDifferences,nonfinite,top1Mismatches,maxAbs,relL2};
}
const audit=JSON.parse(contents('audit.json'));
const results={gpu:'GeForce RTX 4070',model:'DeepSeek-R1-0528-Qwen3-8B Q4_K_M',audit,quality,decode:{},paired:{},
    trace:{positions:8,A:{all:aTrace[0].kernels,quantize:aTrace[0].quantize},B:{all:bTrace[0].kernels,quantize:bTrace[0].quantize}}};
for(const [mode,vals] of Object.entries(series)) results.decode[mode]={ms:overview(vals),tokensPerSecond:1000/median(vals)};
for(const [s,t] of [['A','B'],['A','P'],['P','B']]){
    const us=series[s].map((x,i)=>(x-series[t][i])*1000);
    const pct=series[s].map((x,i)=>100*(1-series[t][i]/x));
    results.paired[s+'to'+t]={savedUs:overview(us),latencyReductionPercent:overview(pct),fasterRounds:us.filter(x=>x>0).length,rounds:us.length};
}
for(const file of ['auditA-pairs.csv','gate-sass.txt','gate-ncu.csv'])fs.copyFileSync(path.join(dir,file),path.join(dest,file));
fs.writeFileSync(path.join(dest,'summary.json'),JSON.stringify(results,null,2)+'\n');
console.log(JSON.stringify({decode:results.decode,paired:results.paired,trace:results.trace,quality:results.quality}));
