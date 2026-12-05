const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const here=__dirname, runDir=path.resolve(here,process.env.R1_CHAT_RUN_DIR||'runs/plan-a');
const dest=path.resolve(here,'../../outputs/R1-QK-RealPrompts');
const config=JSON.parse(fs.readFileSync(path.join(runDir,'config.json'),'utf8'));
const digest=v=>createHash('sha256').update(v).digest('hex');
function csv(file,rows){
    const text=rows.map(row=>row.map(v=>v==null?'':String(v).includes(',')?'"'+String(v).replaceAll('"','""')+'"':String(v)).join(',')).join('\r\n')+'\r\n';
    fs.writeFileSync(path.join(dest,file),text);
}
function summarize(v){
    const a=v.filter(x=>x!=null).sort((x,y)=>x-y),n=a.length;
    return {n,median:n?(a[(n-1)>>1]+a[n>>1])/2:null,min:n?a[0]:null,max:n?a[n-1]:null};
}
const metrics=['ttftMs','firstBodyMs','tpotMs','totalMs'];
function verify(request){
    const v=request,t=v.tokens;
    assert.equal(t.length,v.outputTokens);assert.ok(t.length>=2&&t.length<=2048);
    assert.equal(v.ttftMs,t[0].ms);assert.ok(t[0].ms>0);
    assert.ok(t[t.length-1].ms<=v.totalMs);
    assert.equal((t[t.length-1].ms-t[0].ms)/(t.length-1),v.tpotMs);
    assert.equal(digest(JSON.stringify(t.map(x=>x.id))),v.idsHash);
    const b=Buffer.from(v.bytesBase64,'base64');
    assert.equal(digest(b),v.rawHash);assert.equal(t[t.length-1].byteEnd,b.length);
    t.forEach((x,i)=>{assert.ok(Number.isInteger(x.id));if(i)assert.ok(x.ms>=t[i-1].ms&&x.byteEnd>=t[i-1].byteEnd);});
    if(v.reason==='length'){assert.equal(v.outputTokens,config.maxOutputTokens);assert.equal(v.stopId,-1);}
    else{assert.equal(v.reason,'stop');assert.ok(v.stopId>=0);}
    if(v.firstBodyMs!=null){
        assert.equal(v.firstBodyMs,t[v.firstBodyToken-1].ms);
        assert.ok(v.visibleAnswer.trim().length>0&&v.firstBodyMs>=v.ttftMs&&v.firstBodyMs<=v.totalMs);
        const text=b.toString('utf8'),close=text.indexOf('</think>');
        const s=close<0?0:close+8;
        assert.equal(v.visibleAnswer,text.slice(s).trimStart());
        const index=text.slice(s).search(/\S/u)+s;
        const firstVisible=Buffer.byteLength(text.slice(0,index+String.fromCodePoint(text.codePointAt(index)).length));
        assert.equal(t.findIndex(x=>x.byteEnd>=firstVisible)+1,v.firstBodyToken);
    }else{assert.equal(v.visibleAnswer,'');}
}
function paired(rows){
    const out={count:rows.length};
    for(const key of metrics){
        const pairs=rows.filter(p=>p.A[key]!=null&&p.B[key]!=null);
        const saved=pairs.map(p=>p.A[key]-p.B[key]),pct=pairs.map(p=>(1-p.B[key]/p.A[key])*100);
        out[key]={savedMs:summarize(saved),percent:summarize(pct),bFaster:saved.filter(x=>x>0).length};
    }
    return out;
}
function aggregate(rows){
    const data={};for(const k of [...metrics,'outputTokens','firstBodyToken'])data[k]=summarize(rows.map(x=>x[k]));
    data.tokPerSec=summarize(rows.map(x=>1000/x.tpotMs));
    data.natural=rows.filter(x=>x.reason==='stop').length;data.capped=rows.length-data.natural;
    data.bodySeen=rows.filter(x=>x.firstBodyMs!=null).length;
    return data;
}
fs.mkdirSync(dest,{recursive:true});
const requestRows=[['question','round','seed','version','prompt_tokens','output_tokens','stop_reason','first_token_ms','first_visible_body_ms','first_visible_body_token','tpot_ms','tokens_per_sec','client_total_ms','token_ids_sha256','model_text_sha256']];
const pairRows=[['question','round','seed','order','A_output_tokens','B_output_tokens','A_stop','B_stop','identical_ids','identical_bytes','A_minus_B_ttft_ms','A_minus_B_first_body_ms','A_minus_B_tpot_us','A_minus_B_total_ms','B_total_reduction_pct']];
const result={schedule:config.schedule,questions:{},allIdentical:true},samples=[];
const streamsDir=path.join(runDir,'answer-files');fs.mkdirSync(streamsDir,{recursive:true});
for(const [question,prompt] of Object.entries(config.questions)){
    const all=[];
    for(const r of config.schedule){
        const x={};
        for(const mode of ['A','B']){
            const stem='r'+String(r.round).padStart(2,'0')+'-'+mode;
            const ok=fs.readFileSync(path.join(runDir,stem+'.ok'),'utf8');
            if(mode==='B'){const m=ok.match(/^\[qk\],B,(\d+),0,(\d+),0/);assert.ok(m&&+m[1]>0&&m[1]===m[2]);}
            const row=JSON.parse(fs.readFileSync(path.join(runDir,stem+'-'+question+'.json'),'utf8'));
            assert.deepEqual([row.mode,row.round,row.seed,row.question],[mode,r.round,r.seed,question]);verify(row);
            requestRows.push([question,r.round,r.seed,mode,row.inputTokens,row.outputTokens,row.reason,row.ttftMs,row.firstBodyMs,row.firstBodyToken,row.tpotMs,1000/row.tpotMs,row.totalMs,row.idsHash,row.rawHash]);
            x[mode]=row;
        }
        const {A,B}=x,idsSame=A.idsHash===B.idsHash,bytesSame=A.rawHash===B.rawHash;
        assert.equal(A.inputTokens,B.inputTokens);
        if(idsSame)assert.deepEqual(A.tokens.map(t=>t.id),B.tokens.map(t=>t.id));
        if(bytesSame)assert.ok(Buffer.from(A.bytesBase64,'base64').equals(Buffer.from(B.bytesBase64,'base64')));
        const same=idsSame&&bytesSame&&A.reason===B.reason;
        result.allIdentical&&=same;
        pairRows.push([question,r.round,r.seed,r.modes,A.outputTokens,B.outputTokens,A.reason,B.reason,idsSame,bytesSame,
            A.ttftMs-B.ttftMs,A.firstBodyMs!=null&&B.firstBodyMs!=null?A.firstBodyMs-B.firstBodyMs:null,
            1000*(A.tpotMs-B.tpotMs),A.totalMs-B.totalMs,100*(1-B.totalMs/A.totalMs)]);
        const prefix=question+'-r'+String(r.round).padStart(2,'0')+'-seed'+r.seed;
        for(const version of (same?['A']:['A','B'])){
            const label=same?'AB':version,v=x[version];
            fs.writeFileSync(path.join(streamsDir,prefix+'-'+label+'-visible.txt'),v.visibleAnswer,'utf8');
            fs.writeFileSync(path.join(streamsDir,prefix+'-'+label+'-raw.txt'),Buffer.from(v.bytesBase64,'base64'));
            samples.push({question,prompt,round:r.round,seed:r.seed,version:label,reason:v.reason,outputTokens:v.outputTokens,
                firstBodyToken:v.firstBodyToken,tokenIdsSHA256:v.idsHash,rawTextSHA256:v.rawHash,filePrefix:prefix+'-'+label});
        }
        all.push({...x,same});
    }
    assert.equal(all.length,6);
    const inputCounts=new Set(all.map(p=>p.A.inputTokens));assert.equal(inputCounts.size,1);
    const common=all.filter(p=>p.same),natural=common.filter(p=>p.A.reason==='stop');
    result.questions[question]={prompt,inputTokens:[...inputCounts][0],identical:common.length,
        modes:{A:aggregate(all.map(p=>p.A)),B:aggregate(all.map(p=>p.B))},
        paired:paired(all),identicalPairs:paired(common),naturalPairs:paired(natural),
        naturalMedians:natural.length?{A:aggregate(natural.map(p=>p.A)),B:aggregate(natural.map(p=>p.B))}:null,
        capMedians:common.some(p=>p.A.reason==='length')?{A:aggregate(common.filter(p=>p.A.reason==='length').map(p=>p.A)),B:aggregate(common.filter(p=>p.A.reason==='length').map(p=>p.B))}:null,
        reasons:all.map(p=>({seed:p.A.seed,tokensA:p.A.outputTokens,tokensB:p.B.outputTokens,stopA:p.A.reason,stopB:p.B.reason,identical:p.same}))};
}
assert.equal(requestRows.length,25);assert.equal(pairRows.length,13);
csv('requests.csv',requestRows);csv('paired.csv',pairRows);
fs.writeFileSync(path.join(dest,'summary.json'),JSON.stringify(result,null,2)+'\n');
fs.writeFileSync(path.join(streamsDir,'index.json'),JSON.stringify(samples,null,2)+'\n');
fs.copyFileSync(path.join(runDir,'config.json'),path.join(dest,'workload.json'));
for(const [question,r] of Object.entries(result.questions)){
    console.log(question,'identical',r.identical,'natural',r.modes.A.natural,'body seen',r.modes.A.bodySeen,
        'TPOT B faster',r.paired.tpotMs.bFaster,'per token saved (us)',(1000*r.paired.tpotMs.savedMs.median).toFixed(1));
}
