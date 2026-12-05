const fs=require('node:fs'), path=require('node:path'), http=require('node:http');
const {spawn}=require('node:child_process'),{once}=require('node:events');
const {randomBytes,createHash}=require('node:crypto'),{performance}=require('node:perf_hooks');
const assert=require('node:assert/strict');
const here=__dirname, out=path.resolve(here,process.env.R1_CHAT_RUN_DIR||'runs/plan-a');
const questions={
    block:'block(32, 4, 1)是什么意思',
    nsight:'那接下来怎么用 Nsight Compute 单独抓耗时最高的那个 mul_mat_vec_q，看它是受显存带宽限制还是算力限制？给我一步步操作和 PowerShell 命令。'
};
const seeds=[42,137,271,509,1009,2026];
const schedule=seeds.map((seed,i)=>({round:i+1,seed,modes:i%2?'BA':'AB',questions:
    [0,3,4].includes(i)?['block','nsight']:['nsight','block']}));
const models=process.env.OLLAMA_MODELS || path.join(process.env.USERPROFILE,'.ollama','models');
const manifest=JSON.parse(fs.readFileSync(path.join(models,'manifests/registry.ollama.ai/library/deepseek-r1/8b'),'utf8'));
const layer=t=>manifest.layers.find(l=>l.mediaType==='application/vnd.ollama.image.'+t).digest.slice(7);
const blob=t=>path.join(models,'blobs','sha256-'+layer(t));
const digest=buf=>createHash('sha256').update(buf).digest('hex');
assert.equal(layer('model'),'e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d');
assert.equal(digest(fs.readFileSync(blob('template'))),'c5ad996bda6eed4df6e3b605a9869647624851ac248209d22fd5e2c0cc1121d3');
const opt=JSON.parse(fs.readFileSync(blob('params'),'utf8'));
assert.equal(opt.temperature,0.6);assert.equal(opt.top_p,0.95);
const config={questions,schedule,maxOutputTokens:2048,temperature:0.6,topP:0.95,topK:40,nCtx:4096,
    modelDigest:layer('model'),templateDigest:layer('template'),stop:opt.stop,
    qkDllDigest:digest(fs.readFileSync(path.join(here,'bin','ggml-cuda.dll'))),
    serverDigest:digest(fs.readFileSync(path.join(here,'bin','chat.exe')))};
fs.mkdirSync(out,{recursive:true});
const cfgFile=path.join(out,'config.json');
if(fs.existsSync(cfgFile))assert.deepEqual(JSON.parse(fs.readFileSync(cfgFile)),config);
else fs.writeFileSync(cfgFile,JSON.stringify(config,null,2)+'\n');
function save(file,value){
    fs.writeFileSync(file+'.part',JSON.stringify(value)+'\n');
    fs.renameSync(file+'.part',file);
}
function outputPart(text,reason){
    const close=text.indexOf('</think>'),hasOpen=/^\s*<think>/.test(text);
    if(close<0 && (hasOpen || reason==='length')) return {kind:hasOpen?'thinking-only':'unmarked-cutoff',body:'',firstByte:null};
    const start=close<0?0:close+'</think>'.length;
    const body=text.slice(start), index=body.search(/\S/u);
    if(index<0)return {kind:'empty',body:'',firstByte:null};
    const first=String.fromCodePoint(body.codePointAt(index));
    return {kind:close<0?'direct':'after-think',body:body.trimStart(),
        firstByte:Buffer.byteLength(text.slice(0,start+index+first.length))};
}
async function start(mode,stem){
    const directory=path.join(here,'bin'),key=randomBytes(24).toString('hex');
    const errfile=path.join(out,stem+'.log'),fd=fs.openSync(errfile,'w');
const cuda = process.env.CUDA_PATH;
    const env={...process.env,R1_QK_MODE:mode};
    const envPath=Object.keys(env).find(k=>k.toLowerCase()==='path')||'Path';
    env[envPath]=[directory,cuda+'\\bin',cuda+'\\bin\\x64',env[envPath]].join(';');
    delete env.GGML_CUDA_DISABLE_GRAPHS;
    const proc=spawn(path.join(directory,'chat.exe'),[blob('model'),key],
        {cwd:directory,env,windowsHide:true,stdio:['ignore','pipe',fd]});
    fs.closeSync(fd);
    const exit=once(proc,'exit');
    let timer;
    try{
        const ready=new Promise(resolve=>{
            let text='';
            proc.stdout.on('data',d=>{text+=d.toString();const m=text.match(/(?:^|\n)READY (\d+)\r?\n/);if(m)resolve(+m[1]);});
        });
        const port=await Promise.race([ready,exit.then(([code])=>{throw Error('Server exited before ready: '+code+' '+errfile);}),
            new Promise((_,rej)=>{timer=setTimeout(()=>rej(Error('Server start timeout')),90000);})]);
        const agent=new http.Agent({keepAlive:true,maxSockets:1});
        return {port,key,agent,proc,exit,errfile};
    }catch(err){if(proc.exitCode===null)proc.kill();throw err;}finally{clearTimeout(timer);}
}
function stream(client,question,seed,cap){
    const body=JSON.stringify({messages:[{role:'user',content:question}],seed,max_tokens:cap});
    return new Promise((resolve,reject)=>{
        const tokens=[],bytes=[];
        let done=null,pending='',byteCount=0;
        const t0=performance.now();
        const req=http.request({hostname:'127.0.0.1',port:client.port,path:'/chat',method:'POST',agent:client.agent,
            headers:{'content-type':'application/json','content-length':Buffer.byteLength(body),'x-bench-key':client.key}},res=>{
            if(res.statusCode!==200){res.resume();reject(Error('HTTP '+res.statusCode));return;}
            res.on('error',reject);
            res.on('data',buf=>{
                const ms=performance.now()-t0;
                try{
                    pending+=buf.toString('ascii');
                    let end;
                    while((end=pending.indexOf('\n'))>=0){
                        const e=JSON.parse(pending.slice(0,end));pending=pending.slice(end+1);
                        if(e.error)throw Error(e.error);
                        if(e.done){assert.equal(done,null);done=e;continue;}
                        assert.equal(e.i,tokens.length+1);assert.equal(done,null);
                        const b=Buffer.from(e.bytes,'hex');assert.equal(b.length*2,e.bytes.length);
                        bytes.push(b);byteCount+=b.length;tokens.push({id:e.id,ms,byteEnd:byteCount});
                    }
                }catch(err){req.destroy(err);reject(err);}
            });
            res.on('end',()=>{
                const totalMs=performance.now()-t0;
                try{
                    assert.ok(done && done.n===tokens.length && done.initial_kv_empty);
                    assert.equal(pending,'');assert.ok(tokens.length>=2);
                    const raw=Buffer.concat(bytes),text=raw.toString('utf8'),part=outputPart(text,done.reason);
                    for(const marker of opt.stop)assert.ok(!text.includes(marker),'stop text leaked');
                    const first=tokens[0].ms,last=tokens[tokens.length-1].ms;
                    const bodyAt=part.firstByte===null?null:tokens.find(t=>t.byteEnd>=part.firstByte);
                    if(part.firstByte!==null)assert.ok(bodyAt);
                    resolve({inputTokens:done.input,outputTokens:done.n,reason:done.reason,stopId:done.stop_id,
                        reasoningFormat:part.kind,ttftMs:first,firstBodyMs:bodyAt?.ms??null,
                        firstBodyToken:bodyAt?tokens.indexOf(bodyAt)+1:null,tpotMs:(last-first)/(tokens.length-1),totalMs,
                        rawHash:digest(raw),idsHash:digest(JSON.stringify(tokens.map(t=>t.id))),
                        visibleAnswer:part.body,bytesBase64:raw.toString('base64'),tokens});
                }catch(err){reject(err);}
            });
        });
        req.on('socket',socket=>socket.setNoDelay(true));
        req.on('error',reject);
        req.setTimeout(120000,()=>req.destroy(Error('Stream timed out')));
        req.end(body);
    });
}
async function shutdown(client){
    const request=new Promise(resolve=>{
        const req=http.request({hostname:'127.0.0.1',port:client.port,agent:client.agent,path:'/shutdown',
            method:'POST',headers:{'x-bench-key':client.key,'content-length':0}},
            res=>{res.resume();res.on('end',resolve);});
        req.on('error',resolve);req.setTimeout(3000,()=>req.destroy());req.end();
    });
    try{await request;}
    finally{client.agent.destroy();}
    let timeout;
    try{
        const [code]=await Promise.race([client.exit,new Promise((_,reject)=>{timeout=setTimeout(()=>{
            client.proc.kill();reject(Error('Server did not exit cleanly'));},12000);})]);
        assert.equal(code,0);
    }finally{clearTimeout(timeout);}
}
async function run(){
    for(const r of schedule){
        for(const mode of r.modes){
            const stem='r'+String(r.round).padStart(2,'0')+'-'+mode;
            const files=r.questions.map(q=>path.join(out,stem+'-'+q+'.json'));
            if(fs.existsSync(path.join(out,stem+'.ok')) && files.every(f=>fs.existsSync(f)))continue;
            const client=await start(mode,stem);
            try{
                for(const q of r.questions)await stream(client,questions[q],1,16);
                for(const [j,q] of r.questions.entries()){
                    const x=await stream(client,questions[q],r.seed,2048);
                    save(files[j],{round:r.round,mode,question:q,seed:r.seed,...x});
                    console.log(stem,q,x.inputTokens,x.outputTokens,x.reason,'body',x.firstBodyToken,'ttft',x.ttftMs.toFixed(1),'total',x.totalMs.toFixed(0));
                }
            }finally{await shutdown(client);}
            const log=fs.readFileSync(client.errfile,'utf8');
            const m=log.match(/\[qk\],([AB]),(\d+),(\d+),(\d+),(\d+)/);
            assert.ok(m && m[1]===mode);
            if(mode==='B'){assert.ok(+m[2]>0 && +m[2]===+m[4]);assert.equal(+m[3],0);assert.equal(+m[5],0);}
            fs.writeFileSync(path.join(out,stem+'.ok'),m[0]+'\n');
        }
    }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
