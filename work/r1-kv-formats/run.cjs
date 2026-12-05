const assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const crypto=require('node:crypto');
const fs=require('node:fs');
const path=require('node:path');
const {traceSteps}=require('./trace.cjs');

const data=path.join(__dirname,'data'), bin=path.join(__dirname,'bin');
const model = path.join(process.env.OLLAMA_MODELS || path.join(process.env.USERPROFILE, '.ollama/models'), 'blobs/sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d');
const doc=path.resolve(__dirname,'../r1-fusion-b12734/llama.cpp/tools/server/README.md');
const ref=require('../../outputs/R1-Long-Context-Attention/baseline.json');
const cuda = path.join(process.env.CUDA_PATH,'bin');
fs.mkdirSync(data,{recursive:true});
assert.equal(crypto.createHash('sha256').update(fs.readFileSync(doc)).digest('hex'),ref.corpusSHA256);
const env={...process.env};
const pathKey=Object.keys(env).find(k=>k.toUpperCase()==='PATH');
env[pathKey]=[bin,cuda,path.join(cuda,'x64'),env[pathKey]].join(';');
delete env.GGML_CUDA_DISABLE_GRAPHS;
delete env.GGML_BACKEND_PATH;
function execute(exe,args,log) {
    const fd=fs.openSync(log,'w');
    let result;
    try {result=spawnSync(exe,args,{cwd:bin,env,windowsHide:true,stdio:['ignore',fd,fd]});}
    finally {fs.closeSync(fd);}
    if (result.error||result.status!==0) throw Error(exe+' failed ('+result.status+') '+(result.error||'')+'\n'+
        fs.readFileSync(log,'utf8').split(/\r?\n/).slice(-14).join('\n'));
}
function trial(task,round,format,expectedSplit=17) {
    const name=round===0?'probe-'+format:task+'-r'+round+'-'+format;
    const stem=path.join(data,name), exe=path.join(bin,'measure.exe');
    console.log(new Date().toISOString(),name);
    const args=[model,doc,stem,task,format];
    if (task==='trace') {
        execute('nsys.exe',['profile','--trace=cuda','--sample=none','--cuda-graph-trace=node',
            '--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','--output='+stem,exe,...args],
            stem+'-profiler.log');
        execute('nsys.exe',['export','--type=sqlite','--force-overwrite=true','--output='+stem+'.sqlite',stem+'.nsys-rep'],stem+'-export.log');
        const rows=traceSteps(stem+'.sqlite',format,expectedSplit);
        console.log('  verified',rows.length,'steps, split',rows[0].grid_y,'rotation/writes',rows[0].rotations,rows[0].explicit_kv_writes);
    } else {
        execute(exe,args,stem+'-backend.log');
        const log=fs.readFileSync(stem+'-backend.log','utf8');
        assert.ok(log.includes('offloaded 37/37 layers to GPU'));
        assert.ok(log.includes('K ('+format+')')&&log.includes('V ('+format+')'),'KV dtype mismatch');
        if (task==='memory') {
            const mem=fs.readFileSync(stem+'-memory.csv','utf8').trim().split(/\r?\n/);
            assert.equal(mem.filter(s=>s.startsWith('decode,')).length,64);
        }
    }
    const csv=fs.readFileSync(stem+'-steps.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(',').map(Number));
    assert.deepEqual(csv.map(r=>r[2]),ref.tokenIds);
    csv.forEach(([step,visible,,,ms],i)=>{assert.equal(step,i+1);assert.equal(visible,8192+step);assert.ok(ms>0);});
    assert.ok(fs.readFileSync(stem+'-meta.txt','utf8').includes('kv_type='+format));
}
function pair(task,r) {
    const order=r%2 ? ['f16','q8_0'] : ['q8_0','f16'];
    for (const f of order) trial(task,r,f);
}
const task=process.argv[2]||'all';
if(task==='probe') {
    // Run after build.ps1 -StockOnly and before the fixed-17 build.
    trial('trace',0,'q8_0',11);
} else if(task==='all') {
    pair('trace',1);
    pair('memory',1);
    pair('precision',1);
    for (let r=1;r<=12;r++) pair('speed',r);
    for (let r=2;r<=4;r++) pair('memory',r);
    for (let r=2;r<=6;r++) pair('trace',r);
    pair('precision',2);
} else {
    assert.ok(['trace','memory','precision','speed'].includes(task));
    const round=Number(process.argv[3]||1);
    if (process.argv[4]) trial(task,round,process.argv[4]); else pair(task,round);
}
console.log('Completed',task);
