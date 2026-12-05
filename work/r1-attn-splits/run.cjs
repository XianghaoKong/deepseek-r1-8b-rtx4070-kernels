const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const {traceSteps} = require('./trace.cjs');

const data = path.join(__dirname, 'data');
const model = path.join(process.env.OLLAMA_MODELS || path.join(process.env.USERPROFILE, '.ollama/models'), 'blobs/sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d');
const document = path.resolve(__dirname, '../r1-fusion-b12734/llama.cpp/tools/server/README.md');
const reference = require('../../outputs/R1-Long-Context-Attention/baseline.json');
const cuda = path.join(process.env.CUDA_PATH,'bin');
const orders = [[17,8,34],[34,17,8],[8,34,17],[34,8,17],[8,17,34],[17,34,8]];
const speedOrders = [...orders, ...orders.toReversed()];
const traceOrders = [[17,8,34],[8,34,17],[34,17,8],[8,17,34],[17,34,8],[34,8,17]];
fs.mkdirSync(data, {recursive:true});
assert.equal(crypto.createHash('sha256').update(fs.readFileSync(document)).digest('hex'), reference.corpusSHA256);

function execute(exe, args, cwd, env, log) {
    const fd = fs.openSync(log, 'w');
    let result;
    try {
        result = spawnSync(exe, args, {cwd, env, windowsHide: true, stdio:['ignore',fd,fd]});
    } finally { fs.closeSync(fd); }
    if (result.error || result.status !== 0) {
        throw Error(exe + ' failed (' + result.status + ') ' + (result.error || '') + '\n' +
            fs.readFileSync(log, 'utf8').split(/\r?\n/).slice(-15).join('\n'));
    }
}
function trial(task, split, name, stock = false) {
    console.log(new Date().toISOString(), name);
    const stem = path.join(data, name), bin = path.join(__dirname, stock ? 'stock' : 'bin');
    const env = {...process.env, R1_ATTN_SPLITS: String(split)};
    const pathKey = Object.keys(env).find(k => k.toUpperCase() === 'PATH');
    env[pathKey] = [bin, cuda, path.join(cuda, 'x64'), env[pathKey]].join(';');
    delete env.GGML_CUDA_DISABLE_GRAPHS;
    delete env.GGML_BACKEND_PATH;
    const exe = path.join(bin, 'measure.exe'), args = [model, document, stem, task];
    if (task === 'trace') {
        execute('nsys.exe', ['profile','--trace=cuda','--sample=none','--cuda-graph-trace=node',
            '--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','--output='+stem,exe,...args],
            bin, env, stem+'-profiler.log');
        execute('nsys.exe', ['export','--type=sqlite','--force-overwrite=true','--output='+stem+'.sqlite',stem+'.nsys-rep'],
            bin, env, stem+'-export.log');
        traceSteps(stem+'.sqlite', split);
    } else {
        execute(exe, args, bin, env, stem+'-backend.log');
    }
    const rows = fs.readFileSync(stem+'-steps.csv','utf8').trim().split(/\r?\n/).slice(1).map(s => s.split(',').map(Number));
    assert.equal(rows.length, 64);
    assert.deepEqual(rows.map(r => r[2]), reference.tokenIds);
    rows.forEach(([step,visible,,,ms],i) => {assert.equal(step,i+1);assert.equal(visible,8192+step);assert.ok(ms>0);});
}
function traces(indices) {
    for (const i of indices) for (const split of traceOrders[i]) trial('trace',split,'trace-r'+(i+1)+'-s'+split);
}
const task = process.argv[2] || 'all';
assert.ok(['all','pilot','traces','precision','precision-repeat','speed'].includes(task));
if (task === 'all' || task === 'pilot') traces([0]);
if (task === 'all' || task === 'precision') {
    for (const [label,split,stock] of [['stock',17,true],['17',17,false],['8',8,false],['34',34,false],['17-repeat',17,false]]) {
        trial('precision', split, 'precision-'+label, stock);
    }
}
if (task === 'all' || task === 'speed') {
    for (let i = 0; i < speedOrders.length; i++) {
        for (const split of speedOrders[i]) trial('speed', split, 'speed-r'+(i+1)+'-s'+split);
    }
}
if (task === 'all' || task === 'traces') {
    const selected=task === 'all' ? [1,2,3,4,5] :
        (process.argv.length>3 ? process.argv.slice(3).map(n=>Number(n)-1) : traceOrders.map((_,i)=>i));
    assert.ok(selected.every(i=>Number.isInteger(i)&&i>=0&&i<traceOrders.length));
    traces(selected);
}
if (task === 'all' || task === 'precision-repeat') {
    const verified=[];
    const digest=contents=>crypto.createHash('sha256').update(contents).digest('hex');
    for (const split of [8,34]) {
        const name='precision-'+split;
        trial('precision',split,name+'-repeat');
        const original=fs.readFileSync(path.join(data,name+'.f32'));
        const repeat=fs.readFileSync(path.join(data,name+'-repeat.f32'));
        verified.push({split,bytes:original.length,original_sha256:digest(original),repeat_sha256:digest(repeat),
            bitwise_equal:original.equals(repeat)});
    }
    const out=path.resolve(__dirname,'../../outputs/R1-8K-Attention-Splits');
    fs.mkdirSync(out,{recursive:true});
    fs.writeFileSync(path.join(out,'precision-repeats.json'),JSON.stringify(verified,null,2)+'\n');
}
console.log('Completed', task);
