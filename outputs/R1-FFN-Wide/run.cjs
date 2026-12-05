const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');

const workspace = path.resolve(__dirname, '../..');
const work = path.join(workspace, 'work/r1-ffn-wide');
const bin = path.join(work, 'bin');
const data = path.join(work, 'data');
const ref = path.join(workspace, 'work/r1-fusion-b12734');
const doc = path.join(ref, 'llama.cpp/tools/server/README.md');
const modelRoot = process.env.OLLAMA_MODELS || path.join(process.env.USERPROFILE, '.ollama/models');
const manifest = JSON.parse(fs.readFileSync(path.join(modelRoot, 'manifests/registry.ollama.ai/library/deepseek-r1/8b'), 'utf8'));
const weight = manifest.layers.find(x => x.mediaType === 'application/vnd.ollama.image.model');
assert.equal(weight.digest, 'sha256:e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d');
const model = path.join(modelRoot, 'blobs', weight.digest.replace(':', '-'));
const task = process.argv[2] || 'all';
assert.ok(['all','precision','audit','stock','speed','trace'].includes(task));
fs.mkdirSync(data, {recursive:true});
function execute(executable, args, name, cwd = bin, audit = false) {
    const env = {...process.env};
    const pathKey = Object.keys(env).find(k => k.toUpperCase() === 'PATH');
const cuda = path.join(process.env.CUDA_PATH,'bin');
    env[pathKey] = [cwd, cuda, path.join(cuda, 'x64'), env[pathKey]].join(';');
    delete env.GGML_BACKEND_PATH;
    delete env.GGML_CUDA_DISABLE_GRAPHS;
    if (audit) env.GGML_CUDA_DISABLE_GRAPHS = '1';
    const log = path.join(data, name + '.log');
    const fd = fs.openSync(log, 'w');
    const outFd = audit ? fs.openSync(path.join(data,'audit-output.txt'),'w') : fd;
    let result;
    try { result = spawnSync(executable, args, {cwd, env, windowsHide:true, stdio:['ignore',outFd,fd]}); }
    finally { if (outFd !== fd) fs.closeSync(outFd); fs.closeSync(fd); }
    if (result.error || result.status !== 0)
        throw Error(name + ' failed ('+result.status+'): '+(result.error || '')+'\n'+fs.readFileSync(log,'utf8').split(/\r?\n/).slice(-15).join('\n'));
    console.log(name + ' complete');
}

for (const stage of task === 'all' ? ['precision','audit','stock','speed','trace'] : [task]) {
    if (stage === 'trace') {
        for (const order of ['ABC','BCA','CAB']) {
            const stem = path.join(data, 'trace-' + order);
            execute('nsys.exe', ['profile','--trace=cuda','--cuda-graph-trace=node','--sample=none',
                '--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','--output='+stem,
                path.join(bin,'measure.exe'),model,doc,stage,data,order], 'trace-'+order);
            execute('nsys.exe', ['export','--type=sqlite','--force-overwrite=true','--output='+stem+'.sqlite',
                stem+'.nsys-rep'], 'export-'+order);
        }
    } else {
        let dir = bin;
        if (stage === 'stock') {
            dir = path.join(work, 'stock');
            fs.mkdirSync(dir, {recursive:true});
            const original = path.join(ref, 'build-ninja/bin');
            for (const f of fs.readdirSync(original).filter(x => x.endsWith('.dll')))
                fs.copyFileSync(path.join(original,f), path.join(dir,f));
            fs.copyFileSync(path.join(bin,'measure.exe'), path.join(dir,'measure.exe'));
        }
        execute(path.join(dir, 'measure.exe'), [model,doc,stage,data,'ABC'], stage, dir, stage === 'audit');
    }
}
