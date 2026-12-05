const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.join(__dirname,'data');
function read(name){return fs.readFileSync(path.join(dir,name));}
function pairs(name){
    const times=new Set();
    const rows=read(name+'-pairs.csv').toString().trim().split(/\r?\n/).slice(1);
    for(const line of rows){
        const [pos,layer,qa,ka,same,fb,fd,qb,qd]=line.split(',');
        assert.equal(qa,ka);
        assert.deepEqual([same,fb,fd,qb,qd],['1','16384','0','4608','0']);
        assert.ok(+pos>=1 && +pos<=16 && +layer>=0 && +layer<36);
        times.add(pos+'-'+layer);
    }
    assert.equal(rows.length,576);assert.equal(times.size,576);
    return rows.length;
}
function projections(name){
    const b=read(name+'-projections.bin'), records=new Map();
    let i=0;
    while(i<b.length){
        const [pos,layer,role,n]=[0,4,8,12].map(j=>b.readUInt32LE(i+j));
        assert.equal(n,role===1?4096:1024); assert.ok(role===1||role===2);
        assert.ok(pos>=1&&pos<=16&&layer<36);
        i+=16;const key=[pos,layer,role].join('/');
        assert.ok(!records.has(key));records.set(key,b.subarray(i,i+4*n));i+=4*n;
    }
    assert.equal(i,b.length);assert.equal(records.size,1152);
    return records;
}
const sa=pairs('auditA'),sb=pairs('auditB'),a=projections('auditA'),b=projections('auditB');
for(const [k,v] of a)assert.ok(b.has(k)&&v.equals(b.get(k)),'Projection mismatch '+k);
function dispatch(name){
    const line=read(name+'.log').toString().split(/\r?\n/).find(x=>x.startsWith('[qk],'));
    assert.ok(line);return line.split(',').slice(2).map(Number);
}
assert.deepEqual(dispatch('auditA'),[576,576,0,0]);assert.deepEqual(dispatch('auditB'),[576,0,576,0]);
const answer={decodeTokens:16,layers:36,pairsPerVariant:sa,inputBytesCompared:sa*16384,
    independentlyQuantizedBytesCompared:sa*4608,baselinePairsWithDifferentData:0,pairsReusedInB:sb,
    qFloatsBitwiseCompared:sa*4096,kFloatsBitwiseCompared:sa*1024,projectionMismatchCount:0};
fs.writeFileSync(path.join(dir,'audit.json'),JSON.stringify(answer,null,2)+'\n');
console.log(JSON.stringify(answer));
