const assert=require('node:assert/strict');
const fs=require('node:fs'), path=require('node:path');
const data=path.join(__dirname,'data');
const output=path.resolve(__dirname,'../../outputs/R1-8K-KV-F16-vs-Q8_0');
fs.mkdirSync(output,{recursive:true});
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
function median(x) {
    assert.ok(x.length&&x.every(Number.isFinite));
    const a=x.toSorted((l,r)=>l-r);
    return (a[(a.length-1)>>1]+a[a.length>>1])/2;
}
function records(file) {
    const lines=fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
    const keys=lines.shift().split(',');
    return lines.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[keys[i],v])));
}
function saveCsv(file,rows) {
    const keys=Object.keys(rows[0]);
    const escape=x=>{const v=x==null?'':String(x);return /[,\r\n"]/.test(v)?'"'+v.replaceAll('"','""')+'"':v;};
    fs.writeFileSync(path.join(output,file),[keys.join(','),...rows.map(r=>keys.map(k=>escape(r[k])).join(',')),''].join('\r\n'));
}
function readMeta(name) {
    return Object.fromEntries(fs.readFileSync(path.join(data,name+'-meta.txt'),'utf8').trim().split(/\r?\n/).map(l=>l.split('=')));
}
module.exports={data,output,mean,median,records,saveCsv,readMeta};
