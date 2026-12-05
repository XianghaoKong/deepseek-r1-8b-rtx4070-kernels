const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const data = path.join(__dirname,'data');
const output = path.resolve(__dirname,'../../outputs/R1-8K-Attention-Splits');
fs.mkdirSync(output,{recursive:true});
const mean = x => x.reduce((a,b) => a+b,0) / x.length;
function median(x) {
    assert.ok(x.length);
    const a = x.toSorted((a,b) => a-b);
    return (a[(a.length-1)>>1]+a[a.length>>1])/2;
}
function steps(name) {
    const file = fs.readFileSync(path.join(data,name+'-steps.csv'),'utf8').trim().split(/\r?\n/);
    const keys = file.shift().split(',');
    return file.map(line => Object.fromEntries(line.split(',').map((v,i) => [keys[i],Number(v)])));
}
function saveCsv(name, rows) {
    const keys = Object.keys(rows[0]);
    const cell = v => /[\r\n,"]/.test(String(v)) ? '"'+String(v).replaceAll('"','""')+'"' : v;
    fs.writeFileSync(path.join(output,name), [keys.join(','),...rows.map(r => keys.map(k => cell(r[k])).join(',')),''].join('\r\n'));
}
module.exports = {data,output,mean,median,steps,saveCsv};
