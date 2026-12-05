const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const here=__dirname;
function instructions(file){
    const lines=fs.readFileSync(path.join(here,file),'utf8').split(/\r?\n/);
    const ops=new Map();
    for(const line of lines){
        const m=line.match(/\/\*([a-f0-9]{4})\*\/\s*(.*?)\s*;\s*\/\*/);
        if(m)ops.set(m[1],m[2]);
    }
    return ops;
}
const original=instructions('baseline.sass'),actual=instructions('experiment.sass');
assert.ok(original.size>200);assert.deepEqual([...actual],[...original]);
const groups=[
    ['R48','08f0','0a80','0e30'],['R45','0900','0ad0','0eb0'],
    ['R52','0910','0b30','0e90'],['R50','0930','0b80','0ef0']
];
for(const [reg,load,up,gate] of groups) {
    assert.ok(actual.get(load).includes(reg+', [R36.64'));
    assert.ok(actual.get(up).startsWith('IDP.4A') && actual.get(up).split(', ').slice(1).includes(reg));
    assert.ok(actual.get(gate).startsWith('IDP.4A') && actual.get(gate).split(', ').slice(1).includes(reg));
    for(const [pc,instruction] of actual) {
        if(pc<=load || pc>=gate)continue;
        const dest=instruction.replace(/^@!?P\d+ /,'').split(' ')[1];
        assert.notEqual(dest,reg+',','activation register overwritten at '+pc);
    }
}
for(const [load,convert,reg,up,gate] of [
    ['0940','0be0','R0','0c20','0f60'],['0960','0c00','R46','0c60','0fb0']]){
    assert.ok(actual.get(load).startsWith('LDG.E.U16.CONSTANT'));
    assert.ok(actual.get(convert).includes('HADD2.F32 '+reg+','));
    for(const pc of [up,gate]) assert.ok(actual.get(pc).includes(' '+reg+'.') || actual.get(pc).includes(' '+reg+','));
}
assert.ok(actual.get('0810').includes('0x168'));
const gates=[...actual].filter(([pc,op])=>pc>'0ca0'&&pc<'1010'&&op.startsWith('LDG')).map(([pc])=>pc);
assert.deepEqual(gates,['0cf0','0d00','0d10','0d20','0d30','0d60']);
const selected=new Set(['0500','0540','07f0','0810','0870','0940','0960','0be0','0c00','0c20','0c60','0ca0','0cb0','0cc0','0d40','0f60','0fb0',...gates,...groups.flatMap(g=>g.slice(1))]);
fs.writeFileSync(path.join(here,'data','gate-sass.txt'),[...actual].filter(([pc])=>selected.has(pc)).map(([pc,i])=>pc+'  '+i).join('\n')+'\n');
console.log(original.size+' original sm_89 instructions match the private build; all four activation registers verified.');
const archived=fs.readFileSync(path.join(here,'old-ncu-sass.txt'),'utf8').split(/\r?\n/);
const blocks=[];
let block;
for(const line of archived){
    if(line.startsWith('Kernel Name')){block=new Map();blocks.push(block);}
    const m=line.match(/^0x([0-9a-f]+)\s+(.+?)\s+(\d+)\s*$/i);
    if(!m || !block)continue;
    const address=parseInt(m[1],16);
    if(!block.size)block.base=address;
    block.set((address-block.base).toString(16).padStart(4,'0'),{op:m[2].trim(),executed:+m[3]});
}
const cases=blocks.map((b,i)=>[b,i]).filter(([b])=>b.get('0eb0')?.executed>0);
assert.deepEqual(cases.map(([,i])=>i),[2,5,7]);
const dynamic=['capture,activation_register,global_load_pc,up_dot_pc,gate_dot_pc,load_warp_instructions,up_warp_instructions,gate_warp_instructions'];
for(const [ops,index] of cases){
    for(const [reg,load,up,gate] of [
        ['R51','08f0','0a50','0e10'],['R41','0910','0aa0','0eb0'],['R47','0920','0b60','0ed0'],['R45','0940','0bb0','0f20']
    ]){
        assert.ok(ops.get(load).op.includes(reg+', [R42.64'));
        for(const pc of [up,gate])assert.ok(ops.get(pc).op.startsWith('IDP.4A')&&ops.get(pc).op.split(', ').slice(1).includes(reg));
        for(const [pc,v] of ops){
            if(pc<=load||pc>=gate)continue;
            const dst=v.op.replace(/^@!?P\d+\s+/,'').split(/\s+/)[1];
            assert.notEqual(dst,reg+',');
        }
        const counts=[load,up,gate].map(pc=>ops.get(pc).executed);
        assert.deepEqual(counts,[98304,98304,98304]);
        dynamic.push([index,reg,load,up,gate,...counts].join(','));
    }
}
fs.writeFileSync(path.join(here,'data','gate-ncu.csv'),dynamic.join('\n')+'\n');
