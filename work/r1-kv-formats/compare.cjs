const fs=require('node:fs'),path=require('node:path');
const {output,saveCsv}=require('./results.cjs');
const read=file=>JSON.parse(fs.readFileSync(path.join(output,file),'utf8'));
const [f,q]=read('timing.json').summary;
const [fm,qm]=read('memory.json').summary;
const {summary:p}=read('precision.json');
const rows=[];
function add(metric,unit,a,b) {
    rows.push({metric,unit,f16:a,q8_0:b,q8_minus_f16:b-a,q8_change_pct:a?100*(b-a)/a:null});
}
for (const k of ['allocated_kv_mib','logical_kv_at_8192_mib','process_decode_mib','process_weights_mib','logged_rotation_mib']) {
    add(k,'MiB',fm[k],qm[k]);
}
for (const k of ['main_ms','combine_ms','attention_ms','rotation_ms','explicit_kv_write_ms','attention_plus_cache_ops_ms','tpot_ms']) {
    add(k,'ms/token',f[k],q[k]);
}
add('sustained_throughput','token/s',f.sustained_tok_s,q.sustained_tok_s);
add('prefill_8192','ms',f.prefill_ms,q.prefill_ms);
add('top1_agreement_with_f16','steps_of_64',p.steps,p.top1_matches);
add('mae_to_f16','logit',0,p.mae);
add('mean_target_nll','nat/token',p.mean_target_nll_f16,p.mean_target_nll_q8);
saveCsv('comparison.csv',rows);
