import csv
import hashlib
import json
import re
import sqlite3
import subprocess
from statistics import median

import numpy as np
from run import DATA, OLD, OUT, ROOT, ROUNDS, TRACES, WORK

STEPS, LAYERS, INNER, K, VOCAB = 16, 36, 12288, 4096, 151936
ARMS = "ABC"


def rows_to_csv(filename, rows):
    with (OUT/filename).open("w",encoding="utf-8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, keys):
    arms={a:{k:median(x[k] for x in rows if x["arm"]==a) for k in keys} for a in ARMS}
    comparisons={}
    for a,b in ("AB","AC","BC"):
        pairs={}
        for x in rows:
            pairs.setdefault(x["round"],{})[x["arm"]]=x
        comp={}
        for k in keys:
            delta=[p[b][k]-p[a][k] for p in pairs.values()]
            rel=[100*(p[b][k]/p[a][k]-1) for p in pairs.values() if p[a][k]]
            comp[k]=dict(median_delta=median(delta),median_percent=median(rel) if rel else None,
                         delta_range=[min(delta),max(delta)],positive=sum(x>0 for x in delta),n=len(delta))
        comparisons[b+"_vs_"+a]=comp
    return dict(arms=arms,paired=comparisons)


def speed():
    rows=[]
    for r,order in enumerate(ROUNDS,1):
        for arm in order:
            with (DATA/f"speed-{r}-{arm}.csv").open() as file:
                raw=list(csv.DictReader(file))
            assert [int(x["step"]) for x in raw]==list(range(1,17))
            times=[float(x["ms"]) for x in raw]
            rows.append(dict(round=r,order=order,arm=arm,tpot_ms=median(times),mean_step_ms=sum(times)/16,
                             tok_s=1000*16/sum(times)))
    rows_to_csv("speed-rounds.csv",rows)
    return aggregate(rows,["tpot_ms","mean_step_ms","tok_s"])


def trace():
    detail,rounds=[],[]
    layout={}
    other={}
    for r,order in enumerate(TRACES,1):
        for arm in order:
            path=DATA/f"trace-{r}-{arm}.sqlite"
            db=sqlite3.connect("file:"+path.as_posix()+"?mode=ro",uri=True)
            sql="""select n.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
                   k.registersPerThread,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k
                   join StringIds n on n.id=k.demangledName where k.deviceId=0 order by k.start"""
            step=0
            group=[]
            for item in db.execute(sql):
                group.append(item)
                if item[3]!=VOCAB or "mul_mat_vec_q<" not in item[0]:
                    continue
                step+=1
                needle=("mul_mat_vec_q_residual" if arm=="C" else "mul_mat_vec_q")+"<(ggml_type)11, (int)1, (bool)1,"
                dense=[i for i,t in enumerate(group) if t[3]==6144 and needle in t[0]]
                sparse=[i for i,t in enumerate(group) if "r1_sparse_pair(" in t[0]]
                assert len(dense)==36 and len(sparse)==(36 if arm=="B" else 0),(arm,step,len(dense),len(sparse))
                assert len({x[10] for x in group})==1
                full=[]
                for i in dense:
                    j=i-int(arm=="B")
                    assert "rms_norm_f32" in group[j-2][0] and "quantize_q8_1(" in group[j-1][0] and group[j-1][3]==16
                    assert "quantize_q8_1(" in group[i+1][0] and group[i+1][3]==48
                    assert "mul_mat_vec_q<" in group[i+2][0] and group[i+2][3]==4096
                    if arm=="B": assert i-1 in sparse
                    full.extend(range(j-2,i+3))
                    cfg=list(group[i][3:10])
                    assert cfg==layout.setdefault(arm,cfg)
                target=set(dense+sparse)
                signature=[(t[0],t[3:9]) for i,t in enumerate(group) if i not in target]
                assert signature==other.setdefault(step,signature),"Non-target kernel sequence changed"
                def duration(indices):
                    return sum(group[i][2]-group[i][1] for i in indices)/1e6
                detail.append(dict(round=r,order=order,arm=arm,step=step,kernels=len(group),dense_count=len(dense),
                                   sparse_count=len(sparse),dense_ms=duration(dense),sparse_ms=duration(sparse),
                                   up_gate_ms=duration(target),ffn_ms=duration(full)))
                group=[]
            db.close()
            assert not group and step==16
            keys=["dense_ms","sparse_ms","up_gate_ms","ffn_ms"]
            rounds.append(dict(round=r,order=order,arm=arm,**{k:median(t[k] for t in detail[-16:]) for k in keys}))
    rows_to_csv("trace-steps.csv",detail)
    rows_to_csv("trace-rounds.csv",rounds)
    return dict(**aggregate(rounds,keys),launch=layout)


def bits_different(x,y):
    return int(np.count_nonzero(x.view("u4")!=y.view("u4")))


def accuracy():
    op={a:np.fromfile(DATA/f"operator-{a}.f32","<f4").reshape(STEPS,LAYERS,INNER) for a in "ABCR"}
    scores={a:np.fromfile(DATA/f"logits-{a}.f32","<f4").reshape(STEPS+1,VOCAB) for a in "ABCR"}
    assert all(np.isfinite(x).all() for x in [*op.values(),*scores.values()])
    inputs=np.fromfile(DATA/"input-A.f32","<f4").reshape(STEPS,LAYERS,K)
    assert np.isfinite(inputs).all()
    op_rows=[]
    for step in range(STEPS):
        for layer in range(LAYERS):
            ref=op["R"][step,layer].astype("f8")
            squared=float(np.sum(ref**2))
            for a in ARMS:
                err=op[a][step,layer].astype("f8")-ref
                err2=float(np.sum(err**2))
                op_rows.append(dict(step=step+1,layer=layer,arm=a,squared_error=err2,squared_ref=squared,
                                    relative_l2=(err2/squared)**.5,max_abs=float(np.max(np.abs(err)))))
    rows_to_csv("operator-precision.csv",op_rows)
    op_stats={}
    for a in ARMS:
        rows=[t for t in op_rows if t["arm"]==a]
        op_stats[a]=dict(relative_l2=(sum(t["squared_error"] for t in rows)/sum(t["squared_ref"] for t in rows))**.5,
                         max_abs=max(t["max_abs"] for t in rows))
    ids=list(map(int,(DATA/"tokens.txt").read_text().split()))[64:]
    logprobs={}
    for a,t in scores.items():
        z=t.astype("f8")
        z-=z.max(axis=1,keepdims=True)
        logprobs[a]=z-np.log(np.exp(z).sum(axis=1,keepdims=True))
    steps=[]
    logits={}
    for a,lp in logprobs.items():
        ref=logprobs["R"]
        kl=(np.exp(ref)*(ref-lp)).sum(axis=1)
        top=lp.argmax(axis=1)
        matches=top==ref.argmax(axis=1)
        nll=-lp[np.arange(16),ids]
        logits[a]=dict(mean_kl=float(kl[1:].mean()),top1_equal=int(matches[1:].sum()),
                       target_nll=float(nll.mean()),max_kl=float(kl[1:].max()))
        for j in range(17):
            steps.append(dict(arm=a,decode_step=j,top1=int(top[j]),ref_top1=int(ref[j].argmax()),kl=float(kl[j]),
                              target=ids[j] if j<16 else "",target_nll=float(nll[j]) if j<16 else ""))
    rows_to_csv("logits-precision.csv",steps)
    previous=np.fromfile(OLD/"data/logits-B.f32","f4").reshape(17,VOCAB)
    valid={}
    for arm in "ABCR":
        log=(DATA/f"precision-1-{arm}.log").read_text(errors="replace")
        assert "offloaded 37/37 layers to GPU" in log
        if arm in "BC":
            ds=[list(map(int,x)) for x in re.findall(r"r1_dispatch (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)",log)]
            assert len(ds)==36 and all(i==l and pair>0 and p==q and p>0 and u==v==0
                for i,(l,pair,p,q,u,v) in enumerate(ds[:-1]))
            assert ds[-1][0]==35 and ds[-1][1]>ds[0][1] and ds[-1][2:]==[0,0,0,0]
            valid[arm]=dict(prefill_many_col_layers=35,final_prefill_layer_uses_single_col=True)
    return dict(operator=op_stats,logits=logits,operator_count=op["A"].size,logits_count=scores["A"].size,
                operator_BC_different_bits=bits_different(op["B"],op["C"]),logits_BC_different_bits=bits_different(scores["B"],scores["C"]),
                baseline_previous_different_bits=bits_different(scores["A"],previous),dispatch=valid)


def gpu_load():
    result={}
    for stage in ("speed","trace"):
        with (DATA/f"{stage}-gpu.csv").open() as fp:
            rows=list(csv.DictReader(fp))
        vals=[int(t["gpu_util_pct"]) for t in rows]
        mem=[int(t["mem_used_MiB"]) for t in rows]
        result[stage]=dict(samples=len(rows),idle_util_range=[min(vals),max(vals)],idle_util_median=median(vals),
                           memory_range_mib=[min(mem),max(mem)])
    return result


def interleaved():
    with (DATA/"interleaved-steps.csv").open() as fp:
        raw=list(csv.DictReader(fp))
    assert len(raw)==12*16*3
    rounds=[]
    for r in range(1,13):
        for arm in ARMS:
            steps=[x for x in raw if int(x["round"])==r and x["arm"]==arm]
            assert [int(x["step"]) for x in steps]==list(range(1,17))
            times=[float(x["ms"]) for x in steps]
            rounds.append(dict(round=r,arm=arm,tpot_ms=median(times),mean_step_ms=sum(times)/16,tok_s=16000/sum(times)))
    for j in range(1,17):
        orders=[x["order"] for x in raw if int(x["step"])==j and x["arm"]=="A"]
        assert len(set(orders))==6 and all(orders.count(order)==2 for order in orders)
    rows_to_csv("interleaved-rounds.csv",rounds)
    return aggregate(rounds,["tpot_ms","mean_step_ms","tok_s"])


if __name__=="__main__":
    origin=json.loads((OLD/"verified-tensors.json").read_text())
    machine=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader,nounits"],text=True).strip()
    config=dict(model="DeepSeek-R1-0528-Qwen3-8B",gpu_driver_vram_MiB=machine,
                llama_cpp_commit=subprocess.check_output(["git","-C",str(ROOT/"work/r1-fusion-b12734/llama.cpp"),
                                                          "rev-parse","HEAD"],text=True).strip(),
                bf16_checkpoint_revision=origin["revision"],quantized_target_tensors=origin["target_tensors"],
                unchanged_other_tensors=origin["identical_other_tensors"],prefix_tokens=64,teacher_forced_steps=16,
                input_sha256=hashlib.sha256((DATA/"tokens.txt").read_bytes()).hexdigest(),KV="F16",parallel_sequences=1,
                flash_attention=True,decode_batch_size=1,arms=dict(A="stock Q3_K up/gate",B="Q3_K plus separate sparse correction",
                C="Q3_K plus in-kernel sparse correction",R="official BF16 up/gate with all other weights identical"),
                correction="Per 256-weight block, two largest absolute BF16 minus Q3_K errors; each stored uint8 position and FP16 delta times original FP32 normalized input.",
                ffn_ms="Sum of on-stream GPU kernel durations across 36 layers from FFN RMSNorm through down projection, including activation quantization.",
                up_gate_ms="Sum of up/gate + SwiGLU kernel durations across 36 layers, including separate sparse kernels in B.",
                tpot_ms="Median decode+synchronize wall time among 16 tokens per round, then median across rounds, without profiler.",
                tok_s="16 divided by sum of the 16 wall times in seconds per round, then median across rounds.",
                reference_metrics="SwiGLU relative L2 versus R at identical per-layer A inputs. Natural forward KL(R||arm) and top1 on 16 post-decode positions. Mean fixed-token NLL uses the 16 preceding prediction positions.")
    result=dict(config=config,sidecar=json.loads((WORK/"sidecar.json").read_text()),accuracy=accuracy(),speed=speed(),trace=trace(),
                interleaved=interleaved(),background=gpu_load(),math_check=json.loads((OUT/"math-check.json").read_text()))
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for section in ("speed","trace"): print(section,json.dumps(result[section]["arms"]))
    print(json.dumps(result["accuracy"],indent=2))
