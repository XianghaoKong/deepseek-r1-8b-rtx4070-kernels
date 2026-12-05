import argparse
import csv
import io
import json
import re
import sqlite3
import subprocess
from itertools import combinations
from statistics import median

import numpy as np
from bench import DATA, BIN, KERNEL, OUT, OLD, PRIOR, SPEED_ORDERS, TRACE_ORDERS, sha
from ncu_warp4 import DEST, NCU, load_record

ARMS="BCD"
STEPS,LAYERS,WIDTH,VOCAB=16,36,12288,151936


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as file: return list(csv.DictReader(file))


def save_csv(name,rows,out=OUT):
    with (out/name).open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows,metrics,arm_names=ARMS):
    by_round={r["round"]:{} for r in rows}
    for r in rows: by_round[r["round"]][r["arm"]]=r
    arms={a:{k:median(t[k] for t in rows if t["arm"]==a) for k in metrics} for a in arm_names}
    contrasts={}
    for old,new in combinations(arm_names,2):
        d={}
        for k in metrics:
            diffs=[p[new][k]-p[old][k] for p in by_round.values()]
            pct=[100*(p[new][k]/p[old][k]-1) for p in by_round.values() if p[old][k]]
            d[k]=dict(delta=median(diffs),percent=median(pct) if pct else None,
                      delta_range=[min(diffs),max(diffs)],new_lower=sum(v<0 for v in diffs),rounds=len(diffs))
        contrasts[new+"_vs_"+old]=d
    return dict(arms=arms,paired=contrasts)


def speed(interleaved, *, data=DATA, out=OUT, arms=ARMS, speed_orders=SPEED_ORDERS):
    rows=[]
    if interleaved:
        raw=csv_rows(data/"interleaved-steps.csv")
        assert len(raw)==12*STEPS*len(arms)
        for j in range(1,STEPS+1):
            orders=[t["order"] for t in raw if int(t["step"])==j and t["arm"]==arms[0]]
            assert set(orders)==set(speed_orders) and all(orders.count(o)==2 for o in speed_orders)
    for r in range(1,(12 if interleaved else len(speed_orders))+1):
        for arm in arms:
            sample=([t for t in raw if int(t["round"])==r and t["arm"]==arm] if interleaved
                    else csv_rows(data/f"speed-{r}-{arm}.csv"))
            assert [int(t["step"]) for t in sample]==list(range(1,STEPS+1))
            times=[float(t["ms"]) for t in sample]
            rows.append(dict(round=r,arm=arm,tpot_ms=median(times),tok_s=1000*STEPS/sum(times)))
    save_csv("interleaved-rounds.csv" if interleaved else "speed-rounds.csv",rows,out)
    return summarize(rows,["tpot_ms","tok_s"],arms)


def trace(*, data=DATA, out=OUT, arms=ARMS, trace_orders=TRACE_ORDERS, kernels=KERNEL):
    steps,rounds=[],[]
    common={}
    for r,order in enumerate(trace_orders,1):
        for arm in order:
            db=sqlite3.connect("file:"+(data/f"trace-{r}-{arm}.sqlite").as_posix()+"?mode=ro",uri=True)
            sql="""select n.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.streamId
                   from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.demangledName
                   where k.deviceId=0 order by k.start"""
            group=[]
            step=0
            needle=kernels[arm]+"<(ggml_type)11, (int)1, (bool)1,"
            for row in db.execute(sql):
                group.append(row)
                if row[3]!=VOCAB or "mul_mat_vec_q<" not in row[0]: continue
                step+=1
                mains=[i for i,t in enumerate(group) if t[3]==6144 and needle in t[0]]
                sides=[i for i,t in enumerate(group) if "r1_sparse_pair(" in t[0]]
                assert len(mains)==LAYERS and mains[0]==(16 if arm=="B" else 15)
                assert sides==([i-1 for i in mains] if arm=="B" else [])
                assert len({t[9] for t in group})==1
                full=[]
                for i in mains:
                    first=i-2-int(arm=="B")
                    assert group[i][3:9]==(6144,1,1,32,4,1)
                    assert "rms_norm_f32" in group[first][0]
                    assert "quantize_q8_1(" in group[first+1][0] and group[first+1][3]==16
                    assert "quantize_q8_1(" in group[i+1][0] and group[i+1][3]==48
                    assert "mul_mat_vec_q<" in group[i+2][0] and group[i+2][3]==4096
                    full.extend(range(first,i+3))
                target=set(mains+sides)
                other=[(t[0],t[3:9]) for i,t in enumerate(group) if i not in target]
                assert other==common.setdefault(step,other)
                def ns(indices):
                    return sum(group[i][2]-group[i][1] for i in indices)
                steps.append(dict(round=r,arm=arm,step=step,main_count=len(mains),side_count=len(sides),
                                  up_gate_ms=ns(target)/1e6,ffn_ms=ns(full)/1e6,
                                  layer0_main_us=ns(mains[:1])/1000,layer0_total_us=ns(mains[:1]+sides[:1])/1000))
                group=[]
            db.close()
            assert step==STEPS and not group
            last=steps[-STEPS:]
            rounds.append(dict(round=r,arm=arm,up_gate_ms=median(t["up_gate_ms"] for t in last),
                               ffn_ms=median(t["ffn_ms"] for t in last),first_layer0_main_us=last[0]["layer0_main_us"],
                               first_layer0_total_us=last[0]["layer0_total_us"]))
    save_csv("trace-steps.csv",steps,out)
    save_csv("trace-rounds.csv",rounds,out)
    return summarize(rounds,["up_gate_ms","ffn_ms","first_layer0_main_us","first_layer0_total_us"],arms)


def precision(*, data=DATA, prior=PRIOR, arms=ARMS, previous_arms="BCR"):
    operator={a:np.memmap(data/f"operator-{a}.f32","<f4","r",shape=(STEPS,LAYERS,WIDTH)) for a in arms+"R"}
    logits={a:np.memmap(data/f"logits-{a}.f32","<f4","r",shape=(STEPS+1,VOCAB)) for a in arms+"R"}
    assert all(np.isfinite(x).all() for x in [*operator.values(),*logits.values()])
    def difference(x,y):
        return dict(different_float32_bits=int(np.count_nonzero(x.view("u4")!=y.view("u4"))),
                    max_abs=float(np.max(np.abs(x-y))))
    equality={b+"_vs_"+a:dict(operator=difference(operator[b],operator[a]),logits=difference(logits[b],logits[a]))
              for a,b in combinations(arms,2)}
    def logprob(x):
        shifted=x.astype("f8")-x.max(axis=1,keepdims=True)
        return shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
    lp_ref=logprob(logits["R"])
    ids=list(map(int,(data/"tokens.txt").read_text().split()))[64:]
    quality={}
    for arm in arms:
        err=ref2=0.
        for j in range(STEPS):
            ref=operator["R"][j].astype("f8")
            err+=float(np.sum((operator[arm][j].astype("f8")-ref)**2))
            ref2+=float(np.sum(ref**2))
        lp=logprob(logits[arm])
        kl=(np.exp(lp_ref[1:])*(lp_ref[1:]-lp[1:])).sum(axis=1)
        quality[arm]=dict(relative_l2=(err/ref2)**.5,mean_kl=float(kl.mean()),
                          top1_agree=int((lp[1:].argmax(1)==lp_ref[1:].argmax(1)).sum()),
                          target_nll=float(-lp[np.arange(STEPS),ids].mean()))
    for a in arms+"R":
        log=(data/f"precision-1-{a}.log").read_text(errors="replace")
        assert "offloaded 37/37 layers to GPU" in log
        if a=="R": continue
        dispatch=[list(map(int,x)) for x in re.findall(r"r1_dispatch (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)",log)]
        assert len(dispatch)==LAYERS and dispatch[-1][0]==35 and dispatch[-1][1]>dispatch[0][1]
        assert all(r[0]==i and r[1]>0 and r[2]==r[3] and (r[2]>0)==(i<35) and r[4:]==[0,0]
                   for i,r in enumerate(dispatch))
    old={a:{k:sha(data/f"{k}-{a}.f32")==sha(prior/f"{k}-{a}.f32") for k in ("operator","logits")} for a in previous_arms}
    return dict(arms=quality,pairwise=equality,operator_values=int(operator["B"].size),logit_values=int(logits["B"].size),
                reproduces_previous=old)


def ncu():
    rows,raw=[],[]
    for r,order in enumerate(TRACE_ORDERS,1):
        for arm in order:
            m,units=load_record(r,arm)
            raw.extend(dict(round=r,arm=arm,metric=k,unit=units[k],value=v) for k,v in m.items())
            rows.append(dict(round=r,arm=arm,barrier_pct=m["smsp__warp_issue_stalled_barrier_per_warp_active.pct"],
                barrier_per_issue=m["smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"],
                barrier_warp_cycles=m["smsp__warps_issue_stalled_barrier.sum"],duration_us=m["gpu__time_duration.sum"]/1000,
                eligible=m["smsp__warps_eligible.avg.per_cycle_active"],dram_pct=m["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
                long_scoreboard_pct=m["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"],
                registers=m["launch__registers_per_thread"],allocated_regs=m["launch__registers_per_thread_allocated"],
                achieved_occ=m["sm__warps_active.avg.pct_of_peak_sustained_active"],warp_inst=m["smsp__inst_executed.sum"]))
    save_csv("layer0-metrics.csv",raw)
    save_csv("layer0-rounds.csv",rows)
    sass={}
    for arm in ARMS:
        report,=DEST.glob(f"round-1-{arm}.ncu-rep*")
        output=subprocess.check_output([str(NCU),"--import",str(report),"--page","source","--print-source","sass","--csv"],text=True)
        table=list(csv.reader(io.StringIO(output)))
        assert KERNEL[arm]+"<" in table[0][1]
        ops=[re.sub(r"^@\S+\s+","",row[1].strip()).split()[0] for row in table[2:] if row[0].startswith("0x") and row[1].strip()]
        bars=[i for i,op in enumerate(ops) if op.startswith("BAR.SYNC")]
        assert len(bars)==1
        last=max(i for i,op in enumerate(ops[:bars[0]]) if op.startswith("CALL"))
        sass[arm]=dict(block_barriers=len(bars),static_shuffle_after_last_call_before_barrier=sum(op.startswith("SHFL.") for op in ops[last+1:bars[0]]))
    return dict(**summarize(rows,[k for k in rows[0] if k not in ("round","arm")]),sass=sass)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--bench-only",action="store_true")
    args=parser.parse_args()
    summary=dict(model="DeepSeek-R1-0528-Qwen3-8B",gpu="RTX 4070",prefix=64,decode_steps=16,decode_batch=1,kv="F16",
                 input_sha256=sha(DATA/"tokens.txt"),sidecar_sha256=sha(OLD/"residuals.bin"),bin_sha256=sha(BIN/"ggml-cuda.dll"),
                 arms=dict(B="Separate sparse kernel",C="2 warps: up and gate together for each row",
                           D="4 warps: one output row/projection per warp; same 32-lane reduction"),
                 ffn_definition="GPU kernels from FFN RMSNorm through down projection, summed over 36 layers; standalone sparse kernel included for B",
                 timing="Median of 16 decode wall times per round. Sustained tok/s calculated from the sum of all 16 times. Medians across balanced rounds.",
                 speed=speed(False),interleaved=speed(True),trace=trace(),precision=precision())
    summary["pre_gpu"]={stage:[int(t["gpu_pct"]) for t in csv_rows(DATA/(stage+"-gpu.csv"))] for stage in ("speed","trace","interleaved")}
    if not args.bench_only:
        summary["ncu"]=ncu()
        summary["ncu_protocol"]="First matching Q3_K up/gate at layer 0 after 64-token prefill on the first timed decode; strict grid-matched application replay, no cache flush or clock lock, CUDA graphs disabled, 3 rotated rounds."
        summary["pre_gpu"]["ncu"]=[int(json.loads((DEST/f"round-{r}-{a}.json").read_text())["pre_util_mem_MHz"].split(",")[0])
                                   for r in range(1,4) for a in ARMS]
    (OUT/"results.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    for section in ("speed","interleaved","trace","precision","ncu"):
        if section in summary: print(section,json.dumps(summary[section]["arms"]))


if __name__=="__main__": main()
