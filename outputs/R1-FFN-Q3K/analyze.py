import csv
import json
import re
import sqlite3
from pathlib import Path
from statistics import median

import numpy as np
from run import DATA, WORK, ROOT, OUT, ROUNDS, TRACES

STEPS, LAYERS, VOCAB = 16, 36, 151936


def save_rows(filename, rows):
    with (OUT/filename).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(rows, key):
    diffs, percents = [], []
    for r in sorted({row["round"] for row in rows}):
        pair = {row["arm"]:row[key] for row in rows if row["round"]==r}
        delta = pair["A"]-pair["B"]
        diffs.append(delta)
        percents.append(100*delta/pair["A"])
    return dict(saved_ms=median(diffs), saved_pct=median(percents), lower_in=sum(x>0 for x in diffs),
                rounds=len(diffs), min_saved_ms=min(diffs), max_saved_ms=max(diffs))


def speed():
    rounds = []
    for r,order in enumerate(ROUNDS,1):
        for arm in order:
            with (DATA/f"speed-{r}-{arm}.csv").open() as fp:
                steps=list(csv.DictReader(fp))
            assert [int(x["step"]) for x in steps]==list(range(1,17))
            ms=[float(x["ms"]) for x in steps]
            rounds.append(dict(round=r,arm=arm,order=order,tpot_ms=median(ms),tok_s=1000*STEPS/sum(ms)))
    save_rows("speed-rounds.csv",rounds)
    per_arm = {a:{k:median(x[k] for x in rounds if x["arm"]==a) for k in ("tpot_ms","tok_s")} for a in "AB"}
    return dict(arms=per_arm,paired=compare(rounds,"tpot_ms"))


fused_mmvq = re.compile(r"mul_mat_vec_q<\(ggml_type\)(11|12), \(int\)1, \(bool\)1,")
def trace():
    rounds,detail=[],[]
    other_by_step={}
    configs={}
    different_other=set()
    for r,order in enumerate(TRACES,1):
        for arm in order:
            db = sqlite3.connect(f"file:{(DATA/f'trace-{r}-{arm}.sqlite').as_posix()}?mode=ro",uri=True)
            sql = """select n.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
                     k.registersPerThread,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n
                     on n.id=k.demangledName where k.deviceId=0 order by k.start"""
            group=[]
            per_step=[]
            for row in db.execute(sql):
                group.append(row)
                if row[3]!=VOCAB or "mul_mat_vec_q<" not in row[0]:
                    continue
                step=len(per_step)+1
                assert len({x[10] for x in group})==1
                grid_x = 12288 if arm=="A" else 6144
                ffn=[x for x in group if x[3]==grid_x and fused_mmvq.search(x[0])]
                assert len(ffn)==LAYERS, [x[0] for x in ffn[:3]]
                first=group.index(ffn[0])
                matches_before=sum(bool(fused_mmvq.search(x[0])) and fused_mmvq.search(x[0])[1]==("12" if arm=="A" else "11")
                                   for x in group[:first])
                assert first==15 and matches_before==(1 if arm=="A" else 0)
                for x in ffn:
                    assert fused_mmvq.search(x[0])[1]==("12" if arm=="A" else "11")
                    cfg = list(x[3:10])
                    assert cfg==configs.setdefault(arm,cfg)
                picked=set(ffn)
                other=tuple((x[0],x[3:9]) for x in group if x not in picked)
                if other!=other_by_step.setdefault(step,other):
                    different_other.add(step)
                total=sum(x[2]-x[1] for x in ffn)/1.e6
                detail.append(dict(round=r,arm=arm,step=step,ffn_kernels=len(ffn),all_kernels=len(group),ffn_ms=total))
                per_step.append(total)
                group=[]
            db.close()
            assert len(per_step)==STEPS and not group
            rounds.append(dict(round=r,arm=arm,order=order,ffn_ms=median(per_step)))
    save_rows("trace-steps.csv",detail)
    save_rows("trace-rounds.csv",rounds)
    arms={a:dict(ffn_ms=median(x["ffn_ms"] for x in rounds if x["arm"]==a),
                 grid_block_regs=configs[a]) for a in "AB"}
    return dict(arms=arms,paired=compare(rounds,"ffn_ms"),other_kernel_differences_by_step=sorted(different_other))


def counters():
    results={}
    for arm in "AB":
        file=DATA/f"ncu-{arm}-raw.csv"
        with file.open(encoding="utf-8-sig",newline="") as fp:
            text=fp.read().splitlines()
        start=next(i for i,line in enumerate(text) if '"Kernel Name"' in line and '"ID"' in line)
        units,record=list(csv.DictReader(text[start:]))
        keys={"read_bytes":"dram__bytes_read.sum","write_bytes":"dram__bytes_write.sum","time_ns":"gpu__time_duration.sum",
              "dram_peak_pct":"dram__throughput.avg.pct_of_peak_sustained_elapsed","instructions":"smsp__inst_executed.sum"}
        assert units[keys["read_bytes"]] in ("byte","bytes") and units[keys["time_ns"]]=="ns"
        assert "mul_mat_vec_q<" in record["Kernel Name"] and ("12," if arm=="A" else "11,") in record["Kernel Name"]
        results[arm]={k:float(record[metric].replace(",","")) for k,metric in keys.items()}
        results[arm]["kernel"]=record["Kernel Name"]
        results[arm]["grid"]=record["Grid Size"]
        results[arm]["block"]=record["Block Size"]
        assert tuple(map(int,re.findall(r"\d+",record["Grid Size"])))==(12288 if arm=="A" else 6144,1,1)
    return results


def accuracy():
    a,b=[np.fromfile(DATA/f"operator-{arm}.f32",dtype="<f4").reshape(STEPS,LAYERS,12288) for arm in "AB"]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert (DATA/"input-A.f32").stat().st_size==STEPS*LAYERS*4096*4
    rows=[]
    for j in range(STEPS):
        for i in range(LAYERS):
            x=a[j,i].astype(np.float64)
            y=b[j,i].astype(np.float64)
            d=x-y
            error=float(d@d)
            ref=float(x@x)
            rows.append(dict(step=j+1,layer=i,squared_error=error,reference_squared=ref,
                             relative_l2=(error/ref)**0.5,max_abs=float(np.abs(d).max())))
    save_rows("operator-precision.csv",rows)
    op=dict(positions=STEPS,layers=LAYERS,values=int(a.size),
            relative_l2=(sum(x["squared_error"] for x in rows)/sum(x["reference_squared"] for x in rows))**0.5,
            median_relative_l2=median(x["relative_l2"] for x in rows),max_abs=max(x["max_abs"] for x in rows))
    actual=[int(x) for x in (DATA/"tokens.txt").read_text().split()][64:]
    scores=[np.fromfile(DATA/f"logits-{arm}.f32",dtype="<f4").reshape(STEPS+1,VOCAB) for arm in "AB"]
    assert all(np.isfinite(x).all() for x in scores)
    drows=[]
    for j in range(STEPS+1):
        logs=[]
        for v in scores:
            z=v[j].astype(np.float64)
            z-=z.max()
            logs.append(z-np.log(np.exp(z).sum()))
        x,y=logs
        a1,b1=int(x.argmax()),int(y.argmax())
        kl=float(np.sum(np.exp(x)*(x-y)))
        drows.append(dict(decode_step=j,top1_a=a1,top1_b=b1,top1_equal=a1==b1,kl_a_b=kl,
                          a_top1_in_b_top5=bool(a1 in np.argpartition(y,-5)[-5:]),
                          target=actual[j] if j<STEPS else "",nll_a=float(-x[actual[j]]) if j<STEPS else "",
                          nll_b=float(-y[actual[j]]) if j<STEPS else ""))
    save_rows("logits-precision.csv",drows)
    decode=drows[1:]
    targeted=drows[:-1]
    old=np.fromfile(ROOT/"work/r1-ffn-wide/data/stock.f32",dtype="<f4")
    return dict(operator=op,logits=dict(decode_positions=STEPS,top1_agree=sum(x["top1_equal"] for x in decode),
                top1_a_in_b_top5=sum(x["a_top1_in_b_top5"] for x in decode),mean_kl=float(np.mean([x["kl_a_b"] for x in decode])),
                max_kl=max(x["kl_a_b"] for x in decode),mean_target_nll_a=float(np.mean([x["nll_a"] for x in targeted])),
                mean_target_nll_b=float(np.mean([x["nll_b"] for x in targeted])),
                baseline_bitwise_matches_previous=bool(np.array_equal(old.view("u4"), scores[0].ravel().view("u4")))))


def memory():
    result={}
    for arm in "AB":
        log=(DATA/f"speed-1-{arm}.log").read_text(errors="replace")
        assert "offloaded 37/37 layers to GPU" in log
        fields={}
        for key,regex in dict(weights_mib=r"CUDA0 model buffer size", kv_mib=r"CUDA0 KV buffer size",
                              compute_mib=r"CUDA0 compute buffer size").items():
            fields[key]=float(re.search(regex+r"\s*=\s*([\d.]+) MiB",log)[1])
        result[arm]=fields
    return result


if __name__ == "__main__":
    verified=json.loads((WORK/"verified-tensors.json").read_text())
    result=dict(weights={k:v for k,v in verified.items() if k!="sha256_by_tensor"},memory=memory(),
                speed=speed(),trace=trace(),ncu=counters(),accuracy=accuracy())
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="weights"},indent=2))
