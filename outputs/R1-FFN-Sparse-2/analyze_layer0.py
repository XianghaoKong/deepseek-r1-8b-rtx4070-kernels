"""Cross-check NCU counters, generated SASS and the normal layer-0 graph timings."""
import csv
import hashlib
import io
import json
import re
import sqlite3
import subprocess
from statistics import median

from profile_layer0 import CAPTURE, COLD_METRICS, GEOMETRY, MATCH, METRICS, NCU, report_file
from run import DATA, OUT

STATIC = ["launch__registers_per_thread","launch__registers_per_thread_allocated",
          "launch__occupancy_limit_registers","launch__shared_mem_per_block_static","sm__maximum_warps_per_active_cycle_pct"]
ADDITIVE = ["gpu__time_duration.sum","dram__bytes_read.sum","dram__bytes_write.sum","smsp__inst_executed.sum",
            "smsp__inst_executed_pipe_lsu.sum","l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","lts__t_sectors_srcunit_tex_op_read.sum"]


def trace_timing():
    groups=[]
    for arm in "BC":
        for r in range(1,4):
            path=DATA/f"trace-{r}-{arm}.sqlite"
            db=sqlite3.connect("file:"+path.as_posix()+"?mode=ro",uri=True)
            sql="""select n.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
                   from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.demangledName
                   where k.deviceId=0 order by k.start"""
            step=0
            items=[]
            for item in db.execute(sql):
                items.append(item)
                if item[3]!=151936 or "mul_mat_vec_q<" not in item[0]: continue
                step+=1
                main=arm+"-main"
                regs=[i for i,t in enumerate(items) if re.search(MATCH[main],t[0]) and t[3]==6144]
                assert len(regs)==36
                i=regs[0]
                assert i==(16 if arm=="B" else 15) and items[i][3:9]==(6144,1,1,32,4,1)
                assert "quantize_q8_1" in items[i+1][0] and items[i+1][3]==48
                main_us=(items[i][2]-items[i][1])/1000
                side_us=0
                if arm=="B":
                    side=items[i-1]
                    assert re.search(MATCH["B-residual"],side[0]) and side[3:9]==(3072,1,1,32,4,1)
                    side_us=(side[2]-side[1])/1000
                groups.append(dict(arm=arm,round=r,step=step,main_us=main_us,side_us=side_us,total_us=main_us+side_us))
                items=[]
            db.close()
            assert step==16 and not items
    return {a:{m:median(x[m] for x in groups if x["arm"]==a and x["step"]==1)
               for m in ("main_us","side_us","total_us")} for a in "BC"}


def instructions(target):
    report=report_file("natural-1-"+target)
    result=subprocess.check_output([str(NCU),"--import",str(report),"--page","source","--print-source","sass","--csv"],
                                   text=True,errors="replace")
    rows=list(csv.reader(io.StringIO(result)))
    assert rows[0][0]=="Kernel Name" and re.search(MATCH[target],rows[0][1])
    code=[]
    for row in rows[2:]:
        if len(row)>=2 and row[0].startswith("0x"):
            code.append(row[1].strip())
    opcodes=[re.sub(r"^@\S+\s+","",s).split()[0] for s in code if s]
    summary=dict(bar_sync_sites=sum(op.startswith("BAR.SYNC") for op in opcodes),
                 local_load_store_sites=sum(op.split(".")[0] in ("LDL","STL") for op in opcodes))
    if summary["bar_sync_sites"]==1:
        barrier=next(i for i,op in enumerate(opcodes) if op.startswith("BAR.SYNC"))
        call=max(i for i,op in enumerate(opcodes[:barrier]) if op.startswith("CALL"))
        before=opcodes[call+1:barrier]
        summary["after_last_call_before_barrier"]=dict(
            shuffle_instructions=sum(op.startswith("SHFL.") for op in before),
            global_load_opcodes=[op for op in before if op.startswith("LDG.")])
    return summary


def read_capture(mode,r,target):
    stem=f"{mode}-{r}-{target}"
    with (CAPTURE/(stem+"-raw.csv")).open(encoding="utf-8-sig",newline="") as fp: names,units,row=list(csv.reader(fp))
    values=dict(zip(names,row))
    assert re.search(MATCH[target],values["Kernel Name"])
    gx,bx,by=GEOMETRY[target]
    assert tuple(map(int,re.findall(r"\d+",values["Grid Size"])))==(gx,1,1)
    assert tuple(map(int,re.findall(r"\d+",values["Block Size"])))==(bx,by,1)
    config=json.loads((CAPTURE/(stem+"-cmd.json")).read_text())
    clock=config["prelaunch_gpu_util_mem_MHz_temp"].split(",")
    metrics=METRICS+STATIC if mode=="natural" else COLD_METRICS
    numbers={m:float(values[m].replace(",","")) for m in metrics}
    unit=dict(zip(names,units))
    assert unit["gpu__time_duration.sum"]=="ns" and unit["dram__bytes_read.sum"]=="byte"
    return dict(mode=mode,round=r,target=target,pre_util=int(clock[0]),pre_vram_mib=int(clock[1]),
                values=numbers,units={m:unit[m] for m in metrics})


def summarize(records):
    by_arm={}
    for target in GEOMETRY:
        group=[d["values"] for d in records if d["target"]==target]
        stats={m:median(row[m] for row in group) for m in group[0]}
        stats["read_GB_s"]=stats["dram__bytes_read.sum"]/stats["gpu__time_duration.sum"]
        stats["global_load_sectors_per_request"]=stats["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]/stats["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"]
        by_arm[target]=stats
    sums={}
    for key in ADDITIVE:
        if key not in by_arm["C-main"]: continue
        sets=[]
        for r in sorted({d["round"] for d in records}):
            row={d["target"]:d["values"][key] for d in records if d["round"]==r}
            sets.append(row["B-main"]+row["B-residual"])
        sums[key]=median(sets)
    return dict(medians=by_arm,B_pair_additive=sums)


def main():
    records=[read_capture(mode,r,target) for mode,rounds in (("natural",3),("cold",1))
             for r in range(1,rounds+1) for target in GEOMETRY]
    with (OUT/"ncu-layer0-metrics.csv").open("w",encoding="utf-8",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["cache_protocol","round","target","metric","unit","value"])
        for r in records:
            for m,v in r["values"].items():
                writer.writerow([r["mode"],r["round"],r["target"],m,r["units"][m],v])
    output=dict(model="DeepSeek-R1-0528-Qwen3-8B",gpu="NVIDIA GeForce RTX 4070",layer=0,decode_step=1,prefix_tokens=64,
                fixture_sha256=hashlib.sha256((DATA/"tokens.txt").read_bytes()).hexdigest(),
                input="Same normalized FP32 input and sparse sidecar in B and C.",
                target="First matching Q3_K up/gate projection after cudaProfilerStart. Distinct per-target launches preserve B's unprofiled preceding sparse kernel.",
                natural_protocol="Application replay, cache-control none, clock-control none, graphs disabled, one target per run, three rotated rounds.",
                cold_protocol="Kernel replay, cache-control all, clock-control none, graphs disabled, one target per run, one round.",
                timing_source="Nsight Systems CUDA Graph nodes from previous clean run, matched first generated position, medians across three reports in microseconds.",
                source_metadata_per_layer_bytes=2*12288*(4096//256)*6,
                trace=trace_timing(),sass_from_report={a:instructions(a) for a in GEOMETRY},
                idle_before_all_captures=[dict(mode=r["mode"],round=r["round"],target=r["target"],
                                              gpu_percent=r["pre_util"],vram_mib=r["pre_vram_mib"]) for r in records],
                natural=summarize([d for d in records if d["mode"]=="natural"]),
                cold=summarize([d for d in records if d["mode"]=="cold"]))
    (OUT/"ncu-layer0.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(output["trace"]))


if __name__=="__main__": main()
