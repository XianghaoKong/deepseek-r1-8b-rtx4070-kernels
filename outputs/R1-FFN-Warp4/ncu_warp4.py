"""Repeat matched, layer-0 main-kernel captures with the application's normal cache history."""
import csv
import json
import re
import subprocess
import sys

from bench import BIN, CORE, DATA, KERNEL, MODELS, TRACE_ORDERS, WORK, environment

sys.path.append(str(CORE))
from profile_layer0 import NCU, TEMPL

DEST = WORK/"ncu-layer0"
METRICS = """
gpu__time_duration.sum dram__bytes_read.sum dram__throughput.avg.pct_of_peak_sustained_elapsed
sm__cycles_elapsed.avg.per_second smsp__inst_executed.sum
smsp__warps_eligible.avg.per_cycle_active smsp__issue_active.avg.per_cycle_active
sm__warps_active.avg.pct_of_peak_sustained_active
smsp__warp_issue_stalled_barrier_per_warp_active.pct
smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio
smsp__warps_issue_stalled_barrier.sum smsp__warps_active.sum
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
""".split()


def load_record(r,arm):
    stem=f"round-{r}-{arm}"
    with (DEST/(stem+".csv")).open(encoding="utf-8-sig",newline="") as stream:
        fields,units,row=list(csv.reader(stream))
    result=dict(zip(fields,row))
    assert re.search(KERNEL[arm]+TEMPL,result["Kernel Name"])
    assert tuple(map(int,re.findall(r"\d+",result["Grid Size"])))==(6144,1,1)
    assert tuple(map(int,re.findall(r"\d+",result["Block Size"])))==(32,4,1)
    extra=["launch__registers_per_thread","launch__registers_per_thread_allocated",
           "launch__occupancy_limit_registers","sm__maximum_warps_per_active_cycle_pct"]
    values={name:float(result[name].replace(",","")) for name in METRICS+extra}
    return values,dict(zip(fields,units))


def capture(r,arm):
    stem=f"round-{r}-{arm}"
    path=DEST/stem
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,clocks.sm",
                                 "--format=csv,noheader,nounits"],text=True).strip()
    cmd=[str(NCU),"--profile-from-start","off","--kernel-name-base","demangled","-k","regex:"+KERNEL[arm]+TEMPL,
         "--launch-count","1","--clock-control","none","--cache-control","none","--replay-mode","application",
         "--app-replay-mode","strict","--app-replay-match","grid","--section","Occupancy","--metrics",",".join(METRICS),
         "-f","-o",str(path),str(BIN/"measure.exe"),MODELS[arm],str(DATA/"tokens.txt"),str(DATA),arm,"ncu",str(r)]
    path.with_suffix(".json").write_text(json.dumps(dict(pre_util_mem_MHz=gpu,command=cmd),indent=2))
    print(f"Starting {stem}, GPU {gpu}",flush=True)
    with path.with_suffix(".log").open("wb") as log:
        proc=subprocess.run(cmd,cwd=BIN,env=environment(graphs=False),stdout=log,stderr=log)
    lines=path.with_suffix(".log").read_text(errors="replace").splitlines()
    errors=[s for s in lines if "==ERROR==" in s or "==WARNING==" in s]
    if proc.returncode or any("==ERROR==" in s for s in errors):
        raise RuntimeError(f"{stem} exited {proc.returncode}: {errors[-8:]}")
    report,=DEST.glob(stem+".ncu-rep*")
    with path.with_suffix(".csv").open("wb") as fp:
        subprocess.run([str(NCU),"--import",str(report),"--page","raw","--csv","--print-units","base"],stdout=fp,check=True)
    values,_=load_record(r,arm)
    print(f"Finished {stem}, barrier {values['smsp__warp_issue_stalled_barrier_per_warp_active.pct']}%",flush=True)


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    for r,order in enumerate(TRACE_ORDERS,1):
        for arm in order: capture(r,arm)
