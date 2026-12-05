"""Collect separate Nsight Compute reports for the first decode token, layer 0."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from run import BIN, DATA, MODELS, WORK

CAPTURE = WORK/"ncu-layer0"
GEOMETRY = {"B-main":(6144,32,4), "C-main":(6144,32,4), "B-residual":(3072,32,4)}
TEMPL = r"<(?:\(ggml_type\))?11,\s*(?:\(int\))?1,\s*(?:\(bool\))?(?:true|1),"
MATCH = {"B-main":"mul_mat_vec_q"+TEMPL, "C-main":"mul_mat_vec_q_residual"+TEMPL, "B-residual":r"r1_sparse_pair\("}
METRICS = """
gpu__time_duration.sum sm__cycles_elapsed.avg.per_second
dram__bytes_read.sum dram__bytes_write.sum dram__throughput.avg.pct_of_peak_sustained_elapsed
sm__throughput.avg.pct_of_peak_sustained_elapsed
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct
l1tex__t_requests_pipe_lsu_mem_global_op_st.sum l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
lts__t_sectors_srcunit_tex_op_read.sum lts__t_sector_hit_rate.pct
smsp__inst_executed.sum smsp__inst_executed_pipe_lsu.sum smsp__inst_executed_pipe_alu.sum
smsp__inst_executed_pipe_fma.sum smsp__inst_executed_pipe_xu.sum smsp__inst_executed_pipe_adu.sum
smsp__warps_eligible.avg.per_cycle_active smsp__issue_active.avg.per_cycle_active
sm__warps_active.avg.pct_of_peak_sustained_active
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct
smsp__warp_issue_stalled_barrier_per_warp_active.pct smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct
smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct
smsp__warp_issue_stalled_wait_per_warp_active.pct smsp__warp_issue_stalled_not_selected_per_warp_active.pct
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio
""".split()
COLD_METRICS = METRICS[:8]+["smsp__inst_executed.sum"]
NCU = shutil.which("ncu.exe") or "ncu.exe"
ORDERS=[("B-main","C-main","B-residual"),("C-main","B-residual","B-main"),("B-residual","B-main","C-main")]


def environment():
    env=os.environ.copy()
    cuda=Path(env["CUDA_PATH"])/"bin"
    env["PATH"]=os.pathsep.join([str(BIN),str(cuda),str(cuda/"x64"),env["PATH"]])
    env["GGML_CUDA_DISABLE_GRAPHS"]="1"
    env.pop("GGML_BACKEND_PATH",None)
    return env


def report_file(stem):
    matches=list(CAPTURE.glob(stem+".ncu-rep*"))
    if len(matches)!=1: raise RuntimeError(f"{stem}: expected one NCU report, saw {matches}")
    return matches[0]


def raw(ncu,stem):
    report=report_file(stem)
    dest=CAPTURE/(stem+"-raw.csv")
    with dest.open("wb") as out:
        subprocess.run([ncu,"--import",report,"--page","raw","--csv","--print-units","base"],stdout=out,check=True)
    with dest.open(encoding="utf-8-sig",newline="") as src:
        names,units,*rows=list(csv.reader(src))
    if len(rows)!=1 or not len(names)==len(units)==len(rows[0]):
        raise ValueError(f"Unexpected report shape in {stem}")
    return dict(zip(names,rows[0])),dict(zip(names,units))


def capture(mode,r,target):
    arm=target[0]
    stem=f"{mode}-{r}-{target}"
    chosen=METRICS if mode=="natural" else COLD_METRICS
    logfile=CAPTURE/(stem+".log")
    clock=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,clocks.sm,temperature.gpu","--format=csv,noheader,nounits"],text=True).strip()
    cmd=[str(NCU),"--profile-from-start","off","--kernel-name-base","demangled","-k","regex:"+MATCH[target],
         "--launch-count","1","--clock-control","none","--cache-control","none" if mode=="natural" else "all",
         "--replay-mode","application" if mode=="natural" else "kernel"]
    if mode=="natural":
        cmd+=["--app-replay-mode","strict","--app-replay-match","grid","--section","Occupancy"]
    cmd+=["--metrics",",".join(chosen),"-f","-o",str(CAPTURE/stem),str(BIN/"measure.exe"),MODELS[arm],
          str(DATA/"tokens.txt"),str(DATA),arm,"ncu",str(r)]
    with (CAPTURE/(stem+"-cmd.json")).open("w") as fp:
        json.dump(dict(cmd=cmd,prelaunch_gpu_util_mem_MHz_temp=clock,epoch=time.time()),fp,indent=2)
    print(f"Starting {stem} (GPU before launch: {clock})",flush=True)
    with logfile.open("wb") as log:
        result=subprocess.run(cmd,cwd=BIN,env=environment(),stdout=log,stderr=log)
    logtext=logfile.read_text(errors="replace")
    if result.returncode or "==ERROR==" in logtext:
        details=[line for line in logtext.splitlines() if "error" in line.lower() or "warning" in line.lower() or "no kernels" in line.lower()]
        raise RuntimeError(f"{stem} exit={result.returncode}: "+"\n".join(details[-12:]))
    row,units=raw(NCU,stem)
    if not re.search(MATCH[target],row["Kernel Name"]):
        raise ValueError(f"Wrong kernel {row['Kernel Name']}")
    grid=tuple(map(int,re.findall(r"\d+",row["Grid Size"])))
    block=tuple(map(int,re.findall(r"\d+",row["Block Size"])))
    gx,bx,by=GEOMETRY[target]
    if grid!=(gx,1,1) or block!=(bx,by,1):
        raise ValueError(f"Unexpected configuration {stem}: {grid},{block}")
    essential=["gpu__time_duration.sum","dram__bytes_read.sum","smsp__inst_executed.sum"]
    if mode=="natural": essential+=["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "smsp__warps_eligible.avg.per_cycle_active","launch__registers_per_thread"]
    for m in essential:
        float(row[m].replace(",",""))
    print(f"Completed {stem}",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["all","natural","cold"],default="all")
    parser.add_argument("--round",type=int,choices=[1,2,3])
    parser.add_argument("--target",choices=GEOMETRY)
    args=parser.parse_args()
    CAPTURE.mkdir(exist_ok=True)
    for mode in (["natural","cold"] if args.mode=="all" else [args.mode]):
        for r,order in enumerate(ORDERS if mode=="natural" else ORDERS[:1],1):
            if args.round and r!=args.round: continue
            for target in order:
                if args.target and target!=args.target: continue
                capture(mode,r,target)


if __name__=="__main__": main()
