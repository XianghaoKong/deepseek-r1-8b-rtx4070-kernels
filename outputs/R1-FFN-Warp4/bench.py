import argparse
import csv
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from prepare import CORE, OLD, OUT, ROOT, WORK

BIN, DATA = WORK/"bin", WORK/"data"
PRIOR = OLD/"data-clean"
MODELS = {arm:json.loads((ROOT/"work/r1-ffn-q3k/verified-tensors.json").read_text())["model"] for arm in "BCD"}
MODELS["R"] = str(OLD/"R1-up-gate-BF16-reference.gguf")
SPEED_ORDERS = ["".join(order) for order in permutations("BCD")]
TRACE_ORDERS = ["BCD","CDB","DBC"]
KERNEL = {"B":"mul_mat_vec_q","C":"mul_mat_vec_q_residual","D":"mul_mat_vec_q_residual_warp4"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fixtures(data=DATA, require_audit=True):
    data.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(ROOT/"fixtures/ffn-64-plus-16.tokens", data/"tokens.txt")
    if require_audit:
        original = PRIOR/"input-A.f32"
        copy = data/"input-A.f32"
        if not copy.exists() or sha(original) != sha(copy):
            shutil.copyfile(original, copy)
        assert copy.stat().st_size == 16*36*4096*4
    previous=json.loads((CORE/"results.json").read_text())
    assert sha(data/"tokens.txt")==previous["config"]["input_sha256"]
    assert sha(OLD/"residuals.bin")==previous["sidecar"]["sha256"]


def environment(graphs=True,bin_dir=BIN):
    env=os.environ.copy()
    cuda=Path(env["CUDA_PATH"])/"bin"
    env["PATH"]=os.pathsep.join([str(bin_dir),str(cuda),str(cuda/"x64"),env["PATH"]])
    env.pop("GGML_BACKEND_PATH",None)
    env.pop("GGML_CUDA_DISABLE_GRAPHS",None)
    if not graphs: env["GGML_CUDA_DISABLE_GRAPHS"]="1"
    return env


def run_command(cmd, name, graphs=True, *, bin_dir=BIN, data=DATA):
    log=data/(name+".log")
    with log.open("wb") as fp:
        result=subprocess.run(cmd,cwd=bin_dir,env=environment(graphs,bin_dir),stdout=fp,stderr=fp)
    if result.returncode:
        raise RuntimeError(f"{name} exit={result.returncode}\n"+log.read_text(errors="replace")[-2000:])


def gpu(stage,r,arm,data=DATA):
    path=data/(stage+"-gpu.csv")
    values=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm",
                                    "--format=csv,noheader,nounits"],text=True).strip().split(",")
    new=not path.exists()
    with path.open("a",newline="") as fp:
        w=csv.writer(fp)
        if new: w.writerow(["epoch","round","arm","gpu_pct","mem_MiB","watts","temp_C","MHz"])
        w.writerow([time.time(),r,arm,*[v.strip() for v in values]])


def stage(name, *, bin_dir=BIN, data=DATA, models=MODELS, speed_orders=SPEED_ORDERS,
          trace_orders=TRACE_ORDERS, quality_order="BCDR"):
    if name=="interleaved":
        gpu(name,1,"before",data)
        run_command([bin_dir/"interleave.exe",models["B"],data/"tokens.txt",data],"interleaved",bin_dir=bin_dir,data=data)
        gpu(name,1,"after",data)
        print("Interleaved 12 x 16 x 3",flush=True)
        return
    orders={"precision":[quality_order],"audit":[quality_order],"speed":speed_orders,"trace":trace_orders}[name]
    for r,order in enumerate(orders,1):
        for arm in order:
            cmd=[bin_dir/"measure.exe",models[arm],data/"tokens.txt",data,arm,name,str(r)]
            stem=f"{name}-{r}-{arm}"
            if name in ("speed","trace"): gpu(name,r,arm,data)
            if name=="trace":
                dest=str(data/stem)
                run_command(["nsys.exe","profile","--trace=cuda","--cuda-graph-trace=node","--sample=none",
                    "--capture-range=cudaProfilerApi","--capture-range-end=stop","--force-overwrite=true",
                    "--output="+dest,*cmd],stem,bin_dir=bin_dir,data=data)
                run_command(["nsys.exe","export","--type=sqlite","--force-overwrite=true","--output="+dest+".sqlite",
                             dest+".nsys-rep"],stem+"-export",bin_dir=bin_dir,data=data)
            else:
                run_command(cmd,stem,graphs=name!="audit",bin_dir=bin_dir,data=data)
            print(f"{name} {r}/{len(orders)} {arm}",flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    tasks=["precision","audit","speed","interleaved","trace"]
    arg.add_argument("task",choices=["all",*tasks],default="all",nargs="?")
    choice=arg.parse_args().task
    fixtures(require_audit=choice in ("all","audit"))
    for task in (tasks if choice=="all" else [choice]):
        stage(task)
