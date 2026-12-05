import argparse
import csv
from itertools import permutations
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = ROOT/"work/r1-ffn-q3k"
WORK = ROOT/"work/r1-ffn-sparse2"
DATA, BIN = WORK/"data-clean", WORK/"bin"
ROUNDS = ["".join(x) for x in permutations("ABC")]
TRACES = ["ABC","BCA","CAB"]
MODELS = {x:json.loads((OLD/"verified-tensors.json").read_text())["model"] for x in "ABC"}
MODELS["R"] = str(WORK/"R1-up-gate-BF16-reference.gguf")


def call(cmd, name, graphs=True, directory=BIN):
    env = os.environ.copy()
    cuda = Path(env["CUDA_PATH"])/"bin"
    env["PATH"] = os.pathsep.join([str(directory),str(cuda),str(cuda/"x64"),env["PATH"]])
    env.pop("GGML_BACKEND_PATH",None)
    env.pop("GGML_CUDA_DISABLE_GRAPHS",None)
    if not graphs:
        env["GGML_CUDA_DISABLE_GRAPHS"]="1"
    logfile=DATA/(name+".log")
    with logfile.open("wb") as log:
        proc=subprocess.run(cmd,cwd=directory,env=env,stdout=log,stderr=log)
    if proc.returncode:
        raise RuntimeError(f"{name} exited {proc.returncode}\n"+logfile.read_text(errors="replace")[-2100:])


def gpu(stage,r,arm):
    args=["nvidia-smi","--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm","--format=csv,noheader,nounits"]
    result=subprocess.check_output(args,text=True).strip()
    path=DATA/f"{stage}-gpu.csv"
    first=not path.exists()
    with path.open("a",newline="") as fp:
        w=csv.writer(fp)
        if first: w.writerow(["epoch","round","arm","gpu_util_pct","mem_used_MiB","power_W","temp_C","sm_MHz"])
        w.writerow([time.time(),r,arm,*[x.strip() for x in result.split(",")]])


def run(stage, selected=None):
    if stage=="interleaved":
        directory=WORK/"bin-interleaved"
        gpu(stage,1,"before")
        call([str(directory/"measure.exe"),MODELS["A"],str(DATA/"tokens.txt"),str(DATA)],
             "interleaved",directory=directory)
        gpu(stage,1,"after")
        print("Interleaved 12 rounds, 16 matched tokens per round",flush=True)
        return
    if stage=="speed": orders=ROUNDS
    elif stage=="trace": orders=TRACES
    else: orders=["ABCR"]
    nsys=shutil.which("nsys.exe")
    for r,order in enumerate(orders,1):
        for arm in order:
            if selected and arm not in selected: continue
            cmd=[str(BIN/"measure.exe"),MODELS[arm],str(DATA/"tokens.txt"),str(DATA),arm,stage,str(r)]
            stem=f"{stage}-{r}-{arm}"
            if stage in ("trace","speed"): gpu(stage,r,arm)
            if stage=="trace":
                if not nsys: raise RuntimeError("Nsight Systems CLI missing")
                dest=str(DATA/stem)
                call([nsys,"profile","--trace=cuda","--cuda-graph-trace=node","--sample=none",
                    "--capture-range=cudaProfilerApi","--capture-range-end=stop","--force-overwrite=true",
                    "--output="+dest,*cmd],stem)
                call([nsys,"export","--type=sqlite","--force-overwrite=true","--output="+dest+".sqlite",
                      dest+".nsys-rep"],stem+"-export")
            else:
                call(cmd,stem,graphs=stage!="audit")
            print(f"{stage} {r}/{len(orders)} {arm}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["all","precision","audit","speed","trace","interleaved"])
    parser.add_argument("--arms")
    args=parser.parse_args()
    DATA.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/"fixtures/ffn-64-plus-16.tokens",DATA/"tokens.txt")
    for stage in (["precision","audit","speed","trace"] if args.stage=="all" else [args.stage]):
        run(stage,args.arms)
