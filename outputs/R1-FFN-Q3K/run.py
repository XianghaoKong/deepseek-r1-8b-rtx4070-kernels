"""Run the A/B in independent processes with one resident model at a time."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
WORK = ROOT/"work/r1-ffn-q3k"
DATA = WORK/"data"
BIN = WORK/"bin"
ROUNDS = ["AB","BA","BA","AB","BA","AB","AB","BA"]
TRACES = ["AB","BA","AB"]


def call(cmd, name, no_graphs=False, raw=None):
    env = os.environ.copy()
    cuda = Path(env["CUDA_PATH"])/"bin"
    env["PATH"] = os.pathsep.join([str(BIN), str(cuda), str(cuda/"x64"), env["PATH"]])
    for key in ("GGML_BACKEND_PATH", "GGML_CUDA_DISABLE_GRAPHS"):
        env.pop(key, None)
    if no_graphs:
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    logfile = DATA/(name+".log")
    with logfile.open("wb") as log:
        if raw:
            with raw.open("wb") as f:
                res = subprocess.run(cmd, cwd=BIN, env=env, stdout=f, stderr=log)
        else:
            res = subprocess.run(cmd, cwd=BIN, env=env, stdout=log, stderr=log)
    if res.returncode:
        raise RuntimeError(f"{name} exited {res.returncode}\n"+logfile.read_text(errors="replace")[-1700:])


def run(stage):
    info = json.loads((WORK/"verified-tensors.json").read_text())
    models = {"A": info["baseline"], "B": info["model"]}
    def command(arm, number=1):
        return [str(BIN/"measure.exe"), models[arm], str(DATA/"tokens.txt"), str(DATA), arm, stage, str(number)]
    if stage == "speed":
        for r, order in enumerate(ROUNDS, 1):
            for arm in order:
                call(command(arm,r),f"speed-{r}-{arm}")
            print(f"Timed pair {r}/{len(ROUNDS)}", flush=True)
    elif stage == "trace":
        for r, order in enumerate(TRACES,1):
            for arm in order:
                stem = DATA/f"trace-{r}-{arm}"
                call(["nsys.exe","profile","--trace=cuda","--cuda-graph-trace=node","--sample=none",
                      "--capture-range=cudaProfilerApi","--capture-range-end=stop","--force-overwrite=true",
                      "--output="+str(stem),*command(arm,r)],stem.name)
                call(["nsys.exe","export","--type=sqlite","--force-overwrite=true","--output="+str(stem)+".sqlite",
                      str(stem)+".nsys-rep"],stem.name+"-export")
            print(f"Traced pair {r}/{len(TRACES)}", flush=True)
    elif stage == "ncu":
        profiler = shutil.which("ncu.exe") or "ncu.exe"
        for arm, qtype in (("A",12),("B",11)):
            stem = DATA/f"ncu-{arm}"
            kernel = rf"regex:mul_mat_vec_q<([^,]*\))?{qtype},\s*(\(int\))?1,\s*(\(bool\))?(true|1),"
            metrics = ",".join(["dram__bytes_read.sum","dram__bytes_write.sum","gpu__time_duration.sum",
                                "dram__throughput.avg.pct_of_peak_sustained_elapsed","smsp__inst_executed.sum"])
            # Position 15 on the first decode step is layer 0's FFN in both traces.
            # A has one earlier fused Q4 projection, B has no earlier fused Q3 projection.
            call([profiler,"--profile-from-start","off","--kernel-name-base","demangled","--kernel-name",kernel,
                  "--launch-skip",("1" if arm=="A" else "0"),
                  "--launch-count","1","--cache-control","all","--clock-control","none",
                  "--metrics",metrics,"--force-overwrite","-o",str(stem),*command(arm)],stem.name,True)
            report = next(DATA.glob(stem.name+".ncu-rep*"), None)
            if not report:
                raise RuntimeError(f"No NCU capture for {arm}. See {stem}.log")
            call([profiler,"--import",report,"--page","raw","--csv","--print-units","base"],
                 stem.name+"-export",raw=DATA/(stem.name+"-raw.csv"))
            print(f"Captured DRAM counters for {arm}", flush=True)
    else:
        for arm in ("A","B"):
            call(command(arm),f"{stage}-{arm}",no_graphs=(stage=="audit"))
        print(f"Completed {stage} A/B", flush=True)


if __name__ == "__main__":
    stages = ["speed","precision","trace","ncu","audit"]
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["all",*stages],default="all",nargs="?")
    task = parser.parse_args().stage
    DATA.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(ROOT/"fixtures/ffn-64-plus-16.tokens", DATA/"tokens.txt")
    failed = []
    for name in (stages if task=="all" else [task]):
        try:
            run(name)
        except Exception as e:
            print(f"{name} failed: {e}",file=sys.stderr,flush=True)
            failed.append(name)
    sys.exit(bool(failed))
