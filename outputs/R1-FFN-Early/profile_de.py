"""Compare the first decode-step, layer-zero fused Q3_K FFN launches for D and E."""
import csv
import json
import re
import subprocess
import sys
from statistics import median

from bench_early import BIN, DATA, KERNEL, MODELS, OUT, WORK
from bench import environment, sha
from ncu_warp4 import METRICS as PREVIOUS_METRICS, NCU, TEMPL

DEST = WORK / "ncu-layer0-de"
ORDERS = ("DE", "ED", "ED", "DE")
METRICS = [*PREVIOUS_METRICS, "smsp__warps_issue_stalled_long_scoreboard.sum",
           "dram__bytes_write.sum", "dram__cycles_elapsed.avg.per_second"]
OCCUPANCY = [
    "launch__registers_per_thread", "launch__registers_per_thread_allocated",
    "launch__occupancy_limit_registers", "launch__occupancy_limit_blocks",
    "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps",
    "sm__maximum_warps_avg_per_active_cycle", "sm__maximum_warps_per_active_cycle_pct",
    "sm__warps_active.avg.per_cycle_active",
]


def read_capture(path, arm):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        fields, units, row = csv.reader(stream)
    record = dict(zip(fields, row, strict=True))
    if not re.search(KERNEL[arm] + TEMPL, record["Kernel Name"]):
        raise ValueError(f"Unexpected kernel: {record['Kernel Name']}")
    for field, expected in [("Grid Size", (6144, 1, 1)), ("Block Size", (32, 4, 1))]:
        if tuple(map(int, re.findall(r"\d+", record[field]))) != expected:
            raise ValueError(f"Unexpected {field}: {record[field]}")
    values = {name: float(record[name].replace(",", "")) for name in METRICS + OCCUPANCY}
    return record["Kernel Name"], values, dict(zip(fields, units, strict=True))


def capture(round_id, arm):
    stem = DEST / f"round-{round_id}-{arm}"
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm",
         "--format=csv,noheader,nounits"], text=True).strip()
    cmd = [str(NCU), "--profile-from-start", "off", "--kernel-name-base", "demangled",
           "-k", "regex:" + KERNEL[arm] + TEMPL, "--launch-count", "1",
           "--clock-control", "none", "--cache-control", "none",
           "--replay-mode", "application", "--app-replay-mode", "strict",
           "--app-replay-match", "grid", "--section", "Occupancy", "--metrics", ",".join(METRICS),
           "-f", "-o", str(stem), str(BIN / "measure.exe"), MODELS[arm],
           str(DATA / "tokens.txt"), str(DATA), arm, "ncu", str(round_id)]
    stem.with_suffix(".json").write_text(json.dumps({"pre_util_mem_MHz": gpu, "command": cmd}, indent=2))
    print(f"Starting {stem.name}, GPU {gpu}", flush=True)
    log_path = stem.with_suffix(".log")
    with log_path.open("wb") as log:
        proc = subprocess.run(cmd, cwd=BIN, env=environment(graphs=False, bin_dir=BIN),
                              stdout=log, stderr=log)
    messages = [line for line in log_path.read_text(errors="replace").splitlines() if "==ERROR==" in line]
    if proc.returncode or messages:
        raise RuntimeError(f"{stem.name}: exit {proc.returncode}; {messages[-3:]}; see {log_path}")
    report, = DEST.glob(stem.name + ".ncu-rep*")
    raw = stem.with_suffix(".csv")
    with raw.open("wb") as output:
        subprocess.run([str(NCU), "--import", str(report), "--page", "raw", "--csv",
                        "--print-units", "base"], stdout=output, check=True)
    _, values, _ = read_capture(raw, arm)
    print(f"Finished {stem.name}: {values['gpu__time_duration.sum']} ns", flush=True)


def summarize():
    rows = []
    for round_id, order in enumerate(ORDERS, 1):
        for arm in order:
            path = DEST / f"round-{round_id}-{arm}.csv"
            _, values, units = read_capture(path, arm)
            if units["gpu__time_duration.sum"] != "ns" or units["dram__bytes_read.sum"] != "byte":
                raise ValueError(f"Expected base units in {path}")
            duration = values["gpu__time_duration.sum"]
            pre_gpu = json.loads(path.with_suffix(".json").read_text())["pre_util_mem_MHz"]
            rows.append(dict(round=round_id, arm=arm, prelaunch_gpu=pre_gpu,
                             duration_us=duration / 1000,
                             dram_read_MiB=values["dram__bytes_read.sum"] / 2**20,
                             dram_read_GB_s=values["dram__bytes_read.sum"] / duration,
                             **values))
    medians = {arm: {field: median(row[field] for row in rows if row["arm"] == arm)
                     for field in rows[0] if field not in ("round", "arm", "prelaunch_gpu")}
               for arm in "DE"}
    reference = json.loads((OUT / "results.json").read_text())
    summary = dict(model=reference["model"], hardware=reference["hardware"], prefix_tokens=64,
                   decode_step=1, decode_batch=1, kv_type="F16", layer=0,
                   kernel={a: KERNEL[a] for a in "DE"}, grid=[6144, 1, 1], block=[32, 4, 1],
                   cuda_graphs=False, replay="application", cache_control="none", clock_control="none",
                   order=ORDERS, input_sha256=reference["input_sha256"],
                   sidecar_sha256=reference["sidecar_sha256"], dll_sha256=sha(BIN / "ggml-cuda.dll"),
                   units={name: units[name] for name in METRICS + OCCUPANCY},
                   medians=medians, rounds=rows)
    (OUT / "ncu-de-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary-only"]:
        summarize()
        sys.exit(0)
    if sys.argv[1:]:
        sys.exit("Usage: profile_de.py [--summary-only]")
    reference = json.loads((OUT / "results.json").read_text())
    DATA.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copyfile(OUT.parents[1]/"fixtures/ffn-64-plus-16.tokens", DATA/"tokens.txt")
    for path, key in [(DATA / "tokens.txt", "input_sha256"),
                      (WORK.parent / "r1-ffn-sparse2" / "residuals.bin", "sidecar_sha256")]:
        if sha(path) != reference[key]:
            raise RuntimeError(f"Fixture changed: {path}")
    DEST.mkdir(parents=True, exist_ok=True)
    for round_id, order in enumerate(ORDERS, 1):
        for arm in order:
            capture(round_id, arm)
    summarize()
