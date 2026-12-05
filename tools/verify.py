"""Recompute the published comparisons from the checked-in measurements."""
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def read_json(path):
    return path.read_text(encoding="utf-8-sig")


def dataset(folder, file):
    with (OUT / folder / file).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(s):
    return float(s.replace(",", ""))


def check(got, expected, name, tolerance=1e-6):
    if not isclose(got, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{name}: expected {expected}, got {got}")


def decode_rounds(folder, name, expected_arms, repeats):
    rows = dataset(folder, name)
    by_round = defaultdict(dict)
    for row in rows:
        key = (int(row["round"]), row["arm"])
        step = int(row["step"])
        if step in by_round[key]:
            raise ValueError(f"{folder}: duplicate {key}, step {step}")
        by_round[key][step] = float(row["ms"])
    expected = {(r, a) for r in range(1, repeats + 1) for a in expected_arms}
    if set(by_round) != expected:
        raise ValueError(f"{folder}: missing or unexpected measurement group")
    for key, steps in by_round.items():
        if set(steps) != set(range(1, 17)) or min(steps.values()) <= 0:
            raise ValueError(f"{folder}: incomplete 16-token window {key}")
    speeds = {k: 16000 / sum(s.values()) for k, s in by_round.items()}
    return speeds, {arm: median(v for (r, a), v in speeds.items() if a == arm) for arm in expected_arms}


def setup():
    env = json.loads(read_json(ROOT / "configs/environment.json"))
    stages = json.loads(read_json(ROOT / "configs/experiments.json"))
    for stage in stages:
        for name in stage["source"] + stage["data"] + [f"experiments/{stage['id']}/README.md"]:
            if not (ROOT / name).is_file():
                raise FileNotFoundError(name)
    fixture = (ROOT / env["ffn_fixture"]).read_bytes()
    if hashlib.sha256(fixture).hexdigest() != env["ffn_fixture_sha256"] or len(fixture.split()) != 80:
        raise ValueError("Incorrect FFN token fixture")
    manifest = json.loads(read_json(ROOT / "configs/ollama-manifest.json"))
    model, = [v for v in manifest["layers"] if v["mediaType"] == "application/vnd.ollama.image.model"]
    if model["digest"] != "sha256:" + env["ollama_model_sha256"]:
        raise ValueError("Model configuration mismatch")


def hotspot():
    folder = "R1-warp-ab"
    pairs = dataset(folder, "layer-pairs.csv")
    if not pairs or any(r["up"].replace("ffn_up", "ffn_gate") != r["gate"] or
                        r["grid"] != "12288,1,1" or r["block"] != "32,4,1" for r in pairs):
        raise ValueError("Layer or launch mismatch")
    kernels = [r for r in dataset(folder, "matvec-counters.csv") if r["Grid Size"] == "(12288, 1, 1)"]
    traffic = median(number(r["gpu__time_duration.sum"]) * number(r["dram__bytes.sum.per_second"])
                     / 1e9 / 2**20 for r in kernels)
    weights = 2 * 4096 * 12288 * 144 / 256 / 2**20
    print(f"01  Q4_K up/gate: {weights:.2f} MiB of weights, {traffic:.2f} MiB measured DRAM read + write")


def small_operators():
    rows = dataset("R1-FlashInfer-RMSNorm", "decode-runs.csv")
    ref = json.loads(read_json(OUT / "R1-FlashInfer-RMSNorm/results.json"))
    for arm in "AFM":
        check(median(float(r["mean_ms_per_token"]) for r in rows if r["variant"] == arm),
              ref["decode"][arm]["medianRunMs"], "RMSNorm " + arm)
    fused = dataset("R1-FlashInfer-Residual", "model-speed.csv")
    if {r["variant"] for r in fused} != set("AFMNH"):
        raise ValueError("Residual RMSNorm variants missing")
    graph = dataset("R1-QK-Quantization", "graph-kernels.csv")
    for arm, count in [("A", 181), ("B", 145)]:
        values = [int(r["quantize_q8_1"]) for r in graph if r["variant"] == arm]
        if not values or set(values) != {count}:
            raise ValueError("Unexpected Q/K quantization count")
    pairs = dataset("R1-QK-RealPrompts", "paired.csv")
    for question in ("block", "nsight"):
        group = [r for r in pairs if r["question"] == question]
        if len(group) != 6 or not all(r["identical_ids"] == "true" for r in group):
            raise ValueError("Real prompt output mismatch")
        print(f"02  Q/K reuse, {question}: {median(float(r['A_minus_B_tpot_us']) for r in group):.2f} us/token saved")


def attention():
    folder = "R1-8K-KV-F16-vs-Q8_0"
    mem = dataset(folder, "memory-rounds.csv")
    mib = {fmt: median(float(r["process_decode_mib"]) for r in mem if r["format"] == fmt)
           for fmt in ("f16", "q8_0")}
    check(mib["f16"] - mib["q8_0"], 600, "KV bytes")
    speed = median(float(r["tpot_ms_change_pct"]) for r in dataset(folder, "speed-paired.csv"))
    split = median(float(r["tpot_reduction_pct"]) for r in dataset("R1-8K-Attention-Splits", "paired-rounds.csv") if r["split"] == "8")
    changes = sum(r["top1_match"] == "false" for r in dataset(folder, "precision-steps.csv") if r["stage"] == "decode")
    check(changes, 2, "Q8_0 top-1 changes")
    print(f"03  8 vs 17 splits: {split:.2f}% TPOT saved; Q8_0 vs F16: {speed:+.2f}% TPOT, {mib['f16']-mib['q8_0']:.0f} MiB saved")


def compression():
    folder = "R1-FFN-Q3K"
    _, throughput = decode_rounds(folder, "speed-steps.csv", "AB", 8)
    ref = json.loads(read_json(OUT / folder / "results.json"))
    for a in "AB":
        check(throughput[a], ref["speed"]["arms"][a]["tok_s"], "Q3_K speed")
    changes = sum(r["top1_equal"].lower() == "false" for r in dataset(folder, "logits-precision.csv") if int(r["decode_step"]) > 0)
    check(changes, 7, "Q3_K top-1 changes")
    wide = dataset("R1-FFN-Wide","trace-rounds.csv")
    wide_ref = json.loads(read_json(OUT / "R1-FFN-Wide/results.json"))
    for arm in "ABC":
        check(median(float(r["ffn_ms"]) for r in wide if r["mode"]==arm),
              wide_ref["timing"][arm]["ffn_ms"], "Wide load " + arm)
    print(f"04  FFN Q4_K -> Q3_K: {throughput['A']:.2f} -> {throughput['B']:.2f} tok/s; {changes}/16 top-1 changes")


def sparse():
    folder = "R1-FFN-Sparse-2"
    _, speeds = decode_rounds(folder, "interleaved-steps.csv", "ABC", 12)
    ref = json.loads(read_json(OUT / folder / "results.json"))
    for a in "ABC":
        check(speeds[a],ref["interleaved"]["arms"][a]["tok_s"], "Sparse " + a)
    warp = dataset("R1-FFN-Warp4", "layer0-rounds.csv")
    barrier = {a: median(float(r["barrier_pct"]) for r in warp if r["arm"] == a) for a in "CD"}
    print(f"05  C -> D barrier stall: {barrier['C']:.2f}% -> {barrier['D']:.2f}%")


def prefetch():
    folder = "R1-FFN-Early"
    paired, through = decode_rounds(folder, "interleaved-steps.csv", "BDE", 12)
    ref = json.loads(read_json(OUT / folder / "results.json"))
    for arm in "BDE":
        check(through[arm], ref["interleaved"]["arms"][arm]["tok_s"], "Final " + arm)
    gain = [100*(paired[r,"E"]/paired[r,"B"]-1) for r in range(1,13)]
    if min(gain) <= 0 or any(ref["precision"]["pairwise"][pair][field]["different_float32_bits"]
                          for pair in ("D_vs_B","E_vs_B","E_vs_D") for field in ("operator","logits")):
        raise ValueError("Final speed/precision record mismatch")
    ncu = dataset(folder, "ncu-rounds.csv")
    archive = json.loads(read_json(OUT / folder / "ncu-de-summary.json"))
    if [(int(r["round"]),r["arm"]) for r in ncu] != [(i,a) for i,o in enumerate(archive["order"],1) for a in o]:
        raise ValueError("NCU round/order mismatch")
    for arm in "DE":
        group = [r for r in ncu if r["arm"] == arm]
        for name in archive["units"]:
            check(median(number(r[name]) for r in group), archive["medians"][arm][name], name)
    d,e = [archive["medians"][arm] for arm in "DE"]
    print(f"06  B/D/E: {through['B']:.2f} / {through['D']:.2f} / {through['E']:.2f} tok/s; paired E vs B {median(gain):+.2f}%")
    print(f"    D/E layer 0: {d['duration_us']:.3f} / {e['duration_us']:.3f} us; registers allocated {d['launch__registers_per_thread_allocated']:.0f} / {e['launch__registers_per_thread_allocated']:.0f}")


if __name__ == "__main__":
    setup()
    hotspot()
    small_operators()
    attention()
    compression()
    sparse()
    prefetch()
