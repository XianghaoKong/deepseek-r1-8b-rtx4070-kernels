"""Replay saved decode activations on sampled FFN rows with two corrections per block."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
WORK = ROOT / "work/r1-ffn-q3k"
sys.path.insert(0, str(ROOT / "work/r1-fusion-b12734/llama.cpp/gguf-py"))
import gguf


def weights(layer, op, shard, rows):
    stem = f"blk.{layer}.ffn_{op}.{shard}"
    source = np.memmap(WORK / "source" / (stem+".bf16"), mode="r", dtype="<u2", shape=(2048,4096))
    packed = np.memmap(WORK / "quant" / (stem+".q3"), mode="r", dtype="u1", shape=(2048,1760))
    ref = (source[rows].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    base = gguf.dequantize(np.ascontiguousarray(packed[rows]), gguf.GGMLQuantizationType.Q3_K).astype(np.float64)
    error = (ref-base).reshape(-1,256)
    indices = np.argpartition(np.abs(error),-2,axis=1)[:,-2:].astype(np.uint8)
    corrections = np.take_along_axis(error,indices,axis=1).astype(np.float16)
    assert indices.nbytes + corrections.nbytes == len(error)*6
    fixed = base.copy().reshape(-1,256)
    values = np.take_along_axis(fixed,indices,axis=1) + corrections.astype(np.float64)
    np.put_along_axis(fixed,indices,values,axis=1)
    return ref, base, fixed.reshape(base.shape)


def main():
    rng = np.random.default_rng(4070)
    inputs = np.fromfile(WORK/"data/input-A.f32", dtype="<f4").reshape(16,36,4096)
    assert np.isfinite(inputs).all()
    energy = np.zeros((36,3))
    weight_energy = np.zeros(3)
    count = 0
    for layer in range(36):
        x = np.ascontiguousarray(inputs[:,layer,:].T, dtype=np.float64)
        for shard in range(6):
            rows = np.sort(rng.choice(2048,64,replace=False))
            projections = []
            for op in ("gate","up"):
                ref, base, fixed = weights(layer,op,shard,rows)
                weight_energy += [np.sum(ref**2), np.sum((base-ref)**2), np.sum((fixed-ref)**2)]
                projections.append([w@x for w in (ref,base,fixed)])
            gate, up = projections
            # FP64 accumulation and SiLU isolate the change in weight representation.
            outputs = [g*np.exp(-np.logaddexp(0.,-g))*u for g,u in zip(gate,up)]
            assert all(np.isfinite(v).all() for v in outputs)
            ref, base, fixed = outputs
            energy[layer] += [np.sum(ref**2), np.sum((base-ref)**2), np.sum((fixed-ref)**2)]
            count += ref.size
    total = energy.sum(axis=0)
    assert count == 221184
    result = {
        "model":"DeepSeek-R1-0528-Qwen3-8B", "reference_weights":"official BF16",
        "input":"same saved FP32 FFN inputs from Q4_K baseline", "accumulation":"FP64 CPU",
        "seed":4070, "layers":36, "decode_positions":16, "sampled_rows_per_layer":384,
        "total_rows_per_layer":12288, "swiGLU_outputs":count,
        "block_weights":256, "packed_bytes_baseline":110, "packed_bytes_corrected":116,
        "output_relative_l2_q3":float(np.sqrt(total[1]/total[0])),
        "output_relative_l2_corrected":float(np.sqrt(total[2]/total[0])),
        "output_error_relative_reduction":float(1-np.sqrt(total[2]/total[1])),
        "layers_with_lower_output_error":int(np.sum(energy[:,2]<energy[:,1])),
        "weight_relative_l2_q3":float(np.sqrt(weight_energy[1]/weight_energy[0])),
        "weight_relative_l2_corrected":float(np.sqrt(weight_energy[2]/weight_energy[0]))
    }
    (OUT/"sparse-replay.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
