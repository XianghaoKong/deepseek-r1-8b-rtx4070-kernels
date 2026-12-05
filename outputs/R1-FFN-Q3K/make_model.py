"""Build a surgical GGUF and verify target and non-target tensor bytes."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import sys

import numpy as np
from fetch import ROOT, SOURCE, WORK, REV, CHUNK, main as fetch_weights

BASE = ROOT / "work/r1-fusion-b12734"
sys.path.insert(0, str(BASE/"llama.cpp/gguf-py"))
import gguf

OUT = Path(__file__).resolve().parent
QUANT = WORK/"quant"
MODEL = WORK/"DeepSeek-R1-0528-Qwen3-8B-up-gate-Q3_K.gguf"
pattern = re.compile(r"blk\.(\d+)\.ffn_(up|gate)\.weight")
targets = {f"blk.{i}.ffn_{p}.weight" for i in range(36) for p in ("up", "gate")}
COLUMNS = 4096
ROWS = 2048
NBYTES = ROWS*COLUMNS//256*110


def stock():
    folder = Path(os.environ.get("OLLAMA_MODELS", Path.home()/".ollama/models"))
    manifest = json.loads((folder/"manifests/registry.ollama.ai/library/deepseek-r1/8b").read_text())
    digest, = [item["digest"] for item in manifest["layers"] if item["mediaType"] == "application/vnd.ollama.image.model"]
    assert digest == "sha256:e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d"
    return folder/"blobs"/digest.replace(":", "-")


def quantize():
    QUANT.mkdir(exist_ok=True, parents=True)
    lib = ct.CDLL(str(BASE/"build-ninja/bin/ggml-base.dll"))
    quant = lib.ggml_quantize_chunk
    quant.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
    quant.restype = ct.c_size_t
    lib.ggml_quantize_init(11)
    def one(p):
        bf = np.fromfile(p, dtype="<u2")
        assert bf.size == ROWS*COLUMNS
        x = bf.astype(np.uint32)
        x <<= 16
        floats = x.view(np.float32)
        assert np.isfinite(floats).all()
        buf = np.empty(NBYTES, dtype=np.uint8)
        assert quant(11, floats.ctypes.data, buf.ctypes.data, 0, ROWS, COLUMNS, None) == NBYTES
        filename = QUANT/p.with_suffix(".q3").name
        temp = filename.with_suffix(".part")
        buf.tofile(temp)
        temp.replace(filename)
    pending = []
    for name in sorted(targets):
        for i in range(6):
            stem = f"{name.removesuffix('.weight')}.{i}"
            cached = QUANT/(stem+".q3")
            if not cached.is_file() or cached.stat().st_size != NBYTES:
                pending.append(SOURCE/(stem+".bf16"))
    if any(not p.is_file() or p.stat().st_size != CHUNK for p in pending):
        fetch_weights()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, _ in enumerate(pool.map(one, pending), start=433-len(pending)):
            if n % 24 == 0:
                print(f"Quantized {n}/432 chunks", flush=True)


def build():
    source = gguf.GGUFReader(stock())
    header = bytearray(source.data[:source.data_offset])
    tensors = sorted(source.tensors, key=lambda t: t.data_offset)
    assert len(tensors) == 399 and {t.name for t in tensors if pattern.fullmatch(t.name)} == targets
    temp = MODEL.with_suffix(".building")
    records = {}
    with temp.open("wb") as fp:
        fp.write(header)
        for t in tensors:
            name = t.name
            offset = fp.tell() - source.data_offset
            assert offset % source.alignment == 0
            type_field = t.field.offset + sum(part.nbytes for part in t.field.parts[:4])
            assert struct.unpack_from("<IQ", header, type_field) == (int(t.tensor_type), t.data_offset-source.data_offset)
            curr = sha256()
            if name in targets:
                assert t.tensor_type == gguf.GGMLQuantizationType.Q4_K and t.shape.tolist() == [4096,12288]
                qtype = 11
                for i in range(6):
                    data = (QUANT/f"{name.removesuffix('.weight')}.{i}.q3").read_bytes()
                    assert len(data) == NBYTES
                    curr.update(data)
                    fp.write(data)
            else:
                qtype = int(t.tensor_type)
                data = memoryview(t.data).cast("B")
                curr.update(data)
                fp.write(data)
            struct.pack_into("<IQ", header, type_field, qtype, offset)
            records[name] = curr.hexdigest()
            fp.write(bytes((-fp.tell()) % source.alignment))
        fp.seek(0)
        fp.write(header)
    result = gguf.GGUFReader(temp)
    assert len(result.tensors) == len(source.tensors)
    for t in result.tensors:
        assert sha256(memoryview(t.data).cast("B")).hexdigest() == records[t.name], t.name
    assert temp.stat().st_size == stock().stat().st_size - 459*1024**2
    del result, t
    import gc
    gc.collect()
    temp.replace(MODEL)
    info = dict(revision=REV, source_format="BF16", calibration="stock ggml Q3_K without an importance matrix",
                baseline=str(stock()), model=str(MODEL), target_tensors=72, identical_other_tensors=327,
                stock_bytes=stock().stat().st_size, candidate_bytes=MODEL.stat().st_size,
                sha256_by_tensor=records)
    (WORK/"verified-tensors.json").write_text(json.dumps(info, indent=2))
    print(f"Verified 399 tensors, 459 MiB smaller: {MODEL}", flush=True)


if __name__ == "__main__":
    quantize()
    build()
