"""Prepare the 6-byte sidecar and a BF16-up/gate-only reference GGUF."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/"work/r1-ffn-q3k"
WORK = ROOT/"work/r1-ffn-sparse2"
sys.path.insert(0, str(ROOT/"work/r1-fusion-b12734/llama.cpp/gguf-py"))
import gguf

TYPES = ("up","gate")
LAYERS, ROWS, K = 36, 12288, 4096
SLOTS = 32
SIZE = LAYERS*2*ROWS*SLOTS
INFO = json.loads((OLD/"verified-tensors.json").read_text())
REFERENCE = WORK/"R1-up-gate-BF16-reference.gguf"
SIDECAR = WORK/"residuals.bin"


def sidecar():
    temp = SIDECAR.with_suffix(".building")
    with temp.open("wb") as fp:
        fp.truncate(3*SIZE)
    shape=(LAYERS,2,ROWS,SLOTS)
    pos=np.memmap(temp,mode="r+",dtype=np.uint8,shape=shape)
    val=np.memmap(temp,mode="r+",offset=SIZE,dtype="<f2",shape=shape)
    def fill(args):
        layer,opid=args
        stem=f"blk.{layer}.ffn_{TYPES[opid]}"
        digest=hashlib.sha256()
        for part in range(6):
            src=np.memmap(OLD/"source"/f"{stem}.{part}.bf16",mode="r",dtype="<u2",shape=(2048,K))
            q=np.memmap(OLD/"quant"/f"{stem}.{part}.q3",mode="r",dtype="u1",shape=(2048,1760))
            digest.update(q)
            for lo in range(0,2048,128):
                r=slice(lo,lo+128)
                official=(src[r].astype("u4")<<16).view("f4").astype("f8")
                decoded=gguf.dequantize(q[r],gguf.GGMLQuantizationType.Q3_K)
                error=(official-decoded).reshape(-1,256)
                indices=np.sort(np.argpartition(np.abs(error),-2,axis=1)[:,-2:],axis=1)
                correction=np.take_along_axis(error,indices,axis=1).astype("<f2")
                assert np.all(indices[:,0]<indices[:,1]) and np.isfinite(correction).all()
                to=slice(2048*part+lo,2048*part+lo+128)
                pos[layer,opid,to]=indices.reshape(-1,SLOTS)
                val[layer,opid,to]=correction.reshape(-1,SLOTS)
        assert digest.hexdigest()==INFO["sha256_by_tensor"][stem+".weight"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,_ in enumerate(pool.map(fill,((l,o) for l in range(LAYERS) for o in range(2))),1):
            if n%12==0: print("Sidecar tensors",n,"/72",flush=True)
    pos.flush()
    val.flush()
    del pos,val
    os.replace(temp,SIDECAR)
    with SIDECAR.open("rb") as fp:
        checksum=hashlib.file_digest(fp,"sha256").hexdigest()
    (WORK/"sidecar.json").write_text(json.dumps(dict(bytes=3*SIZE,sha256=checksum,blocks=SIZE//2,
        corrections=SIZE,layer_order=list(TYPES),block_size=256),indent=2)+"\n")


def bf16_reference():
    original=gguf.GGUFReader(INFO["model"])
    header=bytearray(original.data[:original.data_offset])
    target={f"blk.{layer}.ffn_{op}.weight" for layer in range(LAYERS) for op in TYPES}
    temp=REFERENCE.with_suffix(".building")
    expected={}
    with temp.open("wb") as fp:
        fp.write(header)
        for t in sorted(original.tensors,key=lambda item:item.data_offset):
            offset=fp.tell()-original.data_offset
            assert offset%original.alignment==0
            field=t.field.offset+sum(part.nbytes for part in t.field.parts[:4])
            assert struct.unpack_from("<IQ",header,field)==(int(t.tensor_type),t.data_offset-original.data_offset)
            if t.name in target:
                assert t.tensor_type==gguf.GGMLQuantizationType.Q3_K and t.shape.tolist()==[K,ROWS]
                fmt=gguf.GGMLQuantizationType.BF16
                digest=hashlib.sha256()
                for part in range(6):
                    chunk=(OLD/"source"/f"{t.name.removesuffix('.weight')}.{part}.bf16").read_bytes()
                    assert len(chunk)==2048*K*2
                    fp.write(chunk)
                    digest.update(chunk)
                expected[t.name]=digest.hexdigest()
            else:
                fmt=t.tensor_type
                fp.write(memoryview(t.data).cast("B"))
                expected[t.name]=INFO["sha256_by_tensor"][t.name]
            struct.pack_into("<IQ",header,field,int(fmt),offset)
            fp.write(bytes((-fp.tell())%original.alignment))
        fp.seek(0)
        fp.write(header)
    verify=gguf.GGUFReader(temp)
    assert len(verify.tensors)==399
    for t in verify.tensors:
        assert hashlib.sha256(memoryview(t.data).cast("B")).hexdigest()==expected[t.name],t.name
    del verify,t
    import gc
    gc.collect()
    os.replace(temp,REFERENCE)
    print("Verified BF16 reference",REFERENCE.stat().st_size,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("sidecar","reference"))
    args=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    (sidecar if args.task=="sidecar" else bf16_reference)()
