"""Independently replay sampled GPU outputs from BF16, Q3 bytes, and input activations."""
import json
import sys
import numpy as np
from run import DATA, OLD, OUT, ROOT, WORK

sys.path.insert(0,str(ROOT/"work/r1-fusion-b12734/llama.cpp/gguf-py"))
import gguf


def main():
    shape=(36,2,12288,32)
    full=int(np.prod(shape))
    pos=np.memmap(WORK/"residuals.bin",mode="r",dtype="u1",shape=shape)
    val=np.memmap(WORK/"residuals.bin",mode="r",dtype="<f2",shape=shape,offset=full)
    x=np.memmap(DATA/"input-A.f32",mode="r",dtype="<f4",shape=(16,36,4096))
    gpu={a:np.memmap(DATA/f"operator-{a}.f32",mode="r",dtype="<f4",shape=(16,36,12288)) for a in "ABC"}
    stats={a:np.zeros(3) for a in "ABC"}
    off=np.arange(16)*256
    rng=np.random.default_rng(4070)
    count=0
    for layer in range(36):
        activation=x[:,layer].copy()
        blocks=activation.reshape(16,128,32)
        scale=np.abs(blocks).max(axis=2,keepdims=True)/np.float32(127.)
        divided=np.divide(blocks,scale,out=np.zeros_like(blocks),where=scale!=0)
        quantized=np.copysign(np.floor(np.abs(divided)+np.float32(.5)),divided).astype(np.int16)
        effective=(quantized.astype("f8")*scale.astype("f2").astype("f8")).reshape(16,-1)
        for part in range(6):
            rows=np.sort(rng.choice(2048,2,replace=False))
            global_rows=rows+part*2048
            projections=[]
            for i,op in enumerate(("up","gate")):
                stem=f"blk.{layer}.ffn_{op}.{part}"
                q=np.memmap(OLD/"quant"/(stem+".q3"),mode="r",dtype="u1",shape=(2048,1760))[rows]
                b=np.memmap(OLD/"source"/(stem+".bf16"),mode="r",dtype="<u2",shape=(2048,4096))[rows]
                w=gguf.dequantize(q,gguf.GGMLQuantizationType.Q3_K).astype("f8")
                e=(((b.astype("u4")<<16).view("f4")).astype("f8")-w).reshape(2,16,256)
                idx=pos[layer,i,global_rows,:].reshape(2,16,2)
                dv=val[layer,i,global_rows,:].reshape(2,16,2)
                selected=np.take_along_axis(e,idx,axis=2)
                assert np.all(idx[:,:,0]<idx[:,:,1])
                np.testing.assert_array_equal(np.sort(np.abs(selected),axis=2),np.partition(np.abs(e),-2,axis=2)[:,:,-2:])
                np.testing.assert_array_equal(selected.astype("f2").view("u2"),dv.view("u2"))
                base=np.einsum("tk,rk->tr",effective,w)
                global_cols=(idx.astype("i4")+off[None,:,None]).reshape(2,32)
                delta=np.sum(activation[:,global_cols].astype("f8")*dv.reshape(2,32).astype("f8"),axis=2)
                projections.append((base,base+delta))
            for arm in "ABC":
                i=int(arm!="A")
                up=projections[0][i]
                gate=projections[1][i]
                value=up*gate*np.exp(-np.logaddexp(0.,-gate))
                d=value-gpu[arm][:,layer,:][:,global_rows]
                stats[arm][0]+=np.sum(d*d)
                stats[arm][1]+=np.sum(value*value)
                stats[arm][2]=max(stats[arm][2],np.abs(d).max())
            count+=16*len(rows)
    result={a:dict(relative_l2=float((err/ref)**.5),max_abs=float(mx)) for a,(err,ref,mx) in stats.items()}
    assert max(row["relative_l2"] for row in result.values())<0.002
    summary=dict(output_values_per_arm=count,checked_weight_blocks=36*2*6*2*16,cpu_vs_cuda=result)
    (OUT/"math-check.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__": main()
