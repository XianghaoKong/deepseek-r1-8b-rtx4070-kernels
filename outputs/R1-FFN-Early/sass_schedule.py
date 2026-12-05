"""Verify that the measured DLL contains this fatbin and inspect its SM89 instructions."""
import csv
import hashlib
import mmap
import os
import re
import struct
import subprocess

from prepare_early import OLD, OUT, ROOT, WORK


def linked_fatbin(obj,library):
    data=obj.read_bytes()
    machine,count=struct.unpack_from("<HH",data)
    assert machine==0x8664
    first=20+struct.unpack_from("<H",data,16)[0]
    bundles=[]
    for i in range(count):
        size,offset=struct.unpack_from("<II",data,first+40*i+16)
        if size<16 or data[offset:offset+4]!=bytes.fromhex("50ed55ba"): continue
        header,length=struct.unpack_from("<HQ",data,offset+6)
        assert 16<=header<=size and header+length<=size
        bundles.append(data[offset:offset+header+length])
    bundle,=bundles
    with library.open("rb") as fp, mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as dll:
        location=dll.find(bundle)
    assert location>=0, "Compiled device code is absent from the DLL used in the trial"
    return dict(bytes=len(bundle),sha256=hashlib.sha256(bundle).hexdigest(),dll_offset=location)


def read_kernels(obj):
    tools=ROOT/"work/r1-flashinfer"
    cuobjdump=next(tools.glob("cuda_cuobjdump-*/bin/cuobjdump.exe"))
    nvdisasm=next(tools.glob("cuda_nvdisasm-*/bin/nvdisasm.exe"))
    env=os.environ.copy()
    env["PATH"]=os.pathsep.join((str(nvdisasm.parent),env["PATH"]))
    def dump(*args):
        return subprocess.check_output([str(cuobjdump),*args,str(obj)],env=env,text=True)
    resources=dump("--dump-resource-usage")
    line_re=re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;")
    result={}
    targets={"B":"mul_mat_vec_q","D":"mul_mat_vec_q_residual_warp4","E":"mul_mat_vec_q_residual_early"}
    for arm,name in targets.items():
        hits=re.findall(r"Function (\S*"+name+r"IL9ggml_type11ELi1ELb1ELb0ELb0E\S*):\s*\n([^\n]+)",resources)
        if not hits and arm=="E" and obj.parent==OLD: continue
        (symbol,desc),=hits
        sass=dump("--dump-sass","--function",symbol)
        ops=[(int(m[1],16),m[2]) for l in sass.splitlines() if (m:=line_re.match(l))]
        assert ops
        result[arm]=dict(ops=ops,resources={k:int(v) for k,v in re.findall(r"(REG|STACK|SHARED|LOCAL):(\d+)",desc)})
    return result


def examine():
    new=read_kernels(WORK/"mmvq.obj")
    old=read_kernels(OLD/"mmvq.obj")
    summary=dict(linked_fatbin=linked_fatbin(WORK/"mmvq.obj",WORK/"bin/ggml-cuda.dll"),
                 control_sass_matches_previous={a:old[a]["ops"]==new[a]["ops"] for a in "BD"},
                 resources={a:s["resources"] for a,s in new.items()},schedules={})
    lines=[]
    for arm in "DE":
        ops=new[arm]["ops"]
        barrier=next(i for i,(_,s) in enumerate(ops) if "BAR.SYNC" in s)
        main=[s for _,s in ops[:barrier]]
        position,=[i for i,s in enumerate(main) if re.search(r"\bLDG\.E\.U8 ",s)]
        # The Q3 packed data uses different load widths; the only stand-alone
        # 32-bit untyped load here uses the last kernel argument (sparse_input).
        gather,=[i for i,s in enumerate(main) if re.search(r"\bLDG\.E R\d+,",s)]
        assert any("c[0x0][0x240]" in s for s in main[max(0,gather-12):gather])
        coeff,=[i for i in range(position+1,min(gather,position+64)) if "LDG.E.U16 " in main[i]]
        loaded=re.search(r"LDG\.E (R\d+),",main[gather])[1]
        use=next(i for i in range(gather+1,barrier) if re.search(r"\b"+loaded+r"\b",main[i]))
        assert "FMUL" in main[use] and loaded in main[use].split(",",1)[1]
        dots=[i for i,s in enumerate(main) if "IDP.4A." in s]
        order=[("residual_index",position),("residual_coefficient",coeff),("activation_load",gather),
               ("first_q3_dot_site",dots[0]),("last_q3_dot_site",dots[-1]),("activation_first_use",use),("block_barrier",barrier)]
        if arm=="D": assert dots[-1]<position<coeff<gather<use<barrier
        else: assert position<coeff<gather<dots[0]<=dots[-1]<use<barrier
        summary["schedules"][arm]=dict(activation_register=loaded,
            static_dot_sites_between_gather_and_use=sum(gather<i<use for i in dots),
            static_instructions_between_gather_and_use=use-gather-1,
            offsets={k:hex(ops[i][0]) for k,i in order})
        for label,i in sorted(order,key=lambda pair:pair[1]):
            lines.append(dict(arm=arm,landmark=label,offset=hex(ops[i][0]),instruction=ops[i][1]))
    with (OUT/"sass-order.csv").open("w",encoding="utf-8",newline="") as fp:
        wr=csv.DictWriter(fp,fieldnames=list(lines[0]));wr.writeheader();wr.writerows(lines)
    return summary


if __name__=="__main__":
    import json
    print(json.dumps(examine(),indent=2))
