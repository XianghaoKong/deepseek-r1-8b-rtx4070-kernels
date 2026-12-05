"""Add the D specialization to the B/C sources used in the prior experiment."""
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = ROOT/"work/r1-ffn-sparse2"
CORE = OUT.parent/"R1-FFN-Sparse-2"
WORK = ROOT/"work/r1-ffn-warp4"


def once(text, old, new):
    if text.count(old)!=1: raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def prepare():
    WORK.mkdir(exist_ok=True,parents=True)
    header=(CORE/"residual.cuh").read_text(encoding="utf-8")
    header=once(header,"mode != 'B' && mode != 'C'", "mode != 'B' && mode != 'C' && mode != 'D'")
    header=once(header,"mode == 'A' || mode == 'B' || mode == 'C'", "mode == 'A' || mode == 'B' || mode == 'C' || mode == 'D'")
    (WORK/"residual.cuh").write_text(header,encoding="utf-8")

    text=(OLD/"mmvq.cu").read_text(encoding="utf-8")
    text=once(text,'#include "residual.cuh"','#include "residual.cuh"\n#include "warp4.cuh"')
    func=text.index("static __global__ void mul_mat_vec_q_residual(")
    begin=text.rindex("template <",0,func)
    end=text.index("// Dedicated MoE multi-token kernel.",func)
    d=once(text[begin:end],"void mul_mat_vec_q_residual(","void mul_mat_vec_q_residual_warp4(")
    c_work="""    __shared__ float2 corrections[rows_per_cuda_block];
    if (threadIdx.y < rows_per_cuda_block) {
        float2 v = r1_row_correction(residual,sparse_input,row0+threadIdx.y,threadIdx.x);
        if (threadIdx.x == 0) corrections[threadIdx.y] = v;
    }"""
    d=once(d,c_work,"""#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    static_assert(warp_size == 32 && nwarps == 4 && rows_per_cuda_block == 2);
#endif
    __shared__ float corrections[2][2];
    r1_warp4_correct(residual,sparse_input,row0,corrections);""")
    d=once(d,"corrections[i].x","corrections[i][0]")
    d=once(d,"corrections[i].y","corrections[i][1]")
    text=text[:end]+d+text[end:]
    start=text.index("            ggml_cuda_kernel_launch(mul_mat_vec_q_residual<")
    stop=text.index(";",start)+1
    launch=text[start:stop].replace("mul_mat_vec_q_residual<","mul_mat_vec_q_residual_warp4<")
    text=text[:start]+"                    if (r1_mode == 'D') {\n"+launch+"\n                        return;\n                    }\n"+text[start:]
    (WORK/"mmvq.cu").write_text(text,encoding="utf-8")

    # Both programs read precisely the previous experiment's sidecar.
    def common_sidecar(text):
        return once(text,'out.parent_path()/"residuals.bin"',
                    'out.parent_path().parent_path()/"r1-ffn-sparse2"/"residuals.bin"')
    driver=common_sidecar((OLD/"measure.cpp").read_text(encoding="utf-8"))
    driver=once(driver,'arm=="C" || arm=="R"', 'arm=="C" || arm=="D" || arm=="R"')
    (WORK/"measure.cpp").write_text(driver,encoding="utf-8")
    inter=common_sidecar((CORE/"interleave.cpp").read_text(encoding="utf-8"))
    inter=once(inter,'{"ABC","BAC","BCA","CBA","CAB","ACB"}','{"BCD","CBD","CDB","DCB","DBC","BDC"}')
    (WORK/"interleave.cpp").write_text(inter.replace("'A'","'B'"),encoding="utf-8")


if __name__=="__main__": prepare()
