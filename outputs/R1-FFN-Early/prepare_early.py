"""Add early residual loads to the exact four-warp kernel used for D."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
WARP4 = OUT.parent/"R1-FFN-Warp4"
OLD = ROOT/"work/r1-ffn-warp4"
WORK = ROOT/"work/r1-ffn-early"
sys.path.append(str(WARP4))
from prepare import once


def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    header=(OLD/"residual.cuh").read_text(encoding="utf-8")
    header=once(header,"&& mode != 'D')","&& mode != 'D' && mode != 'E')")
    header=once(header,"|| mode == 'D'))","|| mode == 'D' || mode == 'E'))")
    (WORK/"residual.cuh").write_text(header,encoding="utf-8")
    text=(OLD/"mmvq.cu").read_text(encoding="utf-8")
    text=once(text,'#include "warp4.cuh"','#include "warp4.cuh"\n#include "early.cuh"')
    fn=text.index("static __global__ void mul_mat_vec_q_residual_warp4(")
    start=text.rindex("template <",0,fn)
    end=text.index("// Dedicated MoE multi-token kernel.",fn)
    e=once(text[start:end],"void mul_mat_vec_q_residual_warp4(","void mul_mat_vec_q_residual_early(")
    e=once(e,"    ggml_cuda_pdl_sync();","""    ggml_cuda_pdl_sync();
    const r1_early_meta sparse_meta = r1_read_meta(residual, row0);
    float sparse_x = 0.0f;""")
    mark="""                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);"""
    e=once(e,mark,mark+"""
                // All 128 threads execute one K iteration at K=4096. Issue the
                // indirect load between the first up dot and the remaining dots.
                if (i == 0 && j == 0) {
                    sparse_x = r1_read_activation(sparse_input, sparse_meta.position);
                }""")
    e=once(e,"static_assert(warp_size == 32 && nwarps == 4 && rows_per_cuda_block == 2);",
           "static_assert(warp_size == 32 && nwarps == 4 && rows_per_cuda_block == 2 && qk == 256 && blocks_per_iter == 16);")
    e=once(e,"r1_warp4_correct(residual,sparse_input,row0,corrections);",
           "r1_finish_early(sparse_meta.value_bits, sparse_x, corrections);")
    text=text[:end]+e+text[end:]
    mark="                    if (r1_mode == 'D') {"
    launch_start=text.index("ggml_cuda_kernel_launch(mul_mat_vec_q_residual_warp4<")
    launch_end=text.index(";",launch_start)+1
    launch=text[launch_start:launch_end].replace("mul_mat_vec_q_residual_warp4<","mul_mat_vec_q_residual_early<")
    text=once(text,mark,"                    if (r1_mode == 'E') {\n                        GGML_ASSERT(ncols_x == 4096);\n                        "+
              launch+"\n                        return;\n                    }\n"+mark)
    (WORK/"mmvq.cu").write_text(text,encoding="utf-8")
    main=(OLD/"measure.cpp").read_text(encoding="utf-8")
    main=once(main,'arm=="D" || arm=="R"','arm=="D" || arm=="E" || arm=="R"')
    (WORK/"measure.cpp").write_text(main,encoding="utf-8")
    inter=(OLD/"interleave.cpp").read_text(encoding="utf-8")
    mark='    const std::string orders[] = {"BCD","CBD","CDB","DCB","DBC","BDC"};'
    inter=once(inter,mark,'    const std::string arms="BDE";\n    const std::string orders[] = {"BDE","DBE","DEB","EDB","EBD","BED"};')
    inter=inter.replace("char('B'+a)","arms[a]").replace("arm-'B'","int(arms.find(arm))")
    (WORK/"interleave.cpp").write_text(inter,encoding="utf-8")


if __name__=="__main__": prepare()
