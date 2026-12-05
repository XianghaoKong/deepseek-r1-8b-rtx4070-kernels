"""Apply the experiment to pristine sources at the exact build revision in a private directory."""
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT/"work/r1-ffn-sparse2"
REPO = ROOT/"work/r1-fusion-b12734/llama.cpp"
REV = "52f6e0247a5a7b0aecaa8e70ac128f6942899c4c"


def source(name):
    rel = f"ggml/src/ggml-cuda/{name}.cu"
    return subprocess.check_output(["git","-C",str(REPO),"show",f"{REV}:{rel}"]).decode().replace("\r\n","\n")


def once(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError(f"Expected one match for {before!r}, found {text.count(before)}")
    return text.replace(before,after)


def cuda_sources():
    text = source("mmvq")
    hdr = '#include "vecdotq.cuh"'
    text = once(text,hdr,hdr+'\n#include "residual.cuh"')
    start = text.rindex("template <",0,text.index("static __global__ void mul_mat_vec_q("))
    end = text.index("// Dedicated MoE multi-token kernel.",start)
    clone = text[start:end]
    clone = once(clone,"void mul_mat_vec_q(","void mul_mat_vec_q_residual(")
    clone = once(clone,"const uint32_t ids_stride) {",
                 "const uint32_t ids_stride, const r1_sparse_view residual, const float *sparse_input) {")
    mark = "    __shared__ float tmp_shared["
    clone = once(clone,mark,"""    __shared__ float2 corrections[rows_per_cuda_block];
    if (threadIdx.y < rows_per_cuda_block) {
        float2 v = r1_row_correction(residual,sparse_input,row0+threadIdx.y,threadIdx.x);
        if (threadIdx.x == 0) corrections[threadIdx.y] = v;
    }
"""+mark)
    clone = once(clone,"result += x_biases[j];","result += corrections[i].x;")
    clone = once(clone,"gate_value += gate_biases[j];","gate_value += corrections[i].y;")
    text = text[:end]+clone+text[end:]
    start = text.index("            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true,")
    end = text.index("            return;",start)
    launch = text[start:end]
    fused = launch.replace("mul_mat_vec_q<","mul_mat_vec_q_residual<").replace(
        "stride_sample_dst, ids_stride);","stride_sample_dst, ids_stride, r1_active.view, r1_active.input);")
    assert fused.count("r1_active.input") == 1
    text = text[:start]+"""            if constexpr (type == GGML_TYPE_Q3_K && !small_k && !halve_iters) {
                if (r1_active.input) {
                    GGML_ASSERT(block_dims.x == 32 && block_dims.y == 4 && block_nums.x == 6144);
"""+fused+"""                    return;
                }
            }
"""+text[start:]
    mark = "    mul_mat_vec_q_switch_type(\n        src0->data, src0->type, src1_q8_1.get()"
    text = once(text,mark,"""    if (r1_mode != 'A' && fusion && fusion->gate) {
        int op, gate_op;
        const int layer = r1_tensor(src0,op);
        if (layer >= 0) {
            GGML_ASSERT(op == 0 && r1_tensor(fusion->gate,gate_op) == layer && gate_op == 1 &&
                        !ids && !fusion->shared_up && !fusion->x_bias && !fusion->gate_bias &&
                        fusion->glu_op == GGML_GLU_OP_SWIGLU && ncols_dst == 1 && s01 == 16 &&
                        ne02 == 1 && ne03 == 1 && nchannels_dst == 1 && ne3 == 1);
            const auto view = r1_view(layer);
            ++r1_pairs[layer];
            if (r1_mode == 'B') {
                float *up = r1_temp+layer*2*r1_rows;
                float *gate = up+r1_rows;
                r1_sparse_pair<<<r1_rows/4,dim3(32,4),0,stream>>>(view,src1_d,up,gate);
                CUDA_CHECK(cudaGetLastError());
                fusion_local.x_bias = up;
                fusion_local.gate_bias = gate;
            } else {
                r1_active = {view,src1_d};
            }
        }
    }
"""+mark)
    mark = "s3,               ids_stride, stream);\n}"
    text = once(text,mark,"s3,               ids_stride, stream);\n    r1_active.input = nullptr;\n}")
    (WORK/"mmvq.cu").write_text(text,encoding="utf-8")
    text = source("ggml-cuda")
    hdr = '#include "ggml-cuda/common.cuh"'
    text = once(text,hdr,hdr+'\n#include "residual-api.cuh"')
    mark = "            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);"
    text = once(text,mark,mark+"\n            r1_apply_unfused(dst->src[0],dst->src[1],dst,ctx.stream());")
    mark = "            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {"
    text = once(text,mark,mark.replace("if (","if (!r1_split_prefill(up) && "))
    (WORK/"ggml-cuda.cu").write_text(text,encoding="utf-8")


def driver():
    text = (HERE.parent/"R1-FFN-Q3K"/"measure.cpp").read_text(encoding="utf-8")
    (WORK/"bench-common.hpp").write_text(text[:text.index("// Only the audit process")],encoding="utf-8")
    text = once(text,"    int inputs = 0, outputs = 0;","    ggml_type expected = GGML_TYPE_Q3_K;\n    int inputs = 0, outputs = 0;")
    text = once(text,"auto expected = s.reference ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K;","auto expected = s.expected;")
    text = once(text,'arm=="A" || arm=="B"','arm=="A" || arm=="B" || arm=="C" || arm=="R"')
    text = once(text,'    auto cp=llama_context_default_params();', '''    HMODULE gpu = GetModuleHandleW(L"ggml-cuda.dll");
    check(gpu != nullptr,"Missing CUDA backend");
    auto init = reinterpret_cast<int (*)(char,const char*)>(GetProcAddress(gpu,"r1_residual_init"));
    auto release = reinterpret_cast<void (*)()>(GetProcAddress(gpu,"r1_residual_free"));
    check(init && release && init(arm[0],(out.parent_path()/"residuals.bin").string().c_str()) == 0,"Cannot initialize sparse backend");
    auto cp=llama_context_default_params();''')
    text = once(text,'        audit.reference=arm=="A";','        audit.reference=arm=="A";\n        audit.expected=arm=="R" ? GGML_TYPE_BF16 : GGML_TYPE_Q3_K;')
    text = once(text,"    ctx.reset();","    ctx.reset();\n    release();")
    (WORK/"measure.cpp").write_text(text,encoding="utf-8")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True,parents=True)
    cuda_sources()
    driver()
