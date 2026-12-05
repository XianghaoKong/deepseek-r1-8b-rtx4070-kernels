const fs = require('node:fs');
const path = require('node:path');
const [upstream, out] = process.argv.slice(2);
const original = fs.readFileSync(upstream, 'utf8').replaceAll('\r\n', '\n');
const includeAt = 'template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>\nstatic void mul_mat_vec_q_switch_fusion(';
const first = original.indexOf('            if (type == GGML_TYPE_Q4_K && c_ncols_dst == 1 && !small_k && !halve_iters &&');
const end = original.indexOf('            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,', first);
if (first < 0 || end < first || original.split(includeAt).length !== 2) throw Error('Unexpected local mmvq source');
const hook = `            if constexpr (type == GGML_TYPE_Q4_K && !small_k && !halve_iters) {
                if (fusion.gate && !ids && !fusion.shared_up && !fusion.x_bias && !fusion.gate_bias &&
                    !fusion.x_scale && !fusion.gate_scale && fusion.glu_op == GGML_GLU_OP_SWIGLU &&
                    ncols_x == 4096 && stride_row_x == 16 && stride_col_dst == 12288 &&
                    block_nums.x == 12288 && block_nums.y == 1 && block_nums.z == 1 &&
                    block_dims.x == 32 && block_dims.y == 4 && block_dims.z == 1 &&
                    r1_trace_main && r1_trace_gate && vx == r1_trace_main->data && fusion.gate == r1_trace_gate->data &&
                    (reinterpret_cast<uintptr_t>(vx) | reinterpret_cast<uintptr_t>(fusion.gate)) % 16 == 0) {
                    const char mode = r1_ffn_read_mode.load(std::memory_order_relaxed);
                    if (mode == 'B' || mode == 'C') {
                        r1_launch_ffn_read(mode == 'C', vx, fusion.gate, vy, dst, launch_params);
                        return;
                    }
                    if (mode == 'D') {
                        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                        r1_audit_ffn(vx, fusion.gate, vy, dst, launch_params, stream);
                        return;
                    }
                }
            }
`;
fs.writeFileSync(out, (original.slice(0, first) + hook + original.slice(end))
    .replace(includeAt, '#include "ffn-read.cuh"\n\n' + includeAt));
