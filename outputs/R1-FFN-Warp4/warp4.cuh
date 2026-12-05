#pragma once

// The Q3_K block produces two output rows. Each warp owns one complete
// projection for one row, so its 32 lanes use the same reduction tree as C.
static __device__ __forceinline__ void r1_warp4_correct(
        r1_sparse_view view, const float *input, int row0, float (&corrections)[2][2]) {
    const int row = threadIdx.y / 2;
    const int projection = threadIdx.y % 2;  // 0 = up, 1 = gate
    const uint8_t *positions = projection ? view.gate_pos : view.up_pos;
    const half *values = projection ? view.gate_val : view.up_val;
    const float delta = r1_delta(positions, values, input, row0 + row, threadIdx.x);
    if (threadIdx.x == 0) {
        corrections[row][projection] = delta;
    }
}
