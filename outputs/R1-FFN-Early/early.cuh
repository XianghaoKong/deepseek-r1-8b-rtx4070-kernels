#pragma once

// Each lane keeps its existing sparse slot. Use ordinary global loads with
// volatile inline asm to express the issue points without changing cache mode.
struct r1_early_meta {
    uint32_t position;
    uint16_t value_bits;
};

static __device__ __forceinline__ r1_early_meta r1_read_meta(r1_sparse_view view, int row0) {
    const int projection = threadIdx.y % 2;
    const int row = row0 + threadIdx.y / 2;
    const int slot = row * r1_slots + threadIdx.x;
    const uint8_t *pos = (projection ? view.gate_pos : view.up_pos) + slot;
    const half *val = (projection ? view.gate_val : view.up_val) + slot;
    r1_early_meta result;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(result.position) : "l"(pos) : "memory");
    asm volatile("ld.global.b16 %0, [%1];" : "=h"(result.value_bits) : "l"(val) : "memory");
    return result;
}

static __device__ __forceinline__ float r1_read_activation(const float *input, uint32_t pos) {
    const float *address = input + (threadIdx.x / 2) * 256 + pos;
    float x;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(x) : "l"(address) : "memory");
    return x;
}

static __device__ __forceinline__ void r1_finish_early(
        uint16_t value_bits, float x, float (&corrections)[2][2]) {
    const float product = __fmul_rn(__half2float(__ushort_as_half(value_bits)), x);
    const float delta = warp_reduce_sum<32>(product);
    if (threadIdx.x == 0) {
        corrections[threadIdx.y / 2][threadIdx.y % 2] = delta;
    }
}
