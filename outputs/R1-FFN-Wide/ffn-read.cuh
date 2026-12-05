#pragma once

#include "dequantize.cuh"
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

// Private test backend. Change modes only between synchronized requests.
static std::atomic<char> r1_ffn_read_mode{'A'};
extern "C" __declspec(dllexport) void r1_set_ffn_read_mode(char mode) {
    GGML_ASSERT(mode == 'A' || mode == 'B' || mode == 'C' || mode == 'D');
    r1_ffn_read_mode.store(mode, std::memory_order_relaxed);
}

// Keep the cache policy and the four words identical in the two test arms.
// Explicit PTX prevents the compiler from combining the four scalar loads.
template<bool wide>
static __device__ __forceinline__ uint4 read_weight_words(const uint8_t * address) {
    uint4 words;
    if constexpr (wide) {
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(words.x), "=r"(words.y), "=r"(words.z), "=r"(words.w) : "l"(address));
    } else {
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(words.x) : "l"(address));
        asm volatile("ld.global.u32 %0, [%1+4];" : "=r"(words.y) : "l"(address));
        asm volatile("ld.global.u32 %0, [%1+8];" : "=r"(words.z) : "l"(address));
        asm volatile("ld.global.u32 %0, [%1+12];" : "=r"(words.w) : "l"(address));
    }
    return words;
}

struct r1_activation_pair {
    int lo[4], hi[4];
    int sum_lo, sum_hi;
    float scale_lo, scale_hi;
};

template<bool wide>
static __device__ __forceinline__ float r1_weight_dot(const block_q4_K & weight,
        const r1_activation_pair & act, int pair, int slice) {
    const uint4 packed = read_weight_words<wide>(weight.qs + 16*slice);
    const uint32_t word[4] = {packed.x, packed.y, packed.z, packed.w};
    int dot_lo = 0, dot_hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dot_lo = ggml_cuda_dp4a(word[i] & 0x0f0f0f0fu, act.lo[i], dot_lo);
        dot_hi = ggml_cuda_dp4a((word[i] >> 4) & 0x0f0f0f0fu, act.hi[i], dot_hi);
    }
    uint8_t sc_lo, min_lo, sc_hi, min_hi;
    get_scale_min_k4(2*pair,     weight.scales, sc_lo, min_lo);
    get_scale_min_k4(2*pair + 1, weight.scales, sc_hi, min_hi);
    const float scaled_dot = act.scale_lo*(dot_lo*sc_lo) + act.scale_hi*(dot_hi*sc_hi);
    // The reference derives the correction from the integer values, avoiding
    // the extra half rounding in the precomputed sum field of block_q8_1.
    const float scaled_sum = act.scale_lo*(act.sum_lo*min_lo) + act.scale_hi*(act.sum_hi*min_hi);
    const float2 dm = __half22float2(weight.dm);
    return dm.x*scaled_dot - dm.y*scaled_sum;
}

// K=4096 gives 16 Q4_K superblocks per row. Each warp covers four
// superblocks, with eight lanes reading the 128 packed bytes of each.
template<bool wide>
static __global__ __launch_bounds__(128) void r1_ffn_weight_read(
        const block_q4_K * __restrict__ up, const block_q4_K * __restrict__ gate,
        const block_q8_1 * __restrict__ input, float * __restrict__ output) {
    static_assert(sizeof(block_q4_K) == 144 && offsetof(block_q4_K, qs) % 16 == 0);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int superblock = warp*4 + lane/8;
    const int slice = lane%8, pair = slice/2;
    const int offset = (slice%2)*16;
    ggml_cuda_pdl_sync();
    const block_q8_1 & lo = input[8*superblock + 2*pair];
    const block_q8_1 & hi = input[8*superblock + 2*pair + 1];
    r1_activation_pair act{};
    act.scale_lo = __low2float(lo.ds);
    act.scale_hi = __low2float(hi.ds);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        act.lo[i] = reinterpret_cast<const int *>(lo.qs + offset)[i];
        act.hi[i] = reinterpret_cast<const int *>(hi.qs + offset)[i];
        act.sum_lo = ggml_cuda_dp4a(0x01010101, act.lo[i], act.sum_lo);
        act.sum_hi = ggml_cuda_dp4a(0x01010101, act.hi[i], act.sum_hi);
    }
    const int weight_index = blockIdx.x*16 + superblock;
    float u = r1_weight_dot<wide>(up[weight_index], act, pair, slice);
    float g = r1_weight_dot<wide>(gate[weight_index], act, pair, slice);
    __shared__ float2 partial[3][32];
    if (warp > 0) partial[warp-1][lane] = make_float2(u, g);
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
        u += partial[w][lane].x;
        g += partial[w][lane].y;
    }
    u = warp_reduce_sum<32>(u);
    g = warp_reduce_sum<32>(g);
    if (lane == 0) output[blockIdx.x] = u * ggml_cuda_op_silu_single(g);
}

static void r1_launch_ffn_read(bool wide, const void * up, const void * gate,
        const void * input, float * dst, const ggml_cuda_kernel_launch_params & launch) {
    auto kernel = wide ? r1_ffn_weight_read<true> : r1_ffn_weight_read<false>;
    ggml_cuda_kernel_launch(kernel, launch, static_cast<const block_q4_K *>(up),
        static_cast<const block_q4_K *>(gate), static_cast<const block_q8_1 *>(input), dst);
}

// Graphs are disabled only in this per-layer audit. The model follows A.
static void r1_audit_ffn(const void * up, const void * gate, const void * input,
        float * reference, const ggml_cuda_kernel_launch_params & launch, cudaStream_t stream) {
    constexpr int n = 12288;
    float * scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch, 2*n*sizeof(float)));
    std::vector<float> a(n), b(n), c(n);
    r1_launch_ffn_read(false, up, gate, input, scratch, launch);
    r1_launch_ffn_read(true, up, gate, input, scratch+n, launch);
    CUDA_CHECK(cudaMemcpyAsync(a.data(), reference, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(b.data(), scratch, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(c.data(), scratch+n, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(scratch));
    int ab_bits = 0, bc_bits = 0, nonfinite = 0;
    double max_ab = 0, squared = 0, ref_squared = 0;
    for (int i = 0; i < n; ++i) {
        ab_bits += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
        bc_bits += std::memcmp(&b[i], &c[i], sizeof(float)) != 0;
        nonfinite += !(std::isfinite(a[i]) && std::isfinite(b[i]) && std::isfinite(c[i]));
        double d = double(a[i]) - b[i];
        if (std::abs(d) > max_ab) max_ab = std::abs(d);
        squared += d*d;
        ref_squared += double(a[i])*a[i];
    }
    std::printf("FFN_AUDIT,%s,%d,%d,%d,%.12g,%.12g,%.12g\n",
        r1_trace_main->name, ab_bits, bc_bits, nonfinite, max_ab, squared, ref_squared);
}
