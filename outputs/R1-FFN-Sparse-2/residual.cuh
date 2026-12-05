#pragma once
#include "residual-api.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {
constexpr int r1_layers = 36, r1_rows = 12288, r1_k = 4096, r1_slots = 32;
constexpr size_t r1_per_tensor = size_t(r1_rows)*r1_slots;
constexpr size_t r1_count = r1_layers*2*r1_per_tensor;
char r1_mode = 'A';
uint8_t *r1_metadata = nullptr;
float *r1_temp = nullptr;
unsigned r1_pairs[r1_layers]{}, r1_prompt[r1_layers][2]{}, r1_single[r1_layers][2]{};

struct r1_sparse_view {
    const uint8_t *up_pos, *gate_pos;
    const half *up_val, *gate_val;
};
struct r1_fused_args {
    r1_sparse_view view{};
    const float *input = nullptr;
};
thread_local r1_fused_args r1_active{};

int r1_tensor(const ggml_tensor *w, int &op) {
    if (!w || w->type != GGML_TYPE_Q3_K || w->ne[0] != r1_k || w->ne[1] != r1_rows) return -1;
    if (std::strncmp(w->name,"blk.",4) != 0) return -1;
    char *end;
    long layer = std::strtol(w->name+4,&end,10);
    if (end == w->name+4 || *end != '.' || layer < 0 || layer >= r1_layers) return -1;
    if (std::strcmp(end+1,"ffn_up.weight") == 0) op = 0;
    else if (std::strcmp(end+1,"ffn_gate.weight") == 0) op = 1;
    else return -1;
    return layer;
}

r1_sparse_view r1_view(int layer) {
    const size_t offset = size_t(layer)*2*r1_per_tensor;
    const uint8_t *pos = r1_metadata + offset;
    const half *val = reinterpret_cast<const half *>(r1_metadata+r1_count) + offset;
    return {pos,pos+r1_per_tensor,val,val+r1_per_tensor};
}

static __device__ __forceinline__ float r1_delta(const uint8_t *pos, const half *val,
                                                  const float *input, int row, int lane) {
    int slot = row*r1_slots+lane;
    int col = (lane >> 1)*256+int(pos[slot]);
    return warp_reduce_sum<32>(__fmul_rn(__half2float(val[slot]), input[col]));
}

static __device__ __forceinline__ float2 r1_row_correction(r1_sparse_view view, const float *input, int row, int lane) {
    return make_float2(r1_delta(view.up_pos,view.up_val,input,row,lane),
                       r1_delta(view.gate_pos,view.gate_val,input,row,lane));
}

static __global__ void r1_sparse_pair(r1_sparse_view view, const float *input, float *up, float *gate) {
    int row = 4*blockIdx.x+threadIdx.y;
    float2 delta = r1_row_correction(view,input,row,threadIdx.x);
    if (threadIdx.x == 0) { up[row] = delta.x; gate[row] = delta.y; }
}

static __global__ void r1_sparse_projection(const uint8_t *pos, const half *val,
        const float *input, float *dst, int input_stride, int out_stride) {
    int row = 4*blockIdx.x+threadIdx.y;
    float delta = r1_delta(pos,val,input+blockIdx.y*input_stride,row,threadIdx.x);
    if (threadIdx.x == 0) dst[blockIdx.y*out_stride+row] += delta;
}
}

bool r1_split_prefill(const ggml_tensor *p) {
    int op;
    return r1_mode != 'A' && p->src[1]->ne[1] > 1 && r1_tensor(p->src[0],op) >= 0;
}

void r1_apply_unfused(const ggml_tensor *w, const ggml_tensor *input, ggml_tensor *dst, cudaStream_t stream) {
    if (r1_mode == 'A') return;
    int op;
    const int layer = r1_tensor(w,op);
    if (layer < 0) return;
    GGML_ASSERT(input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && input->ne[0] == r1_k &&
                input->ne[2] == 1 && input->ne[3] == 1 && input->nb[0] == 4 &&
                dst->ne[0] == r1_rows && dst->ne[1] == input->ne[1] && dst->nb[0] == 4);
    const auto v = r1_view(layer);
    const int cols = int(input->ne[1]);
    (cols > 1 ? r1_prompt : r1_single)[layer][op]++;
    r1_sparse_projection<<<dim3(r1_rows/4,cols),dim3(32,4),0,stream>>>(op ? v.gate_pos : v.up_pos,
        op ? v.gate_val : v.up_val,(const float*)input->data,(float*)dst->data,int(input->nb[1]/4),int(dst->nb[1]/4));
    CUDA_CHECK(cudaGetLastError());
}

extern "C" __declspec(dllexport) int r1_residual_init(char mode, const char *path) {
    if (mode == 'R' || mode == 'A') return 0;
    if ((mode != 'B' && mode != 'C') || r1_metadata) return 1;
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    if (!file || size_t(file.tellg()) != 3*r1_count) return 2;
    std::vector<uint8_t> bytes(3*r1_count);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()),bytes.size())) return 3;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&r1_metadata,bytes.size()));
    CUDA_CHECK(cudaMemcpy(r1_metadata,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
    if (mode == 'B') CUDA_CHECK(cudaMalloc(&r1_temp,r1_layers*2*r1_rows*sizeof(float)));
    r1_mode = mode;
    return 0;
}

extern "C" __declspec(dllexport) void r1_residual_free() {
    if (!r1_metadata) return;
    for (int i = 0; i < r1_layers; ++i) {
        std::fprintf(stderr,"r1_dispatch %d %u %u %u %u %u\n",i,r1_pairs[i],r1_prompt[i][0],
                     r1_prompt[i][1],r1_single[i][0],r1_single[i][1]);
    }
    if (r1_temp) CUDA_CHECK(cudaFree(r1_temp));
    CUDA_CHECK(cudaFree(r1_metadata));
    r1_temp = nullptr;
    r1_metadata = nullptr;
    r1_mode = 'A';
}

// Each context captures its own CUDA graph. The interleaved driver switches
// explicitly before graph capture or any ordinary node dispatch.
extern "C" __declspec(dllexport) void r1_residual_select(char mode) {
    GGML_ASSERT(r1_metadata && r1_temp && (mode == 'A' || mode == 'B' || mode == 'C'));
    r1_mode = mode;
}
