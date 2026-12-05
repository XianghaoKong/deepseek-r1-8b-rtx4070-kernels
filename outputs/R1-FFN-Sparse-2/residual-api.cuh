#pragma once

bool r1_split_prefill(const ggml_tensor * projection);
void r1_apply_unfused(const ggml_tensor * weight, const ggml_tensor * input, ggml_tensor * dst, cudaStream_t stream);
