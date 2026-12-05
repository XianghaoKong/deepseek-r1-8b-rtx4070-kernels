#include "fi_fused.cuh"

cudaError_t r1_stock(float *out, float *carry, float *weight, unsigned rows, float eps, cudaStream_t s) {
    return flashinfer::norm::FusedAddRMSNorm<float>(out,carry,weight,rows,4096,4096,4096,eps,false,s);
}
cudaError_t r1_matched(const float *a, const float *b, float *out, float *carry, float *weight,
                       unsigned rows, float eps, cudaStream_t s) {
    flashinfer::norm::R1FusedResidual<4,float><<<rows,dim3(32,32),(4096+32)*sizeof(float),s>>>(
        a,b,out,carry,weight,4096,4096,4096,0.f,eps);
    return cudaGetLastError();
}
