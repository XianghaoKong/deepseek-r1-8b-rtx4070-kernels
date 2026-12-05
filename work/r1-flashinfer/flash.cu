#include "fi_rms.cuh"
#include "aligned.cuh"

cudaError_t r1_flash_launch(const float * x, const float * w, float * y, unsigned rows, float eps, cudaStream_t stream) {
    return flashinfer::norm::RMSNorm<float>(const_cast<float *>(x), const_cast<float *>(w), y,
                                            rows, 4096, 4096, 4096, eps, false, stream);
}
cudaError_t r1_aligned_launch(const float * x, const float * w, float * y, unsigned rows, float eps, cudaStream_t s) {
    flashinfer::norm::R1MatchedLocalKernel<4,float><<<rows,dim3(32,32),128,s>>>(
        const_cast<float *>(x),const_cast<float *>(w),y,4096,4096,4096,0.f,eps);
    return cudaGetLastError();
}
