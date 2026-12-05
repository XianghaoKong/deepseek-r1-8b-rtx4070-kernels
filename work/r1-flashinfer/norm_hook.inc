    if constexpr (std::is_same_v<T, float> && do_multiply && !do_add && !do_scale) {
        if (vec && ncols == 4096 && nchannels == 1 && nsamples == 1 &&
            blocks_num.y == 1 && blocks_num.z == 1 && blocks_num.x <= 128 &&
            stride_row == 4096 && mul_nrows_packed.z == 1 && mul_nchannels_packed.z == 1 &&
            mul_nsamples_packed.z == 1) {
            auto baseline = [&](float *out, cudaStream_t s) {
                ggml_cuda_kernel_launch_params p{blocks_num, dim3(1024,1,1), 32*sizeof(float), s};
                ggml_cuda_kernel_launch(rms_norm_f32<float,1024,1,true,true,false,false,float>, p,
                    x, out, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                    mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_ncols_packed,
                    mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, (const float *)nullptr,
                    add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed,
                    add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out);
            };
            if (r1_compare_norm(x, mul, dst, blocks_num.x, eps, stream, mul_t->name, baseline)) return;
        }
    }
