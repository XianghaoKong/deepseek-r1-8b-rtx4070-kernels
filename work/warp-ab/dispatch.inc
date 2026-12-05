            if constexpr (type == GGML_TYPE_Q4_K && !small_k && !halve_iters) {
                static const char * mode = std::getenv("R1_WARP_AB");
                if (mode && ncols_x == 4096 && stride_row_x == 16 && stride_col_dst == 12288 &&
                    fusion.gate && !fusion.shared_up && !ids && block_nums.x == 12288 &&
                    block_nums.y == 1 && block_nums.z == 1 && block_dims.x == 32 && block_dims.y == 4 &&
                    block_dims.z == 1) {
                    const ggml_cuda_kernel_launch_params params_b(dim3(3072, 1, 1), block_dims, nbytes_shared, stream);
                    auto launch = [&](bool use_b, float * out) {
                        const auto kernel = use_b ? mul_mat_vec_q<type, 1, true, false, false, true> :
                                                    mul_mat_vec_q<type, 1, true, false, false, false>;
                        ggml_cuda_kernel_launch(kernel, use_b ? params_b : launch_params,
                            vx, vy, ids, fusion, out, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                    };
                    if (*mode == 'C') {
                        // Check mode runs outside CUDA graph capture. Both launches see the exact same input.
                        static thread_local unsigned ordinal = 0;
                        const unsigned index = ordinal++;
                        if (index < 96) {
                            float * buf_a;
                            float * buf_b;
                            const size_t bytes = stride_col_dst * sizeof(float);
                            CUDA_CHECK(cudaMalloc(&buf_a, bytes));
                            CUDA_CHECK(cudaMalloc(&buf_b, bytes));
                            CUDA_CHECK(cudaMemsetAsync(buf_a, 0xff, bytes, stream));
                            CUDA_CHECK(cudaMemsetAsync(buf_b, 0xff, bytes, stream));
                            launch(false, buf_a);
                            launch(true, buf_b);
                            std::vector<float> a(stride_col_dst), b(stride_col_dst);
                            CUDA_CHECK(cudaMemcpyAsync(a.data(), buf_a, bytes, cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaMemcpyAsync(b.data(), buf_b, bytes, cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            double max_abs = 0, sum_sq = 0;
                            unsigned failed = 0;
                            for (size_t i = 0; i < a.size(); ++i) {
                                const double e = std::abs(double(a[i]) - b[i]);
                                if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
                                    e > 2e-4 + 1e-4 * std::abs(a[i])) ++failed;
                                max_abs = std::max(max_abs, e);
                                sum_sq += e*e;
                            }
                            const char * layer = r1_trace_main ? r1_trace_main->name : "unknown";
                            std::fprintf(stderr, "[check],%u,%s,%u,%u,%.10g,%.10g\n",
                                index, layer, stride_col_dst, failed, max_abs, sum_sq);
                            if (index % 8 == 0) {
                                cudaEvent_t start, stop;
                                CUDA_CHECK(cudaEventCreate(&start));
                                CUDA_CHECK(cudaEventCreate(&stop));
                                constexpr int repeats = 20;
                                auto elapsed = [&](bool use_b) {
                                    CUDA_CHECK(cudaEventRecord(start, stream));
                                    for (int k = 0; k < repeats; ++k) launch(use_b, use_b ? buf_b : buf_a);
                                    CUDA_CHECK(cudaEventRecord(stop, stream));
                                    CUDA_CHECK(cudaEventSynchronize(stop));
                                    float ms;
                                    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                                    return ms*1000/repeats;
                                };
                                elapsed(false);
                                elapsed(true);
                                for (int pair = 0; pair < 6; ++pair) {
                                    const bool first_b = pair % 2 != 0;
                                    const float first = elapsed(first_b);
                                    const float second = elapsed(!first_b);
                                    std::fprintf(stderr, "[timing],%u,%s,%d,%.5f,%.5f\n", index, layer,
                                        pair, first_b ? second : first, first_b ? first : second);
                                }
                                CUDA_CHECK(cudaEventDestroy(start));
                                CUDA_CHECK(cudaEventDestroy(stop));
                            }
                            CUDA_CHECK(cudaFree(buf_a));
                            CUDA_CHECK(cudaFree(buf_b));
                        }
                    }
                    launch(*mode == 'B', dst);
                    return;
                }
            }
