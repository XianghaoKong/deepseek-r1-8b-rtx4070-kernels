# 上游项目

llama.cpp 的 CUDA 原始文件、包含上游上下文的补丁以及生成代码使用其 MIT 许可证。FlashInfer 的 RMSNorm 函数从固定提交提取，相关变更见实验目录中的 prepare.cjs 和 extract.cjs。库版本和 Git 提交收录在 [environment.json](../configs/environment.json)。

- [llama.cpp 许可证](llama.cpp-LICENSE)
- [FlashInfer 许可证](FlashInfer-LICENSE) 和 [归属声明](FlashInfer-NOTICE)
- FFN 宽加载的线程分工实验参考了 [InferFlux 的 MMVQ 实现](https://github.com/anvai-labs/inferflux/blob/dedc3217c865f99988e553bf245f798b659f4185/runtime/backends/cuda/native/kernels/mmvq.cuh#L1404-L1485)。

模型获取程序使用 Ollama 镜像中的模型、模板、参数及随附的许可层。Q3_K 实验另外从指定的官方 BF16 权重提取 up/gate 张量。
