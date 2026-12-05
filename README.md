# DeepSeek R1 8B 在 RTX 4070 上的 CUDA 算子实验

本仓库记录 DeepSeek-R1-0528-Qwen3-8B 在一张 RTX 4070 12 GB 上的单请求解码实验。模型起点是 Ollama 的 Q4_K_M GGUF，算子实验使用固定版本的 llama.cpp CUDA 后端。以下六组按实验问题排列。

| 实验 | 主要结果 |
|---|---|
| [01 · 找到耗时主核](experiments/01-profile/README.md) | 将解码中的 `mul_mat_vec_q` 对应到同一层的 FFN up/gate。两份 Q4_K 权重每层合计 54 MiB。 |
| [02 · RMSNorm 与重复量化](experiments/02-small-operators/README.md) | 测了 FlashInfer、残差加法融合和 Q/K 共享量化。最后一项让两条真实问答的每 token 延迟分别低约 26 和 29 µs。 |
| [03 · 长上下文 Attention](experiments/03-attention/README.md) | 8K 历史、17 片下，Q8_0 KV 比 F16 少占 600 MiB 进程显存，整模型单步耗时降低约 0.63%。 |
| [04 · FFN 权重加载与压缩](experiments/04-ffn-weights/README.md) | 只压缩 up/gate，Q4_K → Q3_K 后吞吐从 86.65 到 95.11 token/s。16 个观测位置有 7 个改变了首选 token。 |
| [05 · 残差单算、融合与分工](experiments/05-residual/README.md) | 每 256 个权重补两处误差。四个 warp 分担后，第 0 层屏障等待占比从 15.95% 降到 5.41%。 |
| [06 · 提前读残差](experiments/06-prefetch/README.md) | E 相对 D 的第 0 层主核耗时缩短 3.95%。整模型相对单独修正的 B，12 轮配对吞吐提升约 0.75%。 |

纯 Q3_K 在这组短上下文测试中吞吐最高。保留相同残差修正的版本里，E 的吞吐最高，B、D、E 的已测算子输出和 logits 逐位一致。每项百分比对应所在实验的基线。精度结论覆盖已记录的固定续文和激活样本。

## 查看结果

每个实验页面列出源文件、测量数据和 PowerShell 命令。从仓库根目录执行以下命令，可仅使用 Python 标准库从提交的记录复算主要指标。

```powershell
python tools/verify.py
```

## 复现环境

[环境与模型准备](REPRODUCE.md) 包含 Windows 工具链、固定的模型来源和 GPU 实验顺序。[完整运行配置](configs/experiments.json) 列出各阶段的输入长度、模式、对照组与记录位置。[硬件和依赖版本](configs/environment.json) 包含已测 CUDA 架构、源码提交及输入校验值。

`outputs/` 保存逐轮性能、精度、硬件计数器，以及 FFN 实验的源码和构建入口。`work/` 中随仓库提交的文件是归一化、Q/K 和 Attention 实验的驱动与源码生成器。GPU 复跑在其中生成本机编译产物。上游代码的[许可证与归属](third-party/README.md) 随仓库提供。
