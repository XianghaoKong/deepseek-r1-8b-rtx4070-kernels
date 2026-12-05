# 运行与复算

## 从已有数据复算

安装 Python 3.11 或更新版本，在仓库根目录执行 `python tools/verify.py`。此命令读取记录、检查输入摘要，并复算每组的代表性结果。CUDA、模型权重和 GitHub 登录仅在相应的 GPU 或发布操作中使用。

## Windows GPU 环境

原测环境为 RTX 4070 12 GB、Windows x64、Visual Studio 2022 C++ Build Tools（含 CMake 和 Ninja）、CUDA Toolkit 13.5、Python 3.11.9、Node.js 22.18。Nsight Systems 和 Nsight Compute 的版本在 [environment.json](configs/environment.json) 中。采集硬件计数器时需要当前 Windows 账户有 NVIDIA GPU 性能计数器访问权限。使用 PowerShell，从仓库根目录执行本页及各实验页的命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 准备输入和依赖

如果本机 Ollama 已有匹配的 `deepseek-r1:8b`，可直接使用其模型目录。也可以按提交的镜像清单将模型下载到仓库的独立缓存。程序逐个校验镜像层的 SHA-256。

```powershell
python tools/fetch_model.py
$env:OLLAMA_MODELS = (Resolve-Path work/model-cache).Path
```

运行环境准备脚本以检出固定提交，编译带张量配对探针的 llama.cpp，执行一个短输入并核对层名。FlashInfer 源码用于实验 02，反汇编工具用于核对生成的机器指令。只准备源码可加 `-SourcesOnly`。上游仓库、CUDA 工具和模型权重均由脚本从指定来源获取。

```powershell
.\tools\setup.ps1 -WithFlashInfer -WithSass
```

8K 测试使用上游 `tools/server/README.md` 的 CRLF 字节序列；准备脚本会核对完整文本摘要。短上下文 FFN 实验使用提交的 [80 个 token ID](fixtures/ffn-64-plus-16.tokens)，前 64 个用于 prefill，随后逐个送入 16 个固定 token。原版各实验保留自己的输入和重复次数，详见[配置清单](configs/experiments.json)。

## 只复跑最终 B/D/E 解码对照

先完成上面的基础构建，再按以下依赖顺序生成模型及三个 CUDA 实现。制作 Q3_K 需要下载官方 up/gate 的 6.75 GiB BF16 张量，并另存量化权重和稀疏修正。生成器校验 72 个改动张量以及 327 个其他张量。机器之间的 DLL 可能因链接器和工具链而具有不同摘要。

```powershell
python outputs/R1-FFN-Q3K/make_model.py
python outputs/R1-FFN-Sparse-2/weights.py sidecar
.\outputs\R1-FFN-Sparse-2\build.ps1
.\outputs\R1-FFN-Warp4\build.ps1
.\outputs\R1-FFN-Early\build.ps1
python outputs/R1-FFN-Early/bench_early.py interleaved
```

该驱动写入 `work/r1-ffn-early/data/interleaved-steps.csv`。每轮使用相同模型、相同前缀与固定续文，并在不同配置之间轮换顺序。采集第 0 层和进行精度核对的入口见[实验 06](experiments/06-prefetch/README.md)。如需比较 B、C、D 的残差设计及 BF16 参考，按[实验 05](experiments/05-residual/README.md)生成所需的基准激活。

## 读数口径

- 普通解码速度取未挂 profiler 的运行。单步从 `llama_decode` 计至 `llama_synchronize` 返回。持续吞吐按每轮生成步数除以总解码秒数。
- Nsight Systems 时间线用于识别每层 GPU 工作和 FFN/Attention 总耗时。Nsight Compute 给出所选单核的 DRAM、warp 等待、寄存器和占用率。二者采样方式不同。
- 配对差值和百分比均先在同轮计算，再取中位数。两个单独报告的中位数之差可以与配对中位数不同。GPU 时钟、显示负载和驱动都会影响绝对速度。
- GPU 复跑会生成大体积权重、激活、logits 和 profiler 原始报告。仓库保存可读的 CSV/JSON 测量数据、重建脚本及少量汇编证据。
