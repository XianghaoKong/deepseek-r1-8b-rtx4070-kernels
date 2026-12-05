# 定位 FFN 主核和显存读量

先在 Ollama 的流式回答里测首 token 延迟和后续生成速度，再把热点追到 llama.cpp 的 GPU 核。配对探针打印同一层 up 和 gate 的权重名、grid 和 block。

两份 4096 × 12288 的 Q4_K 矩阵，每块 256 个权重占 144 字节，合计 54 MiB。计数器记录每次调用的 DRAM 吞吐，乘以 GPU 耗时可与这一字节数核对。warp 对照比较原版与每个 warp 处理一行的版本，保留了算子误差和独立解码记录。

## 源码和数据

- 关键源码　[outputs/Measure-Ollama.ps1](../../outputs/Measure-Ollama.ps1) · [outputs/Confirm-R1-Fusion.ps1](../../outputs/Confirm-R1-Fusion.ps1) · [outputs/Compare-R1-Bytes.ps1](../../outputs/Compare-R1-Bytes.ps1) · [R1-warp-ab/mmvq.cu](../../outputs/R1-warp-ab/mmvq.cu) · [R1-warp-ab/Build.ps1](../../outputs/R1-warp-ab/Build.ps1) · [R1-warp-ab/Run.ps1](../../outputs/R1-warp-ab/Run.ps1)
- 测量记录　[R1-warp-ab/profile-summary.txt](../../outputs/R1-warp-ab/profile-summary.txt) · [R1-warp-ab/layer-pairs.csv](../../outputs/R1-warp-ab/layer-pairs.csv) · [R1-warp-ab/matvec-counters.csv](../../outputs/R1-warp-ab/matvec-counters.csv) · [R1-warp-ab/decode-runs.csv](../../outputs/R1-warp-ab/decode-runs.csv) · [R1-warp-ab/checks.csv](../../outputs/R1-warp-ab/checks.csv) · [R1-warp-ab/timings.csv](../../outputs/R1-warp-ab/timings.csv)
- [本组及其他实验的运行配置](../../configs/experiments.json)

## 复跑

Ollama 流式测量需要本机服务正在监听。基础环境准备会运行配对探针。字节核对默认读取提交的计数器 CSV，也可用 `-Report` 指定包含相同计数器的 NCU 报告。`profile-summary.txt` 是当次 Nsight Systems 统计表的节选。

```powershell
.\outputs\Measure-Ollama.ps1 -Model deepseek-r1:8b -Warmup -Repeat 3
.\outputs\Compare-R1-Bytes.ps1
.\outputs\R1-warp-ab\Build.ps1
.\outputs\R1-warp-ab\Run.ps1 Check
.\outputs\R1-warp-ab\Run.ps1 A
.\outputs\R1-warp-ab\Run.ps1 B
.\outputs\R1-warp-ab\Run.ps1 ProfileA
```
