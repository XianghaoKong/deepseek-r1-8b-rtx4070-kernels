# RMSNorm 与 Q/K 输入量化

分别验证 FlashInfer RMSNorm、残差加法与归一化融合、Q/K 重复输入量化。RMSNorm 对照包括 ggml、FlashInfer 官方 FP32 模板和对齐局部归约顺序的实现。

小行数下的 RMSNorm 加速传到整模型后很小。Q/K 共享量化使每个解码 token 的 `quantize_q8_1` 从 181 次降到 145 次。两条技术问答各用 6 个相同 seed 配对，逐 token 输出一致，客户端每 token 分别节省约 26 和 29 µs。

## 源码和数据

- 关键源码　[r1-flashinfer/prepare.cjs](../../work/r1-flashinfer/prepare.cjs) · [r1-flashinfer/compare.cuh](../../work/r1-flashinfer/compare.cuh) · [r1-residual/residual.inc](../../work/r1-residual/residual.inc) · [r1-residual/extract.cjs](../../work/r1-residual/extract.cjs) · [r1-qk/qk.inc](../../work/r1-qk/qk.inc) · [r1-qk/run.ps1](../../work/r1-qk/run.ps1) · [r1-chat-ab/chat.cpp](../../work/r1-chat-ab/chat.cpp) · [r1-chat-ab/run.cjs](../../work/r1-chat-ab/run.cjs)
- 测量记录　[R1-FlashInfer-RMSNorm/decode-runs.csv](../../outputs/R1-FlashInfer-RMSNorm/decode-runs.csv) · [R1-FlashInfer-RMSNorm/operator-speed.csv](../../outputs/R1-FlashInfer-RMSNorm/operator-speed.csv) · [R1-FlashInfer-Residual/model-speed.csv](../../outputs/R1-FlashInfer-Residual/model-speed.csv) · [R1-QK-Quantization/decode-speed.csv](../../outputs/R1-QK-Quantization/decode-speed.csv) · [R1-QK-Quantization/graph-kernels.csv](../../outputs/R1-QK-Quantization/graph-kernels.csv) · [R1-QK-RealPrompts/workload.json](../../outputs/R1-QK-RealPrompts/workload.json) · [R1-QK-RealPrompts/paired.csv](../../outputs/R1-QK-RealPrompts/paired.csv)
- [本组及其他实验的运行配置](../../configs/experiments.json)

## 复跑

先在环境准备时启用 `-WithFlashInfer -WithSass`。真实问答使用本机流式 HTTP 测试驱动；两条提示词、采样参数、输出上限及种子在 `workload.json` 中。

```powershell
.\work\r1-flashinfer\build.ps1
.\work\r1-flashinfer\build-replay.ps1
foreach ($task in 'Check','Quality','Speed') { .\work\r1-flashinfer\run.ps1 $task }
node work/r1-flashinfer/summarize.cjs

.\work\r1-residual\build.ps1
.\work\r1-residual\build-replay.ps1
foreach ($task in 'Check','Quality','Speed','NaturalSpeed','Count') { .\work\r1-residual\run.ps1 $task }
node work/r1-residual/summarize.cjs

.\work\r1-qk\build.ps1
foreach ($task in 'Audit','Quality','Speed','Trace') { .\work\r1-qk\run.ps1 $task }
.\work\r1-qk\disassemble.ps1
node work/r1-qk/summarize.cjs
.\work\r1-chat-ab\build.ps1
node work/r1-chat-ab/run.cjs
node work/r1-chat-ab/analyze.cjs
```
