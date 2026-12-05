# 长上下文 Attention 分片和 KV 缓存

先扫 512、2048、4096 和 8192 个历史位置，再固定 8K 历史做两项单变量对照。分片实验保持 F16 KV；缓存实验保持 17 个分片。

相对 17 片，8 片的整模型单步耗时约低 0.20%。固定 17 片时，F16 → Q8_0 使进程专用显存少 600 MiB，单步耗时约低 0.63%；64 个观测位置有 2 个改变了首选 token。分片、KV 两项使用各自的对照组。

## 源码和数据

- 关键源码　[r1-long-attn/measure.cpp](../../work/r1-long-attn/measure.cpp) · [r1-attn-splits/prepare.cjs](../../work/r1-attn-splits/prepare.cjs) · [r1-attn-splits/run.cjs](../../work/r1-attn-splits/run.cjs) · [r1-kv-formats/prepare-backend.cjs](../../work/r1-kv-formats/prepare-backend.cjs) · [r1-kv-formats/memory.hpp](../../work/r1-kv-formats/memory.hpp) · [r1-kv-formats/run.cjs](../../work/r1-kv-formats/run.cjs)
- 测量记录　[R1-Long-Context-Attention/baseline-summary.csv](../../outputs/R1-Long-Context-Attention/baseline-summary.csv) · [R1-Long-Context-Attention/counter-samples.csv](../../outputs/R1-Long-Context-Attention/counter-samples.csv) · [R1-8K-Attention-Splits/paired-rounds.csv](../../outputs/R1-8K-Attention-Splits/paired-rounds.csv) · [R1-8K-Attention-Splits/precision-steps.csv](../../outputs/R1-8K-Attention-Splits/precision-steps.csv) · [R1-8K-KV-F16-vs-Q8_0/speed-paired.csv](../../outputs/R1-8K-KV-F16-vs-Q8_0/speed-paired.csv) · [R1-8K-KV-F16-vs-Q8_0/memory-rounds.csv](../../outputs/R1-8K-KV-F16-vs-Q8_0/memory-rounds.csv) · [R1-8K-KV-F16-vs-Q8_0/precision-steps.csv](../../outputs/R1-8K-KV-F16-vs-Q8_0/precision-steps.csv)
- [本组及其他实验的运行配置](../../configs/experiments.json)

## 复跑

两种 KV 格式都设置 9216 个位置的容量，8192 是输入长度。第一轮 stock probe 保留后端原生分片数，正式 F16/Q8_0 对照均固定 17 片。精度比较逐步喂入相同的后续 token。

```powershell
.\work\r1-long-attn\build.ps1
foreach ($task in 'Speed','Shape','Trace') { .\work\r1-long-attn\run.ps1 $task }
node work/r1-long-attn/baseline.cjs
.\work\r1-long-attn\collect-counters.ps1
node work/r1-long-attn/counters.cjs

.\work\r1-attn-splits\build.ps1
node work/r1-attn-splits/run.cjs all
node work/r1-attn-splits/timing.cjs
node work/r1-attn-splits/precision.cjs

.\work\r1-kv-formats\build.ps1 -StockOnly
node work/r1-kv-formats/run.cjs probe
.\work\r1-kv-formats\build-backend.ps1
node work/r1-kv-formats/run.cjs all
foreach ($job in 'timing','precision','memory','compare') { node "work/r1-kv-formats/$job.cjs" }
```
