# 提前加载残差，让访存与点积重叠

E 保留 D 的四个 warp 和归约顺序，在 Q3_K 点积前读取残差索引、系数和依赖索引的激活。完整补丁可对固定提交的干净 llama.cpp 使用 `git apply --check` 检查。

D/E 的第 0 层主核中位时间 104.88 → 100.74 µs，DRAM 吞吐占持续峰值 88.98% → 92.69%，每发射指令的 long-scoreboard 等待 9.65 → 9.13。使用寄存器 92 → 96，均按 96 个分配，理论占用率均为 41.67%。整模型 B/D/E 吞吐中位数分别为 92.44、92.06、93.14 token/s。测试中的 B/D/E 算子输出和 logits 逐位一致。

## 源码和数据

- 关键源码　[R1-FFN-Early/early.cuh](../../outputs/R1-FFN-Early/early.cuh) · [R1-FFN-Early/llama-cuda.patch](../../outputs/R1-FFN-Early/llama-cuda.patch) · [R1-FFN-Early/bench_early.py](../../outputs/R1-FFN-Early/bench_early.py) · [R1-FFN-Early/profile_de.py](../../outputs/R1-FFN-Early/profile_de.py) · [R1-FFN-Early/sass_schedule.py](../../outputs/R1-FFN-Early/sass_schedule.py)
- 测量记录　[R1-FFN-Early/interleaved-rounds.csv](../../outputs/R1-FFN-Early/interleaved-rounds.csv) · [R1-FFN-Early/trace-rounds.csv](../../outputs/R1-FFN-Early/trace-rounds.csv) · [R1-FFN-Early/sass-order.csv](../../outputs/R1-FFN-Early/sass-order.csv) · [R1-FFN-Early/ncu-rounds.csv](../../outputs/R1-FFN-Early/ncu-rounds.csv) · [R1-FFN-Early/ncu-de-summary.json](../../outputs/R1-FFN-Early/ncu-de-summary.json) · [R1-FFN-Early/results.json](../../outputs/R1-FFN-Early/results.json)
- [本组及其他实验的运行配置](../../configs/experiments.json)

## 复跑

仅测速度可直接按仓库根目录的 REPRODUCE.md 操作。完整精度与 SASS 对照需要先完成实验 05，并用 `-WithSass` 准备工具。NCU 在相同前缀后的首个解码步仅选第 0 层一个 up/gate 主核，使用自然缓存、应用重放和相同过滤器规则。普通测速启用 CUDA Graph。

```powershell
.\outputs\R1-FFN-Early\build.ps1
python outputs/R1-FFN-Early/bench_early.py interleaved
python outputs/R1-FFN-Early/profile_de.py

# 含精度与逐层 FFN 时间线的完整采集
python outputs/R1-FFN-Early/bench_early.py all
python outputs/R1-FFN-Early/analyze_early.py
```
