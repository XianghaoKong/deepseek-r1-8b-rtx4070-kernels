# 残差修正的拆分、融合与四个 warp 分工

每块 256 个 Q3_K 权重中，选择与 BF16 参考绝对误差最大的两处，记录索引和 FP16 差值。B 用独立 CUDA 核处理修正，C 在主核末尾处理，D 把这部分工作均分给四个 warp。

与仅 up/gate 使用 BF16 的参考相比，纯 Q3_K 的 FFN 相对 L2 误差为 9.84%，修正后为 9.59%。B 比 C 快。D 把第 0 层屏障等待占比从 C 的 15.95% 降到 5.41%，整模型仍略慢于 B。

## 源码和数据

- 关键源码　[R1-FFN-Sparse-2/weights.py](../../outputs/R1-FFN-Sparse-2/weights.py) · [R1-FFN-Sparse-2/residual.cuh](../../outputs/R1-FFN-Sparse-2/residual.cuh) · [R1-FFN-Sparse-2/prepare.py](../../outputs/R1-FFN-Sparse-2/prepare.py) · [R1-FFN-Sparse-2/profile_layer0.py](../../outputs/R1-FFN-Sparse-2/profile_layer0.py) · [R1-FFN-Warp4/warp4.cuh](../../outputs/R1-FFN-Warp4/warp4.cuh) · [R1-FFN-Warp4/bench.py](../../outputs/R1-FFN-Warp4/bench.py)
- 测量记录　[R1-FFN-Sparse-2/interleaved-rounds.csv](../../outputs/R1-FFN-Sparse-2/interleaved-rounds.csv) · [R1-FFN-Sparse-2/results.json](../../outputs/R1-FFN-Sparse-2/results.json) · [R1-FFN-Sparse-2/ncu-layer0-metrics.csv](../../outputs/R1-FFN-Sparse-2/ncu-layer0-metrics.csv) · [R1-FFN-Warp4/interleaved-rounds.csv](../../outputs/R1-FFN-Warp4/interleaved-rounds.csv) · [R1-FFN-Warp4/layer0-rounds.csv](../../outputs/R1-FFN-Warp4/layer0-rounds.csv)
- [本组及其他实验的运行配置](../../configs/experiments.json)

## 复跑

先完成实验 04 的 Q3_K 构建与精度运行。B/C/D 使用同一份残差数据，BF16 参考仅替换 up/gate，其余权重相同。第 0 层诊断按 CPU profiler 开关排除 prefill，普通速度测试另行运行。

```powershell
python outputs/R1-FFN-Sparse-2/weights.py sidecar
python outputs/R1-FFN-Sparse-2/weights.py reference
.\outputs\R1-FFN-Sparse-2\build.ps1
.\outputs\R1-FFN-Sparse-2\build.ps1 -Part Driver -Interleaved
python outputs/R1-FFN-Sparse-2/run.py all
python outputs/R1-FFN-Sparse-2/run.py interleaved
python outputs/R1-FFN-Sparse-2/profile_layer0.py
python outputs/R1-FFN-Sparse-2/check_math.py
python outputs/R1-FFN-Sparse-2/analyze.py
python outputs/R1-FFN-Sparse-2/analyze_layer0.py

.\outputs\R1-FFN-Warp4\build.ps1
python outputs/R1-FFN-Warp4/bench.py all
python outputs/R1-FFN-Warp4/ncu_warp4.py
python outputs/R1-FFN-Warp4/results.py
```
