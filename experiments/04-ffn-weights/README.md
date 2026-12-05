# 宽加载与 Q3_K 权重压缩

先把每线程四次 4 字节加载改成一次 16 字节加载，检查降低加载指令数的收益。再只替换 36 层 up/gate 的存储格式，直接减少需要从显存读取的权重字节。

宽加载两种分工的速度接近。仅将 72 个矩阵改为 Q3_K 时，第 0 层读量从 54.01 到 41.28 MiB，36 层 up/gate 耗时从 4.36 到 3.36 ms/token。吞吐从 86.65 到 95.11 token/s。16 个位置的首选 token 与 Q4_K 有 7 处不同。

## 源码和数据

- 关键源码　[R1-FFN-Wide/ffn-read.cuh](../../outputs/R1-FFN-Wide/ffn-read.cuh) · [R1-FFN-Wide/run.cjs](../../outputs/R1-FFN-Wide/run.cjs) · [R1-FFN-Q3K/fetch.py](../../outputs/R1-FFN-Q3K/fetch.py) · [R1-FFN-Q3K/make_model.py](../../outputs/R1-FFN-Q3K/make_model.py) · [R1-FFN-Q3K/measure.cpp](../../outputs/R1-FFN-Q3K/measure.cpp) · [R1-FFN-Q3K/run.py](../../outputs/R1-FFN-Q3K/run.py)
- 测量记录　[R1-FFN-Wide/trace-rounds.csv](../../outputs/R1-FFN-Wide/trace-rounds.csv) · [R1-FFN-Q3K/speed-rounds.csv](../../outputs/R1-FFN-Q3K/speed-rounds.csv) · [R1-FFN-Q3K/results.json](../../outputs/R1-FFN-Q3K/results.json) · [R1-FFN-Q3K/operator-precision.csv](../../outputs/R1-FFN-Q3K/operator-precision.csv) · [R1-FFN-Q3K/logits-precision.csv](../../outputs/R1-FFN-Q3K/logits-precision.csv) · [configs/q3k-tensor-sha256.json](../../configs/q3k-tensor-sha256.json)
- [本组及其他实验的运行配置](../../configs/experiments.json)

## 复跑

Q3_K 从固定的官方 BF16 up/gate 矩阵量化。`make_model.py` 生成 GGUF、逐张量校验和位置清单；提交的 `q3k-tensor-sha256.json` 包含目标模型的 399 个张量摘要。宽加载先生成 stock logits，供后续分析交叉校验。`run.py all` 包含硬件计数器采集。

```powershell
.\outputs\R1-FFN-Wide\build.ps1
node outputs/R1-FFN-Wide/run.cjs all
node outputs/R1-FFN-Wide/analyze.cjs

python outputs/R1-FFN-Q3K/make_model.py
.\outputs\R1-FFN-Q3K\build.ps1
python outputs/R1-FFN-Q3K/run.py all
python outputs/R1-FFN-Q3K/analyze.py
```
