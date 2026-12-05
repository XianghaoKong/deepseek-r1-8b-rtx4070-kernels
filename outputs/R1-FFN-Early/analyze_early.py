import json
import subprocess
from bench_early import ARMS, BIN, DATA, KERNEL, OLD, OUT, ROOT, SPEED_ORDERS, TRACE_ORDERS
from bench import sha
from results import csv_rows, precision, speed, trace
from sass_schedule import examine


def main():
    settings=dict(data=DATA,out=OUT,arms=ARMS)
    result=dict(
        model="DeepSeek-R1-0528-Qwen3-8B",hardware=subprocess.check_output(
            ["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],text=True).strip(),
        prefix_tokens=64,teacher_forced_decode_steps=16,decode_batch=1,kv="F16",
        arms=dict(B="standalone residual kernel",D="four-warp fused residual at the end of the Q3 dots",
                  E="four-warp fused, early slot/FP16 coefficient and dependent FP32 activation loads; same reduction"),
        tpot="Per-round median of 16 decode-and-synchronize wall times; median over the rounds",
        tok_s="Per-round 16 divided by the sum of decode times in seconds; median over the rounds",
        ffn="36 layers from FFN RMSNorm through down, sum of on-stream GPU kernel durations; B includes its separate residual kernel",
        input_sha256=sha(DATA/"tokens.txt"),sidecar_sha256=sha(ROOT/"work/r1-ffn-sparse2/residuals.bin"),
        measured_dll_sha256=sha(BIN/"ggml-cuda.dll"),machine_code=examine(),
        speed=speed(False,**settings,speed_orders=SPEED_ORDERS),
        interleaved=speed(True,**settings,speed_orders=SPEED_ORDERS),
        trace=trace(**settings,trace_orders=TRACE_ORDERS,kernels=KERNEL),
        precision=precision(data=DATA,prior=OLD/"data",arms=ARMS,previous_arms="BDR"))
    result["prelaunch_gpu_utilization_pct"]={s:[int(x["gpu_pct"]) for x in csv_rows(DATA/(s+"-gpu.csv"))]
                                             for s in ("speed","interleaved","trace")}
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for key in ("speed","interleaved","trace","precision"): print(key,result[key]["arms"])
    print("SASS",result["machine_code"]["schedules"])


if __name__=="__main__": main()
