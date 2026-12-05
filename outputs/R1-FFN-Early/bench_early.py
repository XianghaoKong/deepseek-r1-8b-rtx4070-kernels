import argparse
from itertools import permutations
import sys
from prepare_early import OLD, OUT, ROOT, WARP4, WORK

sys.path.append(str(WARP4))
from bench import MODELS as PREVIOUS_MODELS, fixtures, stage

BIN,DATA=WORK/"bin",WORK/"data"
ARMS="BDE"
MODELS={**PREVIOUS_MODELS,"E":PREVIOUS_MODELS["D"]}
SPEED_ORDERS=["".join(o) for o in permutations(ARMS)]
TRACE_ORDERS=["BDE","DEB","EBD"]
KERNEL={"B":"mul_mat_vec_q","D":"mul_mat_vec_q_residual_warp4","E":"mul_mat_vec_q_residual_early"}


if __name__=="__main__":
    tasks=["precision","audit","speed","interleaved","trace"]
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["all",*tasks],default="all",nargs="?")
    selected=p.parse_args().stage
    fixtures(DATA, require_audit=selected in ('all','audit'))
    for name in (tasks if selected=="all" else [selected]):
        stage(name,bin_dir=BIN,data=DATA,models=MODELS,speed_orders=SPEED_ORDERS,
              trace_orders=TRACE_ORDERS,quality_order=ARMS+"R")
