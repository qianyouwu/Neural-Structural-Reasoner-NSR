from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path("/home/wqy/ai/Neural-Structural-Reasoner-NSR")
mode = sys.argv[1]  # "head" or "v0"
if mode == "v0":
    sys.path.insert(0, str(ROOT / "NSR" / "_v0_baseline"))
else:
    sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(1, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as Dyn
from evaluate import build_filter_known, load_dataset

data = load_dataset("FB15K-237", ROOT / "KINSHIP_1990")
known = build_filter_known(data["train"], data["valid"], data["test"])

cfg = Dyn.NSRConfig(
    T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean",
    C_activity_threshold=0.5, C_rule_threshold=0.1, C_min_support=2,
    C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=2048,
)
m = Dyn.NSRDynamicERZC(data["N"], data["M"], cfg)
m.encode_triples(data["train"])
m.learn_WRR_hebbian(data["train"], n_passes=1, normalize="sigmoid", seed=42)
m.learn_C_layer(seed=42, reset=True)

# Run one 256-query batch for query + eval kernels
sub = data["test"][:256]
ths = [x[0] for x in sub]
trs = [x[1] for x in sub]
if mode == "head":
    _ = m.evaluate_filtered_gpu(
        sub, known, batch_size=256,
        use_WRR=True, use_C_layer=True, agg_mode="max", alpha=1.0,
        top_rules_fraction=1.0, ht_cap=8192,
    )
else:
    _ = m.query_batch_faithful_gpu(
        ths, trs, use_WRR=True, use_C_layer=True, agg_mode="max", alpha=1.0,
        top_rules_fraction=1.0, ht_cap=4096,
    )
torch.cuda.synchronize()
print(f"NCU driver ({mode}) complete.")
