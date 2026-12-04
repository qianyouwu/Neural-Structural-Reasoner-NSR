"""Task package 4: the faithful-dynamics NSR on the larger real knowledge graphs.

For each of Hetionet (1.8M training edges), CoDEx-L and DB100K this script

1. loads the graph with ``large_kg_loader`` (the original ``evaluate.py`` is left untouched),
2. encodes it with the dynamical model (``NSRDynamicERZC``: real W_ZZ / W_ZR / W_EZ synapses,
   the T-step ERZ equations, the neural jump-back and the 3-step WTA),
3. learns ``W_RR`` (symmetrised Oja) and the C layer (Hebbian, WTA-verified rules),
4. measures time and peak VRAM of every phase,
5. runs filtered tail ranking on the evaluation subsample with the model's own aggregation
   (``evaluate_filtered_tail`` of the original ``evaluate.py``, reused unchanged), and
6. exercises the streaming engine with a few hundred single-fact updates on the same graph.

The evaluation splits are subsampled with a fixed seed (filtered ranking scores all N entities per
query); the filter itself is built from the complete splits. Reported numbers are therefore
comparable in protocol to the small benchmarks but come from a subsample of the test graph.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/benchmark_large_kgs.py [--datasets Hetionet ...] [--eval-size 5000]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
from evaluate import evaluate_filtered_tail  # noqa: E402  (original, unchanged)
from large_kg_loader import LARGE_DATASETS, build_filter_known_complete, load_large_dataset  # noqa: E402

VRAM_LIMIT_GB = 4.5

# Hyper-parameters of the dynamical model on the larger graphs. The C-layer settings are those of
# FB15K-237 / YAGO3-10 (running_mean Hebbian, sparse hits): the dense C memory of WN18RR's setting
# is O(M * M * M) and infeasible for M = 470.
CONFIGS: Dict[str, Dict[str, Any]] = {
    "Hetionet": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                     C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=1024),
    "CoDEx-L": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                    C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=1024),
    "DB100K": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                   C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=1024),
}


def _peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024 ** 3


def _reset_peak() -> None:
    torch.cuda.reset_peak_memory_stats()


def run(name: str, eval_size: int, n_stream_updates: int, seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    data = load_large_dataset(name, eval_size=eval_size, seed=seed)
    n, m = data["N"], data["M"]
    train = np.ascontiguousarray(data["train"], dtype=np.int32)
    print(f"\n=== {name}: N={n:,} M={m:,} |train|={len(train):,} "
          f"eval valid/test={data['eval_size']} of {data['full_split_size']} ===", flush=True)
    res: Dict[str, Any] = {"dataset": name, "N": n, "M": m, "n_train": int(len(train)),
                           "eval_size": data["eval_size"], "full_split_size": data["full_split_size"]}

    torch.cuda.empty_cache()
    _reset_peak()
    model = D.NSRDynamicERZC(n, m, D.NSRConfig(**CONFIGS[name]))
    res["load_seconds"] = time.perf_counter() - t0

    t = time.perf_counter()
    model.encode_triples_array(train, already_unique=False)
    torch.cuda.synchronize()
    res["encode_seconds"] = time.perf_counter() - t
    res["encode_peak_gb"] = _peak_gb()
    print(f"  encode: {res['encode_seconds']:.1f}s, peak VRAM {res['encode_peak_gb']:.2f} GB", flush=True)

    t = time.perf_counter()
    model.learn_WRR_hebbian(seed=seed)
    torch.cuda.synchronize()
    res["wrr_seconds"] = time.perf_counter() - t
    print(f"  W_RR (symmetrised Oja): {res['wrr_seconds']:.1f}s", flush=True)

    _reset_peak()
    t = time.perf_counter()
    model.learn_C_layer(seed=seed, reset=True)
    torch.cuda.synchronize()
    res["c_layer_seconds"] = time.perf_counter() - t
    res["c_layer_peak_gb"] = _peak_gb()
    res["c_layer_routing"] = dict(getattr(model, "last_c_layer_routing", {}) or {})
    # the WTA-verified rule CSR is built lazily; materialise it before counting
    model._ensure_wta_verified_csr_gpu(1.0)
    n_rules = int(model._d_wta_rk_indptr[-1].item())
    # evidence that the neural dynamics really ran: the ERZ readout graph must be populated
    n_readout_edges = int(model._d_erz_ent_rel_tgts.numel())
    res["n_wta_rules"] = n_rules
    res["n_readout_edges"] = n_readout_edges
    print(f"  C layer: {res['c_layer_seconds']:.1f}s, peak VRAM {res['c_layer_peak_gb']:.2f} GB, "
          f"routing {res['c_layer_routing']}", flush=True)
    print(f"  WTA-verified 2-hop rules: {n_rules:,}; ERZ readout graph edges: {n_readout_edges:,} "
          f"(training edges {len(train):,})", flush=True)
    res["train_seconds_total"] = time.perf_counter() - t0
    res["vram_peak_gb"] = max(res["encode_peak_gb"], res["c_layer_peak_gb"])

    # filtered tail ranking with the model's own aggregation (original evaluate.py, unchanged)
    known_test = build_filter_known_complete(data, "test")
    for split in ("test", "valid"):
        t = time.perf_counter()
        metrics = evaluate_filtered_tail(
            model, data[split], known_test if split == "test" else build_filter_known_complete(data, split),
            use_c_layer=True, agg_mode="max", alpha=1.0, seed=seed,
        )
        metrics["seconds"] = time.perf_counter() - t
        metrics["n_eval"] = len(data[split])
        res[f"{split}_metrics"] = metrics
        print(f"  {split} ({len(data[split]):,} queries, filtered, max agg): MRR={metrics['MRR']:.4f} "
              f"H@1={metrics['Hits@1']:.2f} H@3={metrics['Hits@3']:.2f} H@10={metrics['Hits@10']:.2f} "
              f"[{metrics['seconds']:.1f}s]", flush=True)

    # streaming engine on the same graph: single-fact updates must reproduce a from-scratch rebuild
    if n_stream_updates > 0:
        from NSR_Dynamic_Streaming import NSRDynamicStreaming

        # the engine builds its own dynamical model from the training triples
        t = time.perf_counter()
        stream = NSRDynamicStreaming(n, m, D.NSRConfig(**CONFIGS[name]), data["train"], seed=seed)
        res["stream_init_seconds"] = time.perf_counter() - t
        rng = np.random.default_rng(seed)
        test_pool = data["filter_splits"]["test"]
        # updates that are NOT in the training graph: insert held-out test facts, then delete them
        picks = rng.choice(len(test_pool), size=min(n_stream_updates, len(test_pool)), replace=False)
        latencies: List[float] = []
        for i, p in enumerate(picks):
            h, r, tt = test_pool[int(p)]
            t = time.perf_counter()
            stream.insert_fact(int(h), int(r), int(tt))
            latencies.append(time.perf_counter() - t)
            t = time.perf_counter()
            stream.delete_fact(int(h), int(r), int(tt))
            latencies.append(time.perf_counter() - t)
        lat = np.asarray(latencies) * 1000.0
        res["stream"] = {"n_updates": int(len(lat)), "median_ms": float(np.median(lat)),
                         "p95_ms": float(np.percentile(lat, 95)), "max_ms": float(lat.max()),
                         "init_seconds": res["stream_init_seconds"]}
        res["vram_peak_gb"] = max(res["vram_peak_gb"], _peak_gb())
        print(f"  streaming: {len(lat)} single-fact updates, median {np.median(lat):.1f} ms, "
              f"p95 {np.percentile(lat, 95):.1f} ms, max {lat.max():.1f} ms", flush=True)
        del stream
        torch.cuda.empty_cache()

    res["total_seconds"] = time.perf_counter() - t0
    assert res["vram_peak_gb"] < VRAM_LIMIT_GB, f"peak VRAM {res['vram_peak_gb']:.2f} GB exceeds {VRAM_LIMIT_GB} GB"
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(LARGE_DATASETS), choices=list(LARGE_DATASETS))
    ap.add_argument("--eval-size", type=int, default=5000)
    ap.add_argument("--stream-updates", type=int, default=100)
    ap.add_argument("--output", type=Path, default=ROOT / "NSR" / "Results" / "large_kgs_dynamic.json")
    args = ap.parse_args()
    out: List[Dict[str, Any]] = []
    for name in args.datasets:
        out.append(run(name, args.eval_size, args.stream_updates, seed=42))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten {args.output}", flush=True)


if __name__ == "__main__":
    main()
