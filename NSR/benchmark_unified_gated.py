"""Learned channel aggregation for the faithful-dynamics NSR (paper Eq. 8), validation-tuned.

The dynamical model scores a candidate tail with a direct ERZ readout and with the best WTA-verified
two-hop path. This script asks whether the paper's second aggregation rule (``sum``, which pools
convergent evidence) and the other channels of the model help when their weights are *learned on the
validation split*:

  (a) structural baseline: the model's own aggregation (``max`` / ``add``), i.e. the published numbers
      of the dynamical model;
  (b) structural multi-channel: direct + W_RR + best two-hop path + summed two-hop evidence
      (+ three-hop channels when ``--with-3hop`` is given, from the repository's 3-hop discovery),
      weights fitted with Optuna on the **validation** split;
  (c) with popularity prior: (b) plus ``log1p(in-degree)`` as a non-structural channel;
  (d) with structural equivalence: (c) plus ``S_se``, the cosine similarity of the per-relation
      out-degree vectors of the head and the candidate over the ERZ readout graph (the static model's
      ``Concepts_Fallback`` similarity). It ignores the queried relation, so it is a head-specific
      prior; its weight is fitted like every other channel.

The test split is evaluated once per setting with the weights chosen on validation; it is never used
for the search. No test-set tuning.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/benchmark_unified_gated.py [--datasets WN18RR ...] [--trials 150]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
import NSR_Unified_Gated_Dynamic as G  # noqa: E402
from evaluate import build_filter_known, load_dataset  # noqa: E402

# Same hyper-parameters as verify_dynamic_scalable.py (part 2).
CONFIGS = {
    "WN18RR": dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_hebbian_mode="ema", C_min_support=2,
                   C_rule_threshold=0.1, erz_arena_cap=1024, erz_batch_size=4096),
    "FB15K-237": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                      C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=2048),
    "YAGO3-10": dict(T_thresh=0.102, W_RR_sigmoid_k=2.856, C_hebbian_mode="running_mean", C_min_support=2,
                     C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=2048),
}
AGG = {"WN18RR": ("max", 1.0), "FB15K-237": ("max", 1.0), "YAGO3-10": ("add", 1.216)}
# published numbers for orientation: Final_Results.md (static accelerated model) / paper Table 2
REFERENCE = {"WN18RR": (0.4795, 0.472), "FB15K-237": (0.2636, 0.3649), "YAGO3-10": (0.5881, 0.5893)}


def three_hop_rules(n: int, m: int, train: np.ndarray, t_thresh: float) -> List[Tuple[int, int, int, int, float]]:
    """Three-hop rules discovered by the repository's MITM search (NSR_Scalable_GPU.learn_C_3hop_layer)."""
    import NSR_Scalable_GPU as SG

    kw = {"C3_min_hits": 10, "C3_min_support": 10, "C3_rule_threshold": 0.15, "C3_max_deg_cap": 32}
    model = SG.NSRScalableGPU(n, m, SG.NSRScalableConfig(T_thresh=t_thresh, enable_3hop=True, **kw))
    model.encode_triples_array(np.ascontiguousarray(train, dtype=np.int32), already_unique=False)
    model.learn_C_3hop_layer()
    out = [(int(rk), int(r1), int(r2), int(r3), float(cf)) for rk, r1, r2, r3, cf, _h, _s in model.learned_3hop_rules]
    del model
    torch.cuda.empty_cache()
    return out


def run(name: str, n_trials: int, with_3hop: bool, seed: int = 42) -> Dict[str, object]:
    data = load_dataset(name, ROOT / "KINSHIP_1990")
    n, m = data["N"], data["M"]
    agg, alpha = AGG[name]
    known = build_filter_known(data["train"], data["valid"], data["test"])
    print(f"\n=== {name} (N={n:,}, M={m}, |train|={len(data['train']):,}, |valid|={len(data['valid']):,}, "
          f"|test|={len(data['test']):,}) ===", flush=True)

    model = D.NSRDynamicERZC(n, m, D.NSRConfig(**CONFIGS[name]))
    model.encode_triples(data["train"])
    model.learn_WRR_hebbian(seed=seed)
    model.learn_C_layer(seed=seed, reset=True)
    rules3 = three_hop_rules(n, m, np.asarray(data["train"]), float(CONFIGS[name]["T_thresh"])) if with_3hop else []
    if with_3hop:
        print(f"  3-hop rules from the repository's discovery: {len(rules3)}", flush=True)

    vq = [(int(h), int(r)) for h, r, _ in data["valid"]]
    tq = [(int(h), int(r)) for h, r, _ in data["test"]]
    t0 = time.perf_counter()
    cf_valid = G.compute_channel_features(model, vq, top_k=4096, use_3hop=with_3hop, rules3=rules3, use_se=True)
    cf_test = G.compute_channel_features(model, tq, top_k=4096, use_3hop=with_3hop, rules3=rules3, use_se=True)
    print(f"  channel features: valid {cf_valid.seconds:.1f}s, test {cf_test.seconds:.1f}s "
          f"(WTA-verified 2-hop rules: {cf_valid.n_rules})", flush=True)

    results: Dict[str, object] = {"dataset": name, "agg_mode": agg, "alpha": alpha}

    # (a) the model's own aggregation = the dynamical baseline
    base_w = dict(G.DEFAULT_WEIGHTS)
    results["a_structural_baseline"] = {
        "valid": G.evaluate(cf_valid, data["valid"], known, n, base_w, agg_mode=agg, alpha=alpha, seed=seed),
        "test": G.evaluate(cf_test, data["test"], known, n, base_w, agg_mode=agg, alpha=alpha, seed=seed),
    }

    # (b) structural channels, weights fitted on validation only
    t0 = time.perf_counter()
    w_b, info_b = G.fit_weights(cf_valid, data["valid"], known, n, agg_mode=agg, alpha=alpha,
                                n_trials=n_trials, seed=seed, with_pop=False)
    t_b = time.perf_counter() - t0
    results["b_structural_multichannel"] = {
        "weights": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in w_b.items()},
        "valid": G.evaluate(cf_valid, data["valid"], known, n, w_b, agg_mode=agg, alpha=alpha, seed=seed),
        "test": G.evaluate(cf_test, data["test"], known, n, w_b, agg_mode=agg, alpha=alpha, seed=seed),
        "tune_seconds": t_b, "trials": n_trials,
    }
    # (c) same weights but the popularity prior switched on, refitted on validation
    t0 = time.perf_counter()
    w_c, info_c = G.fit_weights(cf_valid, data["valid"], known, n, agg_mode=agg, alpha=alpha,
                                n_trials=n_trials, seed=seed, with_pop=True)
    t_c = time.perf_counter() - t0
    results["c_with_popularity"] = {
        "weights": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in w_c.items()},
        "valid": G.evaluate(cf_valid, data["valid"], known, n, w_c, agg_mode=agg, alpha=alpha, seed=seed),
        "test": G.evaluate(cf_test, data["test"], known, n, w_c, agg_mode=agg, alpha=alpha, seed=seed),
        "tune_seconds": t_c, "trials": n_trials,
    }
    # (d) popularity prior + structural-equivalence channel, refitted on validation
    t0 = time.perf_counter()
    w_d, info_d = G.fit_weights(cf_valid, data["valid"], known, n, agg_mode=agg, alpha=alpha,
                                n_trials=n_trials, seed=seed, with_pop=True, with_se=True)
    t_d = time.perf_counter() - t0
    results["d_with_structural_equivalence"] = {
        "weights": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in w_d.items()},
        "valid": G.evaluate(cf_valid, data["valid"], known, n, w_d, agg_mode=agg, alpha=alpha, seed=seed),
        "test": G.evaluate(cf_test, data["test"], known, n, w_d, agg_mode=agg, alpha=alpha, seed=seed),
        "tune_seconds": t_d, "trials": n_trials,
    }

    ref_final, ref_paper = REFERENCE[name]
    print(f"  {'setting':<28s} {'valid MRR':>9s} {'test MRR':>9s} {'H@1':>6s} {'H@3':>6s} {'H@10':>6s}")
    for key, label in (("a_structural_baseline", "(a) structural baseline"),
                       ("b_structural_multichannel", "(b) structural multi-channel"),
                       ("c_with_popularity", "(c) with popularity prior"),
                       ("d_with_structural_equivalence", "(d) with struct. equivalence")):
        r = results[key]
        print(f"  {label:<28s} {r['valid']['MRR']:9.4f} {r['test']['MRR']:9.4f} {r['test']['Hits@1']:6.2f} "
              f"{r['test']['Hits@3']:6.2f} {r['test']['Hits@10']:6.2f}", flush=True)
    print(f"  reference: dynamical model in this repo (verify_dynamic_scalable) / Final_Results.md "
          f"{ref_final:.4f} / paper Table 2 {ref_paper:.4f}")
    print(f"  (b) weights: {results['b_structural_multichannel']['weights']}")
    print(f"  (c) weights: {results['c_with_popularity']['weights']}")
    print(f"  (d) weights: {results['d_with_structural_equivalence']['weights']}", flush=True)
    del model
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["WN18RR", "FB15K-237", "YAGO3-10"], choices=list(CONFIGS))
    ap.add_argument("--trials", type=int, default=150)
    ap.add_argument("--with-3hop", action="store_true", help="add the three-hop channels (slower)")
    ap.add_argument("--output", type=Path, default=ROOT / "NSR" / "Results" / "unified_gated_dynamic.json")
    args = ap.parse_args()
    out = []
    for name in args.datasets:
        out.append(run(name, args.trials, args.with_3hop))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
