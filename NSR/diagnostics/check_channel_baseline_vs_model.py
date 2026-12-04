"""Does the structural baseline of the channel benchmark reproduce the model's own query function?

``NSR_Unified_Gated_Dynamic.compute_channel_features`` rebuilds the score of the dynamical model
from raw channels (direct ERZ readout with W_RR, best WTA-verified two-hop path), and
``score_features`` with ``DEFAULT_WEIGHTS`` is meant to be the model's own aggregation, i.e. the
number ``verify_dynamic_scalable.py`` reports as ``FAITHFUL ACCURACY``. This script compares the
two query by query on the same trained model:

  * the score of every entity both methods score (they must agree to float rounding),
  * entities with a positive model score that the channel features do not keep (candidate set
    truncated at ``top_k``), which the original evaluation still ranks,
  * the two rule counts (rules above the confidence threshold vs. WTA-verified rule pairs).

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/diagnostics/check_channel_baseline_vs_model.py [--datasets YAGO3-10] [--queries 1500]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
import NSR_Unified_Gated_Dynamic as G  # noqa: E402
from benchmark_unified_gated import AGG, CONFIGS  # noqa: E402
from evaluate import build_filter_known, evaluate_filtered_tail, load_dataset  # noqa: E402


def run(name: str, n_queries: int, top_k: int, slow_reference: bool = True) -> bool:
    """Compare the channel baseline with the model's own query function on one dataset.

    Returns ``True`` when the two agree. Entities scored by both methods must have the same score and
    no entity with a positive model score may be missing from the channel candidates. With
    ``slow_reference`` the MRR is also compared with ``evaluate.py`` (random tie-break, at most 2e-3
    apart). The MRR of the ranking routine of ``verify_dynamic_scalable.py`` is always printed: it
    ranks the same scores but places a scored target before half of its ties (``ties // 2``).
    """
    data = load_dataset(name, ROOT / "KINSHIP_1990")
    n, m = data["N"], data["M"]
    agg, alpha = AGG[name]
    model = D.NSRDynamicERZC(n, m, D.NSRConfig(**CONFIGS[name]))
    model.encode_triples(data["train"])
    model.learn_WRR_hebbian(seed=42)
    model.learn_C_layer(seed=42, reset=True)
    model._ensure_wta_verified_csr_gpu(1.0)
    print(f"\n== {name} (agg={agg}, alpha={alpha}; {n_queries} test queries) ==", flush=True)
    print(f"  rules above the confidence threshold: {model.C_learning_stats['active_rules']:,} | "
          f"WTA-verified rule pairs in the query CSR: {int(model._d_wta_rk_indptr[-1].item()):,}", flush=True)

    test = [tuple(map(int, t)) for t in data["test"][:n_queries]]
    hs, rs = [h for h, _r, _t in test], [r for _h, r, _t in test]
    cf = G.compute_channel_features(model, list(zip(hs, rs)), top_k=top_k)
    ref = model.query_batch_faithful_gpu(hs, rs, use_WRR=True, use_C_layer=True, agg_mode=agg, alpha=alpha,
                                         top_rules_fraction=1.0, ht_cap=4096)

    max_diff = 0.0
    n_q_diff = 0
    n_truncated_q = 0
    n_truncated_pos = 0
    max_truncated_score = 0.0
    n_only_mine = 0
    examples: List[str] = []
    for b in range(len(test)):
        ents = cf.cand[b].tolist()
        s = G.score_features(cf.feat[b], G.DEFAULT_WEIGHTS, agg, alpha)
        mine = {int(e): float(v) for e, v in zip(ents, s)}
        theirs = {int(e): float(v) for e, v in ref[b].items() if float(v) > 0.0}
        common = [e for e in mine if e in theirs and (mine[e] > 0.0 or theirs[e] > 0.0)]
        diffs = [(abs(mine[e] - theirs[e]), e) for e in common]
        if diffs:
            d, e = max(diffs)
            if d > max_diff:
                max_diff = d
            if d > 1e-6:
                n_q_diff += 1
                if len(examples) < 5:
                    j = G.CHANNEL_INDEX
                    row = cf.feat[b][ents.index(e)]
                    examples.append(f"    q{b} entity {e}: model={theirs[e]:.6f} channels={mine[e]:.6f} "
                                    f"(direct={row[j['direct']]:.4f} wrr={row[j['wrr']]:.4f} c2max={row[j['c2max']]:.4f})")
        lost = [(v, e) for e, v in theirs.items() if e not in mine]
        if lost:
            n_truncated_q += 1
            n_truncated_pos += len(lost)
            max_truncated_score = max(max_truncated_score, max(v for v, _e in lost))
        n_only_mine += sum(1 for e, v in mine.items() if v > 0.0 and e not in theirs)

    print(f"  largest score difference on entities scored by both: {max_diff:.2e} "
          f"(queries with a difference > 1e-6: {n_q_diff})", flush=True)
    for line in examples:
        print(line, flush=True)
    print(f"  positive-score entities of the model missing from the channel candidates: {n_truncated_pos:,} "
          f"in {n_truncated_q} queries (largest dropped score {max_truncated_score:.4f})", flush=True)
    print(f"  positive-score channel candidates absent from the model's read-out: {n_only_mine:,}", flush=True)

    known = build_filter_known(data["train"], data["valid"], data["test"])
    mine_mrr = G.evaluate(cf, test, known, n, G.DEFAULT_WEIGHTS, agg_mode=agg, alpha=alpha, seed=42)["MRR"]
    from verify_dynamic_scalable import eval_sparse_dicts  # the repository's own ranking routine

    half_mrr = eval_sparse_dicts(ref, test, known, n)["MRR"]
    ok = max_diff <= 1e-6 and n_truncated_pos == 0 and n_only_mine == 0
    if slow_reference:
        theirs_mrr = evaluate_filtered_tail(model, test, known, use_c_layer=True, agg_mode=agg, alpha=alpha,
                                            seed=42, top_rules_fraction=1.0)["MRR"]
        ok = ok and abs(mine_mrr - theirs_mrr) <= 2e-3
        print(f"  MRR on these queries: channel baseline {mine_mrr:.4f} | evaluate.py {theirs_mrr:.4f} "
              f"(difference {mine_mrr - theirs_mrr:+.4f})", flush=True)
    print(f"  same scores ranked by verify_dynamic_scalable (scored target before half of its ties): "
          f"MRR {half_mrr:.4f}", flush=True)
    print(f"  [{'OK' if ok else 'FAIL'}] {name}", flush=True)
    del model, ref, cf
    torch.cuda.empty_cache()
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["WN18RR", "FB15K-237", "YAGO3-10"], choices=list(CONFIGS))
    ap.add_argument("--queries", type=int, default=1500)
    ap.add_argument("--top-k", type=int, default=4096)
    ap.add_argument("--no-slow-reference", action="store_true",
                    help="skip evaluate.py (slow); use for whole test sets")
    args = ap.parse_args()
    ok = all([run(name, args.queries, args.top_k, not args.no_slow_reference) for name in args.datasets])
    assert ok, "the channel baseline does not reproduce the model's own query function"
    print("\nCHANNEL BASELINE == MODEL'S OWN QUERY FUNCTION", flush=True)


if __name__ == "__main__":
    main()
