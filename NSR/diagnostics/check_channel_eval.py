"""Cross-check the sparse channel evaluation against a dense reference (development aid).

``NSR_Unified_Gated_Dynamic.evaluate`` ranks a query against all N entities without building an
(N,) score vector: the candidates carry the structural channels and the entities outside the
candidate set can only receive the popularity prior. This script verifies that shortcut against the
obvious dense implementation (one score vector per query, filtered ranking as in evaluate.py) for
several weight settings, on every dataset of the benchmark.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/diagnostics/check_channel_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
import NSR_Unified_Gated_Dynamic as G  # noqa: E402
from benchmark_unified_gated import AGG, CONFIGS  # noqa: E402
from evaluate import build_filter_known, load_dataset  # noqa: E402


def dense_evaluate(cf: G.ChannelFeatures, triples, known, n: int, w: Dict[str, float], agg: str, seed: int = 42,
                   alpha: float = 1.0
                   ) -> Dict[str, float]:
    """Reference: a dense (N,) score vector per query, exactly as evaluate.py ranks."""
    rng = np.random.default_rng(seed)
    ranks = []
    for b, (h, r, t) in enumerate(triples):
        full = np.zeros(n, dtype=np.float64)
        full[cf.cand[b]] = G.score_features(cf.feat[b], w, agg, alpha).astype(np.float64)
        if cf.pop_all is not None and w.get("w_pop", 0.0) > 0.0:
            # the popularity prior applies to every entity; candidates already carry it in their row
            outside = np.ones(n, dtype=bool)
            outside[cf.cand[b]] = False
            full[outside] += w["w_pop"] * cf.pop_all[outside]
        for e in known.get((int(h), int(r)), set()):
            if e != t:
                full[e] = -np.inf
        full += rng.uniform(0.0, 1e-6, n)
        target = full[t]
        rank = 1 + int(np.count_nonzero(full > target + 1e-12))
        rank += int(np.count_nonzero((np.abs(full - target) <= 1e-12) & (np.arange(n) < t)))
        ranks.append(rank)
    arr = np.asarray(ranks, dtype=np.float64)
    return {"MRR": float((1.0 / arr).mean()), "Hits@1": float(100.0 * np.mean(arr <= 1)),
            "Hits@10": float(100.0 * np.mean(arr <= 10))}


def dense_no_noise_evaluate(cf: G.ChannelFeatures, triples, known, n: int, w: Dict[str, float], agg: str,
                            alpha: float = 1.0) -> Dict[str, float]:
    """Dense reference WITHOUT noise: every tie is broken by entity index (lower index first).

    ``G.evaluate(..., tie="index")`` implements the same rule on the sparse representation, so the
    two must agree query by query to floating-point rounding. Any larger difference is a real bug in
    the sparse ranking (candidate bookkeeping, filtering, or the entities outside the candidate set).
    """
    ranks = []
    for b, (h, r, t) in enumerate(triples):
        full = np.zeros(n, dtype=np.float64)
        full[cf.cand[b]] = G.score_features(cf.feat[b], w, agg, alpha).astype(np.float64)
        if cf.pop_all is not None and w.get("w_pop", 0.0) > 0.0:
            outside = np.ones(n, dtype=bool)
            outside[cf.cand[b]] = False
            full[outside] += w["w_pop"] * cf.pop_all[outside]
        for e in known.get((int(h), int(r)), set()):
            if e != t:
                full[e] = -np.inf
        target = full[int(t)]
        rank = 1 + int(np.count_nonzero(full > target + 1e-12))
        rank += int(np.count_nonzero((np.abs(full - target) <= 1e-12) & (np.arange(n) < int(t))))
        ranks.append(rank)
    arr = np.asarray(ranks, dtype=np.float64)
    return {"MRR": float((1.0 / arr).mean()), "Hits@1": float(100.0 * np.mean(arr <= 1)),
            "Hits@10": float(100.0 * np.mean(arr <= 10))}


def main() -> None:
    ROOT = Path(__file__).resolve().parents[2]
    zero = {k: 0.0 for k in G.DEFAULT_WEIGHTS}
    settings = {
        "default (baseline)": dict(G.DEFAULT_WEIGHTS),
        "pop only": dict(zero, w_pop=1.0),
        "direct + pop": dict(zero, w_direct=1.0, w_pop=0.3),
        "all channels": dict(zero, w_direct=1.0, w_wrr=0.5, w_c2max=1.0, w_c2sum=0.8, alpha_2=1.0, w_pop=0.1),
    }
    n_fail = 0
    for name in ("WN18RR", "FB15K-237", "YAGO3-10"):
        data = load_dataset(name, ROOT / "KINSHIP_1990")
        n, m = data["N"], data["M"]
        known = build_filter_known(data["train"], data["valid"], data["test"])
        agg, alpha = AGG[name]
        model = D.NSRDynamicERZC(n, m, D.NSRConfig(**CONFIGS[name]))
        model.encode_triples(data["train"])
        model.learn_WRR_hebbian(seed=42)
        model.learn_C_layer(seed=42, reset=True)
        test = data["test"][:4000] if len(data["test"]) > 4000 else data["test"]
        cf = G.compute_channel_features(model, [(int(h), int(r)) for h, r, _ in test], top_k=4096)
        print(f"\n== {name} (N={n:,}, queries={len(test):,}) ==", flush=True)
        for label, w in settings.items():
            # (1) deterministic check: sparse index tie-break == dense index tie-break, no noise.
            # This is the real correctness test; the tolerance only covers float64 summation order.
            ref0 = dense_no_noise_evaluate(cf, test, known, n, w, agg, alpha)["MRR"]
            mine0 = G.evaluate(cf, test, known, n, w, agg_mode=agg, alpha=alpha, tie="index")["MRR"]
            ok = abs(mine0 - ref0) <= 1e-9
            # (2) semantic check: random tie-break (as evaluate.py) has the same mean as the noisy
            # dense reference. Both sides are averaged over seeds; the tolerance covers the full
            # seed-to-seed variance of BOTH implementations (ties dominate "default").
            mine = np.array([G.evaluate(cf, test, known, n, w, agg_mode=agg, alpha=alpha, seed=s)["MRR"] for s in range(5)])
            ref = np.array([dense_evaluate(cf, test, known, n, w, agg, seed=s, alpha=alpha)["MRR"] for s in range(5)])
            diff = float(mine.mean() - ref.mean())
            tol = max(2e-3, 3.0 * float(np.sqrt(mine.var(ddof=1) + ref.var(ddof=1)) / np.sqrt(5)))
            ok = ok and abs(diff) <= tol
            n_fail += int(not ok)
            print(f"  [{'OK' if ok else 'FAIL'}] {label:20s} index: sparse={mine0:.6f} dense={ref0:.6f} "
                  f"(d={mine0-ref0:+.1e}) | random: sparse={mine.mean():.4f} dense={ref.mean():.4f} "
                  f"diff={diff:+.4f} (tol {tol:.4f})", flush=True)
        del model
    assert n_fail == 0, f"{n_fail} setting(s) disagree with the dense reference"
    print("\nSPARSE CHANNEL EVALUATION == DENSE REFERENCE", flush=True)


if __name__ == "__main__":
    main()
