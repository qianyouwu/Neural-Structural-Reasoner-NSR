"""Structural-evidence coverage of the test targets: how often can the dynamical model score them at all?

For every test query the channel features hold the entities that receive a structural score (direct
ERZ readout with W_RR, or a WTA-verified two-hop path). The held-out tail of a test triple is never
an edge of the training graph, so it only gets a positive score when the model reaches it through
``W_RR`` or through a rule. This script measures, per dataset,

  * the share of test queries whose target receives a positive structural score, and
  * how many candidates receive a positive structural score per query.

A target without structural evidence can only be ranked through ties (or a prior such as
popularity), and the more positively scored candidates a query has, the lower such a target ends
up. Both numbers together explain differences of the filtered MRR between datasets better than the
raw read-out size does.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/diagnostics/measure_structural_coverage.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
import NSR_Unified_Gated_Dynamic as G  # noqa: E402
from benchmark_large_kgs import CONFIGS as LARGE_CONFIGS  # noqa: E402
from benchmark_unified_gated import AGG, CONFIGS  # noqa: E402
from evaluate import load_dataset  # noqa: E402
from large_kg_loader import load_large_dataset  # noqa: E402


def coverage(model: D.NSRDynamicERZC, test: Sequence[Tuple[int, int, int]], agg: str, alpha: float) -> Tuple[float, float, float]:
    cf = G.compute_channel_features(model, [(int(h), int(r)) for h, r, _ in test], top_k=4096)
    covered = 0
    sizes: list = []
    for b, (_h, _r, t) in enumerate(test):
        ents = cf.cand[b]
        s = G.score_features(cf.feat[b], G.DEFAULT_WEIGHTS, agg, alpha)
        sizes.append(int(np.count_nonzero(s > 0.0)))
        pos = np.flatnonzero(ents == int(t))
        covered += int(pos.size > 0 and s[pos[0]] > 0.0)
    return 100.0 * covered / max(1, len(test)), float(np.median(sizes)), float(np.percentile(sizes, 90))


def report(name: str, model: D.NSRDynamicERZC, test: Sequence[Tuple[int, int, int]], agg: str, alpha: float) -> None:
    share, median, p90 = coverage(model, test, agg, alpha)
    print(f"{name:10s} queries={len(test):>5,} | target with a positive structural score: {share:5.1f}% | "
          f"positively scored candidates per query: median {median:.0f}, 90th percentile {p90:.0f}", flush=True)


def main() -> None:
    for name in ("WN18RR", "FB15K-237", "YAGO3-10"):
        data = load_dataset(name, ROOT / "KINSHIP_1990")
        agg, alpha = AGG[name]
        model = D.NSRDynamicERZC(data["N"], data["M"], D.NSRConfig(**CONFIGS[name]))
        model.encode_triples(data["train"])
        model.learn_WRR_hebbian(seed=42)
        model.learn_C_layer(seed=42, reset=True)
        report(name, model, data["test"], agg, alpha)
        del model
        torch.cuda.empty_cache()
    for name in ("Hetionet", "CoDEx-L", "DB100K"):
        data = load_large_dataset(name, eval_size=3000)
        model = D.NSRDynamicERZC(data["N"], data["M"], D.NSRConfig(**LARGE_CONFIGS[name]))
        model.encode_triples_array(np.ascontiguousarray(data["train"], dtype=np.int32), already_unique=False)
        model.learn_WRR_hebbian(seed=42)
        model.learn_C_layer(seed=42, reset=True)
        report(name, model, data["test"], "max", 1.0)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
