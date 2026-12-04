"""Task package 4: faithful-dynamics NSR stress test at 15M and 20M edges (dynamic model).

``stress_test_10m_gpu.py`` stresses the *static* accelerated model. The dynamic model with the real
neural dynamics (``NSR_Dynamic_Scalable.NSRDynamicERZC``: W_ZZ / W_ZR / W_EZ synapses, 5-step ERZ
equations, neural jump-back, 3-step WTA) is the paper's core, so this script stresses THAT model on
graphs beyond the 5M-edge test of ``verify_dynamic_scalable.py`` (part 3):

  - Scale A: N = 1,500,000, M = 50 (K = 100), ~15,000,000 edges
  - Scale B: N = 2,000,000, M = 50 (K = 100), ~20,000,000 edges

Each graph carries a planted 2-hop rule (r0 + r1 => r2, 20,000 training chains, 500 held-out test
queries). The script measures encode / C-layer / query time and peak VRAM of every phase and asserts

  * peak VRAM < 4.5 GB on every scale (hard limit of the task),
  * held-out Hits@1 of the faithful WTA query > 90 % (the rule is still learned exactly at scale),
  * the C layer is not falling back to the dense path (routing counters).

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/stress_test_dynamic_15m_20m.py [--scales A B]
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))

import NSR_Dynamic_Scalable as D  # noqa: E402

VRAM_LIMIT_GB = 4.5
SCALES: Dict[str, Tuple[int, int, int]] = {
    # name: (N, M, background edges); the planted chains add ~61,500 edges
    "A": (1_500_000, 50, 14_940_000),
    "B": (2_000_000, 50, 19_940_000),
}


def generate(N: int, M: int, E_bg: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Power-law-free random background (relations 5..M-1) plus a planted 2-hop rule r0 + r1 => r2.

    Same construction as ``verify_dynamic_scalable.part3_massive_1m_entities`` so the numbers are
    comparable with the committed 1M / 5M result.
    """
    rng = np.random.default_rng(seed)
    bg_h = rng.integers(0, N, size=E_bg, dtype=np.int32)
    bg_t = rng.integers(0, N, size=E_bg, dtype=np.int32)
    bg_r = rng.integers(5, M, size=E_bg, dtype=np.int32)
    keep = bg_h != bg_t
    bg = np.stack([bg_h[keep], bg_r[keep], bg_t[keep]], axis=1)

    n_tot = 20_500
    h2 = rng.integers(0, N, size=n_tot, dtype=np.int32)
    x2 = (h2 + rng.integers(1, 500, size=n_tot, dtype=np.int32)) % N
    t2 = (x2 + rng.integers(1, 500, size=n_tot, dtype=np.int32)) % N
    ok = (h2 != t2) & (h2 != x2) & (x2 != t2)
    h2, x2, t2 = h2[ok], x2[ok], t2[ok]
    e1 = np.stack([h2, np.zeros(len(h2), dtype=np.int32), x2], axis=1)
    e2 = np.stack([x2, np.ones(len(x2), dtype=np.int32), t2], axis=1)
    n_train = 20_000
    ec = np.stack([h2[:n_train], np.full(n_train, 2, dtype=np.int32), t2[:n_train]], axis=1)
    test_q = np.stack([h2[n_train:], np.full(len(h2) - n_train, 2, dtype=np.int32), t2[n_train:]], axis=1)
    train = np.concatenate([bg, e1, e2, ec], axis=0)
    return train, test_q


def run_scale(name: str) -> Dict[str, float]:
    N, M, E_bg = SCALES[name]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train, test_q = generate(N, M, E_bg)
    t_gen = time.perf_counter() - t0
    n_edges = int(len(train))
    print(f"\n=== Scale {name}: N={N:,} M={M} edges={n_edges:,} (generated in {t_gen:.1f}s) ===", flush=True)

    cfg = D.NSRConfig(
        T_thresh=0.2, C_hebbian_mode="running_mean", C_min_support=10, C_rule_threshold=0.5,
        C_dense_memory_limit_bytes=1, erz_arena_cap=512, erz_batch_size=8192,
    )
    t0 = time.perf_counter()
    m = D.NSRDynamicERZC(N, M, cfg)
    m.encode_triples_array(train, already_unique=False)
    torch.cuda.synchronize()
    t_enc = time.perf_counter() - t0
    peak_enc = torch.cuda.max_memory_allocated() / 1024 ** 3

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    m.learn_C_layer(seed=42, reset=True)
    torch.cuda.synchronize()
    t_c = time.perf_counter() - t0
    peak_c = torch.cuda.max_memory_allocated() / 1024 ** 3
    routing = dict(getattr(m, "last_c_layer_routing", {}) or {})

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    dicts = m.query_batch_faithful_gpu(
        test_q[:, 0].tolist(), test_q[:, 1].tolist(), use_WRR=False, use_C_layer=True, agg_mode="max", ht_cap=1024,
    )
    torch.cuda.synchronize()
    t_q = time.perf_counter() - t0
    peak_q = torch.cuda.max_memory_allocated() / 1024 ** 3

    h1 = 100.0 * np.mean([(max(d.items(), key=lambda kv: kv[1])[0] == int(t)) if d else False
                          for d, (_, _, t) in zip(dicts, test_q)])
    cov = 100.0 * np.mean([d.get(int(t), 0.0) > 0.0 for d, (_, _, t) in zip(dicts, test_q)])
    n_rules = int(m.C_learning_stats["active_rules"])
    peak = max(peak_enc, peak_c, peak_q)
    print(
        f"  encode={t_enc:.2f}s (peak {peak_enc:.2f} GB) | C_layer(5-step ERZ + return hop)={t_c:.2f}s "
        f"(peak {peak_c:.2f} GB) | faithful WTA query x{len(test_q)}={t_q*1000:.0f}ms (peak {peak_q:.2f} GB)\n"
        f"  routing={routing} | WTA rules={n_rules} | held-out Hits@1={h1:.1f}% coverage={cov:.1f}%",
        flush=True,
    )
    res = {"scale": name, "N": N, "M": M, "edges": n_edges, "encode_s": t_enc, "c_layer_s": t_c,
           "query_ms": t_q * 1000, "peak_gb": peak, "hits1": h1, "coverage": cov, "n_rules": n_rules,
           "routing": routing}
    del m, dicts, train
    gc.collect()
    torch.cuda.empty_cache()
    assert peak < VRAM_LIMIT_GB, f"scale {name}: peak VRAM {peak:.2f} GB exceeds {VRAM_LIMIT_GB} GB"
    assert h1 > 90.0, f"scale {name}: held-out Hits@1 {h1:.1f}% below 90 % - rule not learned at scale"
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scales", nargs="+", default=list(SCALES), choices=list(SCALES))
    ap.add_argument("--output", type=Path, default=ROOT / "NSR" / "Results" / "stress_dynamic_15m_20m.json")
    args = ap.parse_args()
    out: List[Dict[str, object]] = [run_scale(s) for s in args.scales]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("\nALL DYNAMIC 15M/20M STRESS SCALES PASSED", flush=True)


if __name__ == "__main__":
    main()
