"""Differential verification of the ERZ kernels and ``learn_C_layer`` in NSR_Dynamic_Scalable.

Complements ``verify_dynamic_scalable.py`` (which checks the NATIONS/KINSHIP trajectories against the
original dense NSR_Dynamic.py and the headline numbers) with checks that exercise every code path
added by the GPU-resident rewrite:

  1. ERZ kernels vs the exact dense reference. Queries sampled from every routing class (small /
     medium / hub) are evaluated by the routed ``run_erz_batch_gpu`` and by
     ``_run_erz_hub_compacted_gpu`` (the literal equations over the full compacted Z population).
     The routing is then forced (small path disabled / tiny arena) so the global-arena kernel and the
     dense fallback are exercised on their own. Finally a non-default timing (``i_e_delay=1``) makes
     low-degree cells produce huge populations: the shared-memory kernel must report saturation and
     the host must fall back to the exact dense path.
  2. New implementation vs the archived v0 snapshot (``NSR/_v0_baseline``): W_RR (bit-identical),
     C_support (exact), rule bank (same keys, confidence within 1e-6) and, in dense-C mode, the raw
     C hit counts and weights.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/verify_erz_kernels_exact.py
"""

from __future__ import annotations

import gc
import importlib.util
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as Dyn  # noqa: E402

V0_PATH = ROOT / "NSR" / "_v0_baseline" / "NSR_Dynamic_Scalable.py"

# Same hyper-parameters as verify_dynamic_scalable.py (part 2).
DATASETS = {
    "WN18RR": dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_hebbian_mode="ema", C_min_support=2,
                   C_rule_threshold=0.1, erz_arena_cap=1024, erz_batch_size=4096),
    "FB15K-237": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                      C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=2048),
    "YAGO3-10": dict(T_thresh=0.102, W_RR_sigmoid_k=2.856, C_hebbian_mode="running_mean", C_min_support=2,
                     C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=2048),
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def dict_max_diff(a: Dict[int, float], b: Dict[int, float]) -> Tuple[float, int]:
    keys = set(a) | set(b)
    diff = max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys), default=0.0)
    return float(diff), len(set(a) ^ set(b))


def rule_set(model) -> Dict[Tuple[int, int, int], float]:
    out: Dict[Tuple[int, int, int], float] = {}
    for rk, (ris, rjs, cfs) in model._rules_by_rk.items():
        for ri, rj, cf in zip(ris.tolist(), rjs.tolist(), cfs.tolist()):
            out[(int(rk), int(ri), int(rj))] = float(cf)
    return out


def build_hub_graph(seed: int = 7) -> Tuple[int, int, np.ndarray]:
    """Synthetic KG whose (h, r) cells deliberately span small / medium / hub W_ZZ degrees."""
    rng = np.random.default_rng(seed)
    n, m = 40_000, 12
    h = rng.integers(0, n, size=150_000, dtype=np.int32)
    t = rng.integers(0, n, size=150_000, dtype=np.int32)
    r = rng.integers(3, m, size=150_000, dtype=np.int32)
    keep = h != t
    parts = [np.stack([h[keep], r[keep], t[keep]], axis=1)]
    # Hub tail under r0: 20,000 heads -> entity 0 (low-degree head cells whose neighbour is a hub).
    heads = rng.choice(n, size=20_000, replace=False).astype(np.int32)
    heads = heads[heads != 0]
    parts.append(np.stack([heads, np.zeros(len(heads), dtype=np.int32), np.zeros(len(heads), dtype=np.int32)], axis=1))
    # Hub head cell under r1: entity 1 -> 5,000 distinct tails.
    tails = rng.choice(n, size=5_000, replace=False).astype(np.int32)
    tails = tails[tails != 1]
    parts.append(np.stack([np.ones(len(tails), dtype=np.int32), np.ones(len(tails), dtype=np.int32), tails], axis=1))
    # Medium head cells under r2: 200 heads -> the same 100 distinct tails (degree 100 each).
    mh = rng.choice(n, size=200, replace=False).astype(np.int32)
    mt = rng.choice(n, size=100, replace=False).astype(np.int32)
    mh = mh[~np.isin(mh, mt)]
    mh2 = np.repeat(mh, len(mt))
    parts.append(np.stack([mh2, np.full(len(mh2), 2, dtype=np.int32), np.tile(mt, len(mh))], axis=1))
    arr = np.concatenate(parts, axis=0)
    return n, m, arr[arr[:, 0] != arr[:, 2]]


def sample_queries(model, rng, per_class: int = 64) -> List[Tuple[int, int]]:
    """Encoded (h, r) cells from each W_ZZ-degree class plus a few arbitrary (h, r) pairs."""
    deg = model._z_deg_cpu
    ze = model._d_z_entity.cpu().numpy()
    zr = model._d_z_rel.cpu().numpy()
    safe = int(model.cfg.erz_arena_cap) // 3
    classes = [
        np.nonzero(deg <= Dyn._SMALL_DEG)[0],
        np.nonzero((deg > Dyn._SMALL_DEG) & (deg <= safe))[0],
        np.nonzero(deg > safe)[0],
    ]
    picked: List[Tuple[int, int]] = []
    for idx in classes:
        if len(idx) > 0:
            take = rng.choice(idx, size=min(per_class, len(idx)), replace=False)
            picked.extend((int(ze[i]), int(zr[i])) for i in take)
    picked.extend((int(rng.integers(0, model.N)), int(rng.integers(0, model.K))) for _ in range(16))
    return picked


def check_erz(model, queries, steps, label, use_WRR) -> None:
    """Routed batch vs the exact dense evaluation of the same equations."""
    routed = model.run_erz_batch_gpu(queries, T=steps, use_WRR=use_WRR)
    worst, worst_missing, n_nonempty = 0.0, 0, 0
    for (h, r), got in zip(queries, routed):
        ref = model._run_erz_hub_compacted_gpu(h, r, T=steps, use_WRR=use_WRR)
        diff, missing = dict_max_diff(got, ref)
        worst = max(worst, diff)
        worst_missing = max(worst_missing, missing)
        n_nonempty += int(bool(ref))
    status = "OK" if (worst < 1e-6 and worst_missing == 0) else "FAIL"
    print(f"  [{status}] {label:<46s} queries={len(queries):4d} nonempty={n_nonempty:4d} "
          f"max|diff|={worst:.2e} key_mismatch={worst_missing}", flush=True)
    assert worst < 1e-6 and worst_missing == 0, f"{label}: max diff {worst}, key mismatch {worst_missing}"


def run_erz_checks(name, N, M, train, kw) -> int:
    print(f"\n=== ERZ differential checks: {name} (N={N:,}, |T|={len(train):,}) ===", flush=True)
    model = Dyn.NSRDynamicERZC(N, M, Dyn.NSRConfig(**kw))
    model.encode_triples_array(np.ascontiguousarray(train, dtype=np.int32))
    model.learn_WRR_hebbian(seed=42)
    rng = np.random.default_rng(0)
    queries = sample_queries(model, rng)
    deg = model._z_deg_cpu
    safe = int(model.cfg.erz_arena_cap) // 3
    print(f"  W_ZZ-degree census: small={int((deg <= Dyn._SMALL_DEG).sum()):,} "
          f"mid={int(((deg > Dyn._SMALL_DEG) & (deg <= safe)).sum()):,} hub={int((deg > safe).sum()):,}",
          flush=True)

    # (1) Default routing
    for use_WRR in (False, True):
        check_erz(model, queries, 5, f"default routing, use_WRR={use_WRR}", use_WRR)

    # (2a) Force the global-arena kernel by disabling the small path
    saved_small = Dyn._SMALL_DEG
    Dyn._SMALL_DEG = 0
    try:
        for use_WRR in (False, True):
            check_erz(model, queries, 5, f"small path disabled, use_WRR={use_WRR}", use_WRR)
    finally:
        Dyn._SMALL_DEG = saved_small

    # (2b) Force the dense fallback with a tiny arena
    saved_cap = model.cfg.erz_arena_cap
    model.cfg.erz_arena_cap = 8
    try:
        for use_WRR in (False, True):
            check_erz(model, queries, 5, f"tiny arena (dense fallback), use_WRR={use_WRR}", use_WRR)
    finally:
        model.cfg.erz_arena_cap = saved_cap

    # (3) Saturation fallback: with i_e_delay=1 the entity input arrives one step earlier and a
    #     low-degree cell reads out the population of all entities sharing a tail with it (huge for
    #     hub tails), which cannot fit in a 64-slot shared table -> must be flagged, then recomputed
    #     exactly by the dense path.
    saved_delay = model.cfg.i_e_delay
    model.cfg.i_e_delay = 1
    n_ovf = 0
    try:
        low = [
            (h, r) for (h, r) in queries
            if model._lookup_z_id_cpu(h, r) >= 0
            and int(model._z_deg_cpu[model._lookup_z_id_cpu(h, r)]) <= Dyn._SMALL_DEG
        ]
        q_h = torch.tensor([h for h, _ in low], dtype=torch.int32, device=model.device)
        q_r = torch.tensor([r for _, r in low], dtype=torch.int32, device=model.device)
        _, _, _, flags = model._run_erz_small_records_gpu(
            q_h, q_r, T=5, use_WRR=False, out_cap=len(low) * Dyn._SMALL_MAX_OUT,
            out_min_val=0.0, out_min_inclusive=False,
        )
        n_ovf = int((flags != 0).sum().item())
        print(f"  saturation flagged by the shared-memory kernel on {n_ovf}/{len(low)} low-degree cells", flush=True)
        check_erz(model, low, 5, "i_e_delay=1 saturation -> dense fallback, W_RR off", False)
        check_erz(model, low, 5, "i_e_delay=1 saturation -> dense fallback, W_RR on", True)
    finally:
        model.cfg.i_e_delay = saved_delay

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return n_ovf


def run_v0_comparison(name, N, M, train, kw) -> None:
    print(f"\n=== v0 snapshot comparison: {name} ===", flush=True)
    v0 = load_module(V0_PATH, f"nsr_dyn_v0_{name}")
    new = Dyn.NSRDynamicERZC(N, M, Dyn.NSRConfig(**kw))
    old = v0.NSRDynamicERZC(N, M, v0.NSRConfig(**kw))
    if isinstance(train, np.ndarray):
        arr = np.ascontiguousarray(train, dtype=np.int32)
        new.encode_triples_array(arr)
        old.encode_triples_array(arr)
    else:
        new.encode_triples(train)
        old.encode_triples(train)
    new.learn_WRR_hebbian(seed=42)
    old.learn_WRR_hebbian(seed=42)
    assert np.array_equal(new.W_RR, old.W_RR), f"{name}: W_RR differs from v0"
    print("  W_RR bit-identical to v0", flush=True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    new.learn_C_layer(seed=42, reset=True)
    torch.cuda.synchronize()
    t_new = time.perf_counter() - t0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    old.learn_C_layer(seed=42, reset=True)
    torch.cuda.synchronize()
    t_old = time.perf_counter() - t0

    sup_eq = bool(np.array_equal(new.C_support, old.C_support))
    r_new, r_old = rule_set(new), rule_set(old)
    same_keys = set(r_new) == set(r_old)
    conf_diff = max((abs(r_new[k] - r_old[k]) for k in r_new), default=0.0) if same_keys else float("inf")
    hits_eq = True
    if new._use_dense_c:
        hits_eq = bool(np.array_equal(new.C_hit_count, old.C_hit_count)) and bool(
            np.max(np.abs(new.W_comp_agent - old.W_comp_agent)) <= 1e-6
        )
    ok = sup_eq and same_keys and conf_diff < 1e-6 and hits_eq
    print(f"  [{'OK' if ok else 'FAIL'}] mode={kw.get('C_hebbian_mode', 'ema')} C_support_equal={sup_eq} "
          f"rules_equal={same_keys} rules={len(r_new):,} max_conf_diff={conf_diff:.2e} "
          f"dense_hits_equal={hits_eq}", flush=True)
    print(f"         learn_C_layer: new={t_new:.3f}s vs v0={t_old:.3f}s ({t_old / max(t_new, 1e-9):.1f}x) | "
          f"routing={new.last_c_layer_routing}", flush=True)
    assert ok, f"{name}: C-layer mismatch vs v0"
    del new, old
    gc.collect()
    torch.cuda.empty_cache()


def main():
    assert V0_PATH.exists(), f"v0 snapshot not found: {V0_PATH}"
    from evaluate import load_dataset

    total_overflow = 0
    for name, kw in DATASETS.items():
        data = load_dataset(name, ROOT / "KINSHIP_1990")
        run_v0_comparison(name, data["N"], data["M"], data["train"], kw)
        train = np.asarray(data["train"], dtype=np.int32)
        total_overflow += run_erz_checks(name, data["N"], data["M"], train, kw)

    n, m, train = build_hub_graph()
    kw = dict(T_thresh=0.2, C_hebbian_mode="running_mean", C_min_support=2, C_rule_threshold=0.1,
              C_dense_memory_limit_bytes=1, erz_arena_cap=1024, erz_batch_size=4096)
    total_overflow += run_erz_checks("synthetic hub graph", n, m, train, kw)
    run_v0_comparison("synthetic hub graph", n, m, train, kw)
    assert total_overflow > 0, "the saturation fallback was never exercised"

    print("\nALL ERZ KERNEL DIFFERENTIAL CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
