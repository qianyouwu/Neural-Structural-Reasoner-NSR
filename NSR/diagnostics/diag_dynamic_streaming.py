"""Diagnostics for the dynamical single-fact update (development aid, not part of the library).

Checks the two facts the incremental engine of ``NSR_Dynamic_Streaming`` relies on, on graphs with
self-loops and multi-edges:

1. After inserting / deleting one triple, the real ERZ readout changes only for a small set of cells,
   and re-running the real dynamics for the cells predicted by the locality rule reproduces the
   from-scratch transition graph exactly.
2. Applying the delta of ERZ transition rows with an exact local enumeration reproduces the
   from-scratch ``C_support`` and ``C_hit_count``.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/diagnostics/diag_dynamic_streaming.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402

Cell = Tuple[int, int]
EMPTY = np.zeros(0, dtype=np.int32)


def config_for(n: int, m: int) -> D.NSRConfig:
    # dense C storage so the raw hit counts can be compared; T_thresh = 0 keeps every relation gate open
    return D.NSRConfig(T_thresh=0.0, C_hebbian_mode="running_mean", C_min_support=0, C_rule_threshold=0.0,
                       C_dense_memory_limit_bytes=512 * 1024 * 1024, erz_arena_cap=1024, erz_batch_size=4096)


def transition_graph(model: D.NSRDynamicERZC, n: int) -> Dict[Cell, np.ndarray]:
    ip = model._d_erz_ent_rel_indptr.cpu().numpy()
    ids = model._d_erz_ent_rel_ids.cpu().numpy()
    tp = model._d_erz_ent_rel_tgt_indptr.cpu().numpy()
    tg = model._d_erz_ent_rel_tgts.cpu().numpy()
    out: Dict[Cell, np.ndarray] = {}
    for u in range(n):
        for s in range(int(ip[u]), int(ip[u + 1])):
            out[(u, int(ids[s]))] = tg[int(tp[s]):int(tp[s + 1])].copy()
    return out


def encode_only(model: D.NSRDynamicERZC, arr: np.ndarray) -> None:
    model.encode_triples_array(np.ascontiguousarray(arr, dtype=np.int32), already_unique=True)
    if model._d_W_RR is None:
        model._d_W_RR = torch.from_numpy(np.ascontiguousarray(model.W_RR, dtype=np.float32)).to(model.device)


def stats_from_graph(g: Dict[Cell, np.ndarray], n: int, m: int, ret: Set[Tuple[int, int, int]]):
    """support / hits enumerated directly on an ERZ transition graph + a set of return paths."""
    k = 2 * m
    sup = np.zeros((k, k), dtype=np.int64)
    hits = np.zeros((k, k, k), dtype=np.int64)
    out_by_u: Dict[int, list] = {}
    for (u, r), arr in g.items():
        out_by_u.setdefault(u, []).append((r, arr))
    for (u, ri), arr in g.items():
        for x in arr.tolist():
            if x == u:
                continue
            for rj, vs in out_by_u.get(x, ()):
                for v in vs.tolist():
                    if v != u:
                        sup[ri, rj] += 1
    for (u, rk, v) in ret:
        if rk >= m or u == v:
            continue
        for ri, xs in out_by_u.get(u, ()):
            for x in xs.tolist():
                if x == u or x == v:
                    continue
                for rj, vs in out_by_u.get(x, ()):
                    if v in vs.tolist():
                        hits[rk, ri, rj] += 1
    return sup, hits


def return_paths(model: D.NSRDynamicERZC) -> Set[Tuple[int, int, int]]:
    h, rk, t = model._run_faithful_return_hop_all_gpu()
    return {(int(a), int(b), int(c)) for a, b, c in zip(h.cpu().tolist(), rk.cpu().tolist(), t.cpu().tolist())}


def main() -> None:
    rng = np.random.default_rng(11)
    n, m = 60, 4
    k = 2 * m
    init: Set[Tuple[int, int, int]] = set()
    while len(init) < 140:
        h, t = rng.integers(0, n, 2)
        if rng.random() < 0.2:
            t = h
        init.add((int(h), int(rng.integers(0, m)), int(t)))
    cfg = config_for(n, m)
    cur = set(init)
    model = D.NSRDynamicERZC(n, m, cfg)
    encode_only(model, np.asarray(sorted(cur), dtype=np.int32))
    model.learn_C_layer(seed=42, reset=True)
    g_ref = transition_graph(model, n)
    ret_ref = return_paths(model)
    sup_ref, hit_ref = stats_from_graph(g_ref, n, m, ret_ref)
    ok = np.array_equal(sup_ref, model.C_support) and np.array_equal(hit_ref, model.C_hit_count)
    print(f"[{'OK' if ok else 'FAIL'}] from-scratch statistics == enumeration on the transition graph")
    assert ok

    n_fail = 0
    for step in range(40):
        if rng.random() < 0.55 or not cur:
            h, t = rng.integers(0, n, 2)
            if rng.random() < 0.25:
                t = h
            fact = (int(h), int(rng.integers(0, m)), int(t))
            op = "insert"
        else:
            fact = sorted(cur)[int(rng.integers(0, len(cur)))]
            op = "delete"
        if op == "insert" and fact in cur:
            continue
        # --- incremental prediction of the affected cells (locality rule) ------------------------
        m_rel = m
        affected: Set[Cell] = set()
        hh, rr, tt = fact
        for c in ((hh, rr), (tt, rr + m_rel)):
            affected.add(c)
        for (u, rel), arr in g_ref.items():
            if u in (hh, tt) or hh in arr or tt in arr:
                affected.add((u, rel))
        # cells that the fact's cells read out (their neighbourhood changed)
        for c in ((hh, rr), (tt, rr + m_rel)):
            for v in g_ref.get(c, EMPTY).tolist():
                for (u, rel) in g_ref:
                    if u == v:
                        affected.add((u, rel))

        if op == "insert":
            cur.add(fact)
        else:
            cur.discard(fact)
        encode_only(model, np.asarray(sorted(cur), dtype=np.int32))
        model._erz_cache.clear()
        z_ent = model._d_z_entity.cpu().numpy()
        z_rel = model._d_z_rel.cpu().numpy()
        encoded = set(zip(z_ent.tolist(), z_rel.tolist()))
        to_run = [c for c in affected if c in encoded]
        readouts = model.run_erz_batch_gpu(to_run, T=int(cfg.C_learning_T), use_WRR=False)
        thr = float(cfg.C_activity_threshold)
        g_new = dict(g_ref)
        for c, d in zip(to_run, readouts):
            kept = np.asarray(sorted(v for v, s in d.items() if s >= thr), dtype=np.int32)
            if kept.size:
                g_new[c] = kept
            else:
                g_new.pop(c, None)
        # cells that are no longer encoded lose their readout
        for c in affected:
            if c not in encoded:
                g_new.pop(c, None)

        # --- from-scratch reference -------------------------------------------------------------------
        ref_model = D.NSRDynamicERZC(n, m, cfg)
        encode_only(ref_model, np.asarray(sorted(cur), dtype=np.int32))
        ref_model.learn_C_layer(seed=42, reset=True)
        g_true = transition_graph(ref_model, n)
        same_cells = set(g_new) == set(g_true)
        same_vals = same_cells and all(np.array_equal(g_new[c], g_true[c]) for c in g_true)
        ret_new = return_paths(model)
        ret_true = return_paths(ref_model)
        sup_i, hit_i = stats_from_graph(g_new, n, m, ret_new)
        same_stats = np.array_equal(sup_i, ref_model.C_support) and np.array_equal(hit_i, ref_model.C_hit_count)
        ok = same_cells and same_vals and ret_new == ret_true and same_stats
        n_fail += int(not ok)
        if not ok or step < 4:
            print(f"  step {step:2d} {op:6s} {fact}: affected={len(affected):3d} rerun={len(to_run):3d} | "
                  f"graph cells={same_cells} values={same_vals} return_paths={ret_new == ret_true} "
                  f"stats={same_stats}")
        if not ok:
            missing = {c: g_true[c].tolist() for c in set(g_true) - set(g_new)}
            extra = {c: g_new[c].tolist() for c in set(g_new) - set(g_true)}
            diff = [c for c in set(g_new) & set(g_true) if not np.array_equal(g_new[c], g_true[c])]
            print("     missing cells:", list(missing.items())[:4], "| extra:", list(extra.items())[:4],
                  "| differing:", [(c, g_new[c].tolist(), g_true[c].tolist()) for c in diff[:4]])
            break
        g_ref = g_new
    print(f"[{'OK' if n_fail == 0 else 'FAIL'}] incremental ERZ re-run == from-scratch transition graph "
          f"and statistics ({40 - n_fail}/40 steps)")
    assert n_fail == 0


if __name__ == "__main__":
    main()
