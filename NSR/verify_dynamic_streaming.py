"""Verify ``NSR/NSR_Dynamic_Streaming.py``: exact single-fact updates of the faithful-dynamics NSR.

The dynamical model is the paper's core, so the streaming memory is built on ``NSR_Dynamic_Scalable``
and must keep the real neural dynamics. After every single-fact operation the streamed state is
compared with a from-scratch retrain on the same triple set:

* Part A - small random graphs with self-loops and several relations between the same entities.
  ``C_support`` and the raw triangle counts must be exactly equal (any C-learning mode), and the
  faithful queries (real T-step ERZ + real 3-step WTA over the C layer) must match.
* Part B - real knowledge graphs (NATIONS / KINSHIP / WN18RR). The stream executes 100 insertions,
  50 deletions and mixed mini-batches with duplicate facts, deletions of absent facts and self-loops;
  at every checkpoint the statistics, the rule bank and the test queries are compared with a retrain.
  Latency per fact and Single-Fact Update Locality are reported.
* Part C - ``running_mean`` mode: the rule weights equal ``hits / support`` and are exact. ``ema``
  mode is order-sensitive, so the statistics are checked exactly and the weights after
  ``refresh_ema()`` are compared with a retrain.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/verify_dynamic_streaming.py
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
import NSR_Dynamic_Streaming as DS  # noqa: E402

CONFIGS = {
    "NATIONS": dict(T_thresh=0.0, W_RR_sigmoid_k=1.0, C_min_support=2, C_rule_threshold=0.1),
    "KINSHIP": dict(T_thresh=0.33, W_RR_sigmoid_k=3.5, C_min_support=2, C_rule_threshold=0.1),
    "WN18RR": dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_min_support=2, C_rule_threshold=0.1,
                   erz_arena_cap=1024, erz_batch_size=4096),
    # relation-rich graph (K = 474): only run with ``--with-fb15k237`` (dense reference counts: 426 MB)
    "FB15K-237": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_min_support=2, C_rule_threshold=0.1,
                      C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=2048),
}


def rules_of(model) -> Dict[Tuple[int, int, int], float]:
    out: Dict[Tuple[int, int, int], float] = {}
    for rk, (ris, rjs, cfs) in model._rules_by_rk.items():
        for ri, rj, cf in zip(ris.tolist(), rjs.tolist(), cfs.tolist()):
            out[(int(rk), int(ri), int(rj))] = float(cf)
    return out


def retrain_dense(stream: "DS.NSRDynamicStreaming"):
    """From-scratch retrain on the streamed triple set with dense C storage.

    Dense storage is forced so that the raw hit counts are available for comparison even when the
    streamed model itself uses the sparse C layer (large K).
    """
    import copy
    cfg = copy.copy(stream.cfg)
    cfg.C_dense_memory_limit_bytes = max(int(cfg.C_dense_memory_limit_bytes), 512 * 1024 * 1024)
    model = DS._DynModel(stream.N, stream.M, cfg)
    model.encode_triples_array(stream.triples_arr(), already_unique=True)
    model.learn_WRR_hebbian(seed=stream.seed)
    model.learn_C_layer(seed=stream.seed, reset=True)
    torch.cuda.synchronize()
    return model


def dict_max_diff(a: Dict[int, float], b: Dict[int, float]) -> float:
    return max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)), default=0.0)


def compare(stream: DS.NSRDynamicStreaming, label: str, queries: List[Tuple[int, int]], *,
            check_weights: bool = True) -> None:
    """Streamed state vs. a from-scratch retrain on the current triple set."""
    ref = retrain_dense(stream)
    sup_eq = bool(np.array_equal(stream.C_support, ref.C_support))
    hits_eq = bool(np.array_equal(stream.C_hits.to_dense(), ref.C_hit_count))
    r_ref = rules_of(ref)
    same_keys = set(stream.rules) == set(r_ref)
    conf_diff = max((abs(stream.rules[k] - r_ref[k]) for k in r_ref), default=0.0) if same_keys else float("inf")

    got = stream.query_batch([h for h, _ in queries], [r for _, r in queries], use_C_layer=True, agg_mode="max")
    ref_q = ref.query_batch_faithful_gpu([h for h, _ in queries], [r for _, r in queries],
                                         use_WRR=False, use_C_layer=True, agg_mode="max")
    q_diff = max(dict_max_diff(g, r) for g, r in zip(got, ref_q))
    n_nonempty = sum(1 for r in ref_q if r)
    ok = sup_eq and hits_eq and same_keys and conf_diff < 1e-6 and (q_diff < 1e-5)
    if check_weights and ref._use_dense_c:
        # the weights are materialised on the model by the query above
        w_diff = float(np.max(np.abs(stream.model.W_comp_agent - ref.W_comp_agent)))
        ok = ok and w_diff < 1e-6
    else:
        w_diff = float("nan")
    print(f"  [{'OK' if ok else 'FAIL'}] {label:<34s} |T|={len(stream.triples):,} C_support_equal={sup_eq} "
          f"C_hits_equal={hits_eq} rules_equal={same_keys} rules={len(r_ref):,} max_conf_diff={conf_diff:.1e} "
          f"max_W_diff={w_diff:.1e} | {len(queries)} faithful queries: nonempty={n_nonempty} max_diff={q_diff:.1e}",
          flush=True)
    assert ok, f"{label}: mismatch (support={sup_eq}, hits={hits_eq}, rules={same_keys}, conf={conf_diff}, W={w_diff}, query={q_diff})"
    del ref
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Part A: exhaustive differential test on small graphs with self-loops
# ----------------------------------------------------------------------------
def part_a() -> None:
    print("=" * 78)
    print("PART A: single-fact updates vs. from-scratch retrain (self-loops + multi-relations)")
    print("=" * 78, flush=True)
    n, m = 60, 4
    total_ops = total_fail = 0
    rerun_all: List[float] = []
    rows_all: List[float] = []
    lat_all: List[float] = []
    for seed in (11, 23, 37, 51):
        rng = np.random.default_rng(seed)
        cfg = D.NSRConfig(T_thresh=0.0, C_hebbian_mode="running_mean", C_min_support=0, C_rule_threshold=0.0,
                          C_dense_memory_limit_bytes=512 * 1024 * 1024, erz_arena_cap=1024, erz_batch_size=4096)
        init: Set[Tuple[int, int, int]] = set()
        while len(init) < 140:
            h, t = rng.integers(0, n, 2)
            if rng.random() < 0.2:
                t = h
            init.add((int(h), int(rng.integers(0, m)), int(t)))
        stream = DS.NSRDynamicStreaming(n, m, cfg, sorted(init), seed=42)
        fails = n_ops = 0
        for step in range(120):
            if rng.random() < 0.55 or not stream.triples:
                h, t = rng.integers(0, n, 2)
                if rng.random() < 0.25:
                    t = h
                res = stream.insert_fact(int(h), int(rng.integers(0, m)), int(t))
            else:
                res = stream.delete_fact(*sorted(stream.triples)[int(rng.integers(0, len(stream.triples)))])
            if not res.applied:
                continue
            n_ops += 1
            rerun_all.append(res.erz_cells_rerun)
            rows_all.append(res.transitions_changed)
            lat_all.append(res.latency_ms)
            ref = retrain_dense(stream)
            r_ref = rules_of(ref)
            ok = (np.array_equal(stream.C_support, ref.C_support)
                  and np.array_equal(stream.C_hits.to_dense(), ref.C_hit_count)
                  and set(stream.rules) == set(r_ref)
                  and all(abs(stream.rules[k] - r_ref[k]) < 1e-7 for k in r_ref))
            fails += int(not ok)
            del ref
        total_ops += n_ops
        total_fail += fails
        print(f"  [{'OK' if fails == 0 else 'FAIL'}] seed {seed}: {n_ops} applied single-fact ops, {fails} mismatches | "
              f"|T|={len(stream.triples)}", flush=True)
        del stream
        gc.collect()
        torch.cuda.empty_cache()
    lat = np.asarray(lat_all)
    print(f"  {total_ops} operations, {total_fail} mismatches | ERZ cells re-run per fact: "
          f"mean={np.mean(rerun_all):.1f} max={np.max(rerun_all)} | transition rows changed per fact: "
          f"mean={np.mean(rows_all):.1f} | latency per fact: mean={lat.mean():.2f}ms max={lat.max():.2f}ms")
    assert total_fail == 0, "Part A failed"


# ----------------------------------------------------------------------------
# Part B: real knowledge graphs
# ----------------------------------------------------------------------------
def part_b(name: str) -> None:
    from evaluate import load_dataset

    print("\n" + "=" * 78)
    print(f"PART B: {name} - streaming single facts on the dynamical model vs. from-scratch retrain")
    print("=" * 78, flush=True)
    data = load_dataset(name, ROOT / "KINSHIP_1990")
    n, m = data["N"], data["M"]
    kw = dict(CONFIGS[name], C_hebbian_mode="running_mean", C_dense_memory_limit_bytes=512 * 1024 * 1024)
    rng = np.random.default_rng(0)

    t0 = time.perf_counter()
    stream = DS.NSRDynamicStreaming(n, m, D.NSRConfig(**kw), data["train"], seed=42)
    print(f"  init (retrain + host mirror): {time.perf_counter() - t0:.2f}s | |T|={len(stream.triples):,} "
          f"rules={len(stream.rules):,}", flush=True)
    cur: Set[Tuple[int, int, int]] = {(int(h), int(r), int(t)) for h, r, t in data["train"]}
    candidates = [(int(h), int(r), int(t)) for h, r, t in data["valid"] + data["test"]
                  if (int(h), int(r), int(t)) not in cur]
    rng.shuffle(candidates)
    queries = [(int(h), int(r)) for h, r, _ in data["test"][:100]]
    compare(stream, "checkpoint 0 (no delta)", queries)

    def apply(ops: List[Tuple[str, int, int, int]], phase: str) -> None:
        t_start = time.perf_counter()
        applied = 0
        for op, h, r, t in ops:
            res = stream.apply_batch([(op, h, r, t)])[0]
            applied += int(res.applied)
        lat = [u.latency_ms for u in stream.update_log if u.op == ops[0][0]][-len(ops):]
        print(f"  {phase}: {applied} applied / {len(ops) - applied} no-op in {time.perf_counter() - t_start:.2f}s",
              flush=True)

    ins = list(candidates[:95])
    ops = [("insert", h, r, t) for h, r, t in ins]
    ops += [("insert", h, r, t) for h, r, t in ins[:5]]  # duplicates -> no-op
    for _ in range(5):
        h = int(rng.integers(0, n))
        ops.append(("insert", h, int(rng.integers(0, m)), h))  # self-loops
    rng.shuffle(ops)
    apply(ops, "phase 1 (100 single insertions + 5 duplicates)")
    compare(stream, "after 100 insertions", queries)

    dels = [("delete", h, r, t) for h, r, t in ins[:40]]
    dels += [("delete", h, r, tt) for h, r, tt in candidates[95:105]]  # never inserted -> no-op
    rng.shuffle(dels)
    apply(dels, "phase 2 (40 single deletions + 10 absent)")
    compare(stream, "after 50 deletions", queries)

    live = sorted(stream.triples)
    b1 = [("insert", h, r, t) for h, r, t in ins[50:56]]  # still present -> duplicates
    b1 += [("delete", h, r, t) for h, r, t in live[:4]]
    b2 = [("delete", h, r, t) for h, r, t in live[:2]]  # deleted in b1 -> no-op
    b2 += [("insert", h, r, tt) for h, r, tt in candidates[200:206]]
    h_sl = int(rng.integers(0, n))
    b3 = [("insert", h_sl, int(rng.integers(0, m)), h_sl)]
    b3 += [("delete", h, r, t) for h, r, t in ins[70:74]]
    for bi, batch in enumerate((b1, b2, b3)):
        apply(batch, f"mini-batch {bi + 1}")
        compare(stream, f"after mini-batch {bi + 1}", queries)

    summary = DS.NSRDynamicStreaming.summarize_updates(stream.update_log)
    for op in ("insert", "delete"):
        s = summary[op]
        if not s.get("n"):
            continue
        print(f"  [{op}] applied={s['n']} | latency ms: mean={s['latency_ms']['mean']:.2f} "
              f"median={s['latency_ms']['median']:.2f} p95={s['latency_ms']['p95']:.2f} "
              f"max={s['latency_ms']['max']:.2f} | ERZ cells re-run mean={s['erz_cells_rerun']['mean']:.1f} "
              f"| transition rows changed mean={s['transitions_changed']['mean']:.1f} | support pairs touched "
              f"mean={s['support_pairs_touched']['mean']:.1f} | hit keys touched mean={s['hit_keys_touched']['mean']:.1f} "
              f"| rules changed mean={s['rules_changed']['mean']:.1f} (max {s['rules_changed']['max']:.0f}) | "
              f"rule-change fraction mean={s['rule_change_fraction']['mean']:.2e} | effective update ratio "
              f"mean={s['effective_update_ratio']['mean']:.2e} | rule-update locality "
              f"min={s['rule_update_locality']['mean']:.2f}")
    print(f"  [no-op] {summary['no_op']['n']} operations (duplicate insertions / deletions of absent facts)")
    print(f"  retrain from scratch for comparison: {stream.last_retrain_seconds:.2f}s", flush=True)
    del stream
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Part C: EMA mode
# ----------------------------------------------------------------------------
def part_c() -> None:
    print("\n" + "=" * 78)
    print("PART C: EMA C learning (order-sensitive) - exact statistics, weights after refresh_ema()")
    print("=" * 78, flush=True)
    rng = np.random.default_rng(5)
    n, m = 40, 3
    cfg = D.NSRConfig(T_thresh=0.0, C_hebbian_mode="ema", C_min_support=0, C_rule_threshold=0.0,
                      C_dense_memory_limit_bytes=512 * 1024 * 1024, erz_arena_cap=1024, erz_batch_size=4096)
    init: Set[Tuple[int, int, int]] = set()
    while len(init) < 90:
        h, t = rng.integers(0, n, 2)
        if rng.random() < 0.2:
            t = h
        init.add((int(h), int(rng.integers(0, m)), int(t)))
    stream = DS.NSRDynamicStreaming(n, m, cfg, sorted(init), seed=42)
    for _ in range(30):
        h, t = rng.integers(0, n, 2)
        stream.insert_fact(int(h), int(rng.integers(0, m)), int(t))
    for _ in range(10):
        stream.delete_fact(*sorted(stream.triples)[int(rng.integers(0, len(stream.triples)))])
    ref = retrain_dense(stream)
    sup_eq = bool(np.array_equal(stream.C_support, ref.C_support))
    hits_eq = bool(np.array_equal(stream.C_hits.to_dense(), ref.C_hit_count))
    print(f"  [{'OK' if sup_eq and hits_eq else 'FAIL'}] exact statistics after 40 operations: "
          f"C_support_equal={sup_eq} C_hits_equal={hits_eq}", flush=True)
    assert sup_eq and hits_eq
    t_ema = stream.refresh_ema()
    w_diff = float(np.max(np.abs(stream.model.W_comp_agent - ref.W_comp_agent)))
    print(f"  [{'OK' if w_diff < 1e-6 else 'FAIL'}] refresh_ema() replays the from-scratch pass "
          f"({t_ema:.3f}s): max|W - retrain| = {w_diff:.1e}", flush=True)
    assert w_diff < 1e-6
    del stream, ref
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    assert torch.cuda.is_available()
    part_a()
    for name in ("NATIONS", "KINSHIP", "WN18RR"):
        part_b(name)
    if "--with-fb15k237" in sys.argv[1:]:
        part_b("FB15K-237")
    part_c()
    print("\nALL DYNAMIC STREAMING TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
