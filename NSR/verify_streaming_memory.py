"""Verify ``NSR/NSR_Streaming_Memory.py`` (exact single-fact streaming updates).

Part A - exhaustive differential test against the definitions. A small random graph that deliberately
         contains self-loops and several relations between the same entities is mutated by 300
         insert/delete operations. After every block of operations the streaming statistics and
         queries are compared with a direct enumeration of the definitions (support, triangle counts,
         rule bank, no-self 2-hop queries), and finally after a compaction.

Part B - real knowledge graphs (KINSHIP / WN18RR / FB15K-237). The stream executes 100 single
         insertions, 50 single deletions and three mini-batches (with duplicate facts, deletions of
         absent facts and self-loops). At every checkpoint the stream is compared with an
         ``NSR_Scalable_GPU`` rebuilt from scratch on the same triple set:
           * ``C_support``              : must be exactly equal,
           * ``C_hits`` and active rules : max error < 1e-6,
           * 100 test queries           : max error < 1e-5 (structural channels, and with W_RR after
             ``refresh_W_RR()``). The deviation of queries that reuse the last consolidated ``W_RR``
             is reported for information.
         Latency per fact and Single-Fact Update Locality statistics are reported, and an automatic
         compaction is verified against another from-scratch rebuild.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/verify_streaming_memory.py
"""

from __future__ import annotations

import gc
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Scalable_GPU as SG  # noqa: E402
import NSR_Streaming_Memory as SM  # noqa: E402
from NSR_Simplified_GPU import _get_gpu_lib  # noqa: E402

CONFIGS = {
    "KINSHIP": dict(T_thresh=0.33, W_RR_sigmoid_k=3.5, C_min_support=2, C_rule_threshold=0.1),
    "WN18RR": dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_min_support=2, C_rule_threshold=0.1),
    "FB15K-237": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_min_support=2, C_rule_threshold=0.1,
                      query_ht_cap=16384),
}


# ----------------------------------------------------------------------------
# Reference helpers
# ----------------------------------------------------------------------------
def brute_force(triples, n: int, m: int, min_support: int, threshold: float):
    """Direct enumeration of the C-layer definitions on a (small) triple set."""
    k = 2 * m
    edges: Set[Tuple[int, int, int]] = set()
    for h, r, t in triples:
        h, r, t = int(h), int(r), int(t)
        edges.add((h, r, t))
        edges.add((t, r + m, h))
    out = defaultdict(list)
    for u, r, v in edges:
        out[u].append((r, v))
    support = np.zeros((k, k), dtype=np.int64)
    for u, ri, x in edges:
        for rj, v in out[x]:
            if v != u:
                support[ri, rj] += 1
    hits = np.zeros((m, k, k), dtype=np.int64)
    for a, rk, b in edges:
        if rk >= m or a == b:
            continue
        for ri, z in out[a]:
            for rj, v in out[z]:
                if v == b:
                    hits[rk, ri, rj] += 1
    rules: Dict[Tuple[int, int, int], float] = {}
    for rk in range(m):
        for ri in range(k):
            for rj in range(k):
                s, hv = int(support[ri, rj]), int(hits[rk, ri, rj])
                if hv > 0 and s >= min_support:
                    conf = np.float32(np.float64(hv) / np.float64(s))
                    if conf >= np.float32(threshold):
                        rules[(rk, ri, rj)] = float(conf)
    return edges, support, hits, rules


def brute_query(edges, rules, h: int, rk: int) -> Dict[int, float]:
    """Structural score (direct + 2-hop rules, max) with the batch kernel's no-self adjacency."""
    out: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for u, r, v in edges:
        if u != v:
            out[(u, r)].add(v)
    scores: Dict[int, float] = {v: 1.0 for v in out[(h, rk)]}
    for (rkk, ri, rj), conf in rules.items():
        if rkk != rk:
            continue
        for x in out[(h, ri)]:
            for t in out[(x, rj)]:
                if t != h:
                    scores[t] = max(scores.get(t, 0.0), conf)
    return scores


def rebuild(n: int, m: int, kw: Dict, triples: np.ndarray, seed: int = 42) -> SG.NSRScalableGPU:
    """NSR_Scalable_GPU trained from scratch on ``triples`` (the reference for Part B)."""
    model = SG.NSRScalableGPU(n, m, SG.NSRScalableConfig(**kw))
    model.encode_triples_array(np.ascontiguousarray(triples, dtype=np.int32), already_unique=False)
    model.learn_WRR_hebbian(seed=seed)
    model.learn_C_layer()
    torch.cuda.synchronize()
    return model


def hits_dense(model: SG.NSRScalableGPU, cfg: SG.NSRScalableConfig) -> np.ndarray:
    """(M, K, K) int64 triangle counts of a model, using the very kernel of learn_C_layer."""
    m_rel, k = model.M, model.K
    e_fwd = int(model._d_fwd_h.numel())
    chunk = max(1, min(m_rel, int(cfg.cuda_hits_chunk_bytes) // max(1, k * k * 8)))
    out = np.zeros((m_rel, k, k), dtype=np.int64)
    for rk_start in range(0, m_rel, chunk):
        rk_end = min(m_rel, rk_start + chunk)
        d_hits = torch.zeros((rk_end - rk_start, k, k), dtype=torch.int64, device=model.device)
        rc = _get_gpu_lib().launch_c_hits_triangle_device(
            m_rel, k, e_fwd,
            model._d_nbr_indptr.data_ptr(), model._d_nbr_cols.data_ptr(),
            model._d_nbr_rel_indptr.data_ptr(), model._d_nbr_rels.data_ptr(),
            model._d_fwd_h.data_ptr(), model._d_fwd_t.data_ptr(),
            model._d_fwd_rel_indptr.data_ptr(), model._d_fwd_rels.data_ptr(),
            rk_start, rk_end, d_hits.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_c_hits_triangle_device failed: {rc}")
        out[rk_start:rk_end] = d_hits.cpu().numpy()
        del d_hits
    return out


def rules_of(model: SG.NSRScalableGPU) -> Dict[int, float]:
    """Active rule bank as packed key -> confidence (same keys as NSRStreamingMemory.rules)."""
    indptr = model._d_rk_r2_indptr.cpu().numpy()
    ris = model._d_r2_ri.cpu().numpy()
    rjs = model._d_r2_rj.cpu().numpy()
    cfs = model._d_r2_conf.cpu().numpy()
    k = model.K
    out: Dict[int, float] = {}
    for rk in range(model.M):
        for i in range(int(indptr[rk]), int(indptr[rk + 1])):
            out[(rk * k + int(ris[i])) * k + int(rjs[i])] = float(cfs[i])
    return out


def dict_max_diff(a: Dict[int, float], b: Dict[int, float]) -> float:
    return max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)), default=0.0)


# ----------------------------------------------------------------------------
# Part A: exhaustive differential test against the definitions
# ----------------------------------------------------------------------------
def part_a() -> None:
    print("=" * 78)
    print("PART A: differential test vs. enumerated definitions (self-loops + multi-relations)")
    print("=" * 78, flush=True)
    rng = np.random.default_rng(3)
    n, m = 30, 4
    kw = dict(T_thresh=0.2, C_min_support=1, C_rule_threshold=0.05, enable_3hop=False)
    init: Set[Tuple[int, int, int]] = set()
    while len(init) < 90:
        h, t = rng.integers(0, n, 2)
        if rng.random() < 0.12:
            t = h
        init.add((int(h), int(rng.integers(0, m)), int(t)))
    stream = SM.NSRStreamingMemory(n, m, SG.NSRScalableConfig(**kw), sorted(init), compact_threshold=10 ** 9)
    cur: Set[Tuple[int, int, int]] = set(init)
    failures = 0

    def check(tag: str) -> None:
        nonlocal failures
        edges, sup, hits, rules = brute_force(cur, n, m, 1, 0.05)
        ok_s = np.array_equal(stream.C_support, sup)
        ok_h = np.array_equal(stream.get_C_hits_dense(), hits)
        s_rules = {
            (rk, ri, rj): conf
            for key, conf in stream.rules.items()
            for rk, rest in [divmod(key, stream.K * stream.K)]
            for ri, rj in [divmod(rest, stream.K)]
        }
        ok_r = set(s_rules) == set(rules) and all(abs(s_rules[k] - rules[k]) < 1e-7 for k in rules)
        worst = 0.0
        for _ in range(25):
            h, rk = int(rng.integers(0, n)), int(rng.integers(0, m))
            got = stream.query(h, rk, use_WRR=False, use_2hop=True, use_3hop=False, agg_mode="max")
            worst = max(worst, dict_max_diff(got, brute_query(edges, rules, h, rk)))
        ok = ok_s and ok_h and ok_r and worst < 1e-6
        failures += int(not ok)
        print(f"  [{'OK' if ok else 'FAIL'}] {tag:<22s} |T|={len(cur):3d} support={ok_s} hits={ok_h} "
              f"rules={ok_r} ({len(rules):3d}) query_max_diff={worst:.1e}", flush=True)

    check("initial")
    latencies: List[float] = []
    n_self_ins = n_self_del = n_dup = n_absent = 0
    live = sorted(cur)
    for step in range(300):
        h, t = rng.integers(0, n, 2)
        r = int(rng.integers(0, m))
        if rng.random() < 0.15:
            t = h
        if rng.random() < 0.55:
            res = stream.insert_fact(int(h), r, int(t))
            if res.applied:
                cur.add((int(h), r, int(t)))
                n_self_ins += int(res.self_loop)
            else:
                n_dup += 1
        else:
            if cur and rng.random() < 0.85:
                hh, rr, tt = sorted(cur)[int(rng.integers(0, len(cur)))]
                res = stream.delete_fact(hh, rr, tt)
            else:
                res = stream.delete_fact(int(h), r, int(t))
            if res.applied:
                cur.remove((res.h, res.r, res.t))
                n_self_del += int(res.self_loop)
            else:
                n_absent += 1
        latencies.append(res.latency_ms)
        if step % 30 == 29:
            check(f"after step {step}")
    lat = np.asarray(latencies)
    print(f"  self-loop facts: {n_self_ins} inserted / {n_self_del} deleted | duplicate insertions={n_dup} | "
          f"deletions of absent facts={n_absent}")
    print(f"  latency per fact: mean={lat.mean():.3f}ms median={np.median(lat):.3f}ms max={lat.max():.3f}ms")
    t_c = stream.compact()
    check("after compact()")
    print(f"  compaction: {t_c:.3f}s", flush=True)
    assert failures == 0, "Part A failed"
    del stream
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Part B: streaming on real KGs vs. from-scratch rebuilds
# ----------------------------------------------------------------------------
def part_b(name: str) -> None:
    from evaluate import load_dataset

    print("\n" + "=" * 78)
    print(f"PART B: {name} - streaming single facts vs. from-scratch NSR_Scalable_GPU")
    print("=" * 78, flush=True)
    data = load_dataset(name, ROOT / "KINSHIP_1990")
    n, m = data["N"], data["M"]
    train = np.asarray(data["train"], dtype=np.int64).reshape(-1, 3)
    kw = dict(CONFIGS[name])
    rng = np.random.default_rng(0)

    t0 = time.perf_counter()
    stream = SM.NSRStreamingMemory(n, m, SG.NSRScalableConfig(**kw), train, compact_threshold=10 ** 9)
    print(f"  init (GPU main index + CPU mirror + consolidated hit counts): {time.perf_counter() - t0:.2f}s | "
          f"|T|={len(train):,} rules={len(stream.rules):,}", flush=True)
    cur: Set[Tuple[int, int, int]] = {(int(h), int(r), int(t)) for h, r, t in train}

    candidates = [(int(h), int(r), int(t)) for h, r, t in data["valid"] + data["test"] if (int(h), int(r), int(t)) not in cur]
    rng.shuffle(candidates)
    queries = [(int(h), int(r)) for h, r, _ in data["test"][:100]]
    hs = [h for h, _ in queries]
    rs = [r for _, r in queries]
    ref = rebuild(n, m, kw, np.asarray(sorted(cur), dtype=np.int64))

    def compare(label: str, use_wrr: bool, must_hold: bool = True) -> None:
        nonlocal ref
        sup_eq = bool(np.array_equal(stream.C_support, ref.C_support))
        hits_eq = bool(np.array_equal(stream.get_C_hits_dense(), hits_dense(ref, ref.cfg)))
        r_ref = rules_of(ref)
        same_keys = set(stream.rules) == set(r_ref)
        conf_diff = max((abs(stream.rules[k] - r_ref[k]) for k in r_ref), default=0.0) if same_keys else float("inf")
        got = stream.query_batch(hs, rs, use_WRR=use_wrr)
        ref_q = ref.query_batch_dicts_gpu(hs, rs, use_WRR=use_wrr)
        q_diff = max(dict_max_diff(g, r) for g, r in zip(got, ref_q))
        ok = sup_eq and hits_eq and same_keys and conf_diff < 1e-6 and q_diff < 1e-5
        tag = "OK" if ok else ("info" if not must_hold else "FAIL")
        print(f"  [{tag}] {label:<36s} C_support_equal={sup_eq} C_hits_equal={hits_eq} rules_equal={same_keys} "
              f"rules={len(r_ref):,} max_conf_diff={conf_diff:.1e} | 100 queries (W_RR "
              f"{'on' if use_wrr else 'off'}): max_diff={q_diff:.1e}", flush=True)
        if must_hold:
            assert ok, f"{label}: mismatch (support={sup_eq}, hits={hits_eq}, rules={same_keys}, conf={conf_diff}, query={q_diff})"

    def rebuild_reference(label: str) -> None:
        nonlocal ref
        del ref
        gc.collect()
        torch.cuda.empty_cache()
        ref = rebuild(n, m, kw, np.asarray(sorted(cur), dtype=np.int64))
        compare(label, use_wrr=False)

    rebuild_reference("checkpoint 0 (no delta)")

    def apply(ops: List[Tuple[str, int, int, int]], phase: str) -> None:
        t_start = time.perf_counter()
        applied = 0
        for op, h, r, t in ops:
            res = stream.apply_batch([(op, h, r, t)])[0]
            if res.applied:
                applied += 1
                (cur.add if op == "insert" else cur.remove)((int(h), int(r), int(t)))
        print(f"  {phase}: {applied} applied / {len(ops) - applied} no-op in {time.perf_counter() - t_start:.2f}s",
              flush=True)

    # ---- 100 single insertions (5 duplicate attempts + 5 self-loops are part of the 105 operations) --------
    ins = list(candidates[:95])
    ops = [("insert", h, r, t) for h, r, t in ins]
    ops += [("insert", h, r, t) for h, r, t in ins[:5]]  # duplicates -> no-op
    for _ in range(5):
        h = int(rng.integers(0, n))
        ops.append(("insert", h, int(rng.integers(0, m)), h))  # self-loops
    rng.shuffle(ops)
    apply(ops, "phase 1 (single insertions)")
    rebuild_reference("after 100 insertions")

    # ---- 50 single deletions (10 on absent facts) --------------------------------------------------------
    dels = [("delete", h, r, t) for h, r, t in ins[:40]]
    dels += [("delete", h, r, t) for h, r, _ in candidates[95:105]]  # never inserted -> no-op
    rng.shuffle(dels)
    apply(dels, "phase 2 (single deletions)")
    rebuild_reference("after 50 deletions")

    # ---- mini-batches: duplicates, already deleted facts, self-loops -------------------------------------
    live = sorted(cur)
    b1 = [("insert", h, r, t) for h, r, t in ins[50:56]]  # still present -> duplicates
    b1 += [("delete", h, r, t) for h, r, t in live[:4]]
    b2 = [("delete", h, r, t) for h, r, t in live[:2]]  # deleted in b1 -> no-op
    b2 += [("insert", h, r, t) for h, r, _ in candidates[200:206]]
    b3 = [("insert", int(rng.integers(0, n)), int(rng.integers(0, m)), int(rng.integers(0, n))) for _ in range(4)]
    h_sl = int(rng.integers(0, n))
    b3.append(("insert", h_sl, int(rng.integers(0, m)), h_sl))
    b3 += [("delete", h, r, t) for h, r, t in ins[70:74]]
    for bi, batch in enumerate((b1, b2, b3)):
        apply(batch, f"mini-batch {bi + 1}")
        rebuild_reference(f"after mini-batch {bi + 1}")

    # ---- W_RR channels ------------------------------------------------------------------------------------
    compare("last consolidated W_RR, no refresh", use_wrr=True, must_hold=False)
    t_wr = stream.refresh_W_RR()
    print(f"  refresh_W_RR() on the current graph: {t_wr:.2f}s")
    compare("W_RR re-learned on current graph", use_wrr=True)

    # ---- locality + latency report -------------------------------------------------------------------------
    summary = SM.NSRStreamingMemory.summarize_updates(stream.update_log)
    for op in ("insert", "delete"):
        s = summary[op]
        if not s.get("n"):
            continue
        print(f"  [{op}] applied={s['n']} | latency ms: mean={s['latency_ms']['mean']:.3f} "
              f"median={s['latency_ms']['median']:.3f} p95={s['latency_ms']['p95']:.3f} "
              f"max={s['latency_ms']['max']:.3f} | support pairs touched mean={s['support_pairs_touched']['mean']:.1f} "
              f"| hit keys touched mean={s['hit_keys_touched']['mean']:.1f} | rules changed "
              f"mean={s['rules_changed']['mean']:.1f} (max {s['rules_changed']['max']:.0f}) | rule-change fraction "
              f"mean={s['rule_change_fraction']['mean']:.2e} | effective update ratio "
              f"mean={s['effective_update_ratio']['mean']:.2e} | min locality on relevant rules="
              f"{s['min_locality_on_relevant_rules']:.2f}")
    print(f"  [no-op] {summary['no_op']['n']} operations (duplicate insertions / deletions of absent facts)")

    # ---- automatic compaction -----------------------------------------------------------------------------
    absent = next(x for x in ins[:40] if x not in cur)
    stream.compact_threshold = 1
    res = stream.insert_fact(*absent)
    assert res.applied and stream.pending_delta_size == 0 and stream.n_compactions == 2
    cur.add(absent)
    print(f"  automatic compaction after 1 pending fact: {stream.last_compaction_seconds:.2f}s", flush=True)
    rebuild_reference("after automatic compaction")

    del stream, ref
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    assert torch.cuda.is_available()
    part_a()
    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        part_b(name)
    print("\nALL STREAMING MEMORY TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
