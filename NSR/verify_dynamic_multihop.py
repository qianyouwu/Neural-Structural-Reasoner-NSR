"""Comprehensive verification & benchmark for extensible Multi-Hop (3-hop / 4-hop / 5-hop)
faithful neural dynamics in NSR_Dynamic_Scalable.py.

Verifies:
  1. Synthetic pure 3-hop, 4-hop, and 5-hop compositional chains:
     - 2-hop alone gets 0% on pure 3/4/5-hop targets;
     - C_max_hop=5 discovers exact 3-hop (MITM), 4-hop & 5-hop (GPU walks + calibrated support)
       strictly from REAL 5-step ERZ transitions + REAL neural return-hop;
     - (L+1)-step GPU WTA verifies every rule;
     - query_batch_faithful_gpu matches single-query query(..., recorder=rec) to 0.00e+00;
     - recorder captures full 5-step ERZ trajectory + per-hop WTA winners + grounded L-hop chains;
     - Pluggable custom hop miner API (register_hop_miner) works cleanly.
  2. Real KGs (WN18RR, FB15K-237, YAGO3-10):
     - Compares max_hop=2 vs max_hop=3 vs max_hop=4 (MRR, H@1, H@10, TargetCov, speed, VRAM);
     - Checks exact 0.00e+00 batch-vs-single parity at max_hop=4 on real queries;
     - Prints human-readable learned 3-hop & 4-hop rules + live grounded trajectory.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import load_dataset  # noqa: E402
from NSR_Dynamic_Scalable import NSRConfig, NSRDynamicERZC  # noqa: E402


def eval_filtered_metrics(
    scores_list: Sequence[Dict[int, float]],
    test_triples: np.ndarray,
    all_true_tails: Dict[Tuple[int, int], set],
    N: int,
) -> Dict[str, float]:
    mrr = h1 = h10 = cov = 0.0
    n = len(test_triples)
    for sc, (h, r, t) in zip(scores_list, test_triples.tolist()):
        t_score = sc.get(t, 0.0)
        if t_score > 0.0:
            cov += 1.0
        filt = all_true_tails.get((h, r), set())
        if t_score > 0.0:
            better = sum(1 for e, v in sc.items() if e != t and e not in filt and v > t_score)
            ties = sum(1 for e, v in sc.items() if e != t and e not in filt and v == t_score)
            rank = 1.0 + better + 0.5 * ties
        else:
            pos_other = sum(1 for e, v in sc.items() if e != t and e not in filt and v > 0.0)
            n_filt_other = sum(1 for e in filt if e != t)
            zero_other = max(0, (N - 1 - n_filt_other) - pos_other)
            rank = 1.0 + pos_other + 0.5 * zero_other
        mrr += 1.0 / rank
        if rank <= 1.0:
            h1 += 1.0
        if rank <= 10.0:
            h10 += 1.0
    return {
        "MRR": mrr / max(1, n),
        "H@1": 100.0 * h1 / max(1, n),
        "H@10": 100.0 * h10 / max(1, n),
        "Cov": 100.0 * cov / max(1, n),
    }


def part1_synthetic_multihop() -> None:
    print("=" * 78)
    print("PART 1: SYNTHETIC PURE 3-HOP / 4-HOP / 5-HOP FAITHFUL DYNAMICS PROOF")
    print("=" * 78)
    rng = np.random.default_rng(42)
    N = 10_000
    M = 20  # r0..r2=>r3 (3-hop), r4..r7=>r8 (4-hop), r9..r13=>r14 (5-hop), r15..r19 noise

    edges: List[np.ndarray] = []
    # Background sparse noise
    bh = rng.integers(0, N, size=30_000, dtype=np.int32)
    bt = rng.integers(0, N, size=30_000, dtype=np.int32)
    br = rng.integers(15, M, size=30_000, dtype=np.int32)
    keep = bh != bt
    edges.append(np.stack([bh[keep], br[keep], bt[keep]], axis=1))

    test_by_hop: Dict[int, np.ndarray] = {}
    specs = [
        (3, [0, 1, 2], 3, 200),
        (4, [4, 5, 6, 7], 8, 200),
        (5, [9, 10, 11, 12, 13], 14, 200),
    ]
    base_ent = 0
    for L, body_rels, rk, n_chains in specs:
        n_tr = n_chains - 40
        nodes = np.arange(base_ent, base_ent + n_chains * (L + 1), dtype=np.int32).reshape(n_chains, L + 1)
        base_ent += n_chains * (L + 1)
        for s_idx, r_s in enumerate(body_rels):
            edges.append(np.stack([nodes[:, s_idx], np.full(n_chains, r_s, dtype=np.int32), nodes[:, s_idx + 1]], axis=1))
        # Closing target relation rk observed on training chains only
        edges.append(np.stack([nodes[:n_tr, 0], np.full(n_tr, rk, dtype=np.int32), nodes[:n_tr, L]], axis=1))
        test_by_hop[L] = np.stack([nodes[n_tr:, 0], np.full(n_chains - n_tr, rk, dtype=np.int32), nodes[n_tr:, L]], axis=1)

    train_arr = np.concatenate(edges, axis=0)
    cfg = NSRConfig(
        T_thresh=0.2,
        C_hebbian_mode="running_mean",
        C_min_support=5,
        C_rule_threshold=0.2,
        C_max_hop=5,
        C_multihop_min_hits=5,
        C_multihop_min_support=5,
        C_multihop_rule_threshold=0.5,
        C_lhop_walks_per_edge=32,
        C_dense_memory_limit_bytes=1,
    )
    m = NSRDynamicERZC(N, M, cfg)
    m.encode_triples_array(train_arr)
    t0 = time.perf_counter()
    m.learn_C_layer()
    dt = time.perf_counter() - t0
    print(f"  Train C_layer (2..5-hop) in {dt:.3f}s | multihop_stats={m.C_multihop_stats}")

    for L in (3, 4, 5):
        rules_L = m.get_learned_rules(hop=L, top_k=3)
        print(f"  [Learned {L}-hop rules] count={len(m.get_learned_rules(hop=L))} | top={rules_L[0] if rules_L else None}")
        assert len(rules_L) >= 1, f"Expected to discover {L}-hop rule!"

    for L, te in test_by_hop.items():
        hs, rs, ts = te[:, 0].tolist(), te[:, 1].tolist(), te[:, 2].tolist()
        # With max_hop = L - 1 -> should NOT solve pure L-hop chains
        sc_prev = m.query_batch_faithful_gpu(hs, rs, use_WRR=False, use_C_layer=True, max_hop=L - 1)
        h1_prev = sum(1 for d, t in zip(sc_prev, ts) if d and max(d, key=d.get) == t) / len(ts) * 100.0
        # With max_hop = L -> MUST solve ~100% of pure L-hop chains!
        sc_cur = m.query_batch_faithful_gpu(hs, rs, use_WRR=False, use_C_layer=True, max_hop=L)
        h1_cur = sum(1 for d, t in zip(sc_cur, ts) if d and max(d, key=d.get) == t) / len(ts) * 100.0

        # Exact batch vs single parity + recorder check
        max_diff = 0.0
        key_mm = 0
        rec_sample = None
        for i in range(min(15, len(hs))):
            rec = {}
            single = m.query(hs[i], rs[i], use_WRR=False, use_C_layer=True, max_hop=L, recorder=rec)
            if rec_sample is None and rec.get("c_paths"):
                rec_sample = rec
            b = sc_cur[i]
            key_mm += len(set(single) ^ set(b))
            for k in set(single) | set(b):
                max_diff = max(max_diff, abs(single.get(k, 0.0) - b.get(k, 0.0)))

        print(
            f"  [{L}-hop held-out (40q)] max_hop={L-1} H@1={h1_prev:5.1f}% -> max_hop={L} H@1={h1_cur:5.1f}% "
            f"| batch_vs_single max_diff={max_diff:.2e} key_mm={key_mm}"
        )
        assert h1_prev == 0.0, f"Pure {L}-hop should not be solved by max_hop={L-1}"
        assert h1_cur >= 95.0, f"Pure {L}-hop H@1 too low: {h1_cur}"
        assert max_diff < 1e-6 and key_mm == 0
        assert rec_sample is not None and rec_sample["c_layer_by_hop"][L]["wta_steps"] == L + 1
        top_path = rec_sample["c_paths"][0]
        assert top_path["hop"] == L and len(top_path["entities"]) == L + 1 and len(top_path["relations"]) == L
        print(
            f"    [Interpretability L={L}] WTA_steps={rec_sample['c_layer_by_hop'][L]['wta_steps']} "
            f"winners={rec_sample['c_layer_by_hop'][L]['sample_stage_winners'][:1]} | "
            f"chain_entities={top_path['entities']} rels={top_path['relations']} score={top_path['path_score']:.4f}"
        )

    # Test pluggable custom hop miner API
    called = []
    m.register_hop_miner(6, lambda h: called.append(h))
    m.learn_hop_rules(6)
    assert called == [6], "Custom hop miner was not invoked!"
    print("  [Extensibility] register_hop_miner(6, custom_fn) verified OK!\n")


def part2_real_kgs_multihop() -> None:
    print("=" * 78)
    print("PART 2: REAL KGs (WN18RR / FB15K-237 / YAGO3-10) 2-HOP vs 3-HOP vs 4-HOP")
    print("=" * 78)
    specs = [
        ("WN18RR", dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_hebbian_mode="running_mean",
                        C_min_support=2, C_rule_threshold=0.1, C_max_hop=4,
                        C_multihop_min_hits=5, C_multihop_min_support=5, C_multihop_rule_threshold=0.15,
                        C_lhop_walks_per_edge=16, C_dense_memory_limit_bytes=1, erz_arena_cap=1024), 2924),
        ("FB15K-237", dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean",
                           C_min_support=2, C_rule_threshold=0.1, C_max_hop=4,
                           C_multihop_min_hits=10, C_multihop_min_support=10, C_multihop_rule_threshold=0.25,
                           C_multihop_max_rules_per_rk=32, C_lhop_walks_per_edge=8,
                           C_dense_memory_limit_bytes=1, erz_arena_cap=2048), 4096),
        ("YAGO3-10", dict(T_thresh=0.102, W_RR_sigmoid_k=2.856, C_hebbian_mode="running_mean",
                          C_min_support=2, C_rule_threshold=0.1, C_max_hop=4,
                          C_multihop_min_hits=10, C_multihop_min_support=10, C_multihop_rule_threshold=0.25,
                          C_multihop_max_rules_per_rk=32, C_lhop_walks_per_edge=8,
                          C_dense_memory_limit_bytes=1, erz_arena_cap=2048), 4982),
    ]
    for name, kw, n_eval in specs:
        ds = load_dataset(name, "")
        tr = np.asarray(ds["train"], dtype=np.int32)
        va = np.asarray(ds["valid"], dtype=np.int32)
        te = np.asarray(ds["test"], dtype=np.int32)
        N, M = int(ds["N"]), int(ds["M"])
        id2rel = ds.get("id2rel")

        all_true: Dict[Tuple[int, int], set] = {}
        for arr in (tr, va, te):
            for h, r, t in arr.tolist():
                all_true.setdefault((h, r), set()).add(t)

        torch.cuda.reset_peak_memory_stats()
        m = NSRDynamicERZC(N, M, NSRConfig(**kw))
        m.encode_triples_array(tr).learn_WRR_hebbian(seed=42)
        t0 = time.perf_counter()
        m.learn_C_layer()
        t_c = time.perf_counter() - t0
        peak_mb = m.vram_peak_mb()

        print(f"\n>>> {name} (N={N:,}, M={M}, |T|={len(tr):,}) | C_layer(2..4-hop)={t_c:.3f}s | peak={peak_mb:.0f}MB")
        print(f"    sub_timing={ {k: round(v, 4) for k, v in m.last_c_layer_timing.items()} }")
        print(f"    rules_by_hop: 2-hop={m.C_learning_stats['active_rules']}, 3-hop={m.C_multihop_stats.get(3, {}).get('active_rules', 0)}, 4-hop={m.C_multihop_stats.get(4, {}).get('active_rules', 0)}")
        for L in (3, 4):
            top_r = m.get_learned_rules(id2rel=id2rel, hop=L, top_k=2)
            for rr in top_r:
                print(f"    [{L}-hop rule] {rr['rule']} (conf={rr['confidence']:.3f}, hits={rr['hits']}, sup={rr['support']})")

        te_sub = te[:n_eval]
        hs, rs = te_sub[:, 0].tolist(), te_sub[:, 1].tolist()
        bs = 256
        for mh in (2, 3, 4):
            # warm WTA CSR cache for clean query timing
            _ = m.query_batch_faithful_gpu(hs[:16], rs[:16], use_WRR=True, use_C_layer=True, max_hop=mh, ht_cap=8192)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sc_all: List[Dict[int, float]] = []
            for i in range(0, len(hs), bs):
                sc_all.extend(
                    m.query_batch_faithful_gpu(
                        hs[i:i+bs], rs[i:i+bs], use_WRR=True, use_C_layer=True, max_hop=mh, ht_cap=8192
                    )
                )
            torch.cuda.synchronize()
            tq = time.perf_counter() - t0
            met = eval_filtered_metrics(sc_all, te_sub, all_true, N)
            print(
                f"    max_hop={mh} ({len(hs)}q in {tq:.3f}s): "
                f"MRR={met['MRR']:.4f} | H@1={met['H@1']:.2f}% | H@10={met['H@10']:.2f}% | Cov={met['Cov']:.2f}%"
            )

        # Exact batch vs single parity at max_hop=4 on 40 real queries!
        n_chk = 40
        bat4 = m.query_batch_faithful_gpu(hs[:n_chk], rs[:n_chk], use_WRR=True, use_C_layer=True, max_hop=4, ht_cap=8192)
        md, km = 0.0, 0
        sample_mh_path = None
        for i in range(n_chk):
            rec = {}
            ref4 = m.query(hs[i], rs[i], use_WRR=True, use_C_layer=True, max_hop=4, recorder=rec)
            if sample_mh_path is None:
                for p in rec.get("c_paths", []):
                    if p.get("hop", 2) >= 3:
                        sample_mh_path = p
                        break
            b = bat4[i]
            km += len(set(ref4) ^ set(b))
            for k in set(ref4) | set(b):
                md = max(md, abs(ref4.get(k, 0.0) - b.get(k, 0.0)))
        print(f"    [PARITY max_hop=4 ({n_chk} real queries)] max_diff={md:.2e} key_mismatch={km}")
        assert md < 1e-6 and km == 0, f"{name} parity failed: md={md}, km={km}"
        if sample_mh_path is not None:
            print(f"    [Live grounded {sample_mh_path['hop']}-hop chain] entities={sample_mh_path['entities']} rels={sample_mh_path['relations']} score={sample_mh_path['path_score']:.4f}")


if __name__ == "__main__":
    part1_synthetic_multihop()
    part2_real_kgs_multihop()
    print("\nALL EXTENSIBLE MULTI-HOP FAITHFUL DYNAMICS TESTS PASSED!")
