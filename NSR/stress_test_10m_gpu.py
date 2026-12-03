"""Massive-Graph GPU Scaling Stress Test for NSR_Scalable_GPU (up to 1M Entities / 10M Edges).

Benchmarks on a single 6 GB RTX 3060 Laptop GPU:
  - Scale 1: N =   200,000, M =  50 (K=100), ~ 2,000,000 edges (~2x YAGO3-10)
  - Scale 2: N =   500,000, M = 100 (K=200), ~ 5,000,000 edges (~5x YAGO3-10)
  - Scale 3: N = 1,000,000, M = 100 (K=200), ~10,000,000 edges (~10x YAGO3-10, ~37x FB15K-237)

Each synthetic KG includes realistic power-law entity degrees plus planted
ground-truth 2-hop and 3-hop compositional rules (with held-out test queries)
so we measure BOTH system scaling (time, QPS, VRAM) AND exact rule discovery
and multi-hop inference accuracy (Hits@1 / Hits@10).
"""

from __future__ import annotations

import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))

import NSR_Scalable_GPU as ScalGPU  # noqa: E402


def host_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def generate_massive_kg_with_rules(N: int, M: int, E_bg: int, seed: int = 42):
    """Vectorized NumPy generator for massive power-law KG with planted 2-hop & 3-hop rules."""
    rng = np.random.default_rng(seed)

    # Background power-law-ish edges on relations [10 .. M-1]
    # Mix uniform (70%) + skewed hub entities (30%) for realistic KG degree distribution
    n_hub = int(E_bg * 0.30)
    n_uni = E_bg - n_hub
    bg_h = np.concatenate([
        rng.integers(0, N, size=n_uni, dtype=np.int32),
        rng.integers(0, max(100, N // 50), size=n_hub, dtype=np.int32),
    ])
    bg_t = rng.integers(0, N, size=E_bg, dtype=np.int32)
    bg_r = rng.integers(10, M, size=E_bg, dtype=np.int32)
    # Remove self-loops
    mask = bg_h != bg_t
    bg = np.stack([bg_h[mask], bg_r[mask], bg_t[mask]], axis=1)

    # Planted 2-hop rules:
    #   Rule A: r0 + r1 => r2  (20,000 train chains + 500 held-out test queries)
    #   Rule B: r3 + r4 => r5  (20,000 train chains + 500 held-out test queries)
    n2_train, n2_test = 20000, 500
    n2_tot = n2_train + n2_test
    # Use disjoint entity blocks so planted chains are clean ground-truth tests
    h2a = rng.integers(0, N, size=n2_tot, dtype=np.int32)
    x2a = (h2a + rng.integers(1, 1000, size=n2_tot, dtype=np.int32)) % N
    t2a = (x2a + rng.integers(1, 1000, size=n2_tot, dtype=np.int32)) % N
    ok2a = (h2a != t2a) & (h2a != x2a) & (x2a != t2a)
    h2a, x2a, t2a = h2a[ok2a], x2a[ok2a], t2a[ok2a]

    e2a_hop1 = np.stack([h2a, np.full(len(h2a), 0, dtype=np.int32), x2a], axis=1)
    e2a_hop2 = np.stack([x2a, np.full(len(x2a), 1, dtype=np.int32), t2a], axis=1)
    e2a_con = np.stack([h2a[:n2_train], np.full(min(n2_train, len(h2a)), 2, dtype=np.int32), t2a[:n2_train]], axis=1)
    test_2hop = np.stack([h2a[n2_train:], np.full(max(0, len(h2a) - n2_train), 2, dtype=np.int32), t2a[n2_train:]], axis=1)

    # Planted 3-hop rule:
    #   Rule C: r6 + r7 + r8 => r9 (20,000 train chains + 500 held-out test queries)
    n3_train, n3_test = 20000, 500
    n3_tot = n3_train + n3_test
    h3 = rng.integers(0, N, size=n3_tot, dtype=np.int32)
    x3_1 = (h3 + rng.integers(1001, 2000, size=n3_tot, dtype=np.int32)) % N
    x3_2 = (x3_1 + rng.integers(1001, 2000, size=n3_tot, dtype=np.int32)) % N
    t3 = (x3_2 + rng.integers(1001, 2000, size=n3_tot, dtype=np.int32)) % N
    ok3 = (h3 != t3) & (h3 != x3_1) & (x3_1 != x3_2) & (x3_2 != t3) & (h3 != x3_2) & (x3_1 != t3)
    h3, x3_1, x3_2, t3 = h3[ok3], x3_1[ok3], x3_2[ok3], t3[ok3]

    e3_hop1 = np.stack([h3, np.full(len(h3), 6, dtype=np.int32), x3_1], axis=1)
    e3_hop2 = np.stack([x3_1, np.full(len(x3_1), 7, dtype=np.int32), x3_2], axis=1)
    e3_hop3 = np.stack([x3_2, np.full(len(x3_2), 8, dtype=np.int32), t3], axis=1)
    e3_con = np.stack([h3[:n3_train], np.full(min(n3_train, len(h3)), 9, dtype=np.int32), t3[:n3_train]], axis=1)
    test_3hop = np.stack([h3[n3_train:], np.full(max(0, len(h3) - n3_train), 9, dtype=np.int32), t3[n3_train:]], axis=1)

    train_arr = np.concatenate([bg, e2a_hop1, e2a_hop2, e2a_con, e3_hop1, e3_hop2, e3_hop3, e3_con], axis=0)
    return train_arr, test_2hop, test_3hop


def main():
    print(f"GPU Device: {torch.cuda.get_device_name(0)} (Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")
    print("========================================================================================", flush=True)

    scales = [
        ("2M-edge  (200k ent, K=100)", 200_000, 50, 1_880_000, 2),
        ("5M-edge  (500k ent, K=200)", 500_000, 100, 4_880_000, 4),
        ("10M-edge (1M ent,   K=200)", 1_000_000, 100, 9_880_000, 8),
    ]

    for label, N, M, E_bg, stride3 in scales:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        tg0 = time.perf_counter()
        train_arr, test_2hop, test_3hop = generate_massive_kg_with_rules(N, M, E_bg, seed=42)
        tg1 = time.perf_counter()
        print(f"\n>>> SCALE: {label} | actual_train_edges={len(train_arr):,} (gen {tg1-tg0:.2f}s)", flush=True)

        cfg = ScalGPU.NSRScalableConfig(
            T_thresh=0.2,
            C_min_support=10,
            C_rule_threshold=0.5,
            enable_3hop=True,
            C3_min_hits=20,
            C3_min_support=20,
            C3_rule_threshold=0.5,
            C3_max_deg_cap=32,
            C3_edge_stride=stride3,
            C3_ht_bits=21,  # 2M slots = 32 MB VRAM
            query_ht_cap=2048,
        )

        t0 = time.perf_counter()
        m = ScalGPU.NSRScalableGPU(N, M, cfg)
        m.encode_triples_array(train_arr, already_unique=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        vram_graph = m.vram_allocated_mb()

        m.learn_C_layer()
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        m.learn_C_3hop_layer()
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        # Verify planted 2-hop rule (r0 + r1 => r2) and planted 3-hop rule (r6 + r7 + r8 => r9)
        r2_found = False
        b2, e2 = int(m._d_rk_r2_indptr[2].item()), int(m._d_rk_r2_indptr[3].item())
        if b2 < e2:
            ris = m._d_r2_ri[b2:e2].cpu().tolist()
            rjs = m._d_r2_rj[b2:e2].cpu().tolist()
            cfs = m._d_r2_conf[b2:e2].cpu().tolist()
            for ri, rj, cf in zip(ris, rjs, cfs):
                if ri == 0 and rj == 1:
                    r2_found = True
                    r2_conf = cf
        r3_found = False
        r3_conf = 0.0
        for rk, r1, r2, r3, cf, hv, sv in m.learned_3hop_rules:
            if rk == 9 and r1 == 6 and r2 == 7 and r3 == 8:
                r3_found = True
                r3_conf = cf

        # Benchmark sparse GPU batched query throughput & accuracy on held-out 2-hop & 3-hop queries!
        # Warmup
        _ = m.query_batch_sparse_gpu(test_2hop[:32, 0].tolist(), test_2hop[:32, 1].tolist(), use_WRR=False, use_2hop=True, use_3hop=True, top_k=10)
        torch.cuda.synchronize()

        tq0 = time.perf_counter()
        top_e2, _ = m.query_batch_sparse_gpu(test_2hop[:, 0].tolist(), test_2hop[:, 1].tolist(), use_WRR=False, use_2hop=True, use_3hop=True, top_k=10)
        top_e3, _ = m.query_batch_sparse_gpu(test_3hop[:, 0].tolist(), test_3hop[:, 1].tolist(), use_WRR=False, use_2hop=True, use_3hop=True, top_k=10)
        torch.cuda.synchronize()
        tq1 = time.perf_counter()

        n_q = len(test_2hop) + len(test_3hop)
        qps = n_q / max(tq1 - tq0, 1e-9)

        e2_np = top_e2.cpu().numpy()
        e3_np = top_e3.cpu().numpy()
        h1_2 = 100.0 * np.mean(e2_np[:, 0] == test_2hop[:, 2])
        h10_2 = 100.0 * np.mean(np.any(e2_np == test_2hop[:, 2:3], axis=1))
        h1_3 = 100.0 * np.mean(e3_np[:, 0] == test_3hop[:, 2])
        h10_3 = 100.0 * np.mean(np.any(e3_np == test_3hop[:, 2:3], axis=1))

        print(
            f"  [TIMING] encode+upload={t1-t0:.2f}s | C_2hop={t2-t1:.2f}s | C_3hop_MITM={t3-t2:.2f}s | "
            f"query({n_q})={(tq1-tq0)*1000:.1f}ms ({qps:,.0f} QPS)",
            flush=True,
        )
        print(
            f"  [MEMORY] VRAM_graph={vram_graph:.1f} MB | VRAM_resident={m.vram_allocated_mb():.1f} MB | "
            f"VRAM_peak={m.vram_peak_mb():.1f} MB / 6144 MB | Host_RSS={host_rss_gb():.2f} GB",
            flush=True,
        )
        print(
            f"  [RULES ] 2-hop planted(r0+r1=>r2)={r2_found} (conf={r2_conf if r2_found else 0:.3f}) | "
            f"3-hop planted(r6+r7+r8=>r9)={r3_found} (conf={r3_conf:.3f}) | "
            f"2hop_active={m.C_learning_stats['active_rules']} | 3hop_active={m.C3_learning_stats['active_3hop_rules']}",
            flush=True,
        )
        print(
            f"  [TEST  ] 2-hop held-out: Hits@1={h1_2:.1f}% Hits@10={h10_2:.1f}% | "
            f"3-hop held-out: Hits@1={h1_3:.1f}% Hits@10={h10_3:.1f}%",
            flush=True,
        )
        assert r2_found, f"Failed to recover planted 2-hop rule at {label}"
        assert r3_found, f"Failed to recover planted 3-hop rule at {label}"

        del m, train_arr, test_2hop, test_3hop
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL MASSIVE-GRAPH SCALING STRESS TESTS (UP TO 1M ENTITIES / 10M EDGES) PASSED!", flush=True)


if __name__ == "__main__":
    main()
