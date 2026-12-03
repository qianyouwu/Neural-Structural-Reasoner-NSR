"""Verify NSR_Scalable_GPU on WN18RR, FB15K-237, YAGO3-10 + test 3-hop discovery & lift."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
import NSR_Scalable_GPU as ScalGPU  # noqa: E402
import NSR_Simplified_GPU as BaseGPU  # noqa: E402


def eval_sparse_dicts(dicts, triples, known, N, seed=42):
    rng = random.Random(seed)
    ranks = []
    for scores, (h, r, t) in zip(dicts, triples):
        t_score = scores.get(t, 0.0)
        filt = known.get((h, r), set())
        # Count strictly higher non-filtered entities + exact tie-break via expected/random rank
        # For fast exact comparison: compare only scored entities + random tie-break on zero-scored entities!
        if t_score > 0.0:
            higher = 0
            ties = 0
            for e, sc in scores.items():
                if e == t or e in filt:
                    continue
                if sc > t_score + 1e-12:
                    higher += 1
                elif abs(sc - t_score) <= 1e-12:
                    ties += 1
            rank = 1 + higher + (ties // 2)
        else:
            # Unscored target: ranked below all positively scored non-filtered entities,
            # uniformly among remaining unscored non-filtered entities
            pos_other = sum(1 for e, sc in scores.items() if e != t and e not in filt and sc > 0.0)
            n_filt_other = sum(1 for e in filt if e != t)
            n_unscored = max(1, N - n_filt_other - pos_other)
            rank = 1 + pos_other + int(rng.random() * n_unscored)
        ranks.append(rank)
    arr = np.asarray(ranks, dtype=np.float64)
    return {
        "MRR": float((1.0 / arr).mean()),
        "Hits@1": float(100.0 * np.mean(arr <= 1)),
        "Hits@3": float(100.0 * np.mean(arr <= 3)),
        "Hits@10": float(100.0 * np.mean(arr <= 10)),
        "coverage": float(100.0 * np.mean([d.get(t, 0.0) > 0.0 for d, (_, _, t) in zip(dicts, triples)])),
    }


def rel_name(r, relations, M):
    return relations[r] if r < M else f"{relations[r - M]}^-1"


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    datasets = [
        ("WN18RR", dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_min_support=2, C_rule_threshold=0.1,
                        C3_min_hits=5, C3_min_support=5, C3_rule_threshold=0.15, C3_max_deg_cap=64, C3_edge_stride=1,
                        C3_weight_scale=0.85, C3_max_rules_per_rk=64, query_ht_cap=4096), "max", 1.0),
        ("FB15K-237", dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_min_support=2, C_rule_threshold=0.1,
                           C3_min_hits=20, C3_min_support=20, C3_rule_threshold=0.25, C3_max_deg_cap=32, C3_edge_stride=2,
                           C3_weight_scale=0.85, C3_max_rules_per_rk=32, query_ht_cap=8192), "max", 1.0),
        ("YAGO3-10", dict(T_thresh=0.102, W_RR_sigmoid_k=2.856, C_min_support=2, C_rule_threshold=0.1,
                          C3_min_hits=30, C3_min_support=30, C3_rule_threshold=0.20, C3_max_deg_cap=32, C3_edge_stride=4,
                          C3_weight_scale=0.85, C3_max_rules_per_rk=32, query_ht_cap=8192), "add", 1.216),
    ]

    for ds, kw, agg, alpha in datasets:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        data = load_dataset(ds, ROOT / "KINSHIP_1990")
        known = build_filter_known(data["train"], data["valid"], data["test"])
        print(f"\n================ {ds} (N={data['N']:,}, M={data['M']}, |T|={len(data['train']):,}) ================", flush=True)

        # 1. Train Scalable GPU model (2-hop + 3-hop)
        t0 = time.perf_counter()
        ms = ScalGPU.NSRScalableGPU(data["N"], data["M"], ScalGPU.NSRScalableConfig(**kw))
        ms.encode_triples(data["train"])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ms.learn_WRR_hebbian(seed=42)
        t2 = time.perf_counter()
        ms.learn_C_layer()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        ms.learn_C_3hop_layer()
        torch.cuda.synchronize()
        t4 = time.perf_counter()

        print(
            f"  [TRAIN] enc={t1-t0:.2f}s | WRR={t2-t1:.2f}s | C_2hop={t3-t2:.2f}s | C_3hop_MITM={t4-t3:.2f}s | "
            f"VRAM_cur={ms.vram_allocated_mb():.1f}MB | VRAM_peak={ms.vram_peak_mb():.1f}MB",
            flush=True,
        )
        print(f"  [2-HOP] {ms.C_learning_stats}", flush=True)
        print(f"  [3-HOP] {ms.C3_learning_stats}", flush=True)

        # Show top 5 discovered human-readable 3-hop rules!
        top3 = sorted(ms.learned_3hop_rules, key=lambda x: (-x[4], -x[5]))[:5]
        for rk, r1, r2, r3, cf, hv, sv in top3:
            print(
                f"    3-hop rule: {rel_name(r1, data['relations'], data['M'])} + "
                f"{rel_name(r2, data['relations'], data['M'])} + "
                f"{rel_name(r3, data['relations'], data['M'])} => "
                f"{rel_name(rk, data['relations'], data['M'])} "
                f"(conf={cf:.3f}, hits={hv}, sup={sv})",
                flush=True,
            )

        # 2. Verify exact 2-hop equivalence against BaseGPU (NSR_Simplified_GPU)
        mb = BaseGPU.NSRDynamicERZC(
            data["N"], data["M"],
            BaseGPU.NSRConfig(
                T_thresh=kw["T_thresh"], W_RR_sigmoid_k=kw["W_RR_sigmoid_k"],
                C_min_support=kw["C_min_support"], C_rule_threshold=kw["C_rule_threshold"],
                C_learning_algorithm="matrix",
            ),
        )
        mb.encode_triples(data["train"])
        mb.learn_WRR_hebbian(seed=42)
        mb.learn_C_layer(seed=42)
        sup_eq = bool(np.array_equal(ms.C_support, mb.C_support))
        rules_eq = (ms.C_learning_stats["active_rules"] == mb.C_learning_stats["active_rules"])

        # Check 100 test queries exactness between sparse arena vs dense GPU!
        sample = data["test"][:100]
        hs = [x[0] for x in sample]
        rs = [x[1] for x in sample]
        dense_mat = mb.query_batch_gpu(hs, rs, use_WRR=True, use_C_layer=True, agg_mode=agg, alpha=alpha).cpu().numpy()
        sparse_dicts = ms.query_batch_dicts_gpu(hs, rs, use_WRR=True, use_2hop=True, use_3hop=False, agg_mode=agg, alpha=alpha)
        max_q_diff = 0.0
        for i in range(len(sample)):
            row = np.zeros(data["N"], dtype=np.float32)
            for k, v in sparse_dicts[i].items():
                row[k] = v
            max_q_diff = max(max_q_diff, float(np.max(np.abs(row - dense_mat[i]))))
        print(f"  [VERIFY 2-hop Zero-Dense vs Dense GPU] C_support_eq={sup_eq} | rules_eq={rules_eq} | 100-query_diff={max_q_diff:.2e}", flush=True)
        assert sup_eq and rules_eq and max_q_diff < 1e-5

        del mb
        torch.cuda.empty_cache()

        # 3. Compare 2-hop ONLY vs 2-hop + 3-hop on full test set (pure structural, no fallbacks!)
        test_sub = data["test"][:min(5000, len(data["test"]))]
        ths = [x[0] for x in test_sub]
        trs = [x[1] for x in test_sub]

        tq0 = time.perf_counter()
        d2 = []
        for s in range(0, len(test_sub), 256):
            d2.extend(ms.query_batch_dicts_gpu(ths[s:s+256], trs[s:s+256], use_2hop=True, use_3hop=False, agg_mode=agg, alpha=alpha))
        tq1 = time.perf_counter()
        d23 = []
        for s in range(0, len(test_sub), 256):
            d23.extend(ms.query_batch_dicts_gpu(ths[s:s+256], trs[s:s+256], use_2hop=True, use_3hop=True, agg_mode=agg, alpha=alpha))
        tq2 = time.perf_counter()

        m2 = eval_sparse_dicts(d2, test_sub, known, data["N"])
        m23 = eval_sparse_dicts(d23, test_sub, known, data["N"])
        print(
            f"  [PURE STRUCTURAL EVAL ({len(test_sub)} queries, no fallback)]\n"
            f"    2-hop only  ({tq1-tq0:.2f}s): MRR={m2['MRR']:.4f} | H@1={m2['Hits@1']:.2f}% | H@10={m2['Hits@10']:.2f}% | TargetCov={m2['coverage']:.2f}%\n"
            f"    2-hop+3-hop ({tq2-tq1:.2f}s): MRR={m23['MRR']:.4f} ({m23['MRR']-m2['MRR']:+.4f}) | "
            f"H@1={m23['Hits@1']:.2f}% | H@10={m23['Hits@10']:.2f}% ({m23['Hits@10']-m2['Hits@10']:+.2f}%) | "
            f"TargetCov={m23['coverage']:.2f}% ({m23['coverage']-m2['coverage']:+.2f}%)",
            flush=True,
        )
        del ms
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
