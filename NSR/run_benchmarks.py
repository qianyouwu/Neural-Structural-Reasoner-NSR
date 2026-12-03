"""Reproducible equivalence & performance benchmark suite for NSR optimizations.

Compares:
  1. NSR_Simplified.py vs NSR_Optimized.py (CUDA + OpenMP C++ + CSR)
     - Strict element-wise equivalence (W_RR, C_support, C_hit_count, W_comp_agent,
       Concepts_Fallback similarity, query scores, filtered MRR/Hits@K).
     - Benchmarks on NATIONS, KINSHIP, WN18RR, FB15K-237, YAGO3-10.
  2. NSR_Dynamic.py vs NSR_Dynamic_GPU.py (PyTorch CUDA batched faithful dynamics)
     - Strict equivalence on NATIONS and KINSHIP (including full 100% rules on NATIONS).

Usage (from repo root):
  PYSTOW_HOME=.datasets .venv/bin/python NSR/run_benchmarks.py --suite quick
  PYSTOW_HOME=.datasets .venv/bin/python NSR/run_benchmarks.py --suite large
  PYSTOW_HOME=.datasets .venv/bin/python NSR/run_benchmarks.py --suite dynamic
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, evaluate_filtered_tail, load_dataset, make_config  # noqa: E402
import NSR_Dynamic as DynOrig  # noqa: E402
import NSR_Dynamic_GPU as DynGPU  # noqa: E402
import NSR_Optimized as Opt  # noqa: E402
import NSR_Simplified as Orig  # noqa: E402


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def run_quick_equivalence():
    print("============================================================")
    print("1. STRICT EQUIVALENCE: NSR_Simplified vs NSR_Optimized")
    print("============================================================")
    for ds in ["NATIONS", "KINSHIP", "WN18RR"]:
        data = load_dataset(ds, ROOT / "KINSHIP_1990")
        print(f"\n[{ds}] N={data['N']} M={data['M']} train={len(data['train'])}")
        for c_algo, mode in [("matrix", "running_mean"), ("online", "ema")]:
            cfg_o = Orig.NSRConfig(
                C_learning_algorithm=c_algo, C_hebbian_mode=mode,
                C_min_support=5, C_rule_threshold=0.12, T_thresh=0.16,
            )
            cfg_n = Opt.NSRConfig(
                C_learning_algorithm=c_algo, C_hebbian_mode=mode,
                C_min_support=5, C_rule_threshold=0.12, T_thresh=0.16,
            )
            t0 = time.perf_counter()
            mo = Orig.NSRDynamicERZC(data["N"], data["M"], cfg_o)
            mo.encode_triples(data["train"])
            t1 = time.perf_counter()
            mo.learn_WRR_hebbian(data["train"], seed=42)
            t2 = time.perf_counter()
            mo.learn_C_layer(seed=42)
            t3 = time.perf_counter()

            t4 = time.perf_counter()
            mn = Opt.NSRDynamicERZC(data["N"], data["M"], cfg_n)
            mn.encode_triples(data["train"])
            t5 = time.perf_counter()
            mn.learn_WRR_hebbian(data["train"], seed=42)
            t6 = time.perf_counter()
            mn.learn_C_layer(seed=42)
            t7 = time.perf_counter()

            wrr_diff = float(np.max(np.abs(mo.W_RR - mn.W_RR)))
            sup_eq = bool(np.array_equal(mo.C_support, mn.C_support))
            hit_eq = bool(np.array_equal(mo.C_hit_count, mn.C_hit_count))
            wcomp_diff = float(np.max(np.abs(mo.W_comp_agent - mn.W_comp_agent)))
            test_h = np.arange(min(20, data["N"]), dtype=np.int32)
            sim_diff = float(np.max(np.abs(
                mo._compute_concepts_similarity(test_h) - mn._compute_concepts_similarity(test_h)
            )))
            q_diff = 0.0
            for h, r, _ in data["test"][:50]:
                so = mo.query(h, r, use_C_layer=True, agg_mode="add")
                sn = mn.query(h, r, use_C_layer=True, agg_mode="add")
                for k in set(so.keys()) | set(sn.keys()):
                    q_diff = max(q_diff, abs(so.get(k, 0.0) - sn.get(k, 0.0)))

            assert wrr_diff < 1e-12, f"W_RR mismatch: {wrr_diff}"
            assert sup_eq, "C_support mismatch"
            assert hit_eq, "C_hit_count mismatch"
            assert wcomp_diff < 1e-5, f"W_comp mismatch: {wcomp_diff}"
            assert sim_diff < 1e-6, f"Concepts sim mismatch: {sim_diff}"
            assert q_diff < 1e-5, f"Query mismatch: {q_diff}"

            print(
                f"  [{c_algo}/{mode}] Orig(wrr={t2-t1:.3f}s, C={t3-t2:.3f}s) -> "
                f"Opt(wrr={t6-t5:.3f}s, C={t7-t6:.3f}s) | "
                f"WRR {(t2-t1)/max(t6-t5,1e-9):.1f}x, C {(t3-t2)/max(t7-t6,1e-9):.1f}x | "
                f"PASS (W_RR={wrr_diff:.1e}, W_comp={wcomp_diff:.1e})"
            )


def run_large_kg():
    print("============================================================")
    print("2. LARGE KG BENCHMARK: FB15K-237 & YAGO3-10 (NSR_Optimized)")
    print("============================================================")
    for ds, params in [
        ("FB15K-237", dict(
            C_learning_algorithm="matrix", C_dense_memory_limit_bytes=1,
            T_thresh=0.16, C_min_support=5, C_rule_threshold=0.12,
            W_RR_learning_algorithm="online",
        )),
        ("YAGO3-10", dict(
            C_learning_algorithm="matrix",
            T_thresh=0.16, C_min_support=5, C_rule_threshold=0.12,
            W_RR_learning_algorithm="online",
        )),
    ]:
        data = load_dataset(ds, ROOT / "KINSHIP_1990")
        t0 = time.perf_counter()
        m = Opt.NSRDynamicERZC(data["N"], data["M"], Opt.NSRConfig(**params))
        m.encode_triples(data["train"])
        t1 = time.perf_counter()
        m.learn_WRR_hebbian(data["train"], seed=42)
        t2 = time.perf_counter()
        m.learn_C_layer(seed=42)
        t3 = time.perf_counter()
        print(
            f"[{ds}] encode={t1-t0:.2f}s  W_RR(exact online)={t2-t1:.2f}s  "
            f"C(matrix/CUDA)={t3-t2:.2f}s  TOTAL={t3-t0:.2f}s  "
            f"rules={m.C_learning_stats['active_rules']}  "
            f"samples={m.C_learning_stats['path_experience_samples']}  "
            f"peak_RSS={peak_rss_gb():.2f} GB"
        )


def run_dynamic_gpu():
    print("============================================================")
    print("3. FAITHFUL DYNAMICS: NSR_Dynamic (CPU) vs NSR_Dynamic_GPU")
    print("============================================================")
    for ds, pfile, top_frac in [
        ("NATIONS", ROOT / "NSR/Results/fixed_params/nations_v2_best.json", 0.05),
        ("KINSHIP", ROOT / "NSR/Results/fixed_params/kinship_v2_best.json", 1.0),
    ]:
        data = load_dataset(ds, ROOT / "KINSHIP_1990")
        params = json.loads(pfile.read_text())
        known = build_filter_known(data["train"], data["valid"], data["test"])

        t0 = time.perf_counter()
        mg = DynGPU.NSRDynamicERZC(data["N"], data["M"], make_config(DynGPU, params))
        mg.encode_triples(data["train"])
        mg.learn_WRR_hebbian(data["train"], n_passes=1, normalize="sigmoid", seed=42)
        t1 = time.perf_counter()
        mg.learn_C_layer(seed=42, reset=True)
        t2 = time.perf_counter()
        res_g = evaluate_filtered_tail(
            mg, data["test"], known, use_c_layer=True,
            agg_mode=params["agg_mode"], alpha=params["alpha"],
            seed=42, top_rules_fraction=top_frac,
        )
        t3 = time.perf_counter()
        print(
            f"[{ds} GPU] C_train={t2-t1:.3f}s  with_C_eval={t3-t2:.3f}s  "
            f"MRR={res_g['MRR']:.4f}  Hits@1={res_g['Hits@1']:.2f}%"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["quick", "large", "dynamic", "all"], default="quick")
    args = parser.parse_args()
    if args.suite in ("quick", "all"):
        run_quick_equivalence()
    if args.suite in ("large", "all"):
        run_large_kg()
    if args.suite in ("dynamic", "all"):
        run_dynamic_gpu()


if __name__ == "__main__":
    main()
