"""End-to-end reproducible experiment suite for TEM-NSR (Phases 2, 3, and 4).

Strictly enforces validation-only hyperparameter selection (zero test leakage)
and reports exact metrics, memory footprints, ablations, and interpretable traces.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tem_nsr.data import (
    load_nations,
    load_kinships,
    build_inductive_family_benchmark,
    build_inductive_clan_benchmark,
)
from tem_nsr.eval_utils import (
    build_filter_known,
    compute_model_memory,
    evaluate_filtered_tail,
)
from tem_nsr.simple_baselines import InductiveRGCNBaseline, PureRuleBaseline
from tem_nsr.tem_latent_nsr import (
    NSRBaseline,
    NSRConfig,
    SDMNSR,
    TEMConfig,
    TEMLatentNSR,
)


# ======================================================================
# Phase 2: Faithful Original NSR Baseline (Validation-Only Tuning)
# ======================================================================

def tune_and_eval_nsr_baseline(data: Dict[str, Any]) -> Dict[str, Any]:
    name = data["name"]
    N, M = data["N"], data["M"]
    train, valid, test = data["train"], data["valid"], data["test"]
    known = build_filter_known(train, valid, test)

    # Pre-encode and learn Alg. 3 C-layer once (independent of W_RR / inference hyperparams)
    t0 = time.perf_counter()
    base_template = NSRBaseline(N, M, NSRConfig())
    base_template.encode_triples(train)
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    base_template.learn_C_layer_alg3()
    t_c = time.perf_counter() - t0

    # Validation-only grid search over W_RR_sigmoid_k, T_thresh, tau_c, tau_s, top_k, agg_mode, alpha
    wrr_cache: Dict[float, Tuple[np.ndarray, float]] = {}
    for sig_k in (1.0, 1.8, 3.0):
        t0 = time.perf_counter()
        tmp = NSRBaseline(N, M, NSRConfig(W_RR_sigmoid_k=sig_k))
        tmp.encode_triples(train)
        tmp.learn_WRR_hebbian()
        wrr_cache[sig_k] = (tmp.W_RR.copy(), time.perf_counter() - t0)

    # Compact, disciplined validation grid (no test set touched!)
    if name == "Nations":
        grid_T = [0.25, 0.4]
        grid_tau_c = [0.3, 0.45]
        grid_tau_s = [10, 25]
        grid_topk = [15, 40]
        grid_agg = [("max", 1.0), ("sum", 0.05)]
    else:  # Kinships
        grid_T = [0.25, 0.4]
        grid_tau_c = [0.2, 0.3]
        grid_tau_s = [10, 20]
        grid_topk = [25, 60]
        grid_agg = [("max", 1.0), ("sum", 0.15), ("sum", 0.5)]

    best_valid_mrr = -1.0
    best_params: Dict[str, Any] = {}
    best_model: Optional[NSRBaseline] = None

    for sig_k, (wrr_mat, _) in wrr_cache.items():
        base_template.W_RR = wrr_mat
        for T_thresh in grid_T:
            for tau_c in grid_tau_c:
                for tau_s in grid_tau_s:
                    for topk in grid_topk:
                        for agg_mode, alpha in grid_agg:
                            res_v = evaluate_filtered_tail(
                                base_template, valid, known,
                                query_kwargs={
                                    "use_WRR": True,
                                    "use_C_layer": True,
                                    "T_thresh": T_thresh,
                                    "tau_c": tau_c,
                                    "tau_s": tau_s,
                                    "top_k_rules": topk,
                                    "agg_mode": agg_mode,
                                    "alpha": alpha,
                                },
                            )
                            if res_v["MRR"] > best_valid_mrr:
                                best_valid_mrr = res_v["MRR"]
                                best_params = {
                                    "W_RR_sigmoid_k": sig_k,
                                    "T_thresh": T_thresh,
                                    "tau_c": tau_c,
                                    "tau_s": tau_s,
                                    "top_k_rules": topk,
                                    "agg_mode": agg_mode,
                                    "alpha": alpha,
                                }

    # Rebuild clean final baseline model with best validation params and evaluate ONCE on test
    best_cfg = NSRConfig(
        W_RR_sigmoid_k=best_params["W_RR_sigmoid_k"],
        T_thresh=best_params["T_thresh"],
        C_rule_threshold=best_params["tau_c"],
        C_min_support=best_params["tau_s"],
        alpha=best_params["alpha"],
    )
    best_model = NSRBaseline(N, M, best_cfg)
    t0 = time.perf_counter()
    best_model.encode_triples(train)
    best_model.learn_WRR_hebbian()
    best_model.learn_C_layer_alg3()
    train_sec = time.perf_counter() - t0

    qkw = {
        "use_WRR": True,
        "use_C_layer": True,
        "T_thresh": best_params["T_thresh"],
        "tau_c": best_params["tau_c"],
        "tau_s": best_params["tau_s"],
        "top_k_rules": best_params["top_k_rules"],
        "agg_mode": best_params["agg_mode"],
        "alpha": best_params["alpha"],
    }
    t0 = time.perf_counter()
    test_with_c = evaluate_filtered_tail(best_model, test, known, query_kwargs=qkw)
    eval_sec = time.perf_counter() - t0

    test_no_c = evaluate_filtered_tail(
        best_model, test, known, query_kwargs={**qkw, "use_C_layer": False}
    )
    mem = compute_model_memory(best_model)

    print(
        f"[Phase 2 | {name}] valid MRR={best_valid_mrr:.4f} | "
        f"Test(with C): MRR={test_with_c['MRR']:.4f}, H@1={test_with_c['Hits@1']:.2f}%, "
        f"H@3={test_with_c['Hits@3']:.2f}%, H@10={test_with_c['Hits@10']:.2f}% | "
        f"Test(no C): MRR={test_no_c['MRR']:.4f} | train={train_sec:.3f}s"
    )
    return {
        "dataset": name,
        "best_params": best_params,
        "valid_MRR": best_valid_mrr,
        "test_with_C": test_with_c,
        "test_no_C": test_no_c,
        "train_sec": train_sec,
        "eval_sec": eval_sec,
        "memory": mem,
        "model": best_model,
        "qkw": qkw,
    }


# ======================================================================
# Phase 3 - Task 1: In-Graph Compression Tradeoff (Nations & Kinships)
# ======================================================================

def run_task1_compression(data: Dict[str, Any], base_info: Dict[str, Any]) -> Dict[str, Any]:
    name = data["name"]
    N, M = data["N"], data["M"]
    train, valid, test = data["train"], data["valid"], data["test"]
    known = build_filter_known(train, valid, test)
    base_model: NSRBaseline = base_info["model"]
    base_qkw = base_info["qkw"]

    if name == "Nations":
        K_list = [2, 4, 6, 8, 10, 12, 14]
        D_list = [4, 6, 8, 10, 14]
        s_default = 2
    else:  # Kinships (N=104)
        K_list = [4, 8, 12, 16, 24, 32, 48, 64, 104]
        D_list = [8, 16, 32, 48, 64]
        s_default = 4

    # 1. Tune B_pure structural hyperparameters at mid-K strictly on validation
    mid_K = K_list[len(K_list) // 2]
    best_bpure_cfg: Dict[str, Any] = {}
    best_bpure_val = -1.0
    for trans_mode in ("hebbian", "whitened"):
        lam_grid = [0.0] if trans_mode == "hebbian" else [0.05, 0.25, 1.0]
        for lam in lam_grid:
            tem = TEMLatentNSR(
                N, M,
                tem_cfg=TEMConfig(K_lat=mid_K, mode="B_pure", transition_mode=trans_mode, ridge_lambda=lam),
                nsr_cfg=base_model.cfg,
            ).fit(train, shared_baseline=base_model)
            for gamma_c in (0.0, 0.3, 0.8):
                for eta in (0.0, 0.05):
                    rv = evaluate_filtered_tail(
                        tem, valid, known,
                        query_kwargs={**base_qkw, "gamma_comp_latent": gamma_c, "eta_read": eta},
                    )
                    if rv["MRR"] > best_bpure_val:
                        best_bpure_val = rv["MRR"]
                        best_bpure_cfg = {
                            "transition_mode": trans_mode,
                            "ridge_lambda": lam,
                            "gamma_comp_latent": gamma_c,
                            "eta_read": eta,
                        }

    print(f"[Task 1 | {name}] Best B_pure val config (at K={mid_K}): {best_bpure_cfg} (val MRR={best_bpure_val:.4f})")

    # Sweep K for B_pure (strictly compressed, ZERO N x N W_ZZ)
    b_pure_curve = []
    for K in K_list:
        t0 = time.perf_counter()
        tem = TEMLatentNSR(
            N, M,
            tem_cfg=TEMConfig(
                K_lat=K,
                mode="B_pure",
                transition_mode=best_bpure_cfg["transition_mode"],
                ridge_lambda=best_bpure_cfg["ridge_lambda"],
                gamma_comp_latent=best_bpure_cfg["gamma_comp_latent"],
                eta_read=best_bpure_cfg["eta_read"],
            ),
            nsr_cfg=base_model.cfg,
        ).fit(train, shared_baseline=base_model)
        fit_sec = time.perf_counter() - t0
        qkw = {
            **base_qkw,
            "gamma_comp_latent": best_bpure_cfg["gamma_comp_latent"],
            "eta_read": best_bpure_cfg["eta_read"],
        }
        val_res = evaluate_filtered_tail(tem, valid, known, query_kwargs=qkw)
        test_res = evaluate_filtered_tail(tem, test, known, query_kwargs=qkw)
        test_no_c = evaluate_filtered_tail(tem, test, known, query_kwargs={**qkw, "use_C_layer": False})
        b_pure_curve.append({
            "K": K,
            "K_over_N": round(K / N, 4),
            "valid": val_res,
            "test": test_res,
            "test_no_C": test_no_c,
            "fit_sec": fit_sec,
            "memory": compute_model_memory(tem),
        })
        print(
            f"  B_pure K={K:3d} ({K/N:5.1%}) | "
            f"Test MRR={test_res['MRR']:.4f} (no-C {test_no_c['MRR']:.4f}) | "
            f"H@1={test_res['Hits@1']:5.2f}% H@3={test_res['Hits@3']:5.2f}% | "
            f"LZ_bytes={b_pure_curve[-1]['memory']['lz_param_bytes']}"
        )

    # 2. Tune B_dual (MEC structural manifold + CA3 episodic buffer) on validation
    best_bdual_beta = 0.2
    best_bdual_val = -1.0
    tem_mid_dual = TEMLatentNSR(
        N, M,
        tem_cfg=TEMConfig(
            K_lat=mid_K,
            mode="B_dual",
            transition_mode=best_bpure_cfg["transition_mode"],
            ridge_lambda=best_bpure_cfg["ridge_lambda"],
            gamma_comp_latent=best_bpure_cfg["gamma_comp_latent"],
            eta_read=best_bpure_cfg["eta_read"],
        ),
        nsr_cfg=base_model.cfg,
    ).fit(train, shared_baseline=base_model)
    for beta in (0.05, 0.15, 0.35, 0.7, 1.5, 3.0):
        rv = evaluate_filtered_tail(
            tem_mid_dual, valid, known,
            query_kwargs={
                **base_qkw,
                "beta_struct": beta,
                "gamma_comp_latent": best_bpure_cfg["gamma_comp_latent"],
                "eta_read": best_bpure_cfg["eta_read"],
            },
        )
        if rv["MRR"] > best_bdual_val:
            best_bdual_val = rv["MRR"]
            best_bdual_beta = beta

    print(f"[Task 1 | {name}] Best B_dual beta={best_bdual_beta} (val MRR={best_bdual_val:.4f})")

    b_dual_curve = []
    for K in K_list:
        t0 = time.perf_counter()
        tem_d = TEMLatentNSR(
            N, M,
            tem_cfg=TEMConfig(
                K_lat=K,
                mode="B_dual",
                transition_mode=best_bpure_cfg["transition_mode"],
                ridge_lambda=best_bpure_cfg["ridge_lambda"],
                beta_struct=best_bdual_beta,
                gamma_comp_latent=best_bpure_cfg["gamma_comp_latent"],
                eta_read=best_bpure_cfg["eta_read"],
            ),
            nsr_cfg=base_model.cfg,
        ).fit(train, shared_baseline=base_model)
        fit_sec = time.perf_counter() - t0
        qkw = {
            **base_qkw,
            "beta_struct": best_bdual_beta,
            "gamma_comp_latent": best_bpure_cfg["gamma_comp_latent"],
            "eta_read": best_bpure_cfg["eta_read"],
        }
        val_res = evaluate_filtered_tail(tem_d, valid, known, query_kwargs=qkw)
        test_res = evaluate_filtered_tail(tem_d, test, known, query_kwargs=qkw)
        test_no_c = evaluate_filtered_tail(tem_d, test, known, query_kwargs={**qkw, "use_C_layer": False})
        b_dual_curve.append({
            "K": K,
            "K_over_N": round(K / N, 4),
            "valid": val_res,
            "test": test_res,
            "test_no_C": test_no_c,
            "fit_sec": fit_sec,
            "memory": compute_model_memory(tem_d),
        })
        print(
            f"  B_dual K={K:3d} ({K/N:5.1%}) | "
            f"Test MRR={test_res['MRR']:.4f} (no-C {test_no_c['MRR']:.4f}) | "
            f"H@1={test_res['Hits@1']:5.2f}% H@3={test_res['Hits@3']:5.2f}%"
        )

    # 3. Scheme A (SDM-NSR): compare A1 random vs A2 kwta_topo + crosstalk SNR diagnostics
    sdm_curve = []
    for code_mode in ("random", "kwta_topo"):
        for D in D_list:
            t0 = time.perf_counter()
            sdm = SDMNSR(
                N, M, D=D, s=min(s_default, D), code_mode=code_mode, centered=True, eta_read=0.05,
                cfg=base_model.cfg,
            ).fit(
                train,
                W_RR=base_model.W_RR,
                W_comp_agent=base_model.W_comp_agent,
                C_support=base_model.C_support,
            )
            fit_sec = time.perf_counter() - t0
            test_res = evaluate_filtered_tail(sdm, test, known, query_kwargs=base_qkw)
            diag = sdm.compute_crosstalk_diagnostics()
            sdm_curve.append({
                "code_mode": code_mode,
                "D": D,
                "s": sdm.s,
                "D_over_N": round(D / N, 4),
                "test": test_res,
                "diagnostics": diag,
                "fit_sec": fit_sec,
                "memory": compute_model_memory(sdm),
            })
            print(
                f"  SDM({code_mode:9s}) D={D:3d} ({D/N:5.1%}, s={sdm.s}) | "
                f"Test MRR={test_res['MRR']:.4f} | H@1={test_res['Hits@1']:5.2f}% | "
                f"SNR={diag['empirical_SNR']:.2f} (theo {diag['theoretical_SNR_D_over_sqrt_Er']:.2f}), "
                f"FP={diag['single_hop_FP_rate_at_eta']*100:.1f}%"
            )

    # 4. Oja vs SVD verification at best validation K of B_pure
    best_k_entry = max(b_pure_curve, key=lambda d: d["valid"]["MRR"])
    K_star = int(best_k_entry["K"])
    t0 = time.perf_counter()
    tem_oja = TEMLatentNSR(
        N, M,
        tem_cfg=TEMConfig(
            K_lat=K_star,
            mode="B_pure",
            basis_solver="oja",
            transition_mode=best_bpure_cfg["transition_mode"],
            ridge_lambda=best_bpure_cfg["ridge_lambda"],
            gamma_comp_latent=best_bpure_cfg["gamma_comp_latent"],
            eta_read=best_bpure_cfg["eta_read"],
        ),
        nsr_cfg=base_model.cfg,
    ).fit(train, shared_baseline=base_model)
    oja_sec = time.perf_counter() - t0
    oja_res = evaluate_filtered_tail(
        tem_oja, test, known,
        query_kwargs={
            **base_qkw,
            "gamma_comp_latent": best_bpure_cfg["gamma_comp_latent"],
            "eta_read": best_bpure_cfg["eta_read"],
        },
    )
    print(f"  [Oja Local Hebbian Check @ K={K_star}] Test MRR={oja_res['MRR']:.4f} "
          f"(vs SVD {best_k_entry['test']['MRR']:.4f}, time={oja_sec:.3f}s)")

    return {
        "dataset": name,
        "N": N,
        "M": M,
        "best_bpure_cfg": best_bpure_cfg,
        "best_bdual_beta": best_bdual_beta,
        "b_pure_curve": b_pure_curve,
        "b_dual_curve": b_dual_curve,
        "sdm_curve": sdm_curve,
        "oja_check": {"K": K_star, "test": oja_res, "fit_sec": oja_sec},
    }


# ======================================================================
# Phase 3 - Task 2: Cross-Graph Inductive / Zero-Shot Generalization
# ======================================================================

def run_task2_inductive(bench: Dict[str, Any]) -> Dict[str, Any]:
    name = bench["name"]
    tr = bench["train_graph"]
    va = bench["valid_graph"]
    te = bench["test_graph"]
    M = bench["M"]

    known_va = build_filter_known(va["all_triples"])
    known_te = build_filter_known(te["all_triples"])

    print(f"\n=== Task 2: Cross-Graph Inductive Benchmark [{name}] ===")
    print(f"  Train: N={tr['N']}, E={len(tr['support'])} | "
          f"Valid: N={va['N']}, sup={len(va['support'])}, q2={len(va['queries_intact_2hop'])}, q3={len(va['queries_broken_or_3hop'])} | "
          f"Test: N={te['N']}, sup={len(te['support'])}, q2={len(te['queries_intact_2hop'])}, q3={len(te['queries_broken_or_3hop'])}")

    # 1. Fit Original NSR on G_train and tune inference params on G_valid
    t0 = time.perf_counter()
    nsr_cfg = NSRConfig(W_RR_sigmoid_k=2.0, T_thresh=0.3, C_rule_threshold=0.2, C_min_support=3)
    nsr_tr = NSRBaseline(tr["N"], M, nsr_cfg)
    nsr_tr.encode_triples(tr["support"])
    nsr_tr.learn_WRR_hebbian()
    nsr_tr.learn_C_layer_alg3()
    nsr_train_sec = time.perf_counter() - t0

    nsr_va = nsr_tr.transfer_to_new_graph(va["N"], va["support"])
    best_nsr_qkw = {}
    best_nsr_val = -1.0
    for T_t in (0.2, 0.4, 0.6):
        for tc in (0.15, 0.35):
            for agg, alp in (("max", 1.0), ("sum", 0.3)):
                qkw = {"use_WRR": True, "use_C_layer": True, "T_thresh": T_t, "tau_c": tc, "tau_s": 3, "agg_mode": agg, "alpha": alp}
                rv = evaluate_filtered_tail(nsr_va, va["queries_all"], known_va, query_kwargs=qkw)
                if rv["MRR"] > best_nsr_val:
                    best_nsr_val = rv["MRR"]
                    best_nsr_qkw = qkw

    t0 = time.perf_counter()
    nsr_te = nsr_tr.transfer_to_new_graph(te["N"], te["support"])
    nsr_bind_sec = time.perf_counter() - t0

    # 2. Pure Rule Baseline (W_CC only)
    rule_tr = PureRuleBaseline(tr["N"], M, nsr_cfg).fit(tr["support"])
    rule_te = rule_tr.transfer_to_new_graph(te["N"], te["support"])

    # 3. Inductive TEM-NSR (Scheme C): tune K, ridge_lambda, pi_steps, pi_gamma, beta_struct strictly on G_valid
    best_tem_cfg: Dict[str, Any] = {}
    best_tem_pure_val = -1.0
    for K_lat in (8, 12, 16, 24):
        for lam in (0.1, 0.5):
            for pi_s, pi_g in ((0, 0.0), (1, 0.5), (2, 0.55)):
                tem_tr = TEMLatentNSR(
                    tr["N"], M,
                    tem_cfg=TEMConfig(
                        K_lat=K_lat,
                        mode="C_inductive",
                        transition_mode="whitened",
                        ridge_lambda=lam,
                        use_episodic=False,
                        pi_steps=pi_s,
                        pi_gamma=pi_g,
                        gamma_comp_latent=0.4,
                    ),
                    nsr_cfg=nsr_cfg,
                ).fit(tr["support"], shared_baseline=nsr_tr)
                tem_va = tem_tr.fast_bind_new_graph(va["N"], va["support"], use_episodic=False)
                for gamma_c in (0.0, 0.3, 0.8):
                    rv = evaluate_filtered_tail(
                        tem_va, va["queries_all"], known_va,
                        query_kwargs={**best_nsr_qkw, "gamma_comp_latent": gamma_c},
                    )
                    if rv["MRR"] > best_tem_pure_val:
                        best_tem_pure_val = rv["MRR"]
                        best_tem_cfg = {
                            "K_lat": K_lat,
                            "ridge_lambda": lam,
                            "pi_steps": pi_s,
                            "pi_gamma": pi_g,
                            "gamma_comp_latent": gamma_c,
                        }

    # Fit best C_inductive source model
    t0 = time.perf_counter()
    tem_tr_best = TEMLatentNSR(
        tr["N"], M,
        tem_cfg=TEMConfig(
            K_lat=best_tem_cfg["K_lat"],
            mode="C_inductive",
            transition_mode="whitened",
            ridge_lambda=best_tem_cfg["ridge_lambda"],
            use_episodic=False,
            pi_steps=best_tem_cfg["pi_steps"],
            pi_gamma=best_tem_cfg["pi_gamma"],
            gamma_comp_latent=best_tem_cfg["gamma_comp_latent"],
        ),
        nsr_cfg=nsr_cfg,
    ).fit(tr["support"], shared_baseline=nsr_tr)
    tem_train_sec = time.perf_counter() - t0

    # Tune beta_struct for Dual-TEM on G_valid
    tem_va_dual = tem_tr_best.fast_bind_new_graph(va["N"], va["support"], use_episodic=True)
    best_beta = 0.3
    best_dual_val = -1.0
    for beta in (0.1, 0.3, 0.7, 1.5, 3.0):
        rv = evaluate_filtered_tail(
            tem_va_dual, va["queries_all"], known_va,
            query_kwargs={**best_nsr_qkw, "beta_struct": beta, "gamma_comp_latent": best_tem_cfg["gamma_comp_latent"]},
        )
        if rv["MRR"] > best_dual_val:
            best_dual_val = rv["MRR"]
            best_beta = beta

    t0 = time.perf_counter()
    tem_te_pure = tem_tr_best.fast_bind_new_graph(te["N"], te["support"], use_episodic=False)
    tem_bind_pure_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    tem_te_dual = tem_tr_best.fast_bind_new_graph(te["N"], te["support"], use_episodic=True)
    tem_bind_dual_sec = time.perf_counter() - t0

    # 4. Black-box Inductive 2-layer R-GCN baseline
    t0 = time.perf_counter()
    rgcn_tr = InductiveRGCNBaseline(tr["N"], M, hidden_dim=32, epochs=120, lr=1e-2, seed=42).fit(tr["support"])
    rgcn_train_sec = time.perf_counter() - t0
    rgcn_te = rgcn_tr.bind_new_graph(te["N"], te["support"])

    # Evaluate all models across intact_2hop, broken_or_3hop, and all queries on G_test
    tem_qkw = {
        **best_nsr_qkw,
        "beta_struct": best_beta,
        "gamma_comp_latent": best_tem_cfg["gamma_comp_latent"],
    }
    models_to_eval = [
        ("PureRule (L_C only)", rule_te, best_nsr_qkw),
        ("Original NSR (W_RR+L_C)", nsr_te, best_nsr_qkw),
        ("TEM-NSR C-Pure (L_G+L_C, no epi)", tem_te_pure, tem_qkw),
        ("TEM-NSR C-Dual (L_G+epi+L_C)", tem_te_dual, tem_qkw),
        ("TEM-NSR C-Dual (no L_C ablation)", tem_te_dual, {**tem_qkw, "use_C_layer": False}),
        ("Inductive R-GCN (backprop ref)", rgcn_te, {}),
    ]

    table = {}
    for label, mdl, qkw in models_to_eval:
        r_intact = evaluate_filtered_tail(mdl, te["queries_intact_2hop"], known_te, query_kwargs=qkw)
        r_broken = evaluate_filtered_tail(mdl, te["queries_broken_or_3hop"], known_te, query_kwargs=qkw)
        r_all = evaluate_filtered_tail(mdl, te["queries_all"], known_te, query_kwargs=qkw)
        table[label] = {
            "intact_2hop": r_intact,
            "broken_or_3hop": r_broken,
            "all": r_all,
        }
        print(
            f"  {label:34s} | "
            f"Intact-2hop MRR={r_intact['MRR']:.4f} (H@1={r_intact['Hits@1']:5.1f}%) | "
            f"Broken/3hop MRR={r_broken['MRR']:.4f} (H@1={r_broken['Hits@1']:5.1f}%) | "
            f"ALL MRR={r_all['MRR']:.4f}"
        )

    return {
        "benchmark": name,
        "best_nsr_qkw": best_nsr_qkw,
        "best_tem_cfg": {**best_tem_cfg, "beta_struct": best_beta},
        "timings": {
            "nsr_train_sec": nsr_train_sec,
            "nsr_bind_sec": nsr_bind_sec,
            "tem_train_sec": tem_train_sec,
            "tem_bind_pure_sec": tem_bind_pure_sec,
            "tem_bind_dual_sec": tem_bind_dual_sec,
            "rgcn_train_sec": rgcn_train_sec,
        },
        "results": table,
        "tem_te_dual": tem_te_dual,
        "tem_te_pure": tem_te_pure,
        "tem_qkw": tem_qkw,
        "known_te": known_te,
    }


# ======================================================================
# Phase 3 - Task 3: Interpretability & Error Audit Traces
# ======================================================================

def run_task3_interpretability(
    kinships: Dict[str, Any],
    kin_base: Dict[str, Any],
    kin_t1: Dict[str, Any],
    fam_bench: Dict[str, Any],
    fam_t2: Dict[str, Any],
) -> Dict[str, Any]:
    print("\n=== Task 3: Interpretability & Error Audit ===")
    known_kin = build_filter_known(kinships["train"], kinships["valid"], kinships["test"])
    cfg_k = kin_t1["best_bpure_cfg"]
    tem_kin_dual = TEMLatentNSR(
        kinships["N"], kinships["M"],
        tem_cfg=TEMConfig(
            K_lat=24,
            mode="B_dual",
            transition_mode=cfg_k["transition_mode"],
            ridge_lambda=cfg_k["ridge_lambda"],
            beta_struct=kin_t1["best_bdual_beta"],
            gamma_comp_latent=cfg_k["gamma_comp_latent"],
            eta_read=cfg_k["eta_read"],
        ),
        nsr_cfg=kin_base["model"].cfg,
    ).fit(kinships["train"], shared_baseline=kin_base["model"])
    qkw_kin = {
        **kin_base["qkw"],
        "beta_struct": kin_t1["best_bdual_beta"],
        "gamma_comp_latent": cfg_k["gamma_comp_latent"],
        "eta_read": cfg_k["eta_read"],
    }

    # Find 1 clear Kinships success where TEM improves over Baseline NSR & 1 genuine failure
    kin_success_trace = None
    kin_failure_trace = None
    for h, r, t in kinships["test"]:
        tr_tem = tem_kin_dual.explain_query(
            h, r, target_t=t, filter_known=known_kin,
            id2ent=kinships["entities"], id2rel=kinships["relations"],
            query_kwargs=qkw_kin,
        )
        rank_tem = tr_tem["target"]["filtered_rank"]
        if kin_success_trace is None and rank_tem <= 1.0 and len(tr_tem["active_LC_rule_traces"]) >= 2:
            # Check baseline rank on the same query
            base_scores = kin_base["model"].query(h, r, **kin_base["qkw"])
            arr = np.zeros(kinships["N"])
            for e, v in base_scores.items():
                arr[e] = v
            for kt in known_kin.get((h, r), ()):
                if kt != t:
                    arr[kt] = -np.inf
            b_rank = 1.0 + int(np.count_nonzero(arr > arr[t] + 1e-12)) + 0.5 * max(0, int(np.count_nonzero(np.abs(arr - arr[t]) <= 1e-12)) - 1)
            if b_rank > 2.0:
                tr_tem["baseline_nsr_rank"] = round(b_rank, 2)
                kin_success_trace = tr_tem
        if kin_failure_trace is None and rank_tem >= 10.0:
            kin_failure_trace = tr_tem
        if kin_success_trace is not None and kin_failure_trace is not None:
            break

    # Cross-graph Inductive Family traces: 1 intact-2hop success, 1 broken-bridge/3-hop success, 1 failure
    te_fam = fam_bench["test_graph"]
    tem_fam_dual: TEMLatentNSR = fam_t2["tem_te_dual"]
    qkw_fam = fam_t2["tem_qkw"]
    known_fam = fam_t2["known_te"]

    fam_intact_trace = None
    for h, r, t in te_fam["queries_intact_2hop"]:
        tr = tem_fam_dual.explain_query(
            h, r, target_t=t, filter_known=known_fam,
            id2ent=te_fam["entities"], id2rel=te_fam["relations"],
            query_kwargs=qkw_fam,
        )
        if tr["target"]["filtered_rank"] <= 1.0 and len(tr["active_LC_rule_traces"]) >= 1:
            fam_intact_trace = tr
            break

    fam_broken_trace = None
    fam_fail_trace = None
    for h, r, t in te_fam["queries_broken_or_3hop"]:
        tr = tem_fam_dual.explain_query(
            h, r, target_t=t, filter_known=known_fam,
            id2ent=te_fam["entities"], id2rel=te_fam["relations"],
            query_kwargs=qkw_fam,
        )
        rk = tr["target"]["filtered_rank"]
        if fam_broken_trace is None and rk <= 3.0 and tr["direct_latent_score_on_focus"] > 0.05:
            fam_broken_trace = tr
        if fam_fail_trace is None and rk >= 12.0:
            fam_fail_trace = tr
        if fam_broken_trace is not None and fam_fail_trace is not None:
            break

    basis_kin = tem_kin_dual.describe_structural_basis(kinships["entities"], kinships["relations"])[:6]
    basis_fam = tem_fam_dual.describe_structural_basis(te_fam["entities"], te_fam["relations"])[:6]
    top_rules_fam = tem_fam_dual.get_learned_rules(te_fam["relations"], tau_c=0.35, tau_s=3)[:10]

    for tag, trace in [
        ("Kinships Success (TEM rescues Baseline miss)", kin_success_trace),
        ("Kinships Failure Audit", kin_failure_trace),
        ("InductiveFamily Intact-2hop Success", fam_intact_trace),
        ("InductiveFamily Broken/3-hop Structural Success", fam_broken_trace),
        ("InductiveFamily Failure Audit", fam_fail_trace),
    ]:
        if trace is None:
            continue
        print(f"\n--- [{tag}] ---")
        print(f"  Query : {trace['query']} | Target: {trace['target']}")
        if "baseline_nsr_rank" in trace:
            print(f"  Original NSR Rank: {trace['baseline_nsr_rank']} -> TEM-NSR Rank: {trace['target']['filtered_rank']}")
        print(f"  Top-3 Preds: {trace['top_predictions'][:3]}")
        print(f"  Head Structural Axes: {trace['head_top_structural_axes']} | Direct Latent on Focus: {trace['direct_latent_score_on_focus']}")
        print(f"  Active W_RR: {trace['active_WRR_relations'][:3]}")
        for rt in trace["active_LC_rule_traces"][:3]:
            print(f"    Rule: {rt['rule']} (conf={rt['confidence']}, sup={rt['support']}) "
                  f"| grounded_mid={rt['grounded_intermediate_entities_to_focus']} "
                  f"| latent_mid={rt['latent_nearest_intermediates'][:2]} "
                  f"| latent_score={rt['latent_rule_score_on_focus']}")

    return {
        "kinships_basis_top6": basis_kin,
        "family_basis_top6": basis_fam,
        "family_top_rules": top_rules_fam,
        "traces": {
            "kinships_success": kin_success_trace,
            "kinships_failure": kin_failure_trace,
            "family_intact_success": fam_intact_trace,
            "family_broken_success": fam_broken_trace,
            "family_failure": fam_fail_trace,
        },
    }


# ======================================================================
# Phase 4: Sparsity Sensitivity Ablation for SDM-NSR
# ======================================================================

def run_phase4_sdm_sparsity_ablation(kinships: Dict[str, Any], kin_base: Dict[str, Any]) -> List[Dict[str, Any]]:
    print("\n=== Phase 4: SDM-NSR Sparsity (s) Sensitivity on Kinships (D=32) ===")
    known = build_filter_known(kinships["train"], kinships["valid"], kinships["test"])
    bm = kin_base["model"]
    rows = []
    for centered in (False, True):
        for s in (1, 2, 4, 8, 16):
            sdm = SDMNSR(
                kinships["N"], kinships["M"],
                D=32, s=s, code_mode="random", centered=centered, eta_read=0.05,
                cfg=bm.cfg,
            ).fit(
                kinships["train"],
                W_RR=bm.W_RR,
                W_comp_agent=bm.W_comp_agent,
                C_support=bm.C_support,
            )
            res = evaluate_filtered_tail(sdm, kinships["test"], known, query_kwargs=kin_base["qkw"])
            diag = sdm.compute_crosstalk_diagnostics()
            rows.append({"centered": centered, "D": 32, "s": s, "test": res, "diagnostics": diag})
            print(
                f"  centered={str(centered):5s} s={s:2d} | MRR={res['MRR']:.4f} H@1={res['Hits@1']:5.2f}% | "
                f"SNR={diag['empirical_SNR']:.2f} collision={diag['code_collision_rate']*100:5.1f}% "
                f"FP={diag['single_hop_FP_rate_at_eta']*100:5.1f}%"
            )
    return rows


def main():
    out_dir = Path("NSR/Results")
    out_dir.mkdir(parents=True, exist_ok=True)

    nations = load_nations()
    kinships = load_kinships()

    print("============================================================")
    print("PHASE 2: Reproducing Original NSR Baseline (Validation-Only)")
    print("============================================================")
    nat_base = tune_and_eval_nsr_baseline(nations)
    kin_base = tune_and_eval_nsr_baseline(kinships)

    print("\n============================================================")
    print("PHASE 3 - TASK 1: In-Graph Compression Tradeoff")
    print("============================================================")
    nat_t1 = run_task1_compression(nations, nat_base)
    kin_t1 = run_task1_compression(kinships, kin_base)

    print("\n============================================================")
    print("PHASE 3 - TASK 2: Cross-Graph Inductive Generalization")
    print("============================================================")
    fam_bench = build_inductive_family_benchmark(seed=42)
    clan_bench = build_inductive_clan_benchmark(seed=42)
    fam_t2 = run_task2_inductive(fam_bench)
    clan_t2 = run_task2_inductive(clan_bench)

    print("\n============================================================")
    print("PHASE 3 - TASK 3: Interpretability & Error Audit")
    print("============================================================")
    t3 = run_task3_interpretability(kinships, kin_base, kin_t1, fam_bench, fam_t2)

    print("\n============================================================")
    print("PHASE 4: SDM Sparsity & Centering Sensitivity Ablation")
    print("============================================================")
    sdm_abl = run_phase4_sdm_sparsity_ablation(kinships, kin_base)

    # Strip non-serializable model objects before saving JSON
    def strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("model", "tem_te_dual", "tem_te_pure", "known_te")}

    payload = {
        "phase2_baseline": {
            "Nations": strip(nat_base),
            "Kinships": strip(kin_base),
        },
        "phase3_task1_compression": {
            "Nations": nat_t1,
            "Kinships": kin_t1,
        },
        "phase3_task2_inductive": {
            "InductiveFamilyTree": strip(fam_t2),
            "InductiveClanWorld": strip(clan_t2),
        },
        "phase3_task3_interpretability": t3,
        "phase4_sdm_ablation": sdm_abl,
    }
    json_path = out_dir / "tem_nsr_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full experimental results to {json_path}")


if __name__ == "__main__":
    main()
