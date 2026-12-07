"""Round-2 inductive hypothesis verification (H1+H2) and result visualization."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tem_nsr.data import (
    build_inductive_clan_benchmark,
    build_inductive_family_benchmark,
)
from tem_nsr.eval_utils import build_filter_known, evaluate_filtered_tail
from tem_nsr.tem_latent_nsr import NSRBaseline, NSRConfig, TEMConfig, TEMLatentNSR


def eval_round2_on_bench(bench: Dict[str, Any], prev_info: Dict[str, Any]) -> Dict[str, Any]:
    name = bench["name"]
    tr, va, te = bench["train_graph"], bench["valid_graph"], bench["test_graph"]
    M = bench["M"]
    known_va = build_filter_known(va["all_triples"])
    known_te = build_filter_known(te["all_triples"])

    nsr_cfg = NSRConfig(W_RR_sigmoid_k=2.0, T_thresh=0.3, C_rule_threshold=0.2, C_min_support=3)
    nsr_tr = NSRBaseline(tr["N"], M, nsr_cfg)
    nsr_tr.encode_triples(tr["support"])
    nsr_tr.learn_WRR_hebbian()
    nsr_tr.learn_C_layer_alg3()
    nsr_qkw = prev_info["best_nsr_qkw"]
    base_tem_cfg = prev_info["best_tem_cfg"]

    tem_tr = TEMLatentNSR(
        tr["N"], M,
        tem_cfg=TEMConfig(
            K_lat=base_tem_cfg["K_lat"],
            mode="C_inductive",
            transition_mode="whitened",
            ridge_lambda=base_tem_cfg["ridge_lambda"],
            use_episodic=False,
            pi_steps=base_tem_cfg["pi_steps"],
            pi_gamma=base_tem_cfg["pi_gamma"],
            gamma_comp_latent=base_tem_cfg["gamma_comp_latent"],
        ),
        nsr_cfg=nsr_cfg,
    ).fit(tr["support"], shared_baseline=nsr_tr)

    print(f"\n=== Round-2 Refinement Verification [{name}] ===")
    variants = [
        ("R1: C-Pure (baseline)", dict(use_episodic=False, masked_support_proj=False, context_gate_hops=0)),
        ("R2-H1: C-Pure + MaskedSupport", dict(use_episodic=False, masked_support_proj=True, context_gate_hops=0)),
        ("R2-H2: C-Pure + ContextGate(3h)", dict(use_episodic=False, masked_support_proj=False, context_gate_hops=3)),
        ("R2-H1+H2: C-Pure + Mask + Ctx(3h)", dict(use_episodic=False, masked_support_proj=True, context_gate_hops=3)),
        ("R2-H1+H2: C-Dual + Mask + Ctx(3h)", dict(use_episodic=True, masked_support_proj=True, context_gate_hops=3)),
        ("R2-H1+H2: C-Dual (no L_C ablation)", dict(use_episodic=True, masked_support_proj=True, context_gate_hops=3)),
    ]

    results: Dict[str, Any] = {}
    saved_dual_te = None
    saved_dual_qkw = None

    for label, bind_kw in variants:
        no_c = "no L_C" in label
        t0 = time.perf_counter()
        # Tune beta_struct on valid_graph if dual
        if bind_kw["use_episodic"] and not no_c:
            va_m = tem_tr.fast_bind_new_graph(va["N"], va["support"], **bind_kw)
            best_b, best_vmrr = 0.5, -1.0
            for beta in (0.1, 0.3, 0.7, 1.5, 3.0):
                rv = evaluate_filtered_tail(
                    va_m, va["queries_all"], known_va,
                    query_kwargs={**nsr_qkw, "beta_struct": beta, "gamma_comp_latent": base_tem_cfg["gamma_comp_latent"]},
                )
                if rv["MRR"] > best_vmrr:
                    best_vmrr = rv["MRR"]
                    best_b = beta
            qkw = {**nsr_qkw, "beta_struct": best_b, "gamma_comp_latent": base_tem_cfg["gamma_comp_latent"]}
        elif no_c:
            qkw = {**saved_dual_qkw, "use_C_layer": False}
        else:
            qkw = {**nsr_qkw, "gamma_comp_latent": base_tem_cfg["gamma_comp_latent"]}

        te_m = tem_tr.fast_bind_new_graph(te["N"], te["support"], **bind_kw)
        bind_sec = time.perf_counter() - t0
        if label == "R2-H1+H2: C-Dual + Mask + Ctx(3h)":
            saved_dual_te = te_m
            saved_dual_qkw = qkw

        r_intact = evaluate_filtered_tail(te_m, te["queries_intact_2hop"], known_te, query_kwargs=qkw)
        r_broken = evaluate_filtered_tail(te_m, te["queries_broken_or_3hop"], known_te, query_kwargs=qkw)
        r_all = evaluate_filtered_tail(te_m, te["queries_all"], known_te, query_kwargs=qkw)
        results[label] = {
            "intact_2hop": r_intact,
            "broken_or_3hop": r_broken,
            "all": r_all,
            "bind_sec": bind_sec,
            "beta_struct": qkw.get("beta_struct"),
        }
        print(
            f"  {label:36s} | "
            f"Intact-2hop MRR={r_intact['MRR']:.4f} (H@1={r_intact['Hits@1']:5.1f}%) | "
            f"Broken/3hop MRR={r_broken['MRR']:.4f} (H@1={r_broken['Hits@1']:5.1f}%) | "
            f"ALL MRR={r_all['MRR']:.4f} | bind={bind_sec*1000:.1f}ms"
        )

    # Re-audit the exact Round-1 failure query on InductiveFamilyTree!
    audit_trace = None
    if name == "InductiveFamilyTree" and saved_dual_te is not None:
        # Query (F0_G0_M, grandfather_of, F0_G2_B1_C0_M) -> entity ids 0, 9, target 9
        target_q = None
        for h, r, t in te["queries_broken_or_3hop"]:
            if te["entities"][h] == "F0_G0_M" and te["relations"][r] == "grandfather_of" and te["entities"][t] == "F0_G2_B1_C0_M":
                target_q = (h, r, t)
                break
        if target_q is not None:
            h, r, t = target_q
            audit_trace = saved_dual_te.explain_query(
                h, r, target_t=t, filter_known=known_te,
                id2ent=te["entities"], id2rel=te["relations"],
                query_kwargs=saved_dual_qkw,
            )
            print("\n  [Round-2 Re-Audit of Round-1 Failure Query]")
            print(f"    Query : {audit_trace['query']} | Target: {audit_trace['target']} (Round-1 rank was 33.0!)")
            print(f"    Top-3 Preds: {audit_trace['top_predictions'][:3]}")
            for rt in audit_trace["active_LC_rule_traces"][:2]:
                print(f"    Rule: {rt['rule']} (conf={rt['confidence']}) | latent_score={rt['latent_rule_score_on_focus']}")

    return {"results": results, "re_audit_trace": audit_trace}


def generate_plots(payload: Dict[str, Any], out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Plot] Skipping matplotlib plots: {exc}")
        return

    # 1. Compression Tradeoff Curves (Nations & Kinships)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    for ax, ds_name in zip(axes, ("Nations", "Kinships")):
        t1 = payload["phase3_task1_compression"][ds_name]
        base_mrr = payload["phase2_baseline"][ds_name]["test_with_C"]["MRR"]
        base_noc = payload["phase2_baseline"][ds_name]["test_no_C"]["MRR"]

        bp_x = [d["K_over_N"] * 100 for d in t1["b_pure_curve"]]
        bp_y = [d["test"]["MRR"] for d in t1["b_pure_curve"]]
        bd_x = [d["K_over_N"] * 100 for d in t1["b_dual_curve"]]
        bd_y = [d["test"]["MRR"] for d in t1["b_dual_curve"]]
        sdm_r = [d for d in t1["sdm_curve"] if d["code_mode"] == "random"]
        sdm_x = [d["D_over_N"] * 100 for d in sdm_r]
        sdm_y = [d["test"]["MRR"] for d in sdm_r]

        ax.axhline(base_mrr, color="#333333", linestyle="--", linewidth=1.6, label=f"Original NSR (100% L_Z): {base_mrr:.3f}")
        ax.axhline(base_noc, color="#999999", linestyle=":", linewidth=1.3, label=f"Original NSR (no L_C): {base_noc:.3f}")
        ax.plot(bp_x, bp_y, "o-", color="#1f77b4", linewidth=2.2, markersize=6, label="TEM-NSR B-Pure (strict K/N)")
        ax.plot(bd_x, bd_y, "s-", color="#2ca02c", linewidth=2.2, markersize=6, label="TEM-NSR B-Dual (L_G + epi)")
        ax.plot(sdm_x, sdm_y, "^--", color="#d62728", linewidth=1.8, markersize=6, label="Scheme A: SDM-NSR (random)")

        ax.set_title(f"{ds_name} (N={t1['N']}, M={t1['M']})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Latent Basis Compression Ratio K/N or D/N (%)", fontsize=10)
        ax.set_ylabel("Filtered-Tail MRR", fontsize=10)
        ax.set_ylim(0.0, 0.92)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle("Task 1: Shared Structural Latent Basis Compression vs. Filtered MRR", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = out_dir / "tem_nsr_compression_curves.png"
    fig.savefig(p1)
    plt.close(fig)
    print(f"Saved {p1}")

    # 2. Cross-Graph Inductive Generalization Bar Chart (Round-1 vs Round-2)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=150)
    for ax, bname in zip(axes, ("InductiveFamilyTree", "InductiveClanWorld")):
        r1 = payload["phase3_task2_inductive"][bname]["results"]
        r2 = payload["round2_inductive"][bname]["results"]
        labels = [
            "PureRule\n(L_C)",
            "Orig NSR\n(W_RR+L_C)",
            "Inductive\nR-GCN",
            "TEM C-Pure\n(R1)",
            "TEM C-Pure\n(R2 H1+H2)",
            "TEM C-Dual\n(R2 H1+H2)",
        ]
        mrr_intact = [
            r1["PureRule (L_C only)"]["intact_2hop"]["MRR"],
            r1["Original NSR (W_RR+L_C)"]["intact_2hop"]["MRR"],
            r1["Inductive R-GCN (backprop ref)"]["intact_2hop"]["MRR"],
            r2["R1: C-Pure (baseline)"]["intact_2hop"]["MRR"],
            r2["R2-H1+H2: C-Pure + Mask + Ctx(3h)"]["intact_2hop"]["MRR"],
            r2["R2-H1+H2: C-Dual + Mask + Ctx(3h)"]["intact_2hop"]["MRR"],
        ]
        mrr_broken = [
            r1["PureRule (L_C only)"]["broken_or_3hop"]["MRR"],
            r1["Original NSR (W_RR+L_C)"]["broken_or_3hop"]["MRR"],
            r1["Inductive R-GCN (backprop ref)"]["broken_or_3hop"]["MRR"],
            r2["R1: C-Pure (baseline)"]["broken_or_3hop"]["MRR"],
            r2["R2-H1+H2: C-Pure + Mask + Ctx(3h)"]["broken_or_3hop"]["MRR"],
            r2["R2-H1+H2: C-Dual + Mask + Ctx(3h)"]["broken_or_3hop"]["MRR"],
        ]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, mrr_intact, w, label="Intact 2-hop Queries", color="#4c78a8")
        b2 = ax.bar(x + w / 2, mrr_broken, w, label="Broken-Bridge / 3-hop / Role Queries", color="#f58518")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_title(bname, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Filtered-Tail MRR (Unseen Entities G_test)", fontsize=9.5)
        ax.set_ylim(0.0, 1.12 if bname == "InductiveFamilyTree" else 0.55)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Task 2: Cross-Graph Zero-Shot/Inductive Generalization (G_train -> Disjoint G_test)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p2 = out_dir / "tem_nsr_inductive_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    print(f"Saved {p2}")


def main():
    out_dir = Path("NSR/Results")
    json_path = out_dir / "tem_nsr_results.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    fam = build_inductive_family_benchmark(seed=42)
    clan = build_inductive_clan_benchmark(seed=42)

    r2_fam = eval_round2_on_bench(fam, payload["phase3_task2_inductive"]["InductiveFamilyTree"])
    r2_clan = eval_round2_on_bench(clan, payload["phase3_task2_inductive"]["InductiveClanWorld"])

    payload["round2_inductive"] = {
        "InductiveFamilyTree": r2_fam,
        "InductiveClanWorld": r2_clan,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_plots(payload, out_dir)


if __name__ == "__main__":
    main()
