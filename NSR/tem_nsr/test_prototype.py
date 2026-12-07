"""Sanity & mathematical equivalence checks for TEM-NSR prototype."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tem_nsr.data import (
    load_nations,
    load_kinships,
    build_inductive_family_benchmark,
    build_inductive_clan_benchmark,
)
from tem_nsr.tem_latent_nsr import (
    NSRBaseline,
    NSRConfig,
    SDMNSR,
    TEMConfig,
    TEMLatentNSR,
    build_directed_adjacencies,
    _nsr_dyn,
)


def main():
    print("=== 1. Loading Nations & Kinships ===")
    nations = load_nations()
    kinships = load_kinships()
    print(f"Nations : N={nations['N']}, M={nations['M']}, "
          f"train={len(nations['train'])}, valid={len(nations['valid'])}, test={len(nations['test'])}")
    print(f"Kinships: N={kinships['N']}, M={kinships['M']}, "
          f"train={len(kinships['train'])}, valid={len(kinships['valid'])}, test={len(kinships['test'])}")

    print("\n=== 2. Exact Equivalence: NSRBaseline fast ERZ vs NSR_Dynamic._run_erz ===")
    cfg = NSRConfig(T_thresh=0.25, W_RR_sigmoid_k=1.5, C_rule_threshold=0.3, C_min_support=5)
    base = NSRBaseline(nations["N"], nations["M"], cfg)
    base.encode_triples(nations["train"])
    base.learn_WRR_hebbian()

    max_diff = 0.0
    for h, r, _ in nations["valid"][:40]:
        s_dyn = base._query_single(h, r, use_WRR=True)
        s_fast = base._fast_single_hop_scores(h, r, use_WRR=True)
        all_keys = set(s_dyn.keys()) | set(s_fast.keys())
        for k in all_keys:
            max_diff = max(max_diff, abs(s_dyn.get(k, 0.0) - s_fast.get(k, 0.0)))
    print(f"Max abs diff (fast ERZ vs 5-step _run_erz over 40 Nations queries): {max_diff:.2e}")
    assert max_diff < 1e-12, f"ERZ mismatch: {max_diff}"

    print("\n=== 3. Exact Equivalence: Alg. 3 closed-form vs running_mean ERZ C-layer ===")
    sub_triples = [(h, r, t) for h, r, t in nations["train"] if r < 8]
    cfg_rm = NSRConfig(C_hebbian_mode="running_mean", C_min_support=1, C_rule_threshold=0.1)
    ref_dyn = _nsr_dyn.NSRDynamicERZCBase(nations["N"], 8, cfg_rm)
    ref_dyn.encode_triples(sub_triples)
    ref_dyn.learn_C_layer()

    fast_alg3 = NSRBaseline(nations["N"], 8, cfg_rm)
    fast_alg3.encode_triples(sub_triples)
    fast_alg3.learn_C_layer_alg3()
    c_diff = float(np.max(np.abs(ref_dyn.W_comp_agent[:8] - fast_alg3.W_comp_agent[:8])))
    sup_diff = int(np.max(np.abs(ref_dyn.C_support - fast_alg3.C_support)))
    print(f"Max abs diff W_comp_agent (forward r_k): {c_diff:.2e}, C_support diff: {sup_diff}")
    assert c_diff < 1e-6 and sup_diff == 0

    print("\n=== 4. Exact Reduction Check: TEMLatentNSR (B_pure, K=N, hebbian) == A_r ===")
    tem_full = TEMLatentNSR(
        nations["N"], nations["M"],
        tem_cfg=TEMConfig(K_lat=nations["N"], mode="B_pure", transition_mode="hebbian"),
        nsr_cfg=cfg,
    )
    tem_full.fit(nations["train"], shared_baseline=base)
    adjs = build_directed_adjacencies(nations["N"], nations["M"], nations["train"])
    recon_err = 0.0
    for r in range(nations["M"]):
        A_r = adjs[r].toarray()
        A_hat = (tem_full.M_EG @ tem_full.T_GG[r] @ tem_full.M_EG.T).T
        recon_err = max(recon_err, float(np.max(np.abs(A_r - A_hat))))
    print(f"Max |A_r - M_EG T_r M_EG^T| at K=N={nations['N']}: {recon_err:.2e}")
    assert recon_err < 1e-10

    print("\n=== 5. Local Oja/Sanger Subspace Check vs SVD ===")
    tem_svd = TEMLatentNSR(
        nations["N"], nations["M"],
        tem_cfg=TEMConfig(K_lat=6, mode="B_pure", basis_solver="svd"),
        nsr_cfg=cfg,
    ).fit(nations["train"], shared_baseline=base)
    tem_oja = TEMLatentNSR(
        nations["N"], nations["M"],
        tem_cfg=TEMConfig(K_lat=6, mode="B_pure", basis_solver="oja"),
        nsr_cfg=cfg,
    ).fit(nations["train"], shared_baseline=base)
    # Projection matrix distance ||P_svd - P_oja||_F / sqrt(2K)
    P_svd = tem_svd.M_EG @ tem_svd.M_EG.T
    P_oja = tem_oja.M_EG @ tem_oja.M_EG.T
    sub_err = float(np.linalg.norm(P_svd - P_oja) / np.sqrt(2 * 6))
    print(f"Normalized subspace distance (Oja vs SVD, K=6 on Nations): {sub_err:.4f}")

    print("\n=== 6. Synthetic Cross-Graph Benchmarks Check ===")
    fam = build_inductive_family_benchmark()
    clan = build_inductive_clan_benchmark()
    for b in (fam, clan):
        tr, va, te = b["train_graph"], b["valid_graph"], b["test_graph"]
        print(
            f"{b['name']:20s}: M={b['M']:2d} | "
            f"Train(N={tr['N']}, E={len(tr['support'])}) | "
            f"Valid(N={va['N']}, sup={len(va['support'])}, q2={len(va['queries_intact_2hop'])}, q3={len(va['queries_broken_or_3hop'])}) | "
            f"Test(N={te['N']}, sup={len(te['support'])}, q2={len(te['queries_intact_2hop'])}, q3={len(te['queries_broken_or_3hop'])})"
        )

    print("\nALL PROTOTYPE CHECKS PASSED!")


if __name__ == "__main__":
    main()
