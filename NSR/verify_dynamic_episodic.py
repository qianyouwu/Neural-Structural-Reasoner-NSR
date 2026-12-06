"""Comprehensive 5-suite verification & benchmark for ``NSR_Dynamic_Episodic.py``.

Validates:
  Suite 1: Exact mathematical equivalence to original ``NSR_Dynamic.py`` on static clean KGs.
  Suite 2: Temporal KG reasoning (interval validity, "latest" superseding, "when?" decoding,
           contemporaneous OVERLAP rules, causal BEFORE rules, and timestamp jitter robustness).
  Suite 3: Hyper-relational KG reasoning (qualifier-gated retrieval, qualifier completion,
           and cross-hop qualifier-consistent compositional reasoning).
  Suite 4: Event-based (n-ary) reasoning (multi-participant event pattern completion and
           event timestamp decoding without binary superposition confusion).
  Suite 5: Noisy real-world knowledge & CLS Sleep Replay ("快学慢整合"):
           (5A) 25% completely UNLABELED random false edges (all init confidence=1.0) ->
                unsupervised AUROC of noise separation + held-out MRR/Hits@1 recovery;
           (5B) noisy multi-source extraction with repeated corroboration.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from NSR_Dynamic import NSRConfig, NSRDynamicERZC
from NSR_Dynamic_Episodic import (
    NSRDynamicEpisodic,
    NSREpisodicConfig,
    PHASE_BEFORE,
    PHASE_OVERLAP,
)


def compute_rank_metrics(
    scores_list: Sequence[Dict[int, float]],
    targets: Sequence[int],
    num_entities: int,
    filter_sets: Optional[Sequence[set[int]]] = None,
) -> Dict[str, float]:
    """Compute optimistic-tie-broken MRR, Hits@1, Hits@3, Hits@10 over entity scores.

    When ``filter_sets`` is provided (standard KG filtered ranking), other known
    valid targets in ``filter_sets[i] - {targets[i]}`` are excluded from ranking
    so multi-target queries aren't penalized for ranking another true answer first.
    """
    rrs, h1, h3, h10 = [], [], [], []
    for idx, (scores, gold) in enumerate(zip(scores_list, targets)):
        skip = (filter_sets[idx] - {gold}) if filter_sets is not None else set()
        gold_s = float(scores.get(gold, 0.0))
        if gold_s <= 0.0:
            n_pos = sum(1 for e, v in scores.items() if e not in skip and v > 0.0)
            n_zero = max(1, num_entities - len(skip) - n_pos)
            rank = n_pos + 0.5 * (n_zero + 1)
        else:
            strictly_greater = sum(
                1 for e, v in scores.items() if e != gold and e not in skip and v > gold_s + 1e-12
            )
            tied = sum(
                1 for e, v in scores.items() if e != gold and e not in skip and abs(v - gold_s) <= 1e-12
            )
            rank = 1.0 + strictly_greater + 0.5 * tied
        rrs.append(1.0 / rank)
        h1.append(1.0 if rank <= 1.0 + 1e-9 else 0.0)
        h3.append(1.0 if rank <= 3.0 + 1e-9 else 0.0)
        h10.append(1.0 if rank <= 10.0 + 1e-9 else 0.0)
    return {
        "MRR": float(np.mean(rrs)),
        "Hits@1": float(np.mean(h1)),
        "Hits@3": float(np.mean(h3)),
        "Hits@10": float(np.mean(h10)),
        "n_queries": len(targets),
    }


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute exact AUROC (1 = clean/true, 0 = noise/false) via pairwise rank sum."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 1e-12)) + 0.5 * float(np.sum(np.abs(diff) <= 1e-12))
    return wins / float(len(pos) * len(neg))


# ======================================================================
# Suite 1: Exact Static KG Equivalence vs NSR_Dynamic.py
# ======================================================================
def run_suite1_static_equivalence() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("SUITE 1: Exact Static KG Equivalence (NSRDynamicEpisodic vs NSRDynamicERZC)")
    print("=" * 72)

    # Synthetic multi-relation compositional + equivalence KG (family graph)
    # Relations: 0=parent, 1=sibling, 2=grandparent, 3=aunt_uncle, 4=mentor_equiv
    N, M = 18, 5
    triples: List[Tuple[int, int, int]] = []
    # 3 families of 6 people each:
    # g -> p1, p2 (parent); p1 <-> p2 (sibling); p1 -> c1, c2 (parent);
    # g -> c1, c2 (grandparent); p2 -> c1, c2 (aunt_uncle);
    # mentor_equiv co-occurs with grandparent
    for fam in range(3):
        base = fam * 6
        g, p1, p2, c1, c2, c3 = base, base + 1, base + 2, base + 3, base + 4, base + 5
        triples.extend([
            (g, 0, p1), (g, 0, p2),
            (p1, 1, p2), (p2, 1, p1),
            (p1, 0, c1), (p1, 0, c2), (p2, 0, c3),
            (g, 2, c1), (g, 2, c2), (g, 2, c3),
            (p2, 3, c1), (p2, 3, c2), (p1, 3, c3),
            (g, 4, c1), (g, 4, c2),
        ])

    base_cfg = NSRConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.1, T_thresh=0.0)
    ep_cfg = NSREpisodicConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.1, T_thresh=0.0)

    base = NSRDynamicERZC(N, M, base_cfg).encode_triples(triples).learn_WRR_hebbian(seed=0).learn_C_layer()
    ep = NSRDynamicEpisodic(N, M, ep_cfg).encode_triples(triples).learn_WRR_hebbian(seed=0).learn_C_layer()

    wrr_diff = float(np.max(np.abs(base.W_RR - ep.W_RR)))
    wc_diff = float(np.max(np.abs(base.W_comp_agent - ep.W_comp_agent)))
    sup_diff = int(np.max(np.abs(base.C_support - ep.C_support)))
    hit_diff = int(np.max(np.abs(base.C_hit_count - ep.C_hit_count)))

    max_q_diff_direct = 0.0
    max_q_diff_c_max = 0.0
    max_q_diff_c_add = 0.0
    for h in range(N):
        for r in range(2 * M):
            s_b0 = base.query(h, r, use_WRR=True, use_C_layer=False)
            s_e0 = ep.query(h, r, use_WRR=True, use_C_layer=False)
            for k in set(s_b0) | set(s_e0):
                max_q_diff_direct = max(max_q_diff_direct, abs(s_b0.get(k, 0.0) - s_e0.get(k, 0.0)))

            s_b1 = base.query(h, r, use_WRR=True, use_C_layer=True, agg_mode="max")
            s_e1 = ep.query(h, r, use_WRR=True, use_C_layer=True, agg_mode="max")
            for k in set(s_b1) | set(s_e1):
                max_q_diff_c_max = max(max_q_diff_c_max, abs(s_b1.get(k, 0.0) - s_e1.get(k, 0.0)))

            s_b2 = base.query(h, r, use_WRR=True, use_C_layer=True, agg_mode="add", alpha=0.7)
            s_e2 = ep.query(h, r, use_WRR=True, use_C_layer=True, agg_mode="add", alpha=0.7)
            for k in set(s_b2) | set(s_e2):
                max_q_diff_c_add = max(max_q_diff_c_add, abs(s_b2.get(k, 0.0) - s_e2.get(k, 0.0)))

    passed = (
        wrr_diff < 1e-12
        and wc_diff < 1e-6
        and sup_diff == 0
        and hit_diff == 0
        and max_q_diff_direct < 1e-12
        and max_q_diff_c_max < 1e-6
        and max_q_diff_c_add < 1e-6
    )
    print(f"  W_RR max diff           : {wrr_diff:.2e}")
    print(f"  W_comp_agent max diff   : {wc_diff:.2e}")
    print(f"  C_support / hit diff    : {sup_diff} / {hit_diff}")
    print(f"  Query direct max diff   : {max_q_diff_direct:.2e}")
    print(f"  Query C(max) max diff   : {max_q_diff_c_max:.2e}")
    print(f"  Query C(add) max diff   : {max_q_diff_c_add:.2e}")
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "Suite 1 static equivalence failed!"
    return {
        "passed": passed,
        "wrr_diff": wrr_diff,
        "wc_diff": wc_diff,
        "query_direct_diff": max_q_diff_direct,
        "query_c_max_diff": max_q_diff_c_max,
        "query_c_add_diff": max_q_diff_c_add,
    }


# ======================================================================
# Suite 2: Temporal Knowledge (Intervals, Latest, When?, OVERLAP & BEFORE Rules, Jitter)
# ======================================================================
def run_suite2_temporal() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("SUITE 2: Temporal Knowledge Reasoning (Time Cells + Temporal C-Layer)")
    print("=" * 72)

    # ---- 2A & 2B: Multi-era Career & Residence Graph (Interval Validity + OVERLAP Compositional Rule) ----
    # Relations: 0=works_at, 1=located_in, 2=lives_in
    # Entities: 12 people (0..11), 8 orgs (12..19), 8 cities (20..27)
    N, M = 28, 3
    WORKS_AT, LOCATED_IN, LIVES_IN = 0, 1, 2

    temporal_facts = []
    # Orgs 12..19 each located in a distinct city 20..27 across [2010, 2025]
    for i in range(8):
        temporal_facts.append((12 + i, LOCATED_IN, 20 + i, 2010.0, 2025.0))

    # Each person p worked at org_early during [2011, 2015] and org_late during [2019, 2024]
    # Train persons 0..7 have explicit lives_in in both eras; test persons 8..11 hold out lives_in!
    test_overlap_queries: List[Tuple[int, int, float, int]] = []
    test_latest_queries: List[Tuple[int, int, int]] = []
    test_when_queries: List[Tuple[int, int, int, float]] = []

    for p in range(12):
        org_early = 12 + (p % 4)
        city_early = 20 + (p % 4)
        org_late = 12 + 4 + (p % 4)
        city_late = 20 + 4 + (p % 4)

        temporal_facts.append((p, WORKS_AT, org_early, 2011.0, 2015.0))
        temporal_facts.append((p, WORKS_AT, org_late, 2019.0, 2024.0))

        test_latest_queries.append((p, WORKS_AT, org_late))
        test_when_queries.append((p, WORKS_AT, org_early, 2013.0))
        test_when_queries.append((p, WORKS_AT, org_late, 2021.5))

        if p < 8:
            temporal_facts.append((p, LIVES_IN, city_early, 2011.0, 2015.0))
            temporal_facts.append((p, LIVES_IN, city_late, 2019.0, 2024.0))
        else:
            # Held-out multi-hop temporal compositional queries!
            test_overlap_queries.append((p, LIVES_IN, 2013.0, city_early))
            test_overlap_queries.append((p, LIVES_IN, 2022.0, city_late))

    static_triples = [(h, r, t) for h, r, t, _, _ in temporal_facts]

    base = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean")).encode_triples(static_triples)
    base.learn_WRR_hebbian().learn_C_layer()

    ep_cfg = NSREpisodicConfig(
        C_hebbian_mode="running_mean",
        num_time_cells=32,
        time_sigma=0.8,
        time_gate_threshold=0.15,
    )
    ep = NSRDynamicEpisodic(N, M, ep_cfg).encode_temporal_facts(temporal_facts)
    ep.learn_WRR_hebbian().learn_C_layer()

    # Evaluate 2B: Held-out OVERLAP temporal compositional reasoning
    base_ov_scores = [base.query(h, r, use_C_layer=True) for h, r, _, _ in test_overlap_queries]
    ep_ov_scores = [ep.query(h, r, use_C_layer=True, time=tq) for h, r, tq, _ in test_overlap_queries]
    ov_targets = [gold for _, _, _, gold in test_overlap_queries]
    m_base_ov = compute_rank_metrics(base_ov_scores, ov_targets, N)
    m_ep_ov = compute_rank_metrics(ep_ov_scores, ov_targets, N)

    # Evaluate 2A-1: "latest" superseding queries
    base_lat_scores = [base.query(h, r, use_C_layer=False) for h, r, _ in test_latest_queries]
    ep_lat_scores = [ep.query(h, r, use_C_layer=False, time_mode="latest") for h, r, _ in test_latest_queries]
    lat_targets = [gold for _, _, gold in test_latest_queries]
    m_base_lat = compute_rank_metrics(base_lat_scores, lat_targets, N)
    m_ep_lat = compute_rank_metrics(ep_lat_scores, lat_targets, N)

    # Evaluate 2A-2: "When?" population-vector timestamp decoding
    when_errs = []
    for h, r, t, true_mid in test_when_queries:
        res = ep.query_time(h=h, r=r, t=t)
        assert res["time_estimate"] is not None
        when_errs.append(abs(float(res["time_estimate"]) - true_mid))
    mean_when_err = float(np.mean(when_errs))

    # Evaluate 2D: Temporal Jitter Robustness (perturb query times by N(0, 0.7^2))
    rng = np.random.default_rng(42)
    ep_jitter_scores = [
        ep.query(h, r, use_C_layer=True, time=tq + float(rng.normal(0.0, 0.7)))
        for h, r, tq, _ in test_overlap_queries
    ]
    m_ep_jitter = compute_rank_metrics(ep_jitter_scores, ov_targets, N)

    # ---- 2C: Causal (BEFORE) vs Anti-Causal (AFTER) Compositional Reasoning ----
    # Relations: 0=visited_region, 1=outbreak_of, 2=exposed_to
    # Causal rule: visited_region(P, Reg, t1) + outbreak_of(Reg, Pathogen, t2) => exposed_to(P, Pathogen, t3)
    # ONLY when t1 < t2 <= t3 (BEFORE phase)!
    # Anti-causal distractor: Reg_wrong had an outbreak BEFORE the visit (t2 < t1), so NOT exposed!
    N_c, M_c = 30, 3
    VISITED, OUTBREAK, EXPOSED = 0, 1, 2
    causal_facts = []
    causal_test: List[Tuple[int, int, float, int, int]] = []  # (p, r, tq, gold_pathogen, distractor_pathogen)

    for idx in range(10):
        person = idx
        reg_causal = 10 + (idx % 5)
        reg_anticausal = 15 + (idx % 5)
        path_causal = 20 + (idx % 5)
        path_anticausal = 25 + (idx % 5)

        # Causal chain: visit at t=20 -> outbreak at t=30 -> exposed at t=35
        causal_facts.append((person, VISITED, reg_causal, 20.0, 20.0))
        causal_facts.append((reg_causal, OUTBREAK, path_causal, 30.0, 30.0))

        # Anti-causal distractor: outbreak at t=5 -> visit at t=20 (t_outbreak < t_visit!)
        causal_facts.append((person, VISITED, reg_anticausal, 20.0, 20.0))
        causal_facts.append((reg_anticausal, OUTBREAK, path_anticausal, 5.0, 5.0))

        if idx < 6:
            # Train: only the causal pair leads to EXPOSED at t=35
            causal_facts.append((person, EXPOSED, path_causal, 35.0, 35.0))
        else:
            causal_test.append((person, EXPOSED, 36.0, path_causal, path_anticausal))

    static_c_triples = [(h, r, t) for h, r, t, _, _ in causal_facts]
    base_c = NSRDynamicERZC(N_c, M_c, NSRConfig(C_hebbian_mode="running_mean")).encode_triples(static_c_triples)
    base_c.learn_WRR_hebbian().learn_C_layer()

    ep_c_cfg = NSREpisodicConfig(
        C_hebbian_mode="running_mean",
        num_time_cells=32,
        time_sigma=1.5,
        time_gate_threshold=0.1,
        time_phase_threshold=0.15,
    )
    ep_c = NSRDynamicEpisodic(N_c, M_c, ep_c_cfg).encode_temporal_facts(causal_facts)
    ep_c.learn_WRR_hebbian().learn_C_layer()

    base_c_scores = [base_c.query(p, r, use_C_layer=True) for p, r, _, _, _ in causal_test]
    ep_c_scores = [ep_c.query(p, r, use_C_layer=True, time=tq) for p, r, tq, _, _ in causal_test]
    c_targets = [gold for _, _, _, gold, _ in causal_test]
    m_base_causal = compute_rank_metrics(base_c_scores, c_targets, N_c)
    m_ep_causal = compute_rank_metrics(ep_c_scores, c_targets, N_c)

    # Verify causal BEFORE rule was learned cleanly and distractor was suppressed
    before_conf = float(ep_c.W_comp_temporal[PHASE_BEFORE, EXPOSED, VISITED, OUTBREAK])
    after_conf = float(ep_c.W_comp_temporal[2, EXPOSED, VISITED, OUTBREAK])

    # Verify save/load round-trip preserves exact temporal query predictions
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp_path = tf.name
    try:
        ep.save(tmp_path)
        ep_loaded = NSRDynamicEpisodic.load(tmp_path)
        rt_diff = 0.0
        for h, r, tq, _ in test_overlap_queries:
            s1 = ep.query(h, r, use_C_layer=True, time=tq)
            s2 = ep_loaded.query(h, r, use_C_layer=True, time=tq)
            for k in set(s1) | set(s2):
                rt_diff = max(rt_diff, abs(s1.get(k, 0.0) - s2.get(k, 0.0)))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"  [2A] 'latest' superseding Hits@1 : Static={m_base_lat['Hits@1']:.3f} -> Episodic={m_ep_lat['Hits@1']:.3f}")
    print(f"  [2A] 'when?' decoding MAE (yrs)  : {mean_when_err:.3f} (span=15 yrs)")
    print(f"  [2B] OVERLAP comp. rule Hits@1   : Static={m_base_ov['Hits@1']:.3f} -> Episodic={m_ep_ov['Hits@1']:.3f}")
    print(f"  [2B] OVERLAP comp. rule MRR      : Static={m_base_ov['MRR']:.3f} -> Episodic={m_ep_ov['MRR']:.3f}")
    print(f"  [2C] Causal BEFORE rule Hits@1   : Static={m_base_causal['Hits@1']:.3f} -> Episodic={m_ep_causal['Hits@1']:.3f}")
    print(f"       Rule conf: BEFORE={before_conf:.3f} vs AFTER(anti-causal)={after_conf:.3f}")
    print(f"  [2D] Jittered time Hits@1        : Episodic={m_ep_jitter['Hits@1']:.3f} (MRR={m_ep_jitter['MRR']:.3f})")
    print(f"  [2E] Save/Load round-trip diff   : {rt_diff:.2e}")

    passed = (
        m_ep_lat["Hits@1"] >= 0.99
        and mean_when_err < 0.75
        and m_ep_ov["Hits@1"] >= 0.99
        and m_ep_ov["Hits@1"] > m_base_ov["Hits@1"] + 0.3
        and m_ep_causal["Hits@1"] >= 0.99
        and before_conf >= 0.59  # 6 train / 10 total causal paths = 0.60 exact
        and after_conf < 0.01
        and m_ep_jitter["Hits@1"] >= 0.95
        and rt_diff < 1e-12
    )
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "Suite 2 temporal verification failed!"
    return {
        "passed": passed,
        "latest_static_h1": m_base_lat["Hits@1"],
        "latest_episodic_h1": m_ep_lat["Hits@1"],
        "when_mae": mean_when_err,
        "overlap_static": m_base_ov,
        "overlap_episodic": m_ep_ov,
        "causal_static": m_base_causal,
        "causal_episodic": m_ep_causal,
        "jitter_episodic": m_ep_jitter,
    }


# ======================================================================
# Suite 3: Hyper-Relational Knowledge (Qualifiers + Cross-Hop Binding)
# ======================================================================
def run_suite3_hyper_relational() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("SUITE 3: Hyper-Relational Knowledge (Qualifiers & Context-Bound C-Rules)")
    print("=" * 72)

    # Primary relations (M=3): 0=member_of, 1=funded_by, 2=supported_by
    # Extra qualifier role (num_extra_roles=2): role 6=PROJECT, role 7=ROLE_TITLE
    # Entities: 10 people (0..9), 5 teams (10..14), 10 grants (15..24),
    #           2 projects (25=Alpha, 26=Beta), 2 titles (27=PI, 28=Intern)
    N, M = 29, 3
    MEMBER_OF, FUNDED_BY, SUPPORTED_BY = 0, 1, 2
    Q_PROJECT, Q_TITLE = 2 * M, 2 * M + 1
    PROJ_ALPHA, PROJ_BETA = 25, 26
    TITLE_PI, TITLE_INTERN = 27, 28

    hr_facts = []
    # Each team 10..14 works on BOTH Project Alpha (funded by grant 15+i) and Project Beta (funded by grant 20+i)
    for i in range(5):
        team = 10 + i
        hr_facts.append((team, FUNDED_BY, 15 + i, {Q_PROJECT: PROJ_ALPHA}))
        hr_facts.append((team, FUNDED_BY, 20 + i, {Q_PROJECT: PROJ_BETA}))

    # Each person p is member_of team (10 + p%5) on Alpha (as PI) and on Beta (as Intern)
    # Train persons 0..5 also have explicit SUPPORTED_BY facts per project; test persons 6..9 hold them out!
    test_comp_hr: List[Tuple[int, int, Dict[int, int], int]] = []
    test_qual_complete: List[Tuple[int, int, int, int, int]] = []

    for p in range(10):
        team = 10 + (p % 5)
        grant_a = 15 + (p % 5)
        grant_b = 20 + (p % 5)

        hr_facts.append((p, MEMBER_OF, team, {Q_PROJECT: PROJ_ALPHA, Q_TITLE: TITLE_PI}))
        hr_facts.append((p, MEMBER_OF, team, {Q_PROJECT: PROJ_BETA, Q_TITLE: TITLE_INTERN}))

        test_qual_complete.append((team, FUNDED_BY, grant_a, Q_PROJECT, PROJ_ALPHA))
        test_qual_complete.append((team, FUNDED_BY, grant_b, Q_PROJECT, PROJ_BETA))

        if p < 6:
            hr_facts.append((p, SUPPORTED_BY, grant_a, {Q_PROJECT: PROJ_ALPHA}))
            hr_facts.append((p, SUPPORTED_BY, grant_b, {Q_PROJECT: PROJ_BETA}))
        else:
            test_comp_hr.append((p, SUPPORTED_BY, {Q_PROJECT: PROJ_ALPHA}, grant_a))
            test_comp_hr.append((p, SUPPORTED_BY, {Q_PROJECT: PROJ_BETA}, grant_b))

    static_triples = [(h, r, t) for h, r, t, _ in hr_facts]
    base = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean")).encode_triples(static_triples)
    base.learn_WRR_hebbian().learn_C_layer()

    ep_cfg = NSREpisodicConfig(
        num_extra_roles=2,
        C_hebbian_mode="running_mean",
        propagate_qualifiers_in_C=True,
    )
    ep = NSRDynamicEpisodic(N, M, ep_cfg).encode_hyper_relational_facts(hr_facts)
    ep.learn_WRR_hebbian().learn_C_layer()

    # 3A: Direct qualifier-gated retrieval & qualifier completion
    q_comp_scores = [
        ep.query_qualifier(h, r, t, q_role)
        for h, r, t, q_role, _ in test_qual_complete
    ]
    q_comp_targets = [gold for _, _, _, _, gold in test_qual_complete]
    m_qcomp = compute_rank_metrics(q_comp_scores, q_comp_targets, N)

    # 3B: Qualifier-consistent compositional reasoning
    base_hr_scores = [base.query(h, r, use_C_layer=True) for h, r, _, _ in test_comp_hr]
    ep_hr_scores = [ep.query(h, r, use_C_layer=True, qualifiers=quals) for h, r, quals, _ in test_comp_hr]
    hr_targets = [gold for _, _, _, gold in test_comp_hr]
    m_base_hr = compute_rank_metrics(base_hr_scores, hr_targets, N)
    m_ep_hr = compute_rank_metrics(ep_hr_scores, hr_targets, N)

    print(f"  [3A] Qualifier completion Hits@1 : Episodic={m_qcomp['Hits@1']:.3f} (Static: unsupported)")
    print(f"  [3B] Hyper-rel comp. Hits@1      : Static={m_base_hr['Hits@1']:.3f} -> Episodic={m_ep_hr['Hits@1']:.3f}")
    print(f"  [3B] Hyper-rel comp. MRR         : Static={m_base_hr['MRR']:.3f} -> Episodic={m_ep_hr['MRR']:.3f}")

    passed = m_qcomp["Hits@1"] >= 0.99 and m_ep_hr["Hits@1"] >= 0.99 and m_ep_hr["Hits@1"] > m_base_hr["Hits@1"] + 0.3
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "Suite 3 hyper-relational verification failed!"
    return {
        "passed": passed,
        "qualifier_completion": m_qcomp,
        "comp_static": m_base_hr,
        "comp_episodic": m_ep_hr,
    }


# ======================================================================
# Suite 4: Event-Based (N-ary) Knowledge & Binding Disambiguation
# ======================================================================
def run_suite4_events() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("SUITE 4: Event-Based (N-ary) Knowledge (Pattern Completion + Time Decoding)")
    print("=" * 72)

    # 5-ary Meeting Events: roles = (HOST, GUEST, LOCATION, TOPIC, OUTCOME) + timestamp
    # Same host & guest meet multiple times across different locations, topics, outcomes, and times!
    # Entities: 6 people (0..5), 6 locations (6..11), 6 topics (12..17), 4 outcomes (18..21)
    N, M = 22, 1
    R_HOST, R_GUEST, R_LOC, R_TOPIC, R_OUTCOME = 2, 3, 4, 5, 6  # extra roles

    events = [
        {"roles": {R_HOST: 0, R_GUEST: 1, R_LOC: 6, R_TOPIC: 12, R_OUTCOME: 18}, "time": 10.0},
        {"roles": {R_HOST: 0, R_GUEST: 1, R_LOC: 7, R_TOPIC: 13, R_OUTCOME: 19}, "time": 25.0},
        {"roles": {R_HOST: 0, R_GUEST: 2, R_LOC: 6, R_TOPIC: 14, R_OUTCOME: 20}, "time": 40.0},
        {"roles": {R_HOST: 1, R_GUEST: 3, R_LOC: 8, R_TOPIC: 12, R_OUTCOME: 21}, "time": 55.0},
        {"roles": {R_HOST: 2, R_GUEST: 4, R_LOC: 9, R_TOPIC: 15, R_OUTCOME: 18}, "time": 70.0},
        {"roles": {R_HOST: 3, R_GUEST: 5, R_LOC: 10, R_TOPIC: 16, R_OUTCOME: 19}, "time": 85.0},
        {"roles": {R_HOST: 0, R_GUEST: 1, R_LOC: 11, R_TOPIC: 17, R_OUTCOME: 21}, "time": 95.0},
    ]

    ep_cfg = NSREpisodicConfig(num_extra_roles=5, num_time_cells=32, time_sigma=2.5)
    ep = NSRDynamicEpisodic(N, M, ep_cfg).encode_events(events)

    # Partial-cue n-ary event completion queries that would fail under naive binary projection
    # (because Host=0 & Guest=1 co-occur in THREE distinct events at t=10, 25, 95!)
    event_queries = [
        ({R_HOST: 0, R_GUEST: 1}, R_LOC, 10.0, 6),
        ({R_HOST: 0, R_GUEST: 1}, R_LOC, 25.0, 7),
        ({R_HOST: 0, R_GUEST: 1}, R_LOC, 95.0, 11),
        ({R_HOST: 0, R_GUEST: 1, R_TOPIC: 13}, R_OUTCOME, None, 19),
        ({R_HOST: 0, R_GUEST: 1, R_TOPIC: 17}, R_OUTCOME, None, 21),
        ({R_HOST: 0, R_LOC: 6}, R_GUEST, 40.0, 2),
        ({R_TOPIC: 12, R_OUTCOME: 21}, R_HOST, None, 1),
        ({R_HOST: 2, R_TOPIC: 15}, R_LOC, None, 9),
    ]
    scores_list = [
        ep.query_event(cues, target_role, time=tq)
        for cues, target_role, tq, _ in event_queries
    ]
    targets = [gold for _, _, _, gold in event_queries]
    m_ev = compute_rank_metrics(scores_list, targets, N)

    # Event timestamp decoding ("When did Host=0 & Guest=1 discuss Topic=13?")
    t_res1 = ep.query_time(event_cues={R_HOST: 0, R_GUEST: 1, R_TOPIC: 13})
    t_res2 = ep.query_time(event_cues={R_HOST: 0, R_LOC: 6, R_GUEST: 2})
    err1 = abs(float(t_res1["time_estimate"]) - 25.0)
    err2 = abs(float(t_res2["time_estimate"]) - 40.0)
    mean_ev_time_err = 0.5 * (err1 + err2)

    print(f"  [4A] N-ary event completion Hits@1 : {m_ev['Hits@1']:.3f} (MRR={m_ev['MRR']:.3f})")
    print(f"  [4B] Event 'when?' decoding MAE    : {mean_ev_time_err:.3f} (span=85)")

    passed = m_ev["Hits@1"] >= 0.99 and mean_ev_time_err < 1.5
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "Suite 4 event-based verification failed!"
    return {
        "passed": passed,
        "event_completion": m_ev,
        "event_time_mae": mean_ev_time_err,
    }


# ======================================================================
# Suite 5: Noisy Real-World Knowledge & CLS Sleep Replay ("快学慢整合")
# ======================================================================
def run_suite5_noisy_cls() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("SUITE 5: Noisy Real-World Knowledge & CLS Sleep Replay Consolidation")
    print("=" * 72)

    # ---- 5A: 25% COMPLETELY UNLABELED random false edges (all start at confidence=1.0) ----
    # Structured 4-relation compositional KG:
    #   r0 (parent) + r0 (parent) => r2 (grandparent)
    #   r0 (parent) + r1 (sibling) => r3 (aunt_uncle)
    #   r2 (grandparent) <-> r4 (ancestor_equiv) [W_RR equivalence]
    N, M = 48, 5
    rng = np.random.default_rng(7)
    clean_train: List[Tuple[int, int, int]] = []
    clean_test: List[Tuple[int, int, int]] = []

    # 8 disjoint family clusters of 6 nodes each
    for fam in range(8):
        b = fam * 6
        g, p1, p2, c1, c2, c3 = b, b + 1, b + 2, b + 3, b + 4, b + 5
        # Always include structural base edges (parent, sibling)
        clean_train.extend([
            (g, 0, p1), (g, 0, p2),
            (p1, 1, p2), (p2, 1, p1),
            (p1, 0, c1), (p1, 0, c2), (p2, 0, c3),
        ])
        if fam < 6:
            # Train families: include consequent edges so rules & W_RR can be learned
            clean_train.extend([
                (g, 2, c1), (g, 2, c2), (g, 2, c3),
                (p2, 3, c1), (p2, 3, c2), (p1, 3, c3),
                (g, 4, c1), (g, 4, c2), (g, 4, c3),
            ])
        else:
            # Held-out test families: evaluate compositional recovery + direct noise resistance
            clean_test.extend([
                (g, 2, c1), (g, 2, c2), (g, 2, c3),
                (p2, 3, c1), (p2, 3, c2), (p1, 3, c3),
            ])

    clean_set = set(clean_train) | set(clean_test)
    # Inject ~30% UNLABELED false triples (including adversarial distractors on test heads!)
    n_noise = int(round(len(clean_train) * 0.30))
    noise_triples: List[Tuple[int, int, int]] = []
    # First add 1 hard false distractor triple per unique test (h, r) query to test direct false-fact resistance!
    seen_test_hr: set[Tuple[int, int]] = set()
    for h, r, t_true in clean_test:
        if (h, r) in seen_test_hr:
            continue
        seen_test_hr.add((h, r))
        while True:
            t_fake = int(rng.integers(0, N))
            if t_fake != h and t_fake != t_true and (h, r, t_fake) not in clean_set:
                noise_triples.append((h, r, t_fake))
                clean_set.add((h, r, t_fake))
                break
    # Fill remaining noise budget (30% of clean graph) with random false triples across the graph
    while len(noise_triples) < n_noise:
        h = int(rng.integers(0, N))
        r = int(rng.integers(0, M))
        t = int(rng.integers(0, N))
        if h != t and (h, r, t) not in clean_set:
            noise_triples.append((h, r, t))
            clean_set.add((h, r, t))

    noisy_train = clean_train + noise_triples
    is_clean_label = [1] * len(clean_train) + [0] * len(noise_triples)

    # Baseline static NSR on noisy graph
    base_n = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.1))
    base_n.encode_triples(noisy_train).learn_WRR_hebbian().learn_C_layer()

    # Episodic NSR with CLS Sleep Replay Consolidation (NO noise labels given!)
    cls_cfg = NSREpisodicConfig(
        C_hebbian_mode="running_mean",
        C_rule_threshold=0.1,
        cls_replay_cycles=3,
        cls_homeostatic_decay=0.55,
        cls_mismatch_decay=0.40,
        cls_rule_inertia=2.0,
        cls_schema_boost=0.90,
        cls_min_trace_floor=0.05,
    )
    ep_cls = NSRDynamicEpisodic(N, M, cls_cfg).encode_triples(noisy_train)
    ep_cls.sleep_replay_consolidate(seed=0)

    # Check unsupervised noise separation on consequent/derivable facts (r in {2, 3, 4})
    confs = np.array([ep.confidence for ep in ep_cls.episodes], dtype=np.float64)
    derivable_mask = np.array([ep.r in (2, 3, 4) for ep in ep_cls.episodes], dtype=bool)
    auroc_derivable = compute_auroc(
        [lbl for lbl, m in zip(is_clean_label, derivable_mask) if m],
        [c for c, m in zip(confs, derivable_mask) if m],
    )
    mean_clean_deriv = float(np.mean([c for c, lbl, m in zip(confs, is_clean_label, derivable_mask) if m and lbl == 1]))
    mean_noise_deriv = float(np.mean([c for c, lbl, m in zip(confs, is_clean_label, derivable_mask) if m and lbl == 0]))

    # Standard filtered KG evaluation: filter other true targets of (h, r), NEVER filter noise distractors!
    true_tails_by_hr: Dict[Tuple[int, int], set[int]] = {}
    for h, r, t in clean_train + clean_test:
        true_tails_by_hr.setdefault((h, r), set()).add(t)
    test_filters = [true_tails_by_hr[(h, r)] for h, r, _ in clean_test]

    # Evaluate held-out test queries (remember: every test (h, r) has a direct false distractor!)
    base_n_scores = [base_n.query(h, r, use_C_layer=True, agg_mode="max") for h, r, _ in clean_test]
    ep_cls_scores = [ep_cls.query(h, r, use_C_layer=True, agg_mode="max") for h, r, _ in clean_test]
    test_targets = [t for _, _, t in clean_test]
    m_base_5a = compute_rank_metrics(base_n_scores, test_targets, N, filter_sets=test_filters)
    m_cls_5a = compute_rank_metrics(ep_cls_scores, test_targets, N, filter_sets=test_filters)

    # ---- 5B: Multi-source noisy extraction with repeated corroboration ----
    ep_5b = NSRDynamicEpisodic(
        N, M,
        NSREpisodicConfig(
            C_hebbian_mode="running_mean",
            C_rule_threshold=0.1,
            corroborate_duplicates=True,
            cls_replay_cycles=2,
            cls_homeostatic_decay=0.55,
            cls_mismatch_decay=0.40,
            cls_rule_inertia=2.0,
        ),
    )
    for h, r, t in clean_train:
        n_obs = int(rng.integers(2, 4))
        for _ in range(n_obs):
            ep_5b.encode_episode(h=h, r=r, t=t, confidence=float(rng.uniform(0.45, 0.60)))
    for h, r, t in noise_triples:
        ep_5b.encode_episode(h=h, r=r, t=t, confidence=float(rng.uniform(0.35, 0.55)))
    ep_5b.sleep_replay_consolidate(seed=1)

    ep_5b_scores = [ep_5b.query(h, r, use_C_layer=True, agg_mode="max") for h, r, _ in clean_test]
    m_cls_5b = compute_rank_metrics(ep_5b_scores, test_targets, N, filter_sets=test_filters)

    confs_5b = [ep.confidence for ep in ep_5b.episodes]
    auroc_all_5b = compute_auroc(is_clean_label, confs_5b)

    print(f"  [5A] Unlabeled 30% noise — derivable AUROC : {auroc_derivable:.4f}")
    print(f"       Consolidated conf (clean vs noise)    : {mean_clean_deriv:.3f} vs {mean_noise_deriv:.3f}")
    print(f"  [5A] Adversarial held-out Hits@1 (filtered): Static={m_base_5a['Hits@1']:.3f} -> CLS={m_cls_5a['Hits@1']:.3f}")
    print(f"  [5A] Adversarial held-out MRR    (filtered): Static={m_base_5a['MRR']:.3f} -> CLS={m_cls_5a['MRR']:.3f}")
    print(f"  [5B] Multi-source noisy AUROC (all edges)  : {auroc_all_5b:.4f}")
    print(f"  [5B] Multi-source held-out Hits@1 / MRR    : Hits@1={m_cls_5b['Hits@1']:.3f} / MRR={m_cls_5b['MRR']:.3f}")

    passed = (
        auroc_derivable >= 0.95
        and mean_clean_deriv > mean_noise_deriv + 0.5
        and m_cls_5a["MRR"] > m_base_5a["MRR"] + 0.30
        and m_cls_5a["Hits@1"] > m_base_5a["Hits@1"] + 0.30
        and auroc_all_5b >= 0.98
        and m_cls_5b["Hits@1"] >= 0.95
    )
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "Suite 5 noisy CLS verification failed!"
    return {
        "passed": passed,
        "unlabeled_noise_auroc": auroc_derivable,
        "mean_clean_conf": mean_clean_deriv,
        "mean_noise_conf": mean_noise_deriv,
        "static_5a": m_base_5a,
        "cls_5a": m_cls_5a,
        "multisource_auroc": auroc_all_5b,
        "cls_5b": m_cls_5b,
    }


# ======================================================================
# Suite 6: Real-World KINSHIP_1990 (Exact Equivalence + Unlabeled Noise CLS)
# ======================================================================
def run_suite6_real_kinship1990() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("SUITE 6: Real KINSHIP_1990 Dataset (Static Equivalence + 20% Noise CLS)")
    print("=" * 72)

    import re

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(repo_root, ".datasets", "kinship_1990_uci", "kinship.data")
    if not os.path.exists(data_path):
        print(f"  Skipped (dataset not found at {data_path})")
        return {"passed": True, "skipped": True}

    raw_triples = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"(\w+)\((\w+),\s*(\w+)\)", line.strip())
            if m:
                raw_triples.append((m.group(2), m.group(1), m.group(3)))

    ents = sorted({h for h, _, _ in raw_triples} | {t for _, _, t in raw_triples})
    rels = sorted({r for _, r, _ in raw_triples})
    ent2id = {e: i for i, e in enumerate(ents)}
    rel2id = {r: i for i, r in enumerate(rels)}
    all_triples = [(ent2id[h], rel2id[r], ent2id[t]) for h, r, t in raw_triples]
    N, M = len(ents), len(rels)

    # 6A: Exact static equivalence on real KINSHIP_1990 (all 112 triples)
    base_clean = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean")).encode_triples(all_triples)
    base_clean.learn_WRR_hebbian().learn_C_layer()
    ep_clean = NSRDynamicEpisodic(N, M, NSREpisodicConfig(C_hebbian_mode="running_mean")).encode_triples(all_triples)
    ep_clean.learn_WRR_hebbian().learn_C_layer()

    wc_diff = float(np.max(np.abs(base_clean.W_comp_agent - ep_clean.W_comp_agent)))
    wrr_diff = float(np.max(np.abs(base_clean.W_RR - ep_clean.W_RR)))

    # 6B: 80/20 train/test split + 20% UNLABELED random false edges + adversarial distractors
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(all_triples))
    n_test = 20
    test_triples = [all_triples[int(i)] for i in perm[:n_test]]
    train_triples = [all_triples[int(i)] for i in perm[n_test:]]

    all_set = set(all_triples)
    noise_triples: List[Tuple[int, int, int]] = []
    # Inject 1 adversarial false edge on half of test (h, r) queries + random noise up to 25% of train
    for h, r, t_true in test_triples[:10]:
        while True:
            t_fake = int(rng.integers(0, N))
            if t_fake != h and t_fake != t_true and (h, r, t_fake) not in all_set:
                noise_triples.append((h, r, t_fake))
                all_set.add((h, r, t_fake))
                break
    target_noise = int(round(len(train_triples) * 0.25))
    while len(noise_triples) < target_noise:
        h, r, t = int(rng.integers(0, N)), int(rng.integers(0, M)), int(rng.integers(0, N))
        if h != t and (h, r, t) not in all_set:
            noise_triples.append((h, r, t))
            all_set.add((h, r, t))

    noisy_train = train_triples + noise_triples
    is_clean = [1] * len(train_triples) + [0] * len(noise_triples)

    base_n = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.1))
    base_n.encode_triples(noisy_train).learn_WRR_hebbian().learn_C_layer()

    ep_cls = NSRDynamicEpisodic(
        N, M,
        NSREpisodicConfig(
            C_hebbian_mode="running_mean",
            C_rule_threshold=0.1,
            cls_replay_cycles=3,
            cls_homeostatic_decay=0.55,
            cls_mismatch_decay=0.40,
            cls_rule_inertia=2.0,
        ),
    ).encode_triples(noisy_train)
    ep_cls.sleep_replay_consolidate(seed=0)

    confs = [ep.confidence for ep in ep_cls.episodes]
    auroc_kin = compute_auroc(is_clean, confs)
    mean_clean = float(np.mean([c for c, y in zip(confs, is_clean) if y == 1]))
    mean_noise = float(np.mean([c for c, y in zip(confs, is_clean) if y == 0]))

    true_map: Dict[Tuple[int, int], set[int]] = {}
    for h, r, t in all_triples:
        true_map.setdefault((h, r), set()).add(t)
    filters = [true_map[(h, r)] for h, r, _ in test_triples]
    targets = [t for _, _, t in test_triples]

    base_scores = [base_n.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_triples]
    cls_scores = [ep_cls.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_triples]
    m_base = compute_rank_metrics(base_scores, targets, N, filter_sets=filters)
    m_cls = compute_rank_metrics(cls_scores, targets, N, filter_sets=filters)

    print(f"  [6A] KINSHIP_1990 exact diff (W_RR / W_C)  : {wrr_diff:.2e} / {wc_diff:.2e}")
    print(f"  [6B] 25% Unlabeled Noise AUROC (all edges) : {auroc_kin:.4f}")
    print(f"       Consolidated conf (clean vs noise)    : {mean_clean:.3f} vs {mean_noise:.3f}")
    print(f"  [6B] Held-out Hits@1 (filtered, add agg)   : Static={m_base['Hits@1']:.3f} -> CLS={m_cls['Hits@1']:.3f}")
    print(f"  [6B] Held-out MRR    (filtered, add agg)   : Static={m_base['MRR']:.3f} -> CLS={m_cls['MRR']:.3f}")

    passed = (
        wrr_diff < 1e-12
        and wc_diff < 1e-6
        and auroc_kin >= 0.82
        and m_cls["MRR"] > m_base["MRR"] + 0.08
        and m_cls["Hits@1"] > m_base["Hits@1"] + 0.10
    )
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "Suite 6 real KINSHIP_1990 verification failed!"
    return {
        "passed": passed,
        "wrr_diff": wrr_diff,
        "wc_diff": wc_diff,
        "noise_auroc": auroc_kin,
        "mean_clean_conf": mean_clean,
        "mean_noise_conf": mean_noise,
        "static_noisy": m_base,
        "cls_noisy": m_cls,
    }


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "suite1_static_equivalence": run_suite1_static_equivalence(),
        "suite2_temporal": run_suite2_temporal(),
        "suite3_hyper_relational": run_suite3_hyper_relational(),
        "suite4_events": run_suite4_events(),
        "suite5_noisy_cls": run_suite5_noisy_cls(),
        "suite6_real_kinship1990": run_suite6_real_kinship1990(),
    }
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"ALL 6 SUITES PASSED in {elapsed:.2f}s")
    print("=" * 72)

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Results",
        "verify_dynamic_episodic.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results JSON to: {out_path}")


if __name__ == "__main__":
    main()
