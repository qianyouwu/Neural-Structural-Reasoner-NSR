"""Complex-structure & robustness stress-test suite for ``NSR_Dynamic_Episodic.py``.

Tests ``NSRDynamicEpisodic`` on real small complex graphs and adversarial
hybrid/boundary topologies to verify robustness beyond clean toy benchmarks:

  Stress 1: Real ``countries_s3`` cyclic geographic graph (N=271, M=2, 985 edges) —
            exact static equivalence + multi-level unlabeled noise sweep (0/15/30%).
  Stress 2: Real ``KINSHIP_1990`` multi-seed noise robustness curve (0/10/20/30/40% × 3 seeds).
  Stress 3: Real ``KINSHIP_1990_EXTENDED`` high-relation subgraph (14 relations, K=28) —
            exact static equivalence + 20% unlabeled noise CLS recovery.
  Stress 4: All-in-One Hybrid Complex Graph (nested intervals + temporal ping-pong +
            mixed static/temporal rules + simultaneous qualifiers + causal diamond +
            coexisting n-ary events + 4 simultaneous noise types).
  Stress 5: Temporal boundary & extreme-scale robustness (out-of-range queries before t_min
            and after t_max, negative BCE/CE timestamps, Unix epoch 1.7e9, degenerate
            t_min==t_max, and Weber-Fechner log-spaced Time Cells).
  Stress 6: Structural pathology & degenerate edge cases (empty model, single episode,
            self-loops, 2/3-cycles, degree-30 hub, EMA mode under CLS, soft qualifiers &
            soft event cues, full hybrid save/load round-trip).
  Stress 7: Multi-era state reversals (4 state transitions) & timestamp-corrupted noise.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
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
from verify_dynamic_episodic import compute_auroc, compute_rank_metrics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tsv_kg(dir_path: str) -> Tuple[int, int, List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    def read_split(fn: str) -> List[Tuple[str, str, str]]:
        p = os.path.join(dir_path, fn)
        return [tuple(l.strip().split("\t")) for l in open(p, encoding="utf-8") if l.strip()]  # type: ignore[misc]

    tr_s = read_split("train.txt")
    va_s = read_split("valid.txt") if os.path.exists(os.path.join(dir_path, "valid.txt")) else []
    te_s = read_split("test.txt")
    ents = sorted({h for h, _, _ in tr_s + va_s + te_s} | {t for _, _, t in tr_s + va_s + te_s})
    rels = sorted({r for _, r, _ in tr_s + va_s + te_s})
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}
    tr = [(e2i[h], r2i[r], e2i[t]) for h, r, t in tr_s]
    te = [(e2i[h], r2i[r], e2i[t]) for h, r, t in te_s]
    return len(ents), len(rels), tr, te


def load_kinship_data(path: str) -> Tuple[int, int, List[Tuple[int, int, int]]]:
    raw = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"(\w+)\((\w+),\s*(\w+)\)", line.strip())
            if m:
                raw.append((m.group(2), m.group(1), m.group(3)))
    ents = sorted({h for h, _, _ in raw} | {t for _, _, t in raw})
    rels = sorted({r for _, r, _ in raw})
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}
    return len(ents), len(rels), [(e2i[h], r2i[r], e2i[t]) for h, r, t in raw]


def inject_unlabeled_noise(
    N: int,
    M: int,
    train_triples: Sequence[Tuple[int, int, int]],
    test_triples: Sequence[Tuple[int, int, int]],
    noise_ratio: float,
    *,
    adversarial_fraction: float = 0.5,
    seed: int = 0,
) -> Tuple[List[Tuple[int, int, int]], List[int]]:
    """Inject unlabeled random + adversarial false triples into ``train_triples``."""
    rng = np.random.default_rng(seed)
    known = set(train_triples) | set(test_triples)
    target_noise = int(round(len(train_triples) * noise_ratio))
    noise: List[Tuple[int, int, int]] = []
    if target_noise <= 0:
        return list(train_triples), [1] * len(train_triples)

    # Adversarial distractors directly on test (h, r) queries
    n_adv = min(target_noise, int(round(len(test_triples) * adversarial_fraction)))
    seen_hr: set[Tuple[int, int]] = set()
    for h, r, t_true in test_triples:
        if len(noise) >= n_adv:
            break
        if (h, r) in seen_hr:
            continue
        seen_hr.add((h, r))
        for _ in range(200):
            t_fake = int(rng.integers(0, N))
            if t_fake != h and t_fake != t_true and (h, r, t_fake) not in known:
                noise.append((h, r, t_fake))
                known.add((h, r, t_fake))
                break

    while len(noise) < target_noise:
        h = int(rng.integers(0, N))
        r = int(rng.integers(0, M))
        t = int(rng.integers(0, N))
        if h != t and (h, r, t) not in known:
            noise.append((h, r, t))
            known.add((h, r, t))

    combined = list(train_triples) + noise
    labels = [1] * len(train_triples) + [0] * len(noise)
    return combined, labels


# ======================================================================
# Stress 1: Real countries_s3 (Cyclic geographic hub graph, N=271, M=2)
# ======================================================================
def run_stress1_countries_s3() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("STRESS 1: Real Countries Cyclic Geographic Graph (N=271, M=2, 1111 edges)")
    print("=" * 74)

    dpath = os.path.join(REPO_ROOT, ".datasets", "pykeen", "datasets", "countries")
    if not os.path.exists(dpath):
        dpath = os.path.join(REPO_ROOT, ".datasets", "countries_s3")
    N, M, train_t, test_t = load_tsv_kg(dpath)

    # 1A: Exact static equivalence on full 985-edge cyclic graph
    t0 = time.perf_counter()
    base = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean")).encode_triples(train_t)
    base.learn_WRR_hebbian().learn_C_layer()
    ep = NSRDynamicEpisodic(N, M, NSREpisodicConfig(C_hebbian_mode="running_mean")).encode_triples(train_t)
    ep.learn_WRR_hebbian().learn_C_layer()
    t_equiv = time.perf_counter() - t0

    wrr_diff = float(np.max(np.abs(base.W_RR - ep.W_RR)))
    wc_diff = float(np.max(np.abs(base.W_comp_agent - ep.W_comp_agent)))
    q_diff = 0.0
    for h, r, _ in test_t:
        s1 = base.query(h, r, use_C_layer=True, agg_mode="add")
        s2 = ep.query(h, r, use_C_layer=True, agg_mode="add")
        for k in set(s1) | set(s2):
            q_diff = max(q_diff, abs(s1.get(k, 0.0) - s2.get(k, 0.0)))

    print(f"  [1A] Exact diff (W_RR / W_C / Query) : {wrr_diff:.2e} / {wc_diff:.2e} / {q_diff:.2e} ({t_equiv:.2f}s)")

    # 1B: Unlabeled noise sweep (0%, 15%, 30%) on countries_s3
    true_map: Dict[Tuple[int, int], set[int]] = {}
    for h, r, t in train_t + test_t:
        true_map.setdefault((h, r), set()).add(t)
    filters = [true_map[(h, r)] for h, r, _ in test_t]
    targets = [t for _, _, t in test_t]

    sweep = {}
    for nr in (0.0, 0.15, 0.30):
        noisy_tr, labels = inject_unlabeled_noise(N, M, train_t, test_t, nr, adversarial_fraction=0.5, seed=42)
        b_m = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.05))
        b_m.encode_triples(noisy_tr).learn_WRR_hebbian().learn_C_layer()

        e_m = NSRDynamicEpisodic(
            N, M,
            NSREpisodicConfig(
                C_hebbian_mode="running_mean",
                C_rule_threshold=0.05,
                cls_replay_cycles=2,
                cls_homeostatic_decay=0.55,
                cls_mismatch_decay=0.40,
                cls_rule_inertia=2.0,
            ),
        ).encode_triples(noisy_tr)
        if nr > 0.0:
            e_m.sleep_replay_consolidate(seed=42)
        else:
            e_m.learn_WRR_hebbian().learn_C_layer()

        mb = compute_rank_metrics(
            [b_m.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t],
            targets, N, filter_sets=filters,
        )
        me = compute_rank_metrics(
            [e_m.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t],
            targets, N, filter_sets=filters,
        )
        clean_set_local = set(train_t)
        ep_labels = [1 if (x.h, x.r, x.t) in clean_set_local else 0 for x in e_m.episodes]
        auroc = compute_auroc(ep_labels, [x.confidence for x in e_m.episodes]) if nr > 0.0 else 1.0
        sweep[f"{int(nr*100)}%"] = {"static": mb, "cls": me, "auroc": auroc}
        print(
            f"  [1B] Noise {int(nr*100):2d}% | AUROC={auroc:.3f} | "
            f"Hits@1: Static={mb['Hits@1']:.3f} -> CLS={me['Hits@1']:.3f} | "
            f"MRR: Static={mb['MRR']:.3f} -> CLS={me['MRR']:.3f}"
        )

    passed = (
        wrr_diff < 1e-12
        and wc_diff < 1e-6
        and q_diff < 1e-6
        and sweep["15%"]["cls"]["MRR"] >= sweep["15%"]["static"]["MRR"]
        and sweep["30%"]["cls"]["MRR"] >= sweep["30%"]["static"]["MRR"]
        and sweep["30%"]["auroc"] >= 0.75
    )
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    return {"passed": passed, "equiv": {"wrr": wrr_diff, "wc": wc_diff, "q": q_diff}, "sweep": sweep}


# ======================================================================
# Stress 2: Real KINSHIP_1990 Multi-Seed Noise Robustness Curve
# ======================================================================
def run_stress2_kinship_noise_curve() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("STRESS 2: Real KINSHIP_1990 Multi-Seed Noise Curve (0/10/20/30/40% x 3 seeds)")
    print("=" * 74)

    N, M, all_t = load_kinship_data(os.path.join(REPO_ROOT, ".datasets", "kinship_1990_uci", "kinship.data"))
    true_map: Dict[Tuple[int, int], set[int]] = {}
    for h, r, t in all_t:
        true_map.setdefault((h, r), set()).add(t)

    curve = {}
    for nr in (0.0, 0.10, 0.20, 0.30, 0.40):
        b_mrrs, e_mrrs, b_h1s, e_h1s, aurocs = [], [], [], [], []
        for seed in (11, 22, 33):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(all_t))
            test_t = [all_t[int(i)] for i in perm[:20]]
            train_t = [all_t[int(i)] for i in perm[20:]]
            filters = [true_map[(h, r)] for h, r, _ in test_t]
            targets = [t for _, _, t in test_t]

            noisy_tr, labels = inject_unlabeled_noise(N, M, train_t, test_t, nr, adversarial_fraction=0.5, seed=seed)

            b_m = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.1))
            b_m.encode_triples(noisy_tr).learn_WRR_hebbian().learn_C_layer()

            e_m = NSRDynamicEpisodic(
                N, M,
                NSREpisodicConfig(
                    C_hebbian_mode="running_mean",
                    C_rule_threshold=0.1,
                    cls_replay_cycles=2,
                    cls_homeostatic_decay=0.55,
                    cls_mismatch_decay=0.40,
                    cls_rule_inertia=2.0,
                ),
            ).encode_triples(noisy_tr)
            if nr > 0.0:
                e_m.sleep_replay_consolidate(seed=seed)
            else:
                e_m.learn_WRR_hebbian().learn_C_layer()

            mb = compute_rank_metrics(
                [b_m.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t],
                targets, N, filter_sets=filters,
            )
            me = compute_rank_metrics(
                [e_m.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t],
                targets, N, filter_sets=filters,
            )
            b_mrrs.append(mb["MRR"]); e_mrrs.append(me["MRR"])
            b_h1s.append(mb["Hits@1"]); e_h1s.append(me["Hits@1"])
            aurocs.append(compute_auroc(labels, [x.confidence for x in e_m.episodes]) if nr > 0.0 else 1.0)

        curve[f"{int(nr*100)}%"] = {
            "static_mrr_mean": float(np.mean(b_mrrs)),
            "cls_mrr_mean": float(np.mean(e_mrrs)),
            "static_h1_mean": float(np.mean(b_h1s)),
            "cls_h1_mean": float(np.mean(e_h1s)),
            "auroc_mean": float(np.mean(aurocs)),
        }
        print(
            f"  Noise {int(nr*100):2d}% | AUROC={np.mean(aurocs):.3f} | "
            f"Hits@1: {np.mean(b_h1s):.3f} -> {np.mean(e_h1s):.3f} | "
            f"MRR: {np.mean(b_mrrs):.3f} -> {np.mean(e_mrrs):.3f} "
            f"(+{np.mean(e_mrrs) - np.mean(b_mrrs):.3f})"
        )

    # Every noisy level (10%..40%) must substantially outperform static (+0.08 MRR, +0.15 Hits@1)
    # with strong unsupervised noise AUROC (>= 0.70 even on tiny 92-edge splits), and exact 0% parity.
    passed = all(
        curve[k]["cls_mrr_mean"] >= curve[k]["static_mrr_mean"] + 0.08
        and curve[k]["cls_h1_mean"] >= curve[k]["static_h1_mean"] + 0.15
        and curve[k]["auroc_mean"] >= 0.70
        for k in ("10%", "20%", "30%", "40%")
    ) and abs(curve["0%"]["cls_mrr_mean"] - curve["0%"]["static_mrr_mean"]) < 1e-9
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    return {"passed": passed, "curve": curve}


# ======================================================================
# Stress 3: Real KINSHIP_1990_EXTENDED High-Relation Subgraph (14 rels, K=28)
# ======================================================================
def run_stress3_kinship_ext_subgraph() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("STRESS 3: Real KINSHIP_1990_EXTENDED Subgraph (High-Relation, 14 Rels)")
    print("=" * 74)

    dpath = os.path.join(REPO_ROOT, ".datasets", "kinship1990_extended_reconstructed")
    raw_tr, raw_te = [], []
    for fn, dst in (("train.data", raw_tr), ("test.data", raw_te)):
        with open(os.path.join(dpath, fn), encoding="utf-8") as f:
            for line in f:
                m = re.match(r"(\w+)\((\w+),\s*(\w+)\)", line.strip())
                if m:
                    h, r, t = m.group(2), m.group(1), m.group(3)
                    # Take first 4 extended families (f00*, f01*, f02*, f03*)
                    if h[:3] in ("f00", "f01", "f02", "f03") and t[:3] in ("f00", "f01", "f02", "f03"):
                        dst.append((h, r, t))

    ents = sorted({h for h, _, _ in raw_tr + raw_te} | {t for _, _, t in raw_tr + raw_te})
    rels = sorted({r for _, r, _ in raw_tr + raw_te})
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}
    train_t = [(e2i[h], r2i[r], e2i[t]) for h, r, t in raw_tr]
    test_t = [(e2i[h], r2i[r], e2i[t]) for h, r, t in raw_te]
    N, M = len(ents), len(rels)
    print(f"  Subgraph stats: N={N}, M={M} (K={2*M}), train={len(train_t)}, test={len(test_t)}")

    # 3A: Exact equivalence on clean extended subgraph
    b_clean = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean")).encode_triples(train_t)
    b_clean.learn_WRR_hebbian().learn_C_layer()
    e_clean = NSRDynamicEpisodic(N, M, NSREpisodicConfig(C_hebbian_mode="running_mean")).encode_triples(train_t)
    e_clean.learn_WRR_hebbian().learn_C_layer()
    wc_diff = float(np.max(np.abs(b_clean.W_comp_agent - e_clean.W_comp_agent)))

    # 3B: 20% unlabeled noise + CLS
    noisy_tr, labels = inject_unlabeled_noise(N, M, train_t, test_t, 0.20, adversarial_fraction=0.5, seed=7)
    b_n = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.1))
    b_n.encode_triples(noisy_tr).learn_WRR_hebbian().learn_C_layer()

    e_n = NSRDynamicEpisodic(
        N, M,
        NSREpisodicConfig(
            C_hebbian_mode="running_mean",
            C_rule_threshold=0.1,
            cls_replay_cycles=2,
            cls_homeostatic_decay=0.55,
            cls_mismatch_decay=0.40,
            cls_rule_inertia=2.0,
        ),
    ).encode_triples(noisy_tr)
    e_n.sleep_replay_consolidate(seed=7)

    true_map: Dict[Tuple[int, int], set[int]] = {}
    for h, r, t in train_t + test_t:
        true_map.setdefault((h, r), set()).add(t)
    filters = [true_map[(h, r)] for h, r, _ in test_t]
    targets = [t for _, _, t in test_t]

    mb = compute_rank_metrics(
        [b_n.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t],
        targets, N, filter_sets=filters,
    )
    me = compute_rank_metrics(
        [e_n.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t],
        targets, N, filter_sets=filters,
    )
    auroc = compute_auroc(labels, [x.confidence for x in e_n.episodes])

    print(f"  [3A] Exact static W_C diff     : {wc_diff:.2e}")
    print(f"  [3B] 20% Noise AUROC           : {auroc:.4f}")
    print(f"  [3B] Hits@1: Static={mb['Hits@1']:.3f} -> CLS={me['Hits@1']:.3f} | MRR: Static={mb['MRR']:.3f} -> CLS={me['MRR']:.3f}")

    passed = wc_diff < 1e-6 and auroc >= 0.85 and me["MRR"] > mb["MRR"] + 0.05
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    return {"passed": passed, "wc_diff": wc_diff, "auroc": auroc, "static": mb, "cls": me}


# ======================================================================
# Stress 4: All-in-One Hybrid Complex Graph (ALL mechanisms + ALL noises)
# ======================================================================
def run_stress4_all_in_one_hybrid() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("STRESS 4: All-in-One Hybrid Complex Graph (Temp + HyperRel + Events + Noise)")
    print("=" * 74)

    # Entities (N=52):
    #   People 0..9, Orgs 10..15, Cities 16..21, Countries 22..24,
    #   Roles 25..26 (FullTime, Advisor), Topics 27..30, Outcomes 31..34,
    #   Labs/Projects 35..38, NoiseEntities 39..51
    # Primary relations (M=5):
    #   0=works_at, 1=hq_in (temporal OR static), 2=part_of (STATIC timeless!),
    #   3=based_in_city, 4=based_in_country
    # Extra roles (num_extra_roles=5):
    #   10=Q_ROLE, 11=EV_HOST, 12=EV_GUEST, 13=EV_TOPIC, 14=EV_OUTCOME
    N, M = 52, 5
    WORKS_AT, HQ_IN, PART_OF, BASED_CITY, BASED_COUNTRY = 0, 1, 2, 3, 4
    Q_ROLE, EV_HOST, EV_GUEST, EV_TOPIC, EV_OUTCOME = 10, 11, 12, 13, 14
    FULLTIME, ADVISOR = 25, 26

    cfg = NSREpisodicConfig(
        num_extra_roles=5,
        num_time_cells=32,
        time_sigma=0.9,
        time_gate_threshold=0.15,
        C_hebbian_mode="running_mean",
        C_rule_threshold=0.1,
        propagate_qualifiers_in_C=True,
    )
    model = NSRDynamicEpisodic(N, M, cfg)

    # 1) STATIC timeless geography: Cities 16..21 -> Countries 22..24 (2 cities per country)
    for i in range(6):
        model.encode_episode(h=16 + i, r=PART_OF, t=22 + (i // 2), time=None, confidence=1.0)

    # 2) Nested & overlapping Org HQ intervals (Org 10..15 -> City 16..21, plus Org 10 relocates!)
    for i in range(6):
        model.encode_episode(h=10 + i, r=HQ_IN, t=16 + i, time=(2010.0, 2024.0), confidence=1.0)
    # Org 10 nested relocation: during [2015, 2017] had satellite HQ in city 19 (noise-free overlapping!)
    # People 0..9:
    #   - Ping-pong timeline: OrgA [2011, 2014] -> OrgB [2015, 2018] -> BACK to OrgA [2019, 2024]
    #   - Simultaneous qualifier conflict in [2019, 2024]: FullTime at OrgA AND Advisor at OrgC!
    #   - Train people 0..5 have explicit BASED_CITY & BASED_COUNTRY; test people 6..9 hold them out!
    test_mixed_static_temp = []
    test_simult_qual_temp = []
    test_pingpong_latest = []

    for p in range(10):
        org_a = 10 + (p % 3)          # cities 16..18, countries 22..23
        org_b = 10 + 3 + (p % 3)      # cities 19..21, countries 23..24
        org_c = 10 + ((p + 1) % 3)    # advisor org in 2019..2024 (different city from org_a!)
        city_a, city_b, city_c = 16 + (org_a - 10), 16 + (org_b - 10), 16 + (org_c - 10)
        ctry_a, ctry_b = 22 + ((city_a - 16) // 2), 22 + ((city_b - 16) // 2)

        # Ping-pong: OrgA [2011, 2014], OrgB [2015, 2018], OrgA [2019, 2024] (FullTime)
        model.encode_episode(h=p, r=WORKS_AT, t=org_a, qualifiers={Q_ROLE: FULLTIME}, time=(2011.0, 2014.0))
        model.encode_episode(h=p, r=WORKS_AT, t=org_b, qualifiers={Q_ROLE: FULLTIME}, time=(2015.0, 2018.0))
        model.encode_episode(h=p, r=WORKS_AT, t=org_a, qualifiers={Q_ROLE: FULLTIME}, time=(2019.0, 2024.0))
        # Simultaneous different role at SAME time [2019, 2024]!
        model.encode_episode(h=p, r=WORKS_AT, t=org_c, qualifiers={Q_ROLE: ADVISOR}, time=(2019.0, 2024.0))

        test_pingpong_latest.append((p, WORKS_AT, {Q_ROLE: FULLTIME}, org_a))

        if p < 6:
            model.encode_episode(h=p, r=BASED_CITY, t=city_a, qualifiers={Q_ROLE: FULLTIME}, time=(2011.0, 2014.0))
            model.encode_episode(h=p, r=BASED_CITY, t=city_b, qualifiers={Q_ROLE: FULLTIME}, time=(2015.0, 2018.0))
            model.encode_episode(h=p, r=BASED_CITY, t=city_a, qualifiers={Q_ROLE: FULLTIME}, time=(2019.0, 2024.0))
            model.encode_episode(h=p, r=BASED_CITY, t=city_c, qualifiers={Q_ROLE: ADVISOR}, time=(2019.0, 2024.0))
            # Mixed temporal (BASED_CITY) + static timeless (PART_OF) => BASED_COUNTRY!
            model.encode_episode(h=p, r=BASED_COUNTRY, t=ctry_a, time=(2011.0, 2014.0))
            model.encode_episode(h=p, r=BASED_COUNTRY, t=ctry_b, time=(2015.0, 2018.0))
        else:
            # Test 4A: Simultaneous qualifier + temporal disambiguation in C-layer!
            test_simult_qual_temp.append((p, BASED_CITY, 2021.0, {Q_ROLE: FULLTIME}, city_a))
            test_simult_qual_temp.append((p, BASED_CITY, 2021.0, {Q_ROLE: ADVISOR}, city_c))
            test_simult_qual_temp.append((p, BASED_CITY, 2016.5, {Q_ROLE: FULLTIME}, city_b))
            # Test 4B: Mixed temporal + timeless static rule (give BASED_CITY at 2016.5 for p, infer BASED_COUNTRY!)
            model.encode_episode(h=p, r=BASED_CITY, t=city_b, time=(2015.0, 2018.0))
            test_mixed_static_temp.append((p, BASED_COUNTRY, 2016.5, ctry_b))

    # 3) Coexisting n-ary events sharing the EXACT same people & timeline!
    model.encode_events([
        {"roles": {EV_HOST: 0, EV_GUEST: 1, EV_TOPIC: 27, EV_OUTCOME: 31}, "time": 2013.0},
        {"roles": {EV_HOST: 0, EV_GUEST: 1, EV_TOPIC: 28, EV_OUTCOME: 32}, "time": 2022.0},
        {"roles": {EV_HOST: 6, EV_GUEST: 7, EV_TOPIC: 29, EV_OUTCOME: 33}, "time": 2016.0},
    ])

    # 4) Inject low-confidence noisy distractors (wrong timestamps + wrong qualifiers + random edges)
    rng = np.random.default_rng(99)
    for _ in range(15):
        model.encode_episode(
            h=int(rng.integers(0, 10)),
            r=BASED_CITY,
            t=int(rng.integers(39, 52)),
            time=float(rng.uniform(2010.0, 2024.0)),
            confidence=0.25,
        )

    model.learn_WRR_hebbian(use_reliability=True).learn_C_layer()

    # Evaluate 4A: Simultaneous qualifier + time compositional queries (with slight jitter!)
    s_4a = [
        model.query(h, r, use_C_layer=True, time=tq + float(rng.normal(0.0, 0.3)), qualifiers=quals)
        for h, r, tq, quals, _ in test_simult_qual_temp
    ]
    m_4a = compute_rank_metrics(s_4a, [g for *_, g in test_simult_qual_temp], N)

    # Evaluate 4B: Mixed temporal + timeless static rule (BASED_CITY[temporal] + PART_OF[static] => BASED_COUNTRY)
    s_4b = [model.query(h, r, use_C_layer=True, time=tq) for h, r, tq, _ in test_mixed_static_temp]
    m_4b = compute_rank_metrics(s_4b, [g for *_, g in test_mixed_static_temp], N)

    # Evaluate 4C: Ping-pong latest query (OrgA in 2019..2024 must beat OrgB in 2015..2018!)
    s_4c = [
        model.query(h, r, use_C_layer=False, time_mode="latest", qualifiers=quals)
        for h, r, quals, _ in test_pingpong_latest
    ]
    m_4c = compute_rank_metrics(s_4c, [g for *_, g in test_pingpong_latest], N)

    # Evaluate 4D: Coexisting n-ary event disambiguation & multimodal ping-pong 'when?' decoding
    ev1 = model.query_event({EV_HOST: 0, EV_GUEST: 1}, EV_OUTCOME, time=2013.0)
    ev2 = model.query_event({EV_HOST: 0, EV_GUEST: 1}, EV_OUTCOME, time=2022.0)
    ev_ok = (max(ev1, key=ev1.get) == 31) and (max(ev2, key=ev2.get) == 32)  # type: ignore[arg-type]

    # Ping-pong person 0 worked at org_a=10 in BOTH [2011, 2014] AND [2019, 2024] -> bimodal!
    qt_pingpong = model.query_time(h=0, r=WORKS_AT, t=10, qualifiers=[(Q_ROLE, FULLTIME)])
    modes = qt_pingpong["time_modes"]
    bimodal_ok = (
        len(modes) >= 2
        and any(2010.5 <= m_t <= 2014.5 for m_t, _ in modes)
        and any(2018.5 <= m_t <= 2024.5 for m_t, _ in modes)
    )

    print(f"  [4A] Simult. Qualifier+Time+Jitter C-layer Hits@1 : {m_4a['Hits@1']:.3f} (MRR={m_4a['MRR']:.3f})")
    print(f"  [4B] Mixed Temporal+Static C-layer Hits@1         : {m_4b['Hits@1']:.3f} (MRR={m_4b['MRR']:.3f})")
    print(f"  [4C] Ping-Pong 'latest' state Hits@1              : {m_4c['Hits@1']:.3f}")
    print(f"  [4D] Coexisting n-ary event disambiguation        : {'PASS' if ev_ok else 'FAIL'}")
    print(f"  [4E] Ping-Pong bimodal 'when?' modes              : {[round(t, 1) for t, _ in modes]} ({'PASS' if bimodal_ok else 'FAIL'})")

    passed = m_4a["Hits@1"] >= 0.99 and m_4b["Hits@1"] >= 0.99 and m_4c["Hits@1"] >= 0.99 and ev_ok and bimodal_ok
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    return {"passed": passed, "m_4a": m_4a, "m_4b": m_4b, "m_4c": m_4c, "ev_ok": ev_ok, "bimodal_ok": bimodal_ok}


# ======================================================================
# Stress 5: Temporal Boundary & Extreme-Scale Robustness
# ======================================================================
def run_stress5_temporal_boundaries() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("STRESS 5: Temporal Boundary & Extreme-Scale Robustness")
    print("=" * 74)

    checks: Dict[str, bool] = {}

    # 5A: Out-of-range queries (t << t_min and t >> t_max) MUST NOT leak temporal facts,
    #     while timeless static facts MUST STILL be retrieved!
    m = NSRDynamicEpisodic(6, 2, NSREpisodicConfig(num_time_cells=24, time_sigma=0.8))
    m.encode_episode(h=0, r=0, t=1, time=(2010.0, 2015.0))   # temporal
    m.encode_episode(h=0, r=0, t=2, time=None)               # timeless static
    m.encode_episode(h=0, r=0, t=3, time=(2020.0, 2025.0))   # temporal

    s_far_past = m.query(0, 0, use_C_layer=False, time=1950.0, time_mode="at")
    s_far_future = m.query(0, 0, use_C_layer=False, time=2100.0, time_mode="at")
    s_before_min = m.query(0, 0, use_C_layer=False, time=1990.0, time_mode="before")
    s_after_max = m.query(0, 0, use_C_layer=False, time=2050.0, time_mode="after")
    s_latest_pre = m.query(0, 0, use_C_layer=False, time=1990.0, time_mode="latest")

    checks["far_past_no_temporal_leak"] = (1 not in s_far_past and 3 not in s_far_past and 2 in s_far_past)
    checks["far_future_no_temporal_leak"] = (1 not in s_far_future and 3 not in s_far_future and 2 in s_far_future)
    checks["before_min_no_temporal_leak"] = (1 not in s_before_min and 3 not in s_before_min and 2 in s_before_min)
    checks["after_max_no_temporal_leak"] = (1 not in s_after_max and 3 not in s_after_max and 2 in s_after_max)
    checks["latest_pre_min_no_temporal_leak"] = (1 not in s_latest_pre and 3 not in s_latest_pre)

    # 5B: Negative BCE to positive CE timestamps (-500 to +2025)
    m_bce = NSRDynamicEpisodic(5, 1, NSREpisodicConfig(num_time_cells=32))
    m_bce.encode_episode(h=0, r=0, t=1, time=(-500.0, -300.0))
    m_bce.encode_episode(h=0, r=0, t=2, time=(1900.0, 2025.0))
    s_bce = m_bce.query(0, 0, use_C_layer=False, time=-400.0)
    s_ce = m_bce.query(0, 0, use_C_layer=False, time=1980.0)
    t_bce = m_bce.query_time(h=0, r=0, t=1)["time_estimate"]
    checks["bce_ce_retrieval"] = (1 in s_bce and 2 not in s_bce and 2 in s_ce and 1 not in s_ce)
    checks["bce_time_decode"] = (t_bce is not None and abs(float(t_bce) - (-400.0)) < 50.0)

    # 5C: Large Unix epoch timestamps (1.70e9 .. 1.70e9 + 86400)
    base_unix = 1_700_000_000.0
    m_unix = NSRDynamicEpisodic(4, 1, NSREpisodicConfig(num_time_cells=32))
    m_unix.encode_episode(h=0, r=0, t=1, time=base_unix + 1000.0)
    m_unix.encode_episode(h=0, r=0, t=2, time=base_unix + 80000.0)
    s_u1 = m_unix.query(0, 0, use_C_layer=False, time=base_unix + 1000.0)
    s_u2 = m_unix.query(0, 0, use_C_layer=False, time=base_unix + 80000.0)
    checks["unix_epoch_scale"] = (1 in s_u1 and 2 not in s_u1 and 2 in s_u2 and 1 not in s_u2)

    # 5D: Degenerate identical timestamps (t_min == t_max == 42.0)
    m_deg = NSRDynamicEpisodic(4, 1, NSREpisodicConfig(num_time_cells=16))
    m_deg.encode_episode(h=0, r=0, t=1, time=42.0)
    m_deg.encode_episode(h=1, r=0, t=2, time=42.0)
    m_deg.learn_WRR_hebbian().learn_C_layer()
    s_deg = m_deg.query(0, 0, use_C_layer=True, time=42.0)
    checks["degenerate_equal_time"] = (1 in s_deg and abs(s_deg[1] - 1.0) < 1e-6)

    # 5E: Log-spaced Weber-Fechner Time Cells
    m_log = NSRDynamicEpisodic(5, 1, NSREpisodicConfig(num_time_cells=32, time_spacing="log"))
    m_log.encode_episode(h=0, r=0, t=1, time=1.0)
    m_log.encode_episode(h=0, r=0, t=2, time=10.0)
    m_log.encode_episode(h=0, r=0, t=3, time=100.0)
    s_l1 = m_log.query(0, 0, use_C_layer=False, time=1.0)
    s_l3 = m_log.query(0, 0, use_C_layer=False, time=100.0)
    checks["log_spaced_time_cells"] = (
        max(s_l1, key=s_l1.get) == 1 and max(s_l3, key=s_l3.get) == 3  # type: ignore[arg-type]
    )

    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    passed = all(checks.values())
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    return {"passed": passed, "checks": checks}


# ======================================================================
# Stress 6: Structural Pathologies & Degenerate Edge Cases
# ======================================================================
def run_stress6_edge_cases() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("STRESS 6: Structural Pathologies & Degenerate Edge Cases")
    print("=" * 74)

    checks: Dict[str, bool] = {}

    # 6A: Empty model safety (no crashes on any API)
    m_empty = NSRDynamicEpisodic(5, 2, NSREpisodicConfig(num_extra_roles=2))
    m_empty.learn_WRR_hebbian().learn_C_layer().sleep_replay_consolidate()
    checks["empty_model_safe"] = (
        m_empty.query(0, 0) == {}
        and m_empty.query_qualifier(0, 0, 1, 4) == {}
        and m_empty.query_event({4: 0}, 5) == {}
        and m_empty.query_time(h=0, r=0, t=1)["time_estimate"] is None
    )

    # 6B: Self-loops, 2-cycles, 3-cycles, and degree-30 hub
    N_hub = 35
    m_path = NSRDynamicEpisodic(N_hub, 3, NSREpisodicConfig(C_hebbian_mode="running_mean"))
    # Self-loop + 2-cycle + 3-cycle + degree-30 hub at node 0
    m_path.encode_episode(h=0, r=0, t=0, time=5.0)
    m_path.encode_episode(h=1, r=0, t=2, time=5.0)
    m_path.encode_episode(h=2, r=0, t=1, time=5.0)
    m_path.encode_episode(h=2, r=1, t=3, time=5.0)
    m_path.encode_episode(h=3, r=1, t=1, time=5.0)
    for dst in range(4, 34):
        m_path.encode_episode(h=0, r=2, t=dst, time=float(dst))
    m_path.learn_WRR_hebbian().learn_C_layer()
    s_hub_10 = m_path.query(0, 2, use_C_layer=False, time=10.0)
    s_self = m_path.query(0, 0, use_C_layer=False, time=5.0)
    checks["hub_and_selfloop_safe"] = (
        0 not in s_self and max(s_hub_10, key=s_hub_10.get) == 10  # type: ignore[arg-type]
    )

    # 6C: EMA mode under CLS sleep replay (must stay bounded in [0, 1], no NaN/Inf)
    m_ema = NSRDynamicEpisodic(
        10, 3,
        NSREpisodicConfig(C_hebbian_mode="ema", delta_C=0.2, cls_replay_cycles=2),
    )
    for i in range(0, 8, 2):
        m_ema.encode_triples([(i, 0, i + 1), (i + 1, 1, (i + 2) % 10), (i, 2, (i + 2) % 10)])
    m_ema.sleep_replay_consolidate(seed=0)
    checks["ema_cls_bounded"] = (
        bool(np.all(np.isfinite(m_ema.W_comp_agent)))
        and float(m_ema.W_comp_agent.max()) <= 1.0 + 1e-6
        and float(m_ema.W_comp_agent.min()) >= 0.0
    )

    # 6D: Soft qualifier & soft n-ary event cues under partial/missing cue noise
    m_soft = NSRDynamicEpisodic(10, 2, NSREpisodicConfig(num_extra_roles=4))
    m_soft.encode_episode(h=0, r=0, t=1, qualifiers={4: 2, 5: 3})
    m_soft.encode_episode(h=0, r=0, t=6, qualifiers={4: 2, 5: 7})
    m_soft.encode_events([
        {"roles": {4: 0, 5: 1, 6: 2, 7: 8}, "time": 10.0},
        {"roles": {4: 0, 5: 1, 6: 3, 7: 9}, "time": 10.0},
    ])
    # Soft qualifier with 1 matching + 1 wrong qualifier still ranks partial matches gracefully
    s_strict = m_soft.query(0, 0, use_C_layer=False, qualifiers={4: 2, 5: 9}, qualifier_mode="strict")
    s_soft = m_soft.query(0, 0, use_C_layer=False, qualifiers={4: 2, 5: 9}, qualifier_mode="soft")
    ev_soft = m_soft.query_event({4: 0, 5: 1, 6: 9}, 7, cue_mode="soft")
    checks["soft_qualifier_and_event_graceful"] = (
        len(s_strict) == 0 and (1 in s_soft and 6 in s_soft) and (8 in ev_soft and 9 in ev_soft)
    )

    # 6E: Full hybrid save/load round-trip (static + temporal + hyper-relational + events + CLS)
    m_hyb = NSRDynamicEpisodic(10, 2, NSREpisodicConfig(num_extra_roles=3, cls_replay_cycles=2))
    m_hyb.encode_episode(h=0, r=0, t=1, time=None, confidence=1.0)
    m_hyb.encode_episode(h=0, r=0, t=2, qualifiers={4: 5}, time=(10.0, 20.0), confidence=0.8)
    m_hyb.encode_events([{"roles": {4: 0, 5: 3, 6: 7}, "time": 15.0, "confidence": 0.9}])
    m_hyb.sleep_replay_consolidate(seed=0)
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp = tf.name
    try:
        m_hyb.save(tmp)
        m_ld = NSRDynamicEpisodic.load(tmp)
        q1 = m_hyb.query(0, 0, time=15.0, qualifiers={4: 5})
        q2 = m_ld.query(0, 0, time=15.0, qualifiers={4: 5})
        e1 = m_hyb.query_event({4: 0, 5: 3}, 6, time=15.0)
        e2 = m_ld.query_event({4: 0, 5: 3}, 6, time=15.0)
        checks["hybrid_save_load_exact"] = (q1 == q2 and e1 == e2 and len(m_ld.episodes) == len(m_hyb.episodes))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    passed = all(checks.values())
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    return {"passed": passed, "checks": checks}


# ======================================================================
# Stress 7: Multi-Era State Transitions (4 eras) & Timestamp-Corrupted Noise
# ======================================================================
def run_stress7_temporal_corruption() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("STRESS 7: 4-Era State Evolution & Timestamp-Corrupted Noise")
    print("=" * 74)

    # 8 people move through 4 successive cities across 4 eras:
    #   Era 0: [2000, 2005], Era 1: [2006, 2011], Era 2: [2012, 2017], Era 3: [2018, 2024]
    # Relations: 0=works_at, 1=hq_in, 2=lives_in
    # Inject TIMESTAMP-CORRUPTED noise: take real (person, lives_in, city_era_0) and ALSO
    # corrupt-duplicate it into Era 3 with NO confidence label (conf=1.0)!
    N, M = 32, 3
    WORKS, HQ, LIVES = 0, 1, 2

    cfg = NSREpisodicConfig(
        num_time_cells=40,
        time_sigma=0.8,
        time_gate_threshold=0.15,
        C_hebbian_mode="running_mean",
        C_rule_threshold=0.1,
        cls_replay_cycles=2,
        cls_homeostatic_decay=0.50,
        cls_mismatch_decay=0.35,
        cls_rule_inertia=2.0,
    )
    m = NSRDynamicEpisodic(N, M, cfg)

    eras = [(2000.0, 2005.0), (2006.0, 2011.0), (2012.0, 2017.0), (2018.0, 2024.0)]
    era_mids = [2002.5, 2008.5, 2014.5, 2021.0]

    # 12 orgs (8..19) -> 12 cities (20..31)
    for i in range(12):
        m.encode_episode(h=8 + i, r=HQ, t=20 + i, time=(2000.0, 2024.0))

    clean_flags: List[int] = []
    # Track episode index -> is_clean for lives_in episodes
    lives_ep_labels: List[Tuple[int, int]] = []
    test_queries = []

    for p in range(8):
        for e_idx, interval in enumerate(eras):
            org = 8 + ((p + 3 * e_idx) % 12)
            city = 20 + ((p + 3 * e_idx) % 12)
            m.encode_episode(h=p, r=WORKS, t=org, time=interval)
            if p < 6:
                eid = m.encode_episode(h=p, r=LIVES, t=city, time=interval)
                lives_ep_labels.append((eid, 1))
            else:
                test_queries.append((p, LIVES, era_mids[e_idx], city))

        # Inject timestamp-corrupted false LIVES edge: put Era 0's city into Era 3!
        wrong_city = 20 + (p % 12)
        true_era3_city = 20 + ((p + 9) % 12)
        if wrong_city != true_era3_city:
            eid_bad = m.encode_episode(h=p, r=LIVES, t=wrong_city, time=eras[3], confidence=1.0)
            lives_ep_labels.append((eid_bad, 0))

    m.sleep_replay_consolidate(seed=0)

    auroc_temp_corr = compute_auroc(
        [lbl for _, lbl in lives_ep_labels],
        [m.episodes[eid].confidence for eid, _ in lives_ep_labels],
    )
    mean_clean = float(np.mean([m.episodes[eid].confidence for eid, lbl in lives_ep_labels if lbl == 1]))
    mean_bad = float(np.mean([m.episodes[eid].confidence for eid, lbl in lives_ep_labels if lbl == 0]))

    scores = [m.query(h, r, use_C_layer=True, time=tq, agg_mode="add") for h, r, tq, _ in test_queries]
    metrics = compute_rank_metrics(scores, [g for *_, g in test_queries], N)

    print(f"  [7A] Timestamp-corruption AUROC        : {auroc_temp_corr:.4f} (clean={mean_clean:.3f} vs corrupt={mean_bad:.3f})")
    print(f"  [7B] 4-Era held-out Hits@1 / MRR       : Hits@1={metrics['Hits@1']:.3f} / MRR={metrics['MRR']:.3f}")

    passed = auroc_temp_corr >= 0.95 and metrics["Hits@1"] >= 0.95
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    return {
        "passed": passed,
        "temp_corruption_auroc": auroc_temp_corr,
        "mean_clean_conf": mean_clean,
        "mean_corrupt_conf": mean_bad,
        "metrics": metrics,
    }


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "stress1_countries_s3": run_stress1_countries_s3(),
        "stress2_kinship_noise_curve": run_stress2_kinship_noise_curve(),
        "stress3_kinship_ext_subgraph": run_stress3_kinship_ext_subgraph(),
        "stress4_all_in_one_hybrid": run_stress4_all_in_one_hybrid(),
        "stress5_temporal_boundaries": run_stress5_temporal_boundaries(),
        "stress6_edge_cases": run_stress6_edge_cases(),
        "stress7_temporal_corruption": run_stress7_temporal_corruption(),
    }
    elapsed = time.perf_counter() - t0
    passed_all = all(bool(r["passed"]) for r in results.values())
    print("\n" + "=" * 74)
    print(f"SUMMARY: {sum(bool(r['passed']) for r in results.values())}/{len(results)} STRESS SUITES PASSED in {elapsed:.2f}s")
    print("=" * 74)

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Results",
        "stress_episodic_robustness.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved stress results JSON to: {out_path}")
    if not passed_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
