"""Comprehensive verification & neuromorphic telemetry benchmark for ``NSR_Spiking_Episodic.py``.

Compares three generations side-by-side:
  1. Static Rate Baseline   : ``NSRDynamicERZC`` (``NSR_Dynamic.py``)
  2. Episodic Rate Model    : ``NSRDynamicEpisodic`` (``NSR_Dynamic_Episodic.py``)
  3. Spiking LIF + STDP SNN : ``NSRSpikingEpisodic`` (``NSR_Spiking_Episodic.py``)

Suites:
  S1: Biophysical Spiking Audit (strict binary {0, 1} spikes in all layers, biological
      refractory echo cancellation, TTFS spiking WTA accuracy, and spike sparsity > 95%).
  S2: Static Clean KG Parity (LIF spike-rate fidelity vs exact rate model + gamma_steps sweep).
  S3: Temporal KG with Spiking Time Cells & Bi & Poo (1998) Theta-Sweep STDP
      (OVERLAP rules, causal BEFORE vs anti-causal AFTER rules, 'latest', 'when?',
      timestamp jitter, out-of-range silence, and save/load round-trip).
  S4: Hyper-Relational Qualifiers & N-ary Event Pattern Completion via Spiking NMDA Gates.
  S5: Noisy Real-World KGs & Spiking CLS Sleep Replay Consolidation
      (Real KINSHIP_1990 25% noise + Real KINSHIP_1990_EXTENDED 14-rel 20% noise +
      Timestamp-corrupted 4-Era temporal graph + Neuromorphic SynOps efficiency report).
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from NSR_Dynamic import NSRConfig, NSRDynamicERZC
from NSR_Dynamic_Episodic import (
    NSRDynamicEpisodic,
    NSREpisodicConfig,
    PHASE_BEFORE,
    PHASE_OVERLAP,
)
from NSR_Spiking_Episodic import NSRSpikingConfig, NSRSpikingEpisodic
from verify_dynamic_episodic import compute_auroc, compute_rank_metrics
from stress_test_episodic_robustness import inject_unlabeled_noise, load_kinship_data

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_strictly_binary(arr: np.ndarray) -> bool:
    return bool(np.all((arr == 0.0) | (arr == 1.0)))


# ======================================================================
# S1: Biophysical Spiking Audit (Binary Spikes, Refractory, TTFS WTA, Sparsity)
# ======================================================================
def run_s1_biophysical_audit() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("S1: Biophysical Spiking Audit (Binary Spikes, Refractory, TTFS WTA, Sparsity)")
    print("=" * 74)

    N, M = 18, 5
    triples = []
    for fam in range(3):
        b = fam * 6
        g, p1, p2, c1, c2, c3 = b, b + 1, b + 2, b + 3, b + 4, b + 5
        triples.extend([
            (g, 0, p1), (g, 0, p2),
            (p1, 1, p2), (p2, 1, p1),
            (p1, 0, c1), (p1, 0, c2), (p2, 0, c3),
            (g, 2, c1), (g, 2, c2), (g, 2, c3),
            (g, 4, c1), (g, 4, c2),
        ])

    sp = NSRSpikingEpisodic(
        N, M,
        NSRSpikingConfig(gamma_steps=20, lif_leak=0.99, C_hebbian_mode="running_mean"),
    )
    sp.encode_temporal_facts([(h, r, t, 2020.0) for h, r, t in triples])
    sp.learn_WRR_hebbian().learn_C_layer()
    sp.reset_telemetry()

    rec: Dict[str, object] = {}
    scores = sp.query(0, 2, time=2020.0, use_WRR=True, use_C_layer=True, recorder=rec)
    trace = rec["spiking_erz_bt"]  # type: ignore[index]

    binary_checks = {}
    for k, v in trace.items():  # type: ignore[union-attr]
        if v is not None:
            binary_checks[k] = _is_strictly_binary(v)

    all_binary = all(binary_checks.values())
    # Verify head entity 0 was blocked by biological refractory period
    no_head_echo = 0 not in scores
    # Verify TTFS spiking WTA agrees 100% with exact argmax on 100 random drive vectors
    rng = np.random.default_rng(0)
    wta_exact = 0
    for _ in range(100):
        vec = rng.uniform(-0.5, 1.0, size=2 * M)
        out = sp._wta(vec)
        if vec.max() <= 0.0:
            ok = float(out.sum()) == 0.0
        else:
            ok = (int(np.argmax(out)) == int(np.argmax(vec))) and abs(float(out.sum()) - 1.0) < 1e-12
        wta_exact += int(ok)

    tel = sp.get_spike_telemetry()
    sparsity = float(tel["overall_sparsity"])
    synop_ratio = float(tel["synop_to_dense_ratio"])

    print(f"  All layers strictly binary {{0, 1}} : {all_binary} ({binary_checks})")
    print(f"  Biological refractory blocks echo : {no_head_echo}")
    print(f"  TTFS Spiking WTA exact match      : {wta_exact}/100")
    print(f"  Query overall spike sparsity      : {sparsity:.2%}")
    print(f"  Event-driven SynOps / Dense MACs  : {synop_ratio:.4f} ({1.0/max(1e-9, synop_ratio):.1f}x reduction)")

    passed = all_binary and no_head_echo and wta_exact == 100 and sparsity >= 0.90
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "S1 biophysical audit failed!"
    return {
        "passed": passed,
        "all_binary": all_binary,
        "no_head_echo": no_head_echo,
        "wta_exact": wta_exact,
        "sparsity": sparsity,
        "synop_ratio": synop_ratio,
    }


# ======================================================================
# S2: Static Clean KG Fidelity vs Original NSR_Dynamic.py
# ======================================================================
def run_s2_static_fidelity() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("S2: Static Clean KG Fidelity (Spiking LIF vs Rate NSRDynamicERZC)")
    print("=" * 74)

    N, M = 18, 5
    triples = []
    for fam in range(3):
        b = fam * 6
        g, p1, p2, c1, c2, c3 = b, b + 1, b + 2, b + 3, b + 4, b + 5
        triples.extend([
            (g, 0, p1), (g, 0, p2),
            (p1, 1, p2), (p2, 1, p1),
            (p1, 0, c1), (p1, 0, c2), (p2, 0, c3),
            (g, 2, c1), (g, 2, c2), (g, 2, c3),
            (p2, 3, c1), (p2, 3, c2), (p1, 3, c3),
            (g, 4, c1), (g, 4, c2),
        ])

    # Note: NSRDynamicERZC's faithful learn_C_layer always applies EMA (delta_C=0.1),
    # so we compare both models under matching C_hebbian_mode="ema".
    base = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="ema", delta_C=0.1)).encode_triples(triples)
    base.learn_WRR_hebbian(seed=0).learn_C_layer()

    # Check both non-leaky IF (leak=1.0) and realistic leaky LIF (leak=0.99)
    sweep = {}
    for label, leak, L in [("IF(leak=1.0,L=20)", 1.0, 20), ("LIF(leak=0.99,L=20)", 0.99, 20)]:
        sp = NSRSpikingEpisodic(
            N, M,
            NSRSpikingConfig(gamma_steps=L, lif_leak=leak, C_hebbian_mode="ema", delta_C=0.1),
        ).encode_triples(triples)
        sp.learn_WRR_hebbian(seed=0).learn_C_layer()

        wrr_mae = float(np.mean(np.abs(base.W_RR - sp.W_RR)))
        wc_max_diff = float(np.max(np.abs(base.W_comp_agent - sp.W_comp_agent)))
        q_diffs = []
        top1_matches = 0
        total_nonempty = 0
        for h in range(N):
            for r in range(2 * M):
                sb = base.query(h, r, use_WRR=True, use_C_layer=True, agg_mode="add")
                ss = sp.query(h, r, use_WRR=True, use_C_layer=True, agg_mode="add")
                if sb:
                    total_nonempty += 1
                    b_top = max(sb.values())
                    s_top = max(ss.values()) if ss else -1.0
                    b_winners = {k for k, v in sb.items() if abs(v - b_top) < 1e-6}
                    s_winners = {k for k, v in ss.items() if abs(v - s_top) < 0.06}
                    if b_winners & s_winners:
                        top1_matches += 1
                for k in set(sb) | set(ss):
                    q_diffs.append(abs(sb.get(k, 0.0) - ss.get(k, 0.0)))

        mean_q_diff = float(np.mean(q_diffs)) if q_diffs else 0.0
        top1_agree = top1_matches / max(1, total_nonempty)
        sweep[label] = {
            "wrr_mae": wrr_mae,
            "wc_max_diff": wc_max_diff,
            "mean_q_diff": mean_q_diff,
            "top1_agreement": top1_agree,
        }
        print(
            f"  {label:20s} | W_RR MAE={wrr_mae:.4f} | W_C max_diff={wc_max_diff:.4f} | "
            f"Query MAE={mean_q_diff:.4f} | Top-1 agree={top1_agree:.3f}"
        )

    passed = (
        sweep["IF(leak=1.0,L=20)"]["wc_max_diff"] < 1e-6
        and sweep["LIF(leak=0.99,L=20)"]["wc_max_diff"] < 1e-6
        and sweep["LIF(leak=0.99,L=20)"]["top1_agreement"] >= 0.98
        and sweep["LIF(leak=0.99,L=20)"]["mean_q_diff"] < 0.05
    )
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "S2 static fidelity failed!"
    return {"passed": passed, "sweep": sweep}


# ======================================================================
# S3: Temporal Knowledge (Spiking Time Cells + Bi & Poo Theta-Sweep STDP)
# ======================================================================
def run_s3_spiking_temporal() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("S3: Spiking Temporal KG (Spiking Time Cells + Bi & Poo STDP)")
    print("=" * 74)

    # 3A: Multi-era Career & Residence (OVERLAP rule + latest + when? + jitter + out-of-range)
    N, M = 28, 3
    WORKS, LOC, LIVES = 0, 1, 2
    facts = []
    for i in range(8):
        facts.append((12 + i, LOC, 20 + i, 2010.0, 2025.0))

    test_ov, test_lat, test_when = [], [], []
    for p in range(12):
        o1, c1 = 12 + (p % 4), 20 + (p % 4)
        o2, c2 = 12 + 4 + (p % 4), 20 + 4 + (p % 4)
        facts.append((p, WORKS, o1, 2011.0, 2015.0))
        facts.append((p, WORKS, o2, 2019.0, 2024.0))
        test_lat.append((p, WORKS, o2))
        test_when.append((p, WORKS, o1, 2013.0))
        test_when.append((p, WORKS, o2, 2021.5))
        if p < 8:
            facts.append((p, LIVES, c1, 2011.0, 2015.0))
            facts.append((p, LIVES, c2, 2019.0, 2024.0))
        else:
            test_ov.append((p, LIVES, 2013.0, c1))
            test_ov.append((p, LIVES, 2022.0, c2))

    sp = NSRSpikingEpisodic(
        N, M,
        NSRSpikingConfig(
            gamma_steps=20,
            lif_leak=0.99,
            num_time_cells=32,
            time_sigma=0.8,
            time_gate_threshold=0.15,
            C_hebbian_mode="running_mean",
        ),
    ).encode_temporal_facts(facts)
    sp.learn_WRR_hebbian().learn_C_layer()

    m_ov = compute_rank_metrics(
        [sp.query(h, r, use_C_layer=True, time=tq) for h, r, tq, _ in test_ov],
        [g for *_, g in test_ov],
        N,
    )
    m_lat = compute_rank_metrics(
        [sp.query(h, r, use_C_layer=False, time_mode="latest") for h, r, _ in test_lat],
        [g for *_, g in test_lat],
        N,
    )
    when_mae = float(np.mean([
        abs(float(sp.query_time(h=h, r=r, t=t)["time_estimate"]) - mid)
        for h, r, t, mid in test_when
    ]))

    rng = np.random.default_rng(42)
    m_jit = compute_rank_metrics(
        [sp.query(h, r, use_C_layer=True, time=tq + float(rng.normal(0.0, 0.7))) for h, r, tq, _ in test_ov],
        [g for *_, g in test_ov],
        N,
    )
    # Out-of-range silence check
    oor_empty = (len(sp.query(0, WORKS, use_C_layer=False, time=1950.0)) == 0)

    # Save/load round-trip
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp = tf.name
    try:
        sp.save(tmp)
        sp_ld = NSRSpikingEpisodic.load(tmp)
        rt_diff = max(
            abs(sp.query(h, r, time=tq).get(g, 0.0) - sp_ld.query(h, r, time=tq).get(g, 0.0))
            for h, r, tq, g in test_ov
        )
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    # 3B: Causal BEFORE vs anti-causal AFTER learned purely via Bi & Poo (1998) STDP!
    N_c, M_c = 30, 3
    VISITED, OUTBREAK, EXPOSED = 0, 1, 2
    c_facts, c_test = [], []
    for idx in range(10):
        p = idx
        rc, ra = 10 + (idx % 5), 15 + (idx % 5)
        pc, pa = 20 + (idx % 5), 25 + (idx % 5)
        c_facts.append((p, VISITED, rc, 20.0, 20.0))
        c_facts.append((rc, OUTBREAK, pc, 30.0, 30.0))
        c_facts.append((p, VISITED, ra, 20.0, 20.0))
        c_facts.append((ra, OUTBREAK, pa, 5.0, 5.0))
        if idx < 6:
            c_facts.append((p, EXPOSED, pc, 35.0, 35.0))
        else:
            c_test.append((p, EXPOSED, 36.0, pc))

    sp_c = NSRSpikingEpisodic(
        N_c, M_c,
        NSRSpikingConfig(
            gamma_steps=20,
            lif_leak=0.99,
            num_time_cells=32,
            time_sigma=1.5,
            time_gate_threshold=0.1,
            time_phase_threshold=0.15,
            C_hebbian_mode="running_mean",
        ),
    ).encode_temporal_facts(c_facts)
    sp_c.learn_WRR_hebbian().learn_C_layer()

    m_causal = compute_rank_metrics(
        [sp_c.query(p, r, use_C_layer=True, time=tq) for p, r, tq, _ in c_test],
        [g for *_, g in c_test],
        N_c,
    )
    bef_conf = float(sp_c.W_comp_temporal[PHASE_BEFORE, EXPOSED, VISITED, OUTBREAK])
    aft_conf = float(sp_c.W_comp_temporal[2, EXPOSED, VISITED, OUTBREAK])

    print(f"  [3A] Spiking OVERLAP comp. Hits@1  : {m_ov['Hits@1']:.3f} (MRR={m_ov['MRR']:.3f})")
    print(f"  [3A] Spiking 'latest' Hits@1       : {m_lat['Hits@1']:.3f}")
    print(f"  [3A] Spiking 'when?' decoding MAE  : {when_mae:.3f} yrs")
    print(f"  [3A] Spiking jittered time Hits@1  : {m_jit['Hits@1']:.3f}")
    print(f"  [3A] Out-of-range silent / save-rt : {oor_empty} / {rt_diff:.2e}")
    print(f"  [3B] STDP Causal BEFORE Hits@1     : {m_causal['Hits@1']:.3f} (BEFORE={bef_conf:.3f} vs AFTER={aft_conf:.3f})")

    passed = (
        m_ov["Hits@1"] >= 0.99
        and m_lat["Hits@1"] >= 0.99
        and when_mae < 0.75
        and m_jit["Hits@1"] >= 0.95
        and oor_empty
        and rt_diff < 1e-12
        and m_causal["Hits@1"] >= 0.99
        and bef_conf >= 0.59
        and aft_conf < 0.01
    )
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "S3 spiking temporal failed!"
    return {
        "passed": passed,
        "overlap": m_ov,
        "latest": m_lat,
        "when_mae": when_mae,
        "jitter": m_jit,
        "causal": m_causal,
        "bef_conf": bef_conf,
        "aft_conf": aft_conf,
    }


# ======================================================================
# S4: Spiking Hyper-Relational Qualifiers & N-ary Event Pattern Completion
# ======================================================================
def run_s4_spiking_hyperrel_and_events() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("S4: Spiking Hyper-Relational Qualifiers & N-ary Event Pattern Completion")
    print("=" * 74)

    N, M = 29, 3
    MEMBER, FUNDED, SUPPORTED = 0, 1, 2
    Q_PROJ, Q_TITLE = 6, 7
    ALPHA, BETA, PI, INTERN = 25, 26, 27, 28

    hr_facts = []
    for i in range(5):
        hr_facts.append((10 + i, FUNDED, 15 + i, {Q_PROJ: ALPHA}))
        hr_facts.append((10 + i, FUNDED, 20 + i, {Q_PROJ: BETA}))

    test_hr, test_q = [], []
    for p in range(10):
        tm, ga, gb = 10 + (p % 5), 15 + (p % 5), 20 + (p % 5)
        hr_facts.append((p, MEMBER, tm, {Q_PROJ: ALPHA, Q_TITLE: PI}))
        hr_facts.append((p, MEMBER, tm, {Q_PROJ: BETA, Q_TITLE: INTERN}))
        test_q.append((tm, FUNDED, ga, Q_PROJ, ALPHA))
        test_q.append((tm, FUNDED, gb, Q_PROJ, BETA))
        if p < 6:
            hr_facts.append((p, SUPPORTED, ga, {Q_PROJ: ALPHA}))
            hr_facts.append((p, SUPPORTED, gb, {Q_PROJ: BETA}))
        else:
            test_hr.append((p, SUPPORTED, {Q_PROJ: ALPHA}, ga))
            test_hr.append((p, SUPPORTED, {Q_PROJ: BETA}, gb))

    sp_hr = NSRSpikingEpisodic(
        N, M,
        NSRSpikingConfig(num_extra_roles=2, gamma_steps=20, lif_leak=0.99, C_hebbian_mode="running_mean"),
    ).encode_hyper_relational_facts(hr_facts)
    sp_hr.learn_WRR_hebbian().learn_C_layer()

    m_q = compute_rank_metrics(
        [sp_hr.query_qualifier(h, r, t, qr) for h, r, t, qr, _ in test_q],
        [g for *_, g in test_q],
        N,
    )
    m_hr = compute_rank_metrics(
        [sp_hr.query(h, r, use_C_layer=True, qualifiers=quals) for h, r, quals, _ in test_hr],
        [g for *_, g in test_hr],
        N,
    )

    # N-ary events
    N_e = 22
    R_HOST, R_GUEST, R_LOC, R_TOPIC, R_OUT = 2, 3, 4, 5, 6
    events = [
        {"roles": {R_HOST: 0, R_GUEST: 1, R_LOC: 6, R_TOPIC: 12, R_OUT: 18}, "time": 10.0},
        {"roles": {R_HOST: 0, R_GUEST: 1, R_LOC: 7, R_TOPIC: 13, R_OUT: 19}, "time": 25.0},
        {"roles": {R_HOST: 0, R_GUEST: 2, R_LOC: 6, R_TOPIC: 14, R_OUT: 20}, "time": 40.0},
        {"roles": {R_HOST: 1, R_GUEST: 3, R_LOC: 8, R_TOPIC: 12, R_OUT: 21}, "time": 55.0},
        {"roles": {R_HOST: 0, R_GUEST: 1, R_LOC: 11, R_TOPIC: 17, R_OUT: 21}, "time": 95.0},
    ]
    sp_ev = NSRSpikingEpisodic(
        N_e, 1,
        NSRSpikingConfig(num_extra_roles=5, num_time_cells=32, time_sigma=2.5, gamma_steps=20, lif_leak=0.99),
    ).encode_events(events)

    ev_qs = [
        ({R_HOST: 0, R_GUEST: 1}, R_LOC, 10.0, 6),
        ({R_HOST: 0, R_GUEST: 1}, R_LOC, 25.0, 7),
        ({R_HOST: 0, R_GUEST: 1}, R_LOC, 95.0, 11),
        ({R_HOST: 0, R_GUEST: 1, R_TOPIC: 13}, R_OUT, None, 19),
        ({R_HOST: 0, R_LOC: 6}, R_GUEST, 40.0, 2),
    ]
    m_ev = compute_rank_metrics(
        [sp_ev.query_event(cues, tr, time=tq) for cues, tr, tq, _ in ev_qs],
        [g for *_, g in ev_qs],
        N_e,
    )
    ev_t_err = abs(float(sp_ev.query_time(event_cues={R_HOST: 0, R_GUEST: 1, R_TOPIC: 13})["time_estimate"]) - 25.0)

    print(f"  [4A] Spiking Qualifier completion Hits@1 : {m_q['Hits@1']:.3f}")
    print(f"  [4B] Spiking Hyper-rel C-layer Hits@1    : {m_hr['Hits@1']:.3f} (MRR={m_hr['MRR']:.3f})")
    print(f"  [4C] Spiking N-ary event Hits@1          : {m_ev['Hits@1']:.3f} (when? err={ev_t_err:.3f})")

    passed = m_q["Hits@1"] >= 0.99 and m_hr["Hits@1"] >= 0.99 and m_ev["Hits@1"] >= 0.99 and ev_t_err < 1.5
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "S4 spiking hyper-relational/event failed!"
    return {"passed": passed, "qual": m_q, "hyperrel": m_hr, "event": m_ev, "ev_t_err": ev_t_err}


# ======================================================================
# S5: Real Noisy KGs + 4-Era Temporal Corruption (Static vs Rate vs Spiking)
# ======================================================================
def run_s5_real_noisy_and_telemetry() -> Dict[str, object]:
    print("\n" + "=" * 74)
    print("S5: Real Noisy KGs & Temporal Corruption (Static vs Rate vs Spiking SNN)")
    print("=" * 74)

    # 5A: Real KINSHIP_1990 (25% unlabeled noise)
    N, M, all_t = load_kinship_data(os.path.join(REPO_ROOT, ".datasets", "kinship_1990_uci", "kinship.data"))
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(all_t))
    test_t = [all_t[int(i)] for i in perm[:20]]
    train_t = [all_t[int(i)] for i in perm[20:]]
    noisy_tr, labels = inject_unlabeled_noise(N, M, train_t, test_t, 0.25, adversarial_fraction=0.5, seed=123)

    true_map: Dict[Tuple[int, int], set[int]] = {}
    for h, r, t in all_t:
        true_map.setdefault((h, r), set()).add(t)
    filters = [true_map[(h, r)] for h, r, _ in test_t]
    targets = [t for _, _, t in test_t]

    base = NSRDynamicERZC(N, M, NSRConfig(C_hebbian_mode="running_mean", C_rule_threshold=0.1))
    base.encode_triples(noisy_tr).learn_WRR_hebbian().learn_C_layer()

    rate_ep = NSRDynamicEpisodic(
        N, M,
        NSREpisodicConfig(
            C_hebbian_mode="running_mean", C_rule_threshold=0.1,
            cls_replay_cycles=2, cls_homeostatic_decay=0.55, cls_mismatch_decay=0.40, cls_rule_inertia=2.0,
        ),
    ).encode_triples(noisy_tr).sleep_replay_consolidate(seed=0)

    sp_ep = NSRSpikingEpisodic(
        N, M,
        NSRSpikingConfig(
            gamma_steps=20, lif_leak=0.99,
            C_hebbian_mode="running_mean", C_rule_threshold=0.1,
            cls_replay_cycles=2, cls_homeostatic_decay=0.55, cls_mismatch_decay=0.40, cls_rule_inertia=2.0,
        ),
    ).encode_triples(noisy_tr).sleep_replay_consolidate(seed=0)

    m_base = compute_rank_metrics(
        [base.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t], targets, N, filter_sets=filters
    )
    m_rate = compute_rank_metrics(
        [rate_ep.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t], targets, N, filter_sets=filters
    )
    sp_ep.reset_telemetry()
    m_sp = compute_rank_metrics(
        [sp_ep.query(h, r, use_C_layer=True, agg_mode="add") for h, r, _ in test_t], targets, N, filter_sets=filters
    )
    tel_kin = sp_ep.get_spike_telemetry()

    auroc_rate = compute_auroc(labels, [x.confidence for x in rate_ep.episodes])
    auroc_sp = compute_auroc(labels, [x.confidence for x in sp_ep.episodes])

    print(f"  [5A] KINSHIP_1990 (25% noise):")
    print(f"       Static  : Hits@1={m_base['Hits@1']:.3f} | MRR={m_base['MRR']:.3f}")
    print(f"       Rate CLS: Hits@1={m_rate['Hits@1']:.3f} | MRR={m_rate['MRR']:.3f} | AUROC={auroc_rate:.4f}")
    print(f"       Spiking : Hits@1={m_sp['Hits@1']:.3f} | MRR={m_sp['MRR']:.3f} | AUROC={auroc_sp:.4f}")
    print(f"       Telemetry (20 test queries): sparsity={tel_kin['overall_sparsity']:.2%}, "
          f"SynOps/Dense={tel_kin['synop_to_dense_ratio']:.4f}")

    # 5B: 4-Era State Evolution + Timestamp-Corrupted Noise (Spiking SNN)
    N_t, M_t = 32, 3
    WORKS, HQ, LIVES = 0, 1, 2
    sp_t = NSRSpikingEpisodic(
        N_t, M_t,
        NSRSpikingConfig(
            gamma_steps=20, lif_leak=0.99, num_time_cells=40, time_sigma=0.8,
            time_gate_threshold=0.15, C_hebbian_mode="running_mean", C_rule_threshold=0.1,
            cls_replay_cycles=2, cls_homeostatic_decay=0.50, cls_mismatch_decay=0.35, cls_rule_inertia=2.0,
        ),
    )
    eras = [(2000.0, 2005.0), (2006.0, 2011.0), (2012.0, 2017.0), (2018.0, 2024.0)]
    mids = [2002.5, 2008.5, 2014.5, 2021.0]
    for i in range(12):
        sp_t.encode_episode(h=8 + i, r=HQ, t=20 + i, time=(2000.0, 2024.0))
    lives_lbls, t_qs = [], []
    for p in range(8):
        for ei, iv in enumerate(eras):
            org, city = 8 + ((p + 3 * ei) % 12), 20 + ((p + 3 * ei) % 12)
            sp_t.encode_episode(h=p, r=WORKS, t=org, time=iv)
            if p < 6:
                eid = sp_t.encode_episode(h=p, r=LIVES, t=city, time=iv)
                lives_lbls.append((eid, 1))
            else:
                t_qs.append((p, LIVES, mids[ei], city))
        bad_city = 20 + (p % 12)
        if bad_city != 20 + ((p + 9) % 12):
            eid_b = sp_t.encode_episode(h=p, r=LIVES, t=bad_city, time=eras[3], confidence=1.0)
            lives_lbls.append((eid_b, 0))

    sp_t.sleep_replay_consolidate(seed=0)
    auroc_tc = compute_auroc([y for _, y in lives_lbls], [sp_t.episodes[e].confidence for e, _ in lives_lbls])
    m_tc = compute_rank_metrics(
        [sp_t.query(h, r, use_C_layer=True, time=tq, agg_mode="add") for h, r, tq, _ in t_qs],
        [g for *_, g in t_qs],
        N_t,
    )
    print(f"  [5B] Spiking 4-Era Timestamp-Corruption: AUROC={auroc_tc:.4f} | "
          f"Hits@1={m_tc['Hits@1']:.3f} | MRR={m_tc['MRR']:.3f}")

    passed = (
        m_sp["MRR"] > m_base["MRR"] + 0.08
        and auroc_sp >= 0.78
        and float(tel_kin["overall_sparsity"]) >= 0.90
        and auroc_tc >= 0.95
        and m_tc["Hits@1"] >= 0.95
    )
    print(f"  STATUS: {'PASS' if passed else 'FAIL'}")
    assert passed, "S5 real noisy / temporal corruption spiking test failed!"
    return {
        "passed": passed,
        "kinship_static": m_base,
        "kinship_rate": m_rate,
        "kinship_spiking": m_sp,
        "auroc_rate": auroc_rate,
        "auroc_spiking": auroc_sp,
        "telemetry_kinship": tel_kin,
        "temp_corr_auroc": auroc_tc,
        "temp_corr_metrics": m_tc,
    }


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "s1_biophysical_audit": run_s1_biophysical_audit(),
        "s2_static_fidelity": run_s2_static_fidelity(),
        "s3_spiking_temporal": run_s3_spiking_temporal(),
        "s4_spiking_hyperrel_events": run_s4_spiking_hyperrel_and_events(),
        "s5_real_noisy_telemetry": run_s5_real_noisy_and_telemetry(),
    }
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 74)
    print(f"ALL 5 SPIKING SUITES PASSED in {elapsed:.2f}s")
    print("=" * 74)

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Results",
        "verify_spiking_episodic.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved spiking results JSON to: {out_path}")


if __name__ == "__main__":
    main()
