"""Channel features of the faithful-dynamics NSR for learned score aggregation (paper Eq. 8).

The dynamical model scores a candidate tail with two channels today: the direct ERZ readout (with
``W_RR``) and, for every rule that passed the 3-step WTA, the best two-hop path over the real
ERZ(W_RR off) readout graph, aggregated with ``max`` or ``add``. The paper's Eq. (8) names both
aggregation rules and notes that ``sum`` pools convergent evidence while ``max`` does not. This module
computes, per query, the *raw* channel features of the top candidates so that a combination of the
channels can be fitted on the validation split only:

* ``direct``   - real 5-step ERZ readout with W_RR (max over the query relation and its active
                 recurrence neighbours), the model's existing direct score;
* ``wrr``      - the ``W_RR`` channel alone (contribution of relations equivalent to the query
                 relation, without the query relation itself);
* ``c2max``    - best WTA-verified two-hop path (the model's existing compositional score);
* ``c2sum``    - sum of the confidence of all WTA-verified two-hop paths (convergent evidence);
* ``c2n``      - number of such paths;
* ``c3max`` / ``c3sum`` - three-hop channels: a three-hop chain is a WTA-verified rule followed by one
                 more real ERZ step (``r_i -> r_j`` then any relation). They are only computed when a
                 3-hop rule bank is available (see ``compute_channel_features``);
* ``se``        - structural-equivalence similarity between the head and the candidate (see
                 ``_structural_equivalence``); only computed with ``use_se=True``.

All channels come from the real neural dynamics: the readout graph is produced by the T-step ERZ
equations, and the rules are the ones the 3-step WTA keeps. Nothing is looked up in a table of
co-occurrence statistics.

Scores of a candidate ``t`` for query ``(h, r)`` are combined as (paper Eq. 8 generalised to channels):

    S(t) = w_direct * direct + w_wrr * wrr + w_c2max * c2max
           + w_c2sum * log1p(alpha_2 * c2sum) + w_c3max * c3max + w_c3sum * log1p(alpha_3 * c3sum)
           + w_se * se(h, t) + w_pop * pop(t)

``pop`` is log1p(in-degree), a non-structural prior that is kept as a separate channel so that its
weight can be set to zero. ``se`` is the structural-equivalence similarity (cosine of the per-relation
out-degree vectors of the head and the candidate over the readout graph); it ignores the queried
relation, so it is a head-specific prior and is off by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from NSR_Dynamic_Scalable import NSRConfig, NSRDynamicERZC

Triple = Tuple[int, int, int]

CHANNELS = ("direct", "wrr", "c2max", "c2sum", "c2n", "c3max", "c3sum", "pop", "se")
CHANNEL_INDEX = {c: j for j, c in enumerate(CHANNELS)}


@dataclass
class ChannelFeatures:
    """Sparse channel features of a set of queries.

    ``cand[b]`` lists the candidate tails of query ``b`` and ``feat[b]`` is the ``(n_cand, C)`` float64
    matrix with one column per entry of ``CHANNELS``.
    """

    h: np.ndarray  # (B,) int32
    r: np.ndarray  # (B,) int32
    cand: List[np.ndarray]  # per query: sorted int32 candidate entities
    feat: List[np.ndarray]  # per query: (n_cand, len(CHANNELS)) float64
    n_rules: int = 0
    n_rules_3hop: int = 0
    seconds: float = 0.0
    # popularity prior over ALL entities: sorted distinct values and, for each, how many entities
    # have a larger value. Kept for diagnostics; the evaluation ranks the entities outside the
    # candidate sets through ``pop_all`` directly.
    pop_values: Optional[np.ndarray] = None  # ascending distinct values of pop(e)
    pop_count_above: Optional[np.ndarray] = None  # #entities with pop(e) > pop_values[i]
    pop_count: Optional[np.ndarray] = None  # #entities with pop(e) == pop_values[i]
    pop_all: Optional[np.ndarray] = None  # (N,) float64 popularity of every entity
    n_entities: int = 0

    def column(self, name: str) -> List[np.ndarray]:
        return [f[:, CHANNEL_INDEX[name]] for f in self.feat]


def _readout_graph(model: NSRDynamicERZC) -> Dict[Tuple[int, int], np.ndarray]:
    """ERZ(W_RR off) readout graph {(u, r): sorted targets}, from the model's GPU CSR."""
    ip = model._d_erz_ent_rel_indptr.cpu().numpy()
    ids = model._d_erz_ent_rel_ids.cpu().numpy()
    tp = model._d_erz_ent_rel_tgt_indptr.cpu().numpy()
    tg = model._d_erz_ent_rel_tgts.cpu().numpy()
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for u in range(model.N):
        for s in range(int(ip[u]), int(ip[u + 1])):
            out[(u, int(ids[s]))] = tg[int(tp[s]):int(tp[s + 1])]
    return out


def _three_hop_rules(model: NSRDynamicERZC, rules3: Sequence[Tuple[int, int, int, int, float]]) -> Dict[int, List[Tuple[int, int, int, float]]]:
    """Group externally discovered three-hop rules by consequent.

    ``rules3`` holds ``(r_k, r_1, r_2, r_3, confidence)`` rows. The dynamical model has no three-hop
    C layer of its own, so the rules come from the repository's 3-hop discovery
    (``NSR_Scalable_GPU.learn_C_3hop_layer``); they are executed here over the *real* ERZ readout
    graph, and their weight is fitted on the validation split like every other channel.
    """
    out: Dict[int, List[Tuple[int, int, int, float]]] = {}
    for rk, r1, r2, r3, cf in rules3:
        out.setdefault(int(rk), []).append((int(r1), int(r2), int(r3), float(cf)))
    return out


def _concept_vectors(rd: Dict[Tuple[int, int], np.ndarray], N: int, K: int) -> np.ndarray:
    """Concept matrix ``H`` of the structural-equivalence channel (``N x K``, float64).

    Row ``e`` counts, per relation, how many targets the *real* ERZ readout graph gives to entity ``e``
    (``H[e, r] = |rd[(e, r)]|``). This is the concept vector the repository's static model uses for
    ``Concepts_Fallback`` (``NSR_Simplified_GPU._compute_concepts_similarity_gpu``); here it is built
    from the dynamical model's readout graph so the channel stays tied to the neural dynamics.
    """
    H = np.zeros((N, K), dtype=np.float64)
    for (u, r), arr in rd.items():
        H[u, r] = float(len(arr))
    return H


def _structural_equivalence(cf_feat_rows: List[np.ndarray], cand: List[np.ndarray], H: np.ndarray,
                            heads: np.ndarray) -> None:
    """Fill the ``se`` column: cosine similarity between the head's and the candidate's concept vectors.

    ``S_se(h, v) = <H[h], H[v]> / (|H[h]| |H[v]|)``. It is query-independent (it ignores the queried
    relation), so it is a structural prior of the head entity rather than relational evidence; its
    weight is fitted on the validation split and may come out zero.
    """
    norms = np.sqrt((H * H).sum(axis=1))
    safe = np.where(norms > 0.0, norms, 1.0)
    for b, (ents, f) in enumerate(zip(cand, cf_feat_rows)):
        if len(ents) == 0:
            continue
        h = int(heads[b])
        if norms[h] == 0.0:
            continue
        f[:, CHANNEL_INDEX["se"]] = (H[ents] @ H[h]) / (safe[ents] * norms[h])


def compute_channel_features(
    model: NSRDynamicERZC,
    queries: Sequence[Tuple[int, int]],
    *,
    top_k: int = 4096,
    use_3hop: bool = False,
    rules3: Sequence[Tuple[int, int, int, int, float]] = (),
    use_se: bool = False,
) -> ChannelFeatures:
    """Channel features of the top-``top_k`` candidates of every query.

    A candidate is an entity with at least one structural channel. ``top_k`` defaults to the
    per-query read-out cap of the repository's own evaluation (``ht_cap=4096``): a smaller cap
    drops entities with a positive model score, which then no longer outrank unscored targets and
    inflates the metrics (``diagnostics/check_channel_baseline_vs_model.py`` measures the loss). The evaluation ranks every entity
    of the graph (entities without structural evidence only receive the popularity prior), so the
    target of a query is never added to the candidate set by hand: doing so would place the answer
    among a handful of candidates and inflate the metrics.
    """
    import time

    t0 = time.perf_counter()
    N, K = model.N, model.K
    rd = _readout_graph(model)
    # in-degree over the readout graph, for the popularity prior
    in_deg = np.zeros(N, dtype=np.int64)
    for (u, _r), arr in rd.items():
        in_deg[arr] += 1
    # float64 on purpose: the popularity term must be bit-identical for a candidate (added to its
    # structural score inside score_features) and for an entity outside the candidate set (added to
    # 0.0), otherwise float32 rounding would rank apart entities that must tie.
    pop = np.log1p(in_deg.astype(np.float64))

    model._ensure_wta_verified_csr_gpu(1.0)
    ip = model._d_wta_rk_indptr.cpu().numpy()
    ris = model._d_wta_ri.cpu().numpy()
    rjs = model._d_wta_rj.cpu().numpy()
    cfs = model._d_wta_conf.cpu().numpy()
    rules3 = _three_hop_rules(model, rules3) if use_3hop else {}

    B = len(queries)
    hs = [int(h) for h, _ in queries]
    rs = [int(r) for _, r in queries]
    # direct channel (with W_RR) and W_RR-only channel from the real ERZ dynamics
    direct = model.run_erz_batch_gpu(list(zip(hs, rs)), T=int(model.cfg.T_infer), use_WRR=True)
    no_wrr = model.run_erz_batch_gpu(list(zip(hs, rs)), T=int(model.cfg.T_infer), use_WRR=False)
    # the W_RR channel = readout with W_RR minus the readout of the query relation alone
    cand_out: List[np.ndarray] = []
    feat_out: List[np.ndarray] = []
    C = len(CHANNELS)
    for b in range(B):
        h, r = hs[b], rs[b]
        acc: Dict[int, np.ndarray] = {}

        def row(e: int) -> np.ndarray:
            v = acc.get(e)
            if v is None:
                v = np.zeros(C, dtype=np.float64)
                v[CHANNELS.index("pop")] = pop[e]
                acc[e] = v
            return v

        d = direct[b]
        nw = no_wrr[b]
        for e, s in d.items():
            row(e)[CHANNELS.index("direct")] = s
        for e, s in nw.items():
            row(e)[CHANNELS.index("direct")] = max(row(e)[CHANNELS.index("direct")], s)
            row(e)[CHANNELS.index("wrr")] = max(0.0, d.get(e, 0.0) - s)
        best: Dict[int, float] = {}
        ssum: Dict[int, float] = {}
        cnt: Dict[int, int] = {}
        for i in range(int(ip[r]), int(ip[r + 1])):
            a, bj, c = int(ris[i]), int(rjs[i]), float(cfs[i])
            xs = rd.get((h, a))
            if xs is None:
                continue
            for x in xs.tolist():
                ts = rd.get((x, bj))
                if ts is None:
                    continue
                for v in ts.tolist():
                    if v == h:
                        continue
                    if c > best.get(v, 0.0):
                        best[v] = c
                    ssum[v] = ssum.get(v, 0.0) + c
                    cnt[v] = cnt.get(v, 0) + 1
        best3: Dict[int, float] = {}
        ssum3: Dict[int, float] = {}
        for (a, bj, cl, c) in rules3.get(r, ()):
            xs = rd.get((h, a))
            if xs is None:
                continue
            for x in xs.tolist():
                for y in rd.get((x, bj), ()).tolist():
                    if y == h:
                        continue
                    for v in rd.get((y, cl), ()).tolist():
                        if v == h:
                            continue
                        if c > best3.get(v, 0.0):
                            best3[v] = c
                        ssum3[v] = ssum3.get(v, 0.0) + c
        for v, c in best.items():
            row(v)[CHANNELS.index("c2max")] = c
            row(v)[CHANNELS.index("c2sum")] = ssum[v]
            row(v)[CHANNELS.index("c2n")] = cnt[v]
        for v, c in best3.items():
            row(v)[CHANNELS.index("c3max")] = c
            row(v)[CHANNELS.index("c3sum")] = ssum3[v]
        ents = sorted(acc.keys())
        if len(ents) > top_k:
            # keep the candidates with the strongest structural evidence
            scored = [(max(acc[e][CHANNELS.index("direct")], acc[e][CHANNELS.index("c2max")],
                           acc[e][CHANNELS.index("c3max")], np.log1p(acc[e][CHANNELS.index("c2sum")]) * 0.25), e)
                      for e in ents]
            scored.sort(reverse=True)
            ents = sorted(e for _s, e in scored[:top_k])
        cand_out.append(np.asarray(ents, dtype=np.int32))
        feat_out.append(np.stack([acc[e] for e in ents]) if ents else np.zeros((0, C), dtype=np.float64))

    vals, counts = np.unique(pop, return_counts=True)
    # entities with pop > vals[i]  =  total - cumulative count up to and including vals[i]
    cum = np.cumsum(counts)
    count_above = N - cum
    if use_se:
        _structural_equivalence(feat_out, cand_out, _concept_vectors(rd, N, K), np.asarray(hs, dtype=np.int64))

    return ChannelFeatures(
        h=np.asarray(hs, dtype=np.int32), r=np.asarray(rs, dtype=np.int32),
        cand=cand_out, feat=feat_out, n_rules=int(len(ris)), n_rules_3hop=sum(len(v) for v in rules3.values()),
        seconds=time.perf_counter() - t0,
        pop_values=vals, pop_count_above=count_above, pop_count=counts, pop_all=pop, n_entities=N,
    )


# ----------------------------------------------------------------------------
# Scoring, metrics and fitting
# ----------------------------------------------------------------------------
DEFAULT_WEIGHTS = {
    "w_direct": 1.0, "w_wrr": 0.0, "w_c2max": 1.0, "w_c2sum": 0.0, "alpha_2": 1.0,
    "w_c3max": 0.0, "w_c3sum": 0.0, "alpha_3": 1.0, "w_pop": 0.0, "w_se": 0.0,
    "agg_mode": "max",
}


def score_features(feat: np.ndarray, w: Dict[str, float], agg_mode: str = "max", alpha: float = 1.0) -> np.ndarray:
    """Combine the channel columns of one query into a score per candidate.

    ``agg_mode`` is the paper's Eq. (8) choice for the two existing channels, exactly as the model's
    own query function aggregates them: ``max`` takes the larger of the direct and the best-two-hop
    score, ``add`` adds ``alpha`` times the best-two-hop score to the direct score (``alpha`` is the
    repository's aggregation hyper-parameter, 1.216 on YAGO3-10). The other channels always add.
    """
    if feat.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    col = {c: feat[:, CHANNEL_INDEX[c]].astype(np.float64) for c in CHANNELS}
    if agg_mode == "max":
        base = np.maximum(col["direct"], col["c2max"])
        s = w["w_direct"] * base
    elif agg_mode == "add":
        s = w["w_direct"] * col["direct"] + w["w_c2max"] * float(alpha) * col["c2max"]
    else:
        raise ValueError("agg_mode must be 'max' or 'add'")
    s = s + w["w_wrr"] * col["wrr"]
    s = s + w["w_c2sum"] * np.log1p(w["alpha_2"] * col["c2sum"])
    s = s + w["w_c3max"] * col["c3max"]
    s = s + w["w_c3sum"] * np.log1p(w["alpha_3"] * col["c3sum"])
    s = s + w["w_pop"] * col["pop"]
    s = s + w["w_se"] * col["se"]
    # float64 on purpose: candidates and entities outside the candidate set must agree bit for bit on
    # the popularity term, otherwise entities that should tie are ranked apart by a float32 rounding.
    return s


def evaluate(
    cf: ChannelFeatures, triples: Sequence[Triple], known: Dict[Tuple[int, int], set], N: int,
    w: Dict[str, float], *, agg_mode: str = "max", alpha: float = 1.0, seed: int = 42,
    tie: str = "random",
) -> Dict[str, float]:
    """Filtered tail-prediction metrics of a weight setting on the queries of ``cf``.

    Every entity of the graph takes part in the ranking, as in ``evaluate_filtered_tail`` of
    ``NSR_assistant/evaluate.py``. The structural channels are zero for the entities outside the
    candidate set of a query, so only the popularity prior can give them a non-zero score; those
    entities are counted through the sorted popularity table instead of a dense (N,) score vector.
    Ranking candidates only against each other would be wrong as soon as a channel is non-zero for
    entities without structural evidence.

    ``tie="random"`` reproduces the uniform noise tie-break of ``evaluate.py`` by drawing the
    target's position among its ties. ``tie="index"`` reproduces a deterministic tie-break by
    entity index and exists only to be compared query by query with a dense reference
    implementation (``diagnostics/check_channel_eval.py``).
    """
    rng = np.random.default_rng(seed)
    w_pop = float(w.get("w_pop", 0.0))
    pop_all = cf.pop_all
    ranks: List[float] = []
    for b, (_h, _r, t) in enumerate(triples):
        t = int(t)
        s = score_features(cf.feat[b], w, agg_mode, alpha)
        ents = cf.cand[b]
        filt = known.get((int(cf.h[b]), int(cf.r[b])), set())
        t_pos = np.nonzero(ents == t)[0]
        if t_pos.size:
            t_score = float(s[t_pos[0]])
        else:
            # the target has no structural evidence: only the popularity prior can score it
            t_score = w_pop * float(pop_all[t]) if pop_all is not None else 0.0
        # --- candidates: every candidate except the target and the filtered true tails --------------
        keep = np.array([int(e) != t and int(e) not in filt for e in ents.tolist()], dtype=bool)
        s_keep = s[keep]
        e_keep = ents[keep]
        higher = int(np.count_nonzero(s_keep > t_score + 1e-12))
        ties = int(np.count_nonzero(np.abs(s_keep - t_score) <= 1e-12))
        # --- entities outside the candidate set ---------------------------------------------------
        # Their structural channels are 0, so the popularity prior is their only score. Only those
        # entities are touched (a boolean mask of length N is built once per query, no score vector).
        out_mask = np.ones(N, dtype=bool)
        if len(ents):
            out_mask[ents] = False
        out_mask[t] = False  # the target is never one of its own competitors
        for e in filt:
            out_mask[int(e)] = False
        if w_pop > 0.0 and pop_all is not None:
            o_scores = w_pop * pop_all[out_mask]
            higher += int(np.count_nonzero(o_scores > t_score + 1e-12))
            ties += int(np.count_nonzero(np.abs(o_scores - t_score) <= 1e-12))
        else:
            # every outside entity scores 0 and ties with a target that scores 0
            if t_score <= 1e-12:
                ties += int(np.count_nonzero(out_mask))
        if tie == "index":
            # deterministic tie-break by entity index: a tied entity precedes the target iff its
            # index is lower (the rule of the dense reference in diagnostics/check_channel_eval.py)
            rank = 1 + higher + int(np.count_nonzero(e_keep[np.abs(s_keep - t_score) <= 1e-12] < t))
            if w_pop > 0.0 and pop_all is not None:
                o_idx = np.arange(N)[out_mask]
                rank += int(np.count_nonzero((np.abs(o_scores - t_score) <= 1e-12) & (o_idx < t)))
            elif t_score <= 1e-12:
                rank += int(np.count_nonzero(np.arange(N)[out_mask] < t))
        else:
            # evaluate.py breaks ties by adding uniform(0, 1e-6) noise to every score, so a tied
            # entity precedes the target with probability 1/2. The expected rank of 1/rank is NOT
            # 1/(expected rank), and on FB15k-237 about half of the targets share the last place
            # with thousands of entities, so the tie is drawn at random here instead of being
            # replaced by its mean.
            rank = 1 + higher + int(rng.integers(0, ties + 1))
        ranks.append(float(rank))
    arr = np.asarray(ranks, dtype=np.float64)
    return {
        "MRR": float((1.0 / arr).mean()),
        "Hits@1": float(100.0 * np.mean(arr <= 1)),
        "Hits@3": float(100.0 * np.mean(arr <= 3)),
        "Hits@10": float(100.0 * np.mean(arr <= 10)),
        "n_eval": int(len(arr)),
    }


def fit_weights(
    cf: ChannelFeatures, triples: Sequence[Triple], known: Dict[Tuple[int, int], set], N: int,
    *, agg_mode: str = "max", alpha: float = 1.0, n_trials: int = 100, seed: int = 42, verbose: bool = False,
    with_pop: bool = False, with_se: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Fit the channel weights on the validation split with Optuna (maximise MRR).

    Only the validation queries passed in ``cf`` are used; the test split is never touched here.
    ``with_pop`` decides whether the non-structural popularity prior takes part in the search,
    ``with_se`` whether the query-independent structural-equivalence channel does; the weights of
    the three-hop channels are only searched when ``cf`` contains three-hop features.
    """
    import optuna

    base = dict(DEFAULT_WEIGHTS, agg_mode=agg_mode)
    best = {"value": -1.0, "params": dict(base)}
    has_3hop = cf.n_rules_3hop > 0

    def objective(trial: "optuna.trial.Trial") -> float:
        w = dict(base)
        w["w_direct"] = trial.suggest_float("w_direct", 0.0, 2.0)
        w["w_wrr"] = trial.suggest_float("w_wrr", 0.0, 2.0)
        w["w_c2max"] = trial.suggest_float("w_c2max", 0.0, 2.0)
        w["w_c2sum"] = trial.suggest_float("w_c2sum", 0.0, 2.0)
        w["alpha_2"] = trial.suggest_float("alpha_2", 0.25, 4.0, log=True)
        if has_3hop:
            w["w_c3max"] = trial.suggest_float("w_c3max", 0.0, 1.0)
            w["w_c3sum"] = trial.suggest_float("w_c3sum", 0.0, 1.0)
            w["alpha_3"] = trial.suggest_float("alpha_3", 0.25, 4.0, log=True)
        if with_pop:
            w["w_pop"] = trial.suggest_float("w_pop", 0.0, 0.5)
        if with_se:
            w["w_se"] = trial.suggest_float("w_se", 0.0, 1.0)
        m = evaluate(cf, triples, known, N, w, agg_mode=agg_mode, alpha=alpha, seed=seed)
        if m["MRR"] > best["value"]:
            best["value"] = m["MRR"]
            best["params"] = dict(w)
        return m["MRR"]

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    if verbose:
        print(f"  best validation MRR {best['value']:.4f} with {best['params']}")
    return best["params"], {"valid_MRR": best["value"]}
