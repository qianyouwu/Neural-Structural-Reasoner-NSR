"""Evaluation utilities (strict filtered-tail ranking & memory accounting)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np
from scipy import sparse as sp

Triple = Tuple[int, int, int]


def build_filter_known(*splits: Iterable[Triple]) -> Dict[Tuple[int, int], Set[int]]:
    known: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for split in splits:
        for h, r, t in split:
            known[(int(h), int(r))].add(int(t))
    return known


def evaluate_filtered_tail(
    model: Any,
    triples: Sequence[Triple],
    filter_known: Mapping[Tuple[int, int], Set[int]],
    *,
    query_kwargs: Mapping[str, Any] | None = None,
) -> Dict[str, float]:
    """Deterministic filtered-tail ranking using realistic (expected) tie rank.

    rank = 1 + #{e : score(e) > score(t)} + 0.5 * #{e != t : score(e) == score(t)}
    This equals the exact expectation of random tie-breaking with zero seed noise.
    """
    if not triples:
        return {"MR": 0.0, "MRR": 0.0, "Hits@1": 0.0, "Hits@3": 0.0, "Hits@10": 0.0, "n_eval": 0}

    kwargs = dict(query_kwargs or {})
    N = int(model.N)
    scores_arr = np.zeros(N, dtype=np.float64)
    ranks: List[float] = []
    nonzero_target_hits = 0

    for h, r, t in triples:
        h_i, r_i, t_i = int(h), int(r), int(t)
        scores = model.query(h_i, r_i, **kwargs)
        scores_arr.fill(0.0)
        if isinstance(scores, np.ndarray):
            scores_arr[:] = scores
        else:
            for e, val in scores.items():
                scores_arr[int(e)] = float(val)

        if scores_arr[t_i] > 1e-12:
            nonzero_target_hits += 1

        # Filter other known true tails (and never mask target t_i itself)
        for known_t in filter_known.get((h_i, r_i), ()):
            if known_t != t_i:
                scores_arr[known_t] = -np.inf

        target_score = scores_arr[t_i]
        eps = 1e-12
        higher = int(np.count_nonzero(scores_arr > target_score + eps))
        ties = int(np.count_nonzero(np.abs(scores_arr - target_score) <= eps)) - 1
        ties = max(0, ties)
        rank = 1.0 + higher + 0.5 * ties
        ranks.append(rank)

    rank_arr = np.asarray(ranks, dtype=np.float64)
    return {
        "MR": float(rank_arr.mean()),
        "MRR": float((1.0 / rank_arr).mean()),
        "Hits@1": float(100.0 * np.mean(rank_arr <= 1.0 + 1e-9)),
        "Hits@3": float(100.0 * np.mean(rank_arr <= 3.0 + 1e-9)),
        "Hits@10": float(100.0 * np.mean(rank_arr <= 10.0 + 1e-9)),
        "nonzero_coverage": float(100.0 * nonzero_target_hits / len(ranks)),
        "n_eval": int(len(ranks)),
    }


def _csr_bytes(mat: sp.spmatrix | None) -> int:
    if mat is None:
        return 0
    mat = mat.tocsr()
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def compute_model_memory(model: Any) -> Dict[str, Any]:
    """Compute transparent parameter & memory footprint breakdown in bytes."""
    N = int(model.N)
    R = int(2 * model.M)

    w_rr_bytes = int(model.W_RR.nbytes) if hasattr(model, "W_RR") else 0
    w_cc_bytes = int(model.W_comp_agent.nbytes) if hasattr(model, "W_comp_agent") else 0

    cls_name = type(model).__name__
    if cls_name == "NSRBaseline":
        lz_state_neurons = N * R
        lz_state_bytes = lz_state_neurons * 8  # float64 state X_Z
        w_ez_bytes = _csr_bytes(model.W_EZ)
        w_zr_bytes = _csr_bytes(model.W_ZR)
        w_zz_bytes = _csr_bytes(model.W_ZZ)
        lz_param_bytes = w_ez_bytes + w_zr_bytes + w_zz_bytes
        return {
            "model": cls_name,
            "lz_neurons": lz_state_neurons,
            "compression_ratio": 1.0,
            "lz_state_bytes": lz_state_bytes,
            "lz_param_bytes": lz_param_bytes,
            "rule_bytes": w_rr_bytes + w_cc_bytes,
            "total_bytes": lz_state_bytes + lz_param_bytes + w_rr_bytes + w_cc_bytes,
        }

    if cls_name == "SDMNSR":
        D = int(model.D)
        lz_state_neurons = D * R
        lz_state_bytes = lz_state_neurons * 8
        phi_bytes = _csr_bytes(model.Phi_csr) if model.Phi_csr is not None else int(model.Phi.nbytes)
        m_bytes = int(model.M_rel.nbytes) if model.M_rel is not None else 0
        lz_param_bytes = phi_bytes + m_bytes
        return {
            "model": cls_name,
            "D": D,
            "s": int(model.s),
            "lz_neurons": lz_state_neurons,
            "compression_ratio": float(D / N),
            "lz_state_bytes": lz_state_bytes,
            "lz_param_bytes": lz_param_bytes,
            "rule_bytes": w_rr_bytes + w_cc_bytes,
            "total_bytes": lz_state_bytes + lz_param_bytes + w_rr_bytes + w_cc_bytes,
        }

    if cls_name == "TEMLatentNSR":
        K = int(model.K_lat)
        lz_state_neurons = K * R
        lz_state_bytes = lz_state_neurons * 8
        m_eg_bytes = int(model.M_EG.nbytes) if model.M_EG is not None else 0
        t_gg_bytes = int(model.T_GG.nbytes) if model.T_GG is not None else 0
        p_proj_bytes = int(model.P_proj.nbytes) if model.P_proj is not None else 0
        epi_bytes = 0
        if getattr(model, "use_episodic", False):
            epi_bytes = _csr_bytes(model._W_ZZ_epi) + _csr_bytes(model._W_ZR_epi)
        lz_param_bytes = m_eg_bytes + t_gg_bytes + p_proj_bytes + epi_bytes
        return {
            "model": cls_name,
            "mode": str(model.mode),
            "K_lat": K,
            "lz_neurons": lz_state_neurons,
            "compression_ratio": float(K / N),
            "lz_state_bytes": lz_state_bytes,
            "latent_param_bytes": m_eg_bytes + t_gg_bytes + p_proj_bytes,
            "episodic_param_bytes": epi_bytes,
            "lz_param_bytes": lz_param_bytes,
            "rule_bytes": w_rr_bytes + w_cc_bytes,
            "total_bytes": lz_state_bytes + lz_param_bytes + w_rr_bytes + w_cc_bytes,
        }

    return {"model": cls_name}
