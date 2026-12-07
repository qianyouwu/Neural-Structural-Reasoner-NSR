"""TEM-inspired Shared Structural Latent Basis + Explicit NSR Rule Layer.

Built directly on top of `NSR/NSR_Dynamic.py` (`NSRDynamicERZC`).
Preserves explicit L_R (W_RR) and L_C (W_comp_agent) rules and full auditability.

Implements:
  - NSRBaseline : faithful wrapper around NSRDynamicERZC (+ Alg. 3 closed-form option)
  - SDMNSR      : Scheme A (Sparse Distributed Memory + Inhibitory Hebbian Fast Binding)
  - TEMLatentNSR: Unified MVP (Scheme B_pure, B_dual, and C_inductive)
"""

from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse as sp

Triple = Tuple[int, int, int]


def _load_nsr_dynamic_module():
    path = Path(__file__).resolve().parent.parent / "NSR_Dynamic.py"
    mod_name = "_nsr_dynamic_core"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load NSR_Dynamic.py from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


_nsr_dyn = _load_nsr_dynamic_module()
NSRConfig = _nsr_dyn.NSRConfig
NSRDynamicERZC = _nsr_dyn.NSRDynamicERZC
gated_relu = _nsr_dyn.gated_relu
sigma_gate = _nsr_dyn.sigma_gate


# ======================================================================
# Helper: sparse adjacency construction & Alg. 3 closed-form C learning
# ======================================================================

def build_directed_adjacencies(
    num_entities: int,
    num_relations: int,
    triples: Sequence[Triple],
) -> List[sp.csr_matrix]:
    """Return list of 2M binary CSR adjacency matrices A_r (shape N x N)."""
    N = int(num_entities)
    M = int(num_relations)
    rows_by_r: List[List[int]] = [[] for _ in range(2 * M)]
    cols_by_r: List[List[int]] = [[] for _ in range(2 * M)]
    for h, r, t in triples:
        hi, ri, ti = int(h), int(r), int(t)
        rows_by_r[ri].append(hi)
        cols_by_r[ri].append(ti)
        rows_by_r[ri + M].append(ti)
        cols_by_r[ri + M].append(hi)

    adjs: List[sp.csr_matrix] = []
    for r in range(2 * M):
        if rows_by_r[r]:
            mat = sp.csr_matrix(
                (np.ones(len(rows_by_r[r]), dtype=np.float64), (rows_by_r[r], cols_by_r[r])),
                shape=(N, N),
            )
            mat.sum_duplicates()
            mat.data[:] = 1.0
        else:
            mat = sp.csr_matrix((N, N), dtype=np.float64)
        adjs.append(mat)
    return adjs


def learn_c_layer_alg3_closed_form(
    adjs: Sequence[sp.csr_matrix],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NSR Eq. 10 / Alg. 3 exact closed-form compositional rule learning.

    For each directed relation pair (r_i, r_j):
        S_ij = A_{r_i} @ A_{r_j}  with zeroed diagonal
        n_ij = sum_{h,t} S_ij[h, t]   (exact path support, matching NSR_Dynamic)
        hit[k, i, j] = <A_{r_k}, S_ij>_F
        W[k, i, j] = hit[k, i, j] / n_ij
    """
    R = len(adjs)
    W_comp = np.zeros((R, R, R), dtype=np.float32)
    C_support = np.zeros((R, R), dtype=np.int32)
    C_hit = np.zeros((R, R, R), dtype=np.int32)

    # Pre-stack flattened sparse rows of A_k for fast vectorized inner products:
    # A_stack has shape (R, N*N) or we use edge-list indexing per (h, t).
    # Build edge index dict: (h, t) -> list of forward/inverse r_k
    N = adjs[0].shape[0]
    pair_to_rels: Dict[int, List[int]] = defaultdict(list)
    for r_k, mat in enumerate(adjs):
        coo = mat.tocoo()
        for h, t in zip(coo.row.tolist(), coo.col.tolist()):
            pair_to_rels[h * N + t].append(r_k)

    nonempty = [r for r in range(R) if adjs[r].nnz > 0]
    for r_i in nonempty:
        A_i = adjs[r_i]
        for r_j in nonempty:
            S_ij = (A_i @ adjs[r_j]).tocsr()
            if S_ij.nnz == 0:
                continue
            S_ij.setdiag(0.0)
            S_ij.eliminate_zeros()
            if S_ij.nnz == 0:
                continue
            n_ij = int(round(float(S_ij.sum())))
            if n_ij <= 0:
                continue
            C_support[r_i, r_j] = n_ij

            coo = S_ij.tocoo()
            hits_vec = np.zeros(R, dtype=np.int64)
            for h, t, count in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()):
                rels = pair_to_rels.get(h * N + t)
                if rels:
                    c_int = int(round(count))
                    for r_k in rels:
                        hits_vec[r_k] += c_int
            C_hit[:, r_i, r_j] = hits_vec.astype(np.int32)
            W_comp[:, r_i, r_j] = (hits_vec / float(n_ij)).astype(np.float32)

    return W_comp, C_support, C_hit


def _select_active_rules(
    W_comp_agent: np.ndarray,
    C_support: np.ndarray,
    r_k: int,
    *,
    tau_c: float,
    tau_s: int,
    top_k_rules: Optional[int] = None,
    top_rules_fraction: float = 1.0,
) -> List[Tuple[int, int, float, int]]:
    """Return sorted active compositional rules (r_i, r_j, conf, support) for r_k."""
    conf_mat = W_comp_agent[r_k]
    active = np.argwhere((conf_mat >= float(tau_c)) & (C_support >= int(tau_s)))
    if len(active) == 0:
        return []

    rules = [
        (int(i), int(j), float(conf_mat[i, j]), int(C_support[i, j]))
        for i, j in active
    ]
    rules.sort(key=lambda x: (-x[2], -x[3], x[0], x[1]))

    if top_k_rules is not None and top_k_rules > 0 and len(rules) > top_k_rules:
        rules = rules[: int(top_k_rules)]
    elif 0.0 < top_rules_fraction < 1.0:
        keep = max(1, int(np.ceil(len(rules) * top_rules_fraction)))
        rules = rules[:keep]
    return rules


def _oja_top_k_symmetric(
    S: np.ndarray,
    K: int,
    *,
    n_iters: int = 1500,
    lr: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """Local Sanger / Oja generalized Hebbian subspace extraction on symmetric PSD S.

    Update: dW = lr * (S W - W triu(W^T S W)), strictly local Hebbian + lateral inhibition.
    Converges to the exact top-K orthonormal eigenvectors of S without backprop.
    """
    N = S.shape[0]
    K = min(int(K), N)
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((N, K))
    W, _ = np.linalg.qr(W)

    s_norm = float(np.linalg.norm(S, ord=2))
    if s_norm < 1e-12:
        return W
    S_scaled = S / s_norm

    for _ in range(n_iters):
        SW = S_scaled @ W
        # Sanger's asymmetric lateral inhibition: triu(W^T S W)
        M_lat = np.triu(W.T @ SW)
        W = W + lr * (SW - W @ M_lat)
        norms = np.linalg.norm(W, axis=0, keepdims=True)
        W = W / np.maximum(norms, 1e-12)

    W, _ = np.linalg.qr(W)
    return W[:, :K]


# ======================================================================
# 1. Faithful NSR Baseline (wrapping NSR_Dynamic.NSRDynamicERZC)
# ======================================================================

class NSRBaseline(NSRDynamicERZC):
    """Strict baseline wrapping NSR_Dynamic.NSRDynamicERZC.

    Supports both:
      - faithful 4-tau ERZ dynamics (`use_faithful_dynamics=True`)
      - algebraically equivalent fast Alg. 3 + sparse ERZ (`use_faithful_dynamics=False`)
    Plus full human-readable rule & reasoning path auditing.
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        cfg: Optional[NSRConfig] = None,
    ):
        super().__init__(num_entities, num_relations, cfg)
        self._adjs: List[sp.csr_matrix] = []
        self._adj_lists: List[List[Tuple[int, ...]]] = []
        self._adjs_dirty = True
        self._rule_cache: Dict[Tuple, List[Tuple[int, int, float, int]]] = {}

    def encode_triples(self, triples: Iterable[Triple]) -> "NSRBaseline":
        super().encode_triples(triples)
        self._adjs_dirty = True
        return self

    def _ensure_adjs(self) -> List[sp.csr_matrix]:
        if self._adjs_dirty or not self._adjs:
            self._adjs = build_directed_adjacencies(self.N, self.M, self._encoded_triples)
            adj_lists: List[List[Tuple[int, ...]]] = []
            for mat in self._adjs:
                indptr = mat.indptr
                indices = mat.indices
                adj_lists.append([
                    tuple(indices[indptr[i]:indptr[i + 1]].tolist())
                    for i in range(self.N)
                ])
            self._adj_lists = adj_lists
            self._adjs_dirty = False
        return self._adjs

    def learn_C_layer_alg3(self, *, verbose: bool = False) -> "NSRBaseline":
        """Learn W_comp_agent via NSR Eq. 10 / Alg. 3 exact closed-form."""
        adjs = self._ensure_adjs()
        self.W_comp_agent, self.C_support, self.C_hit_count = learn_c_layer_alg3_closed_form(adjs)
        self._rule_cache.clear()
        active_rules = int(
            np.count_nonzero(
                (self.W_comp_agent >= float(self.cfg.C_rule_threshold))
                & (self.C_support[None, :, :] >= int(self.cfg.C_min_support))
            )
        )
        self.C_learning_stats = {
            "source": "alg3_closed_form",
            "antecedent_pairs_with_support": int(np.count_nonzero(self.C_support > 0)),
            "path_experience_samples": int(self.C_support.sum()),
            "active_rules": active_rules,
        }
        if verbose:
            print(f"[NSRBaseline/Alg3] pairs={self.C_learning_stats['antecedent_pairs_with_support']} "
                  f"samples={self.C_learning_stats['path_experience_samples']} active_rules={active_rules}")
        return self

    def _fast_single_hop_scores(
        self,
        h: int,
        r: int,
        *,
        use_WRR: bool,
        T_thresh: Optional[float] = None,
    ) -> Dict[int, float]:
        """Exact algebraic equivalent of 5-step `_run_erz(h, r)` (verified in tests)."""
        self._ensure_adjs()
        adj_lists = self._adj_lists
        thresh = float(self.cfg.T_thresh if T_thresh is None else T_thresh)
        # In _run_erz: step 1 sets X_R[r]=1; step 2 sets X_R = clip(W_RR[:, r] + e_r, 0, 1)
        if use_WRR and self.cfg.use_rr_recurrence:
            x_r = np.clip(self.W_RR[:, r].copy(), 0.0, 1.0)
            x_r[r] = 1.0
        else:
            x_r = np.zeros(self.K, dtype=np.float64)
            x_r[r] = 1.0
        x_r = sigma_gate(x_r, thresh)
        active_rels = np.where(x_r > 0.0)[0]

        scores: Dict[int, float] = {}
        eta_e = float(self.cfg.eta_E)
        h_int = int(h)
        for r_act in active_rels:
            amp = float(x_r[r_act])
            val = min(1.0, max(0.0, amp - eta_e))
            if val <= 0.0:
                continue
            for t in adj_lists[int(r_act)][h_int]:
                if t == h_int:
                    continue
                prev = scores.get(t, 0.0)
                if val > prev:
                    scores[t] = val
        return scores

    def query(
        self,
        h: int,
        r: int,
        *,
        use_WRR: bool = True,
        use_C_layer: Optional[bool] = None,
        agg_mode: str = "max",
        alpha: Optional[float] = None,
        top_k_rules: Optional[int] = None,
        top_rules_fraction: float = 1.0,
        tau_c: Optional[float] = None,
        tau_s: Optional[int] = None,
        T_thresh: Optional[float] = None,
        use_faithful_dynamics: bool = False,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Dict[int, float]:
        if use_faithful_dynamics:
            # Map 'sum' -> 'add' for NSR_Dynamic compatibility
            dyn_agg = "add" if agg_mode == "sum" else agg_mode
            return super().query(
                h, r,
                use_WRR=use_WRR,
                use_C_layer=use_C_layer,
                agg_mode=dyn_agg,
                alpha=alpha,
                top_rules_fraction=top_rules_fraction,
                recorder=recorder,
            )

        use_c = self.cfg.enable_C_layer_by_default if use_C_layer is None else bool(use_C_layer)
        alpha_val = float(self.cfg.alpha if alpha is None else alpha)
        tau_c_val = float(self.cfg.C_rule_threshold if tau_c is None else tau_c)
        tau_s_val = int(self.cfg.C_min_support if tau_s is None else tau_s)

        scores_direct = self._fast_single_hop_scores(h, r, use_WRR=use_WRR, T_thresh=T_thresh)
        if not use_c:
            return scores_direct

        r_key = (int(r), tau_c_val, tau_s_val, top_k_rules, top_rules_fraction)
        rules = self._rule_cache.get(r_key)
        if rules is None:
            rules = _select_active_rules(
                self.W_comp_agent,
                self.C_support,
                int(r),
                tau_c=tau_c_val,
                tau_s=tau_s_val,
                top_k_rules=top_k_rules,
                top_rules_fraction=top_rules_fraction,
            )
            self._rule_cache[r_key] = rules

        self._ensure_adjs()
        adj_lists = self._adj_lists
        h_int = int(h)
        scores_comp: Dict[int, float] = {}
        if agg_mode == "sum":
            for r_i, r_j, conf, _ in rules:
                xs = adj_lists[r_i][h_int]
                if not xs:
                    continue
                adj_j = adj_lists[r_j]
                for x in xs:
                    for t in adj_j[x]:
                        if t != h_int:
                            scores_comp[t] = scores_comp.get(t, 0.0) + conf
        else:
            for r_i, r_j, conf, _ in rules:
                xs = adj_lists[r_i][h_int]
                if not xs:
                    continue
                adj_j = adj_lists[r_j]
                for x in xs:
                    for t in adj_j[x]:
                        if t != h_int:
                            prev = scores_comp.get(t, 0.0)
                            if conf > prev:
                                scores_comp[t] = conf

        scores = dict(scores_direct)
        if agg_mode == "max":
            for t, s in scores_comp.items():
                scores[t] = max(scores.get(t, 0.0), alpha_val * s)
        elif agg_mode in ("add", "sum"):
            for t, s in scores_comp.items():
                scores[t] = scores.get(t, 0.0) + alpha_val * s
        else:
            raise ValueError(f"Unsupported agg_mode: {agg_mode}")
        return scores

    def transfer_to_new_graph(
        self,
        num_entities_new: int,
        support_triples: Sequence[Triple],
    ) -> "NSRBaseline":
        """Create a target-graph NSRBaseline reusing learned (W_RR, W_comp_agent, C_support)."""
        new_model = NSRBaseline(num_entities_new, self.M, NSRConfig.from_dict(self.cfg.to_dict()))
        new_model.encode_triples(support_triples)
        new_model.W_RR = self.W_RR.copy()
        new_model.W_comp_agent = self.W_comp_agent.copy()
        new_model.C_support = self.C_support.copy()
        new_model.C_hit_count = self.C_hit_count.copy()
        return new_model


# ======================================================================
# 2. Scheme A: SDM-NSR (Sparse Distributed Structural Memory)
# ======================================================================

class SDMNSR:
    """Scheme A: Sparse Distributed Structural Memory + Inhibitory Hebbian Fast Binding.

    Compresses L_Z from (N x 2M) to (D x 2M) with s-sparse entity codes Phi in R^{D x N},
    per-relation associative matrices M_r = sum phi(t) phi(h)^T in R^{D x D},
    and explicit L_R (W_RR) + L_C (W_comp_agent) rule layers.
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        *,
        D: int,
        s: int = 4,
        code_mode: str = "random",   # "random" (A1) | "kwta_topo" (A2)
        centered: bool = True,       # inhibitory zero-mean normalization
        eta_read: float = 0.05,
        cfg: Optional[NSRConfig] = None,
        seed: int = 42,
    ):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.R = 2 * self.M
        self.D = int(D)
        self.s = min(int(s), self.D)
        self.code_mode = str(code_mode)
        self.centered = bool(centered)
        self.eta_read = float(eta_read)
        self.cfg = cfg if cfg is not None else NSRConfig()
        self.seed = int(seed)

        self.Phi: np.ndarray = np.zeros((self.D, self.N), dtype=np.float64)
        self.Phi_eff: np.ndarray = np.zeros((self.D, self.N), dtype=np.float64)
        self.Phi_csr: Optional[sp.csr_matrix] = None
        self.M_rel: np.ndarray = np.zeros((self.R, self.D, self.D), dtype=np.float64)

        self.W_RR: np.ndarray = np.zeros((self.R, self.R), dtype=np.float64)
        self.W_comp_agent: np.ndarray = np.zeros((self.R, self.R, self.R), dtype=np.float32)
        self.C_support: np.ndarray = np.zeros((self.R, self.R), dtype=np.int32)
        self.C_hit_count: np.ndarray = np.zeros((self.R, self.R, self.R), dtype=np.int32)
        self._triples: List[Triple] = []
        self._rule_cache: Dict[Tuple, List[Tuple[int, int, float, int]]] = {}

    def _build_codes(self, triples: Sequence[Triple]) -> None:
        rng = np.random.default_rng(self.seed)
        Phi = np.zeros((self.D, self.N), dtype=np.float64)
        if self.code_mode == "random":
            val = 1.0 / np.sqrt(float(self.s))
            for e in range(self.N):
                idx = rng.choice(self.D, size=self.s, replace=False)
                Phi[idx, e] = val
        elif self.code_mode == "kwta_topo":
            # Topology-aware k-WTA on local 2M relational degree profile
            U = np.zeros((self.N, self.R), dtype=np.float64)
            for h, r, t in triples:
                U[int(h), int(r)] += 1.0
                U[int(t), int(r) + self.M] += 1.0
            U = np.log1p(U)
            norms = np.linalg.norm(U, axis=1, keepdims=True)
            U = U / np.maximum(norms, 1e-12)
            # Random Gaussian projection + small entity tie-breaker
            P = rng.standard_normal((self.D, self.R)) / np.sqrt(float(self.R))
            raw = P @ U.T + 0.05 * rng.standard_normal((self.D, self.N))
            val = 1.0 / np.sqrt(float(self.s))
            for e in range(self.N):
                top_idx = np.argpartition(raw[:, e], -self.s)[-self.s:]
                Phi[top_idx, e] = val
        else:
            raise ValueError(f"Unknown code_mode: {self.code_mode}")

        self.Phi = Phi
        self.Phi_csr = sp.csr_matrix(Phi)
        if self.centered:
            # Inhibitory zero-mean centering + re-normalization so phi_eff^T phi_eff = 1
            mean_col = Phi.mean(axis=1, keepdims=True)
            eff = Phi - mean_col
            col_norms = np.linalg.norm(eff, axis=0, keepdims=True)
            self.Phi_eff = eff / np.maximum(col_norms, 1e-12)
        else:
            self.Phi_eff = Phi.copy()

    def fit(
        self,
        triples: Sequence[Triple],
        *,
        W_RR: Optional[np.ndarray] = None,
        W_comp_agent: Optional[np.ndarray] = None,
        C_support: Optional[np.ndarray] = None,
    ) -> "SDMNSR":
        self._triples = [(int(h), int(r), int(t)) for h, r, t in triples]
        self._build_codes(self._triples)

        # Hebbian outer product M_r = sum_{(h,r,t)} phi(t) phi(h)^T
        self.M_rel.fill(0.0)
        adjs = build_directed_adjacencies(self.N, self.M, self._triples)
        # Matrix form: M_r = Phi_eff @ A_r^T @ Phi_eff^T
        for r in range(self.M):
            A_r = adjs[r]
            if A_r.nnz == 0:
                continue
            M_r = (self.Phi_eff @ A_r.T) @ self.Phi_eff.T
            self.M_rel[r] = M_r
            self.M_rel[r + self.M] = M_r.T

        if W_RR is not None and W_comp_agent is not None and C_support is not None:
            self.W_RR = W_RR.copy()
            self.W_comp_agent = W_comp_agent.copy()
            self.C_support = C_support.copy()
        else:
            base = NSRBaseline(self.N, self.M, self.cfg)
            base.encode_triples(self._triples)
            base.learn_WRR_hebbian()
            base.learn_C_layer_alg3()
            self.W_RR = base.W_RR.copy()
            self.W_comp_agent = base.W_comp_agent.copy()
            self.C_support = base.C_support.copy()
            self.C_hit_count = base.C_hit_count.copy()
        return self

    def _single_hop_vec(self, h: int, r: int, *, use_WRR: bool, T_thresh: float) -> np.ndarray:
        if use_WRR:
            x_r = np.clip(self.W_RR[:, r].copy(), 0.0, 1.0)
            x_r[r] = 1.0
        else:
            x_r = np.zeros(self.R, dtype=np.float64)
            x_r[r] = 1.0
        x_r = sigma_gate(x_r, T_thresh)
        active = np.where(x_r > 0.0)[0]

        phi_h = self.Phi_eff[:, h]
        out = np.zeros(self.N, dtype=np.float64)
        for r_act in active:
            amp = float(x_r[r_act])
            z_out = self.M_rel[int(r_act)] @ phi_h
            # Readout via Phi_eff^T z_out
            raw = self.Phi_eff.T @ z_out
            # Normalize per-relation readout gently & threshold crosstalk
            scored = np.clip(gated_relu(amp * raw, self.eta_read), 0.0, 1.0)
            out = np.maximum(out, scored)
        out[h] = 0.0
        return out

    def query(
        self,
        h: int,
        r: int,
        *,
        use_WRR: bool = True,
        use_C_layer: bool = True,
        agg_mode: str = "max",
        alpha: float = 1.0,
        top_k_rules: Optional[int] = None,
        top_rules_fraction: float = 1.0,
        tau_c: Optional[float] = None,
        tau_s: Optional[int] = None,
        T_thresh: Optional[float] = None,
        latent_2hop: bool = True,
    ) -> np.ndarray:
        thresh = float(self.cfg.T_thresh if T_thresh is None else T_thresh)
        tau_c_val = float(self.cfg.C_rule_threshold if tau_c is None else tau_c)
        tau_s_val = int(self.cfg.C_min_support if tau_s is None else tau_s)

        scores = self._single_hop_vec(int(h), int(r), use_WRR=use_WRR, T_thresh=thresh)
        if not use_C_layer:
            return scores

        r_key = (int(r), tau_c_val, tau_s_val, top_k_rules, top_rules_fraction)
        rules = self._rule_cache.get(r_key)
        if rules is None:
            rules = _select_active_rules(
                self.W_comp_agent,
                self.C_support,
                int(r),
                tau_c=tau_c_val,
                tau_s=tau_s_val,
                top_k_rules=top_k_rules,
                top_rules_fraction=top_rules_fraction,
            )
            self._rule_cache[r_key] = rules
        if not rules:
            return scores

        phi_h = self.Phi_eff[:, int(h)]
        comp = np.zeros(self.N, dtype=np.float64)
        for r_i, r_j, conf, _ in rules:
            if latent_2hop:
                # 2-hop directly through compressed D x D associative matrices
                z_mid = self.M_rel[r_i] @ phi_h
                z_norm = float(np.linalg.norm(z_mid))
                if z_norm < 1e-12:
                    continue
                z_mid = z_mid / max(1.0, z_norm)
                z_tail = self.M_rel[r_j] @ z_mid
                raw_t = self.Phi_eff.T @ z_tail
                path_s = np.clip(gated_relu(raw_t, self.eta_read), 0.0, 1.0) * conf
            else:
                # Grounded 2-hop through intermediate entity readout (tests FM-A2!)
                mid_scores = self._single_hop_vec(int(h), r_i, use_WRR=False, T_thresh=0.0)
                active_x = np.where(mid_scores > 0.2)[0]
                path_s = np.zeros(self.N, dtype=np.float64)
                for x in active_x.tolist():
                    t_scores = self._single_hop_vec(x, r_j, use_WRR=False, T_thresh=0.0)
                    path_s = np.maximum(path_s, mid_scores[x] * t_scores * conf)

            path_s[int(h)] = 0.0
            if agg_mode in ("sum", "add"):
                comp += path_s
            else:
                comp = np.maximum(comp, path_s)

        if agg_mode == "max":
            scores = np.maximum(scores, alpha * comp)
        else:
            scores = scores + alpha * comp
        scores[int(h)] = 0.0
        return scores

    def compute_crosstalk_diagnostics(self) -> Dict[str, float]:
        """Measure empirical pairwise overlap, signal vs noise mean/std, and SNR."""
        G = self.Phi_eff.T @ self.Phi_eff
        off_diag = G[~np.eye(self.N, dtype=bool)]
        raw_G = self.Phi.T @ self.Phi
        raw_off = raw_G[~np.eye(self.N, dtype=bool)]

        adjs = build_directed_adjacencies(self.N, self.M, self._triples)
        true_vals: List[float] = []
        false_vals: List[float] = []
        edge_counts: List[int] = []
        for r in range(self.M):
            A_r = adjs[r].toarray()
            E_r = int(A_r.sum())
            if E_r == 0:
                continue
            edge_counts.append(E_r)
            recon = self.Phi_eff.T @ self.M_rel[r] @ self.Phi_eff  # (N, N): entry (t, h)
            recon = recon.T  # entry (h, t)
            mask_true = A_r > 0.5
            mask_false = (~mask_true) & (~np.eye(self.N, dtype=bool))
            true_vals.extend(recon[mask_true].tolist())
            # Subsample false entries for fast diagnostics
            false_arr = recon[mask_false]
            if len(false_arr) > 2000:
                false_arr = false_arr[:2000]
            false_vals.extend(false_arr.tolist())

        t_arr = np.asarray(true_vals, dtype=np.float64)
        f_arr = np.asarray(false_vals, dtype=np.float64)
        noise_std = float(f_arr.std()) if len(f_arr) else 1e-12
        snr = float((t_arr.mean() - f_arr.mean()) / max(noise_std, 1e-12)) if len(t_arr) else 0.0
        fp_rate = float(np.mean(f_arr > self.eta_read)) if len(f_arr) else 0.0
        avg_er = float(np.mean(edge_counts)) if edge_counts else 0.0
        theo_snr = float(self.D / np.sqrt(max(avg_er, 1.0)))
        return {
            "D": self.D,
            "s": self.s,
            "code_collision_rate": float(np.mean(raw_off > 1e-9)),
            "mean_abs_inner_prod": float(np.mean(np.abs(off_diag))),
            "true_signal_mean": float(t_arr.mean()) if len(t_arr) else 0.0,
            "false_noise_mean": float(f_arr.mean()) if len(f_arr) else 0.0,
            "false_noise_std": noise_std,
            "empirical_SNR": snr,
            "theoretical_SNR_D_over_sqrt_Er": theo_snr,
            "single_hop_FP_rate_at_eta": fp_rate,
        }


# ======================================================================
# 3. Unified MVP: Dual-Manifold Inductive TEM-NSR (Scheme B + Scheme C)
# ======================================================================

@dataclass
class TEMConfig:
    K_lat: int = 16
    mode: str = "B_pure"             # "B_pure" | "B_dual" | "C_inductive"
    basis_solver: str = "svd"        # "svd" | "oja" (local Hebbian Sanger PCA)
    transition_mode: str = "whitened"  # "hebbian" | "whitened"
    ridge_lambda: float = 0.25
    eta_read: float = 0.0            # readout gate on structural manifold
    beta_struct: float = 0.35        # weight of structural manifold in dual mode
    gamma_comp_latent: float = 0.5   # weight of L_C-guided 2-hop latent T_rj T_ri vs 1-hop T_r
    use_episodic: bool = False       # automatically True for B_dual; selectable for C_inductive
    pi_steps: int = 2                # TEM path integration steps on unseen graph G_2
    pi_gamma: float = 0.55           # path integration mixing weight
    masked_support_proj: bool = False  # Round-2 H1: avoid missing-relation covariate shift
    context_gate_hops: int = 0       # Round-2 H2: hippocampal local spreading context conjunction (0=off)
    context_gate_decay: float = 0.5  # spreading decay per hop
    normalize_entity_coords: bool = True
    seed: int = 42


def compute_entity_relational_signatures(
    num_entities: int,
    num_relations: int,
    triples: Sequence[Triple],
) -> np.ndarray:
    """Compute entity-ID-free multi-hop relational signatures psi(e) in R^{3 * 2M}.

    psi^(1)(e): normalized log(1 + deg_r(e)) across all 2M directed relations
    psi^(2)(e): mean 1-hop neighbor signature (captures local structural context)
    psi^(3)(e): mean 2-hop neighbor signature (captures generation/clan depth)
    """
    N = int(num_entities)
    M = int(num_relations)
    R = 2 * M
    adjs = build_directed_adjacencies(N, M, triples)

    # Order-1 signature
    psi1 = np.zeros((N, R), dtype=np.float64)
    A_undir = sp.csr_matrix((N, N), dtype=np.float64)
    for r in range(R):
        deg = np.asarray(adjs[r].sum(axis=1)).ravel()
        psi1[:, r] = np.log1p(deg)
        A_undir = A_undir + adjs[r]

    row_norm1 = np.linalg.norm(psi1, axis=1, keepdims=True)
    psi1 = psi1 / np.maximum(row_norm1, 1e-12)

    # Normalized neighbor diffusion matrix (row-stochastic on undirected support)
    A_undir.sum_duplicates()
    A_undir.data[:] = 1.0
    deg_tot = np.asarray(A_undir.sum(axis=1)).ravel()
    inv_deg = np.zeros_like(deg_tot)
    pos_d = deg_tot > 0
    inv_deg[pos_d] = 1.0 / deg_tot[pos_d]
    D_inv = sp.diags(inv_deg)
    P_diff = D_inv @ A_undir

    psi2 = P_diff @ psi1
    row_norm2 = np.linalg.norm(psi2, axis=1, keepdims=True)
    psi2 = psi2 / np.maximum(row_norm2, 1e-12)

    psi3 = P_diff @ psi2
    row_norm3 = np.linalg.norm(psi3, axis=1, keepdims=True)
    psi3 = psi3 / np.maximum(row_norm3, 1e-12)

    return np.hstack([psi1, psi2, psi3])


class TEMLatentNSR:
    """Unified Dual-Manifold Inductive TEM-NSR (Scheme B + Scheme C).

    - Decouples L_Z into:
        (1) Shared K-dim Structural Manifold L_G (K << N) with transitions T_r in R^{K x K}
        (2) Fast Entity-Structure Binding M_EG in R^{N x K}
        (3) Optional Fast Episodic Buffer (B_dual / C_inductive dual)
    - Strictly preserves L_R (W_RR) and L_C (W_comp_agent) explicit rule extraction
      and full per-query reasoning audit traces.
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        *,
        tem_cfg: Optional[TEMConfig] = None,
        nsr_cfg: Optional[NSRConfig] = None,
    ):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.R = 2 * self.M
        self.tem_cfg = tem_cfg if tem_cfg is not None else TEMConfig()
        self.nsr_cfg = nsr_cfg if nsr_cfg is not None else NSRConfig()
        self.mode = str(self.tem_cfg.mode)
        self.K_lat = min(int(self.tem_cfg.K_lat), max(1, self.N))
        self.use_episodic = True if self.mode == "B_dual" else bool(self.tem_cfg.use_episodic)

        # Shared structural parameters
        self.M_EG: np.ndarray = np.zeros((self.N, self.K_lat), dtype=np.float64)
        self.T_GG: np.ndarray = np.zeros((self.R, self.K_lat, self.K_lat), dtype=np.float64)

        # Inductive canonical projection (Scheme C)
        self.P_proj: Optional[np.ndarray] = None
        self.psi_mean: Optional[np.ndarray] = None
        self._psi_train_raw: Optional[np.ndarray] = None
        self._context_spread: Optional[np.ndarray] = None

        # Explicit NSR rule layers (100% preserved)
        self.W_RR: np.ndarray = np.zeros((self.R, self.R), dtype=np.float64)
        self.W_comp_agent: np.ndarray = np.zeros((self.R, self.R, self.R), dtype=np.float32)
        self.C_support: np.ndarray = np.zeros((self.R, self.R), dtype=np.int32)
        self.C_hit_count: np.ndarray = np.zeros((self.R, self.R, self.R), dtype=np.int32)

        # Optional fast episodic pathway (reuses NSRBaseline's exact sparse ERZ)
        self._epi_model: Optional[NSRBaseline] = None
        self._W_ZZ_epi: Optional[sp.csr_matrix] = None
        self._W_ZR_epi: Optional[sp.csr_matrix] = None

        self._triples: List[Triple] = []
        self._adjs: List[sp.csr_matrix] = []
        self._rule_cache: Dict[Tuple, List[Tuple[int, int, float, int]]] = {}

    def _fit_transitions(self, adjs: Sequence[sp.csr_matrix], M_EG: np.ndarray) -> np.ndarray:
        """Zero-backprop Hebbian / whitened-Hebbian estimation of T_r in R^{K x K}."""
        K = M_EG.shape[1]
        T_GG = np.zeros((self.R, K, K), dtype=np.float64)
        lam = float(self.tem_cfg.ridge_lambda)

        for r in range(self.R):
            A_r = adjs[r]
            if A_r.nnz == 0:
                continue
            # Hebbian outer product: sum_{(h,r,t)} g(t) g(h)^T = M_EG^T @ A_r^T @ M_EG
            H_r = M_EG.T @ (A_r.T @ M_EG)
            if self.tem_cfg.transition_mode == "hebbian":
                T_GG[r] = H_r
            elif self.tem_cfg.transition_mode == "whitened":
                # Lateral inhibitory whitening: (sum g(t) g(h)^T)(sum deg_r(h) g(h) g(h)^T + lam I)^{-1}
                deg_h = np.asarray(A_r.sum(axis=1)).ravel()
                # Weighted covariance of head codes participating in relation r
                cov_h = (M_EG.T * deg_h[None, :]) @ M_EG + lam * np.eye(K, dtype=np.float64)
                T_GG[r] = np.linalg.solve(cov_h.T, H_r.T).T
            else:
                raise ValueError(f"Unknown transition_mode: {self.tem_cfg.transition_mode}")
        return T_GG

    def _fit_in_graph_basis(self, adjs: Sequence[sp.csr_matrix]) -> np.ndarray:
        """Scheme B: extract top-K orthonormal structural subspace of S_struct = sum A~_r A~_r^T."""
        S = np.zeros((self.N, self.N), dtype=np.float64)
        for r in range(self.R):
            A_r = adjs[r]
            if A_r.nnz == 0:
                continue
            # Row-L2 normalize A_r so sparse informative relations aren't drowned by dense hubs
            row_deg = np.asarray(A_r.sum(axis=1)).ravel()
            inv_sqrt = np.zeros_like(row_deg)
            pos = row_deg > 0
            inv_sqrt[pos] = 1.0 / np.sqrt(row_deg[pos])
            A_tilde = sp.diags(inv_sqrt) @ A_r
            S += (A_tilde @ A_tilde.T).toarray()

        K = self.K_lat
        if self.tem_cfg.basis_solver == "oja":
            M_EG = _oja_top_k_symmetric(S, K, n_iters=1500, lr=0.25, seed=self.tem_cfg.seed)
        elif self.tem_cfg.basis_solver == "svd":
            eigvals, eigvecs = np.linalg.eigh(S)
            top_idx = np.argsort(eigvals)[::-1][:K]
            M_EG = eigvecs[:, top_idx].copy()
            # Canonical sign orientation for deterministic reproducibility
            for k in range(K):
                max_i = int(np.argmax(np.abs(M_EG[:, k])))
                if M_EG[max_i, k] < 0:
                    M_EG[:, k] *= -1.0
        else:
            raise ValueError(f"Unknown basis_solver: {self.tem_cfg.basis_solver}")
        return M_EG

    def _path_integrate(
        self,
        g0: np.ndarray,
        adjs: Sequence[sp.csr_matrix],
        T_GG: np.ndarray,
        *,
        steps: int,
        gamma: float,
    ) -> np.ndarray:
        """Zero-gradient TEM path integration along observed support edges using frozen T_r."""
        g = g0.copy()
        N, K = g.shape
        for _ in range(max(0, int(steps))):
            msg = np.zeros((N, K), dtype=np.float64)
            cnt = np.zeros(N, dtype=np.float64)
            for r in range(self.R):
                A_r = adjs[r]
                if A_r.nnz == 0:
                    continue
                # For every observed edge (u, r, e), push T_r @ g(u) to entity e:
                # (A_r^T @ g) @ T_r^T has row e equal to sum_{u: (u,r,e)} T_r g(u)
                pushed = (A_r.T @ g) @ T_GG[r].T
                msg += pushed
                cnt += np.asarray(A_r.sum(axis=0)).ravel()

            has_in = cnt > 0.0
            g_next = g0.copy()
            if np.any(has_in):
                avg_msg = msg[has_in] / cnt[has_in, None]
                g_next[has_in] = (1.0 - gamma) * g0[has_in] + gamma * avg_msg
            if self.tem_cfg.normalize_entity_coords:
                norms = np.linalg.norm(g_next, axis=1, keepdims=True)
                g_next = g_next / np.maximum(norms, 1e-12)
            g = g_next
        return g

    def fit(
        self,
        triples: Sequence[Triple],
        *,
        shared_baseline: Optional[NSRBaseline] = None,
        use_faithful_C: bool = False,
    ) -> "TEMLatentNSR":
        """Zero-backprop training of structural basis, transitions, and NSR rules."""
        self._triples = [(int(h), int(r), int(t)) for h, r, t in triples]
        self._adjs = build_directed_adjacencies(self.N, self.M, self._triples)

        # 1. Explicit L_R (W_RR) & L_C (W_comp_agent) rule learning
        if shared_baseline is not None:
            self.W_RR = shared_baseline.W_RR.copy()
            self.W_comp_agent = shared_baseline.W_comp_agent.copy()
            self.C_support = shared_baseline.C_support.copy()
            self.C_hit_count = shared_baseline.C_hit_count.copy()
            if self.use_episodic:
                self._epi_model = shared_baseline
                self._W_ZZ_epi = shared_baseline.W_ZZ
                self._W_ZR_epi = shared_baseline.W_ZR
        else:
            base = NSRBaseline(self.N, self.M, self.nsr_cfg)
            base.encode_triples(self._triples)
            base.learn_WRR_hebbian()
            if use_faithful_C:
                base.learn_C_layer()
            else:
                base.learn_C_layer_alg3()
            self.W_RR = base.W_RR.copy()
            self.W_comp_agent = base.W_comp_agent.copy()
            self.C_support = base.C_support.copy()
            self.C_hit_count = base.C_hit_count.copy()
            if self.use_episodic:
                self._epi_model = base
                self._W_ZZ_epi = base.W_ZZ
                self._W_ZR_epi = base.W_ZR

        # 2. Shared Structural Basis M_EG & Transitions T_GG
        if self.mode in ("B_pure", "B_dual"):
            self.M_EG = self._fit_in_graph_basis(self._adjs)
            self.K_lat = self.M_EG.shape[1]
            self.T_GG = self._fit_transitions(self._adjs, self.M_EG)
        elif self.mode == "C_inductive":
            psi = compute_entity_relational_signatures(self.N, self.M, self._triples)
            self._psi_train_raw = psi.copy()
            self.psi_mean = psi.mean(axis=0, keepdims=True)
            psi_c = psi - self.psi_mean
            # Canonical relation-anchored basis via SVD (equivalent to Oja PCA on psi_c)
            _, _, Vt = np.linalg.svd(psi_c, full_matrices=False)
            K = min(int(self.tem_cfg.K_lat), Vt.shape[0])
            self.K_lat = K
            self.P_proj = Vt[:K, :].copy()  # (K, d_psi)
            g0 = psi_c @ self.P_proj.T
            if self.tem_cfg.normalize_entity_coords:
                norms = np.linalg.norm(g0, axis=1, keepdims=True)
                g0 = g0 / np.maximum(norms, 1e-12)
            # Learn transitions, then optionally refine via TEM relaxation steps
            T0 = self._fit_transitions(self._adjs, g0)
            if self.tem_cfg.pi_steps > 0:
                g_ref = self._path_integrate(
                    g0, self._adjs, T0,
                    steps=self.tem_cfg.pi_steps,
                    gamma=self.tem_cfg.pi_gamma,
                )
                self.M_EG = g_ref
                self.T_GG = self._fit_transitions(self._adjs, g_ref)
            else:
                self.M_EG = g0
                self.T_GG = T0
        else:
            raise ValueError(f"Unknown TEM mode: {self.mode}")
        return self

    @staticmethod
    def _build_local_context_spread(
        num_entities: int,
        adjs: Sequence[sp.csr_matrix],
        *,
        hops: int,
        decay: float,
    ) -> np.ndarray:
        """Hippocampal local spreading-activation context matrix (zero labels, local E-Z spread)."""
        N = int(num_entities)
        A = sp.csr_matrix((N, N), dtype=np.float64)
        for mat in adjs:
            A = A + mat
        A.sum_duplicates()
        A.data[:] = 1.0
        deg = np.asarray(A.sum(axis=1)).ravel()
        inv_deg = np.zeros_like(deg)
        pos = deg > 0
        inv_deg[pos] = 1.0 / deg[pos]
        P_rw = (sp.diags(inv_deg) @ A).toarray()

        spread = np.zeros((N, N), dtype=np.float64)
        cur = P_rw.copy()
        w = 1.0
        for _ in range(int(hops)):
            spread += w * cur
            w *= float(decay)
            cur = cur @ P_rw
        # Row-normalize into [0, 1] with mild floor so out-of-context gets suppressed cleanly
        row_max = spread.max(axis=1, keepdims=True)
        spread = np.divide(spread, np.maximum(row_max, 1e-12))
        return spread

    def fast_bind_new_graph(
        self,
        num_entities_new: int,
        support_triples: Sequence[Triple],
        *,
        use_episodic: Optional[bool] = None,
        pi_steps: Optional[int] = None,
        pi_gamma: Optional[float] = None,
        masked_support_proj: Optional[bool] = None,
        context_gate_hops: Optional[int] = None,
    ) -> "TEMLatentNSR":
        """Zero-gradient cross-graph fast binding on an entity-disjoint graph G_2.

        FREEZES (P_proj, psi_mean, T_GG, W_RR, W_comp_agent, C_support) from G_1.
        Round-2 H1 (`masked_support_proj=True`): aligns canonical basis P to the exact
        relation subset observed in G_2's support edges (zero covariate shift from missing
        derived relations, still 100% zero-gradient!).
        Round-2 H2 (`context_gate_hops > 0`): multiplies structural role prediction by
        local hippocampal spreading-activation context (conjunction of MEC role x local context).
        """
        if self.mode != "C_inductive" or self.P_proj is None or self.psi_mean is None:
            raise RuntimeError("fast_bind_new_graph requires a fitted C_inductive model")

        use_epi = self.use_episodic if use_episodic is None else bool(use_episodic)
        steps = self.tem_cfg.pi_steps if pi_steps is None else int(pi_steps)
        gamma = self.tem_cfg.pi_gamma if pi_gamma is None else float(pi_gamma)
        use_mask = self.tem_cfg.masked_support_proj if masked_support_proj is None else bool(masked_support_proj)
        ctx_hops = self.tem_cfg.context_gate_hops if context_gate_hops is None else int(context_gate_hops)

        new_cfg = TEMConfig(**{
            **self.tem_cfg.__dict__,
            "use_episodic": use_epi,
            "pi_steps": steps,
            "pi_gamma": gamma,
            "masked_support_proj": use_mask,
            "context_gate_hops": ctx_hops,
        })
        bound = TEMLatentNSR(num_entities_new, self.M, tem_cfg=new_cfg, nsr_cfg=NSRConfig.from_dict(self.nsr_cfg.to_dict()))
        bound.K_lat = self.K_lat
        bound.W_RR = self.W_RR.copy()
        bound.W_comp_agent = self.W_comp_agent.copy()
        bound.C_support = self.C_support.copy()
        bound.C_hit_count = self.C_hit_count.copy()

        sup = [(int(h), int(r), int(t)) for h, r, t in support_triples]
        bound._triples = sup
        bound._adjs = build_directed_adjacencies(bound.N, bound.M, sup)

        # Round-2 H1: Support-aligned canonical basis when G_2 only observes a subset of relations
        if use_mask and self._triples:
            obs_rels = sorted({r for _, r, _ in sup})
            obs_set = set(obs_rels)
            # Recompute source signatures using ONLY relations present in G_2 support (zero labels!)
            tr_sup_only = [(h, r, t) for h, r, t in self._triples if r in obs_set]
            psi_src = compute_entity_relational_signatures(self.N, self.M, tr_sup_only)
            psi_mean_m = psi_src.mean(axis=0, keepdims=True)
            psi_src_c = psi_src - psi_mean_m
            _, _, Vt_m = np.linalg.svd(psi_src_c, full_matrices=False)
            K = min(int(self.tem_cfg.K_lat), Vt_m.shape[0])
            P_m = Vt_m[:K, :].copy()
            g_src = psi_src_c @ P_m.T
            if bound.tem_cfg.normalize_entity_coords:
                g_src = g_src / np.maximum(np.linalg.norm(g_src, axis=1, keepdims=True), 1e-12)
            # Estimate T_GG on ALL source relations using support-aligned coordinates g_src!
            T_m = self._fit_transitions(self._adjs, g_src)
            if steps > 0:
                adjs_src_sup = build_directed_adjacencies(self.N, self.M, tr_sup_only)
                g_src_ref = self._path_integrate(g_src, adjs_src_sup, T_m, steps=steps, gamma=gamma)
                T_m = self._fit_transitions(self._adjs, g_src_ref)
            bound.K_lat = K
            bound.P_proj = P_m
            bound.psi_mean = psi_mean_m
            bound.T_GG = T_m
        else:
            bound.P_proj = self.P_proj.copy()
            bound.psi_mean = self.psi_mean.copy()
            bound.T_GG = self.T_GG.copy()

        # 1. Project unseen entities into canonical basis P
        psi_new = compute_entity_relational_signatures(bound.N, bound.M, sup)
        g0 = (psi_new - bound.psi_mean) @ bound.P_proj.T
        if bound.tem_cfg.normalize_entity_coords:
            norms = np.linalg.norm(g0, axis=1, keepdims=True)
            g0 = g0 / np.maximum(norms, 1e-12)

        # 2. TEM Path Integration along G_2 support edges with FROZEN T_GG
        bound.M_EG = bound._path_integrate(g0, bound._adjs, bound.T_GG, steps=steps, gamma=gamma)

        # Round-2 H2: Optional hippocampal local context spreading matrix
        if ctx_hops > 0:
            bound._context_spread = self._build_local_context_spread(
                bound.N, bound._adjs, hops=ctx_hops, decay=bound.tem_cfg.context_gate_decay
            )

        # 3. Optional fast episodic binding of G_2 support edges
        if use_epi:
            epi = NSRBaseline(bound.N, bound.M, bound.nsr_cfg)
            epi.encode_triples(sup)
            epi.W_RR = bound.W_RR.copy()
            epi.W_comp_agent = bound.W_comp_agent.copy()
            epi.C_support = bound.C_support.copy()
            epi.C_hit_count = bound.C_hit_count.copy()
            bound._epi_model = epi
            bound._W_ZZ_epi = epi.W_ZZ
            bound._W_ZR_epi = epi.W_ZR

        return bound

    # ------------------------------------------------------------------
    # Compressed L_G dynamics & Unified Inference
    # ------------------------------------------------------------------
    def _latent_readout(self, g_pred: np.ndarray, *, eta_read: float) -> np.ndarray:
        """Read out entity scores in R^N from predicted structural coordinate g_pred in R^K."""
        raw = self.M_EG @ g_pred
        if eta_read > 0.0:
            raw = np.maximum(0.0, raw - eta_read)
        else:
            raw = np.maximum(0.0, raw)
        return raw

    def _query_latent_manifold(
        self,
        h: int,
        r: int,
        *,
        use_WRR: bool,
        use_C_layer: bool,
        agg_mode: str,
        T_thresh: float,
        tau_c: float,
        tau_s: int,
        top_k_rules: Optional[int],
        top_rules_fraction: float,
        gamma_comp_latent: float,
        eta_read: float,
    ) -> np.ndarray:
        """Run compressed K-dim ERZ + L_C-guided latent structural composition."""
        g_h = self.M_EG[h]  # (K,)

        # Step 1: Direct + W_RR single-hop structural manifold transitions
        if use_WRR:
            x_r = np.clip(self.W_RR[:, r].copy(), 0.0, 1.0)
            x_r[r] = 1.0
        else:
            x_r = np.zeros(self.R, dtype=np.float64)
            x_r[r] = 1.0
        x_r = sigma_gate(x_r, T_thresh)
        active_rels = np.where(x_r > 0.0)[0]

        score_1hop = np.zeros(self.N, dtype=np.float64)
        for r_act in active_rels:
            amp = float(x_r[r_act])
            g_t = self.T_GG[int(r_act)] @ g_h
            read = amp * self._latent_readout(g_t, eta_read=eta_read)
            score_1hop = np.maximum(score_1hop, read)

        if not use_C_layer or gamma_comp_latent <= 0.0:
            combined = score_1hop
        else:
            # Step 2: L_C-guided 2-hop structural composition: g_t = T_{r_j} (T_{r_i} g_h)
            r_key = (int(r), tau_c, tau_s, top_k_rules, top_rules_fraction)
            rules = self._rule_cache.get(r_key)
            if rules is None:
                rules = _select_active_rules(
                    self.W_comp_agent,
                    self.C_support,
                    r,
                    tau_c=tau_c,
                    tau_s=tau_s,
                    top_k_rules=top_k_rules,
                    top_rules_fraction=top_rules_fraction,
                )
                self._rule_cache[r_key] = rules
            score_2hop = np.zeros(self.N, dtype=np.float64)
            for r_i, r_j, conf, _ in rules:
                g_mid = self.T_GG[r_i] @ g_h
                # Keep intermediate manifold energy bounded (inhibitory normalization)
                mid_norm = float(np.linalg.norm(g_mid))
                if mid_norm < 1e-12:
                    continue
                if mid_norm > 1.0:
                    g_mid = g_mid / mid_norm
                g_tail = self.T_GG[r_j] @ g_mid
                read = conf * self._latent_readout(g_tail, eta_read=eta_read)
                if agg_mode in ("sum", "add"):
                    score_2hop += read
                else:
                    score_2hop = np.maximum(score_2hop, read)

            # Normalize 2-hop sum gently when agg_mode == sum so scale matches 1-hop
            if agg_mode in ("sum", "add") and score_2hop.max() > 1e-12:
                score_2hop = score_2hop / score_2hop.max()

            combined = score_1hop + gamma_comp_latent * score_2hop

        if self._context_spread is not None:
            # Round-2 H2: Hippocampal conjunction of MEC structural role x local episodic context
            ctx = self._context_spread[h]
            combined = combined * (0.05 + 0.95 * ctx)
        combined[h] = 0.0
        return combined

    def query(
        self,
        h: int,
        r: int,
        *,
        use_WRR: bool = True,
        use_C_layer: bool = True,
        agg_mode: str = "max",
        alpha: Optional[float] = None,
        beta_struct: Optional[float] = None,
        gamma_comp_latent: Optional[float] = None,
        top_k_rules: Optional[int] = None,
        top_rules_fraction: float = 1.0,
        tau_c: Optional[float] = None,
        tau_s: Optional[int] = None,
        T_thresh: Optional[float] = None,
        eta_read: Optional[float] = None,
    ) -> np.ndarray:
        h_i, r_i = int(h), int(r)
        alpha_val = float(self.nsr_cfg.alpha if alpha is None else alpha)
        beta_val = float(self.tem_cfg.beta_struct if beta_struct is None else beta_struct)
        gamma_val = float(self.tem_cfg.gamma_comp_latent if gamma_comp_latent is None else gamma_comp_latent)
        thresh = float(self.nsr_cfg.T_thresh if T_thresh is None else T_thresh)
        tau_c_val = float(self.nsr_cfg.C_rule_threshold if tau_c is None else tau_c)
        tau_s_val = int(self.nsr_cfg.C_min_support if tau_s is None else tau_s)
        eta_val = float(self.tem_cfg.eta_read if eta_read is None else eta_read)

        latent_scores = self._query_latent_manifold(
            h_i, r_i,
            use_WRR=use_WRR,
            use_C_layer=use_C_layer,
            agg_mode=agg_mode,
            T_thresh=thresh,
            tau_c=tau_c_val,
            tau_s=tau_s_val,
            top_k_rules=top_k_rules,
            top_rules_fraction=top_rules_fraction,
            gamma_comp_latent=gamma_val,
            eta_read=eta_val,
        )

        if not self.use_episodic or self._epi_model is None:
            return latent_scores

        epi_dict = self._epi_model.query(
            h_i, r_i,
            use_WRR=use_WRR,
            use_C_layer=use_C_layer,
            agg_mode=agg_mode,
            alpha=alpha_val,
            top_k_rules=top_k_rules,
            top_rules_fraction=top_rules_fraction,
            tau_c=tau_c_val,
            tau_s=tau_s_val,
            T_thresh=thresh,
        )
        total = beta_val * latent_scores
        for e, val in epi_dict.items():
            total[int(e)] += float(val)
        total[h_i] = 0.0
        return total

    # ------------------------------------------------------------------
    # First-Class Interpretability & Error Auditing API
    # ------------------------------------------------------------------
    def _rel_name(self, r: int, id2rel: Optional[Sequence[str]]) -> str:
        base = r if r < self.M else r - self.M
        name = str(id2rel[base]) if id2rel is not None else f"r{base}"
        return name if r < self.M else f"{name}^-1"

    def _ent_name(self, e: int, id2ent: Optional[Sequence[str]]) -> str:
        return str(id2ent[e]) if id2ent is not None else f"e{e}"

    def get_learned_rules(
        self,
        id2rel: Optional[Sequence[str]] = None,
        *,
        tau_c: Optional[float] = None,
        tau_s: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        tc = float(self.nsr_cfg.C_rule_threshold if tau_c is None else tau_c)
        ts = int(self.nsr_cfg.C_min_support if tau_s is None else tau_s)
        rules: List[Dict[str, Any]] = []
        for r_k in range(self.R):
            for r_i, r_j, conf, sup in _select_active_rules(
                self.W_comp_agent, self.C_support, r_k, tau_c=tc, tau_s=ts
            ):
                rules.append({
                    "rule": f"{self._rel_name(r_i, id2rel)} + {self._rel_name(r_j, id2rel)} => {self._rel_name(r_k, id2rel)}",
                    "r_i": r_i,
                    "r_j": r_j,
                    "r_k": r_k,
                    "confidence": conf,
                    "support": sup,
                })
        rules.sort(key=lambda d: (-d["confidence"], -d["support"], d["r_k"]))
        return rules

    def describe_structural_basis(
        self,
        id2ent: Optional[Sequence[str]] = None,
        id2rel: Optional[Sequence[str]] = None,
        *,
        top_n: int = 4,
    ) -> List[Dict[str, Any]]:
        """Label each latent structural basis dimension k=0..K-1 with dominant entities & relations."""
        # Compute per-entity directed degree profile (N x 2M)
        deg_mat = np.zeros((self.N, self.R), dtype=np.float64)
        for r, mat in enumerate(self._adjs):
            deg_mat[:, r] = np.asarray(mat.sum(axis=1)).ravel()

        descriptions: List[Dict[str, Any]] = []
        for k in range(self.K_lat):
            coords = self.M_EG[:, k]
            pos_ents = np.argsort(coords)[::-1][:top_n]
            # Correlation of axis k with outgoing/incoming relations
            rel_weights = np.abs(coords) @ deg_mat
            top_rels = np.argsort(rel_weights)[::-1][:top_n]
            descriptions.append({
                "axis": k,
                "top_entities": [
                    (self._ent_name(int(e), id2ent), round(float(coords[e]), 3))
                    for e in pos_ents
                ],
                "dominant_relations": [
                    self._rel_name(int(r), id2rel)
                    for r in top_rels if rel_weights[r] > 0
                ],
            })
        return descriptions

    def explain_query(
        self,
        h: int,
        r: int,
        *,
        target_t: Optional[int] = None,
        filter_known: Optional[Mapping[Tuple[int, int], set]] = None,
        id2ent: Optional[Sequence[str]] = None,
        id2rel: Optional[Sequence[str]] = None,
        top_preds: int = 5,
        query_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Produce a complete, auditable reasoning trace for query (h, r, ?)."""
        qkw = dict(query_kwargs or {})
        use_WRR = bool(qkw.get("use_WRR", True))
        use_C = bool(qkw.get("use_C_layer", True))
        agg_mode = str(qkw.get("agg_mode", "max"))
        thresh = float(qkw.get("T_thresh", self.nsr_cfg.T_thresh))
        tau_c = float(qkw.get("tau_c", self.nsr_cfg.C_rule_threshold))
        tau_s = int(qkw.get("tau_s", self.nsr_cfg.C_min_support))
        top_k_rules = qkw.get("top_k_rules", None)
        top_rules_fraction = float(qkw.get("top_rules_fraction", 1.0))
        eta_read = float(qkw.get("eta_read", self.tem_cfg.eta_read))
        beta_val = float(qkw.get("beta_struct", self.tem_cfg.beta_struct))
        gamma_val = float(qkw.get("gamma_comp_latent", self.tem_cfg.gamma_comp_latent))

        total_scores = self.query(h, r, **qkw)
        masked_scores = total_scores.copy()
        if filter_known is not None:
            for kt in filter_known.get((int(h), int(r)), ()):
                if target_t is None or kt != target_t:
                    masked_scores[int(kt)] = -np.inf

        order = np.argsort(masked_scores)[::-1]
        top_predictions = [
            {
                "entity": self._ent_name(int(e), id2ent),
                "entity_id": int(e),
                "score": round(float(masked_scores[e]), 4),
            }
            for e in order[:top_preds]
            if np.isfinite(masked_scores[e])
        ]

        target_info: Optional[Dict[str, Any]] = None
        if target_t is not None:
            ts = float(masked_scores[target_t])
            higher = int(np.count_nonzero(masked_scores > ts + 1e-12))
            ties = max(0, int(np.count_nonzero(np.abs(masked_scores - ts) <= 1e-12)) - 1)
            target_info = {
                "entity": self._ent_name(int(target_t), id2ent),
                "entity_id": int(target_t),
                "score": round(float(total_scores[target_t]), 4),
                "filtered_rank": round(1.0 + higher + 0.5 * ties, 2),
            }

        # 1. Active W_RR relations
        wrr_fired = []
        if use_WRR:
            col = np.clip(self.W_RR[:, r].copy(), 0.0, 1.0)
            col[r] = 1.0
            for r_act in np.where(col >= thresh)[0].tolist():
                if col[r_act] > 0.0:
                    wrr_fired.append({
                        "relation": self._rel_name(r_act, id2rel),
                        "weight": round(float(col[r_act]), 4),
                    })
            wrr_fired.sort(key=lambda d: -d["weight"])

        # 2. Active L_C rules + grounded episodic paths & latent structural trajectories
        rules = _select_active_rules(
            self.W_comp_agent, self.C_support, r,
            tau_c=tau_c, tau_s=tau_s,
            top_k_rules=top_k_rules,
            top_rules_fraction=top_rules_fraction,
        ) if use_C else []

        g_h = self.M_EG[h]
        top_h_axes = np.argsort(np.abs(g_h))[::-1][:3]
        head_basis = [(int(ax), round(float(g_h[ax]), 3)) for ax in top_h_axes]

        # Single-hop latent score on target_t (or top predicted)
        focus_t = int(target_t) if target_t is not None else int(order[0])
        g_t_direct = self.T_GG[r] @ g_h
        direct_latent_focus = float(self._latent_readout(g_t_direct, eta_read=eta_read)[focus_t])

        rule_traces = []
        for r_i, r_j, conf, sup in rules[:6]:
            # Grounded episodic witnesses (if any)
            grounded_mids: List[str] = []
            if self._adjs:
                xs = self._adjs[r_i].getrow(h).indices.tolist()
                for x in xs:
                    if focus_t in self._adjs[r_j].getrow(x).indices:
                        grounded_mids.append(self._ent_name(x, id2ent))

            # Latent structural trajectory: g(h) --T_{r_i}--> g_mid --T_{r_j}--> g_tail
            g_mid = self.T_GG[r_i] @ g_h
            mid_norm = float(np.linalg.norm(g_mid))
            if mid_norm > 1.0:
                g_mid = g_mid / mid_norm
            mid_sims = self.M_EG @ g_mid
            nearest_mid = [
                (self._ent_name(int(e), id2ent), round(float(mid_sims[e]), 3))
                for e in np.argsort(mid_sims)[::-1][:3]
            ]
            g_tail = self.T_GG[r_j] @ g_mid
            tail_focus_score = float(self._latent_readout(g_tail, eta_read=eta_read)[focus_t])

            rule_traces.append({
                "rule": f"{self._rel_name(r_i, id2rel)} + {self._rel_name(r_j, id2rel)} => {self._rel_name(r, id2rel)}",
                "confidence": round(conf, 4),
                "support": sup,
                "grounded_intermediate_entities_to_focus": grounded_mids[:5],
                "latent_nearest_intermediates": nearest_mid,
                "latent_rule_score_on_focus": round(conf * tail_focus_score, 4),
            })

        return {
            "query": f"({self._ent_name(h, id2ent)}, {self._rel_name(r, id2rel)}, ?)",
            "mode": self.mode,
            "K_lat": self.K_lat,
            "use_episodic": self.use_episodic,
            "target": target_info,
            "top_predictions": top_predictions,
            "head_top_structural_axes": head_basis,
            "active_WRR_relations": wrr_fired[:6],
            "direct_latent_score_on_focus": round(direct_latent_focus, 4),
            "latent_weight_beta": beta_val if self.use_episodic else 1.0,
            "latent_comp_gamma": gamma_val,
            "active_LC_rule_traces": rule_traces,
        }
