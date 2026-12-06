"""Dynamic NSR with Hippocampal Time Cells, Episodic Binding, and Sleep Replay Consolidation.

This module extends the faithful neural-dynamics model in ``NSR_Dynamic.py``
(``NSRDynamicERZC``) to overcome the static clean-triple limitation of the
original E-R-Z-C circuit. It introduces two neuroscience-grounded mechanisms
while preserving exact numerical equivalence to ``NSR_Dynamic.py`` on static,
clean triple knowledge graphs:

1. **Time Cells (T) & Episodic Binding Layer (B)** — Hippocampal Indexing:
   - Replaces monolithic static ``Z <-> Z`` synapses with a six-step
     synchronous ``E - R - Z - B - T`` circuit.
   - Each concrete observation (static triple, timestamped/interval fact,
     hyper-relational fact with qualifiers, or n-ary event) is bound into a
     dedicated sparse Episodic Engram neuron ``b_e`` in layer ``B``.
   - A bank of ``N_T`` Gaussian / log-compressed **Time Cells** (plus one tonic
     atemporal cell) encodes timestamps and validity intervals via continuous
     receptive fields ``W_BT`` and asymmetric temporal-order projections
     ``W_TT_before`` / ``W_TT_after``.
   - Layer ``B`` acts as an apical-basal conjunctive coincidence detector:
     basal dendrites receive structural ``Z`` cues (``W_BZ @ X_Z``), while
     apical dendrites multiplicatively gate firing via Time-Cell overlap
     ``g_T`` and qualifier coincidence ``g_Q``.
   - Top-down role gating + refractory echo cancellation on ``B -> Z`` enables
     unified retrieval for:
       * standard triples ``(h, r, ?)``,
       * temporal queries (``at``, ``before``, ``after``, ``latest``) and
         population-vector ``when?`` decoding,
       * hyper-relational queries with qualifiers and qualifier completion,
       * n-ary event pattern completion (any subset of roles -> missing role
         or timestamp).

2. **Complementary Learning Systems (CLS) — Fast Hippocampal Learning & Slow
   Neocortical Sleep Replay Consolidation**:
   - One-shot observations are stored rapidly as labile episodic traces with
     synaptic reliability ``c_e`` in ``B`` (pattern-separated by time and
     qualifiers; corroborated by repeated identical observations).
   - ``sleep_replay_consolidate()`` models hippocampal sharp-wave ripple replay:
     repeated cycles sample episodes weighted by trace reliability, slowly
     consolidate recurring relational patterns into neocortical ``W_RR`` and
     temporally-typed compositional rules ``W_comp_temporal[phase, k, i, j]``
     (``OVERLAP``, ``BEFORE``, ``AFTER``) through the faithful 4-step C-layer
     dynamics, and then perform leave-one-out schema-consistency consolidation
     with homeostatic synaptic downscaling so true recurring knowledge is
     stabilized while accidental noise edges are down-weighted.

Exact Static Equivalence
------------------------
When encoded solely via ``encode_triples(triples)`` with clean confidence 1.0
and no temporal/qualifier cues, the ``Z -> B -> Z`` pathway reduces identically
to ``Z -> Z``, and ``learn_WRR_hebbian()``, ``learn_C_layer()``, and
``query()`` reproduce ``NSRDynamicERZC`` to floating-point precision.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse as sp

from NSR_Dynamic import (
    NSRConfig,
    NSRDynamicERZC,
    Triple,
    gated_relu,
    sigma_gate,
    signed_sigmoid,
)

# Temporal phase indices for temporally-typed C-layer compositional rules.
PHASE_OVERLAP = 0
PHASE_BEFORE = 1
PHASE_AFTER = 2
PHASE_NAMES = ("OVERLAP", "BEFORE", "AFTER")

TimeSpec = Union[float, int, Tuple[float, float], None]
Qualifier = Tuple[int, int]  # (qualifier_role_id, qualifier_entity_id)


@dataclass
class Episode:
    """Single episodic memory engram stored in layer B.

    Supports four unified knowledge forms:
    - ``kind="triple"``: binary ``(h, r, t)``, optionally with ``time`` and/or
      ``qualifiers`` (temporal and/or hyper-relational knowledge).
    - ``kind="event"``: n-ary event with arbitrary ``roles=[(role_id, ent_id)]``,
      optionally with ``time``.
    """

    episode_id: int
    kind: str  # "triple" | "event"
    h: Optional[int] = None
    r: Optional[int] = None
    t: Optional[int] = None
    qualifiers: Tuple[Qualifier, ...] = ()
    roles: Tuple[Qualifier, ...] = ()
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    confidence: float = 1.0
    hipp_trace: float = 1.0
    semantic_support: float = 0.0
    observation_count: int = 1

    @property
    def is_temporal(self) -> bool:
        return self.t_start is not None and self.t_end is not None

    @property
    def time_midpoint(self) -> Optional[float]:
        if not self.is_temporal:
            return None
        assert self.t_start is not None and self.t_end is not None
        return 0.5 * (self.t_start + self.t_end)


@dataclass
class NSREpisodicConfig(NSRConfig):
    """Configuration extending ``NSRConfig`` with Time Cells, Binding, and CLS."""

    # Extra role channels beyond 2*M (for dedicated qualifier or event roles).
    # When 0, qualifiers and event roles share the [0, 2*M) relation bank.
    num_extra_roles: int = 0

    # ------------------------------------------------------------------
    # Time Cell population (T)
    # ------------------------------------------------------------------
    num_time_cells: int = 32
    time_min: Optional[float] = None
    time_max: Optional[float] = None
    auto_time_range: bool = True
    time_spacing: str = "linear"  # "linear" | "log"
    time_sigma: Optional[float] = None  # defaults to 1.0 * median bin spacing
    time_gate_threshold: float = 0.1
    time_phase_threshold: float = 0.25
    time_causal_horizon: Optional[float] = None  # max lag for BEFORE/AFTER; None=unbounded
    time_recency_decay: float = 0.15  # used by time_mode="latest"

    # ------------------------------------------------------------------
    # Episodic Binding layer (B)
    # ------------------------------------------------------------------
    # Dynamic T_infer for ERZ-BT is T_infer + 1 (6 steps: R, E, Z, B, Z_out, E_out).
    T_infer_bt: int = 6
    B_noise_threshold: float = 0.0  # minimum synaptic activity in B to fire
    qualifier_mode: str = "strict"  # "strict" | "compatible" | "soft"
    qualifier_compatible_weight: float = 0.85  # weight for un-qualified episodes in compatible mode
    corroborate_duplicates: bool = True  # Hebbian corroboration on repeated identical episodes
    latest_inhibition_beta: float = 0.85  # lateral suppression of stale episodes in "latest" mode

    # ------------------------------------------------------------------
    # Temporal C-layer learning & reasoning
    # ------------------------------------------------------------------
    enable_temporal_C: bool = True
    temporal_C_min_support: float = 0.0  # continuous weighted support threshold
    propagate_qualifiers_in_C: bool = True

    # ------------------------------------------------------------------
    # Complementary Learning Systems (CLS): Fast Hippocampus + Slow Sleep Replay
    # ------------------------------------------------------------------
    cls_replay_cycles: int = 3
    cls_replay_sample_fraction: float = 1.0  # fraction of episodes replayed per cycle
    cls_neocortical_lr: float = 0.25  # slow neocortical integration rate for C rules (EMA mode)
    cls_rule_inertia: float = 2.0  # slow-learning neocortical prior mass (suppresses 1-off noise coincidences)
    cls_homeostatic_decay: float = 0.55  # smooth downscaling for uncorroborated traces
    cls_mismatch_decay: float = 0.40  # additional suppression when neocortex actively predicts another target
    cls_schema_boost: float = 0.90  # weight given to schema corroboration during consolidation
    cls_corroboration_bonus: float = 0.25  # bonus per extra independent observation
    cls_min_trace_floor: float = 0.05  # preserves rare episodic traces without full erasure
    cls_wrr_weight: float = 0.5  # contribution of W_RR channel to schema consistency
    cls_comp_weight: float = 1.0  # contribution of C-layer channel to schema consistency
    cls_noise_prune_threshold: float = 0.0  # optional hard pruning of weak traces after sleep
    cls_geometric_path_scoring: bool = True  # sqrt(a1*a2)*conf avoids quadratic multi-hop penalty under noise


class TimeCellPopulation:
    """Hippocampal CA1-inspired Time Cell population with continuous receptive fields.

    Contains ``N_T`` tuned temporal cells spanning ``[t_min, t_max]`` plus one
    dedicated tonic atemporal cell at index ``N_T`` so timeless semantic facts
    coexist naturally with timestamped and interval-bounded episodes.
    """

    def __init__(
        self,
        num_cells: int,
        t_min: float,
        t_max: float,
        *,
        spacing: str = "linear",
        sigma: Optional[float] = None,
        causal_horizon: Optional[float] = None,
    ):
        self.num_cells = max(2, int(num_cells))
        self.t_min = float(t_min)
        self.t_max = float(t_max) if float(t_max) > float(t_min) else float(t_min) + 1.0
        self.spacing = str(spacing)
        self.span = self.t_max - self.t_min

        if self.spacing == "linear":
            self.centers = np.linspace(self.t_min, self.t_max, self.num_cells, dtype=np.float64)
            step = self.span / max(1, self.num_cells - 1)
            default_sigmas = np.full(self.num_cells, max(1e-6, step), dtype=np.float64)
        elif self.spacing == "log":
            # Weber-Fechner log-compressed spacing (denser near t_max / recent end
            # or t_min; here anchored from t_min so early-to-late spacing expands
            # smoothly like hippocampal Laplace time cells).
            grid = np.geomspace(1.0, self.span + 1.0, self.num_cells) - 1.0
            self.centers = self.t_min + grid
            diffs = np.diff(self.centers)
            default_sigmas = np.empty(self.num_cells, dtype=np.float64)
            default_sigmas[0] = max(1e-6, diffs[0])
            default_sigmas[-1] = max(1e-6, diffs[-1])
            if self.num_cells > 2:
                default_sigmas[1:-1] = np.maximum(1e-6, 0.5 * (diffs[:-1] + diffs[1:]))
        else:
            raise ValueError("time_spacing must be 'linear' or 'log'")

        if sigma is not None:
            self.sigmas = np.full(self.num_cells, max(1e-6, float(sigma)), dtype=np.float64)
        else:
            self.sigmas = default_sigmas

        self.atemporal_idx = self.num_cells
        self.dim = self.num_cells + 1

        # Asymmetric lateral temporal-order projections W_TT_before[i, j]:
        # positive when cell i strictly precedes cell j (mu_i < mu_j).
        # Used for purely neural temporal-order phase readout & causal gating.
        diff = self.centers[None, :] - self.centers[:, None]  # (N_T, N_T): mu_j - mu_i
        strict_before = (diff > 1e-9).astype(np.float64)
        if causal_horizon is not None and float(causal_horizon) > 0.0:
            horizon_mask = np.exp(-np.maximum(0.0, diff) / float(causal_horizon)) * (
                diff <= float(causal_horizon) * 3.0
            )
            self.W_TT_before = strict_before * horizon_mask
        else:
            # Gentle decay with temporal distance keeps nearby causal pairs strong
            # while still supporting long-horizon ordering.
            self.W_TT_before = strict_before * np.exp(
                -np.maximum(0.0, diff) / max(1e-6, 2.0 * self.span)
            )
        # Inclusive forward/backward reach matrices (mu_j >= mu_i and mu_j <= mu_i).
        self.W_TT_after_or_eq = (diff >= -1e-9).astype(np.float64)
        self.W_TT_before_or_eq = (diff <= 1e-9).astype(np.float64)

    def encode_interval(self, t_start: float, t_end: float) -> np.ndarray:
        """Encode ``[t_start, t_end]`` (point when equal) into a Time-Cell vector."""
        a, b = float(min(t_start, t_end)), float(max(t_start, t_end))
        dist = np.maximum(0.0, np.maximum(a - self.centers, self.centers - b))
        tuned = np.exp(-0.5 * (dist / self.sigmas) ** 2)
        vec = np.zeros(self.dim, dtype=np.float64)
        vec[: self.num_cells] = tuned
        vec[self.atemporal_idx] = 0.0
        return vec

    def encode_atemporal(self) -> np.ndarray:
        """Encode a timeless/static fact: fires uniformly across all time cells."""
        return np.ones(self.dim, dtype=np.float64)

    def encode_query(
        self,
        time: TimeSpec,
        *,
        mode: str = "at",
        recency_decay: float = 0.15,
    ) -> Optional[np.ndarray]:
        """Build the Time-Cell query population ``X_T`` for a temporal cue."""
        if time is None and mode != "latest":
            return None

        if mode == "latest":
            cutoff = self.t_max if time is None else (
                float(time[1]) if isinstance(time, tuple) else float(time)
            )
            # Exponentially rising ramp toward cutoff; cells beyond cutoff silent.
            vec = np.zeros(self.dim, dtype=np.float64)
            valid = self.centers <= cutoff + 1e-9
            scale = max(1e-6, self.span)
            if recency_decay > 0.0:
                ramp = np.exp(-float(recency_decay) * np.maximum(0.0, cutoff - self.centers) / (scale / max(1.0, self.num_cells * 0.25)))
            else:
                ramp = np.ones(self.num_cells, dtype=np.float64)
            vec[: self.num_cells] = np.where(valid, ramp, 0.0)
            vec[self.atemporal_idx] = 0.5
            return vec

        if isinstance(time, tuple):
            t_a, t_b = float(time[0]), float(time[1])
        else:
            t_a = t_b = float(time)  # type: ignore[arg-type]

        if mode == "at":
            return self.encode_interval(t_a, t_b)
        if mode == "before":
            if t_b < self.t_min - 1e-9:
                vec = np.zeros(self.dim, dtype=np.float64)
                vec[self.atemporal_idx] = 1.0
                return vec
            return self.encode_interval(self.t_min, min(t_b, self.t_max))
        if mode == "after":
            if t_a > self.t_max + 1e-9:
                vec = np.zeros(self.dim, dtype=np.float64)
                vec[self.atemporal_idx] = 1.0
                return vec
            return self.encode_interval(max(t_a, self.t_min), self.t_max)
        raise ValueError("time_mode must be 'at', 'before', 'after', or 'latest'")

    def temporal_overlap(self, u: np.ndarray, v: np.ndarray) -> float:
        """Divisive-normalized Time-Cell overlap in ``[0, 1]``."""
        u_t = u[: self.num_cells]
        v_t = v[: self.num_cells]
        nu = float(np.dot(u_t, u_t))
        nv = float(np.dot(v_t, v_t))
        denom = min(nu, nv)
        if denom <= 1e-12:
            return float(u[self.atemporal_idx] * v[self.atemporal_idx])
        return float(np.clip(np.dot(u_t, v_t) / denom, 0.0, 1.0))

    def temporal_order_scores(self, u1: np.ndarray, u2: np.ndarray) -> Tuple[float, float, float]:
        """Compute purely neural ``(overlap, before, after)`` scores from Time Cells."""
        ov = self.temporal_overlap(u1, u2)
        t1 = u1[: self.num_cells]
        t2 = u2[: self.num_cells]
        s1 = float(t1.sum())
        s2 = float(t2.sum())
        if s1 <= 1e-12 or s2 <= 1e-12:
            return ov, 0.0, 0.0
        p1 = t1 / s1
        p2 = t2 / s2
        bef = float(p1 @ self.W_TT_before @ p2)
        aft = float(p2 @ self.W_TT_before @ p1)
        return ov, bef, aft

    def decode_population_vector(self, x_t: np.ndarray) -> Tuple[Optional[float], float]:
        """Decode continuous timestamp estimate and peak confidence from ``X_T``."""
        tuned = np.maximum(0.0, np.asarray(x_t[: self.num_cells], dtype=np.float64))
        total = float(tuned.sum())
        if total <= 1e-12:
            return None, 0.0
        # Sharpen slightly (power 2) to reduce boundary pull on multi-cell peaks.
        weights = tuned * tuned
        w_sum = float(weights.sum())
        est = float(np.dot(self.centers, weights) / w_sum)
        peak = float(tuned.max())
        return est, peak

    def decode_modes(self, x_t: np.ndarray, *, rel_threshold: float = 0.25) -> List[Tuple[float, float]]:
        """Detect distinct temporal modes (local peaks) for multi-era / ping-pong episodes."""
        tuned = np.maximum(0.0, np.asarray(x_t[: self.num_cells], dtype=np.float64))
        peak_max = float(tuned.max()) if len(tuned) else 0.0
        if peak_max <= 1e-12:
            return []
        cutoff = peak_max * float(rel_threshold)
        modes: List[Tuple[float, float]] = []
        n = len(tuned)
        for i in range(n):
            v = float(tuned[i])
            if v < cutoff:
                continue
            left_ok = (i == 0) or (v >= float(tuned[i - 1]) - 1e-12)
            right_ok = (i == n - 1) or (v > float(tuned[i + 1]) + 1e-12)
            if left_ok and right_ok:
                # Local 3-cell weighted centroid around the peak
                lo = max(0, i - 1)
                hi = min(n, i + 2)
                w = tuned[lo:hi] ** 2
                center = float(np.dot(self.centers[lo:hi], w) / max(1e-12, float(w.sum())))
                modes.append((center, v))
        return modes


class NSRDynamicEpisodic(NSRDynamicERZC):
    """Faithful Dynamic NSR upgraded with Time Cells, Episodic Binding, and CLS Replay.

    Architecture: ``E - R - Z - B - T - C``
    - Inherits exact C-layer WTA reasoning and 4-step C-layer learning dynamics
      from ``NSRDynamicERZC``.
    - Replaces direct ``Z <-> Z`` hops with ``Z -> B (gated by T & Q) -> Z`` so
      every fact/event keeps its episodic identity, temporal receptive field,
      hyper-relational qualifiers, and synaptic reliability.
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        cfg: Optional[NSREpisodicConfig] = None,
    ):
        self.ecfg = cfg if cfg is not None else NSREpisodicConfig()
        super().__init__(num_entities, num_relations, self.ecfg)

        # Total role channels in Z: 2*M primary directed relations + optional extra roles.
        self.K_extra = max(0, int(self.ecfg.num_extra_roles))
        self.K_total = self.K + self.K_extra
        self.NZ_total = self.N * self.K_total

        # Extended E -> Z projection covering all K_total role channels.
        z_rows = np.arange(self.NZ_total, dtype=np.int64)
        e_cols = np.repeat(np.arange(self.N, dtype=np.int64), self.K_total)
        self.W_EZ_ext = sp.csr_matrix(
            (np.ones(self.NZ_total, dtype=float), (z_rows, e_cols)),
            shape=(self.NZ_total, self.N),
        )

        # Episodic Binding store (layer B)
        self.episodes: List[Episode] = []
        self._episode_signature_index: Dict[tuple, int] = {}

        # Sparse episodic synaptic matrices (lazily rebuilt on _ensure_episodic_sparse)
        self._ep_dirty = True
        self._W_ZR_ext: Optional[sp.csr_matrix] = None  # (K_total, NZ_total)
        self._W_ZR_primary: Optional[sp.csr_matrix] = None  # (K, NZ_total)
        self._W_ZR_primary_T: Optional[sp.csr_matrix] = None  # (NZ_total, K)
        self._active_hr_set: set[Tuple[int, int]] = set()
        self._W_BZ_primary: Optional[sp.csr_matrix] = None  # (N_B, NZ_total)
        self._W_ZB_primary: Optional[sp.csr_matrix] = None  # (NZ_total, N_B) unweighted
        self._W_BZ_qual: Optional[sp.csr_matrix] = None  # (N_B, NZ_total)
        self._W_ZB_qual: Optional[sp.csr_matrix] = None  # (NZ_total, N_B) unweighted
        self._W_B_qrole: Optional[sp.csr_matrix] = None  # (N_B, K_total) which qual roles an ep has
        self._W_BZ_event: Optional[sp.csr_matrix] = None  # (N_B, NZ_total)
        self._W_ZB_event: Optional[sp.csr_matrix] = None  # (NZ_total, N_B) unweighted
        self._ep_is_triple: np.ndarray = np.zeros(0, dtype=bool)
        self._ep_is_event: np.ndarray = np.zeros(0, dtype=bool)
        self._ep_reliability: np.ndarray = np.zeros(0, dtype=np.float64)
        self._ep_time_mid: np.ndarray = np.zeros(0, dtype=np.float64)
        self._ep_has_time: np.ndarray = np.zeros(0, dtype=bool)

        # Time Cell population & B <-> T projection
        self.time_cells: Optional[TimeCellPopulation] = None
        self._W_BT: np.ndarray = np.zeros((0, 1), dtype=np.float64)
        self._W_BT_norm2: np.ndarray = np.zeros(0, dtype=np.float64)

        # Temporally-typed C-layer rule tensors: shape (3, K, K, K) for OVERLAP/BEFORE/AFTER
        self.W_comp_temporal = np.zeros((3, self.K, self.K, self.K), dtype=np.float32)
        self.C_support_temporal = np.zeros((3, self.K, self.K), dtype=np.float64)
        self.C_hit_temporal = np.zeros((3, self.K, self.K, self.K), dtype=np.float64)

        # Separate ERZ-BT cache (stores neural dynamics outputs, never raw lookups)
        self._erz_bt_cache: Dict[tuple, Tuple[Dict[int, float], Dict[int, List[Tuple[int, float]]]]] = {}
        self.cls_stats: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # Indexing helpers
    # ------------------------------------------------------------------
    def z_ext_idx(self, entity: int, role: int) -> int:
        return int(entity) * self.K_total + int(role)

    def _validate_entity(self, entity: int) -> int:
        e = int(entity)
        if not (0 <= e < self.N):
            raise ValueError(f"Entity out of range: {e} not in [0, {self.N})")
        return e

    def _validate_primary_rel(self, rel: int) -> int:
        r = int(rel)
        if not (0 <= r < self.M):
            raise ValueError(f"Primary relation out of range: {r} not in [0, {self.M})")
        return r

    def _validate_role(self, role: int) -> int:
        r = int(role)
        if not (0 <= r < self.K_total):
            raise ValueError(f"Role out of range: {r} not in [0, {self.K_total})")
        return r

    @staticmethod
    def _parse_time(time: TimeSpec) -> Tuple[Optional[float], Optional[float]]:
        if time is None:
            return None, None
        if isinstance(time, tuple):
            a, b = float(time[0]), float(time[1])
            return min(a, b), max(a, b)
        v = float(time)
        return v, v

    @staticmethod
    def _normalize_qualifiers(
        qualifiers: Optional[Union[Mapping[int, int], Iterable[Qualifier]]],
    ) -> Tuple[Qualifier, ...]:
        if qualifiers is None:
            return ()
        items = qualifiers.items() if isinstance(qualifiers, Mapping) else qualifiers
        return tuple(sorted((int(q), int(v)) for q, v in items))

    # ------------------------------------------------------------------
    # Episodic Encoding (static, temporal, hyper-relational, n-ary events, noisy)
    # ------------------------------------------------------------------
    def encode_episode(
        self,
        *,
        h: Optional[int] = None,
        r: Optional[int] = None,
        t: Optional[int] = None,
        qualifiers: Optional[Union[Mapping[int, int], Iterable[Qualifier]]] = None,
        roles: Optional[Union[Mapping[int, int], Iterable[Qualifier]]] = None,
        time: TimeSpec = None,
        confidence: float = 1.0,
    ) -> int:
        """Bind a single fact or n-ary event into an Episodic Engram cell in layer B."""
        conf = float(np.clip(confidence, 1e-4, 1.0))
        t_start, t_end = self._parse_time(time)

        if roles is not None:
            norm_roles = self._normalize_qualifiers(roles)
            if len(norm_roles) < 2:
                raise ValueError("An event episode must contain at least 2 (role, entity) bindings")
            for role_id, ent_id in norm_roles:
                self._validate_role(role_id)
                self._validate_entity(ent_id)
            sig = ("event", norm_roles, t_start, t_end)
            if self.ecfg.corroborate_duplicates and sig in self._episode_signature_index:
                ep_id = self._episode_signature_index[sig]
                ep = self.episodes[ep_id]
                ep.hipp_trace = float(1.0 - (1.0 - ep.hipp_trace) * (1.0 - conf))
                ep.confidence = float(1.0 - (1.0 - ep.confidence) * (1.0 - conf))
                ep.observation_count += 1
                self._ep_dirty = True
                self._erz_bt_cache.clear()
                return ep_id

            ep_id = len(self.episodes)
            ep = Episode(
                episode_id=ep_id,
                kind="event",
                roles=norm_roles,
                t_start=t_start,
                t_end=t_end,
                confidence=conf,
                hipp_trace=conf,
            )
            self.episodes.append(ep)
            self._episode_signature_index[sig] = ep_id
            self._ep_dirty = True
            self._erz_bt_cache.clear()
            return ep_id

        # Binary / temporal / hyper-relational triple episode
        if h is None or r is None or t is None:
            raise ValueError("Provide either (h, r, t) or roles=... to encode_episode")
        hi = self._validate_entity(h)
        ri = self._validate_primary_rel(r)
        ti = self._validate_entity(t)
        norm_quals = self._normalize_qualifiers(qualifiers)
        for q_rel, q_ent in norm_quals:
            self._validate_role(q_rel)
            self._validate_entity(q_ent)

        sig = ("triple", hi, ri, ti, norm_quals, t_start, t_end)
        if self.ecfg.corroborate_duplicates and sig in self._episode_signature_index:
            ep_id = self._episode_signature_index[sig]
            ep = self.episodes[ep_id]
            ep.hipp_trace = float(1.0 - (1.0 - ep.hipp_trace) * (1.0 - conf))
            ep.confidence = float(1.0 - (1.0 - ep.confidence) * (1.0 - conf))
            ep.observation_count += 1
            self._ep_dirty = True
            self._erz_bt_cache.clear()
            return ep_id

        ep_id = len(self.episodes)
        ep = Episode(
            episode_id=ep_id,
            kind="triple",
            h=hi,
            r=ri,
            t=ti,
            qualifiers=norm_quals,
            t_start=t_start,
            t_end=t_end,
            confidence=conf,
            hipp_trace=conf,
        )
        self.episodes.append(ep)
        self._episode_signature_index[sig] = ep_id

        # Keep base class encoded_triples & ERZ entries synchronized for exact compatibility.
        r_inv = ri + self.M
        z_head = self.z_idx(hi, ri)
        z_tail_inv = self.z_idx(ti, r_inv)
        self._zr_entries[(ri, z_head)] = 1.0
        self._zr_entries[(r_inv, z_tail_inv)] = 1.0
        strength = float(self.cfg.w_zz_strength)
        self._zz_entries[(z_head, z_tail_inv)] = strength
        self._zz_entries[(z_tail_inv, z_head)] = strength
        self._encoded_triples.append((hi, ri, ti))

        self._sparse_dirty = True
        self._ep_dirty = True
        self._erz_cache.clear()
        self._erz_bt_cache.clear()
        return ep_id

    def encode_triples(self, triples: Iterable[Triple]) -> "NSRDynamicEpisodic":
        """Encode static clean triples (100% API-compatible with ``NSRDynamicERZC``)."""
        for raw_h, raw_r, raw_t in triples:
            self.encode_episode(h=int(raw_h), r=int(raw_r), t=int(raw_t), confidence=1.0)
        return self

    def encode_temporal_facts(
        self,
        facts: Iterable[Tuple],
    ) -> "NSRDynamicEpisodic":
        """Encode temporal facts: ``(h, r, t, ts)``, ``(h, r, t, t_start, t_end)``,
        or ``(h, r, t, t_start, t_end, confidence)``."""
        for item in facts:
            if len(item) == 4:
                h, r, t, ts = item
                self.encode_episode(h=h, r=r, t=t, time=ts, confidence=1.0)
            elif len(item) == 5:
                h, r, t, t_s, t_e = item
                self.encode_episode(h=h, r=r, t=t, time=(t_s, t_e), confidence=1.0)
            elif len(item) == 6:
                h, r, t, t_s, t_e, conf = item
                self.encode_episode(h=h, r=r, t=t, time=(t_s, t_e), confidence=conf)
            else:
                raise ValueError(f"Expected 4, 5, or 6 elements in temporal fact, got {len(item)}")
        return self

    def encode_hyper_relational_facts(
        self,
        facts: Iterable[Tuple],
    ) -> "NSRDynamicEpisodic":
        """Encode hyper-relational facts:
        ``(h, r, t, qualifiers)``, ``(h, r, t, qualifiers, time)``, or
        ``(h, r, t, qualifiers, time, confidence)``."""
        for item in facts:
            if len(item) == 4:
                h, r, t, quals = item
                self.encode_episode(h=h, r=r, t=t, qualifiers=quals)
            elif len(item) == 5:
                h, r, t, quals, time_val = item
                self.encode_episode(h=h, r=r, t=t, qualifiers=quals, time=time_val)
            elif len(item) == 6:
                h, r, t, quals, time_val, conf = item
                self.encode_episode(
                    h=h, r=r, t=t, qualifiers=quals, time=time_val, confidence=conf
                )
            else:
                raise ValueError(f"Expected 4-6 elements in hyper-relational fact, got {len(item)}")
        return self

    def encode_events(
        self,
        events: Iterable[Mapping[str, object]],
    ) -> "NSRDynamicEpisodic":
        """Encode n-ary events: dicts with ``roles``, optional ``time``, ``confidence``."""
        for ev in events:
            self.encode_episode(
                roles=ev["roles"],  # type: ignore[arg-type]
                time=ev.get("time", None),  # type: ignore[arg-type]
                confidence=float(ev.get("confidence", 1.0)),  # type: ignore[arg-type]
            )
        return self

    # ------------------------------------------------------------------
    # Build sparse E-R-Z-B-T synaptic matrices & Time Cell population
    # ------------------------------------------------------------------
    def _build_time_cells(self) -> TimeCellPopulation:
        ts_values: List[float] = []
        for ep in self.episodes:
            if ep.is_temporal:
                assert ep.t_start is not None and ep.t_end is not None
                ts_values.append(ep.t_start)
                ts_values.append(ep.t_end)

        if self.ecfg.time_min is not None and self.ecfg.time_max is not None and not self.ecfg.auto_time_range:
            t_min = float(self.ecfg.time_min)
            t_max = float(self.ecfg.time_max)
        elif ts_values:
            data_min, data_max = min(ts_values), max(ts_values)
            t_min = data_min if self.ecfg.time_min is None else min(data_min, float(self.ecfg.time_min))
            t_max = data_max if self.ecfg.time_max is None else max(data_max, float(self.ecfg.time_max))
            if t_max <= t_min:
                t_max = t_min + 1.0
        else:
            t_min = 0.0 if self.ecfg.time_min is None else float(self.ecfg.time_min)
            t_max = 100.0 if self.ecfg.time_max is None else float(self.ecfg.time_max)

        return TimeCellPopulation(
            num_cells=self.ecfg.num_time_cells,
            t_min=t_min,
            t_max=t_max,
            spacing=self.ecfg.time_spacing,
            sigma=self.ecfg.time_sigma,
            causal_horizon=self.ecfg.time_causal_horizon,
        )

    def _ensure_episodic_sparse(self) -> None:
        if not self._ep_dirty and self._W_BZ_primary is not None:
            return

        n_ep = len(self.episodes)
        zr_entries: Dict[Tuple[int, int], float] = {}
        bz_prim: Dict[Tuple[int, int], float] = {}
        zb_prim: Dict[Tuple[int, int], float] = {}
        bz_qual: Dict[Tuple[int, int], float] = {}
        zb_qual: Dict[Tuple[int, int], float] = {}
        b_qrole: Dict[Tuple[int, int], float] = {}
        bz_ev: Dict[Tuple[int, int], float] = {}
        zb_ev: Dict[Tuple[int, int], float] = {}

        is_triple = np.zeros(n_ep, dtype=bool)
        is_event = np.zeros(n_ep, dtype=bool)
        reliability = np.zeros(n_ep, dtype=np.float64)
        time_mid = np.zeros(n_ep, dtype=np.float64)
        has_time = np.zeros(n_ep, dtype=bool)

        self.time_cells = self._build_time_cells()
        W_BT = np.zeros((n_ep, self.time_cells.dim), dtype=np.float64)

        for idx, ep in enumerate(self.episodes):
            reliability[idx] = float(np.clip(ep.confidence, 0.0, 1.0))
            if ep.is_temporal:
                assert ep.t_start is not None and ep.t_end is not None
                W_BT[idx] = self.time_cells.encode_interval(ep.t_start, ep.t_end)
                time_mid[idx] = 0.5 * (ep.t_start + ep.t_end)
                has_time[idx] = True
            else:
                W_BT[idx] = self.time_cells.encode_atemporal()
                time_mid[idx] = 0.0
                has_time[idx] = False

            if ep.kind == "triple":
                assert ep.h is not None and ep.r is not None and ep.t is not None
                is_triple[idx] = True
                r_inv = ep.r + self.M
                z_h = self.z_ext_idx(ep.h, ep.r)
                z_t = self.z_ext_idx(ep.t, r_inv)

                zr_entries[(ep.r, z_h)] = 1.0
                zr_entries[(r_inv, z_t)] = 1.0

                bz_prim[(idx, z_h)] = 1.0
                bz_prim[(idx, z_t)] = 1.0
                zb_prim[(z_h, idx)] = 1.0
                zb_prim[(z_t, idx)] = 1.0

                for q_rel, q_ent in ep.qualifiers:
                    z_q = self.z_ext_idx(q_ent, q_rel)
                    zr_entries[(q_rel, z_q)] = 1.0
                    bz_qual[(idx, z_q)] = 1.0
                    zb_qual[(z_q, idx)] = 1.0
                    b_qrole[(idx, q_rel)] = 1.0
            else:
                is_event[idx] = True
                for role_id, ent_id in ep.roles:
                    z_r = self.z_ext_idx(ent_id, role_id)
                    zr_entries[(role_id, z_r)] = 1.0
                    bz_ev[(idx, z_r)] = 1.0
                    zb_ev[(z_r, idx)] = 1.0

        self._W_ZR_ext = self._csr_from_entries(zr_entries, (self.K_total, self.NZ_total))
        self._W_ZR_primary = self._W_ZR_ext[: self.K, :].tocsr()
        self._W_ZR_primary_T = self._W_ZR_primary.T.tocsr()
        self._active_hr_set = {
            (ep.h, ep.r) for ep in self.episodes if ep.kind == "triple" and ep.h is not None and ep.r is not None
        } | {
            (ep.t, ep.r + self.M) for ep in self.episodes if ep.kind == "triple" and ep.t is not None and ep.r is not None
        }
        self._W_BZ_primary = self._csr_from_entries(bz_prim, (n_ep, self.NZ_total))
        self._W_ZB_primary = self._csr_from_entries(zb_prim, (self.NZ_total, n_ep))
        self._W_BZ_qual = self._csr_from_entries(bz_qual, (n_ep, self.NZ_total))
        self._W_ZB_qual = self._csr_from_entries(zb_qual, (self.NZ_total, n_ep))
        self._W_B_qrole = self._csr_from_entries(b_qrole, (n_ep, self.K_total))
        self._W_BZ_event = self._csr_from_entries(bz_ev, (n_ep, self.NZ_total))
        self._W_ZB_event = self._csr_from_entries(zb_ev, (self.NZ_total, n_ep))

        self._ep_is_triple = is_triple
        self._ep_is_event = is_event
        self._ep_reliability = reliability
        self._ep_time_mid = time_mid
        self._ep_has_time = has_time

        self._W_BT = W_BT
        self._W_BT_norm2 = np.sum(W_BT[:, : self.time_cells.num_cells] ** 2, axis=1)
        self._ep_dirty = False

    def _compute_time_gate(
        self,
        X_T: Optional[np.ndarray],
        *,
        time_mode: str = "at",
        active_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute apical Time-Cell gate ``g_T`` in ``[0, 1]^{N_B}`` via divisive normalization."""
        self._ensure_episodic_sparse()
        n_ep = len(self.episodes)
        if n_ep == 0:
            return np.zeros(0, dtype=np.float64)
        if X_T is None:
            return np.ones(n_ep, dtype=np.float64)

        assert self.time_cells is not None
        nt = self.time_cells.num_cells
        x_tuned = X_T[:nt]
        x_norm2 = float(np.dot(x_tuned, x_tuned))
        x_peak = float(x_tuned.max()) if nt > 0 else 0.0

        if x_norm2 <= 1e-12:
            # Out-of-range temporal cue: no temporal cells fired!
            # Temporal episodes MUST stay silent (0.0); timeless static episodes remain valid.
            atemp_val = float(X_T[self.time_cells.atemporal_idx]) if time_mode == "latest" else 1.0
            return np.where(self._ep_has_time, 0.0, atemp_val)

        if time_mode == "latest":
            # In "latest" mode, score by recency-weighted peak match against ramp X_T.
            dot = self._W_BT[:, :nt] @ x_tuned
            denom = np.maximum(1e-12, self._W_BT[:, :nt].sum(axis=1))
            # For point/interval episodes, average ramp value over their active window.
            raw = np.where(
                self._ep_has_time,
                dot / denom,
                float(X_T[self.time_cells.atemporal_idx]),
            )
            g_T = np.clip(raw, 0.0, 1.0)
            # Lateral temporal inhibition among competing active episodes:
            # suppress episodes far behind the most recent active matching episode.
            if active_mask is not None and self.ecfg.latest_inhibition_beta > 0.0:
                cand = active_mask & self._ep_has_time & (g_T > 0.0)
                if np.any(cand):
                    max_score = float(g_T[cand].max())
                    if max_score > 1e-9:
                        rel_ratio = g_T / max_score
                        # Sharpen via lateral competition so the latest state dominates.
                        g_T = np.where(
                            cand,
                            g_T * (rel_ratio ** (1.0 + 4.0 * float(self.ecfg.latest_inhibition_beta))),
                            g_T,
                        )
            return sigma_gate(g_T, float(self.ecfg.time_gate_threshold))

        # Standard divisive-normalized Time-Cell overlap ("at" | "before" | "after").
        # Scale temporal episodes by min(1.0, x_peak) so out-of-range queries whose
        # peak Gaussian response decayed << 1.0 cannot be amplified back to 1.0 by
        # dividing by tiny ||X_T||^2; timeless static episodes stay at 1.0.
        dot = self._W_BT[:, :nt] @ x_tuned
        denom = np.minimum(self._W_BT_norm2, x_norm2)
        overlap = np.where(denom > 1e-12, np.clip(dot / np.maximum(denom, 1e-12), 0.0, 1.0), 0.0)
        peak_scale = min(1.0, max(0.0, x_peak))
        overlap = np.where(self._ep_has_time, overlap * peak_scale, 1.0)
        return sigma_gate(overlap, float(self.ecfg.time_gate_threshold))

    def _compute_qualifier_gate(
        self,
        qualifiers: Sequence[Qualifier],
        *,
        mode: Optional[str] = None,
    ) -> np.ndarray:
        """Compute apical Qualifier coincidence gate ``g_Q`` in ``[0, 1]^{N_B}``."""
        self._ensure_episodic_sparse()
        n_ep = len(self.episodes)
        if n_ep == 0 or not qualifiers:
            return np.ones(n_ep, dtype=np.float64)

        assert self._W_BZ_qual is not None and self._W_B_qrole is not None
        q_mode = self.ecfg.qualifier_mode if mode is None else mode

        # Activate qualifier Z-cells directly (equivalent to E_q + R_q conjunction in Z).
        X_Z_qual = np.zeros(self.NZ_total, dtype=np.float64)
        q_roles = np.zeros(self.K_total, dtype=np.float64)
        unique_quals = tuple(dict.fromkeys((int(q), int(v)) for q, v in qualifiers))
        for q_rel, q_ent in unique_quals:
            self._validate_role(q_rel)
            self._validate_entity(q_ent)
            X_Z_qual[self.z_ext_idx(q_ent, q_rel)] = 1.0
            q_roles[q_rel] = 1.0

        n_q = float(len(unique_quals))
        matched = np.asarray(self._W_BZ_qual @ X_Z_qual).ravel()

        if q_mode == "strict":
            # Exact neural conjunction: threshold = n_q - 1 (same form as eta_Z = 2 - 1).
            return gated_relu(matched, n_q - 1.0)

        if q_mode == "soft":
            return np.clip(matched / n_q, 0.0, 1.0)

        if q_mode == "compatible":
            # Episodes that carry a queried key MUST match its value; episodes
            # lacking that qualifier key remain compatible (neutral weight).
            present = np.asarray(self._W_B_qrole @ q_roles).ravel()
            # Conflict occurs if an episode specifies the key(s) but fewer match than present.
            conflict = matched < (present - 1e-9)
            w_compat = float(self.ecfg.qualifier_compatible_weight)
            # Full match -> 1.0; partial/no key present without conflict -> graded in [w_compat, 1.0].
            frac_explicit = np.clip(matched / n_q, 0.0, 1.0)
            score = w_compat + (1.0 - w_compat) * frac_explicit
            return np.where(conflict, 0.0, score)

        raise ValueError("qualifier_mode must be 'strict', 'compatible', or 'soft'")

    # ------------------------------------------------------------------
    # Six-step synchronous ERZ-BT dynamics (triple / temporal / hyper-relational)
    # ------------------------------------------------------------------
    def _run_erz_bt(
        self,
        start_entity: int,
        relation: int,
        *,
        T: Optional[int] = None,
        use_WRR: bool = True,
        time: TimeSpec = None,
        time_vec: Optional[np.ndarray] = None,
        time_mode: str = "at",
        qualifiers: Optional[Sequence[Qualifier]] = None,
        qualifier_mode: Optional[str] = None,
        exclude_episode_ids: Optional[set[int]] = None,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Tuple[Dict[int, float], Dict[int, List[Tuple[int, float]]]]:
        """Run the synchronous E-R-Z-B-T neural dynamics for a relation query.

        Returns
        -------
        entity_scores : dict[int, float]
            Final ``X_E`` activity for all target entities ``e != h`` with ``X_E[e] > 0``.
        entity_episodes : dict[int, list[(episode_id, activation)]]
            Which episodic engram neurons ``b_e`` drove each readout entity,
            enabling temporal phase chaining in the C-layer and full auditability.
        """
        self._ensure_episodic_sparse()
        h = self._validate_entity(start_entity)
        r = int(relation)
        if not (0 <= r < self.K):
            raise ValueError(f"Query relation out of range: {r} not in [0, {self.K})")

        n_ep = len(self.episodes)
        if n_ep == 0:
            return {}, {}

        # Exact zero-outdegree fast path: if W_RR is off and (h, r) has no encoded Z-R
        # synapse, X_Z at step 3 is guaranteed identically 0 (zero-behavior-change speedup).
        if not use_WRR and recorder is None and (h, r) not in self._active_hr_set:
            return {}, {}

        assert (
            self._W_ZR_primary is not None
            and self._W_ZR_primary_T is not None
            and self._W_BZ_primary is not None
            and self._W_ZB_primary is not None
            and self.time_cells is not None
        )

        steps = int(self.ecfg.T_infer_bt if T is None else max(6, int(T)))
        cfg = self.ecfg

        I_E = np.zeros(self.N, dtype=np.float64)
        I_R = np.zeros(self.K, dtype=np.float64)
        I_E[h] = 1.0
        I_R[r] = 1.0

        # Prepare Time-Cell population X_T
        if time_vec is not None:
            X_T = np.asarray(time_vec, dtype=np.float64)
        else:
            X_T = self.time_cells.encode_query(
                time, mode=time_mode, recency_decay=float(cfg.time_recency_decay)
            )

        # Apical qualifier coincidence gate (constant across the 6-step episode)
        qual_list = tuple(qualifiers) if qualifiers else ()
        g_Q = self._compute_qualifier_gate(qual_list, mode=qualifier_mode)

        # Neural states
        X_E = np.zeros(self.N, dtype=np.float64)
        X_R = np.zeros(self.K, dtype=np.float64)
        X_Z = np.zeros(self.NZ_total, dtype=np.float64)
        X_B = np.zeros(n_ep, dtype=np.float64)

        zero_R = np.zeros(self.K, dtype=np.float64)
        zero_E = np.zeros(self.N, dtype=np.float64)

        # Refractory trace of cue Z-cells (prevents h -> B -> h echo on B -> Z step)
        Z_refractory = np.zeros(self.NZ_total, dtype=np.float64)
        # Track conjugate target roles activated by R at step 2
        target_role_mask = np.zeros(self.K_total, dtype=np.float64)
        # Snapshot of B firing at step 4 for episode provenance
        X_B_fired = np.zeros(n_ep, dtype=np.float64)

        # Only primary triple episodes participate in directed triple retrieval
        triple_mask = self._ep_is_triple.astype(np.float64)
        if exclude_episode_ids:
            triple_mask = triple_mask.copy()
            for eid in exclude_episode_ids:
                if 0 <= eid < n_ep:
                    triple_mask[eid] = 0.0

        # Pre-cached K primary directed relations projection & transpose
        W_ZR_primary_T = self._W_ZR_primary_T

        for step in range(1, steps + 1):
            if cfg.hold_R_until_e_delay and step <= max(1, int(cfg.i_e_delay)):
                inp_R = I_R.copy()
            elif step == 1:
                inp_R = I_R.copy()
            else:
                inp_R = zero_R.copy()
            if step >= int(cfg.inhibit_R_from):
                inp_R -= float(cfg.inhibit_value)

            inp_E = I_E if step == int(cfg.i_e_delay) else zero_E

            # --- Layer B update: Z(t) -> B(t+1), gated by Time Cells T & Qualifiers Q ---
            zb_in = np.asarray(self._W_BZ_primary @ X_Z).ravel()
            basal_B = gated_relu(zb_in, 0.0) * triple_mask
            g_T = self._compute_time_gate(
                X_T,
                time_mode=time_mode,
                active_mask=(basal_B > 0.0) & (g_Q > 0.0),
            )
            raw_B = self._ep_reliability * basal_B * g_T * g_Q
            if cfg.B_noise_threshold > 0.0:
                raw_B = sigma_gate(raw_B, float(cfg.B_noise_threshold))
            X_B_new = np.clip(raw_B, 0.0, 1.0)

            # --- Layer Z update: E(t) + R(t) conjunction OR B(t) -> Z(t+1) retrieval ---
            ez_drive = np.asarray(self.W_EZ_ext @ X_E).ravel()
            rz_drive = np.asarray(W_ZR_primary_T @ sigma_gate(X_R, float(cfg.T_thresh))).ravel()

            # Episodic retrieval B(t) -> Z(t+1), role-gated & refractory-suppressed
            if np.any(X_B > 0.0):
                bz_ret_base = np.asarray(self._W_ZB_primary @ X_B).ravel()
                # Scale by w_zz_strength (matches NSR_Dynamic.py when w_zz_strength != 1)
                bz_ret_base *= float(cfg.w_zz_strength)
                # Apply conjugate target-role top-down mask (reshaped (N, K_total))
                bz_ret_mat = bz_ret_base.reshape(self.N, self.K_total) * target_role_mask[None, :]
                bz_ret = bz_ret_mat.ravel()
                # Suppress Z-cells that fired as cue (refractory period)
                bz_ret = np.where(Z_refractory > 0.0, 0.0, bz_ret)
                bz_drive = bz_ret + float(cfg.b_bias) * (bz_ret > 0.0).astype(np.float64)
            else:
                bz_drive = 0.0

            X_Z_new = gated_relu(ez_drive + rz_drive + bz_drive, float(cfg.eta_Z))

            # --- Layer E readout from Z(t) ---
            readout = X_Z.reshape(self.N, self.K_total).max(axis=1)
            X_E_new = np.clip(
                gated_relu(readout, float(cfg.eta_E)) + inp_E,
                0.0,
                1.0,
            )

            # --- Layer R update (with optional W_RR recurrence) ---
            if use_WRR and cfg.use_rr_recurrence:
                rr_drive = self.W_RR @ X_R
            else:
                rr_drive = zero_R
            X_R_new = np.clip(rr_drive + inp_R, 0.0, 1.0)

            # Record conjugate target roles from step 2 R population (r <-> r^inv)
            if step == int(cfg.i_e_delay):
                active_r = sigma_gate(X_R_new, float(cfg.T_thresh)) > 0.0
                target_role_mask[:] = 0.0
                # Conjugate of forward r (< M) is r + M; conjugate of inverse r (>= M) is r - M
                for rel_idx in np.flatnonzero(active_r):
                    conj = int(rel_idx + self.M) if rel_idx < self.M else int(rel_idx - self.M)
                    target_role_mask[conj] = 1.0

            # Capture step-3 cue Z cells for step-5 refractoriness
            if step == int(cfg.i_e_delay) + 1:
                Z_refractory = (X_Z_new > 0.0).astype(np.float64)

            # Capture step-4 fired B cells for provenance
            if step == int(cfg.i_e_delay) + 2:
                X_B_fired = X_B_new.copy()

            X_E, X_R, X_Z, X_B = X_E_new, X_R_new, X_Z_new, X_B_new

            if recorder is not None:
                recorder.setdefault("erz_bt_steps", []).append(
                    {
                        "step": step,
                        "X_E": X_E.copy(),
                        "X_R": X_R.copy(),
                        "X_Z": X_Z.copy(),
                        "X_B": X_B.copy(),
                        "X_T": None if X_T is None else X_T.copy(),
                    }
                )

        entity_scores = {
            entity: float(X_E[entity])
            for entity in range(self.N)
            if entity != h and X_E[entity] > 0.0
        }

        # Map each readout entity to the fired episodes that supported it.
        entity_episodes: Dict[int, List[Tuple[int, float]]] = {}
        if entity_scores:
            fired_ids = np.flatnonzero(X_B_fired > 0.0)
            for eid in fired_ids:
                ep = self.episodes[int(eid)]
                act = float(X_B_fired[eid])
                # Determine which endpoint is the tail of this directed traversal
                if ep.h == h and ep.t is not None and ep.t in entity_scores:
                    entity_episodes.setdefault(ep.t, []).append((int(eid), act))
                elif ep.t == h and ep.h is not None and ep.h in entity_scores:
                    entity_episodes.setdefault(ep.h, []).append((int(eid), act))

        return entity_scores, entity_episodes

    def _query_single_bt(
        self,
        h: int,
        r: int,
        *,
        T: Optional[int] = None,
        use_WRR: bool = True,
        time: TimeSpec = None,
        time_vec: Optional[np.ndarray] = None,
        time_mode: str = "at",
        qualifiers: Optional[Sequence[Qualifier]] = None,
        qualifier_mode: Optional[str] = None,
        exclude_episode_ids: Optional[set[int]] = None,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Tuple[Dict[int, float], Dict[int, List[Tuple[int, float]]]]:
        steps = int(self.ecfg.T_infer_bt if T is None else T)
        # Filter exclude_episode_ids to episodes actually incident to entity h.
        # Non-incident exclusions cannot affect Z(step 3) -> B(step 4) dynamics,
        # so the exact neural ERZ-BT cache can be safely reused.
        effective_exclude: Optional[set[int]] = None
        if exclude_episode_ids:
            n_ep = len(self.episodes)
            hi = int(h)
            eff = {
                eid
                for eid in exclude_episode_ids
                if 0 <= eid < n_ep and (self.episodes[eid].h == hi or self.episodes[eid].t == hi)
            }
            if eff:
                effective_exclude = eff

        can_cache = (
            self.cfg.enable_erz_cache
            and recorder is None
            and time_vec is None
            and effective_exclude is None
        )
        if can_cache:
            q_key = tuple(sorted((int(q), int(v)) for q, v in (qualifiers or ())))
            t_key = None if time is None else (
                (float(time[0]), float(time[1])) if isinstance(time, tuple) else float(time)
            )
            key = (
                int(h),
                int(r),
                steps,
                bool(use_WRR),
                float(self.cfg.T_thresh),
                t_key,
                str(time_mode),
                q_key,
                str(self.ecfg.qualifier_mode if qualifier_mode is None else qualifier_mode),
            )
            cached = self._erz_bt_cache.get(key)
            if cached is not None:
                return cached
            res = self._run_erz_bt(
                int(h),
                int(r),
                T=steps,
                use_WRR=bool(use_WRR),
                time=time,
                time_mode=time_mode,
                qualifiers=qualifiers,
                qualifier_mode=qualifier_mode,
            )
            self._erz_bt_cache[key] = res
            return res

        return self._run_erz_bt(
            int(h),
            int(r),
            T=steps,
            use_WRR=bool(use_WRR),
            time=time,
            time_vec=time_vec,
            time_mode=time_mode,
            qualifiers=qualifiers,
            qualifier_mode=qualifier_mode,
            exclude_episode_ids=effective_exclude,
            recorder=recorder,
        )

    # Override base _query_single so any inherited helper uses the ERZ-BT circuit.
    def _query_single(
        self,
        h: int,
        r: int,
        *,
        T: Optional[int] = None,
        use_WRR: bool = True,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Dict[int, float]:
        # Note: pass T=None so ERZ-BT runs its full 6-step (E-R-Z-B-Z-E) cycle.
        scores, _ = self._query_single_bt(
            int(h),
            int(r),
            T=self.ecfg.T_infer_bt if T is None else max(int(T), self.ecfg.T_infer_bt),
            use_WRR=bool(use_WRR),
            recorder=recorder,
        )
        return scores

    # ------------------------------------------------------------------
    # Hyper-Relational Qualifier Completion & N-ary Event Pattern Completion
    # ------------------------------------------------------------------
    def query_qualifier(
        self,
        h: int,
        r: int,
        t: int,
        target_qualifier_role: int,
        *,
        time: TimeSpec = None,
        time_mode: str = "at",
        extra_qualifiers: Optional[Sequence[Qualifier]] = None,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Dict[int, float]:
        """Complete a qualifier value ``(h, r, t, target_q=?)`` via ``Z -> B -> Z_qual -> E``."""
        self._ensure_episodic_sparse()
        hi = self._validate_entity(h)
        ri = self._validate_primary_rel(r)
        ti = self._validate_entity(t)
        q_target = self._validate_role(target_qualifier_role)
        n_ep = len(self.episodes)
        if n_ep == 0:
            return {}

        assert (
            self._W_BZ_primary is not None
            and self._W_ZB_qual is not None
            and self.time_cells is not None
        )

        # Conjunctive head+tail Z cue: both z(h, r) and z(t, r_inv) must activate b_e (threshold = 2 - 1 = 1).
        X_Z_cue = np.zeros(self.NZ_total, dtype=np.float64)
        X_Z_cue[self.z_ext_idx(hi, ri)] = 1.0
        X_Z_cue[self.z_ext_idx(ti, ri + self.M)] = 1.0

        zb_in = np.asarray(self._W_BZ_primary @ X_Z_cue).ravel()
        basal_B = gated_relu(zb_in, 1.0) * self._ep_is_triple.astype(np.float64)

        X_T = self.time_cells.encode_query(
            time, mode=time_mode, recency_decay=float(self.ecfg.time_recency_decay)
        )
        g_Q = self._compute_qualifier_gate(extra_qualifiers or ())
        g_T = self._compute_time_gate(X_T, time_mode=time_mode, active_mask=(basal_B > 0.0) & (g_Q > 0.0))

        X_B = np.clip(self._ep_reliability * basal_B * g_T * g_Q, 0.0, 1.0)
        if self.ecfg.B_noise_threshold > 0.0:
            X_B = sigma_gate(X_B, float(self.ecfg.B_noise_threshold))

        # Top-down target qualifier role readout: B -> Z_qual (masked to q_target) -> E
        X_Z_out = np.asarray(self._W_ZB_qual @ X_B).ravel().reshape(self.N, self.K_total)
        X_E = np.clip(gated_relu(X_Z_out[:, q_target], float(self.cfg.eta_E)), 0.0, 1.0)

        if recorder is not None:
            recorder["qualifier_query"] = {
                "X_B": X_B.copy(),
                "X_T": None if X_T is None else X_T.copy(),
                "X_E": X_E.copy(),
            }
        return {e: float(X_E[e]) for e in range(self.N) if X_E[e] > 0.0}

    def query_event(
        self,
        cues: Union[Mapping[int, int], Sequence[Qualifier]],
        target_role: int,
        *,
        time: TimeSpec = None,
        time_mode: str = "at",
        cue_mode: str = "strict",  # "strict" | "soft"
        include_triples: bool = False,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Dict[int, float]:
        """N-ary event pattern completion: given partial ``{role: entity}`` cues
        (and optional time cue), retrieve entities bound to ``target_role``."""
        self._ensure_episodic_sparse()
        n_ep = len(self.episodes)
        if n_ep == 0:
            return {}

        t_role = self._validate_role(target_role)
        cue_list = self._normalize_qualifiers(cues)
        if not cue_list:
            raise ValueError("query_event requires at least one (role, entity) cue")

        assert (
            self._W_BZ_event is not None
            and self._W_ZB_event is not None
            and self._W_BZ_primary is not None
            and self._W_ZB_primary is not None
            and self._W_BZ_qual is not None
            and self._W_ZB_qual is not None
            and self.time_cells is not None
        )

        # Step 1-3: E + R conjunction activates all cue Z cells simultaneously.
        X_Z_cue = np.zeros(self.NZ_total, dtype=np.float64)
        for role_id, ent_id in cue_list:
            self._validate_role(role_id)
            self._validate_entity(ent_id)
            X_Z_cue[self.z_ext_idx(ent_id, role_id)] = 1.0

        # Step 4: Z -> B conjunctive binding
        if include_triples:
            W_BZ_all = self._W_BZ_event + self._W_BZ_primary + self._W_BZ_qual
            W_ZB_all = self._W_ZB_event + self._W_ZB_primary + self._W_ZB_qual
            ep_mask = np.ones(n_ep, dtype=np.float64)
        else:
            W_BZ_all = self._W_BZ_event
            W_ZB_all = self._W_ZB_event
            ep_mask = self._ep_is_event.astype(np.float64)

        zb_in = np.asarray(W_BZ_all @ X_Z_cue).ravel()
        n_cues = float(len(cue_list))
        if cue_mode == "strict":
            basal_B = gated_relu(zb_in, n_cues - 1.0) * ep_mask
        elif cue_mode == "soft":
            basal_B = np.clip(zb_in / n_cues, 0.0, 1.0) * ep_mask
        else:
            raise ValueError("cue_mode must be 'strict' or 'soft'")

        X_T = self.time_cells.encode_query(
            time, mode=time_mode, recency_decay=float(self.ecfg.time_recency_decay)
        )
        g_T = self._compute_time_gate(X_T, time_mode=time_mode, active_mask=(basal_B > 0.0))

        X_B = np.clip(self._ep_reliability * basal_B * g_T, 0.0, 1.0)
        if self.ecfg.B_noise_threshold > 0.0:
            X_B = sigma_gate(X_B, float(self.ecfg.B_noise_threshold))

        # Step 5-6: B -> Z (top-down masked to target_role, refractory on cue Z cells) -> E
        X_Z_ret = np.asarray(W_ZB_all @ X_B).ravel()
        X_Z_ret = np.where(X_Z_cue > 0.0, 0.0, X_Z_ret)
        X_Z_mat = X_Z_ret.reshape(self.N, self.K_total)
        X_E = np.clip(gated_relu(X_Z_mat[:, t_role], float(self.cfg.eta_E)), 0.0, 1.0)

        if recorder is not None:
            recorder["event_query"] = {
                "X_B": X_B.copy(),
                "X_T": None if X_T is None else X_T.copy(),
                "X_E": X_E.copy(),
            }
        return {e: float(X_E[e]) for e in range(self.N) if X_E[e] > 0.0}

    def query_time(
        self,
        *,
        h: Optional[int] = None,
        r: Optional[int] = None,
        t: Optional[int] = None,
        qualifiers: Optional[Sequence[Qualifier]] = None,
        event_cues: Optional[Union[Mapping[int, int], Sequence[Qualifier]]] = None,
    ) -> Dict[str, object]:
        """Answer a ``When?`` query via ``Z -> B -> T`` population-vector decoding."""
        self._ensure_episodic_sparse()
        n_ep = len(self.episodes)
        if n_ep == 0 or self.time_cells is None:
            return {"time_estimate": None, "confidence": 0.0, "X_T": np.zeros(0)}

        assert self._W_BZ_primary is not None and self._W_BZ_event is not None

        if event_cues is not None:
            cue_list = self._normalize_qualifiers(event_cues)
            X_Z_cue = np.zeros(self.NZ_total, dtype=np.float64)
            for role_id, ent_id in cue_list:
                X_Z_cue[self.z_ext_idx(ent_id, role_id)] = 1.0
            zb_in = np.asarray(self._W_BZ_event @ X_Z_cue).ravel()
            X_B = np.clip(
                self._ep_reliability * gated_relu(zb_in, float(len(cue_list)) - 1.0) * self._ep_is_event,
                0.0,
                1.0,
            )
        else:
            if h is None or r is None or t is None:
                raise ValueError("Provide either (h, r, t) or event_cues to query_time")
            hi = self._validate_entity(h)
            ri = self._validate_primary_rel(r)
            ti = self._validate_entity(t)
            X_Z_cue = np.zeros(self.NZ_total, dtype=np.float64)
            X_Z_cue[self.z_ext_idx(hi, ri)] = 1.0
            X_Z_cue[self.z_ext_idx(ti, ri + self.M)] = 1.0
            zb_in = np.asarray(self._W_BZ_primary @ X_Z_cue).ravel()
            g_Q = self._compute_qualifier_gate(qualifiers or ())
            X_B = np.clip(
                self._ep_reliability * gated_relu(zb_in, 1.0) * g_Q * self._ep_is_triple,
                0.0,
                1.0,
            )

        # Restrict readout to temporal episodes so atemporal tonic cells don't flatten the peak.
        X_B_temp = X_B * self._ep_has_time.astype(np.float64)
        X_T_out = self._W_BT.T @ X_B_temp
        est, peak = self.time_cells.decode_population_vector(X_T_out)
        modes = self.time_cells.decode_modes(X_T_out)
        return {
            "time_estimate": est,
            "time_modes": modes,
            "confidence": float(peak),
            "active_episodes": [int(i) for i in np.flatnonzero(X_B_temp > 0.0)],
            "X_T": X_T_out,
        }

    # ------------------------------------------------------------------
    # Reliability-weighted W_RR Hebbian / Oja learning
    # ------------------------------------------------------------------
    def learn_WRR_hebbian(
        self,
        triples: Optional[Sequence[Triple]] = None,
        *,
        n_passes: int = 1,
        normalize: Optional[str] = None,
        seed: int = 0,
        use_reliability: bool = False,
        episode_subset: Optional[Sequence[int]] = None,
        reset: bool = True,
        verbose: bool = False,
    ) -> "NSRDynamicEpisodic":
        """Learn ``W_RR`` with local Hebbian/Oja dynamics.

        - When ``use_reliability=False`` and ``episode_subset is None`` (default),
          matches ``NSRDynamicERZC.learn_WRR_hebbian`` identically.
        - When ``use_reliability=True`` (used during CLS sleep replay), pair
          relation activities are weighted by episode reliability ``c_e`` (and
          optionally restricted to ``episode_subset``), so noisy low-confidence
          edges are quadratically suppressed in ``x_i * x_j``.
        """
        if not use_reliability and episode_subset is None and reset:
            super().learn_WRR_hebbian(
                triples=triples,
                n_passes=n_passes,
                normalize=normalize,
                seed=seed,
                verbose=verbose,
            )
            self._erz_bt_cache.clear()
            return self

        self._ensure_episodic_sparse()
        if reset:
            self.W_RR.fill(0.0)

        ep_indices = (
            range(len(self.episodes)) if episode_subset is None else episode_subset
        )
        # Aggregate max reliability per (directed_pair, relation)
        activity_by_pair: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(dict)
        for idx in ep_indices:
            ep = self.episodes[int(idx)]
            if ep.kind != "triple" or ep.h is None or ep.r is None or ep.t is None:
                continue
            w = float(ep.confidence) if use_reliability else 1.0
            if w <= 0.0:
                continue
            fwd = activity_by_pair[(ep.h, ep.t)]
            fwd[ep.r] = max(fwd.get(ep.r, 0.0), w)
            bwd = activity_by_pair[(ep.t, ep.h)]
            bwd[ep.r + self.M] = max(bwd.get(ep.r + self.M, 0.0), w)

        samples = sorted(activity_by_pair.items())
        rng = np.random.default_rng(seed)
        delta = float(self.cfg.delta_RR)
        mu = float(self.cfg.mu_RR)

        for _ in range(max(1, int(n_passes))):
            for sample_idx in rng.permutation(len(samples)):
                _, rel_map = samples[int(sample_idx)]
                x = np.zeros(self.K, dtype=float)
                for rel_id, act in rel_map.items():
                    x[rel_id] = act
                hebb = np.outer(x, x)
                decay = (x[:, None] ** 2 + x[None, :] ** 2) * self.W_RR
                self.W_RR += delta * hebb - mu * decay

        self.W_RR = np.clip(self.W_RR, 0.0, None)
        np.fill_diagonal(self.W_RR, 0.0)

        method = self.cfg.W_RR_normalize if normalize is None else normalize
        if method == "sigmoid":
            self.W_RR = signed_sigmoid(self.W_RR, float(self.cfg.W_RR_sigmoid_k))
        elif method == "max":
            max_value = float(self.W_RR.max())
            if max_value > 1e-12:
                self.W_RR /= max_value
        elif method == "none":
            pass
        else:
            raise ValueError("normalize must be 'sigmoid', 'max', or 'none'")

        self._erz_cache.clear()
        self._erz_bt_cache.clear()
        if verbose:
            print(
                f"[W_RR/episodic] samples={len(samples)} passes={max(1, int(n_passes))} "
                f"nnz={int(np.count_nonzero(self.W_RR > 1e-9))}/{self.K*self.K} "
                f"max={float(self.W_RR.max()):.4f}"
            )
        return self

    # ------------------------------------------------------------------
    # Reverse consequent readout through Episodic Binding + Time Cells
    # ------------------------------------------------------------------
    def _reverse_consequent_activity_bt(
        self,
        h: int,
        t: int,
        *,
        time_vec: Optional[np.ndarray] = None,
        qualifiers: Optional[Sequence[Qualifier]] = None,
        qualifier_mode: Optional[str] = None,
        exclude_episode_ids: Optional[set[int]] = None,
    ) -> np.ndarray:
        """Read forward consequent relation activities ``h -> t`` via ``E[t]+R_inv -> Z -> B(T,Q) -> Z_fwd -> R``."""
        self._ensure_episodic_sparse()
        hi = self._validate_entity(h)
        ti = self._validate_entity(t)
        n_ep = len(self.episodes)
        if n_ep == 0:
            return np.zeros(self.K, dtype=np.float32)

        assert (
            self._W_ZR_primary is not None
            and self._W_ZR_primary_T is not None
            and self._W_BZ_primary is not None
            and self._W_ZB_primary is not None
        )
        cfg = self.ecfg
        I_E = np.zeros(self.N, dtype=np.float64)
        I_R = np.zeros(self.K, dtype=np.float64)
        I_E[ti] = 1.0
        I_R[self.M : self.K] = 1.0

        W_ZR_primary = self._W_ZR_primary
        ez_drive = np.asarray(self.W_EZ_ext @ I_E).ravel()
        rz_drive = np.asarray(self._W_ZR_primary_T @ sigma_gate(I_R, float(cfg.T_thresh))).ravel()
        X_Z_tail = gated_relu(ez_drive + rz_drive, float(cfg.eta_Z))

        # Z -> B gated by Time Cells, Qualifiers, and reliability
        triple_mask = self._ep_is_triple.astype(np.float64)
        if exclude_episode_ids:
            triple_mask = triple_mask.copy()
            for eid in exclude_episode_ids:
                if 0 <= eid < n_ep:
                    triple_mask[eid] = 0.0

        zb_in = np.asarray(self._W_BZ_primary @ X_Z_tail).ravel()
        basal_B = gated_relu(zb_in, 0.0) * triple_mask
        g_Q = self._compute_qualifier_gate(qualifiers or (), mode=qualifier_mode)
        g_T = self._compute_time_gate(time_vec, time_mode="at", active_mask=(basal_B > 0.0) & (g_Q > 0.0))
        X_B = np.clip(self._ep_reliability * basal_B * g_T * g_Q, 0.0, 1.0)
        if cfg.B_noise_threshold > 0.0:
            X_B = sigma_gate(X_B, float(cfg.B_noise_threshold))

        # B -> Z forward readout (masked to forward relations 0..M-1 at entity h)
        bz_ret = np.asarray(self._W_ZB_primary @ X_B).ravel() * float(cfg.w_zz_strength)
        bz_drive = bz_ret + float(cfg.b_bias) * (bz_ret > 0.0).astype(np.float64)
        X_Z_return = gated_relu(bz_drive, float(cfg.eta_Z))

        X_Z_at_h = np.zeros(self.NZ_total, dtype=np.float64)
        h_start = hi * self.K_total
        X_Z_at_h[h_start : h_start + self.M] = X_Z_return[h_start : h_start + self.M]
        X_R_read = np.clip(np.asarray(W_ZR_primary @ X_Z_at_h).ravel(), 0.0, 1.0)
        threshold = float(cfg.C_activity_threshold)
        return sigma_gate(X_R_read, threshold).astype(np.float32)

    def _classify_episode_pair_phase(
        self, ep1_id: int, ep2_id: int
    ) -> Tuple[Optional[int], Optional[np.ndarray]]:
        """Classify temporal phase ``(OVERLAP | BEFORE | AFTER)`` and consequent Time-Cell profile."""
        assert self.time_cells is not None
        ep1 = self.episodes[ep1_id]
        ep2 = self.episodes[ep2_id]

        # Atemporal shortcut: both timeless -> OVERLAP, no temporal restriction
        if not ep1.is_temporal and not ep2.is_temporal:
            return PHASE_OVERLAP, None

        u1 = self._W_BT[ep1_id]
        u2 = self._W_BT[ep2_id]

        # One timeless, one temporal -> OVERLAP anchored to the temporal episode
        if not ep1.is_temporal:
            return PHASE_OVERLAP, u2
        if not ep2.is_temporal:
            return PHASE_OVERLAP, u1

        ov, bef, aft = self.time_cells.temporal_order_scores(u1, u2)
        thresh = float(self.ecfg.time_phase_threshold)
        nt = self.time_cells.num_cells

        if ov >= thresh and ov >= max(bef, aft) * 0.9:
            # Contemporaneous: consequent should overlap the shared active window
            inter = np.sqrt(np.maximum(0.0, u1[:nt] * u2[:nt]))
            cons = np.zeros(self.time_cells.dim, dtype=np.float64)
            cons[:nt] = inter if float(inter.sum()) > 1e-9 else np.maximum(u1[:nt], u2[:nt])
            return PHASE_OVERLAP, cons

        if bef >= aft and bef >= thresh:
            # Causal forward (ep1 precedes ep2): consequent fires at or after ep2
            cons = np.zeros(self.time_cells.dim, dtype=np.float64)
            fwd = self.time_cells.W_TT_before.T @ u2[:nt]
            if float(fwd.max()) > 1e-9:
                fwd = fwd / float(fwd.max())
            cons[:nt] = np.clip(np.maximum(u2[:nt], fwd), 0.0, 1.0)
            return PHASE_BEFORE, cons

        if aft >= thresh:
            # Reverse order (ep2 precedes ep1): consequent fires at or after ep1
            cons = np.zeros(self.time_cells.dim, dtype=np.float64)
            fwd = self.time_cells.W_TT_before.T @ u1[:nt]
            if float(fwd.max()) > 1e-9:
                fwd = fwd / float(fwd.max())
            cons[:nt] = np.clip(np.maximum(u1[:nt], fwd), 0.0, 1.0)
            return PHASE_AFTER, cons

        # Episodes are temporally disjoint beyond the causal horizon -> do not compose
        return None, None

    # ------------------------------------------------------------------
    # Temporally-Typed & Activity-Weighted Faithful C-Layer Learning
    # ------------------------------------------------------------------
    def _is_pure_static_clean_graph(self) -> bool:
        """True iff every episode is a clean, atemporal, unqualified triple."""
        return all(
            ep.kind == "triple"
            and not ep.is_temporal
            and not ep.qualifiers
            and abs(ep.confidence - 1.0) < 1e-12
            for ep in self.episodes
        )

    def learn_C_layer(
        self,
        *,
        T: Optional[int] = None,
        seed: int = 0,
        reset: bool = True,
        verbose: bool = False,
        neocortical_lr: Optional[float] = None,
        episode_subset: Optional[set[int]] = None,
    ) -> "NSRDynamicEpisodic":
        """Learn compositional rules with faithful 4-step C-layer dynamics + Time-Cell phasing.

        - On clean static triple graphs (no timestamps, no qualifiers, all
          confidences = 1.0, full pass), reproduces ``NSRDynamicERZC.learn_C_layer``
          identically.
        - On temporal / hyper-relational / noisy graphs, routes hops through
          ERZ-BT dynamics, classifies each concrete two-hop episodic chain into
          ``OVERLAP`` / ``BEFORE`` / ``AFTER`` via Time Cells, weights Hebbian
          plasticity by continuous path neural activity ``a_1 * a_2``, and learns
          both ``W_comp_temporal[phase, k, i, j]`` and marginal ``W_comp_agent``.
        """
        self._ensure_episodic_sparse()
        steps = int(self.ecfg.T_infer_bt if T is None else max(int(T), self.ecfg.T_infer_bt))

        if reset:
            self.W_comp_agent.fill(0.0)
            self.C_support.fill(0)
            self.C_hit_count.fill(0)
            self.W_comp_temporal.fill(0.0)
            self.C_support_temporal.fill(0.0)
            self.C_hit_temporal.fill(0.0)

        # Fast exact-equivalence path for pure static clean graphs
        if episode_subset is None and neocortical_lr is None and self._is_pure_static_clean_graph():
            super().learn_C_layer(T=steps, seed=seed, reset=reset, verbose=verbose)
            # Mirror learned static rules into PHASE_OVERLAP for unified temporal API
            self.W_comp_temporal[PHASE_OVERLAP] = self.W_comp_agent.copy()
            self.C_support_temporal[PHASE_OVERLAP] = self.C_support.astype(np.float64)
            self.C_hit_temporal[PHASE_OVERLAP] = self.C_hit_count.astype(np.float64)
            return self

        eta_comp = self._c_comp_threshold()
        base_lr = float(self.cfg.delta_C if neocortical_lr is None else neocortical_lr)
        act_thresh = float(self.cfg.C_activity_threshold)
        mode = self.cfg.C_hebbian_mode
        n_passes = 1 if mode == "running_mean" else max(1, int(self.cfg.C_n_passes))

        seen_marginal = np.zeros((self.K, self.K), dtype=np.float64)
        seen_temporal = np.zeros((3, self.K, self.K), dtype=np.float64)
        total_path_samples = 0
        phase_counts = [0, 0, 0]

        exclude_ids: Optional[set[int]] = None
        if episode_subset is not None:
            exclude_ids = {ep.episode_id for ep in self.episodes if ep.episode_id not in episode_subset}

        # Pre-collect active ERZ-BT 1-hop neural readouts per (h, r) with W_RR disabled.
        hop_cache: Dict[Tuple[int, int], Tuple[Dict[int, float], Dict[int, List[Tuple[int, float]]]]] = {}
        for r_i in range(self.K):
            for h in range(self.N):
                scores, ep_map = self._query_single_bt(
                    h,
                    r_i,
                    T=steps,
                    use_WRR=False,
                    exclude_episode_ids=exclude_ids,
                )
                if scores:
                    hop_cache[(h, r_i)] = (scores, ep_map)

        reverse_static_cache: Dict[Tuple[int, int], np.ndarray] = {}

        for pass_index in range(n_passes):
            count_statistics = pass_index == 0
            for r_i in range(self.K):
                for h in range(self.N):
                    hop1 = hop_cache.get((h, r_i))
                    if hop1 is None:
                        continue
                    scores1, eps1_by_x = hop1
                    for x in sorted(scores1):
                        if scores1[x] < act_thresh:
                            continue
                        ep1_list = eps1_by_x.get(x, [])
                        if not ep1_list:
                            continue
                        for r_j in range(self.K):
                            hop2 = hop_cache.get((x, r_j))
                            if hop2 is None:
                                continue
                            scores2, eps2_by_t = hop2
                            for t in sorted(scores2):
                                if t == h or scores2[t] < act_thresh:
                                    continue
                                ep2_list = eps2_by_t.get(t, [])
                                if not ep2_list:
                                    continue

                                for ep1_id, a1 in ep1_list:
                                    for ep2_id, a2 in ep2_list:
                                        w_path = float(a1 * a2)
                                        if w_path < act_thresh * act_thresh:
                                            continue

                                        phase, cons_time_vec = self._classify_episode_pair_phase(
                                            ep1_id, ep2_id
                                        )
                                        if phase is None:
                                            continue

                                        # Qualifier compatibility check between hop 1 and hop 2:
                                        # if both episodes bind the same qualifier key to DIFFERENT
                                        # values, they belong to incompatible contexts.
                                        ep1_obj = self.episodes[ep1_id]
                                        ep2_obj = self.episodes[ep2_id]
                                        if ep1_obj.qualifiers and ep2_obj.qualifiers:
                                            q1_map = dict(ep1_obj.qualifiers)
                                            if any(
                                                qk in q1_map and q1_map[qk] != qv
                                                for qk, qv in ep2_obj.qualifiers
                                            ):
                                                continue

                                        # Shared qualifier context for consequent check (compatible mode)
                                        shared_quals = tuple(
                                            set(ep1_obj.qualifiers) | set(ep2_obj.qualifiers)
                                        )

                                        if cons_time_vec is None and not shared_quals and exclude_ids is None:
                                            y = reverse_static_cache.get((h, t))
                                            if y is None:
                                                y = self._reverse_consequent_activity_bt(h, t)
                                                reverse_static_cache[(h, t)] = y
                                        else:
                                            y = self._reverse_consequent_activity_bt(
                                                h,
                                                t,
                                                time_vec=cons_time_vec,
                                                qualifiers=shared_quals if shared_quals else None,
                                                qualifier_mode="compatible",
                                                exclude_episode_ids=exclude_ids,
                                            )

                                        # Faithful 4-step C-layer dynamics (tau = 1..4)
                                        X_R_series = np.zeros((4, self.K), dtype=float)
                                        I_C_agent_series = np.zeros((4, self.K), dtype=float)
                                        X_R_series[0, r_i] = 1.0
                                        I_C_agent_series[0, r_i] = 1.0
                                        X_R_series[1, r_j] = 1.0
                                        I_C_agent_series[1, r_j] = 1.0
                                        I_C_agent_series[2, :] = -1.0
                                        X_R_series[3, :] = y

                                        X_C_agent = np.zeros(self.K, dtype=float)
                                        X_C_comp = np.zeros(self.K * self.K, dtype=float)
                                        for tau in range(4):
                                            X_C_agent, X_C_comp = self._c_learning_dynamic(
                                                X_C_agent,
                                                X_C_comp,
                                                X_R_series[tau],
                                                I_C_agent_series[tau],
                                                eta_comp,
                                            )

                                        # Activity-weighted update for temporal rule bank
                                        seen_temporal[phase, r_i, r_j] += w_path
                                        if mode == "running_mean":
                                            eta_t = w_path / max(1e-12, seen_temporal[phase, r_i, r_j])
                                        else:
                                            eta_t = float(np.clip(base_lr * w_path, 0.0, 1.0))
                                        wt = self.W_comp_temporal[phase, :, r_i, r_j]
                                        self.W_comp_temporal[phase, :, r_i, r_j] = np.clip(
                                            wt + eta_t * (X_C_agent - wt),
                                            0.0,
                                            1.0,
                                        )

                                        # Activity-weighted update for marginal rule bank
                                        seen_marginal[r_i, r_j] += w_path
                                        if mode == "running_mean":
                                            eta_m = w_path / max(1e-12, seen_marginal[r_i, r_j])
                                        else:
                                            eta_m = float(np.clip(base_lr * w_path, 0.0, 1.0))
                                        wm = self.W_comp_agent[:, r_i, r_j]
                                        self.W_comp_agent[:, r_i, r_j] = np.clip(
                                            wm + eta_m * (X_C_agent - wm),
                                            0.0,
                                            1.0,
                                        )

                                        if count_statistics:
                                            self.C_support_temporal[phase, r_i, r_j] += w_path
                                            self.C_hit_temporal[phase, :, r_i, r_j] += (
                                                w_path * (X_C_agent >= act_thresh).astype(np.float64)
                                            )
                                            self.C_support[r_i, r_j] += 1
                                            self.C_hit_count[:, r_i, r_j] += (
                                                X_C_agent >= act_thresh
                                            ).astype(np.int32)
                                            total_path_samples += 1
                                            phase_counts[phase] += 1

        active_temp_rules = int(
            np.count_nonzero(
                (self.W_comp_temporal >= float(self.cfg.C_rule_threshold))
                & (self.C_support_temporal[:, None, :, :] >= float(self.ecfg.temporal_C_min_support))
            )
        )
        self.C_learning_stats = {
            "source": "faithful_C_layer_episodic_temporal_dynamics",
            "T": steps,
            "path_experience_samples": total_path_samples,
            "phase_samples": {
                PHASE_NAMES[p]: phase_counts[p] for p in range(3)
            },
            "active_temporal_rules": active_temp_rules,
            "active_marginal_rules": int(
                np.count_nonzero(
                    (self.W_comp_agent >= float(self.cfg.C_rule_threshold))
                    & (self.C_support[None, :, :] >= int(self.cfg.C_min_support))
                )
            ),
        }
        if verbose:
            print(
                f"[C/episodic] samples={total_path_samples} "
                f"phases={self.C_learning_stats['phase_samples']} "
                f"active_temporal_rules={active_temp_rules}"
            )
        return self

    # ------------------------------------------------------------------
    # Complementary Learning Systems (CLS): Sleep Replay Consolidation
    # ------------------------------------------------------------------
    def _leave_one_out_schema_support(self, ep: Episode) -> Tuple[float, float, float]:
        """Compute leave-one-out neocortical predictive-coding signals for episode ``ep``.

        Returns ``(s_target, s_max_competing, s_rep)``:
        - ``s_target``: neocortical prediction strength for ``ep.t`` (excluding ``ep`` itself).
        - ``s_max_competing``: strongest neocortical prediction for OTHER targets of ``(h, r, ?)``
          or ``(t, r^-1, ?)``; positive when the neocortex actively expects a different entity
          (prediction-error mismatch).
        - ``s_rep``: corroboration bonus from repeated independent observations.
        """
        s_rep = float(np.clip(self.ecfg.cls_corroboration_bonus * (ep.observation_count - 1), 0.0, 1.0))
        if ep.kind != "triple" or ep.h is None or ep.r is None or ep.t is None:
            return 0.0, 0.0, s_rep

        exclude = {ep.episode_id}
        time_arg: TimeSpec = (ep.t_start, ep.t_end) if ep.is_temporal else None  # type: ignore[assignment]
        qual_arg = ep.qualifiers if ep.qualifiers else None

        # Channel 1: Neocortical W_RR (excluding ep)
        s_wrr = 0.0
        max_wrr_other = 0.0
        if self.ecfg.cls_wrr_weight > 0.0 and np.any(self.W_RR > 0.0):
            direct_scores, _ = self._query_single_bt(
                ep.h,
                ep.r,
                use_WRR=True,
                time=time_arg,
                qualifiers=qual_arg,
                qualifier_mode="compatible",
                exclude_episode_ids=exclude,
            )
            s_wrr = float(direct_scores.get(ep.t, 0.0))
            other_vals = [float(v) for e, v in direct_scores.items() if e != ep.t]
            if other_vals:
                max_wrr_other = max(other_vals)

        # Channel 2: Neocortical C-layer multi-hop compositional proof (excluding ep)
        s_comp = 0.0
        max_comp_other = 0.0
        if self.ecfg.cls_comp_weight > 0.0:
            comp_scores = self._query_with_C_episodic(
                ep.h,
                ep.r,
                T=self.ecfg.T_infer_bt,
                use_WRR=False,
                agg_mode="max",
                alpha=1.0,
                time=time_arg,
                qualifiers=qual_arg,
                include_direct=False,
                exclude_episode_ids=exclude,
            )
            s_comp = float(comp_scores.get(ep.t, 0.0))
            other_vals = [float(v) for e, v in comp_scores.items() if e != ep.t]
            if other_vals:
                max_comp_other = max(other_vals)

            # Check inverse-direction compositional predictability when forward had no prediction
            if s_comp <= 0.05 and max_comp_other <= 0.05:
                inv_scores = self._query_with_C_episodic(
                    ep.t,
                    ep.r + self.M,
                    T=self.ecfg.T_infer_bt,
                    use_WRR=False,
                    agg_mode="max",
                    alpha=1.0,
                    time=time_arg,
                    qualifiers=qual_arg,
                    include_direct=False,
                    exclude_episode_ids=exclude,
                )
                s_comp = max(s_comp, float(inv_scores.get(ep.h, 0.0)))
                inv_others = [float(v) for e, v in inv_scores.items() if e != ep.h]
                if inv_others:
                    max_comp_other = max(max_comp_other, max(inv_others))

        s_target = float(np.clip(max(self.ecfg.cls_comp_weight * s_comp, self.ecfg.cls_wrr_weight * s_wrr), 0.0, 1.0))
        s_max_competing = float(
            np.clip(max(self.ecfg.cls_comp_weight * max_comp_other, self.ecfg.cls_wrr_weight * max_wrr_other), 0.0, 1.0)
        )
        return s_target, s_max_competing, s_rep

    def _apply_neocortical_inertia(self, inertia: float) -> None:
        """Shrink low-support 1-off noise coincidences using slow neocortical prior mass ``inertia``.

        Equivalent to initializing neocortical synapses at 0 with prior support ``kappa``:
            w_neo = w_raw * support / (support + kappa).
        Recurring regularities (support >> kappa) stay intact while 1-off coincidences shrink sharply.
        """
        kappa = float(inertia)
        if kappa <= 0.0:
            return
        sup_m = self.C_support.astype(np.float64)
        shrink_m = np.where(sup_m > 0.0, sup_m / (sup_m + kappa), 0.0).astype(np.float32)
        self.W_comp_agent *= shrink_m[None, :, :]

        sup_t = self.C_support_temporal
        shrink_t = np.where(sup_t > 0.0, sup_t / (sup_t + kappa), 0.0).astype(np.float32)
        self.W_comp_temporal *= shrink_t[:, None, :, :]

    def sleep_replay_consolidate(
        self,
        *,
        n_cycles: Optional[int] = None,
        seed: int = 0,
        verbose: bool = False,
    ) -> "NSRDynamicEpisodic":
        """Run Complementary Learning Systems (CLS) sleep replay consolidation.

        Models hippocampal-neocortical consolidation ("快学慢整合") with:
        1. Prioritized hippocampal replay weighted by trace reliability ``c_e``.
        2. Slow neocortical Hebbian plasticity with synaptic inertia ``cls_rule_inertia``
           so recurring regularities consolidate into ``W_RR`` / ``W_comp_temporal``
           while 1-off accidental noise coincidences are filtered out.
        3. Unsupervised schema-coverage-gated predictive coding:
           - Compute leave-one-out neocortical support for every episode first;
           - Measure per-relation explanatory coverage ``cov(r)`` (fraction of
             episodes of relation ``r`` explained by neocortical schemas);
           - Corroborated or multi-observed episodes stabilize toward 1.0;
           - Uncorroborated episodes on schema-governed relations (``cov(r) >= theta``)
             undergo strong homeostatic suppression (noise filtering);
           - Uncorroborated episodes on axiomatic/novel relations (``cov(r) < theta``)
             undergo only gentle episodic decay so foundational facts survive.
        """
        self._ensure_episodic_sparse()
        n_ep = len(self.episodes)
        if n_ep == 0:
            return self

        cycles = int(self.ecfg.cls_replay_cycles if n_cycles is None else n_cycles)
        rng = np.random.default_rng(seed)
        frac = float(np.clip(self.ecfg.cls_replay_sample_fraction, 0.1, 1.0))
        decay_base = float(self.ecfg.cls_homeostatic_decay)
        decay_mismatch = float(self.ecfg.cls_mismatch_decay)
        inertia = float(self.ecfg.cls_rule_inertia)
        boost = float(self.ecfg.cls_schema_boost)
        floor = float(self.ecfg.cls_min_trace_floor)
        prune = float(self.ecfg.cls_noise_prune_threshold)

        cycle_history: List[Dict[str, float]] = []

        for cycle in range(max(1, cycles)):
            # Step 1: Prioritized episode replay sampling weighted by current reliability
            weights = np.array([max(1e-4, ep.confidence) for ep in self.episodes], dtype=np.float64)
            if frac < 1.0:
                k_sample = max(1, int(np.ceil(n_ep * frac)))
                probs = weights / weights.sum()
                chosen = set(int(i) for i in rng.choice(n_ep, size=k_sample, replace=False, p=probs))
            else:
                chosen = None

            # Step 2: Slow neocortical replay updates for W_RR and Temporal C-layer
            self.learn_WRR_hebbian(
                use_reliability=True,
                episode_subset=sorted(chosen) if chosen is not None else None,
                seed=seed + cycle,
                reset=(cycle == 0),
            )
            self.learn_C_layer(
                seed=seed + cycle,
                reset=(cycle == 0),
                neocortical_lr=float(self.ecfg.cls_neocortical_lr),
                episode_subset=chosen,
            )
            # Slow neocortical inertia suppresses 1-off accidental noise rules
            self._apply_neocortical_inertia(inertia)

            # Step 3a: Synchronous leave-one-out predictive-coding audit across all episodes
            s_targets = np.zeros(n_ep, dtype=np.float64)
            s_compets = np.zeros(n_ep, dtype=np.float64)
            s_reps = np.zeros(n_ep, dtype=np.float64)

            for idx, ep in enumerate(self.episodes):
                s_t, s_c, s_r = self._leave_one_out_schema_support(ep)
                s_targets[idx] = s_t
                s_compets[idx] = s_c
                s_reps[idx] = s_r

            # Step 3b: Smooth homeostatic synaptic scaling & schema consolidation
            supports = np.maximum(s_targets, s_reps)
            for idx, ep in enumerate(self.episodes):
                s_schema = float(supports[idx])
                ep.semantic_support = s_schema

                if s_schema > 0.15:
                    # Schema-corroborated or multi-observed -> consolidate toward durable semantic memory
                    target_c = min(1.0, max(ep.hipp_trace, boost * s_schema + (1.0 - boost) * ep.confidence))
                    ep.confidence = float(np.clip(0.5 * ep.confidence + 0.5 * target_c, floor, 1.0))
                elif s_compets[idx] > 0.35:
                    # Active neocortical prediction-error mismatch -> stronger homeostatic downscaling
                    ep.confidence = float(max(floor, ep.confidence * decay_mismatch))
                else:
                    # Uncorroborated one-off episodic trace -> smooth homeostatic downscaling
                    ep.confidence = float(max(floor, ep.confidence * decay_base))

            if prune > 0.0 and cycle == cycles - 1:
                for ep in self.episodes:
                    if ep.confidence < prune:
                        ep.confidence = 0.0

            self._ep_dirty = True
            self._erz_bt_cache.clear()
            self._ensure_episodic_sparse()

            confs = np.array([ep.confidence for ep in self.episodes], dtype=np.float64)
            cycle_history.append(
                {
                    "cycle": float(cycle + 1),
                    "mean_confidence": float(confs.mean()),
                    "corroborated_fraction": float((supports > 0.15).mean()),
                    "mean_schema_support": float(supports.mean()),
                }
            )
            if verbose:
                print(
                    f"[CLS Sleep Cycle {cycle + 1}/{cycles}] "
                    f"mean_conf={confs.mean():.4f} "
                    f"corroborated={(supports > 0.15).mean():.2%} "
                    f"mean_support={supports.mean():.4f}"
                )

        # Final clean neocortical consolidation pass using stabilized episode reliabilities
        self.learn_WRR_hebbian(use_reliability=True, seed=seed + cycles, reset=True)
        self.learn_C_layer(seed=seed + cycles, reset=True)
        self._apply_neocortical_inertia(inertia)
        self.cls_stats = {
            "n_cycles": cycles,
            "history": cycle_history,
        }
        return self

    # ------------------------------------------------------------------
    # Faithful WTA C-layer Reasoning with Temporal Phases & Qualifiers
    # ------------------------------------------------------------------
    def _query_with_C_episodic(
        self,
        h: int,
        r_k: int,
        *,
        T: int,
        use_WRR: bool,
        agg_mode: str,
        alpha: float,
        top_rules_fraction: float = 1.0,
        time: TimeSpec = None,
        time_mode: str = "at",
        qualifiers: Optional[Sequence[Qualifier]] = None,
        qualifier_mode: Optional[str] = None,
        include_direct: bool = True,
        exclude_episode_ids: Optional[set[int]] = None,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Dict[int, float]:
        """Faithful 3-step WTA C-layer reasoning extended with Time Cells & Qualifiers."""
        self._ensure_episodic_sparse()
        if include_direct:
            scores_direct, _ = self._query_single_bt(
                h,
                r_k,
                T=T,
                use_WRR=use_WRR,
                time=time,
                time_mode=time_mode,
                qualifiers=qualifiers,
                qualifier_mode=qualifier_mode,
                exclude_episode_ids=exclude_episode_ids,
                recorder=recorder,
            )
        else:
            scores_direct = {}

        K = self.K
        K2 = K * K
        zero_comp = np.zeros(K2, dtype=float)
        zero_agent = np.zeros(K, dtype=float)
        eta_thresh_tau_gt1 = 1.1

        use_temporal_rules = (
            self.ecfg.enable_temporal_C
            and time is not None
            and np.any(self.C_support_temporal > 0.0)
            and self.time_cells is not None
        )

        # Qualifier context to propagate into compositional hops
        hop_quals = qualifiers if (self.ecfg.propagate_qualifiers_in_C and qualifiers) else None
        hop_q_mode = "compatible" if hop_quals is not None else None

        scores_comp: Dict[int, float] = {}

        if not use_temporal_rules:
            # Standard faithful 3-step WTA over marginal W_comp_agent
            X_R_t1 = np.zeros(K, dtype=float)
            X_R_t1[r_k] = 1.0
            X_C_agent_t1, X_C_comp_all = self._c_reasoning_dynamic(
                zero_agent, zero_comp, X_R_t1, zero_agent
            )

            active_rules = np.argwhere(
                (self.W_comp_agent[r_k, :, :] >= float(self.cfg.C_rule_threshold))
                & (self.C_support >= int(self.cfg.C_min_support))
            )
            if top_rules_fraction is not None and 0.0 < top_rules_fraction < 1.0 and len(active_rules) > 0:
                confidences = np.array(
                    [float(self.W_comp_agent[r_k, r_i, r_j]) for r_i, r_j in active_rules]
                )
                keep_count = max(1, int(np.ceil(len(active_rules) * top_rules_fraction)))
                active_rules = active_rules[np.argsort(confidences)[-keep_count:]]

            for raw_i, raw_j in active_rules:
                r_i, r_j = int(raw_i), int(raw_j)
                confidence_raw = float(self.W_comp_agent[r_k, r_i, r_j])
                if confidence_raw <= 0.0:
                    continue
                comp_idx = r_i * K + r_j
                X_C_agent_t2, X_C_agent_t3 = self._run_wta_unpack(
                    r_k, r_i, r_j, X_C_agent_t1, float(X_C_comp_all[comp_idx]), eta_thresh_tau_gt1
                )
                if recorder is not None:
                    recorder.setdefault("c_rule_states", []).append(
                        {
                            "phase": "MARGINAL",
                            "r_i": r_i,
                            "r_j": r_j,
                            "confidence": confidence_raw,
                            "X_C_agent_t2": X_C_agent_t2.copy(),
                            "X_C_agent_t3": X_C_agent_t3.copy(),
                        }
                    )
                if X_C_agent_t2[r_i] <= 0.0 or X_C_agent_t3[r_j] <= 0.0:
                    continue

                hop1_scores, hop1_eps = self._query_single_bt(
                    h,
                    r_i,
                    T=T,
                    use_WRR=False,
                    time=time,
                    time_mode=time_mode,
                    qualifiers=hop_quals,
                    qualifier_mode=hop_q_mode,
                    exclude_episode_ids=exclude_episode_ids,
                )
                for x, score_hx in hop1_scores.items():
                    if score_hx <= 0.0:
                        continue
                    hop2_scores, hop2_eps = self._query_single_bt(
                        x,
                        r_j,
                        T=T,
                        use_WRR=False,
                        time=time,
                        time_mode=time_mode,
                        qualifiers=hop_quals,
                        qualifier_mode=hop_q_mode,
                        exclude_episode_ids=exclude_episode_ids,
                    )
                    for t, score_xt in hop2_scores.items():
                        if t == h or score_xt <= 0.0:
                            continue
                        if not self._episodes_qualifier_compatible(
                            hop1_eps.get(x, ()), hop2_eps.get(t, ())
                        ):
                            continue
                        path_score = self._combine_hop_scores(score_hx, score_xt, confidence_raw)
                        scores_comp[int(t)] = max(scores_comp.get(int(t), 0.0), path_score)
        else:
            # Temporally-typed faithful WTA C-layer reasoning across OVERLAP, BEFORE, AFTER
            assert self.time_cells is not None
            nt = self.time_cells.num_cells
            X_T_query_before = self.time_cells.encode_query(time, mode="before")
            assert X_T_query_before is not None

            for phase in (PHASE_OVERLAP, PHASE_BEFORE, PHASE_AFTER):
                W_phase = self.W_comp_temporal[phase]
                active_rules = np.argwhere(
                    (W_phase[r_k, :, :] >= float(self.cfg.C_rule_threshold))
                    & (self.C_support_temporal[phase] >= float(self.ecfg.temporal_C_min_support))
                )
                if len(active_rules) == 0:
                    continue

                if top_rules_fraction is not None and 0.0 < top_rules_fraction < 1.0:
                    confidences = np.array([float(W_phase[r_k, i, j]) for i, j in active_rules])
                    keep_count = max(1, int(np.ceil(len(active_rules) * top_rules_fraction)))
                    active_rules = active_rules[np.argsort(confidences)[-keep_count:]]

                # Project consequent c_k through phase-specific W_comp_temporal[phase]
                X_R_t1 = np.zeros(K, dtype=float)
                X_R_t1[r_k] = 1.0
                agent_in = self.W_CR @ X_R_t1 - self.eta_C_agent
                X_C_agent_t1 = self._wta(agent_in)
                active_a = (X_C_agent_t1 > self.eta_thresh).astype(float)
                proj = np.tensordot(active_a, W_phase, axes=([0], [0]))
                X_C_comp_all = np.clip(self._sigma_c_comp(proj.ravel(), self.k_sigmoid), 0.0, 1.0)

                for raw_i, raw_j in active_rules:
                    r_i, r_j = int(raw_i), int(raw_j)
                    confidence_raw = float(W_phase[r_k, r_i, r_j])
                    if confidence_raw <= 0.0:
                        continue
                    comp_idx = r_i * K + r_j
                    X_C_agent_t2, X_C_agent_t3 = self._run_wta_unpack(
                        r_k, r_i, r_j, X_C_agent_t1, float(X_C_comp_all[comp_idx]), eta_thresh_tau_gt1
                    )
                    if recorder is not None:
                        recorder.setdefault("c_rule_states", []).append(
                            {
                                "phase": PHASE_NAMES[phase],
                                "r_i": r_i,
                                "r_j": r_j,
                                "confidence": confidence_raw,
                                "X_C_agent_t2": X_C_agent_t2.copy(),
                                "X_C_agent_t3": X_C_agent_t3.copy(),
                            }
                        )
                    if X_C_agent_t2[r_i] <= 0.0 or X_C_agent_t3[r_j] <= 0.0:
                        continue

                    if phase == PHASE_OVERLAP:
                        hop1_scores, hop1_eps = self._query_single_bt(
                            h,
                            r_i,
                            T=T,
                            use_WRR=False,
                            time=time,
                            time_mode=time_mode,
                            qualifiers=hop_quals,
                            qualifier_mode=hop_q_mode,
                            exclude_episode_ids=exclude_episode_ids,
                        )
                        for x, score_hx in hop1_scores.items():
                            if score_hx <= 0.0:
                                continue
                            hop2_scores, hop2_eps = self._query_single_bt(
                                x,
                                r_j,
                                T=T,
                                use_WRR=False,
                                time=time,
                                time_mode=time_mode,
                                qualifiers=hop_quals,
                                qualifier_mode=hop_q_mode,
                                exclude_episode_ids=exclude_episode_ids,
                            )
                            for t, score_xt in hop2_scores.items():
                                if t == h or score_xt <= 0.0:
                                    continue
                                if not self._episodes_qualifier_compatible(
                                    hop1_eps.get(x, ()), hop2_eps.get(t, ())
                                ):
                                    continue
                                path_score = self._combine_hop_scores(score_hx, score_xt, confidence_raw)
                                scores_comp[int(t)] = max(scores_comp.get(int(t), 0.0), path_score)

                    elif phase == PHASE_BEFORE:
                        # Hop 1 must occur at or before query time; Hop 2 must occur AFTER hop 1
                        # and at or before query time (t_1 <= t_2 <= t_query).
                        hop1_scores, hop1_eps = self._query_single_bt(
                            h,
                            r_i,
                            T=T,
                            use_WRR=False,
                            time_vec=X_T_query_before,
                            qualifiers=hop_quals,
                            qualifier_mode=hop_q_mode,
                            exclude_episode_ids=exclude_episode_ids,
                        )
                        for x, score_hx in hop1_scores.items():
                            if score_hx <= 0.0:
                                continue
                            ep1_list = hop1_eps.get(x, [])
                            if not ep1_list:
                                continue
                            # Build Time-Cell causal window [t(ep1), t_query] via W_TT_after_or_eq
                            for ep1_id, a1 in ep1_list:
                                u1 = self._W_BT[ep1_id]
                                window = np.zeros(self.time_cells.dim, dtype=np.float64)
                                after_u1 = (self.time_cells.W_TT_after_or_eq.T @ u1[:nt]) > 1e-6
                                window[:nt] = after_u1.astype(np.float64) * X_T_query_before[:nt]
                                if float(window[:nt].sum()) <= 1e-12:
                                    continue
                                hop2_scores, hop2_eps = self._query_single_bt(
                                    x,
                                    r_j,
                                    T=T,
                                    use_WRR=False,
                                    time_vec=window,
                                    qualifiers=hop_quals,
                                    qualifier_mode=hop_q_mode,
                                    exclude_episode_ids=exclude_episode_ids,
                                )
                                for t, score_xt in hop2_scores.items():
                                    if t == h or score_xt <= 0.0:
                                        continue
                                    # Verify at least one ep2 strictly obeys BEFORE (not AFTER)
                                    best_order = 0.0
                                    for ep2_id, a2 in hop2_eps.get(t, []):
                                        if not self._episode_pair_qualifier_compatible(ep1_id, ep2_id):
                                            continue
                                        ov, bef, aft = self.time_cells.temporal_order_scores(
                                            u1, self._W_BT[ep2_id]
                                        )
                                        if bef >= aft and max(bef, ov) >= float(self.ecfg.time_gate_threshold):
                                            best_order = max(
                                                best_order,
                                                self._combine_hop_scores(a1, a2, 1.0),
                                            )
                                    if best_order > 0.0:
                                        path_score = best_order * confidence_raw
                                        scores_comp[int(t)] = max(scores_comp.get(int(t), 0.0), path_score)

                    elif phase == PHASE_AFTER:
                        # Hop 2 precedes Hop 1 (t_2 <= t_1 <= t_query)
                        hop1_scores, hop1_eps = self._query_single_bt(
                            h,
                            r_i,
                            T=T,
                            use_WRR=False,
                            time_vec=X_T_query_before,
                            qualifiers=hop_quals,
                            qualifier_mode=hop_q_mode,
                            exclude_episode_ids=exclude_episode_ids,
                        )
                        for x, score_hx in hop1_scores.items():
                            if score_hx <= 0.0:
                                continue
                            for ep1_id, a1 in hop1_eps.get(x, []):
                                u1 = self._W_BT[ep1_id]
                                window = np.zeros(self.time_cells.dim, dtype=np.float64)
                                before_u1 = (self.time_cells.W_TT_before_or_eq.T @ u1[:nt]) > 1e-6
                                window[:nt] = before_u1.astype(np.float64)
                                if float(window[:nt].sum()) <= 1e-12:
                                    continue
                                hop2_scores, hop2_eps = self._query_single_bt(
                                    x,
                                    r_j,
                                    T=T,
                                    use_WRR=False,
                                    time_vec=window,
                                    qualifiers=hop_quals,
                                    qualifier_mode=hop_q_mode,
                                    exclude_episode_ids=exclude_episode_ids,
                                )
                                for t, score_xt in hop2_scores.items():
                                    if t == h or score_xt <= 0.0:
                                        continue
                                    best_order = 0.0
                                    for ep2_id, a2 in hop2_eps.get(t, []):
                                        if not self._episode_pair_qualifier_compatible(ep1_id, ep2_id):
                                            continue
                                        ov, bef, aft = self.time_cells.temporal_order_scores(
                                            u1, self._W_BT[ep2_id]
                                        )
                                        if aft >= bef and max(aft, ov) >= float(self.ecfg.time_gate_threshold):
                                            best_order = max(
                                                best_order,
                                                self._combine_hop_scores(a1, a2, 1.0),
                                            )
                                    if best_order > 0.0:
                                        path_score = best_order * confidence_raw
                                        scores_comp[int(t)] = max(scores_comp.get(int(t), 0.0), path_score)

        scores = dict(scores_direct)
        if agg_mode == "max":
            for t, score in scores_comp.items():
                scores[t] = max(scores.get(t, 0.0), score)
        elif agg_mode == "add":
            for t, score in scores_comp.items():
                scores[t] = scores.get(t, 0.0) + float(alpha) * score
        else:
            raise ValueError("agg_mode must be 'max' or 'add'")
        return scores

    def _combine_hop_scores(self, score_hx: float, score_xt: float, confidence: float) -> float:
        """Combine two-hop neural activations with rule confidence.

        When ``cls_geometric_path_scoring=True``, uses ``sqrt(a1 * a2) * conf`` so
        clean static graphs (``a1=a2=1``) are mathematically identical to ``a1*a2*conf``
        while noisy graphs avoid quadratic attenuation of valid 2-hop proofs against
        1-hop uncorroborated edges.
        """
        prod = float(score_hx) * float(score_xt)
        if self.ecfg.cls_geometric_path_scoring:
            return float(np.sqrt(max(0.0, prod))) * float(confidence)
        return prod * float(confidence)

    def _run_wta_unpack(
        self,
        r_k: int,
        r_i: int,
        r_j: int,
        X_C_agent_t1: np.ndarray,
        confidence_comp: float,
        eta_thresh_tau_gt1: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run the faithful tau=2, tau=3 WTA agent-unpacking episode (from ``NSR_Dynamic.py``)."""
        K = self.K
        K2 = K * K
        zero_agent = np.zeros(K, dtype=float)
        X_C_comp_rule = np.zeros(K2, dtype=float)
        X_C_comp_rule[r_i * K + r_j] = confidence_comp

        X_R_series = np.zeros((2, K), dtype=float)
        I_C_agent_series = np.zeros((2, K), dtype=float)

        X_C_agent = X_C_agent_t1.copy()
        X_C_comp = X_C_comp_rule.copy()
        agent_states = []
        for tau in range(2):
            X_C_agent, X_C_comp = self._c_reasoning_dynamic(
                X_C_agent,
                X_C_comp,
                X_R_series[tau],
                I_C_agent_series[tau],
                eta_thresh=eta_thresh_tau_gt1,
            )
            agent_states.append(X_C_agent.copy())

        X_C_agent_t2 = agent_states[0]
        if r_i == r_k:
            X_C_agent_t2 = zero_agent.copy()
            X_C_agent_t2[r_i] = 1.0
            X_C_agent_t3, _ = self._c_reasoning_dynamic(
                X_C_agent_t2,
                X_C_comp_rule,
                X_R_series[1],
                I_C_agent_series[1],
                eta_thresh=eta_thresh_tau_gt1,
            )
        else:
            X_C_agent_t3 = agent_states[1]

        # Self-composition fallback (r_i == r_j): W_agent_agent has zero diagonal
        # (and W_agent_comp[i, i*K+i] is overwritten by w_weak=0.6), so c_i misses
        # the w_diffuse=0.5 recurrent boost at tau=3 whenever rule confidence < 0.63
        # (common under noise / neocortical inertia). If c_i won tau=2, sustain c_j=c_i.
        if r_i == r_j and X_C_agent_t2[r_i] > 0.0 and X_C_agent_t3[r_j] <= 0.0 and confidence_comp > 0.0:
            X_C_agent_t3 = zero_agent.copy()
            X_C_agent_t3[r_j] = 1.0
        return X_C_agent_t2, X_C_agent_t3

    def _episode_pair_qualifier_compatible(self, ep1_id: int, ep2_id: int) -> bool:
        q1 = self.episodes[ep1_id].qualifiers
        q2 = self.episodes[ep2_id].qualifiers
        if not q1 or not q2:
            return True
        q1_map = dict(q1)
        return not any(qk in q1_map and q1_map[qk] != qv for qk, qv in q2)

    def _episodes_qualifier_compatible(
        self,
        ep1_list: Sequence[Tuple[int, float]],
        ep2_list: Sequence[Tuple[int, float]],
    ) -> bool:
        if not ep1_list or not ep2_list:
            return True
        return any(
            self._episode_pair_qualifier_compatible(e1, e2)
            for e1, _ in ep1_list
            for e2, _ in ep2_list
        )

    def query(
        self,
        h: int,
        r: int,
        *,
        T: Optional[int] = None,
        use_WRR: bool = True,
        use_C_layer: Optional[bool] = None,
        agg_mode: str = "max",
        alpha: Optional[float] = None,
        top_rules_fraction: float = 1.0,
        time: TimeSpec = None,
        time_mode: str = "at",
        qualifiers: Optional[Union[Mapping[int, int], Sequence[Qualifier]]] = None,
        qualifier_mode: Optional[str] = None,
        recorder: Optional[Dict[str, object]] = None,
    ) -> Dict[int, float]:
        """Unified query API for static, temporal, hyper-relational, and noisy KGs."""
        steps = int(self.ecfg.T_infer_bt if T is None else max(int(T), self.ecfg.T_infer_bt))
        use_c = self.cfg.enable_C_layer_by_default if use_C_layer is None else bool(use_C_layer)
        alpha_value = float(self.cfg.alpha if alpha is None else alpha)
        norm_quals = self._normalize_qualifiers(qualifiers) if qualifiers is not None else None

        if use_c:
            return self._query_with_C_episodic(
                int(h),
                int(r),
                T=steps,
                use_WRR=bool(use_WRR),
                agg_mode=agg_mode,
                alpha=alpha_value,
                top_rules_fraction=top_rules_fraction,
                time=time,
                time_mode=time_mode,
                qualifiers=norm_quals,
                qualifier_mode=qualifier_mode,
                recorder=recorder,
            )
        scores, _ = self._query_single_bt(
            int(h),
            int(r),
            T=steps,
            use_WRR=bool(use_WRR),
            time=time,
            time_mode=time_mode,
            qualifiers=norm_quals,
            qualifier_mode=qualifier_mode,
            recorder=recorder,
        )
        return scores

    # ------------------------------------------------------------------
    # Rule Inspection (including Temporal Phase Rules)
    # ------------------------------------------------------------------
    def get_learned_temporal_rules(
        self,
        id2rel: Optional[Sequence[str]] = None,
        *,
        threshold: Optional[float] = None,
        min_support: Optional[float] = None,
    ) -> List[Dict[str, int | float | str]]:
        """Inspect learned phase-conditioned compositional rules ``(phase, r_i, r_j) => r_k``."""
        thresh = float(self.cfg.C_rule_threshold if threshold is None else threshold)
        sup_min = float(self.ecfg.temporal_C_min_support if min_support is None else min_support)
        rules: List[Dict[str, int | float | str]] = []
        for phase in range(3):
            for r_k in range(self.K):
                active = np.argwhere(
                    (self.W_comp_temporal[phase, r_k] >= thresh)
                    & (self.C_support_temporal[phase] >= sup_min)
                )
                for raw_i, raw_j in active:
                    r_i, r_j = int(raw_i), int(raw_j)
                    rules.append(
                        {
                            "phase": PHASE_NAMES[phase],
                            "rule": (
                                f"[{PHASE_NAMES[phase]}] "
                                f"{self._relation_name(r_i, id2rel)} + "
                                f"{self._relation_name(r_j, id2rel)} => "
                                f"{self._relation_name(r_k, id2rel)}"
                            ),
                            "r_i": r_i,
                            "r_j": r_j,
                            "r_k": r_k,
                            "confidence": float(self.W_comp_temporal[phase, r_k, r_i, r_j]),
                            "support": float(self.C_support_temporal[phase, r_i, r_j]),
                            "hits": float(self.C_hit_temporal[phase, r_k, r_i, r_j]),
                        }
                    )
        rules.sort(key=lambda x: (-float(x["confidence"]), -float(x["support"]), str(x["phase"])))
        return rules

    # ------------------------------------------------------------------
    # Model persistence (saves episodes, Time-Cell config, W_RR, and C-layer)
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Save episodic memory engrams, temporal C-layer, and configuration to ``.npz``."""
        import json

        self._ensure_episodic_sparse()
        ep_records = [
            {
                "episode_id": ep.episode_id,
                "kind": ep.kind,
                "h": ep.h,
                "r": ep.r,
                "t": ep.t,
                "qualifiers": list(ep.qualifiers),
                "roles": list(ep.roles),
                "t_start": ep.t_start,
                "t_end": ep.t_end,
                "confidence": ep.confidence,
                "hipp_trace": ep.hipp_trace,
                "semantic_support": ep.semantic_support,
                "observation_count": ep.observation_count,
            }
            for ep in self.episodes
        ]
        np.savez(
            path,
            N=self.N,
            M=self.M,
            W_RR=self.W_RR,
            W_comp_agent=self.W_comp_agent,
            C_support=self.C_support,
            C_hit_count=self.C_hit_count,
            W_comp_temporal=self.W_comp_temporal,
            C_support_temporal=self.C_support_temporal,
            C_hit_temporal=self.C_hit_temporal,
            episodes_json=np.array(json.dumps(ep_records), dtype=object),
            cfg_json=np.array(json.dumps(self.ecfg.to_dict()), dtype=object),
        )

    @classmethod
    def load(cls, path: str) -> "NSRDynamicEpisodic":
        """Load an episodic NSR model previously saved with ``save``."""
        import json

        data = np.load(path, allow_pickle=True)
        N = int(data["N"])
        M = int(data["M"])
        cfg_dict = json.loads(str(data["cfg_json"]))
        cfg = NSREpisodicConfig(**{k: v for k, v in cfg_dict.items() if k in NSREpisodicConfig.__dataclass_fields__})
        model = cls(N, M, cfg)

        ep_records = json.loads(str(data["episodes_json"]))
        for rec in ep_records:
            time_val: TimeSpec = (
                (float(rec["t_start"]), float(rec["t_end"]))
                if rec["t_start"] is not None and rec["t_end"] is not None
                else None
            )
            if rec["kind"] == "event":
                ep_id = model.encode_episode(
                    roles=[(int(q), int(v)) for q, v in rec["roles"]],
                    time=time_val,
                    confidence=float(rec["confidence"]),
                )
            else:
                ep_id = model.encode_episode(
                    h=int(rec["h"]),
                    r=int(rec["r"]),
                    t=int(rec["t"]),
                    qualifiers=[(int(q), int(v)) for q, v in rec["qualifiers"]],
                    time=time_val,
                    confidence=float(rec["confidence"]),
                )
            ep = model.episodes[ep_id]
            ep.confidence = float(rec["confidence"])
            ep.hipp_trace = float(rec["hipp_trace"])
            ep.semantic_support = float(rec["semantic_support"])
            ep.observation_count = int(rec["observation_count"])

        model.W_RR = data["W_RR"]
        model.W_comp_agent = data["W_comp_agent"]
        model.C_support = data["C_support"]
        model.C_hit_count = data["C_hit_count"]
        model.W_comp_temporal = data["W_comp_temporal"]
        model.C_support_temporal = data["C_support_temporal"]
        model.C_hit_temporal = data["C_hit_temporal"]
        model._ep_dirty = True
        model._sparse_dirty = True
        model._erz_cache.clear()
        model._erz_bt_cache.clear()
        model._ensure_episodic_sparse()
        return model
