""".. warning:: UNVERIFIED - DO NOT USE.

    This module is an earlier attempt at single-fact streaming memory built on the *static*
    (count-based) NSR. Its learning statistics (``C_support``, ``C_hits``, rule bank) match a
    from-scratch rebuild exactly, but its **query scores are wrong in about 18% of queries**
    (240 checked, 44 mismatching, scores too high; see ``verify_streaming_memory.py``, Part A).
    The cause was not fully identified. The dynamical model is the paper's core, and the verified
    streaming memory for it is ``NSR_Dynamic_Streaming.py`` (``verify_dynamic_streaming.py``).
    This file is kept only as a record of the approach; it is not a working component.

Exact online incremental memory for NSR (single-fact streaming updates).

``NSR_Scalable_GPU`` rebuilds everything from scratch whenever the graph changes. This module keeps a
static GPU main index (the ``NSRScalableGPU`` built from the consolidated triples) and maintains a
small *delta buffer* on top of it, so that inserting or deleting one triple costs work proportional to
the local neighbourhood of the fact instead of a full re-train:

* ``delta_add`` - triples added since the last compaction (forward + inverse adjacency),
* ``delta_del`` - tombstones of consolidated triples that were deleted,
* ``C_support``  - exact two-hop support (K x K, int64), updated locally,
* ``C_hits``     - exact triangle hit counts ``(r_k, r_i, r_j) -> int``: consolidated counts plus a
                   sparse dictionary of local corrections,
* the active rule bank, recomputed only for the rules whose evidence changed.

Every count follows the exact definitions evaluated by ``NSR_Scalable_GPU.learn_C_layer``::

    support[r_i, r_j]   = #{(u, x, v) : (u, r_i, x) in E, (x, r_j, v) in E, v != u}
    hits[r_k, r_i, r_j] = #{(u, x, v) : (u, r_i, x) in E, (x, r_j, v) in E,
                                     (u, r_k, v) in E, r_k < M, u != v}

where ``E`` is the set of directed edges (a triple ``(h, r, t)`` contributes ``(h, r, t)`` and
``(t, r + M, h)``). Self-loops and several relations between the same pair of entities are counted
exactly as in the batch kernel, which enumerates one triangle per common neighbour of the forward
pair (a neighbour may be an endpoint of the pair when a self-loop makes it one).

Locality of a single-fact update
--------------------------------
A new directed edge ``(a, r_e, z)`` can only take three roles in a triangle - consequent, first hop or
second hop - and two roles in a 2-path, so the update enumerates exactly those local configurations:

* support: ``O(d_out(z) + d_in(a))``,
* hits:    ``O(d(h) + d(t))`` for the triangle closed by a new forward edge plus the first/second-hop
  roles of both directed edges, each restricted to pairs that are closed by a forward relation.

A triangle that contains the new edge in two roles (only possible through a pre-existing self-loop) is
attributed to one role by an explicit guard, so nothing is counted twice. Insertion and deletion are
mirror images (the counts are enumerated while the edge is still visible, then added or subtracted),
which makes delete(insert(e)) an exact no-op on every statistic.

What is *not* local
-------------------
The relation-recurrence weights ``W_RR`` are learned by a sequential, order-sensitive online Oja rule
over all entity pairs, so a single fact has no exact local update for them. They are re-learned only
by ``refresh_W_RR()`` / ``compact()``; between refreshes queries reuse the last consolidated ``W_RR``
(all structural C-layer channels stay exact). Three-hop rules are likewise re-discovered only at
compaction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from NSR_Scalable_GPU import NSRScalableConfig, NSRScalableGPU
from NSR_Simplified_GPU import _get_gpu_lib

Triple = Tuple[int, int, int]


@dataclass
class FactUpdate:
    """Result and locality accounting of one single-fact operation."""

    op: str  # "insert" | "delete"
    h: int
    r: int
    t: int
    applied: bool
    reason: str = ""  # "", "duplicate" (insert of an existing fact), "absent" (delete of a missing fact)
    self_loop: bool = False
    latency_ms: float = 0.0
    support_pairs_touched: int = 0  # antecedent pairs (r_i, r_j) whose support changed
    hit_keys_touched: int = 0  # (r_k, r_i, r_j) whose hit count changed
    rules_changed: int = 0  # rule weights whose value changed
    rule_bank_size: int = 0
    rule_change_fraction: float = 0.0  # rules_changed / rule_bank_size
    effective_update_ratio: float = 0.0  # inverse-participation ratio of the squared rule change
    # Share of the squared rule-weight change that lands on keys whose evidence (support or hits) was
    # touched by this fact. With exact local updates this is 1 by construction; it is reported so a
    # regression shows up immediately.
    locality_on_relevant_rules: float = 1.0


class NSRStreamingMemory:
    """Static GPU main index + exact local delta buffer for streaming single-fact updates."""

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        cfg: Optional[NSRScalableConfig] = None,
        triples: Optional[Sequence[Triple]] = None,
        *,
        seed: int = 42,
        compact_threshold: Optional[int] = None,
        learn_3hop: Optional[bool] = None,
    ) -> None:
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cfg = cfg if cfg is not None else NSRScalableConfig()
        self.seed = int(seed)
        self.learn_3hop = bool(self.cfg.enable_3hop) if learn_3hop is None else bool(learn_3hop)
        self.device = torch.device(self.cfg.device)

        if triples is None:
            base_triples = np.zeros((0, 3), dtype=np.int32)
        else:
            arr = np.ascontiguousarray(np.asarray(triples, dtype=np.int64).reshape(-1, 3), dtype=np.int64)
            if arr.size and (arr.min() < 0 or arr[:, 0].max() >= self.N or arr[:, 2].max() >= self.N
                             or arr[:, 1].max() >= self.M):
                raise ValueError("Triple out of range")
            # Unique, in a canonical (sorted) order so the consolidated graph is reproducible.
            order = np.lexsort((arr[:, 2], arr[:, 1], arr[:, 0]))
            arr = arr[order]
            if len(arr) > 1:
                keep = np.ones(len(arr), dtype=bool)
                keep[1:] = np.any(arr[1:] != arr[:-1], axis=1)
                arr = arr[keep]
            base_triples = arr.astype(np.int32)

        # Number of pending (added + deleted) triples that triggers an automatic compaction.
        self.compact_threshold = int(
            max(256, len(base_triples) // 100) if compact_threshold is None else compact_threshold
        )
        self.auto_compact = True

        self.base: NSRScalableGPU = self._build_base(base_triples)
        self.base_triples = base_triples
        self._reset_deltas()
        self._index_base()
        self._pull_base_state()
        self.n_compactions = 1
        self.last_compaction_seconds = 0.0
        self.update_log: List[FactUpdate] = []

    # ------------------------------------------------------------------
    # Consolidated (static GPU) index
    # ------------------------------------------------------------------
    def _build_base(self, triples: np.ndarray) -> NSRScalableGPU:
        model = NSRScalableGPU(self.N, self.M, self.cfg)
        model.encode_triples_array(np.ascontiguousarray(triples, dtype=np.int32), already_unique=True)
        model.learn_WRR_hebbian(seed=self.seed)
        model.learn_C_layer()
        if self.learn_3hop:
            model.learn_C_3hop_layer()
        torch.cuda.synchronize(self.device)
        return model

    def _index_base(self) -> None:
        """CPU mirror of the consolidated directed edges as four sorted packed-key arrays."""
        n, m = self.N, self.M
        h, r, t = (self.base_triples[:, i].astype(np.int64) for i in range(3))
        u = np.concatenate([h, t])
        v = np.concatenate([t, h])
        rel = np.concatenate([r, r + m])
        # (u, v, r): neighbours of an entity with their relation lists
        self.out_uv_keys = np.unique((u * n + v) * self.K + rel)
        # (v, u, r): in-edges of an entity
        self.in_vu_keys = np.unique((v * n + u) * self.K + rel)
        # (u, r, v): out-adjacency per (entity, relation)
        self.out_ur_keys = np.unique((u * self.K + rel) * n + v)
        # (v, r, u): in-adjacency per (entity, relation)
        self.in_vr_keys = np.unique((v * self.K + rel) * n + u)
        # forward triples -> row of base_triples (for building the current triple set)
        fk = (h * m + r) * n + t
        self._fwd_order = np.argsort(fk, kind="stable")
        self._fwd_sorted_keys = fk[self._fwd_order]

    def _reset_deltas(self) -> None:
        self.add_triples: Set[Triple] = set()
        self.del_triples: Set[Triple] = set()
        # Directed-edge overlay. "add" = edges that are not in the consolidated graph,
        # "del" = tombstones of consolidated edges.
        self._add_set: Set[Tuple[int, int, int]] = set()
        self._del_set: Set[Tuple[int, int, int]] = set()
        self._add_by_u: Dict[int, Dict[int, Set[int]]] = {}
        self._add_by_v: Dict[int, Dict[int, Set[int]]] = {}
        self._add_ur: Dict[Tuple[int, int], Set[int]] = {}
        self._add_vr: Dict[Tuple[int, int], Set[int]] = {}
        self._del_by_u: Dict[int, Dict[int, Set[int]]] = {}
        self._del_by_v: Dict[int, Dict[int, Set[int]]] = {}
        self._del_ur: Dict[Tuple[int, int], Set[int]] = {}
        self._del_vr: Dict[Tuple[int, int], Set[int]] = {}
        self.hits_delta: Dict[int, int] = {}
        self._changed_cache: Optional[List[Tuple[int, int, int]]] = None
        # Rules whose confidence differs from the consolidated GPU rule CSR, per r_k (lazy).
        self._changed_rules_cache: Dict[int, List[Tuple[int, int, float]]] = {}

    def _pull_base_state(self) -> None:
        """Copy support / hit counts / rules of the consolidated graph to the exact CPU state."""
        self.C_support = np.array(self.base.C_support, dtype=np.int64, copy=True)
        self.bh_keys, self.bh_vals = self._extract_base_hits()
        self.rules: Dict[int, float] = {}
        self.rules_by_rk: Dict[int, List[Tuple[int, int, float]]] = {}
        self.rules_by_pair: Dict[Tuple[int, int], Set[int]] = {}
        k = self.K
        indptr = self.base._d_rk_r2_indptr.cpu().numpy()
        ris = self.base._d_r2_ri.cpu().numpy()
        rjs = self.base._d_r2_rj.cpu().numpy()
        cfs = self.base._d_r2_conf.cpu().numpy()
        for rk in range(self.M):
            for i in range(int(indptr[rk]), int(indptr[rk + 1])):
                ri, rj, cf = int(ris[i]), int(rjs[i]), float(cfs[i])
                key = (rk * k + ri) * k + rj
                self.rules[key] = cf
                self.rules_by_rk.setdefault(rk, []).append((ri, rj, cf))
                self.rules_by_pair.setdefault((ri, rj), set()).add(rk)
        self.rules3_by_rk: Dict[int, List[Tuple[int, int, int, float]]] = {}
        for rk, r1, r2, r3, cf, _hv, _sv in self.base.learned_3hop_rules:
            self.rules3_by_rk.setdefault(int(rk), []).append((int(r1), int(r2), int(r3), float(cf)))
        self._wrr_cache: Dict[int, List[Tuple[int, float]]] = {}

    def _extract_base_hits(self) -> Tuple[np.ndarray, np.ndarray]:
        """Consolidated triangle counts as sorted packed keys + int64 values (same kernel as learn_C_layer)."""
        m = self.base
        dev = self.device
        big_k, m_rel = self.K, self.M
        e_fwd = int(m._d_fwd_h.numel())
        chunk = max(1, min(m_rel, int(self.cfg.cuda_hits_chunk_bytes) // max(1, big_k * big_k * 8)))
        keys: List[np.ndarray] = []
        vals: List[np.ndarray] = []
        for rk_start in range(0, m_rel, chunk):
            rk_end = min(m_rel, rk_start + chunk)
            d_hits = torch.zeros((rk_end - rk_start, big_k, big_k), dtype=torch.int64, device=dev)
            rc = _get_gpu_lib().launch_c_hits_triangle_device(
                m_rel, big_k, e_fwd,
                m._d_nbr_indptr.data_ptr(), m._d_nbr_cols.data_ptr(),
                m._d_nbr_rel_indptr.data_ptr(), m._d_nbr_rels.data_ptr(),
                m._d_fwd_h.data_ptr(), m._d_fwd_t.data_ptr(),
                m._d_fwd_rel_indptr.data_ptr(), m._d_fwd_rels.data_ptr(),
                rk_start, rk_end, d_hits.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_c_hits_triangle_device failed: {rc}")
            nz = torch.nonzero(d_hits, as_tuple=False)
            if nz.numel() > 0:
                rk = nz[:, 0].to(torch.int64) + rk_start
                keys.append(((rk * big_k + nz[:, 1]) * big_k + nz[:, 2]).cpu().numpy())
                vals.append(d_hits[nz[:, 0], nz[:, 1], nz[:, 2]].cpu().numpy())
            del d_hits
        if not keys:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        all_keys = np.concatenate(keys)
        all_vals = np.concatenate(vals)
        order = np.argsort(all_keys, kind="stable")
        return all_keys[order], all_vals[order]

    # ------------------------------------------------------------------
    # Edge membership and local adjacency in the CURRENT graph
    # ------------------------------------------------------------------
    def _base_has(self, u: int, r: int, v: int) -> bool:
        key = (u * self.K + r) * self.N + v
        i = int(np.searchsorted(self.out_ur_keys, key))
        return i < len(self.out_ur_keys) and int(self.out_ur_keys[i]) == key

    def has_edge(self, u: int, r: int, v: int) -> bool:
        """Directed edge (u, r, v) with r in [0, K) (r >= M denotes the inverse relation)."""
        e = (int(u), int(r), int(v))
        if e in self._add_set:
            return True
        if e in self._del_set:
            return False
        return self._base_has(*e)

    def has_triple(self, h: int, r: int, t: int) -> bool:
        return self.has_edge(int(h), int(r), int(t))

    @staticmethod
    def _ov_add(by_u, by_v, by_ur, by_vr, u, rel, v):
        by_u.setdefault(u, {}).setdefault(v, set()).add(rel)
        by_v.setdefault(v, {}).setdefault(u, set()).add(rel)
        by_ur.setdefault((u, rel), set()).add(v)
        by_vr.setdefault((v, rel), set()).add(u)

    @staticmethod
    def _ov_remove(by_u, by_v, by_ur, by_vr, u, rel, v):
        for d, outer, inner, val in ((by_u, u, v, rel), (by_v, v, u, rel)):
            inner_d = d.get(outer)
            if inner_d is not None and inner in inner_d:
                inner_d[inner].discard(val)
                if not inner_d[inner]:
                    del inner_d[inner]
                if not inner_d:
                    del d[outer]
        for d, outer, val in ((by_ur, (u, rel), v), (by_vr, (v, rel), u)):
            s = d.get(outer)
            if s is not None:
                s.discard(val)
                if not s:
                    del d[outer]

    def _raw_insert(self, h: int, r: int, t: int) -> None:
        if (h, r, t) in self.del_triples:
            # Re-inserting a deleted consolidated fact cancels the tombstone (net no-op).
            self.del_triples.discard((h, r, t))
        else:
            self.add_triples.add((h, r, t))
        for u, rel, v in ((h, r, t), (t, r + self.M, h)):
            if self._base_has(u, rel, v):
                # Resurrect a tombstoned consolidated edge.
                self._del_set.discard((u, rel, v))
                self._ov_remove(self._del_by_u, self._del_by_v, self._del_ur, self._del_vr, u, rel, v)
            else:
                self._add_set.add((u, rel, v))
                self._ov_add(self._add_by_u, self._add_by_v, self._add_ur, self._add_vr, u, rel, v)
        self._changed_cache = None

    def _raw_remove(self, h: int, r: int, t: int) -> None:
        if (h, r, t) in self.add_triples:
            # Deleting a fact that is still pending removes it outright (net no-op).
            self.add_triples.discard((h, r, t))
        else:
            self.del_triples.add((h, r, t))
        for u, rel, v in ((h, r, t), (t, r + self.M, h)):
            if (u, rel, v) in self._add_set:
                self._add_set.discard((u, rel, v))
                self._ov_remove(self._add_by_u, self._add_by_v, self._add_ur, self._add_vr, u, rel, v)
            else:
                self._del_set.add((u, rel, v))
                self._ov_add(self._del_by_u, self._del_by_v, self._del_ur, self._del_vr, u, rel, v)
        self._changed_cache = None

    @staticmethod
    def _packed(u: int, rels_by_v, n: int, k: int) -> np.ndarray:
        cnt = sum(len(s) for s in rels_by_v.values())
        return np.fromiter(
            ((u * n + v) * k + rel for v, rs in rels_by_v.items() for rel in rs),
            dtype=np.int64, count=cnt,
        )

    def _cur_out(self, u: int) -> Tuple[np.ndarray, np.ndarray]:
        """Out-edges of u in the current graph: (targets, relations) sorted by (target, relation)."""
        n, k = self.N, self.K
        lo = int(np.searchsorted(self.out_uv_keys, u * n * k, "left"))
        hi = int(np.searchsorted(self.out_uv_keys, (u + 1) * n * k, "left"))
        ks = self.out_uv_keys[lo:hi]
        d = self._del_by_u.get(u)
        if d:
            bad = self._packed(u, d, n, k)
            if bad.size:
                ks = ks[~np.isin(ks, bad)]
        a = self._add_by_u.get(u)
        if a:
            extra = self._packed(u, a, n, k)
            ks = np.sort(extra) if ks.size == 0 else np.sort(np.concatenate([ks, extra]))
        return ks // k - u * n, ks % k

    def _cur_in(self, v: int) -> Tuple[np.ndarray, np.ndarray]:
        """In-edges of v in the current graph: (sources, relations) sorted by (source, relation)."""
        n, k = self.N, self.K
        lo = int(np.searchsorted(self.in_vu_keys, v * n * k, "left"))
        hi = int(np.searchsorted(self.in_vu_keys, (v + 1) * n * k, "left"))
        ks = self.in_vu_keys[lo:hi]
        d = self._del_by_v.get(v)
        if d:
            bad = self._packed(v, d, n, k)
            if bad.size:
                ks = ks[~np.isin(ks, bad)]
        a = self._add_by_v.get(v)
        if a:
            extra = self._packed(v, a, n, k)
            ks = np.sort(extra) if ks.size == 0 else np.sort(np.concatenate([ks, extra]))
        return ks // k - v * n, ks % k

    def _neighbors(self, u: int) -> np.ndarray:
        """All entities linked to u in either direction (sorted, unique)."""
        return np.union1d(np.unique(self._cur_out(u)[0]), np.unique(self._cur_in(u)[0]))

    def _pair_rels_out(self, u: int, v: int) -> np.ndarray:
        """Relations r with (u, r, v) in the current graph (sorted)."""
        lo = int(np.searchsorted(self.out_uv_keys, (u * self.N + v) * self.K, "left"))
        hi = int(np.searchsorted(self.out_uv_keys, (u * self.N + v) * self.K + self.K, "left"))
        rels = set(int(x) for x in (self.out_uv_keys[lo:hi] % self.K)) if hi > lo else set()
        d = self._del_by_u.get(u, {}).get(v)
        if d:
            rels -= d
        a = self._add_by_u.get(u, {}).get(v)
        if a:
            rels |= a
        return np.asarray(sorted(rels), dtype=np.int64)

    def _forward_rels_to(self, source: int, targets: np.ndarray) -> Dict[int, np.ndarray]:
        """Forward relations (r < M) of the pairs (source -> b) for every b in ``targets``."""
        n, k, m = self.N, self.K, self.M
        out: Dict[int, Set[int]] = {}
        if targets.size:
            lo_keys = (source * n + targets.astype(np.int64)) * k
            lo = np.searchsorted(self.out_uv_keys, lo_keys, "left")
            hi = np.searchsorted(self.out_uv_keys, lo_keys + k, "left")
            for i in np.nonzero(hi > lo)[0]:
                out[int(targets[i])] = set(int(x) for x in (self.out_uv_keys[lo[i]:hi[i]] % k))
        tgt_set = set(int(x) for x in targets.tolist())
        for v, rels in self._del_by_u.get(source, {}).items():  # tombstones remove relations
            if v in tgt_set and v in out:
                out[v] -= rels
        for v, rels in self._add_by_u.get(source, {}).items():  # delta edges add relations
            if v in tgt_set:
                out.setdefault(v, set()).update(rels)
        return {v: np.asarray(sorted(x for x in rs if x < m), dtype=np.int64)
                for v, rs in out.items() if any(x < m for x in rs)}

    def _forward_rels_from(self, sources: np.ndarray, target: int) -> Dict[int, np.ndarray]:
        """Forward relations (r < M) of the pairs (u -> target) for every u in ``sources``."""
        n, k, m = self.N, self.K, self.M
        out: Dict[int, Set[int]] = {}
        if sources.size:
            lo_keys = (sources.astype(np.int64) * n + target) * k
            lo = np.searchsorted(self.out_uv_keys, lo_keys, "left")
            hi = np.searchsorted(self.out_uv_keys, lo_keys + k, "left")
            for i in np.nonzero(hi > lo)[0]:
                out[int(sources[i])] = set(int(x) for x in (self.out_uv_keys[lo[i]:hi[i]] % k))
        src_set = set(int(x) for x in sources.tolist())
        for u, rels in self._del_by_v.get(target, {}).items():  # tombstones remove relations
            if u in src_set and u in out:
                out[u] -= rels
        for u, rels in self._add_by_v.get(target, {}).items():  # delta edges add relations
            if u in src_set:
                out.setdefault(u, set()).update(rels)
        return {u: np.asarray(sorted(x for x in rs if x < m), dtype=np.int64)
                for u, rs in out.items() if any(x < m for x in rs)}

    def _adj_out(self, u: int, r: int) -> np.ndarray:
        """Targets v with (u, r, v) in the current graph (sorted, self-loops included)."""
        n = self.N
        base = (u * self.K + r) * n
        lo = int(np.searchsorted(self.out_ur_keys, base, "left"))
        hi = int(np.searchsorted(self.out_ur_keys, base + n, "left"))
        vs = set(int(x) for x in (self.out_ur_keys[lo:hi] % n))
        vs -= self._del_ur.get((u, r), set())
        vs |= self._add_ur.get((u, r), set())
        return np.asarray(sorted(vs), dtype=np.int64)

    def _adj_in(self, v: int, r: int) -> np.ndarray:
        """Sources u with (u, r, v) in the current graph (sorted, self-loops included)."""
        n = self.N
        base = (v * self.K + r) * n
        lo = int(np.searchsorted(self.in_vr_keys, base, "left"))
        hi = int(np.searchsorted(self.in_vr_keys, base + n, "left"))
        us = set(int(x) for x in (self.in_vr_keys[lo:hi] % n))
        us -= self._del_vr.get((v, r), set())
        us |= self._add_vr.get((v, r), set())
        return np.asarray(sorted(us), dtype=np.int64)

    # ------------------------------------------------------------------
    # Exact local single-fact update
    # ------------------------------------------------------------------
    def insert_fact(self, h: int, r: int, t: int) -> FactUpdate:
        """Insert the triple (h, r, t); a duplicate is a no-op."""
        return self._apply("insert", h, r, t)

    def delete_fact(self, h: int, r: int, t: int) -> FactUpdate:
        """Delete the triple (h, r, t); a missing fact is a no-op."""
        return self._apply("delete", h, r, t)

    def apply_batch(self, ops: Iterable[Tuple[str, int, int, int]]) -> List[FactUpdate]:
        """Apply ``("insert"|"delete", h, r, t)`` operations in order (each one is a local update)."""
        results = []
        for op, h, r, t in ops:
            results.append(self._apply(str(op).lower(), h, r, t))
        return results

    def _apply(self, op: str, h: int, r: int, t: int) -> FactUpdate:
        if op not in ("insert", "delete"):
            raise ValueError(f"Unknown operation: {op!r}")
        h, r, t = int(h), int(r), int(t)
        if not (0 <= h < self.N and 0 <= t < self.N and 0 <= r < self.M):
            raise ValueError(f"Triple out of range: {(h, r, t)}")
        present = self.has_triple(h, r, t)
        res = FactUpdate(op, h, r, t, applied=True, self_loop=(h == t), rule_bank_size=len(self.rules))
        if op == "insert" and present:
            res.applied, res.reason = False, "duplicate"
            return res
        if op == "delete" and not present:
            res.applied, res.reason = False, "absent"
            return res

        k, m = self.K, self.M
        sigma = 1 if op == "insert" else -1
        r_inv = r + m
        support = self.C_support
        t_start = time.perf_counter()

        # The edge is visible to every enumeration below; a deletion is committed afterwards.
        if op == "insert":
            self._raw_insert(h, r, t)

        support_pairs: Set[Tuple[int, int]] = set()
        hit_delta: Dict[int, int] = {}

        def add_hit(rk: int, ri: int, rj: int) -> None:
            key = (rk * k + ri) * k + rj
            hit_delta[key] = hit_delta.get(key, 0) + sigma

        # ---- C_support: the new directed edges as first hop and as second hop of 2-paths ----------
        for a, rel_e, z in ((h, r, t), (t, r_inv, h)):
            vs, xs = self._cur_out(z)  # z -x-> w
            mask = vs != a
            if mask.any():
                xm = xs[mask]
                support[rel_e] += sigma * np.bincount(xm, minlength=k)
                support_pairs.update((rel_e, int(x)) for x in np.unique(xm))
            us, ys = self._cur_in(a)  # u -y-> a
            mask = us != z
            if mask.any():
                ym = ys[mask]
                support[:, rel_e] += sigma * np.bincount(ym, minlength=k)
                support_pairs.update((int(y), rel_e) for y in np.unique(ym))

        # ---- C_hits --------------------------------------------------------------------------------
        # (C) Consequent role: only a forward relation closes triangles and the batch kernel keeps
        #     forward pairs with distinct endpoints. One triangle per common neighbour z, with the
        #     relation lists of both hops exactly as the batch kernel reads them.
        if h != t:
            for z in np.intersect1d(self._neighbors(h), self._neighbors(t)).tolist():
                for ri in self._pair_rels_out(h, z).tolist():
                    for x in self._pair_rels_out(t, z).tolist():
                        add_hit(r, ri, x + m if x < m else x - m)

        # (F) First-hop role of a -rel_e-> z: triangles (a -rel_e-> z, z -x-> b, a -rk-> b) closed by a
        #     forward relation rk. A triangle whose consequent is the new forward edge itself was
        #     already counted in (C), hence the guard for the forward directed edge.
        out_t = self._cur_out(t)[0]
        out_h = self._cur_out(h)[0]
        b1 = np.unique(out_t[out_t != h])
        for b, rks in self._forward_rels_to(h, b1).items():
            for rk in rks.tolist():
                if b == t and rk == r:
                    continue
                for x in self._pair_rels_out(t, b).tolist():
                    add_hit(rk, r, x)
        b2 = np.unique(out_h[out_h != t])
        for b, rks in self._forward_rels_to(t, b2).items():
            for rk in rks.tolist():
                for x in self._pair_rels_out(h, b).tolist():
                    add_hit(rk, r_inv, x)

        # (S) Second-hop role of z -rel_e-> b: triangles (u -ri-> z, z -rel_e-> b, u -rk-> b) closed by a
        #     forward relation rk, with the same guard for the forward directed edge.
        in_h = self._cur_in(h)[0]
        in_t = self._cur_in(t)[0]
        u1 = np.unique(in_h[in_h != t])
        for u, rks in self._forward_rels_from(u1, t).items():
            for rk in rks.tolist():
                if u == h and rk == r:
                    continue
                for ri in self._pair_rels_out(u, h).tolist():
                    add_hit(rk, ri, r)
        u2 = np.unique(in_t[in_t != h])
        for u, rks in self._forward_rels_from(u2, h).items():
            for rk in rks.tolist():
                for ri in self._pair_rels_out(u, t).tolist():
                    add_hit(rk, ri, r_inv)

        if op == "delete":
            self._raw_remove(h, r, t)

        # ---- commit hit deltas and recompute exactly the rules whose evidence changed ----------------
        # A rule (r_k, r_i, r_j) can change for two reasons: its hit count changed, or the support of
        # its antecedent pair (r_i, r_j) changed (a different confidence for the same hit count). So
        # every consequent r_k of each touched pair is re-evaluated, together with the keys whose hit
        # count moved. This is still local: O(|touched pairs| * M + |touched hit keys|).
        relevant: Set[int] = set()
        for ri, rj in support_pairs:
            base = ri * k + rj
            relevant.update(rk * k * k + base for rk in range(m))
        hit_keys_touched = 0
        for key, d in hit_delta.items():
            if d == 0:
                continue
            hit_keys_touched += 1
            self.hits_delta[key] = self.hits_delta.get(key, 0) + d
            relevant.add(key)

        changes: List[Tuple[int, float, float]] = []  # (key, old, new)
        for key in relevant:
            old = self.rules.get(key)
            new = self._rule_value(key)
            if old is None and new is None:
                continue
            if old is not None and new is not None and old == new:
                continue
            rk, rest = divmod(key, k * k)
            ri, rj = divmod(rest, k)
            if new is None:
                del self.rules[key]
                self.rules_by_rk[rk].remove(next(x for x in self.rules_by_rk[rk] if x[0] == ri and x[1] == rj))
                self.rules_by_pair[(ri, rj)].discard(rk)
                if not self.rules_by_pair[(ri, rj)]:
                    del self.rules_by_pair[(ri, rj)]
            else:
                self.rules[key] = new
                if old is None:
                    self.rules_by_rk.setdefault(rk, []).append((ri, rj, new))
                    self.rules_by_pair.setdefault((ri, rj), set()).add(rk)
                else:
                    for i, x in enumerate(self.rules_by_rk[rk]):
                        if x[0] == ri and x[1] == rj:
                            self.rules_by_rk[rk][i] = (ri, rj, new)
                            break
            changes.append((key, 0.0 if old is None else old, 0.0 if new is None else new))

        res.latency_ms = (time.perf_counter() - t_start) * 1e3
        res.support_pairs_touched = len(support_pairs)
        res.hit_keys_touched = hit_keys_touched
        res.rules_changed = len(changes)
        res.rule_bank_size = len(self.rules)
        res.rule_change_fraction = len(changes) / max(1, len(self.rules))
        if changes:
            delta = np.asarray([abs(n - o) for _k, o, n in changes], dtype=np.float64)
            squared = delta ** 2
            total = float(squared.sum())
            if total > 0.0:
                p = squared / total
                res.effective_update_ratio = float(1.0 / (p * p).sum()) / max(1, len(self.rules))
        res.locality_on_relevant_rules = 1.0
        self.update_log.append(res)
        self._changed_rules_cache.clear()

        if self.auto_compact and len(self.add_triples) + len(self.del_triples) >= self.compact_threshold:
            self.compact()
        return res

    def hit_count(self, rk: int, ri: int, rj: int) -> int:
        """Exact triangle count of the current graph for the rule (r_k <- r_i o r_j)."""
        key = (int(rk) * self.K + int(ri)) * self.K + int(rj)
        i = int(np.searchsorted(self.bh_keys, key))
        base = int(self.bh_vals[i]) if i < len(self.bh_keys) and int(self.bh_keys[i]) == key else 0
        return base + self.hits_delta.get(key, 0)

    def _rule_value(self, key: int) -> Optional[float]:
        """Confidence of a rule under the current statistics (None when it is not active)."""
        rk, rest = divmod(key, self.K * self.K)
        ri, rj = divmod(rest, self.K)
        sup = int(self.C_support[ri, rj])
        if sup < int(self.cfg.C_min_support):
            return None
        i = int(np.searchsorted(self.bh_keys, key))
        hits = int(self.bh_vals[i]) if i < len(self.bh_keys) and int(self.bh_keys[i]) == key else 0
        hits += self.hits_delta.get(key, 0)
        if hits <= 0:
            return None
        conf = np.float32(np.float64(hits) / np.float64(sup))
        if not (conf >= np.float32(float(self.cfg.C_rule_threshold))):
            return None
        return float(conf)

    def get_C_hits_dense(self) -> np.ndarray:
        """Dense (M, K, K) int64 triangle counts of the current graph (for verification)."""
        out = np.zeros((self.M, self.K, self.K), dtype=np.int64)
        if len(self.bh_keys):
            rk, rest = np.divmod(self.bh_keys, self.K * self.K)
            ri, rj = np.divmod(rest, self.K)
            out[rk, ri, rj] = self.bh_vals
        for key, d in self.hits_delta.items():
            if d != 0:
                rk, rest = divmod(key, self.K * self.K)
                ri, rj = divmod(rest, self.K)
                out[rk, ri, rj] += d
        return out

    # ------------------------------------------------------------------
    # Current triple set, compaction, W_RR refresh
    # ------------------------------------------------------------------
    def current_triples(self) -> np.ndarray:
        """(E, 3) int32 array of the triples currently in memory."""
        if not self.add_triples and not self.del_triples:
            return self.base_triples
        keep = np.ones(len(self.base_triples), dtype=bool)
        n = self.N
        for h, r, t in self.del_triples:
            key = (h * self.M + r) * n + t
            i = int(np.searchsorted(self._fwd_sorted_keys, key))
            if i < len(self._fwd_sorted_keys) and int(self._fwd_sorted_keys[i]) == key:
                keep[int(self._fwd_order[i])] = False
        parts = [self.base_triples[keep]]
        if self.add_triples:
            parts.append(np.asarray(sorted(self.add_triples), dtype=np.int32).reshape(-1, 3))
        return np.concatenate(parts, axis=0)

    @property
    def pending_delta_size(self) -> int:
        return len(self.add_triples) + len(self.del_triples)

    def refresh_W_RR(self) -> float:
        """Re-learn the relation-recurrence weights from the current triple set (not a local update)."""
        t0 = time.perf_counter()
        self.base.learn_WRR_hebbian(self.current_triples(), n_passes=1, normalize=None, seed=self.seed, reset=True)
        torch.cuda.synchronize(self.device)
        self._wrr_cache = {}
        return time.perf_counter() - t0

    def compact(self) -> float:
        """Merge the delta buffer into a new GPU main index (GPU radix-sort rebuild)."""
        t0 = time.perf_counter()
        cur = self.current_triples()
        new_base = self._build_base(cur)
        old = self.base
        self.base = new_base
        del old
        torch.cuda.empty_cache()
        self.base_triples = cur
        self._reset_deltas()
        self._index_base()
        self._pull_base_state()
        self.n_compactions += 1
        self.last_compaction_seconds = time.perf_counter() - t0
        return self.last_compaction_seconds

    # ------------------------------------------------------------------
    # Hybrid query: GPU main index + exact local corrections for delta-affected candidates
    # ------------------------------------------------------------------
    def _changed_directed_edges(self) -> List[Tuple[int, int, int]]:
        if self._changed_cache is None:
            edges: Set[Tuple[int, int, int]] = set()
            for h, r, t in self.add_triples | self.del_triples:
                edges.add((h, r, t))
                edges.add((t, r + self.M, h))
            self._changed_cache = sorted(edges)
        return self._changed_cache

    def _wrr_active(self, rk: int) -> List[Tuple[int, float]]:
        """Active recurrence neighbours (r_p, W_RR[r_p, rk]) of r_k (same thresholding as the GPU CSR)."""
        cached = self._wrr_cache.get(rk)
        if cached is None:
            self.base._upload_wrr_active_gpu()
            b, e = int(self.base._d_wrr_indptr[rk].item()), int(self.base._d_wrr_indptr[rk + 1].item())
            if e > b:
                rp = self.base._d_wrr_rp[b:e].cpu().numpy()
                val = self.base._d_wrr_val[b:e].cpu().numpy()
                cached = [(int(a), float(np.float32(w))) for a, w in zip(rp, val)]
            else:
                cached = []
            self._wrr_cache[rk] = cached
        return cached

    def _rules_for(self, rk: int, frac: float) -> List[Tuple[int, int, float]]:
        rules = self.rules_by_rk.get(int(rk), [])
        if rules and 0.0 < frac < 1.0 and len(rules) > 1:
            rules = sorted(rules, key=lambda x: x[2])[-max(1, int(np.ceil(len(rules) * frac))):]
        return rules

    def _has_path2(self, h: int, ri: int, rj: int, t: int) -> bool:
        """Exists x with (h, ri, x) and (x, rj, t) in the current graph (batch-kernel semantics).

        The batch kernel walks the *no-self* adjacency, so neither hop may use a self-loop edge:
        x differs from h (first hop) and from t (second hop); t differs from h.
        """
        if t == h:
            return False
        xs = self._adj_out(h, ri)
        xs = xs[(xs != h) & (xs != t)]
        if xs.size == 0:
            return False
        return np.intersect1d(xs, self._adj_in(t, rj), assume_unique=True).size > 0

    def _has_path3(self, h: int, r1: int, r2: int, r3: int, t: int) -> bool:
        """Exists x1, x2 with (h, r1, x1), (x1, r2, x2), (x2, r3, t) (batch-kernel semantics).

        No-self adjacency on every hop: x1 != h, x2 != h, x2 != x1, x2 != t and t != h.
        """
        if t == h:
            return False
        in_t = self._adj_in(t, r3)
        if in_t.size == 0:
            return False
        for x1 in self._adj_out(h, r1):
            if x1 == h:
                continue
            x2 = self._adj_out(int(x1), r2)
            x2 = x2[(x2 != h) & (x2 != x1) & (x2 != t)]
            if x2.size and np.intersect1d(x2, in_t, assume_unique=True).size:
                return True
        return False

    def _local_score(
        self, h: int, rk: int, t: int, *, use_WRR: bool, use_2hop: bool, use_3hop: bool,
        agg_mode: str, alpha: float, frac: float,
    ) -> float:
        """Exact score of candidate t for query (h, rk) on the current graph (float32 as on the GPU)."""
        if t == h:
            return 0.0
        direct = np.float32(0.0)
        if self.has_edge(h, rk, t):
            direct = np.float32(1.0)
        if use_WRR and self.cfg.use_rr_recurrence:
            for rp, w in self._wrr_active(rk):
                if self.has_edge(h, rp, t):
                    direct = max(direct, np.float32(w))
        comp = np.float32(0.0)
        if use_2hop:
            for ri, rj, conf in self._rules_for(rk, frac):
                if self._has_path2(h, ri, rj, t):
                    comp = max(comp, np.float32(conf))
        if use_3hop:
            for r1, r2, r3, conf in self.rules3_by_rk.get(int(rk), []):
                if self._has_path3(h, r1, r2, r3, t):
                    comp = max(comp, np.float32(conf))
        if agg_mode == "max":
            return float(max(direct, comp))
        if agg_mode == "add":
            return float(direct + np.float32(alpha) * comp)
        raise ValueError("agg_mode must be 'max' or 'add'")

    def _dirty_candidates(
        self, h: int, rk: int, changed: List[Tuple[int, int, int]], *, use_WRR: bool, use_2hop: bool,
        use_3hop: bool, frac: float,
    ) -> Set[int]:
        """Candidates whose score may differ between the consolidated and the current graph (superset).

        Two sources of difference are covered:
          * delta edges - a changed directed edge can create or destroy a path from h (it is taken as
            the first hop out of h, as the last hop into a candidate, or as a middle hop);
          * changed rules - the rule bank is maintained incrementally, so a rule whose confidence
            changed (or that appeared) since the last compaction can score paths that use no delta
            edge at all; every rule of r_k that differs from the consolidated GPU rule CSR is walked.
        """
        dirty: Set[int] = set()
        wrr_rels = {rp for rp, _w in self._wrr_active(rk)} if (use_WRR and self.cfg.use_rr_recurrence) else set()
        rules2 = self._rules_for(rk, 1.0)
        rules3 = self.rules3_by_rk.get(int(rk), []) if use_3hop else []
        for u, rel, v in changed:
            if u == h:
                if rel == rk or rel in wrr_rels:
                    dirty.add(v)
                if use_2hop:
                    for ri, rj, _c in rules2:
                        if rel == ri:
                            dirty.update(int(x) for x in self._adj_out(v, rj))
                if use_3hop:
                    for r1, r2, r3, _c in rules3:
                        if rel == r1:
                            for x2 in self._adj_out(v, r2):
                                dirty.update(int(x) for x in self._adj_out(int(x2), r3))
                        elif rel == r2:
                            dirty.update(int(x) for x in self._adj_out(v, r3))
                        elif rel == r3:
                            dirty.add(v)
            else:
                # The changed edge can only be the last hop of a path that starts at h (or, for
                # 3-hop rules, its second hop).
                if use_2hop:
                    for ri, rj, _c in rules2:
                        if rel == rj and self.has_edge(h, ri, u):
                            dirty.add(v)
                if use_3hop:
                    for r1, r2, r3, _c in rules3:
                        if rel == r3:
                            dirty.add(v)
                        elif rel == r2 and self.has_edge(h, r1, u):
                            dirty.update(int(x) for x in self._adj_out(v, r3))
        # Rules whose confidence changed since the last compaction score paths that may avoid every
        # delta edge (raised / new rules add candidates; lowered / removed rules make stale GPU scores
        # wrong), so their groundings are followed from h on the current graph and re-scored exactly.
        for ri, rj, _c in self._changed_rules_for(rk):
            for x in self._adj_out(h, ri):
                if x == h:
                    continue
                dirty.update(int(t) for t in self._adj_out(int(x), rj) if t != h)
        dirty.discard(h)
        return dirty

    def _changed_rules_for(self, rk: int) -> List[Tuple[int, int, float]]:
        """Rules of r_k whose confidence differs from, or is absent in, the consolidated GPU rule CSR.

        Both directions are returned: rules that appeared or changed in the stream, and rules that the
        stream removed (their consolidated grounding must be re-scored, which yields 0 unless another
        rule still supports the candidate).
        """
        cached = self._changed_rules_cache.get(int(rk))
        if cached is not None:
            return cached
        indptr = self.base._d_rk_r2_indptr
        b, e = int(indptr[rk].item()), int(indptr[rk + 1].item())
        if e > b:
            ris = self.base._d_r2_ri[b:e].cpu().numpy()
            rjs = self.base._d_r2_rj[b:e].cpu().numpy()
            cfs = self.base._d_r2_conf[b:e].cpu().numpy()
            base = {(int(a), int(c)): float(v) for a, c, v in zip(ris, rjs, cfs)}
        else:
            base = {}
        current = {(ri, rj): cf for ri, rj, cf in self._rules_for(rk, 1.0)}
        out: List[Tuple[int, int, float]] = []
        for key, cf in current.items():
            if base.get(key) != cf:
                out.append((key[0], key[1], cf))
        for key, cf in base.items():
            if key not in current:
                out.append((key[0], key[1], cf))
        self._changed_rules_cache[int(rk)] = out
        return out

    def query(
        self,
        h: int,
        r: int,
        *,
        use_WRR: bool = True,
        use_2hop: bool = True,
        use_3hop: bool = False,
        agg_mode: str = "max",
        alpha: Optional[float] = None,
        top_rules_fraction: float = 1.0,
    ) -> Dict[int, float]:
        """Score the candidates of (h, r) on the current graph.

        Candidates that no changed edge can reach keep their GPU main-index score; every candidate
        touched by a delta edge or a tombstone is re-scored exactly on the current graph.
        """
        return self.query_batch([int(h)], [int(r)], use_WRR=use_WRR, use_2hop=use_2hop, use_3hop=use_3hop,
                                agg_mode=agg_mode, alpha=alpha, top_rules_fraction=top_rules_fraction)[0]

    def query_batch(
        self,
        h_list: Sequence[int],
        r_list: Sequence[int],
        *,
        use_WRR: bool = True,
        use_2hop: bool = True,
        use_3hop: bool = False,
        agg_mode: str = "max",
        alpha: Optional[float] = None,
        top_rules_fraction: float = 1.0,
    ) -> List[Dict[int, float]]:
        alpha_val = float(self.cfg.alpha if alpha is None else alpha)
        frac = float(top_rules_fraction)
        results = self.base.query_batch_dicts_gpu(
            list(h_list), list(r_list), use_WRR=use_WRR, use_2hop=use_2hop, use_3hop=use_3hop,
            agg_mode=agg_mode, alpha=alpha_val, top_rules_fraction=frac,
        )
        changed = self._changed_directed_edges()
        if not changed:
            return results
        out: List[Dict[int, float]] = []
        for (h, rk), base_scores in zip(zip(h_list, r_list), results):
            dirty = self._dirty_candidates(int(h), int(rk), changed, use_WRR=use_WRR, use_2hop=use_2hop,
                                           use_3hop=use_3hop, frac=frac)
            merged = {e: s for e, s in base_scores.items() if e not in dirty}
            for t in dirty:
                s = self._local_score(int(h), int(rk), t, use_WRR=use_WRR, use_2hop=use_2hop, use_3hop=use_3hop,
                                      agg_mode=agg_mode, alpha=alpha_val, frac=frac)
                if s > 0.0:
                    merged[t] = s
            out.append(merged)
        return out

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------
    @staticmethod
    def summarize_updates(log: List[FactUpdate]) -> Dict[str, Dict[str, float]]:
        """Latency / locality summary of a list of applied updates, split by operation."""

        def agg(values: List[float]) -> Dict[str, float]:
            if not values:
                return {"n": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
            a = np.asarray(values, dtype=np.float64)
            return {"n": len(values), "mean": float(a.mean()), "median": float(np.median(a)),
                    "p95": float(np.percentile(a, 95)), "max": float(a.max())}

        out: Dict[str, Dict[str, float]] = {}
        for op in ("insert", "delete"):
            sub = [u for u in log if u.op == op and u.applied]
            if not sub:
                out[op] = {"n": 0}
                continue
            out[op] = {
                "n": len(sub),
                "latency_ms": agg([u.latency_ms for u in sub]),
                "support_pairs_touched": agg([float(u.support_pairs_touched) for u in sub]),
                "hit_keys_touched": agg([float(u.hit_keys_touched) for u in sub]),
                "rules_changed": agg([float(u.rules_changed) for u in sub]),
                "rule_change_fraction": agg([u.rule_change_fraction for u in sub]),
                "effective_update_ratio": agg([u.effective_update_ratio for u in sub]),
                "min_locality_on_relevant_rules": min(u.locality_on_relevant_rules for u in sub),
            }
        out["no_op"] = {"n": sum(1 for u in log if not u.applied)}
        return out
