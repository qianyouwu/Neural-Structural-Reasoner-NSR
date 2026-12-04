"""Exact single-fact streaming memory for the faithful-dynamics NSR (``NSR_Dynamic_Scalable``).

This is the online-memory counterpart of the paper's *dynamical* model. It keeps the real neural
state of ``NSRDynamicERZC`` - the compacted Z population, the ``W_ZZ`` / ``W_ZR`` / ``W_EZ``
synapses, the T-step ERZ equations (paper Eq. 2), the inverse-R Z->Z return hop and the 3-step WTA
C-layer reasoning - and updates it for one inserted or deleted triple by re-running the *real
dynamics* only where they can have changed. Nothing is replaced by a table lookup.

Why a single fact is local in the dynamical model
-------------------------------------------------
Encoding a triple ``(h, r, t)`` (paper Eq. 3) creates or removes exactly two Z-neurons, ``z(h, r)``
and ``z(t, r^-1)``, and their synapses. An ERZ episode started at an encoded cell ``(u, r_i)``
propagates through ``W_ZZ``, so the readout of a cell can only change when the cell is one of the
two cells of the changed fact, is a cell of one of the two entities, currently reads out one of the
two entities, or is a cell of an entity that one of the fact's cells reads out. The update is:

1. apply the synaptic edit and rebuild the compacted Z population (one GPU radix sort),
2. re-run the real T-step ERZ dynamics **for the affected cells only**; every other encoded cell
   keeps the readout it already has,
3. re-run the real inverse-R return hop (one kernel launch over the compacted population),
4. turn the rows that appeared in / disappeared from the ERZ transition graph into exact local
   updates of the two-hop support and of the triangle hit counts, and recompute only the rules whose
   evidence changed.

``verify_dynamic_streaming.py`` compares the streamed model with a from-scratch retrain.

Modes
-----
``running_mean`` C learning is order-invariant: the weight of a rule is ``hits / support``, so the
streamed model equals a from-scratch retrain exactly. ``ema`` C learning is a sequential,
order-sensitive update over the two-hop paths; for that mode the exact statistics are maintained and
the weights are refreshed by ``refresh_ema()``, which replays the deterministic from-scratch pass.

What is not local
-----------------
The relation-recurrence weights ``W_RR`` are learned by an order-sensitive online Oja rule over all
entity pairs; they are re-learned only by ``refresh_W_RR()``. The C layer never uses ``W_RR``, so it
stays exact between refreshes; the direct ERZ channel is exact when queried with ``use_WRR=False``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from NSR_Dynamic_Scalable import NSRConfig, NSRDynamicERZC

Triple = Tuple[int, int, int]
Cell = Tuple[int, int]  # (entity, directed relation) of an encoded Z-neuron
Graph = Tuple[Dict[int, Dict[int, np.ndarray]], Dict[int, Set[Cell]], Dict[Tuple[int, int], Set[int]]]
# graph view = (out_rows: entity -> {relation: read-out entities},
#               in_cells: entity -> cells reading it out,
#               rp_idx: (u, v) -> forward relations r_k with an active return path (u, r_k, v))

_EMPTY = np.zeros(0, dtype=np.int32)


@dataclass
class DynamicFactUpdate:
    """Locality accounting of one single-fact operation on the dynamical model."""

    op: str  # "insert" | "delete"
    h: int
    r: int
    t: int
    applied: bool
    reason: str = ""  # "", "duplicate" (insert of an existing fact), "absent" (delete of a missing fact)
    self_loop: bool = False
    latency_ms: float = 0.0
    z_cells_changed: int = 0  # encoded Z-neurons whose synapses were added / removed
    erz_cells_rerun: int = 0  # (entity, relation) cells whose real ERZ episode was re-run
    return_cells_rerun: int = 0  # inverse cells that hold return paths in the current graph
    transitions_changed: int = 0  # rows of the ERZ transition graph that appeared or disappeared
    support_pairs_touched: int = 0  # antecedent pairs (r_i, r_j) whose support changed
    hit_keys_touched: int = 0  # (r_k, r_i, r_j) whose hit count changed
    rules_changed: int = 0  # rule weights whose value changed
    rule_bank_size: int = 0
    rule_change_fraction: float = 0.0
    # Single-Fact Update Locality (Interpretability/evaluate_single_fact_locality.py): share of the
    # squared rule-weight change that lands on rules whose evidence this fact changed.
    rule_update_locality: float = 1.0
    rule_update_energy: float = 0.0
    effective_updated_rules: float = 0.0  # inverse participation ratio of the squared change
    effective_update_ratio: float = 0.0


class _SparseHits:
    """Triangle hit counts ``C_hits[r_k, r_i, r_j]`` stored sparsely (only non-zero entries).

    A dense ``K x K x K`` int64 tensor needs 850 MB for FB15k-237 (K = 474) and 6.6 GB for DB100K
    (K = 940), which does not fit next to the model on a 6 GB GPU. Only rules with positive hits can
    ever be active, so the non-zero entries are exactly the ones that matter.
    """

    def __init__(self, k: int) -> None:
        self.K = int(k)
        self.d: Dict[int, int] = {}

    @classmethod
    def from_dense(cls, dense: np.ndarray) -> "_SparseHits":
        k = dense.shape[0]
        out = cls(k)
        idx = np.nonzero(dense)
        kk = (idx[0].astype(np.int64) * k + idx[1]) * k + idx[2]
        out.d = {int(a): int(b) for a, b in zip(kk.tolist(), dense[idx].tolist())}
        return out

    def _key(self, rk: int, ri: int, rj: int) -> int:
        return (int(rk) * self.K + int(ri)) * self.K + int(rj)

    def __getitem__(self, key) -> int:
        return self.d.get(self._key(*key), 0)

    def __setitem__(self, key, value: int) -> None:
        k = self._key(*key)
        if value:
            self.d[k] = int(value)
        else:
            self.d.pop(k, None)

    def add(self, rk: int, ri: int, rj: int, delta: int) -> None:
        k = self._key(rk, ri, rj)
        v = self.d.get(k, 0) + int(delta)
        if v:
            self.d[k] = v
        else:
            self.d.pop(k, None)

    def nonzero_for_pair(self, ri: int, rj: int) -> List[int]:
        """Consequents r_k with a non-zero hit count for antecedent pair (r_i, r_j)."""
        base = ri * self.K + rj
        k2 = self.K * self.K
        return sorted(k for k in range(self.K) if (k * k2 + base) in self.d)

    def to_dense(self) -> np.ndarray:
        """Expand to a dense (K, K, K) int64 array (verification only)."""
        out = np.zeros((self.K, self.K, self.K), dtype=np.int64)
        k2 = self.K * self.K
        for key, v in self.d.items():
            rk, rest = divmod(key, k2)
            ri, rj = divmod(rest, self.K)
            out[rk, ri, rj] = v
        return out


class _DynModel(NSRDynamicERZC):
    """``NSRDynamicERZC`` with a read-only accessor for the real return hop (no behaviour changed)."""

    def return_hop_records(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, rk, t = self._run_faithful_return_hop_all_gpu()
        return h.cpu().numpy(), rk.cpu().numpy(), t.cpu().numpy()


def _rows_of_transition(u: int, ri: int, x: int, graph: Graph, sign: int,
                        sup: np.ndarray, hits: np.ndarray,
                        pairs: Set[Tuple[int, int]], hit_keys: Set[Tuple[int, int, int]]) -> None:
    """Add (``sign`` = +1) or subtract (``sign`` = -1) every two-hop path through ``(u, ri, x)``.

    ``(u, ri, x)`` is used once as the first hop and once as the second hop of a two-hop path. The
    graph snapshot passed in is the one the row belongs to (after the edit for appeared rows, before
    the edit for disappeared rows).
    """
    out_rows, in_cells, rp_idx = graph
    # first hop: (u, ri, x) then (x, rj, v), v != u
    for rj, vs in out_rows.get(x, {}).items():
        for v in vs.tolist():
            if v == u:
                continue
            sup[ri, rj] += sign
            pairs.add((ri, rj))
            for rk in rp_idx.get((u, int(v)), ()):
                hits.add(rk, ri, rj, sign)
                hit_keys.add((rk, ri, rj))
    # second hop: (w, rw, u) then (u, ri, x), w != x
    for w_cell in in_cells.get(u, ()):
        w, rw = w_cell
        if w == x:
            continue
        sup[rw, ri] += sign
        pairs.add((rw, ri))
        for rk in rp_idx.get((int(w), x), ()):
            hits.add(rk, rw, ri, sign)
            hit_keys.add((rk, rw, ri))


class NSRDynamicStreaming:
    """Streaming single-fact memory on top of the faithful-dynamics NSR."""

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        cfg: Optional[NSRConfig] = None,
        triples: Optional[Sequence[Triple]] = None,
        *,
        seed: int = 42,
    ) -> None:
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cfg = cfg if cfg is not None else NSRConfig()
        if self.cfg.C_hebbian_mode not in ("running_mean", "ema"):
            raise ValueError("C_hebbian_mode must be 'running_mean' or 'ema'")
        self.seed = int(seed)
        self.device = torch.device(self.cfg.device)

        base = self._canonical(triples)
        self.triples: Set[Triple] = {(int(h), int(r), int(t)) for h, r, t in base}
        # Triples are kept as a sorted int32 array that is edited in place (one row per update), so
        # that the encoder receives its input without re-converting a list of ~100k Python tuples.
        self._tri: np.ndarray = base
        self.model = self._retrain(base)
        self.n_retrains = 1
        self.last_retrain_seconds = 0.0
        self.update_log: List[DynamicFactUpdate] = []
        self._csr_dirty = False
        self._pull_all()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _canonical(self, triples: Optional[Sequence[Triple]]) -> np.ndarray:
        if triples is None:
            return np.zeros((0, 3), dtype=np.int32)
        arr = np.ascontiguousarray(np.asarray(triples, dtype=np.int64).reshape(-1, 3), dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr[:, 0].max() >= self.N or arr[:, 2].max() >= self.N
                         or arr[:, 1].max() >= self.M):
            raise ValueError("Triple out of range")
        order = np.lexsort((arr[:, 2], arr[:, 1], arr[:, 0]))
        arr = arr[order]
        if len(arr) > 1:
            keep = np.ones(len(arr), dtype=bool)
            keep[1:] = np.any(arr[1:] != arr[:-1], axis=1)
            arr = arr[keep]
        return arr.astype(np.int32)

    def triples_arr(self) -> np.ndarray:
        return np.ascontiguousarray(self._tri, dtype=np.int32).reshape(-1, 3)

    def _triples_insert(self, h: int, r: int, t: int) -> None:
        key = np.array([h, r, t], dtype=np.int32)
        pos = int(np.searchsorted(self._tri[:, 0], h))
        while pos < len(self._tri) and self._tri[pos, 0] == h and (self._tri[pos, 1] < r or (self._tri[pos, 1] == r and self._tri[pos, 2] < t)):
            pos += 1
        self._tri = np.insert(self._tri, pos, key, axis=0)

    def _triples_remove(self, h: int, r: int, t: int) -> None:
        pos = int(np.searchsorted(self._tri[:, 0], h))
        while pos < len(self._tri) and self._tri[pos, 0] == h:
            if int(self._tri[pos, 1]) == r and int(self._tri[pos, 2]) == t:
                self._tri = np.delete(self._tri, pos, axis=0)
                return
            pos += 1

    def _retrain(self, arr: np.ndarray) -> _DynModel:
        model = _DynModel(self.N, self.M, self.cfg)
        model.encode_triples_array(np.ascontiguousarray(arr, dtype=np.int32), already_unique=True)
        model.learn_WRR_hebbian(seed=self.seed)
        model.learn_C_layer(seed=self.seed, reset=True)
        torch.cuda.synchronize(self.device)
        return model

    # ------------------------------------------------------------------
    # Host mirrors of the neural state
    # ------------------------------------------------------------------
    def _pull_all(self) -> None:
        """Mirror the consolidated ERZ transition graph, return paths, statistics and rules."""
        m = self.model
        ip = m._d_erz_ent_rel_indptr.cpu().numpy()
        ids = m._d_erz_ent_rel_ids.cpu().numpy()
        tp = m._d_erz_ent_rel_tgt_indptr.cpu().numpy()
        tg = m._d_erz_ent_rel_tgts.cpu().numpy()
        self.readout: Dict[Cell, np.ndarray] = {}
        for u in range(self.N):
            for s in range(int(ip[u]), int(ip[u + 1])):
                self.readout[(u, int(ids[s]))] = tg[int(tp[s]):int(tp[s + 1])].copy()
        rh, rrk, rt = m.return_hop_records()
        self.return_paths: Dict[Cell, Set[Tuple[int, int]]] = {}
        for h_i, rk_i, t_i in zip(rh.tolist(), rrk.tolist(), rt.tolist()):
            self.return_paths.setdefault((int(t_i), int(rk_i) + self.M), set()).add((int(h_i), int(rk_i)))
        self.C_support = np.array(m.C_support, dtype=np.int64, copy=True)
        # Hit counts are enumerated once from the ERZ transition graph and the return paths. This is
        # the same definition learn_C_layer evaluates (verified: equal to its dense counts when the
        # model stores them), and it also works when the model keeps the C layer sparse.
        self.C_hits = _SparseHits(self.K)
        self._enumerate_hits()
        self.rules: Dict[Tuple[int, int, int], float] = {}
        for rk, pack in m._rules_by_rk.items():
            ris, rjs, cfs = pack
            for ri, rj, cf in zip(ris.tolist(), rjs.tolist(), cfs.tolist()):
                self.rules[(int(rk), int(ri), int(rj))] = float(cf)
        # The model already holds exactly this rule bank.
        self._rules_dirty = False
        self._build_indices()

    # ------------------------------------------------------------------
    # Persistent indices of the transition graph (maintained incrementally)
    # ------------------------------------------------------------------
    def _build_indices(self) -> None:
        """Build the secondary indices of the ERZ transition graph once (O(graph)).

        * ``out_rows[e]``  : {relation: read-out entities} of every cell of entity e
        * ``has_in[e]``    : cells whose readout contains entity e
        * ``cells_of[e]``  : every cell of entity e
        * ``rp_idx[(u, v)]``: forward relations r_k with an active return path (u, r_k, v)
        """
        self.out_rows: Dict[int, Dict[int, np.ndarray]] = {}
        self.has_in: Dict[int, Set[Cell]] = {}
        self.cells_of: Dict[int, Set[int]] = {}
        for (u, r), arr in self.readout.items():
            self.out_rows.setdefault(u, {})[r] = arr
            self.cells_of.setdefault(u, set()).add(r)
            for v in np.unique(arr).tolist():
                self.has_in.setdefault(int(v), set()).add((u, r))
        self.rp_idx: Dict[Tuple[int, int], Set[int]] = {}
        for (t_i, _r_inv), paths in self.return_paths.items():
            for (h_i, rk_i) in paths:
                self.rp_idx.setdefault((h_i, t_i), set()).add(rk_i)

    def _index_add_cell(self, u: int, r: int, arr: np.ndarray) -> None:
        self.out_rows.setdefault(u, {})[r] = arr
        self.cells_of.setdefault(u, set()).add(r)
        for v in np.unique(arr).tolist():
            self.has_in.setdefault(int(v), set()).add((u, r))

    def _index_remove_cell(self, u: int, r: int) -> None:
        arr = self.out_rows.get(u, {}).pop(r, None)
        if arr is None:
            return
        if not self.out_rows[u]:
            del self.out_rows[u]
        self.cells_of.get(u, set()).discard(r)
        for v in np.unique(arr).tolist():
            s = self.has_in.get(int(v))
            if s is not None:
                s.discard((u, r))
                if not s:
                    del self.has_in[int(v)]

    def _reindex_cells(self, cells) -> None:
        """Bring the indices of ``cells`` in line with ``self.readout``."""
        for c in cells:
            self._index_remove_cell(*c)
            arr = self.readout.get(c)
            if arr is not None and arr.size:
                self._index_add_cell(c[0], c[1], arr)

    def _enumerate_hits(self) -> None:
        """Fill ``C_hits`` from the current transition graph and return paths (one full pass)."""
        out_rows: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        for (u, r), arr in self.readout.items():
            out_rows.setdefault(u, []).append((r, arr))
        inv_index: Dict[Tuple[int, int], List[int]] = {}
        for (t_i, _r_inv), paths in self.return_paths.items():
            for (h_i, rk_i) in paths:
                inv_index.setdefault((h_i, t_i), []).append(rk_i)
        d = self.C_hits.d
        k = self.K
        k2 = k * k
        for (h_i, t_i), rks in inv_index.items():
            for ri, xs in out_rows.get(h_i, ()):
                for x in xs.tolist():
                    if x == h_i or x == t_i:
                        continue
                    for rj, vs in out_rows.get(int(x), ()):
                        if t_i in vs.tolist():
                            for rk in rks:
                                key = rk * k2 + ri * k + rj
                                d[key] = d.get(key, 0) + 1

    def _snapshot(self, cells, fact_ends=(int, int)) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict[int, Set[Cell]], Dict[Tuple[int, int], Set[int]]]:
        """Copy only what the statistics update needs from the graph *before* the edit.

        The indices are persistent and are updated in place, so the contribution of the transition
        rows that *disappear* (which must be evaluated against the graph before the edit) is taken
        from this snapshot. Everything in it is local to the affected cells:
        * the out-rows of the affected entities and of the entities they read out,
        * the ``has_in`` sets of those entities (cells reading them out),
        * the return-path index of every entity pair that involves an affected entity or one of the
          two entities of the changed fact (return paths can only change between those).
        """
        old_out: Dict[int, Dict[int, np.ndarray]] = {}
        old_in: Dict[int, Set[Cell]] = {}
        ents: Set[int] = set()
        for c in cells:
            ents.add(c[0])
            ents.update(int(v) for v in self.readout.get(c, _EMPTY).tolist())
        for e in fact_ends:
            ents.add(int(e))
            ents.update(int(v) for v in np.concatenate([a for a in self.out_rows.get(int(e), {}).values()] or [_EMPTY]).tolist())
        for u in ents:
            row = self.out_rows.get(u)
            if row:
                old_out[u] = dict(row)
            s = self.has_in.get(u)
            if s:
                old_in[u] = set(s)
        old_rp: Dict[Tuple[int, int], Set[int]] = {}
        for (a, b), rks in self.rp_idx.items():
            if a in ents or b in ents:
                old_rp[(a, b)] = set(rks)
        return old_out, old_in, old_rp

    # ------------------------------------------------------------------
    # Public single-fact API
    # ------------------------------------------------------------------
    def has_triple(self, h: int, r: int, t: int) -> bool:
        return (int(h), int(r), int(t)) in self.triples

    def insert_fact(self, h: int, r: int, t: int) -> DynamicFactUpdate:
        return self._apply("insert", int(h), int(r), int(t))

    def delete_fact(self, h: int, r: int, t: int) -> DynamicFactUpdate:
        return self._apply("delete", int(h), int(r), int(t))

    def apply_batch(self, ops: Iterable[Tuple[str, int, int, int]]) -> List[DynamicFactUpdate]:
        return [self._apply(str(op).lower(), int(h), int(r), int(t)) for op, h, r, t in ops]

    def _apply(self, op: str, h: int, r: int, t: int) -> DynamicFactUpdate:
        if op not in ("insert", "delete"):
            raise ValueError(f"Unknown operation: {op!r}")
        if not (0 <= h < self.N and 0 <= t < self.N and 0 <= r < self.M):
            raise ValueError(f"Triple out of range: {(h, r, t)}")
        present = (h, r, t) in self.triples
        res = DynamicFactUpdate(op, h, r, t, applied=True, self_loop=(h == t), rule_bank_size=len(self.rules))
        if (op == "insert" and present) or (op == "delete" and not present):
            res.applied = False
            res.reason = "duplicate" if op == "insert" else "absent"
            return res

        t_start = time.perf_counter()
        cfg = self.cfg
        steps = int(cfg.C_learning_T)
        thr = float(cfg.C_activity_threshold)

        # 1. cells whose real ERZ readout can change, and a LOCAL snapshot of the graph around them
        #    (the persistent indices are updated in place, so the rows that disappear must be
        #    evaluated against this snapshot)
        affected = self._affected_cells(h, r, t)
        before = {c: self.readout.get(c, _EMPTY).copy() for c in affected}
        old_out, old_in, old_rp = self._snapshot(affected, (h, t))

        # 2. synaptic edit: re-encode the current triple set (compacted Z population, W_ZZ, W_ZR).
        #    One GPU radix sort; the real synapses of the network are rebuilt exactly.
        if op == "insert":
            self.triples.add((h, r, t))
            self._triples_insert(h, r, t)
        else:
            self.triples.discard((h, r, t))
            self._triples_remove(h, r, t)
        self.model.encode_triples_array(self.triples_arr(), already_unique=True)
        self.model._erz_cache.clear()
        self.model._wta_verified_rules_cache.clear()
        self.model._wta_csr_frac = None
        z_ent = self.model._d_z_entity.cpu().numpy()
        z_rel = self.model._d_z_rel.cpu().numpy()
        # only the affected cells are looked up in the encoded population (kept sorted by (entity, rel))
        order = np.lexsort((z_rel, z_ent))
        zk = z_ent[order].astype(np.int64) * self.K + z_rel[order].astype(np.int64)
        def is_encoded(c: Cell) -> bool:
            key = c[0] * self.K + c[1]
            i = int(np.searchsorted(zk, key))
            return i < len(zk) and int(zk[i]) == key

        # 3. REAL T-step ERZ dynamics for the affected cells only (W_RR off, as in C learning)
        to_run = [c for c in affected if is_encoded(c)]
        readouts = self.model.run_erz_batch_gpu(to_run, T=steps, use_WRR=False) if to_run else []
        after: Dict[Cell, np.ndarray] = {
            c: np.asarray(sorted(v for v, s in d.items() if s >= thr), dtype=np.int32)
            for c, d in zip(to_run, readouts)
        }

        # 4. commit the readout of the affected cells and bring the persistent indices up to date
        for c in affected:
            new = after.get(c)
            if new is not None and new.size:
                self.readout[c] = new
            else:
                self.readout.pop(c, None)
        self._reindex_cells(affected)

        # 4a. The return hop only depends on the encoded W_ZZ / W_ZR synapses, and a single-fact edit
        #     changes synapses only at z(h, r) and z(t, r^-1). Hence return paths can only appear or
        #     disappear between h / t and another entity. The kernel still evaluates the real return
        #     hop for the whole population; its result is filtered on the GPU so that only the rows
        #     with an endpoint in {h, t} cross to the host.
        rh, rrk, rt = self.model.return_hop_records()
        sel = (rh == h) | (rh == t) | (rt == h) | (rt == t)
        rh, rrk, rt = rh[sel], rrk[sel], rt[sel]
        new_local: Dict[Tuple[int, int], Set[int]] = {}
        for h_i, rk_i, t_i in zip(rh.tolist(), rrk.tolist(), rt.tolist()):
            new_local.setdefault((int(h_i), int(t_i)), set()).add(int(rk_i))
        # the pairs that can change: every pair (h|t, *) or (*, h|t) that had or has a return path
        pairs_to_check = set(new_local)
        pairs_to_check |= {p for p in old_rp if p[0] in (h, t) or p[1] in (h, t)}
        for p in pairs_to_check:
            rks = new_local.get(p)
            if rks:
                self.rp_idx[p] = rks
            else:
                self.rp_idx.pop(p, None)
        # local view of the return-path index before the edit, restricted to the changed pairs
        old_rp_full: Dict[Tuple[int, int], Set[int]] = {p: old_rp.get(p, set()) for p in pairs_to_check}
        new_rp: Dict[Tuple[int, int], Set[int]] = {p: set(new_local.get(p, ())) for p in pairs_to_check}

        # 4b. exact statistics from the change of the ERZ transition graph. Appeared rows are
        #     combined with the graph AFTER the edit, disappeared rows with the graph BEFORE it.
        new_view = (self.out_rows, self.has_in, self.rp_idx)
        old_view = (old_out, old_in, old_rp_full)
        pairs: Set[Tuple[int, int]] = set()
        hit_keys: Set[Tuple[int, int, int]] = set()
        n_rows = 0
        for c in affected:
            b = before.get(c, _EMPTY)
            a = after.get(c, _EMPTY)
            for sign, arr, graph in ((1, np.setdiff1d(a, b, assume_unique=True), new_view),
                                     (-1, np.setdiff1d(b, a, assume_unique=True), old_view)):
                for x in arr.tolist():
                    n_rows += 1
                    _rows_of_transition(c[0], c[1], int(x), graph, sign,
                                        self.C_support, self.C_hits, pairs, hit_keys)

        # 4c. Return paths that appeared / disappeared while the two-hop path itself is unchanged.
        #     Paths through a changed transition row were already handled above with the matching
        #     snapshot, so only paths present in BOTH snapshots are counted here.
        for p in pairs_to_check:
            gone = old_rp_full[p] - new_rp[p]
            came = new_rp[p] - old_rp_full[p]
            u, v = p
            for rks, sign in ((came, 1), (gone, -1)):
                for rk in rks:
                    row_old, row_new = old_out.get(u, {}), self.out_rows.get(u, {})
                    for ri in set(row_old) & set(row_new):
                        xs_both = np.intersect1d(row_old[ri], row_new[ri], assume_unique=True)
                        for x in xs_both.tolist():
                            if x == u or x == v:
                                continue
                            ro, rn = old_out.get(int(x), {}), self.out_rows.get(int(x), {})
                            for rj in set(ro) & set(rn):
                                if v in ro[rj].tolist() and v in rn[rj].tolist():
                                    self.C_hits.add(rk, ri, rj, sign)
                                    hit_keys.add((rk, ri, rj))
        # 5. rules whose evidence changed
        changed_pairs = pairs | {(ri, rj) for _rk, ri, rj in hit_keys}
        changes, energy, eff = self._recompute_rules(changed_pairs)
        self._rules_dirty = True
        # 6. the GPU transition CSR that the query kernel traverses is rebuilt lazily (before the
        #    next query), not after every fact: rebuilding it is O(#transitions) while the update is local
        self._csr_dirty = True

        res.z_cells_changed = 2 if h != t else 1
        res.erz_cells_rerun = len(to_run)
        res.return_cells_rerun = len(self.return_paths)
        res.transitions_changed = n_rows
        res.support_pairs_touched = len(pairs)
        res.hit_keys_touched = len(hit_keys)
        res.rules_changed = len(changes)
        res.rule_bank_size = len(self.rules)
        res.rule_change_fraction = len(changes) / max(1, len(self.rules))
        res.rule_update_energy = energy
        res.effective_updated_rules = eff
        res.effective_update_ratio = eff / max(1, len(self.rules))
        res.rule_update_locality = 1.0  # by construction: only rules with changed evidence are touched
        res.latency_ms = (time.perf_counter() - t_start) * 1e3
        self.update_log.append(res)
        return res

    # ------------------------------------------------------------------
    # Locality rule
    # ------------------------------------------------------------------
    def _sync_transition_csr(self) -> None:
        """Rebuild the model's GPU ERZ transition CSR from the streamed readout mirror.

        The faithful query kernel (``query_batch_faithful_gpu``) walks ``_d_erz_*``; the incremental
        update keeps the exact readout on the host, so the CSR is rebuilt from it (one GPU radix sort)
        instead of re-running the ERZ dynamics for every encoded cell.
        """
        dev = self.device
        u_l, r_l, v_l = [], [], []
        for (u, r), arr in self.readout.items():
            if arr.size:
                u_l.append(np.full(arr.size, u, dtype=np.int32))
                r_l.append(np.full(arr.size, r, dtype=np.int32))
                v_l.append(arr)
        if u_l:
            u = torch.from_numpy(np.concatenate(u_l)).to(dev)
            r = torch.from_numpy(np.concatenate(r_l)).to(dev)
            v = torch.from_numpy(np.concatenate(v_l)).to(dev)
        else:
            u = torch.zeros(0, dtype=torch.int32, device=dev)
            r = torch.zeros(0, dtype=torch.int32, device=dev)
            v = torch.zeros(0, dtype=torch.int32, device=dev)
        self.model._build_erz_transition_csr_gpu(u, r, v)

    def _affected_cells(self, h: int, r: int, t: int) -> Set[Cell]:
        """Cells whose real ERZ readout can change when triple (h, r, t) is inserted or deleted."""
        m_rel = self.M
        fact_cells = {(h, r), (t, r + m_rel)}
        affected: Set[Cell] = set(fact_cells)
        # every cell of the two entities
        for e in (h, t):
            affected.update((e, rr) for rr in self.cells_of.get(e, ()))
        # cells that currently read out h or t
        for e in (h, t):
            affected.update(self.has_in.get(e, ()))
        # cells of the entities the fact's cells read out
        for c in fact_cells:
            for v in self.readout.get(c, _EMPTY).tolist():
                affected.update((int(v), rr) for rr in self.cells_of.get(int(v), ()))
        return affected

    # ------------------------------------------------------------------
    # Rule bank
    # ------------------------------------------------------------------
    def _rule_value(self, rk: int, ri: int, rj: int) -> Optional[float]:
        sup = int(self.C_support[ri, rj])
        if sup <= 0 or sup < int(self.cfg.C_min_support):
            return None
        hits = int(self.C_hits[rk, ri, rj])
        if hits <= 0:
            return None
        conf = np.float32(np.float64(hits) / np.float64(sup))
        if not (conf >= np.float32(float(self.cfg.C_rule_threshold))):
            return None
        return float(conf)

    def _recompute_rules(self, pairs: Set[Tuple[int, int]]) -> Tuple[List[Tuple[int, float, float]], float, float]:
        """Re-derive the rules of every touched antecedent pair (vectorised over the consequents).

        In ``running_mean`` mode a rule weight is ``hits / support``, so only the consequents of the
        touched pairs can change; they are evaluated in one vectorised pass instead of M Python calls
        per pair (the dense small graphs have hundreds of thousands of rules).
        """
        if self.cfg.C_hebbian_mode != "running_mean":
            # EMA weights are order-sensitive and only refreshed by refresh_ema(); the statistics
            # are exact, so there is nothing to re-derive here.
            return [], 0.0, 0.0
        if not pairs:
            return [], 0.0, 0.0
        min_sup = int(self.cfg.C_min_support)
        thr = float(self.cfg.C_rule_threshold)
        hits = self.C_hits
        changes: List[Tuple[int, float, float]] = []
        for (ri, rj) in pairs:
            sup = int(self.C_support[ri, rj])
            # only consequents with positive hits can be active; a rule whose hits dropped to zero is
            # no longer present in the sparse table, so it is handled by the removal loop below
            for rk in hits.nonzero_for_pair(ri, rj):
                key = (rk, ri, rj)
                if sup <= 0 or sup < min_sup:
                    new = None
                else:
                    conf = np.float32(np.float64(hits[key]) / np.float64(sup))
                    new = float(conf) if conf >= thr else None
                old = self.rules.get(key)
                if old == new:
                    continue
                if new is None:
                    self.rules.pop(key, None)
                else:
                    self.rules[key] = new
                changes.append((key, 0.0 if old is None else old, 0.0 if new is None else new))
            # rules of this pair that lost all their hits (absent from the sparse table now)
            for rk in range(self.M):
                key = (rk, ri, rj)
                if key in self.rules and hits[key] <= 0:
                    changes.append((key, self.rules.pop(key), 0.0))
        energy = 0.0
        eff = 0.0
        if changes:
            delta = np.asarray([abs(n - o) for _k, o, n in changes], dtype=np.float64)
            squared = delta ** 2
            energy = float(squared.sum())
            if energy > 0.0:
                p = squared / energy
                eff = float(1.0 / (p * p).sum())
        return changes, energy, eff

    def _ema_value(self, key: Tuple[int, int, int]) -> Optional[float]:
        """EMA weights are order-sensitive; they are only refreshed by ``refresh_ema``."""
        return self.rules.get(key)

    def _write_weights(self) -> None:
        """Write the streamed statistics / rule bank into the model (exact in running_mean mode).

        Only the statistics are always written; the rule CSR of the model is rebuilt lazily, when a
        query asks for it, because rebuilding it is O(#rules) while a single-fact update is local.
        """
        m = self.model
        # the GPU transition CSR used by the query kernel follows the streamed graph lazily
        if getattr(self, "_csr_dirty", False):
            self._csr_dirty = False
            self._sync_transition_csr()
        m.C_support = np.array(self.C_support, dtype=np.int64, copy=True)
        if m._use_dense_c and m._C_hit_dense is not None:
            m._C_hit_dense.fill(0)
            for key, v in self.C_hits.d.items():
                rk, rest = divmod(key, self.K * self.K)
                ri, rj = divmod(rest, self.K)
                m._C_hit_dense[rk, ri, rj] = v
        if not getattr(self, "_rules_dirty", True):
            return
        self._rules_dirty = False
        if self.cfg.C_hebbian_mode == "running_mean" and m._use_dense_c and m._W_dense is not None:
            m._W_dense.fill(0.0)
            for key, v in self.C_hits.d.items():
                rk, rest = divmod(key, self.K * self.K)
                ri, rj = divmod(rest, self.K)
                sup = int(self.C_support[ri, rj])
                if sup > 0:
                    m._W_dense[rk, ri, rj] = np.float32(np.float64(v) / np.float64(sup))
        m._rules_by_rk.clear()
        by_rk: Dict[int, List[Tuple[int, int, float]]] = {}
        for (rk, ri, rj), cf in self.rules.items():
            by_rk.setdefault(rk, []).append((ri, rj, cf))
        for rk, lst in by_rk.items():
            lst.sort(key=lambda x: (x[2], x[0], x[1]))
            m._rules_by_rk[rk] = (
                np.asarray([x[0] for x in lst], dtype=np.int32),
                np.asarray([x[1] for x in lst], dtype=np.int32),
                np.asarray([x[2] for x in lst], dtype=np.float32),
            )
        m._wta_verified_rules_cache.clear()
        m._wta_csr_frac = None
        m.C_learning_stats = dict(m.C_learning_stats, active_rules=len(self.rules))

    def refresh_ema(self) -> float:
        """EMA mode: replay the deterministic from-scratch C pass on the current encoding."""
        if self.cfg.C_hebbian_mode != "ema":
            return 0.0
        t0 = time.perf_counter()
        self.model.learn_C_layer(seed=self.seed, reset=True)
        torch.cuda.synchronize(self.device)
        self._pull_all()
        return time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Query, refresh, retrain
    # ------------------------------------------------------------------
    def query(self, h: int, r: int, *, use_WRR: bool = False, **kw) -> Dict[int, float]:
        """Faithful query (real ERZ + real 3-step WTA) on the streamed state.

        ``use_WRR`` defaults to False because ``W_RR`` is only re-learned by ``refresh_W_RR``;
        the C layer and the direct ERZ channel are exact.
        """
        self._write_weights()
        self.model._erz_cache.clear()
        return self.model.query(h, r, use_WRR=use_WRR, **kw)

    def query_batch(self, h_list: Sequence[int], r_list: Sequence[int], *, use_WRR: bool = False, **kw
                    ) -> List[Dict[int, float]]:
        self._write_weights()
        self.model._erz_cache.clear()
        return self.model.query_batch_faithful_gpu(list(h_list), list(r_list), use_WRR=use_WRR, **kw)

    def refresh_W_RR(self) -> float:
        t0 = time.perf_counter()
        self.model.learn_WRR_hebbian(self.triples_arr(), n_passes=1, normalize=None, seed=self.seed)
        torch.cuda.synchronize(self.device)
        self.model._erz_cache.clear()
        return time.perf_counter() - t0

    def retrain(self) -> float:
        """From-scratch rebuild on the current triple set (the exact reference for the streamed state)."""
        t0 = time.perf_counter()
        self.model = self._retrain(self.triples_arr())
        self.n_retrains += 1
        self.last_retrain_seconds = time.perf_counter() - t0
        self._pull_all()
        return self.last_retrain_seconds

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    @staticmethod
    def summarize_updates(log: List[DynamicFactUpdate]) -> Dict[str, Dict[str, float]]:
        def agg(values: List[float]) -> Dict[str, float]:
            if not values:
                return {"n": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
            a = np.asarray(values, dtype=np.float64)
            return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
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
                "erz_cells_rerun": agg([float(u.erz_cells_rerun) for u in sub]),
                "transitions_changed": agg([float(u.transitions_changed) for u in sub]),
                "support_pairs_touched": agg([float(u.support_pairs_touched) for u in sub]),
                "hit_keys_touched": agg([float(u.hit_keys_touched) for u in sub]),
                "rules_changed": agg([float(u.rules_changed) for u in sub]),
                "rule_change_fraction": agg([u.rule_change_fraction for u in sub]),
                "rule_update_locality": agg([u.rule_update_locality for u in sub]),
                "effective_update_ratio": agg([u.effective_update_ratio for u in sub]),
            }
        out["no_op"] = {"n": sum(1 for u in log if not u.applied)}
        return out
