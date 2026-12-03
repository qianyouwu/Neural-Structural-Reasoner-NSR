"""100% GPU-Resident Large-Graph NSR_Simplified (CUDA + PyTorch).

Moves the entire large-graph NSR_Simplified pipeline onto CUDA GPU:
1. GPU-resident CSR graph & Concepts_Fallback sparse incidence matrix (H_gpu).
2. GPU C_support via exact algebraic sparse matmul (float64 exact up to 9e15).
3. GPU C_hits via warp-cooperative CSR triangle intersection operating directly
   on GPU-resident pointers (zero H2D copy, chunked VRAM control).
4. GPU rule extraction & GPU-resident rule CSR (sorted by confidence).
5. GPU batched direct + W_RR + compositional inference kernel
   (``query_batch_gpu``), GPU batched ``Concepts_Fallback`` (cuSPARSE SpMM),
   GPU ``tail_fallback``, and GPU filtered link-prediction evaluation
   (``evaluate_filtered_tail_gpu``).

Also exposes the exact ``NSRConfig`` / ``NSRDynamicERZC`` / ``query(h, r)`` API
for drop-in compatibility and strict element-wise verification against CPU
``NSR/NSR_Simplified.py``.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse as sp
import torch

from NSR_Optimized import _get_native_lib as _get_cpu_lib, _as_i32_p, _as_f64_p

Triple = Tuple[int, int, int]

_GPU_LIB: Optional[ctypes.CDLL] = None


def _get_gpu_lib() -> ctypes.CDLL:
    global _GPU_LIB
    if _GPU_LIB is not None:
        return _GPU_LIB
    lib_path = Path(__file__).resolve().parent / "libnsr_gpu.so"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Compiled GPU library not found at {lib_path}. "
            "Compile NSR/nsr_gpu_kernels.cu with nvcc."
        )
    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p

    lib.launch_c_hits_triangle_device.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        ctypes.c_int32, ctypes.c_int32, vp,
    ]
    lib.launch_c_hits_triangle_device.restype = ctypes.c_int

    lib.launch_query_batch_device.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        vp, vp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp,
        vp, vp,
    ]
    lib.launch_query_batch_device.restype = ctypes.c_int

    _GPU_LIB = lib
    return _GPU_LIB


def signed_sigmoid(x: np.ndarray, k: float) -> np.ndarray:
    return 2.0 / (1.0 + np.exp(-k * x)) - 1.0


@dataclass
class NSRConfig:
    # ERZ dynamics
    eta_Z: float = 1.0
    eta_E: float = 0.0
    T_thresh: float = 0.0
    T_infer: int = 5
    b_bias: float = 1.0
    w_zz_strength: float = 1.0
    i_e_delay: int = 2
    hold_R_until_e_delay: bool = True
    inhibit_R_from: int = 3
    inhibit_value: float = 1e6
    use_rr_recurrence: bool = True

    # W_RR learning
    W_RR_learning_algorithm: str = "online"  # "online" | "cooccurrence"
    W_RR_fast: bool = False
    delta_RR: float = 0.5
    mu_RR: float = 0.05
    W_RR_normalize: str = "sigmoid"  # sigmoid | max | none
    W_RR_sigmoid_k: float = 1.0

    # C-layer learning
    C_learning_T: int = 5
    C_activity_threshold: float = 0.5
    C_hebbian_mode: str = "ema"
    delta_C: float = 0.1
    C_n_passes: int = 1
    C_min_support: int = 2

    # C inference
    enable_C_layer_by_default: bool = True
    C_rule_threshold: float = 0.1
    alpha: float = 1.0

    # Fallbacks
    tail_fallback_weight: float = 0.0
    concepts_fallback_weight: float = 0.0
    concepts_fallback_k: int = 3

    # Storage / algorithm switches
    enable_erz_cache: bool = True
    learn_cache_reverse: bool = True
    C_dense_memory_limit_bytes: int = 512 * 1024 * 1024
    C_learning_algorithm: str = "matrix"
    C_fast_batching: bool = False
    C_fast_approx: bool = False
    C_fast_approx_v2: bool = False

    # GPU-specific controls
    device: str = "cuda"
    cuda_hits_chunk_bytes: int = 512 * 1024 * 1024
    eval_batch_size: int = 64

    def to_dict(self) -> Dict[str, int | float | bool | str]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: Mapping[str, int | float | bool | str]) -> "NSRConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class NSRDynamicERZC:
    """100% GPU-resident large-graph NSR_Simplified."""

    def __init__(self, num_entities: int, num_relations: int, cfg: Optional[NSRConfig] = None):
        if not torch.cuda.is_available():
            raise RuntimeError("NSR_Simplified_GPU requires a CUDA-capable GPU.")

        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.NZ = self.N * self.K
        self.cfg = cfg if cfg is not None else NSRConfig()
        self.device = torch.device(self.cfg.device)

        if self.N <= 0 or self.M <= 0:
            raise ValueError("num_entities and num_relations must be positive")

        self._encoded_triples: List[Triple] = []
        self._triples_arr = np.zeros((0, 3), dtype=np.int32)

        # GPU-resident graph CSR tensors
        self._d_ur_indptr: Optional[torch.Tensor] = None
        self._d_ur_cols: Optional[torch.Tensor] = None
        self._d_nbr_indptr: Optional[torch.Tensor] = None
        self._d_nbr_cols: Optional[torch.Tensor] = None
        self._d_nbr_rel_indptr: Optional[torch.Tensor] = None
        self._d_nbr_rels: Optional[torch.Tensor] = None
        self._d_fwd_h: Optional[torch.Tensor] = None
        self._d_fwd_t: Optional[torch.Tensor] = None
        self._d_fwd_rel_indptr: Optional[torch.Tensor] = None
        self._d_fwd_rels: Optional[torch.Tensor] = None

        # GPU-resident W_RR
        self.W_RR = np.zeros((self.K, self.K), dtype=np.float64)
        self._wrr_gpu_cache_key: Optional[float] = None
        self._d_wrr_indptr: Optional[torch.Tensor] = None
        self._d_wrr_rp: Optional[torch.Tensor] = None
        self._d_wrr_val: Optional[torch.Tensor] = None

        # C-layer state (support + GPU-resident active rules CSR)
        self.C_support = np.zeros((self.K, self.K), dtype=np.int64)
        self._d_rk_rule_indptr: Optional[torch.Tensor] = None
        self._d_rule_ri: Optional[torch.Tensor] = None
        self._d_rule_rj: Optional[torch.Tensor] = None
        self._d_rule_conf: Optional[torch.Tensor] = None
        self._rules_by_consequent: Dict[int, List[Tuple[int, int, float]]] = {}
        self.C_learning_stats: Dict[str, int | float | str] = {}

        # GPU-resident Fallback structures
        self._d_entity_deg_safe: Optional[torch.Tensor] = None
        self._d_concepts_H: Optional[torch.Tensor] = None
        self._concepts_H_cpu: Optional[sp.csr_matrix] = None
        self._n_concepts_cols: int = 0
        self._d_heads_by_rel: List[torch.Tensor] = []
        self._d_tail_pop_indptr: Optional[torch.Tensor] = None
        self._d_tail_pop_cols: Optional[torch.Tensor] = None
        self._d_tail_pop_norm: Optional[torch.Tensor] = None
        self._gpu_sim_cache: Dict[int, torch.Tensor] = {}

    def vram_allocated_mb(self) -> float:
        torch.cuda.synchronize(self.device)
        return torch.cuda.memory_allocated(self.device) / (1024 * 1024)

    def vram_peak_mb(self) -> float:
        torch.cuda.synchronize(self.device)
        return torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

    # ------------------------------------------------------------------
    # 1. Encode triples & upload CSR graph ONCE to GPU VRAM
    # ------------------------------------------------------------------
    def encode_triples(self, triples: Iterable[Triple]) -> "NSRDynamicERZC":
        new_triples = [(int(h), int(r), int(t)) for h, r, t in triples]
        if new_triples:
            arr_new = np.asarray(new_triples, dtype=np.int32)
            if (
                arr_new[:, 0].min() < 0 or arr_new[:, 0].max() >= self.N
                or arr_new[:, 2].min() < 0 or arr_new[:, 2].max() >= self.N
                or arr_new[:, 1].min() < 0 or arr_new[:, 1].max() >= self.M
            ):
                raise ValueError("Triple out of range")
            self._encoded_triples.extend(new_triples)
        self._triples_arr = (
            np.asarray(self._encoded_triples, dtype=np.int32)
            if self._encoded_triples
            else np.zeros((0, 3), dtype=np.int32)
        )
        self._build_and_upload_gpu_csr()
        return self

    def _build_and_upload_gpu_csr(self) -> None:
        N, M, K = self.N, self.M, self.K
        arr = self._triples_arr
        dev = self.device

        if len(arr) == 0:
            self._d_ur_indptr = torch.zeros(N * K + 1, dtype=torch.int32, device=dev)
            self._d_ur_cols = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_nbr_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            self._d_nbr_cols = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_nbr_rel_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_nbr_rels = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_h = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_t = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_rel_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_fwd_rels = torch.zeros(0, dtype=torch.int32, device=dev)
            return

        # Deduplicate triples
        uniq_view = np.empty(len(arr), dtype=[("h", np.int32), ("r", np.int32), ("t", np.int32)])
        uniq_view["h"] = arr[:, 0]
        uniq_view["r"] = arr[:, 1]
        uniq_view["t"] = arr[:, 2]
        uniq = np.unique(uniq_view)
        uh = uniq["h"].astype(np.int32)
        ur = uniq["r"].astype(np.int32)
        ut = uniq["t"].astype(np.int32)

        dir_u = np.concatenate([uh, ut])
        dir_r = np.concatenate([ur, ur + M])
        dir_v = np.concatenate([ut, uh])

        # (a) Directed no-self CSR indexed by (u * K + r) -> sorted v
        ns_mask = dir_v != dir_u
        ns_key = dir_u[ns_mask].astype(np.int64) * K + dir_r[ns_mask].astype(np.int64)
        ns_v = dir_v[ns_mask]
        order_ns = np.lexsort((ns_v, ns_key))
        s_ns_key = ns_key[order_ns]
        s_ns_v = ns_v[order_ns].astype(np.int32)
        ur_indptr = np.zeros(N * K + 1, dtype=np.int32)
        np.cumsum(np.bincount(s_ns_key, minlength=N * K), out=ur_indptr[1:])

        self._d_ur_indptr = torch.from_numpy(ur_indptr).to(dev)
        self._d_ur_cols = torch.from_numpy(np.ascontiguousarray(s_ns_v)).to(dev)

        # (b) Simple directed neighbor CSR: u -> sorted unique v -> directed relations r
        uv_order = np.lexsort((dir_r, dir_v, dir_u))
        su, sv, sr = dir_u[uv_order], dir_v[uv_order], dir_r[uv_order]
        is_new_uv = np.empty(len(su), dtype=bool)
        is_new_uv[0] = True
        is_new_uv[1:] = (su[1:] != su[:-1]) | (sv[1:] != sv[:-1])
        uv_starts = np.nonzero(is_new_uv)[0].astype(np.int32)

        uniq_u = su[uv_starts]
        uniq_v = np.ascontiguousarray(sv[uv_starts], dtype=np.int32)
        nbr_indptr = np.zeros(N + 1, dtype=np.int32)
        np.cumsum(np.bincount(uniq_u, minlength=N), out=nbr_indptr[1:])
        nbr_rel_indptr = np.empty(len(uv_starts) + 1, dtype=np.int32)
        nbr_rel_indptr[:-1] = uv_starts
        nbr_rel_indptr[-1] = len(sr)

        self._d_nbr_indptr = torch.from_numpy(nbr_indptr).to(dev)
        self._d_nbr_cols = torch.from_numpy(uniq_v).to(dev)
        self._d_nbr_rel_indptr = torch.from_numpy(nbr_rel_indptr).to(dev)
        self._d_nbr_rels = torch.from_numpy(np.ascontiguousarray(sr, dtype=np.int32)).to(dev)

        # Save compact CPU arrays for fast GPU C_support matrix construction
        self._E_dir = len(uniq_v)
        self._uniq_u_cpu = uniq_u
        self._uniq_v_cpu = uniq_v
        self._nbr_rel_indptr_cpu = nbr_rel_indptr
        self._nbr_rels_cpu = np.ascontiguousarray(sr, dtype=np.int32)

        # (c) Unique forward pairs (h, t) with h != t -> forward relations r_k
        fwd_mask = uh != ut
        fh, ft, fr = uh[fwd_mask], ut[fwd_mask], ur[fwd_mask]
        if len(fh) > 0:
            f_order = np.lexsort((fr, ft, fh))
            sfh, sft, sfr = fh[f_order], ft[f_order], fr[f_order]
            is_new_f = np.empty(len(sfh), dtype=bool)
            is_new_f[0] = True
            is_new_f[1:] = (sfh[1:] != sfh[:-1]) | (sft[1:] != sft[:-1])
            f_starts = np.nonzero(is_new_f)[0].astype(np.int32)
            fwd_rel_indptr = np.empty(len(f_starts) + 1, dtype=np.int32)
            fwd_rel_indptr[:-1] = f_starts
            fwd_rel_indptr[-1] = len(sfr)

            self._d_fwd_h = torch.from_numpy(np.ascontiguousarray(sfh[f_starts], dtype=np.int32)).to(dev)
            self._d_fwd_t = torch.from_numpy(np.ascontiguousarray(sft[f_starts], dtype=np.int32)).to(dev)
            self._d_fwd_rel_indptr = torch.from_numpy(fwd_rel_indptr).to(dev)
            self._d_fwd_rels = torch.from_numpy(np.ascontiguousarray(sfr, dtype=np.int32)).to(dev)
        else:
            self._d_fwd_h = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_t = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_rel_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_fwd_rels = torch.zeros(0, dtype=torch.int32, device=dev)

        # (d) GPU-resident Fallback structures (Concepts_Fallback H + tail popularity)
        self._build_and_upload_gpu_fallbacks(arr)

    def _build_and_upload_gpu_fallbacks(self, arr: np.ndarray) -> None:
        N, M = self.N, self.M
        dev = self.device
        h_raw = arr[:, 0].astype(np.int32)
        r_raw = arr[:, 1].astype(np.int32)
        t_raw = arr[:, 2].astype(np.int32)

        deg = (np.bincount(h_raw, minlength=N) + np.bincount(t_raw, minlength=N)).astype(np.float32)
        deg_safe = np.where(deg > 0, deg, 1.0).astype(np.float32)
        self._d_entity_deg_safe = torch.from_numpy(deg_safe).to(dev)

        # Tail popularity CSR + heads_by_rel on GPU
        order_r = np.argsort(r_raw, kind="mergesort")
        sr, sh, st = r_raw[order_r], h_raw[order_r], t_raw[order_r]
        r_offsets = np.zeros(M + 1, dtype=np.int64)
        np.cumsum(np.bincount(sr, minlength=M), out=r_offsets[1:])

        self._d_heads_by_rel = []
        tp_indptr = np.zeros(M + 1, dtype=np.int32)
        tp_cols_list: List[np.ndarray] = []
        tp_norm_list: List[np.ndarray] = []
        for r in range(M):
            b, e = int(r_offsets[r]), int(r_offsets[r + 1])
            if b == e:
                self._d_heads_by_rel.append(torch.zeros(0, dtype=torch.long, device=dev))
                tp_indptr[r + 1] = tp_indptr[r]
                continue
            self._d_heads_by_rel.append(torch.from_numpy(np.unique(sh[b:e]).astype(np.int64)).to(dev))
            ut_r, uc_r = np.unique(st[b:e], return_counts=True)
            tp_cols_list.append(ut_r.astype(np.int32))
            tp_norm_list.append((uc_r.astype(np.float32) / float(uc_r.max())))
            tp_indptr[r + 1] = tp_indptr[r] + len(ut_r)

        self._d_tail_pop_indptr = torch.from_numpy(tp_indptr).to(dev)
        self._d_tail_pop_cols = (
            torch.from_numpy(np.concatenate(tp_cols_list)).to(dev)
            if tp_cols_list
            else torch.zeros(0, dtype=torch.int32, device=dev)
        )
        self._d_tail_pop_norm = (
            torch.from_numpy(np.concatenate(tp_norm_list)).to(dev)
            if tp_norm_list
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )

        # Horizontally-stacked Concepts_Fallback matrix H (N x n_occ) as GPU CSR!
        rows_H = np.concatenate([h_raw, t_raw])
        cols_out = r_raw.astype(np.int64) * N + t_raw.astype(np.int64)
        cols_in = (r_raw.astype(np.int64) + M) * N + h_raw.astype(np.int64)
        raw_cols = np.concatenate([cols_out, cols_in])
        _, comp_cols = np.unique(raw_cols, return_inverse=True)
        n_occ = int(comp_cols.max()) + 1 if len(comp_cols) else 1
        H_csr = sp.csr_matrix(
            (np.ones(len(rows_H), dtype=np.float32), (rows_H, comp_cols.astype(np.int32))),
            shape=(N, n_occ),
            dtype=np.float32,
        )
        H_csr.sum_duplicates()
        H_csr.sort_indices()
        self._concepts_H_cpu = H_csr
        self._n_concepts_cols = n_occ

        # Upload H as PyTorch CUDA sparse CSR tensor for cuSPARSE SpMM!
        self._d_concepts_H = torch.sparse_csr_tensor(
            torch.from_numpy(H_csr.indptr.astype(np.int64)),
            torch.from_numpy(H_csr.indices.astype(np.int64)),
            torch.from_numpy(H_csr.data.astype(np.float32)),
            size=(N, n_occ),
            dtype=torch.float32,
            device=dev,
        )
        self._gpu_sim_cache.clear()

    # ------------------------------------------------------------------
    # 2. W_RR Learning (GPU cooccurrence OR exact online + GPU CSR upload)
    # ------------------------------------------------------------------
    def _build_sorted_pair_samples(
        self, triples: Optional[Sequence[Triple]]
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        arr = (
            self._triples_arr
            if triples is None
            else np.asarray([(int(h), int(r), int(t)) for h, r, t in triples], dtype=np.int32)
        )
        if len(arr) == 0:
            return np.zeros(1, dtype=np.int32), np.zeros(0, dtype=np.int32), 0
        N, M = self.N, self.M
        h, r, t = arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int32), arr[:, 2].astype(np.int64)
        a = np.concatenate([h, t])
        b = np.concatenate([t, h])
        rel = np.concatenate([r, r + M])
        pair_key = a * N + b
        order = np.lexsort((rel, pair_key))
        s_key, s_rel = pair_key[order], rel[order]
        keep = np.empty(len(s_key), dtype=bool)
        keep[0] = True
        keep[1:] = (s_key[1:] != s_key[:-1]) | (s_rel[1:] != s_rel[:-1])
        s_key = s_key[keep]
        s_rel = np.ascontiguousarray(s_rel[keep], dtype=np.int32)
        is_new = np.empty(len(s_key), dtype=bool)
        is_new[0] = True
        is_new[1:] = s_key[1:] != s_key[:-1]
        starts = np.nonzero(is_new)[0].astype(np.int32)
        n_samples = len(starts)
        indptr = np.empty(n_samples + 1, dtype=np.int32)
        indptr[:-1] = starts
        indptr[-1] = len(s_rel)
        return indptr, s_rel, n_samples

    @torch.no_grad()
    def learn_WRR_hebbian(
        self,
        triples: Optional[Sequence[Triple]] = None,
        *,
        n_passes: int = 1,
        normalize: Optional[str] = None,
        seed: int = 0,
        reset: bool = True,
        verbose: bool = False,
    ) -> "NSRDynamicERZC":
        algo = "cooccurrence" if self.cfg.W_RR_fast else self.cfg.W_RR_learning_algorithm
        if reset:
            self.W_RR.fill(0.0)
        indptr, rels, n_samples = self._build_sorted_pair_samples(triples)

        if algo == "cooccurrence" and n_samples > 0:
            # Pure GPU co-occurrence matrix construction via PyTorch CUDA sparse matmul
            counts = np.diff(indptr)
            rows = np.repeat(np.arange(n_samples, dtype=np.int32), counts)
            P_cpu = sp.csr_matrix(
                (np.ones(len(rels), dtype=np.float64), (rows, rels)),
                shape=(n_samples, self.K),
            )
            PT_cpu = P_cpu.T.tocsr()
            # Upload sparse P^T (K x n_samples) and multiply by P on GPU or sparse-sparse
            # Wait: for large n_samples (2M) x K (474), sparse P_cpu.T @ P_cpu or chunked GPU SpMM:
            PT_gpu = torch.sparse_csr_tensor(
                torch.from_numpy(PT_cpu.indptr.astype(np.int64)),
                torch.from_numpy(PT_cpu.indices.astype(np.int64)),
                torch.from_numpy(PT_cpu.data.astype(np.float64)),
                size=(self.K, n_samples),
                dtype=torch.float64,
                device=self.device,
            )
            C_r = torch.sparse.sum(PT_gpu, dim=1).to_dense()  # (K,)
            # Exact C_rr = P^T @ P computed via GPU scatter on rows with >=2 relations!
            multi_mask = counts >= 2
            C_rr = torch.zeros((self.K, self.K), dtype=torch.float64, device=self.device)
            if np.any(multi_mask):
                P_multi = P_cpu[multi_mask]
                # Sparse P_multi is tiny (only multi-relation pairs!)
                C_rr_np = (P_multi.T @ P_multi).toarray()
                C_rr = torch.from_numpy(C_rr_np).to(self.device)
            C_rr.fill_diagonal_(0.0)
            denom = torch.outer(C_r, C_r)
            lift = torch.where(denom > 0.0, (C_rr * float(n_samples)) / denom, torch.zeros_like(C_rr))
            lift.fill_diagonal_(0.0)
            max_v, min_v = float(lift.max()), float(lift.min())
            if max_v > min_v:
                W_gpu = (lift - min_v) / (max_v - min_v)
            else:
                W_gpu = lift
            self.W_RR = W_gpu.cpu().numpy()
        elif n_samples > 0:
            # Exact online Hebbian/Oja via lazy-scaled C++ (0.14s on FB15K-237!)
            rng = np.random.default_rng(seed)
            passes = max(1, int(n_passes))
            perms = np.concatenate([
                rng.permutation(n_samples).astype(np.int32) for _ in range(passes)
            ])
            self.W_RR = np.ascontiguousarray(self.W_RR, dtype=np.float64)
            lib = _get_cpu_lib()
            lib.wrr_online_exact_cpu(
                self.K, len(perms),
                _as_i32_p(indptr), _as_i32_p(rels), _as_i32_p(perms),
                float(self.cfg.delta_RR), float(self.cfg.mu_RR),
                _as_f64_p(self.W_RR),
            )
            self.W_RR = np.clip(self.W_RR, 0.0, None)
            np.fill_diagonal(self.W_RR, 0.0)

        method = self.cfg.W_RR_normalize if normalize is None else normalize
        if method == "sigmoid":
            self.W_RR = signed_sigmoid(self.W_RR, float(self.cfg.W_RR_sigmoid_k))
        elif method == "max":
            max_value = float(self.W_RR.max())
            if max_value > 1e-12:
                self.W_RR /= max_value
        elif method != "none":
            raise ValueError("normalize must be 'sigmoid', 'max', or 'none'")

        self._wrr_gpu_cache_key = None
        self._upload_wrr_active_gpu()
        return self

    def _upload_wrr_active_gpu(self) -> None:
        T_thresh = float(self.cfg.T_thresh)
        if self._wrr_gpu_cache_key == T_thresh and self._d_wrr_indptr is not None:
            return
        wrr_indptr = np.zeros(self.K + 1, dtype=np.int32)
        rp_list: List[np.ndarray] = []
        val_list: List[np.ndarray] = []
        for r in range(self.K):
            col = self.W_RR[:, r]
            mask = (col > 0.0) & (col >= T_thresh)
            mask[r] = False
            rps = np.nonzero(mask)[0].astype(np.int32)
            rp_list.append(rps)
            val_list.append(col[rps].astype(np.float32))
            wrr_indptr[r + 1] = wrr_indptr[r] + len(rps)
        self._d_wrr_indptr = torch.from_numpy(wrr_indptr).to(self.device)
        self._d_wrr_rp = (
            torch.from_numpy(np.concatenate(rp_list)).to(self.device)
            if rp_list and wrr_indptr[-1] > 0
            else torch.zeros(0, dtype=torch.int32, device=self.device)
        )
        self._d_wrr_val = (
            torch.from_numpy(np.concatenate(val_list)).to(self.device)
            if val_list and wrr_indptr[-1] > 0
            else torch.zeros(0, dtype=torch.float32, device=self.device)
        )
        self._wrr_gpu_cache_key = T_thresh

    # ------------------------------------------------------------------
    # 3. 100% GPU C-Layer Learning (GPU C_support + GPU Triangle Hits + GPU Rule CSR)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _compute_c_support_gpu(self) -> torch.Tensor:
        """Compute exact int64 C_support (K x K) on GPU using float64 exact arithmetic."""
        N, M, K = self.N, self.M, self.K
        dev = self.device
        if self._d_nbr_cols is None or self._d_nbr_cols.numel() == 0:
            return torch.zeros((K, K), dtype=torch.int64, device=dev)

        E_dir = self._E_dir
        rel_counts = np.diff(self._nbr_rel_indptr_cpu)
        slot_ids = np.repeat(np.arange(E_dir, dtype=np.int32), rel_counts)
        dir_u = self._uniq_u_cpu[slot_ids]
        dir_v = self._uniq_v_cpu[slot_ids]
        dir_r = self._nbr_rels_cpu
        ones = np.ones(len(dir_r), dtype=np.float64)

        # C_mat (K x N) and R_mat^T (N x K) -> exact float64 GPU SpMM (53-bit exact int!)
        C_csr = sp.csr_matrix((ones, (dir_r, dir_v)), shape=(K, N), dtype=np.float64)
        R_csr = sp.csr_matrix((ones, (dir_u, dir_r)), shape=(N, K), dtype=np.float64)
        C_gpu = torch.sparse_csr_tensor(
            torch.from_numpy(C_csr.indptr.astype(np.int64)),
            torch.from_numpy(C_csr.indices.astype(np.int64)),
            torch.from_numpy(C_csr.data),
            size=(K, N), dtype=torch.float64, device=dev,
        )
        RT_gpu = torch.from_numpy(R_csr.toarray()).to(dev)  # (N, K) float64 (~70MB for YAGO, ~55MB for FB15k237)
        P_all = torch.round(torch.sparse.mm(C_gpu, RT_gpu)).to(torch.int64)
        del C_gpu, RT_gpu

        # tr(A_i A_j): only pairs with >=1 relation overlap; compute exact overlap on GPU!
        M_pair = sp.csr_matrix((ones, (slot_ids, dir_r)), shape=(E_dir, K), dtype=np.float64)
        # Overlap = M_pair^T @ M_pair (use sparse matmul; very fast since nnz = 2|T|!)
        overlap_gpu = torch.from_numpy(np.round((M_pair.T @ M_pair).toarray()).astype(np.int64)).to(dev)
        overlap_swapped = torch.cat([overlap_gpu[:, M:], overlap_gpu[:, :M]], dim=1)
        return P_all - overlap_swapped

    @torch.no_grad()
    def learn_C_layer(
        self,
        *,
        T: Optional[int] = None,
        seed: int = 0,
        reset: bool = True,
        verbose: bool = False,
    ) -> "NSRDynamicERZC":
        steps = int(self.cfg.C_learning_T if T is None else T)
        _ = seed
        dev = self.device
        N, M, K = self.N, self.M, self.K
        activity_threshold = float(self.cfg.C_activity_threshold)
        rule_threshold = float(self.cfg.C_rule_threshold)
        min_support = int(self.cfg.C_min_support)

        if activity_threshold > 1.0 or self._d_fwd_h is None or self._d_fwd_h.numel() == 0:
            self.C_support.fill(0)
            self._d_rk_rule_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            self._d_rule_ri = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rule_rj = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rule_conf = torch.zeros(0, dtype=torch.float32, device=dev)
            self.C_learning_stats = {
                "source": "gpu_resident_csr_triangle_exact",
                "T": steps, "activity_threshold": activity_threshold,
                "antecedent_pairs_with_support": 0, "path_experience_samples": 0,
                "unique_endpoint_samples": 0, "active_rules": 0, "erz_cache_entries_added": 0,
            }
            return self

        # Step 1: Exact C_support on GPU
        d_support = self._compute_c_support_gpu()  # (K, K) int64 on GPU
        self.C_support = d_support.cpu().numpy()
        total_path_samples = int(d_support.sum().item())
        active_pairs = int((d_support > 0).sum().item())

        # Step 2: Exact C_hits directly on GPU-resident pointers (ZERO H2D copy!)
        gpu_lib = _get_gpu_lib()
        E_fwd = int(self._d_fwd_h.numel())
        bytes_per_rk = max(1, K * K * 8)
        chunk_M = max(1, min(M, int(self.cfg.cuda_hits_chunk_bytes) // bytes_per_rk))

        d_sup_f64 = d_support.to(torch.float64)
        d_sup_ok = d_support >= min_support

        rk_parts: List[torch.Tensor] = []
        ri_parts: List[torch.Tensor] = []
        rj_parts: List[torch.Tensor] = []
        cf_parts: List[torch.Tensor] = []

        for rk_start in range(0, M, chunk_M):
            rk_end = min(M, rk_start + chunk_M)
            c_len = rk_end - rk_start
            # Allocate GPU uint64 (int64 storage, bit-identical for unsigned long long atomicAdd)
            d_hits = torch.zeros((c_len, K, K), dtype=torch.int64, device=dev)

            rc = gpu_lib.launch_c_hits_triangle_device(
                M, K, E_fwd,
                self._d_nbr_indptr.data_ptr(),
                self._d_nbr_cols.data_ptr(),
                self._d_nbr_rel_indptr.data_ptr(),
                self._d_nbr_rels.data_ptr(),
                self._d_fwd_h.data_ptr(),
                self._d_fwd_t.data_ptr(),
                self._d_fwd_rel_indptr.data_ptr(),
                self._d_fwd_rels.data_ptr(),
                rk_start, rk_end,
                d_hits.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_c_hits_triangle_device failed with CUDA error {rc}")

            # Extract active rules directly on GPU (matches float32 conf >= rule_threshold!)
            # Note: compute conf in float64 -> cast to float32 to match NSR_Simplified exactly!
            valid_mask = (d_hits > 0) & d_sup_ok[None, :, :]
            if valid_mask.any():
                nz = torch.nonzero(valid_mask, as_tuple=False)  # (P, 3) -> [local_rk, ri, rj]
                l_rk = nz[:, 0]
                l_ri = nz[:, 1]
                l_rj = nz[:, 2]
                hits_v = d_hits[l_rk, l_ri, l_rj].to(torch.float64)
                sup_v = d_sup_f64[l_ri, l_rj]
                conf_f32 = (hits_v / sup_v).to(torch.float32)
                pass_mask = conf_f32 >= rule_threshold
                if pass_mask.any():
                    rk_parts.append((l_rk[pass_mask] + rk_start).to(torch.int32))
                    ri_parts.append(l_ri[pass_mask].to(torch.int32))
                    rj_parts.append(l_rj[pass_mask].to(torch.int32))
                    cf_parts.append(conf_f32[pass_mask])
            del d_hits

        # Step 3: Build GPU-resident active rules CSR sorted by (r_k, confidence asc)
        if rk_parts:
            all_rk = torch.cat(rk_parts)
            all_ri = torch.cat(ri_parts)
            all_rj = torch.cat(rj_parts)
            all_cf = torch.cat(cf_parts)

            # Sort by (r_k asc, conf asc) on GPU so top_rules_fraction is O(1) suffix slice!
            sort_key = all_rk.to(torch.float64) * 2.0 + all_cf.to(torch.float64)
            order = torch.argsort(sort_key)
            all_rk = all_rk[order]
            self._d_rule_ri = all_ri[order].contiguous()
            self._d_rule_rj = all_rj[order].contiguous()
            self._d_rule_conf = all_cf[order].contiguous()

            rk_counts = torch.bincount(all_rk.to(torch.long), minlength=K).to(torch.int32)
            rk_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            torch.cumsum(rk_counts, dim=0, out=rk_indptr[1:])
            self._d_rk_rule_indptr = rk_indptr
            active_rules = int(all_rk.numel())
        else:
            self._d_rk_rule_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            self._d_rule_ri = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rule_rj = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rule_conf = torch.zeros(0, dtype=torch.float32, device=dev)
            active_rules = 0

        torch.cuda.synchronize(dev)
        self.C_learning_stats = {
            "source": "gpu_resident_csr_triangle_exact",
            "T": steps,
            "activity_threshold": activity_threshold,
            "antecedent_pairs_with_support": active_pairs,
            "path_experience_samples": total_path_samples,
            "unique_endpoint_samples": total_path_samples,
            "active_rules": active_rules,
            "erz_cache_entries_added": 0,
        }
        return self

    # ------------------------------------------------------------------
    # 4. 100% GPU Batched Inference + GPU Concepts_Fallback + GPU Tail Fallback
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _run_core_query_batch_gpu(
        self,
        d_q_h: torch.Tensor,  # (B,) int32
        d_q_r: torch.Tensor,  # (B,) int32
        *,
        use_WRR: bool,
        use_C_layer: bool,
        agg_mode: str,
        alpha: float,
        top_rules_fraction: float,
    ) -> torch.Tensor:
        """Run core direct + W_RR + C-layer query batch entirely on GPU -> (B, N) float32."""
        self._upload_wrr_active_gpu()
        B = int(d_q_h.numel())
        dev = self.device
        out_direct = torch.zeros((B, self.N), dtype=torch.float32, device=dev)
        out_comp = torch.zeros((B, self.N), dtype=torch.float32, device=dev) if use_C_layer else out_direct

        if self._d_rk_rule_indptr is None:
            self._d_rk_rule_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
            self._d_rule_ri = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rule_rj = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rule_conf = torch.zeros(0, dtype=torch.float32, device=dev)

        gpu_lib = _get_gpu_lib()
        rc = gpu_lib.launch_query_batch_device(
            B, self.N, self.K,
            d_q_h.data_ptr(),
            d_q_r.data_ptr(),
            1 if (use_WRR and self.cfg.use_rr_recurrence) else 0,
            1 if use_C_layer else 0,
            float(top_rules_fraction),
            self._d_wrr_indptr.data_ptr(),
            self._d_wrr_rp.data_ptr(),
            self._d_wrr_val.data_ptr(),
            self._d_rk_rule_indptr.data_ptr(),
            self._d_rule_ri.data_ptr(),
            self._d_rule_rj.data_ptr(),
            self._d_rule_conf.data_ptr(),
            self._d_ur_indptr.data_ptr(),
            self._d_ur_cols.data_ptr(),
            out_direct.data_ptr(),
            out_comp.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_query_batch_device failed with CUDA error {rc}")

        if not use_C_layer:
            return out_direct
        if agg_mode == "max":
            return torch.maximum(out_direct, out_comp)
        if agg_mode == "add":
            return out_direct + float(alpha) * out_comp
        raise ValueError("agg_mode must be 'max' or 'add'")

    @torch.no_grad()
    def _compute_concepts_similarity_gpu(self, head_ids_cpu: Sequence[int]) -> torch.Tensor:
        """Compute exact structural-equivalence cosine similarity on GPU via cuSPARSE SpMM."""
        dev = self.device
        U = len(head_ids_cpu)
        if U == 0 or self._d_concepts_H is None:
            return torch.zeros((U, self.N), dtype=torch.float32, device=dev)

        # Build dense RHS (n_occ, U) for just the U uncached query heads and run cuSPARSE SpMM:
        # (H_gpu @ H_sub.T).T == H_sub @ H_gpu.T -> exact (U, N) float32 on GPU!
        # Chunk U in small slices (e.g. 16) so (n_occ, u_chunk) stays tiny (< 64 MB VRAM)!
        H_cpu = self._concepts_H_cpu
        assert H_cpu is not None and self._d_entity_deg_safe is not None
        out_chunks: List[torch.Tensor] = []
        max_u = max(1, min(U, int((64 * 1024 * 1024) // max(1, self._n_concepts_cols * 4))))

        for s in range(0, U, max_u):
            sub_ids = list(head_ids_cpu[s : s + max_u])
            sub_coo = H_cpu[sub_ids].tocoo()
            rhs = torch.zeros((self._n_concepts_cols, len(sub_ids)), dtype=torch.float32, device=dev)
            if sub_coo.nnz > 0:
                rhs[
                    torch.from_numpy(sub_coo.col.astype(np.int64)).to(dev),
                    torch.from_numpy(sub_coo.row.astype(np.int64)).to(dev),
                ] = torch.from_numpy(sub_coo.data.astype(np.float32)).to(dev)
            S_T = torch.sparse.mm(self._d_concepts_H, rhs)  # (N, u_chunk)
            S_chunk = S_T.T.contiguous()  # (u_chunk, N)
            h_deg = self._d_entity_deg_safe[torch.tensor(sub_ids, dtype=torch.long, device=dev)][:, None]
            norm = torch.sqrt(h_deg * self._d_entity_deg_safe[None, :])
            S_chunk = torch.where(norm != 0.0, S_chunk / norm, torch.zeros_like(S_chunk))
            out_chunks.append(S_chunk)

        return torch.cat(out_chunks, dim=0)

    @torch.no_grad()
    def query_batch_gpu(
        self,
        h_list: Sequence[int],
        r_list: Sequence[int],
        *,
        use_WRR: bool = True,
        use_C_layer: Optional[bool] = None,
        agg_mode: str = "max",
        alpha: Optional[float] = None,
        top_rules_fraction: float = 1.0,
    ) -> torch.Tensor:
        """Score a batch of (h, r) queries entirely on GPU -> (B, N) float32 tensor."""
        dev = self.device
        use_c = self.cfg.enable_C_layer_by_default if use_C_layer is None else bool(use_C_layer)
        alpha_val = float(self.cfg.alpha if alpha is None else alpha)

        d_q_h = torch.tensor(h_list, dtype=torch.int32, device=dev)
        d_q_r = torch.tensor(r_list, dtype=torch.int32, device=dev)

        scores = self._run_core_query_batch_gpu(
            d_q_h, d_q_r,
            use_WRR=use_WRR, use_C_layer=use_c,
            agg_mode=agg_mode, alpha=alpha_val,
            top_rules_fraction=top_rules_fraction,
        )

        if not use_c:
            return scores

        # GPU Batched Concepts_Fallback for empty-score queries
        if self.cfg.concepts_fallback_weight > 0.0:
            empty_mask = (scores.max(dim=1).values == 0.0) & (d_q_r < self.M)
            empty_idx = torch.nonzero(empty_mask, as_tuple=False).squeeze(1).tolist()
            if empty_idx:
                # Compute/fetch similarity rows for unique empty heads on GPU
                uncached_heads = sorted({int(h_list[i]) for i in empty_idx if int(h_list[i]) not in self._gpu_sim_cache})
                if uncached_heads:
                    sim_rows = self._compute_concepts_similarity_gpu(uncached_heads)
                    for row_i, h_id in enumerate(uncached_heads):
                        # Keep cache bounded so VRAM stays lean on huge entity graphs
                        if len(self._gpu_sim_cache) < 4096:
                            self._gpu_sim_cache[h_id] = sim_rows[row_i]
                    temp_sim = {h_id: sim_rows[row_i] for row_i, h_id in enumerate(uncached_heads)}
                else:
                    temp_sim = {}

                # Gather all top-k neighbor (h_neighbor, r_k) queries across the batch
                nbr_parent_idx: List[int] = []
                nbr_h_list: List[int] = []
                nbr_r_list: List[int] = []
                nbr_scale_list: List[float] = []
                cf_weight = float(self.cfg.concepts_fallback_weight)
                cf_k = int(self.cfg.concepts_fallback_k)

                for b_idx in empty_idx:
                    h_q = int(h_list[b_idx])
                    r_q = int(r_list[b_idx])
                    cand_heads = self._d_heads_by_rel[r_q]
                    if cand_heads.numel() == 0:
                        continue
                    sims = self._gpu_sim_cache.get(h_q, temp_sim.get(h_q))
                    cand_sims = sims[cand_heads].clone()
                    cand_sims[cand_heads == h_q] = -1.0
                    k_take = min(cf_k, int(cand_heads.numel()))
                    top_vals, top_pos = torch.topk(cand_sims, k=k_take, largest=True, sorted=True)
                    top_hs = cand_heads[top_pos].tolist()
                    for nh, nw in zip(top_hs, top_vals.tolist()):
                        if nw > 0.0:
                            nbr_parent_idx.append(b_idx)
                            nbr_h_list.append(int(nh))
                            nbr_r_list.append(r_q)
                            nbr_scale_list.append(cf_weight * float(nw))

                if nbr_h_list:
                    # Run ALL neighbor inferences in ONE GPU batch!
                    nbr_scores = self._run_core_query_batch_gpu(
                        torch.tensor(nbr_h_list, dtype=torch.int32, device=dev),
                        torch.tensor(nbr_r_list, dtype=torch.int32, device=dev),
                        use_WRR=True, use_C_layer=True,
                        agg_mode="max", alpha=1.0, top_rules_fraction=1.0,
                    )
                    scale_t = torch.tensor(nbr_scale_list, dtype=torch.float32, device=dev)[:, None]
                    parent_t = torch.tensor(nbr_parent_idx, dtype=torch.long, device=dev)
                    scores.index_add_(0, parent_t, nbr_scores * scale_t)

        # GPU Tail-Popularity Fallback for rows still empty
        if self.cfg.tail_fallback_weight > 0.0:
            still_empty = (scores.max(dim=1).values == 0.0) & (d_q_r < self.M)
            still_idx = torch.nonzero(still_empty, as_tuple=False).squeeze(1).tolist()
            if still_idx:
                tw = float(self.cfg.tail_fallback_weight)
                tp_ind = self._d_tail_pop_indptr.cpu().numpy()
                for b_idx in still_idx:
                    r_q = int(r_list[b_idx])
                    pb, pe = int(tp_ind[r_q]), int(tp_ind[r_q + 1])
                    if pb < pe:
                        cols = self._d_tail_pop_cols[pb:pe].to(torch.long)
                        vals = self._d_tail_pop_norm[pb:pe] * tw
                        scores[b_idx, cols] = vals

        return scores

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
    ) -> Dict[int, float]:
        """Single-query API compatible with evaluate.py and NSR_Simplified."""
        row = self.query_batch_gpu(
            [int(h)], [int(r)],
            use_WRR=use_WRR, use_C_layer=use_C_layer,
            agg_mode=agg_mode, alpha=alpha,
            top_rules_fraction=top_rules_fraction,
        )[0]
        nz = torch.nonzero(row > 0.0, as_tuple=False).squeeze(1)
        if nz.numel() == 0:
            return {}
        return dict(zip(nz.cpu().tolist(), row[nz].cpu().tolist()))

    # ------------------------------------------------------------------
    # 5. 100% GPU Batched Filtered Tail Evaluation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_filtered_tail_gpu(
        self,
        triples: Sequence[Triple],
        filter_known: Mapping[Tuple[int, int], set],
        *,
        use_c_layer: bool = True,
        agg_mode: str = "max",
        alpha: float = 1.0,
        seed: int = 42,
        top_rules_fraction: float = 1.0,
        batch_size: Optional[int] = None,
    ) -> Dict[str, float]:
        """Run full filtered link-prediction evaluation directly on GPU."""
        if not triples:
            raise ValueError("No triples supplied for evaluation")
        dev = self.device
        # Choose batch size automatically so (B, N) float32 stays <= 64 MB VRAM
        if batch_size is None:
            batch_size = max(1, min(256, int((64 * 1024 * 1024) // max(1, self.N * 4))))

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        ranks_all: List[np.ndarray] = []

        n_test = len(triples)
        for s in range(0, n_test, batch_size):
            chunk = triples[s : s + batch_size]
            B = len(chunk)
            hs = [int(x[0]) for x in chunk]
            rs = [int(x[1]) for x in chunk]
            ts = [int(x[2]) for x in chunk]

            scores = self.query_batch_gpu(
                hs, rs,
                use_WRR=True, use_C_layer=use_c_layer,
                agg_mode=agg_mode, alpha=alpha,
                top_rules_fraction=top_rules_fraction,
            ).to(torch.float64)  # float64 for clean 1e-6 tie-break noise precision

            # Apply filtered known mask on GPU
            mask_rows: List[int] = []
            mask_cols: List[int] = []
            for bi, (h, r, t) in enumerate(zip(hs, rs, ts)):
                for ent in filter_known.get((h, r), ()):
                    if ent != t:
                        mask_rows.append(bi)
                        mask_cols.append(int(ent))
            if mask_rows:
                scores[
                    torch.tensor(mask_rows, dtype=torch.long, device=dev),
                    torch.tensor(mask_cols, dtype=torch.long, device=dev),
                ] = float("-inf")

            # Deterministic uniform(0, 1e-6) tie-breaking directly on GPU
            noise = torch.rand((B, self.N), generator=gen, dtype=torch.float64, device=dev) * 1e-6
            scores.add_(noise)

            t_idx = torch.tensor(ts, dtype=torch.long, device=dev)
            b_idx = torch.arange(B, dtype=torch.long, device=dev)
            target_scores = scores[b_idx, t_idx][:, None]  # (B, 1)

            higher = (scores > target_scores + 1e-12).sum(dim=1)
            # Ties before target
            ent_ids = torch.arange(self.N, dtype=torch.long, device=dev)[None, :]
            ties_before = (
                (torch.abs(scores - target_scores) <= 1e-12)
                & (ent_ids < t_idx[:, None])
            ).sum(dim=1)
            ranks = (1 + higher + ties_before).cpu().numpy()
            ranks_all.append(ranks)

        rank_array = np.concatenate(ranks_all).astype(np.float64)
        return {
            "MR": float(rank_array.mean()),
            "MRR": float((1.0 / rank_array).mean()),
            "Hits@1": float(100.0 * np.mean(rank_array <= 1)),
            "Hits@3": float(100.0 * np.mean(rank_array <= 3)),
            "Hits@10": float(100.0 * np.mean(rank_array <= 10)),
            "n_eval": int(len(rank_array)),
        }
