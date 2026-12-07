"""Scalable GPU NSR for Massive Graphs (1M+ Entities / 10M+ Edges) & 3-Hop Rules.

Implements the scaling roadmap outlined in Section 5 of the NSR paper:
  1. Two-level sparse CSR (entity -> active_rels -> targets): O(N + |T|) VRAM,
     eliminating the O(N * K) indptr wall completely.
  2. Zero-dense GPU exact 2-hop C_support kernel (eliminating the dense (N, K)
     matrix) + GPU-resident warp-cooperative CSR triangle C_hits kernel.
  3. GPU Sparse-Activated Meet-in-the-Middle (MITM) 3-hop compositional rule
     discovery (r1 o r2 o r3 => r_k) using a 64-bit GPU rule hash table and
     exact O(|E(r2)|) 3-hop path support (zero A1 @ A2 @ A3 matrix products!).
  4. Zero-dense Sparse-Arena GPU batched query (O(B * ht_cap) VRAM, completely
     independent of entity count N!) supporting direct + W_RR + 2-hop + 3-hop
     compositional inference.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from NSR_Optimized import _get_native_lib as _get_cpu_lib, _as_i32_p, _as_f64_p
from NSR_Simplified_GPU import _get_gpu_lib

Triple = Tuple[int, int, int]

_SCALABLE_LIB: Optional[ctypes.CDLL] = None


def _get_scalable_lib() -> ctypes.CDLL:
    global _SCALABLE_LIB
    if _SCALABLE_LIB is not None:
        return _SCALABLE_LIB
    lib_path = Path(__file__).resolve().parent / "libnsr_scalable.so"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Compiled library not found at {lib_path}. "
            "Compile NSR/nsr_scalable_kernels.cu with nvcc."
        )
    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p

    lib.launch_c_support_scalable_device.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.launch_c_support_scalable_device.restype = ctypes.c_int

    lib.launch_query_sparse_arena_device.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
        vp, vp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
    ]
    lib.launch_query_sparse_arena_device.restype = ctypes.c_int

    lib.launch_query_sparse_arena_sum_device.argtypes = lib.launch_query_sparse_arena_device.argtypes
    lib.launch_query_sparse_arena_sum_device.restype = ctypes.c_int

    lib.launch_c_3hop_mitm_device.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        ctypes.c_uint32, vp, vp,
    ]
    lib.launch_c_3hop_mitm_device.restype = ctypes.c_int

    lib.launch_c_3hop_support_device.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp,
        vp,
    ]
    lib.launch_c_3hop_support_device.restype = ctypes.c_int

    _SCALABLE_LIB = lib
    return _SCALABLE_LIB


def signed_sigmoid(x: np.ndarray, k: float) -> np.ndarray:
    return 2.0 / (1.0 + np.exp(-k * x)) - 1.0


@dataclass
class NSRScalableConfig:
    T_thresh: float = 0.0
    use_rr_recurrence: bool = True
    delta_RR: float = 0.5
    mu_RR: float = 0.05
    W_RR_normalize: str = "sigmoid"
    W_RR_sigmoid_k: float = 1.0

    # 2-hop C-layer
    C_activity_threshold: float = 0.5
    C_min_support: int = 2
    C_rule_threshold: float = 0.1
    alpha: float = 1.0
    cuda_hits_chunk_bytes: int = 512 * 1024 * 1024

    # 3-hop C-layer (sparse-activated MITM)
    enable_3hop: bool = True
    C3_min_hits: int = 5
    C3_min_support: int = 5
    C3_rule_threshold: float = 0.15
    C3_max_deg_cap: int = 64
    C3_edge_stride: int = 1
    C3_ht_bits: int = 22  # 4M rule slots (~64 MB VRAM)
    C3_weight_scale: float = 0.85  # slight discount for 3-hop vs 2-hop
    C3_max_rules_per_rk: int = 64

    # Sparse query arena capacity (power of 2; independent of N!)
    query_ht_cap: int = 4096
    device: str = "cuda"


class NSRScalableGPU:
    """Massive-graph (O(N+|T|) VRAM) GPU NSR supporting 2-hop & 3-hop rules."""

    def __init__(self, num_entities: int, num_relations: int, cfg: Optional[NSRScalableConfig] = None):
        if not torch.cuda.is_available():
            raise RuntimeError("NSRScalableGPU requires CUDA.")
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cfg = cfg if cfg is not None else NSRScalableConfig()
        self.device = torch.device(self.cfg.device)

        self._triples_arr = np.zeros((0, 3), dtype=np.int32)

        # Two-level sparse CSR (no-self, for inference): O(N + |T|) VRAM!
        self._d_ent_rel_indptr: Optional[torch.Tensor] = None
        self._d_ent_rel_ids: Optional[torch.Tensor] = None
        self._d_ent_rel_tgt_indptr: Optional[torch.Tensor] = None
        self._d_ent_rel_tgts: Optional[torch.Tensor] = None

        # Two-level sparse CSR degrees (all edges incl. self-loops, for exact C_support & 3-hop support)
        self._d_deg_ent_rel_indptr: Optional[torch.Tensor] = None
        self._d_deg_ent_rel_ids: Optional[torch.Tensor] = None
        self._d_deg_ent_rel_vals: Optional[torch.Tensor] = None

        # Per-relation edge list on GPU (for exact O(|E(r2)|) 3-hop support)
        self._d_rel_edge_indptr: Optional[torch.Tensor] = None
        self._d_rel_edge_u: Optional[torch.Tensor] = None
        self._d_rel_edge_v: Optional[torch.Tensor] = None

        # Simple directed neighbor CSR & forward edges on GPU (for 2-hop triangle & 3-hop MITM)
        self._d_nbr_indptr: Optional[torch.Tensor] = None
        self._d_nbr_cols: Optional[torch.Tensor] = None
        self._d_nbr_rel_indptr: Optional[torch.Tensor] = None
        self._d_nbr_rels: Optional[torch.Tensor] = None
        self._d_fwd_h: Optional[torch.Tensor] = None
        self._d_fwd_t: Optional[torch.Tensor] = None
        self._d_fwd_rel_indptr: Optional[torch.Tensor] = None
        self._d_fwd_rels: Optional[torch.Tensor] = None

        # W_RR
        self.W_RR = np.zeros((self.K, self.K), dtype=np.float64)
        self._wrr_gpu_cache_key: Optional[float] = None
        self._d_wrr_indptr: Optional[torch.Tensor] = None
        self._d_wrr_rp: Optional[torch.Tensor] = None
        self._d_wrr_val: Optional[torch.Tensor] = None

        # 2-hop C-layer
        self.C_support = np.zeros((self.K, self.K), dtype=np.int64)
        self._d_rk_r2_indptr: Optional[torch.Tensor] = None
        self._d_r2_ri: Optional[torch.Tensor] = None
        self._d_r2_rj: Optional[torch.Tensor] = None
        self._d_r2_conf: Optional[torch.Tensor] = None
        self.C_learning_stats: Dict[str, int | float | str] = {}

        # 3-hop C-layer
        self._d_rk_r3_indptr: Optional[torch.Tensor] = None
        self._d_r3_r1: Optional[torch.Tensor] = None
        self._d_r3_r2: Optional[torch.Tensor] = None
        self._d_r3_r3: Optional[torch.Tensor] = None
        self._d_r3_conf: Optional[torch.Tensor] = None
        self.C3_learning_stats: Dict[str, int | float | str] = {}
        self.learned_3hop_rules: List[Tuple[int, int, int, int, float, int, int]] = []

    def vram_allocated_mb(self) -> float:
        torch.cuda.synchronize(self.device)
        return torch.cuda.memory_allocated(self.device) / (1024 * 1024)

    def vram_peak_mb(self) -> float:
        torch.cuda.synchronize(self.device)
        return torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

    # ------------------------------------------------------------------
    # 1. Encode Triples into O(N + |T|) Two-Level Sparse CSR on GPU
    # ------------------------------------------------------------------
    def encode_triples_array(self, triples_arr: np.ndarray, already_unique: bool = False) -> "NSRScalableGPU":
        """Fast numpy-array triple encoder (handles 10M+ triples without Python tuple overhead)."""
        arr = np.ascontiguousarray(triples_arr, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("triples_arr must have shape (E, 3)")
        self._triples_arr = arr
        self._build_and_upload_sparse_csr(arr, already_unique=already_unique)
        return self

    def encode_triples(self, triples: Iterable[Triple]) -> "NSRScalableGPU":
        if isinstance(triples, np.ndarray):
            return self.encode_triples_array(triples)
        arr = np.asarray([(int(h), int(r), int(t)) for h, r, t in triples], dtype=np.int32)
        if arr.size == 0:
            arr = np.zeros((0, 3), dtype=np.int32)
        return self.encode_triples_array(arr, already_unique=False)

    @staticmethod
    def _gpu_lexsort_3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, max_b: int, max_c: int) -> torch.Tensor:
        """Fast GPU lexicographical sort returning permutation for (a asc, b asc, c asc)."""
        # Single 63-bit key sort when bit widths fit (handles N <= 16M, K <= 32k in 1 pass!)
        if max_b < (1 << 15) and max_c < (1 << 24) and int(a.max().item()) < (1 << 24):
            key = (a.to(torch.int64) << 39) | (b.to(torch.int64) << 24) | c.to(torch.int64)
            return torch.argsort(key)
        # General exact 2-pass stable GPU sort for arbitrary N, K
        idx1 = torch.argsort(c)
        key_ab = a[idx1].to(torch.int64) * int(max_b + 1) + b[idx1].to(torch.int64)
        idx2 = torch.argsort(key_ab, stable=True)
        return idx1[idx2]

    @torch.no_grad()
    def _build_and_upload_sparse_csr(self, arr: np.ndarray, already_unique: bool = False) -> None:
        """100% GPU Radix Sort CSR construction (eliminates 24s CPU np.lexsort bottleneck!)."""
        N, M, K = self.N, self.M, self.K
        dev = self.device

        if len(arr) == 0:
            self._d_ent_rel_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            self._d_ent_rel_ids = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_ent_rel_tgt_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_ent_rel_tgts = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_deg_ent_rel_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            self._d_deg_ent_rel_ids = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_deg_ent_rel_vals = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rel_edge_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            self._d_rel_edge_u = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_rel_edge_v = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_nbr_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            self._d_nbr_cols = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_nbr_rel_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_nbr_rels = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_h = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_t = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_rel_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_fwd_rels = torch.zeros(0, dtype=torch.int32, device=dev)
            return

        # Upload raw (E, 3) int32 once to GPU
        t_arr = torch.from_numpy(arr).to(dev)
        uh = t_arr[:, 0]
        ur = t_arr[:, 1]
        ut = t_arr[:, 2]

        # GPU deduplication of (h, r, t) via 1-pass 63-bit GPU sort!
        if not already_unique:
            ord_hrt = self._gpu_lexsort_3(uh, ur, ut, M, N)
            uh, ur, ut = uh[ord_hrt], ur[ord_hrt], ut[ord_hrt]
            keep = torch.ones(len(uh), dtype=torch.bool, device=dev)
            keep[1:] = (uh[1:] != uh[:-1]) | (ur[1:] != ur[:-1]) | (ut[1:] != ut[:-1])
            uh, ur, ut = uh[keep], ur[keep], ut[keep]
            del ord_hrt, keep

        dir_u = torch.cat([uh, ut])
        dir_r = torch.cat([ur, ur + M])
        dir_v = torch.cat([ut, uh])

        # (a) Two-level sparse CSR (ALL edges for exact degrees) on GPU
        ord_urv = self._gpu_lexsort_3(dir_u, dir_r, dir_v, K, N)
        su, sr, sv = dir_u[ord_urv], dir_r[ord_urv], dir_v[ord_urv]
        del ord_urv

        is_new_ur = torch.ones(len(su), dtype=torch.bool, device=dev)
        is_new_ur[1:] = (su[1:] != su[:-1]) | (sr[1:] != sr[:-1])
        ur_starts = torch.nonzero(is_new_ur, as_tuple=False).squeeze(1).to(torch.int32)
        del is_new_ur
        ur_u = su[ur_starts.to(torch.long)]
        ur_r = sr[ur_starts.to(torch.long)].contiguous()
        ur_ends = torch.cat([ur_starts[1:], torch.tensor([len(su)], dtype=torch.int32, device=dev)])
        ur_deg = (ur_ends - ur_starts).contiguous()
        del ur_ends

        deg_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        torch.cumsum(torch.bincount(ur_u.to(torch.long), minlength=N).to(torch.int32), dim=0, out=deg_indptr[1:])
        self._d_deg_ent_rel_indptr = deg_indptr
        self._d_deg_ent_rel_ids = ur_r
        self._d_deg_ent_rel_vals = ur_deg
        del ur_u, ur_starts

        # (b) Two-level sparse CSR (NO-SELF, for inference) on GPU
        ns_mask = sv != su
        ns_u, ns_r, ns_v = su[ns_mask], sr[ns_mask], sv[ns_mask]
        del su, sr, sv, ns_mask
        if len(ns_u) > 0:
            is_new_ns = torch.ones(len(ns_u), dtype=torch.bool, device=dev)
            is_new_ns[1:] = (ns_u[1:] != ns_u[:-1]) | (ns_r[1:] != ns_r[:-1])
            ns_starts = torch.nonzero(is_new_ns, as_tuple=False).squeeze(1).to(torch.int32)
            del is_new_ns
            ns_ur_u = ns_u[ns_starts.to(torch.long)]
            ns_ur_r = ns_r[ns_starts.to(torch.long)].contiguous()
            ent_rel_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            torch.cumsum(torch.bincount(ns_ur_u.to(torch.long), minlength=N).to(torch.int32), dim=0, out=ent_rel_indptr[1:])
            tgt_indptr = torch.cat([ns_starts, torch.tensor([len(ns_v)], dtype=torch.int32, device=dev)])
            self._d_ent_rel_indptr = ent_rel_indptr
            self._d_ent_rel_ids = ns_ur_r
            self._d_ent_rel_tgt_indptr = tgt_indptr
            self._d_ent_rel_tgts = ns_v.contiguous()
            del ns_starts, ns_ur_u
        else:
            self._d_ent_rel_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            self._d_ent_rel_ids = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_ent_rel_tgt_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_ent_rel_tgts = torch.zeros(0, dtype=torch.int32, device=dev)
        del ns_u, ns_r, ns_v

        # (c) Per-relation edge list (for O(|E(r2)|) 3-hop support) on GPU
        ord_r = torch.argsort(dir_r)
        rel_edge_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
        torch.cumsum(torch.bincount(dir_r.to(torch.long), minlength=K).to(torch.int32), dim=0, out=rel_edge_indptr[1:])
        self._d_rel_edge_indptr = rel_edge_indptr
        self._d_rel_edge_u = dir_u[ord_r].contiguous()
        self._d_rel_edge_v = dir_v[ord_r].contiguous()
        del ord_r

        # (d) Simple directed neighbor CSR: u -> sorted unique v -> directed relations r on GPU
        # Sort by (u, v, r)
        if K < (1 << 15) and N < (1 << 24):
            key_uvr = (dir_u.to(torch.int64) << 39) | (dir_v.to(torch.int64) << 15) | dir_r.to(torch.int64)
            uv_ord = torch.argsort(key_uvr)
            del key_uvr
        else:
            i1 = torch.argsort(dir_r)
            key_uv = dir_u[i1].to(torch.int64) * N + dir_v[i1].to(torch.int64)
            uv_ord = i1[torch.argsort(key_uv, stable=True)]
            del i1, key_uv
        su2, sv2, sr2 = dir_u[uv_ord], dir_v[uv_ord], dir_r[uv_ord]
        del uv_ord, dir_u, dir_r, dir_v

        is_new_uv = torch.ones(len(su2), dtype=torch.bool, device=dev)
        is_new_uv[1:] = (su2[1:] != su2[:-1]) | (sv2[1:] != sv2[:-1])
        uv_starts = torch.nonzero(is_new_uv, as_tuple=False).squeeze(1).to(torch.int32)
        del is_new_uv
        uniq_u = su2[uv_starts.to(torch.long)]
        uniq_v = sv2[uv_starts.to(torch.long)].contiguous()
        nbr_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        torch.cumsum(torch.bincount(uniq_u.to(torch.long), minlength=N).to(torch.int32), dim=0, out=nbr_indptr[1:])
        nbr_rel_indptr = torch.cat([uv_starts, torch.tensor([len(sr2)], dtype=torch.int32, device=dev)])

        self._d_nbr_indptr = nbr_indptr
        self._d_nbr_cols = uniq_v
        self._d_nbr_rel_indptr = nbr_rel_indptr
        self._d_nbr_rels = sr2.contiguous()
        del su2, sv2, sr2, uv_starts, uniq_u

        # (e) Unique forward pairs (h, t) with h != t on GPU
        fwd_mask = uh != ut
        fh, ft, fr = uh[fwd_mask], ut[fwd_mask], ur[fwd_mask]
        del uh, ur, ut, fwd_mask
        if len(fh) > 0:
            if M < (1 << 15) and N < (1 << 24):
                key_f = (fh.to(torch.int64) << 39) | (ft.to(torch.int64) << 15) | fr.to(torch.int64)
                f_ord = torch.argsort(key_f)
                del key_f
            else:
                i1 = torch.argsort(fr)
                key_ht = fh[i1].to(torch.int64) * N + ft[i1].to(torch.int64)
                f_ord = i1[torch.argsort(key_ht, stable=True)]
                del i1, key_ht
            sfh, sft, sfr = fh[f_ord], ft[f_ord], fr[f_ord]
            del f_ord, fh, ft, fr
            is_new_f = torch.ones(len(sfh), dtype=torch.bool, device=dev)
            is_new_f[1:] = (sfh[1:] != sfh[:-1]) | (sft[1:] != sft[:-1])
            f_starts = torch.nonzero(is_new_f, as_tuple=False).squeeze(1).to(torch.int32)
            del is_new_f
            self._d_fwd_h = sfh[f_starts.to(torch.long)].contiguous()
            self._d_fwd_t = sft[f_starts.to(torch.long)].contiguous()
            self._d_fwd_rel_indptr = torch.cat([f_starts, torch.tensor([len(sfr)], dtype=torch.int32, device=dev)])
            self._d_fwd_rels = sfr.contiguous()
        else:
            self._d_fwd_h = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_t = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_fwd_rel_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_fwd_rels = torch.zeros(0, dtype=torch.int32, device=dev)

    # ------------------------------------------------------------------
    # 2. Exact Online W_RR Learning (Lazy-Scaled C++ + GPU CSR Upload)
    # ------------------------------------------------------------------
    def learn_WRR_hebbian(
        self,
        triples: Optional[np.ndarray] = None,
        *,
        n_passes: int = 1,
        normalize: Optional[str] = None,
        seed: int = 0,
        reset: bool = True,
    ) -> "NSRScalableGPU":
        if reset:
            self.W_RR.fill(0.0)
        arr = self._triples_arr if triples is None else np.asarray(triples, dtype=np.int32)
        if len(arr) > 0:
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
            s_key, s_rel = s_key[keep], np.ascontiguousarray(s_rel[keep], dtype=np.int32)
            is_new = np.empty(len(s_key), dtype=bool)
            is_new[0] = True
            is_new[1:] = s_key[1:] != s_key[:-1]
            starts = np.nonzero(is_new)[0].astype(np.int32)
            n_samples = len(starts)
            indptr = np.empty(n_samples + 1, dtype=np.int32)
            indptr[:-1] = starts
            indptr[-1] = len(s_rel)

            rng = np.random.default_rng(seed)
            perms = np.concatenate([
                rng.permutation(n_samples).astype(np.int32) for _ in range(max(1, int(n_passes)))
            ])
            self.W_RR = np.ascontiguousarray(self.W_RR, dtype=np.float64)
            _get_cpu_lib().wrr_online_exact_cpu(
                self.K, len(perms),
                _as_i32_p(indptr), _as_i32_p(s_rel), _as_i32_p(perms),
                float(self.cfg.delta_RR), float(self.cfg.mu_RR),
                _as_f64_p(self.W_RR),
            )
            self.W_RR = np.clip(self.W_RR, 0.0, None)
            np.fill_diagonal(self.W_RR, 0.0)

        method = self.cfg.W_RR_normalize if normalize is None else normalize
        if method == "sigmoid":
            self.W_RR = signed_sigmoid(self.W_RR, float(self.cfg.W_RR_sigmoid_k))
        elif method == "max":
            mv = float(self.W_RR.max())
            if mv > 1e-12:
                self.W_RR /= mv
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
        rp_list, val_list = [], []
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
            if wrr_indptr[-1] > 0 else torch.zeros(0, dtype=torch.int32, device=self.device)
        )
        self._d_wrr_val = (
            torch.from_numpy(np.concatenate(val_list)).to(self.device)
            if wrr_indptr[-1] > 0 else torch.zeros(0, dtype=torch.float32, device=self.device)
        )
        self._wrr_gpu_cache_key = T_thresh

    # ------------------------------------------------------------------
    # 3. Zero-Dense GPU 2-Hop C-Layer Learning (O(|T| + K^2) VRAM!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_C_layer(self) -> "NSRScalableGPU":
        dev = self.device
        N, M, K = self.N, self.M, self.K
        rule_threshold = float(self.cfg.C_rule_threshold)
        min_support = int(self.cfg.C_min_support)

        if self._d_fwd_h is None or self._d_fwd_h.numel() == 0:
            self.C_support.fill(0)
            self._d_rk_r2_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            self._d_r2_ri = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_rj = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_conf = torch.zeros(0, dtype=torch.float32, device=dev)
            return self

        # Step 1: Zero-dense exact GPU C_support (NO (N, K) matrix!)
        d_all = torch.zeros((K, K), dtype=torch.int64, device=dev)
        d_tr = torch.zeros((K, K), dtype=torch.int64, device=dev)
        rc = _get_scalable_lib().launch_c_support_scalable_device(
            N, M, K, int(self._d_nbr_cols.numel()),
            self._d_deg_ent_rel_indptr.data_ptr(),
            self._d_deg_ent_rel_ids.data_ptr(),
            self._d_deg_ent_rel_vals.data_ptr(),
            self._d_nbr_rel_indptr.data_ptr(),
            self._d_nbr_rels.data_ptr(),
            d_all.data_ptr(),
            d_tr.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_c_support_scalable_device failed: {rc}")
        d_support = d_all - d_tr
        self.C_support = d_support.cpu().numpy()
        total_paths = int(d_support.sum().item())
        active_pairs = int((d_support > 0).sum().item())

        # Step 2: Exact GPU CSR triangle intersection (chunked along r_k)
        gpu_lib = _get_gpu_lib()
        E_fwd = int(self._d_fwd_h.numel())
        bytes_per_rk = max(1, K * K * 8)
        chunk_M = max(1, min(M, int(self.cfg.cuda_hits_chunk_bytes) // bytes_per_rk))
        d_sup_f64 = d_support.to(torch.float64)
        d_sup_ok = d_support >= min_support

        rk_parts, ri_parts, rj_parts, cf_parts = [], [], [], []
        for rk_start in range(0, M, chunk_M):
            rk_end = min(M, rk_start + chunk_M)
            c_len = rk_end - rk_start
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
                raise RuntimeError(f"launch_c_hits_triangle_device failed: {rc}")

            valid_mask = (d_hits > 0) & d_sup_ok[None, :, :]
            if valid_mask.any():
                nz = torch.nonzero(valid_mask, as_tuple=False)
                l_rk, l_ri, l_rj = nz[:, 0], nz[:, 1], nz[:, 2]
                conf_f32 = (d_hits[l_rk, l_ri, l_rj].to(torch.float64) / d_sup_f64[l_ri, l_rj]).to(torch.float32)
                pm = conf_f32 >= rule_threshold
                if pm.any():
                    rk_parts.append((l_rk[pm] + rk_start).to(torch.int32))
                    ri_parts.append(l_ri[pm].to(torch.int32))
                    rj_parts.append(l_rj[pm].to(torch.int32))
                    cf_parts.append(conf_f32[pm])
            del d_hits

        if rk_parts:
            all_rk = torch.cat(rk_parts)
            all_ri = torch.cat(ri_parts)
            all_rj = torch.cat(rj_parts)
            all_cf = torch.cat(cf_parts)
            order = torch.argsort(all_rk.to(torch.float64) * 2.0 + all_cf.to(torch.float64))
            all_rk = all_rk[order]
            self._d_r2_ri = all_ri[order].contiguous()
            self._d_r2_rj = all_rj[order].contiguous()
            self._d_r2_conf = all_cf[order].contiguous()
            rk_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            torch.cumsum(torch.bincount(all_rk.to(torch.long), minlength=K).to(torch.int32), dim=0, out=rk_indptr[1:])
            self._d_rk_r2_indptr = rk_indptr
            active_rules = int(all_rk.numel())
        else:
            self._d_rk_r2_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            self._d_r2_ri = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_rj = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_conf = torch.zeros(0, dtype=torch.float32, device=dev)
            active_rules = 0

        torch.cuda.synchronize(dev)
        self.C_learning_stats = {
            "source": "scalable_gpu_zero_dense_2hop",
            "antecedent_pairs_with_support": active_pairs,
            "path_experience_samples": total_paths,
            "active_rules": active_rules,
        }
        return self

    # ------------------------------------------------------------------
    # 4. GPU Sparse-Activated 3-Hop Compositional Rule Discovery (MITM + Exact Support)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_C_3hop_layer(self) -> "NSRScalableGPU":
        dev = self.device
        M, K = self.M, self.K
        cfg = self.cfg

        if not cfg.enable_3hop or self._d_fwd_h is None or self._d_fwd_h.numel() == 0:
            self._d_rk_r3_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            self._d_r3_r1 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r2 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r3 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_conf = torch.zeros(0, dtype=torch.float32, device=dev)
            return self

        ht_cap = 1 << int(cfg.C3_ht_bits)
        ht_mask = ht_cap - 1
        # Use int64 storage (-1 == 0xFFFFFFFFFFFFFFFFULL sentinel!)
        d_ht_keys = torch.full((ht_cap,), -1, dtype=torch.int64, device=dev)
        d_ht_vals = torch.zeros((ht_cap,), dtype=torch.int64, device=dev)

        E_fwd = int(self._d_fwd_h.numel())
        stride = max(1, int(cfg.C3_edge_stride))
        deg_cap = max(1, int(cfg.C3_max_deg_cap))

        slib = _get_scalable_lib()
        rc = slib.launch_c_3hop_mitm_device(
            M, K, E_fwd, stride, deg_cap,
            self._d_nbr_indptr.data_ptr(),
            self._d_nbr_cols.data_ptr(),
            self._d_nbr_rel_indptr.data_ptr(),
            self._d_nbr_rels.data_ptr(),
            self._d_fwd_h.data_ptr(),
            self._d_fwd_t.data_ptr(),
            self._d_fwd_rel_indptr.data_ptr(),
            self._d_fwd_rels.data_ptr(),
            ht_mask,
            d_ht_keys.data_ptr(),
            d_ht_vals.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_c_3hop_mitm_device failed: {rc}")

        # Extract candidate 3-hop rules passing C3_min_hits
        min_hits_scaled = max(1, int(cfg.C3_min_hits) // stride)
        occ_mask = (d_ht_keys != -1) & (d_ht_vals >= min_hits_scaled)
        cand_keys = d_ht_keys[occ_mask].cpu().numpy().view(np.uint64)
        cand_hits = (d_ht_vals[occ_mask].cpu().numpy() * stride).astype(np.int64)
        del d_ht_keys, d_ht_vals

        if len(cand_keys) == 0:
            self._d_rk_r3_indptr = torch.zeros(K + 1, dtype=torch.int32, device=dev)
            self._d_r3_r1 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r2 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r3 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_conf = torch.zeros(0, dtype=torch.float32, device=dev)
            self.C3_learning_stats = {"candidates": 0, "active_3hop_rules": 0}
            return self

        # Unpack (rk, r1, r2, r3)
        c_rk = ((cand_keys >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.int32)
        c_r1 = ((cand_keys >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.int32)
        c_r2 = ((cand_keys >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.int32)
        c_r3 = (cand_keys & np.uint64(0xFFFF)).astype(np.int32)

        # Deduplicate antecedent triples (r1, r2, r3) to compute exact O(|E(r2)|) 3-hop support ONCE per triple!
        ant_key = (
            (c_r1.astype(np.uint64) << np.uint64(32))
            | (c_r2.astype(np.uint64) << np.uint64(16))
            | c_r3.astype(np.uint64)
        )
        uniq_ant, inv_idx = np.unique(ant_key, return_inverse=True)
        u_r1 = ((uniq_ant >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.int32)
        u_r2 = ((uniq_ant >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.int32)
        u_r3 = (uniq_ant & np.uint64(0xFFFF)).astype(np.int32)

        n_uniq = len(uniq_ant)
        d_u_r1 = torch.from_numpy(u_r1).to(dev)
        d_u_r2 = torch.from_numpy(u_r2).to(dev)
        d_u_r3 = torch.from_numpy(u_r3).to(dev)
        d_u_sup = torch.zeros(n_uniq, dtype=torch.int64, device=dev)

        rc = slib.launch_c_3hop_support_device(
            n_uniq, M,
            d_u_r1.data_ptr(), d_u_r2.data_ptr(), d_u_r3.data_ptr(),
            self._d_rel_edge_indptr.data_ptr(),
            self._d_rel_edge_u.data_ptr(),
            self._d_rel_edge_v.data_ptr(),
            self._d_deg_ent_rel_indptr.data_ptr(),
            self._d_deg_ent_rel_ids.data_ptr(),
            self._d_deg_ent_rel_vals.data_ptr(),
            d_u_sup.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_c_3hop_support_device failed: {rc}")
        torch.cuda.synchronize(dev)

        u_sup = d_u_sup.cpu().numpy()
        c_sup = u_sup[inv_idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            c_conf = np.where(c_sup > 0, np.minimum(1.0, cand_hits.astype(np.float64) / c_sup.astype(np.float64)), 0.0)

        keep = (c_sup >= int(cfg.C3_min_support)) & (c_conf >= float(cfg.C3_rule_threshold))
        f_rk, f_r1, f_r2, f_r3 = c_rk[keep], c_r1[keep], c_r2[keep], c_r3[keep]
        f_conf = (c_conf[keep] * float(cfg.C3_weight_scale)).astype(np.float32)
        f_hits, f_sup = cand_hits[keep], c_sup[keep]

        # Keep top C3_max_rules_per_rk per consequent r_k for crisp, fast inference
        per_rk: Dict[int, List[Tuple[int, int, int, float, int, int]]] = {}
        for rk, r1, r2, r3, cf, hv, sv in zip(
            f_rk.tolist(), f_r1.tolist(), f_r2.tolist(), f_r3.tolist(),
            f_conf.tolist(), f_hits.tolist(), f_sup.tolist()
        ):
            per_rk.setdefault(rk, []).append((r1, r2, r3, cf, hv, sv))

        rk_indptr = np.zeros(K + 1, dtype=np.int32)
        out_r1, out_r2, out_r3, out_cf = [], [], [], []
        self.learned_3hop_rules = []
        max_per = int(cfg.C3_max_rules_per_rk)
        for rk in range(K):
            rlist = per_rk.get(rk, [])
            if rlist:
                rlist.sort(key=lambda x: (-x[3], -x[4]))
                rlist = rlist[:max_per]
                for r1, r2, r3, cf, hv, sv in rlist:
                    out_r1.append(r1); out_r2.append(r2); out_r3.append(r3); out_cf.append(cf)
                    self.learned_3hop_rules.append((rk, r1, r2, r3, cf, hv, sv))
            rk_indptr[rk + 1] = len(out_r1)

        self._d_rk_r3_indptr = torch.from_numpy(rk_indptr).to(dev)
        self._d_r3_r1 = torch.tensor(out_r1, dtype=torch.int32, device=dev)
        self._d_r3_r2 = torch.tensor(out_r2, dtype=torch.int32, device=dev)
        self._d_r3_r3 = torch.tensor(out_r3, dtype=torch.int32, device=dev)
        self._d_r3_conf = torch.tensor(out_cf, dtype=torch.float32, device=dev)

        self.C3_learning_stats = {
            "mitm_candidates": int(len(cand_keys)),
            "unique_antecedents": int(n_uniq),
            "active_3hop_rules": int(len(out_r1)),
        }
        return self

    # ------------------------------------------------------------------
    # 5. Zero-Dense Sparse-Arena GPU Query (O(B * ht_cap) VRAM, Independent of N!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def query_batch_sparse_gpu(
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
        top_k: int = 20,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run sparse-activated GPU query returning (top_entities [B, top_k], top_scores [B, top_k]).

        Memory is O(B * ht_cap) — ZERO O(B * N) dense allocation, scaling cleanly to 10M+ entities!
        """
        self._upload_wrr_active_gpu()
        dev = self.device
        B = len(h_list)
        ht_cap = int(self.cfg.query_ht_cap)
        alpha_val = float(self.cfg.alpha if alpha is None else alpha)

        if self._d_rk_r2_indptr is None:
            self._d_rk_r2_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
            self._d_r2_ri = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_rj = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_conf = torch.zeros(0, dtype=torch.float32, device=dev)
        if self._d_rk_r3_indptr is None:
            self._d_rk_r3_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
            self._d_r3_r1 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r2 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r3 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_conf = torch.zeros(0, dtype=torch.float32, device=dev)

        d_q_h = torch.tensor(h_list, dtype=torch.int32, device=dev)
        d_q_r = torch.tensor(r_list, dtype=torch.int32, device=dev)
        d_keys = torch.full((B, ht_cap), -1, dtype=torch.int32, device=dev)
        d_vals = torch.zeros((B, ht_cap), dtype=torch.float32, device=dev)
        c_keys = torch.full((B, ht_cap), -1, dtype=torch.int32, device=dev)
        c_vals = torch.zeros((B, ht_cap), dtype=torch.float32, device=dev)

        rc = _get_scalable_lib().launch_query_sparse_arena_device(
            B, self.K, ht_cap,
            d_q_h.data_ptr(), d_q_r.data_ptr(),
            1 if (use_WRR and self.cfg.use_rr_recurrence) else 0,
            1 if use_2hop else 0,
            1 if use_3hop else 0,
            float(top_rules_fraction),
            self._d_wrr_indptr.data_ptr(),
            self._d_wrr_rp.data_ptr(),
            self._d_wrr_val.data_ptr(),
            self._d_rk_r2_indptr.data_ptr(),
            self._d_r2_ri.data_ptr(),
            self._d_r2_rj.data_ptr(),
            self._d_r2_conf.data_ptr(),
            self._d_rk_r3_indptr.data_ptr(),
            self._d_r3_r1.data_ptr(),
            self._d_r3_r2.data_ptr(),
            self._d_r3_r3.data_ptr(),
            self._d_r3_conf.data_ptr(),
            self._d_ent_rel_indptr.data_ptr(),
            self._d_ent_rel_ids.data_ptr(),
            self._d_ent_rel_tgt_indptr.data_ptr(),
            self._d_ent_rel_tgts.data_ptr(),
            d_keys.data_ptr(), d_vals.data_ptr(),
            c_keys.data_ptr(), c_vals.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_query_sparse_arena_device failed: {rc}")

        # Merge direct + comp arenas cleanly per query (sparse: only occupied slots!)
        # For max/add across two hash arenas of capacity ht_cap:
        # Concatenate both arenas (B, 2*ht_cap) if top_k extraction, or exact merge for dicts!
        if agg_mode == "max":
            all_k = torch.cat([d_keys, c_keys], dim=1)
            all_v = torch.cat([d_vals, c_vals], dim=1)
            # Note: an entity could appear in both d_keys and c_keys; keep max!
            # For top-k on sparse arena, sort by (key) or pick unique top_k
            k_sel = min(top_k, 2 * ht_cap)
            top_v, top_i = torch.topk(all_v, k=k_sel, dim=1)
            top_k_ents = torch.gather(all_k, 1, top_i)
            return top_k_ents, top_v
        else:
            # Exact dict merge when agg_mode == "add"
            k_sel = min(top_k, ht_cap)
            out_e = torch.full((B, k_sel), -1, dtype=torch.int32)
            out_s = torch.zeros((B, k_sel), dtype=torch.float32)
            dk_cpu, dv_cpu = d_keys.cpu().numpy(), d_vals.cpu().numpy()
            ck_cpu, cv_cpu = c_keys.cpu().numpy(), c_vals.cpu().numpy()
            for bi in range(B):
                merged: Dict[int, float] = {}
                dm = dk_cpu[bi] >= 0
                for e_id, sc in zip(dk_cpu[bi, dm].tolist(), dv_cpu[bi, dm].tolist()):
                    merged[e_id] = sc
                cm = ck_cpu[bi] >= 0
                for e_id, sc in zip(ck_cpu[bi, cm].tolist(), cv_cpu[bi, cm].tolist()):
                    merged[e_id] = merged.get(e_id, 0.0) + alpha_val * sc
                top_items = sorted(merged.items(), key=lambda x: -x[1])[:k_sel]
                for j, (e_id, sc) in enumerate(top_items):
                    out_e[bi, j] = e_id
                    out_s[bi, j] = sc
            return out_e.to(dev), out_s.to(dev)

    @torch.no_grad()
    def query_batch_dicts_gpu(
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
        """Exact sparse dict readout from GPU hash arenas (for verification & filtered eval)."""
        self._upload_wrr_active_gpu()
        dev = self.device
        B = len(h_list)
        ht_cap = int(self.cfg.query_ht_cap)
        alpha_val = float(self.cfg.alpha if alpha is None else alpha)

        if self._d_rk_r2_indptr is None:
            self._d_rk_r2_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
            self._d_r2_ri = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_rj = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r2_conf = torch.zeros(0, dtype=torch.float32, device=dev)
        if self._d_rk_r3_indptr is None:
            self._d_rk_r3_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
            self._d_r3_r1 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r2 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_r3 = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_r3_conf = torch.zeros(0, dtype=torch.float32, device=dev)

        d_q_h = torch.tensor(h_list, dtype=torch.int32, device=dev)
        d_q_r = torch.tensor(r_list, dtype=torch.int32, device=dev)
        d_keys = torch.full((B, ht_cap), -1, dtype=torch.int32, device=dev)
        d_vals = torch.zeros((B, ht_cap), dtype=torch.float32, device=dev)
        c_keys = torch.full((B, ht_cap), -1, dtype=torch.int32, device=dev)
        c_vals = torch.zeros((B, ht_cap), dtype=torch.float32, device=dev)

        rc = _get_scalable_lib().launch_query_sparse_arena_device(
            B, self.K, ht_cap,
            d_q_h.data_ptr(), d_q_r.data_ptr(),
            1 if (use_WRR and self.cfg.use_rr_recurrence) else 0,
            1 if use_2hop else 0,
            1 if use_3hop else 0,
            float(top_rules_fraction),
            self._d_wrr_indptr.data_ptr(),
            self._d_wrr_rp.data_ptr(),
            self._d_wrr_val.data_ptr(),
            self._d_rk_r2_indptr.data_ptr(),
            self._d_r2_ri.data_ptr(),
            self._d_r2_rj.data_ptr(),
            self._d_r2_conf.data_ptr(),
            self._d_rk_r3_indptr.data_ptr(),
            self._d_r3_r1.data_ptr(),
            self._d_r3_r2.data_ptr(),
            self._d_r3_r3.data_ptr(),
            self._d_r3_conf.data_ptr(),
            self._d_ent_rel_indptr.data_ptr(),
            self._d_ent_rel_ids.data_ptr(),
            self._d_ent_rel_tgt_indptr.data_ptr(),
            self._d_ent_rel_tgts.data_ptr(),
            d_keys.data_ptr(), d_vals.data_ptr(),
            c_keys.data_ptr(), c_vals.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_query_sparse_arena_device failed: {rc}")

        dk_cpu, dv_cpu = d_keys.cpu().numpy(), d_vals.cpu().numpy()
        ck_cpu, cv_cpu = c_keys.cpu().numpy(), c_vals.cpu().numpy()
        results: List[Dict[int, float]] = []
        for bi in range(B):
            merged: Dict[int, float] = {}
            dm = dk_cpu[bi] >= 0
            for e_id, sc in zip(dk_cpu[bi, dm].tolist(), dv_cpu[bi, dm].tolist()):
                merged[e_id] = sc
            cm = ck_cpu[bi] >= 0
            if agg_mode == "max":
                for e_id, sc in zip(ck_cpu[bi, cm].tolist(), cv_cpu[bi, cm].tolist()):
                    if sc > merged.get(e_id, 0.0):
                        merged[e_id] = sc
            else:
                for e_id, sc in zip(ck_cpu[bi, cm].tolist(), cv_cpu[bi, cm].tolist()):
                    merged[e_id] = merged.get(e_id, 0.0) + alpha_val * sc
            results.append(merged)
        return results
