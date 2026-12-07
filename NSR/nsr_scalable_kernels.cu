#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Scalable GPU CSR Kernels for Massive Knowledge Graphs (1M+ entities, 10M+ edges)
// Key properties:
//   - Two-level sparse CSR (ent -> active_rels -> targets): O(N + |T|) memory,
//     completely independent of N * K!
//   - Zero dense (N, K) or (B, N) matrices anywhere in training or sparse query!
//   - Supports exact 2-hop C_support & C_hits AND sparse-activated 3-hop
//     meet-in-the-middle (MITM) rule discovery + exact O(|E(r2)|) 3-hop support.
// ============================================================================

__device__ __forceinline__ int32_t binary_search_i32(
    const int32_t* arr, int32_t len, int32_t target
) {
    int32_t lo = 0, hi = len;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t val = arr[mid];
        if (val < target) lo = mid + 1;
        else if (val > target) hi = mid;
        else return mid;
    }
    return -1;
}

__device__ __forceinline__ void atomicMaxNonNegFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int val_i = __float_as_int(val);
    if (*addr_i < val_i) {
        atomicMax(addr_i, val_i);
    }
}

// ============================================================================
// 1. Zero-Dense Exact 2-Hop C_support Kernel on GPU: O(|T|) VRAM!
//    For each entity x in [0, N):
//      out_deg(x, r) = count of t with x -(r)-> t
//      in_deg(x, r)  = out_deg(x, r_inv) (since graph encodes inverse edges!)
//      P_all[ri, rj] += in_deg(x, ri) * out_deg(x, rj)
//    And for each unique directed edge slot e = (u, v):
//      overlap[ri, rj] += 1 for all ri in rels(u->v), r_inv_j in rels(u->v)
//      with rj = inv(r_inv_j) -> exactly tr(A_i A_j)!
// ============================================================================
__global__ void c_support_all_paths_kernel(
    int32_t N,
    int32_t M,
    int32_t K,
    const int32_t* __restrict__ ent_rel_indptr, // N + 1
    const int32_t* __restrict__ ent_rel_ids,    // NNZ_ur (active directed rels of x)
    const int32_t* __restrict__ ent_rel_deg,    // NNZ_ur (out-degree of x under r, including self-loops!)
    unsigned long long* __restrict__ support_out // K * K
) {
    const int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= N) return;

    const int32_t beg = ent_rel_indptr[x];
    const int32_t end = ent_rel_indptr[x + 1];
    if (beg == end) return;

    for (int32_t a = beg; a < end; ++a) {
        // out_deg(x, r_a) == in_deg(x, inv(r_a))!
        const int32_t r_a = ent_rel_ids[a];
        const int32_t ri = (r_a < M) ? (r_a + M) : (r_a - M);
        const unsigned long long in_d = (unsigned long long)ent_rel_deg[a];
        const size_t row_off = (size_t)ri * (size_t)K;

        for (int32_t b = beg; b < end; ++b) {
            const int32_t rj = ent_rel_ids[b];
            const unsigned long long out_d = (unsigned long long)ent_rel_deg[b];
            atomicAdd(&support_out[row_off + (size_t)rj], in_d * out_d);
        }
    }
}

__global__ void c_support_trace_sub_kernel(
    int32_t E_dir,
    int32_t M,
    int32_t K,
    const int32_t* __restrict__ nbr_rel_indptr, // E_dir + 1
    const int32_t* __restrict__ nbr_rels,
    unsigned long long* __restrict__ trace_out  // K * K
) {
    const int32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_dir) return;

    const int32_t beg = nbr_rel_indptr[e];
    const int32_t end = nbr_rel_indptr[e + 1];
    for (int32_t a = beg; a < end; ++a) {
        const int32_t ri = nbr_rels[a];
        const size_t row_off = (size_t)ri * (size_t)K;
        for (int32_t b = beg; b < end; ++b) {
            const int32_t r_b = nbr_rels[b];
            const int32_t rj = (r_b < M) ? (r_b + M) : (r_b - M);
            atomicAdd(&trace_out[row_off + (size_t)rj], 1ULL);
        }
    }
}

extern "C" int launch_c_support_scalable_device(
    int32_t N,
    int32_t M,
    int32_t K,
    int32_t E_dir,
    const int32_t* d_ent_rel_indptr,
    const int32_t* d_ent_rel_ids,
    const int32_t* d_ent_rel_deg,
    const int32_t* d_nbr_rel_indptr,
    const int32_t* d_nbr_rels,
    uint64_t* d_all_paths_out,
    uint64_t* d_trace_out
) {
    const int threads = 256;
    if (N > 0) {
        int blocks = (N + threads - 1) / threads;
        c_support_all_paths_kernel<<<blocks, threads>>>(
            N, M, K,
            d_ent_rel_indptr, d_ent_rel_ids, d_ent_rel_deg,
            (unsigned long long*)d_all_paths_out
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    if (E_dir > 0) {
        int blocks = (E_dir + threads - 1) / threads;
        c_support_trace_sub_kernel<<<blocks, threads>>>(
            E_dir, M, K,
            d_nbr_rel_indptr, d_nbr_rels,
            (unsigned long long*)d_trace_out
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

// ============================================================================
// 2. Sparse Two-Level CSR GPU Query Kernel (NO dense (B, N) allocation!)
//    Each CUDA block processes 1 query (h, r_k) using a fixed-capacity
//    per-query open-addressing hash table in global workspace (size B * H_CAP),
//    completely independent of total entity count N (scales to 10M+ entities!).
//    Also supports 3-hop rules (r1, r2, r3, conf) in the same sparse arena!
// ============================================================================
__device__ __forceinline__ uint32_t hash_ent(int32_t key, uint32_t mask) {
    uint32_t x = (uint32_t)key;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = (x >> 16) ^ x;
    return x & mask;
}

__device__ __forceinline__ void ht_update_max(
    int32_t* keys,
    float* vals,
    uint32_t cap_mask,
    int32_t ent,
    float score
) {
    uint32_t slot = hash_ent(ent, cap_mask);
    for (uint32_t probe = 0; probe <= cap_mask; ++probe) {
        int32_t cur = keys[slot];
        if (cur == ent) {
            if (vals[slot] < score) {
                atomicMaxNonNegFloat(&vals[slot], score);
            }
            return;
        }
        if (cur == -1) {
            int32_t prev = atomicCAS(&keys[slot], -1, ent);
            if (prev == -1 || prev == ent) {
                if (vals[slot] < score) {
                    atomicMaxNonNegFloat(&vals[slot], score);
                }
                return;
            }
        }
        slot = (slot + 1) & cap_mask;
        if (probe > 128) return; // safety cap under extreme saturation
    }
}

__device__ __forceinline__ void ht_update_add(
    int32_t* keys,
    float* vals,
    uint32_t cap_mask,
    int32_t ent,
    float score
) {
    uint32_t slot = hash_ent(ent, cap_mask);
    for (uint32_t probe = 0; probe <= cap_mask; ++probe) {
        int32_t cur = keys[slot];
        if (cur == ent) {
            atomicAdd(&vals[slot], score);
            return;
        }
        if (cur == -1) {
            int32_t prev = atomicCAS(&keys[slot], -1, ent);
            if (prev == -1 || prev == ent) {
                atomicAdd(&vals[slot], score);
                return;
            }
        }
        slot = (slot + 1) & cap_mask;
        if (probe > 128) return;
    }
}

__device__ __forceinline__ bool lookup_ent_rel_range(
    int32_t u,
    int32_t r,
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    int32_t& out_beg,
    int32_t& out_end
) {
    const int32_t rb = ent_rel_indptr[u];
    const int32_t re = ent_rel_indptr[u + 1];
    if (rb == re) return false;
    const int32_t pos = binary_search_i32(ent_rel_ids + rb, re - rb, r);
    if (pos < 0) return false;
    const int32_t slot = rb + pos;
    out_beg = ent_rel_tgt_indptr[slot];
    out_end = ent_rel_tgt_indptr[slot + 1];
    return out_beg < out_end;
}

__device__ __forceinline__ bool lookup_ent_rel_range_warp(
    int32_t lane,
    int32_t u,
    int32_t r,
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    int32_t& out_beg,
    int32_t& out_end
) {
    int32_t b = 0, e = 0;
    if (lane == 0) {
        if (!lookup_ent_rel_range(u, r, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, b, e)) {
            b = 0;
            e = 0;
        }
    }
    out_beg = __shfl_sync(0xFFFFFFFFu, b, 0);
    out_end = __shfl_sync(0xFFFFFFFFu, e, 0);
    return out_beg < out_end;
}

template <bool SUM_COMP = false>
__global__ void query_sparse_arena_kernel(
    int32_t B,
    int32_t K,
    uint32_t ht_cap, // power of 2 (e.g. 4096 or 16384)
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    int32_t use_wrr,
    int32_t use_c2,
    int32_t use_c3,
    float top_rules_fraction,
    // W_RR active CSR
    const int32_t* __restrict__ wrr_indptr,
    const int32_t* __restrict__ wrr_rp,
    const float* __restrict__ wrr_val,
    // 2-hop rules CSR
    const int32_t* __restrict__ rk_r2_indptr,
    const int32_t* __restrict__ r2_ri,
    const int32_t* __restrict__ r2_rj,
    const float* __restrict__ r2_conf,
    // 3-hop rules CSR (optional)
    const int32_t* __restrict__ rk_r3_indptr,
    const int32_t* __restrict__ r3_r1,
    const int32_t* __restrict__ r3_r2,
    const int32_t* __restrict__ r3_r3,
    const float* __restrict__ r3_conf,
    // Two-level sparse CSR (no-self)
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
    // Separate direct and comp hash tables of size B * ht_cap
    // Pre-initialized: keys = -1, vals = 0.0f.
    // direct_keys/direct_vals may be nullptr when direct/W_RR was already evaluated by ERZ.
    int32_t* __restrict__ direct_keys,
    float* __restrict__ direct_vals,
    int32_t* __restrict__ comp_keys,
    float* __restrict__ comp_vals
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t cap_mask = ht_cap - 1;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* c_keys = comp_keys + base;
    float* c_vals = comp_vals + base;

    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;
    const int32_t global_warp = (int32_t)blockIdx.y * num_warps + warp_in_block;
    const int32_t total_warps = (int32_t)gridDim.y * num_warps;

    // 1. Direct + W_RR (only blockIdx.y == 0, skipped entirely when direct_keys == nullptr)
    if (blockIdx.y == 0 && direct_keys != nullptr && direct_vals != nullptr) {
        int32_t* d_keys = direct_keys + base;
        float* d_vals = direct_vals + base;
        int32_t b0, e0;
        if (lookup_ent_rel_range_warp(lane, h, rk, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, b0, e0)) {
            for (int32_t idx = b0 + threadIdx.x; idx < e0; idx += blockDim.x) {
                ht_update_max(d_keys, d_vals, cap_mask, ent_rel_tgts[idx], 1.0f);
            }
        }
        __syncthreads();
        if (use_wrr) {
            const int32_t wb = wrr_indptr[rk], we = wrr_indptr[rk + 1];
            for (int32_t wi = wb; wi < we; ++wi) {
                const int32_t rp = wrr_rp[wi];
                const float w = wrr_val[wi];
                int32_t bp, ep;
                if (lookup_ent_rel_range_warp(lane, h, rp, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, bp, ep)) {
                    for (int32_t idx = bp + threadIdx.x; idx < ep; idx += blockDim.x) {
                        ht_update_max(d_keys, d_vals, cap_mask, ent_rel_tgts[idx], w);
                    }
                }
            }
        }
    }

    // 2. 2-Hop Compositional Rules (multi-SM split + warp-parallel intermediate expansion)
    if (use_c2) {
        const int32_t rb_full = rk_r2_indptr[rk];
        const int32_t re = rk_r2_indptr[rk + 1];
        const int32_t n_tot = re - rb_full;
        int32_t rb = rb_full;
        if (n_tot > 0 && top_rules_fraction > 0.0f && top_rules_fraction < 1.0f) {
            int32_t keep = (int32_t)ceilf((float)n_tot * top_rules_fraction);
            if (keep < 1) keep = 1;
            if (keep < n_tot) rb = re - keep;
        }
        for (int32_t r_idx = rb + global_warp; r_idx < re; r_idx += total_warps) {
            int32_t xb, xe;
            if (!lookup_ent_rel_range_warp(lane, h, r2_ri[r_idx], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, xb, xe))
                continue;
            const int32_t rj = r2_rj[r_idx];
            const float conf = r2_conf[r_idx];
            if (xe - xb < 8) {
                for (int32_t xi = xb; xi < xe; ++xi) {
                    const int32_t x = ent_rel_tgts[xi];
                    int32_t tb, te;
                    if (!lookup_ent_rel_range_warp(lane, x, rj, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te))
                        continue;
                    for (int32_t ti = tb + lane; ti < te; ti += 32) {
                        const int32_t t = ent_rel_tgts[ti];
                        if (t != h) {
                            if constexpr (SUM_COMP) ht_update_add(c_keys, c_vals, cap_mask, t, conf);
                            else ht_update_max(c_keys, c_vals, cap_mask, t, conf);
                        }
                    }
                }
            } else {
                // 32-wide parallel lookup across intermediate entities x:
                // heavy x (>= 8 tails) are streamed warp-cooperatively; light x (< 8) run per-lane in parallel.
                for (int32_t x_base = xb; x_base < xe; x_base += 32) {
                    const int32_t xi = x_base + lane;
                    int32_t my_tb = 0, my_te = 0;
                    if (xi < xe) {
                        const int32_t x = ent_rel_tgts[xi];
                        if (!lookup_ent_rel_range(x, rj, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, my_tb, my_te)) {
                            my_tb = 0;
                            my_te = 0;
                        }
                    }
                    const int32_t my_deg = my_te - my_tb;
                    uint32_t heavy_mask = __ballot_sync(0xFFFFFFFFu, my_deg >= 8);
                    while (heavy_mask) {
                        const int32_t src_lane = __ffs(heavy_mask) - 1;
                        heavy_mask &= (heavy_mask - 1u);
                        const int32_t tb = __shfl_sync(0xFFFFFFFFu, my_tb, src_lane);
                        const int32_t te = __shfl_sync(0xFFFFFFFFu, my_te, src_lane);
                        for (int32_t ti = tb + lane; ti < te; ti += 32) {
                            const int32_t t = ent_rel_tgts[ti];
                            if (t != h) {
                                if constexpr (SUM_COMP) ht_update_add(c_keys, c_vals, cap_mask, t, conf);
                                else ht_update_max(c_keys, c_vals, cap_mask, t, conf);
                            }
                        }
                    }
                    if (my_deg > 0 && my_deg < 8) {
                        for (int32_t ti = my_tb; ti < my_te; ++ti) {
                            const int32_t t = ent_rel_tgts[ti];
                            if (t != h) {
                                if constexpr (SUM_COMP) ht_update_add(c_keys, c_vals, cap_mask, t, conf);
                                else ht_update_max(c_keys, c_vals, cap_mask, t, conf);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. 3-Hop Compositional Rules (r1 -> r2 -> r3 => rk)
    if (use_c3 && rk_r3_indptr != nullptr) {
        const int32_t rb = rk_r3_indptr[rk];
        const int32_t re = rk_r3_indptr[rk + 1];
        for (int32_t r_idx = rb + global_warp; r_idx < re; r_idx += total_warps) {
            int32_t x1b, x1e;
            if (!lookup_ent_rel_range_warp(lane, h, r3_r1[r_idx], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, x1b, x1e))
                continue;
            const int32_t r2 = r3_r2[r_idx];
            const int32_t r3 = r3_r3[r_idx];
            const float conf = r3_conf[r_idx];
            for (int32_t i1 = x1b; i1 < x1e; ++i1) {
                const int32_t x1 = ent_rel_tgts[i1];
                int32_t x2b, x2e;
                if (!lookup_ent_rel_range_warp(lane, x1, r2, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, x2b, x2e))
                    continue;
                for (int32_t i2 = x2b; i2 < x2e; ++i2) {
                    const int32_t x2 = ent_rel_tgts[i2];
                    if (x2 == h) continue;
                    int32_t tb, te;
                    if (!lookup_ent_rel_range_warp(lane, x2, r3, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te))
                        continue;
                    for (int32_t ti = tb + lane; ti < te; ti += 32) {
                        const int32_t t = ent_rel_tgts[ti];
                        if (t != h) {
                            if constexpr (SUM_COMP) ht_update_add(c_keys, c_vals, cap_mask, t, conf);
                            else ht_update_max(c_keys, c_vals, cap_mask, t, conf);
                        }
                    }
                }
            }
        }
    }
}

extern "C" int launch_query_sparse_arena_device(
    int32_t B,
    int32_t K,
    uint32_t ht_cap,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    int32_t use_wrr,
    int32_t use_c2,
    int32_t use_c3,
    float top_rules_fraction,
    const int32_t* d_wrr_indptr,
    const int32_t* d_wrr_rp,
    const float* d_wrr_val,
    const int32_t* d_rk_r2_indptr,
    const int32_t* d_r2_ri,
    const int32_t* d_r2_rj,
    const float* d_r2_conf,
    const int32_t* d_rk_r3_indptr,
    const int32_t* d_r3_r1,
    const int32_t* d_r3_r2,
    const int32_t* d_r3_r3,
    const float* d_r3_conf,
    const int32_t* d_ent_rel_indptr,
    const int32_t* d_ent_rel_ids,
    const int32_t* d_ent_rel_tgt_indptr,
    const int32_t* d_ent_rel_tgts,
    int32_t* d_direct_keys,
    float* d_direct_vals,
    int32_t* d_comp_keys,
    float* d_comp_vals
) {
    if (B <= 0) return 0;
    const int threads = 256;
    int split_k = 1;
    if (use_c2 || use_c3) {
        if (B <= 64) split_k = 8;
        else if (B <= 256) split_k = 4;
        else if (B <= 1024) split_k = 2;
    }
    dim3 grid((uint32_t)B, (uint32_t)split_k);
    query_sparse_arena_kernel<false><<<grid, threads>>>(
        B, K, ht_cap, d_q_h, d_q_r,
        use_wrr, use_c2, use_c3, top_rules_fraction,
        d_wrr_indptr, d_wrr_rp, d_wrr_val,
        d_rk_r2_indptr, d_r2_ri, d_r2_rj, d_r2_conf,
        d_rk_r3_indptr, d_r3_r1, d_r3_r2, d_r3_r3, d_r3_conf,
        d_ent_rel_indptr, d_ent_rel_ids, d_ent_rel_tgt_indptr, d_ent_rel_tgts,
        d_direct_keys, d_direct_vals, d_comp_keys, d_comp_vals
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_query_sparse_arena_sum_device(
    int32_t B,
    int32_t K,
    uint32_t ht_cap,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    int32_t use_wrr,
    int32_t use_c2,
    int32_t use_c3,
    float top_rules_fraction,
    const int32_t* d_wrr_indptr,
    const int32_t* d_wrr_rp,
    const float* d_wrr_val,
    const int32_t* d_rk_r2_indptr,
    const int32_t* d_r2_ri,
    const int32_t* d_r2_rj,
    const float* d_r2_conf,
    const int32_t* d_rk_r3_indptr,
    const int32_t* d_r3_r1,
    const int32_t* d_r3_r2,
    const int32_t* d_r3_r3,
    const float* d_r3_conf,
    const int32_t* d_ent_rel_indptr,
    const int32_t* d_ent_rel_ids,
    const int32_t* d_ent_rel_tgt_indptr,
    const int32_t* d_ent_rel_tgts,
    int32_t* d_direct_keys,
    float* d_direct_vals,
    int32_t* d_comp_keys,
    float* d_comp_vals
) {
    if (B <= 0) return 0;
    const int threads = 256;
    int split_k = 1;
    if (use_c2 || use_c3) {
        if (B <= 64) split_k = 8;
        else if (B <= 256) split_k = 4;
        else if (B <= 1024) split_k = 2;
    }
    dim3 grid((uint32_t)B, (uint32_t)split_k);
    query_sparse_arena_kernel<true><<<grid, threads>>>(
        B, K, ht_cap, d_q_h, d_q_r,
        use_wrr, use_c2, use_c3, top_rules_fraction,
        d_wrr_indptr, d_wrr_rp, d_wrr_val,
        d_rk_r2_indptr, d_r2_ri, d_r2_rj, d_r2_conf,
        d_rk_r3_indptr, d_r3_r1, d_r3_r2, d_r3_r3, d_r3_conf,
        d_ent_rel_indptr, d_ent_rel_ids, d_ent_rel_tgt_indptr, d_ent_rel_tgts,
        d_direct_keys, d_direct_vals, d_comp_keys, d_comp_vals
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 3. GPU Sparse-Activated Meet-in-the-Middle (MITM) 3-Hop Rule Discovery!
//    Discovers 3-hop closed loops h -(r1)-> x1 -(r2)-> x2 -(r3)-> t
//    closing observed forward edges (h, rk, t) using a GPU open-addressing
//    hash table over packed 64-bit rule keys ((rk, r1, r2, r3)) — NO K^4 tensor!
// ============================================================================
__device__ __forceinline__ uint64_t pack_rule4(int32_t rk, int32_t r1, int32_t r2, int32_t r3) {
    return ((uint64_t)(uint16_t)rk << 48)
         | ((uint64_t)(uint16_t)r1 << 32)
         | ((uint64_t)(uint16_t)r2 << 16)
         | ((uint64_t)(uint16_t)r3);
}

__device__ __forceinline__ uint32_t hash_u64(uint64_t x, uint32_t mask) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t)x & mask;
}

__device__ __forceinline__ void rule_ht_inc(
    unsigned long long* ht_keys,
    unsigned long long* ht_vals,
    uint32_t ht_mask,
    uint64_t key
) {
    // key == 0xFFFFFFFFFFFFFFFFULL is sentinel empty
    uint32_t slot = hash_u64(key, ht_mask);
    for (uint32_t p = 0; p < 128; ++p) {
        unsigned long long prev = atomicCAS(&ht_keys[slot], 0xFFFFFFFFFFFFFFFFULL, (unsigned long long)key);
        if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == (unsigned long long)key) {
            atomicAdd(&ht_vals[slot], 1ULL);
            return;
        }
        slot = (slot + 1) & ht_mask;
    }
}

__global__ void c_3hop_mitm_discover_kernel(
    int32_t M,
    int32_t K,
    int32_t E_fwd,
    int32_t edge_stride,     // 1 for exact full scan, >1 for uniform edge sampling on huge graphs
    int32_t max_deg_cap,     // degree cap per frontier (sparse biological gating!)
    const int32_t* __restrict__ nbr_indptr,
    const int32_t* __restrict__ nbr_cols,
    const int32_t* __restrict__ nbr_rel_indptr,
    const int32_t* __restrict__ nbr_rels,
    const int32_t* __restrict__ fwd_h,
    const int32_t* __restrict__ fwd_t,
    const int32_t* __restrict__ fwd_rel_indptr,
    const int32_t* __restrict__ fwd_rels,
    uint32_t ht_mask,
    unsigned long long* __restrict__ ht_keys,
    unsigned long long* __restrict__ ht_vals
) {
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t total_warps = (gridDim.x * blockDim.x) >> 5;

    for (int32_t e = warp_id * edge_stride; e < E_fwd; e += total_warps * edge_stride) {
        const int32_t h = fwd_h[e];
        const int32_t t = fwd_t[e];
        const int32_t f_beg = fwd_rel_indptr[e];
        const int32_t f_end = fwd_rel_indptr[e + 1];
        if (f_beg == f_end) continue;

        const int32_t h_beg = nbr_indptr[h], h_end = nbr_indptr[h + 1];
        const int32_t t_beg = nbr_indptr[t], t_end = nbr_indptr[t + 1];
        const int32_t dh = h_end - h_beg;
        const int32_t dt = t_end - t_beg;
        if (dh == 0 || dt == 0) continue;

        // Apply sparse biological degree gating on high-degree hubs
        const int32_t dh_eff = (dh > max_deg_cap) ? max_deg_cap : dh;
        const int32_t dt_eff = (dt > max_deg_cap) ? max_deg_cap : dt;
        const int32_t h_step = (dh > max_deg_cap) ? (dh / max_deg_cap) : 1;
        const int32_t t_step = (dt > max_deg_cap) ? (dt / max_deg_cap) : 1;

        // Each lane takes a subset of x1 in Adj(h) and checks connections to Adj(t)
        for (int32_t i1 = lane; i1 < dh_eff; i1 += 32) {
            const int32_t slot_h = h_beg + i1 * h_step;
            const int32_t x1 = nbr_cols[slot_h];
            if (x1 == h || x1 == t) continue;

            const int32_t x1_beg = nbr_indptr[x1], x1_end = nbr_indptr[x1 + 1];
            const int32_t dx1 = x1_end - x1_beg;
            if (dx1 == 0) continue;

            // Intersect Adj(x1) with Adj(t) (bounded by dt_eff)
            const int32_t r1_beg = nbr_rel_indptr[slot_h], r1_end = nbr_rel_indptr[slot_h + 1];

            if (dx1 <= dt_eff) {
                for (int32_t p = 0; p < dx1; ++p) {
                    const int32_t slot_x1 = x1_beg + p;
                    const int32_t x2 = nbr_cols[slot_x1];
                    if (x2 == h || x2 == t || x2 == x1) continue;
                    const int32_t pos_t = binary_search_i32(nbr_cols + t_beg, dt, x2);
                    if (pos_t >= 0) {
                        const int32_t slot_t = t_beg + pos_t;
                        const int32_t r2_beg = nbr_rel_indptr[slot_x1], r2_end = nbr_rel_indptr[slot_x1 + 1];
                        const int32_t r3_beg = nbr_rel_indptr[slot_t], r3_end = nbr_rel_indptr[slot_t + 1];

                        for (int32_t p1 = r1_beg; p1 < r1_end; ++p1) {
                            const int32_t r1 = nbr_rels[p1];
                            for (int32_t p2 = r2_beg; p2 < r2_end; ++p2) {
                                const int32_t r2 = nbr_rels[p2];
                                // Skip trivial backtrack r2 == inv(r1)
                                if (r2 == ((r1 < M) ? (r1 + M) : (r1 - M))) continue;
                                for (int32_t p3 = r3_beg; p3 < r3_end; ++p3) {
                                    const int32_t r_inv_3 = nbr_rels[p3];
                                    const int32_t r3 = (r_inv_3 < M) ? (r_inv_3 + M) : (r_inv_3 - M);
                                    if (r3 == ((r2 < M) ? (r2 + M) : (r2 - M))) continue;
                                    for (int32_t fk = f_beg; fk < f_end; ++fk) {
                                        rule_ht_inc(ht_keys, ht_vals, ht_mask, pack_rule4(fwd_rels[fk], r1, r2, r3));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (int32_t j = 0; j < dt_eff; ++j) {
                    const int32_t slot_t = t_beg + j * t_step;
                    const int32_t x2 = nbr_cols[slot_t];
                    if (x2 == h || x2 == t || x2 == x1) continue;
                    const int32_t pos_x1 = binary_search_i32(nbr_cols + x1_beg, dx1, x2);
                    if (pos_x1 >= 0) {
                        const int32_t slot_x1 = x1_beg + pos_x1;
                        const int32_t r2_beg = nbr_rel_indptr[slot_x1], r2_end = nbr_rel_indptr[slot_x1 + 1];
                        const int32_t r3_beg = nbr_rel_indptr[slot_t], r3_end = nbr_rel_indptr[slot_t + 1];

                        for (int32_t p1 = r1_beg; p1 < r1_end; ++p1) {
                            const int32_t r1 = nbr_rels[p1];
                            for (int32_t p2 = r2_beg; p2 < r2_end; ++p2) {
                                const int32_t r2 = nbr_rels[p2];
                                if (r2 == ((r1 < M) ? (r1 + M) : (r1 - M))) continue;
                                for (int32_t p3 = r3_beg; p3 < r3_end; ++p3) {
                                    const int32_t r_inv_3 = nbr_rels[p3];
                                    const int32_t r3 = (r_inv_3 < M) ? (r_inv_3 + M) : (r_inv_3 - M);
                                    if (r3 == ((r2 < M) ? (r2 + M) : (r2 - M))) continue;
                                    for (int32_t fk = f_beg; fk < f_end; ++fk) {
                                        rule_ht_inc(ht_keys, ht_vals, ht_mask, pack_rule4(fwd_rels[fk], r1, r2, r3));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Exact O(|E(r2)|) 3-Hop Support Kernel on GPU (NO A1 @ A2 @ A3!)
//    support(r1, r2, r3) = sum_{(x1, x2) in E(r2)} in_deg_{r1}(x1) * out_deg_{r3}(x2)
// ============================================================================
__global__ void c_3hop_support_kernel(
    int32_t n_cand,
    int32_t M,
    const int32_t* __restrict__ cand_r1,
    const int32_t* __restrict__ cand_r2,
    const int32_t* __restrict__ cand_r3,
    // Per-relation edge list: rel_edge_indptr[K+1], rel_edge_u, rel_edge_v
    const int32_t* __restrict__ rel_edge_indptr,
    const int32_t* __restrict__ rel_edge_u,
    const int32_t* __restrict__ rel_edge_v,
    // Two-level sparse CSR degrees: ent_rel_indptr, ent_rel_ids, ent_rel_deg
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_deg,
    uint64_t* __restrict__ support_out
) {
    const int32_t c = blockIdx.x;
    if (c >= n_cand) return;

    const int32_t r1 = cand_r1[c];
    const int32_t r1_inv = (r1 < M) ? (r1 + M) : (r1 - M);
    const int32_t r2 = cand_r2[c];
    const int32_t r3 = cand_r3[c];

    const int32_t eb = rel_edge_indptr[r2];
    const int32_t ee = rel_edge_indptr[r2 + 1];

    unsigned long long local_sum = 0;
    for (int32_t idx = eb + threadIdx.x; idx < ee; idx += blockDim.x) {
        const int32_t x1 = rel_edge_u[idx];
        const int32_t x2 = rel_edge_v[idx];

        // in_deg_{r1}(x1) == out_deg_{r1_inv}(x1)
        const int32_t b1 = ent_rel_indptr[x1], e1 = ent_rel_indptr[x1 + 1];
        const int32_t p1 = binary_search_i32(ent_rel_ids + b1, e1 - b1, r1_inv);
        if (p1 < 0) continue;
        const unsigned long long d1 = (unsigned long long)ent_rel_deg[b1 + p1];

        const int32_t b3 = ent_rel_indptr[x2], e3 = ent_rel_indptr[x2 + 1];
        const int32_t p3 = binary_search_i32(ent_rel_ids + b3, e3 - b3, r3);
        if (p3 < 0) continue;
        const unsigned long long d3 = (unsigned long long)ent_rel_deg[b3 + p3];

        local_sum += d1 * d3;
    }

    // Warp + block reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    __shared__ unsigned long long warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = local_sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        unsigned long long total = 0;
        const int n_warps = blockDim.x >> 5;
        for (int w = 0; w < n_warps; ++w) total += warp_sums[w];
        support_out[c] = total;
    }
}

extern "C" int launch_c_3hop_mitm_device(
    int32_t M,
    int32_t K,
    int32_t E_fwd,
    int32_t edge_stride,
    int32_t max_deg_cap,
    const int32_t* d_nbr_indptr,
    const int32_t* d_nbr_cols,
    const int32_t* d_nbr_rel_indptr,
    const int32_t* d_nbr_rels,
    const int32_t* d_fwd_h,
    const int32_t* d_fwd_t,
    const int32_t* d_fwd_rel_indptr,
    const int32_t* d_fwd_rels,
    uint32_t ht_mask,
    uint64_t* d_ht_keys,
    uint64_t* d_ht_vals
) {
    if (E_fwd <= 0) return 0;
    const int32_t n_edges = (E_fwd + edge_stride - 1) / edge_stride;
    const int threads = 256;
    const int warps_per_block = threads / 32;
    int blocks = (n_edges + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535;
    if (blocks < 1) blocks = 1;

    c_3hop_mitm_discover_kernel<<<blocks, threads>>>(
        M, K, E_fwd, edge_stride, max_deg_cap,
        d_nbr_indptr, d_nbr_cols, d_nbr_rel_indptr, d_nbr_rels,
        d_fwd_h, d_fwd_t, d_fwd_rel_indptr, d_fwd_rels,
        ht_mask,
        (unsigned long long*)d_ht_keys,
        (unsigned long long*)d_ht_vals
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_c_3hop_support_device(
    int32_t n_cand,
    int32_t M,
    const int32_t* d_cand_r1,
    const int32_t* d_cand_r2,
    const int32_t* d_cand_r3,
    const int32_t* d_rel_edge_indptr,
    const int32_t* d_rel_edge_u,
    const int32_t* d_rel_edge_v,
    const int32_t* d_ent_rel_indptr,
    const int32_t* d_ent_rel_ids,
    const int32_t* d_ent_rel_deg,
    uint64_t* d_support_out
) {
    if (n_cand <= 0) return 0;
    c_3hop_support_kernel<<<n_cand, 256>>>(
        n_cand, M, d_cand_r1, d_cand_r2, d_cand_r3,
        d_rel_edge_indptr, d_rel_edge_u, d_rel_edge_v,
        d_ent_rel_indptr, d_ent_rel_ids, d_ent_rel_deg,
        d_support_out
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}
