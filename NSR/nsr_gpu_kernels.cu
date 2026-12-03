#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Device Helpers
// ============================================================================
__device__ __forceinline__ int32_t binary_search_csr(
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

// Atomic max for non-negative float32 values (standard IEEE754 positive float ordering == int32 ordering!)
__device__ __forceinline__ void atomicMaxNonNegFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int val_i = __float_as_int(val);
    if (*addr_i < val_i) {
        atomicMax(addr_i, val_i);
    }
}

// ============================================================================
// 1. GPU-Resident Warp-Cooperative CSR Triangle Intersection Kernel
//    Operates directly on PyTorch CUDA device pointers (ZERO H2D/D2H copies!)
// ============================================================================
__global__ void c_hits_triangle_device_kernel(
    int32_t M,
    int32_t K,
    int32_t E_fwd,
    const int32_t* __restrict__ nbr_indptr,
    const int32_t* __restrict__ nbr_cols,
    const int32_t* __restrict__ nbr_rel_indptr,
    const int32_t* __restrict__ nbr_rels,
    const int32_t* __restrict__ fwd_h,
    const int32_t* __restrict__ fwd_t,
    const int32_t* __restrict__ fwd_rel_indptr,
    const int32_t* __restrict__ fwd_rels,
    int32_t rk_start,
    int32_t rk_end,
    unsigned long long* __restrict__ hits_out
) {
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t total_warps = (gridDim.x * blockDim.x) >> 5;
    const size_t KK = (size_t)K * (size_t)K;

    for (int32_t e = warp_id; e < E_fwd; e += total_warps) {
        const int32_t f_beg = fwd_rel_indptr[e];
        const int32_t f_end = fwd_rel_indptr[e + 1];

        bool has_rk = (rk_start == 0 && rk_end == M && f_beg < f_end);
        if (!has_rk) {
            for (int32_t fk = f_beg; fk < f_end; ++fk) {
                int32_t rk = fwd_rels[fk];
                if (rk >= rk_start && rk < rk_end) { has_rk = true; break; }
            }
        }
        if (!has_rk) continue;

        const int32_t h = fwd_h[e];
        const int32_t t = fwd_t[e];
        const int32_t h_beg = nbr_indptr[h], h_end = nbr_indptr[h + 1];
        const int32_t t_beg = nbr_indptr[t], t_end = nbr_indptr[t + 1];
        const int32_t dh = h_end - h_beg, dt = t_end - t_beg;
        if (dh == 0 || dt == 0) continue;

        const bool h_is_small = (dh <= dt);
        const int32_t small_beg = h_is_small ? h_beg : t_beg;
        const int32_t small_len = h_is_small ? dh : dt;
        const int32_t large_beg = h_is_small ? t_beg : h_beg;
        const int32_t large_len = h_is_small ? dt : dh;

        const int32_t* small_cols = nbr_cols + small_beg;
        const int32_t* large_cols = nbr_cols + large_beg;

        if (small_cols[small_len - 1] < large_cols[0] ||
            large_cols[large_len - 1] < small_cols[0]) {
            continue;
        }

        for (int32_t idx = lane; idx < small_len; idx += 32) {
            const int32_t x = small_cols[idx];
            const int32_t pos = binary_search_csr(large_cols, large_len, x);
            if (pos >= 0) {
                const int32_t slot_h = h_is_small ? (small_beg + idx) : (large_beg + pos);
                const int32_t slot_t = h_is_small ? (large_beg + pos) : (small_beg + idx);

                const int32_t ri_beg = nbr_rel_indptr[slot_h];
                const int32_t ri_end = nbr_rel_indptr[slot_h + 1];
                const int32_t rj_beg = nbr_rel_indptr[slot_t];
                const int32_t rj_end = nbr_rel_indptr[slot_t + 1];

                for (int32_t p_i = ri_beg; p_i < ri_end; ++p_i) {
                    const int32_t ri = nbr_rels[p_i];
                    const size_t ri_off = (size_t)ri * (size_t)K;
                    for (int32_t p_j = rj_beg; p_j < rj_end; ++p_j) {
                        const int32_t r_inv_j = nbr_rels[p_j];
                        const int32_t rj = (r_inv_j < M) ? (r_inv_j + M) : (r_inv_j - M);
                        const size_t pair_off = ri_off + (size_t)rj;
                        for (int32_t fk = f_beg; fk < f_end; ++fk) {
                            const int32_t rk = fwd_rels[fk];
                            if (rk >= rk_start && rk < rk_end) {
                                atomicAdd(
                                    &hits_out[(size_t)(rk - rk_start) * KK + pair_off],
                                    1ULL
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

extern "C" int launch_c_hits_triangle_device(
    int32_t M,
    int32_t K,
    int32_t E_fwd,
    const int32_t* d_nbr_indptr,
    const int32_t* d_nbr_cols,
    const int32_t* d_nbr_rel_indptr,
    const int32_t* d_nbr_rels,
    const int32_t* d_fwd_h,
    const int32_t* d_fwd_t,
    const int32_t* d_fwd_rel_indptr,
    const int32_t* d_fwd_rels,
    int32_t rk_start,
    int32_t rk_end,
    uint64_t* d_hits_out
) {
    if (E_fwd <= 0 || rk_end <= rk_start) return 0;
    const int threads = 256;
    const int warps_per_block = threads / 32;
    int blocks = (E_fwd + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535;
    if (blocks < 1) blocks = 1;

    c_hits_triangle_device_kernel<<<blocks, threads>>>(
        M, K, E_fwd,
        d_nbr_indptr, d_nbr_cols, d_nbr_rel_indptr, d_nbr_rels,
        d_fwd_h, d_fwd_t, d_fwd_rel_indptr, d_fwd_rels,
        rk_start, rk_end,
        (unsigned long long*)d_hits_out
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 2. GPU-Resident Batched Direct + W_RR + Compositional Query Kernel
//    1 CUDA block (256 threads) per query (h_b, r_b) in batch [0, B).
//    Writes exact scores_direct[B, N] and scores_comp[B, N] (float32 >= 0).
// ============================================================================
__global__ void query_direct_wrr_batch_kernel(
    int32_t B,
    int32_t N,
    int32_t K,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    int32_t use_wrr,
    const int32_t* __restrict__ wrr_indptr, // K + 1
    const int32_t* __restrict__ wrr_rp,
    const float* __restrict__ wrr_val,
    const int32_t* __restrict__ ur_indptr,  // N * K + 1 (no-self)
    const int32_t* __restrict__ ur_cols,
    float* __restrict__ out_direct          // B * N (pre-zeroed)
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const int32_t h = q_h[b];
    const int32_t r = q_r[b];
    const size_t h_base = (size_t)h * (size_t)K;
    float* row_out = out_direct + (size_t)b * (size_t)N;

    // 1) Exact direct neighbors under r (score = 1.0)
    const int32_t b0 = ur_indptr[h_base + r];
    const int32_t e0 = ur_indptr[h_base + r + 1];
    for (int32_t idx = b0 + threadIdx.x; idx < e0; idx += blockDim.x) {
        row_out[ur_cols[idx]] = 1.0f;
    }
    __syncthreads();

    // 2) Active W_RR similar relations r_p (score = max(prev, W_RR[r_p, r]))
    if (use_wrr) {
        const int32_t wb = wrr_indptr[r];
        const int32_t we = wrr_indptr[r + 1];
        for (int32_t wi = wb; wi < we; ++wi) {
            const int32_t rp = wrr_rp[wi];
            const float w = wrr_val[wi];
            const int32_t bp = ur_indptr[h_base + rp];
            const int32_t ep = ur_indptr[h_base + rp + 1];
            for (int32_t idx = bp + threadIdx.x; idx < ep; idx += blockDim.x) {
                atomicMaxNonNegFloat(&row_out[ur_cols[idx]], w);
            }
        }
    }
}

__global__ void query_comp_batch_kernel(
    int32_t B,
    int32_t N,
    int32_t K,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const int32_t* __restrict__ rk_rule_indptr, // K + 1 (rules per r_k)
    const int32_t* __restrict__ rule_ri,
    const int32_t* __restrict__ rule_rj,
    const float* __restrict__ rule_conf,
    float top_rules_fraction,
    const int32_t* __restrict__ ur_indptr,      // N * K + 1 (no-self)
    const int32_t* __restrict__ ur_cols,
    float* __restrict__ out_comp                // B * N (pre-zeroed)
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];
    const size_t h_base = (size_t)h * (size_t)K;
    float* row_out = out_comp + (size_t)b * (size_t)N;

    const int32_t r_beg_full = rk_rule_indptr[rk];
    const int32_t r_end = rk_rule_indptr[rk + 1];
    const int32_t n_total = r_end - r_beg_full;
    if (n_total <= 0) return;

    int32_t r_beg = r_beg_full;
    if (top_rules_fraction > 0.0f && top_rules_fraction < 1.0f) {
        int32_t keep = (int32_t)ceilf((float)n_total * top_rules_fraction);
        if (keep < 1) keep = 1;
        if (keep < n_total) r_beg = r_end - keep;
    }

    // Cooperative warp-level distribution over active rules for r_k:
    // Each warp picks a rule (ri, rj, conf); lanes iterate over hop-2 targets!
    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;

    for (int32_t r_idx = r_beg + warp_in_block; r_idx < r_end; r_idx += num_warps) {
        const int32_t ri = rule_ri[r_idx];
        const int32_t x_beg = ur_indptr[h_base + ri];
        const int32_t x_end = ur_indptr[h_base + ri + 1];
        if (x_beg == x_end) continue;

        const int32_t rj = rule_rj[r_idx];
        const float conf = rule_conf[r_idx];

        for (int32_t xi = x_beg; xi < x_end; ++xi) {
            const int32_t x = ur_cols[xi];
            const size_t x_key = (size_t)x * (size_t)K + (size_t)rj;
            const int32_t t_beg = ur_indptr[x_key];
            const int32_t t_end = ur_indptr[x_key + 1];
            for (int32_t ti = t_beg + lane; ti < t_end; ti += 32) {
                const int32_t t = ur_cols[ti];
                if (t != h) {
                    atomicMaxNonNegFloat(&row_out[t], conf);
                }
            }
        }
    }
}

extern "C" int launch_query_batch_device(
    int32_t B,
    int32_t N,
    int32_t K,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    int32_t use_wrr,
    int32_t use_c,
    float top_rules_fraction,
    const int32_t* d_wrr_indptr,
    const int32_t* d_wrr_rp,
    const float* d_wrr_val,
    const int32_t* d_rk_rule_indptr,
    const int32_t* d_rule_ri,
    const int32_t* d_rule_rj,
    const float* d_rule_conf,
    const int32_t* d_ur_indptr,
    const int32_t* d_ur_cols,
    float* d_out_direct,
    float* d_out_comp
) {
    if (B <= 0) return 0;
    const int threads = 256;
    query_direct_wrr_batch_kernel<<<B, threads>>>(
        B, N, K, d_q_h, d_q_r, use_wrr,
        d_wrr_indptr, d_wrr_rp, d_wrr_val,
        d_ur_indptr, d_ur_cols, d_out_direct
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    if (use_c) {
        query_comp_batch_kernel<<<B, threads>>>(
            B, N, K, d_q_h, d_q_r,
            d_rk_rule_indptr, d_rule_ri, d_rule_rj, d_rule_conf,
            top_rules_fraction,
            d_ur_indptr, d_ur_cols, d_out_comp
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}
