#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <omp.h>

// ============================================================================
// 1. Exact Online W_RR Hebbian/Oja via Lazy Row/Col Scaling (CPU, float64)
//    Mathematically identical to NSR_Dynamic / NSR_Simplified _learn_WRR_online
//    Complexity: O(sum |S|^2) instead of O(N_samples * K^2) -> up to 4000x faster
// ============================================================================
extern "C" int wrr_online_exact_cpu(
    int32_t K,
    int32_t n_perm,
    const int32_t* sample_indptr,
    const int32_t* sample_rels,
    const int32_t* perm,
    double delta,
    double mu,
    double* W_out // K * K, row-major, initialized to initial W_RR
) {
    if (K <= 0 || n_perm <= 0) return 0;

    const double q = 1.0 - mu;
    const double q2 = 1.0 - 2.0 * mu;

    // Special fallback when q == 0 (mu == 1.0): direct O(|S| * K) update
    if (fabs(q) < 1e-12) {
        std::vector<uint8_t> in_s(K, 0);
        for (int32_t p = 0; p < n_perm; ++p) {
            int32_t s = perm[p];
            int32_t beg = sample_indptr[s];
            int32_t end = sample_indptr[s + 1];
            if (beg == end) continue;
            for (int32_t idx = beg; idx < end; ++idx) in_s[sample_rels[idx]] = 1;
            for (int32_t idx = beg; idx < end; ++idx) {
                int32_t r = sample_rels[idx];
                double* row = W_out + (size_t)r * K;
                for (int32_t j = 0; j < K; ++j) {
                    if (!in_s[j]) {
                        row[j] *= q;
                        W_out[(size_t)j * K + r] *= q;
                    }
                }
            }
            for (int32_t a = beg; a < end; ++a) {
                int32_t ri = sample_rels[a];
                for (int32_t b = beg; b < end; ++b) {
                    int32_t rj = sample_rels[b];
                    W_out[(size_t)ri * K + rj] = W_out[(size_t)ri * K + rj] * q2 + delta;
                }
            }
            for (int32_t idx = beg; idx < end; ++idx) in_s[sample_rels[idx]] = 0;
        }
        return 0;
    }

    std::vector<double> scale(K, 1.0);
    const double ratio = q2 / (q * q);
    const double flush_thresh = 1e-100;

    auto flush_rel = [&](int32_t r) {
        double sr = scale[r];
        if (sr == 1.0) return;
        double* row = W_out + (size_t)r * K;
        for (int32_t j = 0; j < K; ++j) {
            if (j != r) {
                row[j] *= sr;
                W_out[(size_t)j * K + r] *= sr;
            }
        }
        scale[r] = 1.0;
    };

    for (int32_t p = 0; p < n_perm; ++p) {
        int32_t s = perm[p];
        int32_t beg = sample_indptr[s];
        int32_t end = sample_indptr[s + 1];
        int32_t len = end - beg;
        if (len == 0) continue;

        if (len == 1) {
            int32_t r = sample_rels[beg];
            scale[r] *= q;
            if (fabs(scale[r]) < flush_thresh) {
                flush_rel(r);
            }
            continue;
        }

        // Multi-relation sample: flush any tiny scales first
        for (int32_t idx = beg; idx < end; ++idx) {
            int32_t r = sample_rels[idx];
            if (fabs(scale[r]) < flush_thresh) {
                flush_rel(r);
            }
        }
        for (int32_t idx = beg; idx < end; ++idx) {
            scale[sample_rels[idx]] *= q;
        }
        for (int32_t a = beg; a < end; ++a) {
            int32_t ri = sample_rels[a];
            double* row = W_out + (size_t)ri * K;
            double delta_over_si = delta / scale[ri];
            for (int32_t b = beg; b < end; ++b) {
                if (a == b) continue;
                int32_t rj = sample_rels[b];
                row[rj] = row[rj] * ratio + delta_over_si / scale[rj];
            }
        }
    }

    // Materialize final W_out
    for (int32_t i = 0; i < K; ++i) {
        double si = scale[i];
        double* row = W_out + (size_t)i * K;
        for (int32_t j = 0; j < K; ++j) {
            row[j] *= si * scale[j];
        }
        row[i] = 0.0;
    }
    return 0;
}

// ============================================================================
// 2. Exact C-Layer Hits via Warp-Cooperative CSR Triangle Intersection (CUDA)
//    Mathematically identical to _learn_C_layer_matrix / _learn_C_layer_count
//    Memory: O(|E| + chunk_M * K^2) instead of O(nnz(A_i @ A_j)) (~98 GB on YAGO)
// ============================================================================
__device__ __forceinline__ int32_t binary_search_csr(
    const int32_t* arr, int32_t len, int32_t target
) {
    int32_t lo = 0;
    int32_t hi = len;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t val = arr[mid];
        if (val < target) {
            lo = mid + 1;
        } else if (val > target) {
            hi = mid;
        } else {
            return mid;
        }
    }
    return -1;
}

__global__ void c_hits_triangle_kernel(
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

        // Check if this edge has any r_k in [rk_start, rk_end)
        bool has_rk = false;
        if (rk_start == 0 && rk_end == M) {
            has_rk = (f_beg < f_end);
        } else {
            for (int32_t fk = f_beg; fk < f_end; ++fk) {
                int32_t rk = fwd_rels[fk];
                if (rk >= rk_start && rk < rk_end) {
                    has_rk = true;
                    break;
                }
            }
        }
        if (!has_rk) continue;

        const int32_t h = fwd_h[e];
        const int32_t t = fwd_t[e];
        const int32_t h_beg = nbr_indptr[h];
        const int32_t h_end = nbr_indptr[h + 1];
        const int32_t t_beg = nbr_indptr[t];
        const int32_t t_end = nbr_indptr[t + 1];
        const int32_t dh = h_end - h_beg;
        const int32_t dt = t_end - t_beg;
        if (dh == 0 || dt == 0) continue;

        const bool h_is_small = (dh <= dt);
        const int32_t small_beg = h_is_small ? h_beg : t_beg;
        const int32_t small_len = h_is_small ? dh : dt;
        const int32_t large_beg = h_is_small ? t_beg : h_beg;
        const int32_t large_len = h_is_small ? dt : dh;

        const int32_t* small_cols = nbr_cols + small_beg;
        const int32_t* large_cols = nbr_cols + large_beg;

        // Quick range overlap check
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

extern "C" int c_hits_triangle_cuda(
    int32_t N,
    int32_t M,
    int32_t K,
    int32_t E_dir,
    int32_t nnz_dir,
    const int32_t* h_nbr_indptr,
    const int32_t* h_nbr_cols,
    const int32_t* h_nbr_rel_indptr,
    const int32_t* h_nbr_rels,
    int32_t E_fwd,
    int32_t nnz_fwd,
    const int32_t* h_fwd_h,
    const int32_t* h_fwd_t,
    const int32_t* h_fwd_rel_indptr,
    const int32_t* h_fwd_rels,
    int32_t rk_start,
    int32_t rk_end,
    uint64_t* h_hits_out
) {
    if (E_fwd <= 0 || rk_end <= rk_start) return 0;

    int32_t* d_nbr_indptr = nullptr;
    int32_t* d_nbr_cols = nullptr;
    int32_t* d_nbr_rel_indptr = nullptr;
    int32_t* d_nbr_rels = nullptr;
    int32_t* d_fwd_h = nullptr;
    int32_t* d_fwd_t = nullptr;
    int32_t* d_fwd_rel_indptr = nullptr;
    int32_t* d_fwd_rels = nullptr;
    unsigned long long* d_hits_out = nullptr;

    const size_t chunk_M = (size_t)(rk_end - rk_start);
    const size_t hits_bytes = chunk_M * (size_t)K * (size_t)K * sizeof(unsigned long long);

    cudaError_t err = cudaSuccess;
    #define CUDA_CHECK(call) do { err = (call); if (err != cudaSuccess) goto cleanup; } while (0)

    CUDA_CHECK(cudaMalloc(&d_nbr_indptr, (size_t)(N + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nbr_cols, (size_t)E_dir * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nbr_rel_indptr, (size_t)(E_dir + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nbr_rels, (size_t)nnz_dir * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fwd_h, (size_t)E_fwd * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fwd_t, (size_t)E_fwd * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fwd_rel_indptr, (size_t)(E_fwd + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fwd_rels, (size_t)nnz_fwd * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hits_out, hits_bytes));

    CUDA_CHECK(cudaMemcpy(d_nbr_indptr, h_nbr_indptr, (size_t)(N + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nbr_cols, h_nbr_cols, (size_t)E_dir * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nbr_rel_indptr, h_nbr_rel_indptr, (size_t)(E_dir + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nbr_rels, h_nbr_rels, (size_t)nnz_dir * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fwd_h, h_fwd_h, (size_t)E_fwd * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fwd_t, h_fwd_t, (size_t)E_fwd * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fwd_rel_indptr, h_fwd_rel_indptr, (size_t)(E_fwd + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fwd_rels, h_fwd_rels, (size_t)nnz_fwd * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hits_out, 0, hits_bytes));

    {
        const int threads = 256; // 8 warps per block
        const int warps_per_block = threads / 32;
        int blocks = (E_fwd + warps_per_block - 1) / warps_per_block;
        if (blocks > 65535) blocks = 65535;
        if (blocks < 1) blocks = 1;

        c_hits_triangle_kernel<<<blocks, threads>>>(
            M, K, E_fwd,
            d_nbr_indptr, d_nbr_cols, d_nbr_rel_indptr, d_nbr_rels,
            d_fwd_h, d_fwd_t, d_fwd_rel_indptr, d_fwd_rels,
            rk_start, rk_end,
            d_hits_out
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaMemcpy(h_hits_out, d_hits_out, hits_bytes, cudaMemcpyDeviceToHost));

cleanup:
    if (d_nbr_indptr) cudaFree(d_nbr_indptr);
    if (d_nbr_cols) cudaFree(d_nbr_cols);
    if (d_nbr_rel_indptr) cudaFree(d_nbr_rel_indptr);
    if (d_nbr_rels) cudaFree(d_nbr_rels);
    if (d_fwd_h) cudaFree(d_fwd_h);
    if (d_fwd_t) cudaFree(d_fwd_t);
    if (d_fwd_rel_indptr) cudaFree(d_fwd_rel_indptr);
    if (d_fwd_rels) cudaFree(d_fwd_rels);
    if (d_hits_out) cudaFree(d_hits_out);
    #undef CUDA_CHECK
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 2b. CPU OpenMP fallback for CSR Triangle Intersection
// ============================================================================
static inline int32_t binary_search_cpu(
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

extern "C" int c_hits_triangle_cpu(
    int32_t N,
    int32_t M,
    int32_t K,
    const int32_t* nbr_indptr,
    const int32_t* nbr_cols,
    const int32_t* nbr_rel_indptr,
    const int32_t* nbr_rels,
    int32_t E_fwd,
    const int32_t* fwd_h,
    const int32_t* fwd_t,
    const int32_t* fwd_rel_indptr,
    const int32_t* fwd_rels,
    int32_t rk_start,
    int32_t rk_end,
    uint64_t* hits_out
) {
    if (E_fwd <= 0 || rk_end <= rk_start) return 0;
    const size_t chunk_M = (size_t)(rk_end - rk_start);
    const size_t KK = (size_t)K * (size_t)K;
    memset(hits_out, 0, chunk_M * KK * sizeof(uint64_t));

    #pragma omp parallel for schedule(dynamic, 256)
    for (int32_t e = 0; e < E_fwd; ++e) {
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

        auto record_match = [&](int32_t slot_h, int32_t slot_t) {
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
                            #pragma omp atomic
                            hits_out[(size_t)(rk - rk_start) * KK + pair_off] += 1ULL;
                        }
                    }
                }
            }
        };

        if (dh > 8 * dt) {
            for (int32_t j = 0; j < dt; ++j) {
                int32_t pos = binary_search_cpu(nbr_cols + h_beg, dh, nbr_cols[t_beg + j]);
                if (pos >= 0) record_match(h_beg + pos, t_beg + j);
            }
        } else if (dt > 8 * dh) {
            for (int32_t i = 0; i < dh; ++i) {
                int32_t pos = binary_search_cpu(nbr_cols + t_beg, dt, nbr_cols[h_beg + i]);
                if (pos >= 0) record_match(h_beg + i, t_beg + pos);
            }
        } else {
            int32_t i = h_beg, j = t_beg;
            while (i < h_end && j < t_end) {
                int32_t vh = nbr_cols[i], vt = nbr_cols[j];
                if (vh < vt) ++i;
                else if (vh > vt) ++j;
                else {
                    record_match(i, j);
                    ++i; ++j;
                }
            }
        }
    }
    return 0;
}

// ============================================================================
// 3. Exact Order-Preserving Online EMA C-Layer Learning (CPU OpenMP + Lazy Scale)
//    Mathematically identical to NSR_Simplified / NSR_Dynamic _learn_C_layer_online
//    with C_hebbian_mode="ema" (preserves exact h -> x -> t sequential order per (r_i, r_j))
// ============================================================================
extern "C" int c_online_ema_dense_cpu(
    int32_t N,
    int32_t M,
    int32_t K,
    int32_t n_passes,
    double delta_C,
    // Per-relation CSR: for relation r in [0, K), active edges (u -> v) sorted by (u, v)
    const int32_t* rel_row_indptr, // K * (N + 1)
    const int32_t* rel_cols,
    // Active heads per relation r: rel_heads_indptr[K+1], rel_heads[...]
    const int32_t* rel_heads_indptr,
    const int32_t* rel_heads,
    // Forward edge lookup CSR: fwd_adj_indptr[N+1], fwd_adj_cols, fwd_adj_rel_indptr, fwd_adj_rels
    const int32_t* fwd_adj_indptr,
    const int32_t* fwd_adj_cols,
    const int32_t* fwd_adj_rel_indptr,
    const int32_t* fwd_adj_rels,
    // Outputs (dense K x K x K layout: [r_k, r_i, r_j])
    float* W_dense_out,
    int64_t* C_support_out,
    int64_t* C_hit_dense_out
) {
    const double q = 1.0 - delta_C;
    const size_t KK = (size_t)K * (size_t)K;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t pair_idx = 0; pair_idx < K * K; ++pair_idx) {
        const int32_t r_i = pair_idx / K;
        const int32_t r_j = pair_idx % K;

        const int32_t h_list_beg = rel_heads_indptr[r_i];
        const int32_t h_list_end = rel_heads_indptr[r_i + 1];
        if (h_list_beg == h_list_end) continue;
        if (rel_heads_indptr[r_j] == rel_heads_indptr[r_j + 1]) continue;

        const int32_t* ri_indptr = rel_row_indptr + (size_t)r_i * (size_t)(N + 1);
        const int32_t* rj_indptr = rel_row_indptr + (size_t)r_j * (size_t)(N + 1);

        std::vector<double> w_buf(M, 0.0);
        std::vector<int64_t> hit_buf(M, 0);
        int64_t support = 0;
        double scale = 1.0;

        for (int32_t pass_idx = 0; pass_idx < n_passes; ++pass_idx) {
            const bool count_stats = (pass_idx == 0);
            for (int32_t hi = h_list_beg; hi < h_list_end; ++hi) {
                const int32_t h = rel_heads[hi];
                const int32_t x_beg = ri_indptr[h];
                const int32_t x_end = ri_indptr[h + 1];

                const int32_t fh_beg = fwd_adj_indptr[h];
                const int32_t fh_end = fwd_adj_indptr[h + 1];
                const int32_t fh_len = fh_end - fh_beg;
                const int32_t* fh_cols = fwd_adj_cols + fh_beg;

                for (int32_t xi = x_beg; xi < x_end; ++xi) {
                    const int32_t x = rel_cols[xi];
                    const int32_t t_beg = rj_indptr[x];
                    const int32_t t_end = rj_indptr[x + 1];
                    for (int32_t ti = t_beg; ti < t_end; ++ti) {
                        const int32_t t = rel_cols[ti];
                        if (t == h) continue;

                        if (count_stats) ++support;

                        if (q > 1e-12) {
                            scale *= q;
                            if (scale < 1e-100) {
                                for (int32_t rk = 0; rk < M; ++rk) w_buf[rk] *= scale;
                                scale = 1.0;
                            }
                            if (fh_len > 0) {
                                int32_t pos = binary_search_cpu(fh_cols, fh_len, t);
                                if (pos >= 0) {
                                    const int32_t slot = fh_beg + pos;
                                    const int32_t r_beg = fwd_adj_rel_indptr[slot];
                                    const int32_t r_end = fwd_adj_rel_indptr[slot + 1];
                                    const double add_val = delta_C / scale;
                                    for (int32_t rp = r_beg; rp < r_end; ++rp) {
                                        int32_t rk = fwd_adj_rels[rp];
                                        w_buf[rk] += add_val;
                                        if (count_stats) hit_buf[rk] += 1;
                                    }
                                }
                            }
                        } else {
                            // delta_C == 1.0
                            for (int32_t rk = 0; rk < M; ++rk) w_buf[rk] = 0.0;
                            if (fh_len > 0) {
                                int32_t pos = binary_search_cpu(fh_cols, fh_len, t);
                                if (pos >= 0) {
                                    const int32_t slot = fh_beg + pos;
                                    const int32_t r_beg = fwd_adj_rel_indptr[slot];
                                    const int32_t r_end = fwd_adj_rel_indptr[slot + 1];
                                    for (int32_t rp = r_beg; rp < r_end; ++rp) {
                                        int32_t rk = fwd_adj_rels[rp];
                                        w_buf[rk] = 1.0;
                                        if (count_stats) hit_buf[rk] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (support > 0) {
            C_support_out[pair_idx] = support;
            for (int32_t rk = 0; rk < M; ++rk) {
                double val = w_buf[rk] * scale;
                if (val < 0.0) val = 0.0;
                if (val > 1.0) val = 1.0;
                W_dense_out[(size_t)rk * KK + pair_idx] = (float)val;
                C_hit_dense_out[(size_t)rk * KK + pair_idx] = hit_buf[rk];
            }
        }
    }
    return 0;
}

// ============================================================================
// 4. Fast C++ CSR Single Query for Compositional Rules (_query_with_C)
//    Given query (h, r_k), computes max path confidence over all active rules
//    for r_k whose r_i is active at h. Exact match to NSR_Simplified.
// ============================================================================
extern "C" int query_comp_single_cpu(
    int32_t N,
    int32_t h,
    // Rules for this r_k grouped by r_i:
    // n_active_ri rules matching h's outgoing relations
    int32_t n_rules,
    const int32_t* rule_ri,
    const int32_t* rule_rj,
    const double* rule_conf,
    // Directed no-self adjacency CSR indexed by (u * K + r)
    int32_t K,
    const int32_t* ur_indptr, // size N * K + 1
    const int32_t* ur_cols,
    // Workspace (size N, zeroed before/after via touched list)
    double* score_buf,
    int32_t* touched_out
) {
    int32_t n_touched = 0;
    const size_t h_base = (size_t)h * (size_t)K;

    for (int32_t idx = 0; idx < n_rules; ++idx) {
        const int32_t ri = rule_ri[idx];
        const int32_t rj = rule_rj[idx];
        const double conf = rule_conf[idx];
        const int32_t x_beg = ur_indptr[h_base + ri];
        const int32_t x_end = ur_indptr[h_base + ri + 1];
        if (x_beg == x_end) continue;

        for (int32_t xi = x_beg; xi < x_end; ++xi) {
            const int32_t x = ur_cols[xi];
            const size_t x_key = (size_t)x * (size_t)K + (size_t)rj;
            const int32_t t_beg = ur_indptr[x_key];
            const int32_t t_end = ur_indptr[x_key + 1];
            for (int32_t ti = t_beg; ti < t_end; ++ti) {
                const int32_t t = ur_cols[ti];
                if (t == h) continue;
                double cur = score_buf[t];
                if (cur == 0.0) {
                    touched_out[n_touched++] = t;
                    score_buf[t] = conf;
                } else if (conf > cur) {
                    score_buf[t] = conf;
                }
            }
        }
    }
    return n_touched;
}
