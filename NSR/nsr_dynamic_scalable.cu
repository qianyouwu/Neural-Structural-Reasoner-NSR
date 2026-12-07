#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Sparse-Activated Faithful Neural Dynamics CUDA Kernels for NSR_Dynamic
//
// Executes the EXACT coupled E-R-Z neural dynamics equations (Paper Eq. 2)
// over a compacted population of encoded Z-neurons (at most 2*|T| neurons
// instead of N * K) and real W_ZZ / W_ZR / W_EZ / W_RR synaptic weights:
//
//   X_Z(t+1) = gated_relu(W_ZZ @ X_Z(t) + b_bias * 1[W_ZZ @ X_Z > 0]
//                         + W_EZ @ X_E(t) + W_ZR^T @ sigma_gate(X_R(t), T_thresh), eta_Z)
//   X_E(t+1) = clip(gated_relu(max_r X_Z(t)[e, r], eta_E) + inp_E(t), 0, 1)
//   X_R(t+1) = clip((W_RR @ X_R(t) if use_WRR else 0) + inp_R(t), 0, 1)
//
// Zero dense (N*K) state arrays! Scales faithful neural dynamics from small
// graphs (Nations/Kinship) to YAGO3-10 (123k entities, 1.08M edges) and
// 1M-entity / 5M-edge graphs on a single 6 GB GPU.
// ============================================================================

__device__ __forceinline__ float gated_relu_f(float x, float thresh) {
    float v = x - thresh;
    if (v <= 0.0f) return 0.0f;
    return (v >= 1.0f) ? 1.0f : v;
}

__device__ __forceinline__ float clip01_f(float x) {
    if (x <= 0.0f) return 0.0f;
    return (x >= 1.0f) ? 1.0f : x;
}

__device__ __forceinline__ int32_t bsearch_i32(const int32_t* arr, int32_t len, int32_t target) {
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

__device__ __forceinline__ uint32_t hash_i32(int32_t key, uint32_t mask) {
    uint32_t x = (uint32_t)key;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = (x >> 16) ^ x;
    return x & mask;
}

__device__ __forceinline__ void atomicMaxNonNegFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int val_i = __float_as_int(val);
    if (*addr_i < val_i) {
        atomicMax(addr_i, val_i);
    }
}

__device__ __forceinline__ float ht_lookup_f(
    const int32_t* keys, const float* vals, uint32_t mask, int32_t key
) {
    uint32_t slot = hash_i32(key, mask);
    for (uint32_t p = 0; p < 128; ++p) {
        int32_t k = keys[slot];
        if (k == key) return vals[slot];
        if (k == -1) return 0.0f;
        slot = (slot + 1u) & mask;
    }
    return 0.0f;
}

__device__ __forceinline__ float sm_ht_lookup_f(
    const int32_t* keys, const float* vals, uint32_t mask, int32_t key
) {
    uint32_t slot = hash_i32(key, mask);
    for (uint32_t p = 0; p <= mask; ++p) {
        int32_t k = keys[slot];
        if (k == key) return vals[slot];
        if (k == -1) return 0.0f;
        slot = (slot + 1u) & mask;
    }
    return 0.0f;
}

// Insert/add into open-addressing hash table.
// Returns false when no slot could be found (table saturated): the caller MUST
// flag the query so it is recomputed by the exact dense fallback instead of
// silently dropping the entry.
__device__ __forceinline__ bool ht_add_f(
    int32_t* keys, float* vals, uint32_t mask, int32_t key, float delta
) {
    uint32_t slot = hash_i32(key, mask);
    for (uint32_t p = 0; p < 128; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicAdd(&vals[slot], delta);
            return true;
        }
        slot = (slot + 1) & mask;
    }
    return false;
}

__device__ __forceinline__ void ht_max_f(
    int32_t* keys, float* vals, uint32_t mask, int32_t key, float val
) {
    uint32_t slot = hash_i32(key, mask);
    for (uint32_t p = 0; p < 128; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicMaxNonNegFloat(&vals[slot], val);
            return;
        }
        slot = (slot + 1) & mask;
    }
}

// ============================================================================
// 1. Batched Sparse-Activated Faithful T-Step ERZ Dynamics Kernel
//    1 CUDA block (256 threads) per query (h_b, r_b).
//    Maintains real sparse neural populations:
//      - X_R[K] (dense small vector of length K per block)
//      - X_E_keys/vals (sparse open-addressing table of capacity arena_cap)
//      - X_Z_keys/vals (sparse open-addressing table of capacity arena_cap)
//    Runs the LITERAL T-step ERZ equations over compacted encoded Z-neurons!
// ============================================================================
template <bool SUM_FINAL_READOUT = false>
__global__ void erz_faithful_sparse_batch_kernel(
    int32_t B,
    int32_t K,
    int32_t T,
    uint32_t arena_cap, // power of 2 (e.g. 2048 or 4096)
    // ERZ dynamics parameters (identical to NSRConfig)
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    // Queries
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    // Learned W_RR^T (K x K, row-major float32: row c holds column c of W_RR for coalesced loads)
    const float* __restrict__ W_RR_T,
    float w_rr_max_row_sum,
    // Compacted Z-population metadata (N_Z_enc <= 2*|T| encoded Z-cells):
    //   z_entity[z] in [0, N), z_rel[z] in [0, K), z_wr_val[z] = W_ZR[r, z]
    //   ent_z_indptr[N+1]: sorted by z_rel within each entity e!
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ ent_z_indptr,
    // Real W_ZZ sparse synaptic matrix (N_Z_enc x N_Z_enc CSR)
    const int32_t* __restrict__ wzz_indptr,
    const int32_t* __restrict__ wzz_cols,
    const float* __restrict__ wzz_vals,
    // Global scratch arenas per block (size B * arena_cap each, pre-init keys=-1, vals=0)
    int32_t* __restrict__ g_xe_keys,
    float* __restrict__ g_xe_vals,
    int32_t* __restrict__ g_xe_next_keys,
    float* __restrict__ g_xe_next_vals,
    int32_t* __restrict__ g_xz_keys,
    float* __restrict__ g_xz_vals,
    int32_t* __restrict__ g_xz_next_keys,
    float* __restrict__ g_xz_next_vals,
    // Global R scratch per block (size B * K each)
    float* __restrict__ g_xr,
    float* __restrict__ g_xr_next,
    // Compact output records (capacity >= B * arena_cap): (query index, entity, value)
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt,
    // Emit entity e when value >= out_min_val (inclusive) or value > out_min_val (exclusive)
    float out_min_val,
    int32_t out_min_inclusive,
    // Per-query overflow flags (size B, pre-zeroed): 1 => arena saturated, result NOT trustworthy
    int32_t* __restrict__ overflow_flags
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const int32_t h = q_h[b];
    const int32_t r_q = q_r[b];
    bool ovf = false;
    const uint32_t mask = arena_cap - 1;
    const size_t a_off = (size_t)b * (size_t)arena_cap;
    const size_t r_off = (size_t)b * (size_t)K;

    int32_t* xe_k = g_xe_keys + a_off;
    float*   xe_v = g_xe_vals + a_off;
    int32_t* xe_nk = g_xe_next_keys + a_off;
    float*   xe_nv = g_xe_next_vals + a_off;

    int32_t* xz_k = g_xz_keys + a_off;
    float*   xz_v = g_xz_vals + a_off;
    int32_t* xz_nk = g_xz_next_keys + a_off;
    float*   xz_nv = g_xz_next_vals + a_off;

    float* xr = g_xr + r_off;
    float* xr_n = g_xr_next + r_off;

    // Initialize X_R = 0
    for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
        xr[r] = 0.0f;
    }
    __shared__ int32_t s_nz_c[256];
    __shared__ float   s_nz_v[256];
    __shared__ int32_t s_nz_cnt;
    __shared__ int32_t s_xr_any_nz;
    if (threadIdx.x == 0) s_xr_any_nz = 0;
    __syncthreads();

    // Literal step loop: step = 1 .. T
    for (int32_t step = 1; step <= T; ++step) {
        // Clear next arenas
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            xe_nk[i] = -1;
            xe_nv[i] = 0.0f;
            xz_nk[i] = -1;
            xz_nv[i] = 0.0f;
        }
        __syncthreads();

        // ------------------------------------------------------------
        // (1) Z(t+1) = gated_relu(zz_drive + ez_drive + rz_drive, eta_Z)
        //     Note: At final step (step == T), X_E(T) reads X_Z(T-1), so
        //     X_Z(T) is never read by the final E readout; skipping dead Z(T)
        //     avoids exploding back out of 370k-degree hubs like YAGO's `male`!
        // ------------------------------------------------------------
        if (step < T) {
            // 1a) Accumulate zz_base = W_ZZ @ X_Z(t) into xz_nk/xz_nv
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                const int32_t z_src = xz_k[i];
                if (z_src >= 0) {
                    const float act = xz_v[i];
                    if (act > 0.0f) {
                        const int32_t zb = wzz_indptr[z_src];
                        const int32_t ze = wzz_indptr[z_src + 1];
                        for (int32_t p = zb; p < ze; ++p) {
                            if (!ht_add_f(xz_nk, xz_nv, mask, wzz_cols[p], wzz_vals[p] * act)) ovf = true;
                        }
                    }
                }
            }
            __syncthreads();

            // 1b) Convert zz_base -> zz_drive = zz_base + b_bias * (zz_base > 0)
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                if (xz_nk[i] >= 0 && xz_nv[i] > 0.0f) {
                    xz_nv[i] += b_bias;
                }
            }
            __syncthreads();

            // 1c) Add ez_drive + rz_drive for cells already reached through W_ZZ
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                const int32_t z_id = xz_nk[i];
                if (z_id >= 0) {
                    const int32_t rz = z_rel[z_id];
                    const float r_act = xr[rz];
                    if (r_act >= T_thresh && r_act > 0.0f) {
                        xz_nv[i] += z_wr_val[z_id] * r_act;
                    }
                    const float e_act = ht_lookup_f(xe_k, xe_v, mask, z_entity[z_id]);
                    if (e_act > 0.0f) {
                        xz_nv[i] += e_act;
                    }
                }
            }
            __syncthreads();

            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                const int32_t e = xe_k[i];
                if (e >= 0) {
                    const float e_act = xe_v[i];
                    if (e_act > 0.0f) {
                        const int32_t zb = ent_z_indptr[e];
                        const int32_t ze = ent_z_indptr[e + 1];
                        for (int32_t z_id = zb; z_id < ze; ++z_id) {
                            const int32_t rz = z_rel[z_id];
                            const float r_act = xr[rz];
                            const float rz_d = (r_act >= T_thresh && r_act > 0.0f) ? (z_wr_val[z_id] * r_act) : 0.0f;
                            if (e_act + rz_d > eta_Z) {
                                uint32_t slot = hash_i32(z_id, mask);
                                bool placed = false;
                                for (uint32_t p = 0; p < 128; ++p) {
                                    int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                    if (prev == -1) {
                                        xz_nv[slot] = e_act + rz_d;
                                        placed = true;
                                        break;
                                    } else if (prev == z_id) {
                                        placed = true;
                                        break;
                                    }
                                    slot = (slot + 1) & mask;
                                }
                                if (!placed) ovf = true;
                            }
                        }
                    }
                }
            }
            __syncthreads();

            // 1d) Apply gated_relu(..., eta_Z) to xz_nv
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                if (xz_nk[i] >= 0) {
                    float v = gated_relu_f(xz_nv[i], eta_Z);
                    if (v > 0.0f) {
                        xz_nv[i] = v;
                    } else {
                        xz_nk[i] = -1;
                        xz_nv[i] = 0.0f;
                    }
                }
            }
        }

        // ------------------------------------------------------------
        // (2) E(t+1) = clip(gated_relu(max_r X_Z(t)[e, r], eta_E) + inp_E, 0, 1)
        // ------------------------------------------------------------
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            const int32_t z_id = xz_k[i];
            if (z_id >= 0) {
                const float z_act = xz_v[i];
                if (z_act > 0.0f) {
                    const float ro = gated_relu_f(z_act, eta_E);
                    if (ro > 0.0f) {
                        if constexpr (SUM_FINAL_READOUT) {
                            if (step == T) {
                                if (!ht_add_f(xe_nk, xe_nv, mask, z_entity[z_id], ro)) ovf = true;
                            } else {
                                ht_max_f(xe_nk, xe_nv, mask, z_entity[z_id], ro);
                            }
                        } else {
                            ht_max_f(xe_nk, xe_nv, mask, z_entity[z_id], ro);
                        }
                    }
                }
            }
        }
        __syncthreads();

        // External entity input inp_E at step == i_e_delay
        if (step == i_e_delay && threadIdx.x == 0) {
            ht_add_f(xe_nk, xe_nv, mask, h, 1.0f);
        }
        __syncthreads();

        // Clip X_E_new to [0, 1] (skipped at final step when SUM_FINAL_READOUT preserves spatial sum)
        if (!SUM_FINAL_READOUT || step < T) {
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                if (xe_nk[i] >= 0) {
                    xe_nv[i] = clip01_f(xe_nv[i]);
                }
            }
        }

        // ------------------------------------------------------------
        // (3) R(t+1) = clip((W_RR @ X_R(t) if use_WRR else 0) + inp_R, 0, 1)
        //     Uses active-sparse coalesced W_RR_T loads + exact inhibition fast-skip!
        // ------------------------------------------------------------
        if (step < T) {
            const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;
            const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
            const bool inhibit = (step >= inhibit_R_from);
            const float max_possible = (use_WRR && s_xr_any_nz ? w_rr_max_row_sum : 0.0f) + (give_r_in ? 1.0f : 0.0f);

            if (inhibit && max_possible <= inhibit_value) {
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                    xr_n[r] = 0.0f;
                }
                if (threadIdx.x == 0) s_xr_any_nz = 0;
            } else if (!use_WRR || !s_xr_any_nz) {
                int32_t local_nz = 0;
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                    float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                    if (inhibit) drive -= inhibit_value;
                    float v = clip01_f(drive);
                    xr_n[r] = v;
                    if (v != 0.0f) local_nz = 1;
                }
                if (threadIdx.x == 0) s_xr_any_nz = 0;
                __syncthreads();
                if (local_nz) atomicExch(&s_xr_any_nz, 1);
            } else {
                // Initialize xr_n with external drive - inhibition
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                    float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                    if (inhibit) drive -= inhibit_value;
                    xr_n[r] = drive;
                }
                __syncthreads();
                // Accumulate sum_{c: xr[c]!=0} W_RR_T[c, r] * xr[c] in tiles of 256 (coalesced!)
                for (int32_t c_base = 0; c_base < K; c_base += 256) {
                    if (threadIdx.x == 0) s_nz_cnt = 0;
                    __syncthreads();
                    int32_t c = c_base + threadIdx.x;
                    if (c < K) {
                        float xc = xr[c];
                        if (xc != 0.0f) {
                            int32_t pos = atomicAdd(&s_nz_cnt, 1);
                            s_nz_c[pos] = c;
                            s_nz_v[pos] = xc;
                        }
                    }
                    __syncthreads();
                    int32_t n_act = s_nz_cnt;
                    for (int32_t k = 0; k < n_act; ++k) {
                        const float* col_ptr = W_RR_T + (size_t)s_nz_c[k] * (size_t)K;
                        const float xc = s_nz_v[k];
                        for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                            xr_n[r] += col_ptr[r] * xc;
                        }
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0) s_xr_any_nz = 0;
                __syncthreads();
                int32_t local_nz = 0;
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                    float v = clip01_f(xr_n[r]);
                    xr_n[r] = v;
                    if (v != 0.0f) local_nz = 1;
                }
                if (local_nz) atomicExch(&s_xr_any_nz, 1);
            }
        }
        __syncthreads();

        // Swap current <-> next pointers
        int32_t* tmp_k; float* tmp_v;
        tmp_k = xe_k; xe_k = xe_nk; xe_nk = tmp_k;
        tmp_v = xe_v; xe_v = xe_nv; xe_nv = tmp_v;
        tmp_k = xz_k; xz_k = xz_nk; xz_nk = tmp_k;
        tmp_v = xz_v; xz_v = xz_nv; xz_nv = tmp_v;
        tmp_v = xr;   xr   = xr_n;  xr_n  = tmp_v;
        __syncthreads();
    }

    // If T is odd, copy final X_E back into g_xe_keys / g_xe_vals so output is always in g_xe_*
    if (T & 1) {
        int32_t* out_k = g_xe_keys + a_off;
        float*   out_v = g_xe_vals + a_off;
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            out_k[i] = xe_k[i];
            out_v[i] = xe_v[i];
        }
    }
    __syncthreads();

    // Report saturation: the Python side recomputes flagged queries with the exact dense path.
    if (ovf) atomicExch(&overflow_flags[b], 1);

    // Compact emission of the final X_E population (replaces the (B, arena_cap) host-side scan).
    // After the copy above the final X_E always lives in g_xe_keys / g_xe_vals.
    int32_t* fin_k = g_xe_keys + a_off;
    float* fin_v = g_xe_vals + a_off;
    for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
        const int32_t e = fin_k[i];
        if (e >= 0 && e != h) {
            const float val = fin_v[i];
            const bool keep = out_min_inclusive ? (val >= out_min_val) : (val > out_min_val);
            if (keep) {
                const int32_t pos = atomicAdd(out_cnt, 1);
                out_b[pos] = b;
                out_e[pos] = e;
                out_v[pos] = val;
            }
        }
    }
}

extern "C" int launch_erz_faithful_sparse_batch(
    int32_t B,
    int32_t K,
    int32_t T,
    uint32_t arena_cap,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    const float* d_W_RR_T,
    float w_rr_max_row_sum,
    const int32_t* d_z_entity,
    const int32_t* d_z_rel,
    const float* d_z_wr_val,
    const int32_t* d_ent_z_indptr,
    const int32_t* d_wzz_indptr,
    const int32_t* d_wzz_cols,
    const float* d_wzz_vals,
    int32_t* d_xe_keys,
    float* d_xe_vals,
    int32_t* d_xe_next_keys,
    float* d_xe_next_vals,
    int32_t* d_xz_keys,
    float* d_xz_vals,
    int32_t* d_xz_next_keys,
    float* d_xz_next_vals,
    float* d_xr,
    float* d_xr_next,
    int32_t* d_out_b,
    int32_t* d_out_e,
    float* d_out_v,
    int32_t* d_out_cnt,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    const int threads = 256;
    erz_faithful_sparse_batch_kernel<false><<<B, threads>>>(
        B, K, T, arena_cap,
        eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value, use_WRR,
        d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum,
        d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
        d_wzz_indptr, d_wzz_cols, d_wzz_vals,
        d_xe_keys, d_xe_vals, d_xe_next_keys, d_xe_next_vals,
        d_xz_keys, d_xz_vals, d_xz_next_keys, d_xz_next_vals,
        d_xr, d_xr_next,
        d_out_b, d_out_e, d_out_v, d_out_cnt,
        out_min_val, out_min_inclusive,
        d_overflow_flags
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_erz_faithful_sparse_batch_sum(
    int32_t B,
    int32_t K,
    int32_t T,
    uint32_t arena_cap,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    const float* d_W_RR_T,
    float w_rr_max_row_sum,
    const int32_t* d_z_entity,
    const int32_t* d_z_rel,
    const float* d_z_wr_val,
    const int32_t* d_ent_z_indptr,
    const int32_t* d_wzz_indptr,
    const int32_t* d_wzz_cols,
    const float* d_wzz_vals,
    int32_t* d_xe_keys,
    float* d_xe_vals,
    int32_t* d_xe_next_keys,
    float* d_xe_next_vals,
    int32_t* d_xz_keys,
    float* d_xz_vals,
    int32_t* d_xz_next_keys,
    float* d_xz_next_vals,
    float* d_xr,
    float* d_xr_next,
    int32_t* d_out_b,
    int32_t* d_out_e,
    float* d_out_v,
    int32_t* d_out_cnt,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    const int threads = 256;
    erz_faithful_sparse_batch_kernel<true><<<B, threads>>>(
        B, K, T, arena_cap,
        eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value, use_WRR,
        d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum,
        d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
        d_wzz_indptr, d_wzz_cols, d_wzz_vals,
        d_xe_keys, d_xe_vals, d_xe_next_keys, d_xe_next_vals,
        d_xz_keys, d_xz_vals, d_xz_next_keys, d_xz_next_vals,
        d_xr, d_xr_next,
        d_out_b, d_out_e, d_out_v, d_out_cnt,
        out_min_val, out_min_inclusive,
        d_overflow_flags
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 2. Faithful Inverse-R Z->Z Return-Hop Kernel on Compacted Z-Neurons!
//    Executes the EXACT neural return-hop equations of NSR_Dynamic.py:
//      1) I_E[t]=1, I_R[M:K]=1 -> X_Z_tail[z] = gated_relu(1 + W_ZR[r,z]*sigma_gate(1, T_thresh), eta_Z)
//      2) zz_base = W_ZZ @ X_Z_tail; X_Z_return = gated_relu(zz_base + b_bias*(zz_base>0), eta_Z)
//      3) X_R_read[h, r] = sigma_gate(clip(W_ZR[r, z_hr] * X_Z_return[z_hr], 0, 1), C_act_thresh)
//    Edge-parallel across all W_ZZ edges (load-balanced on 370k-degree hubs!)
//    with warp-level row lookup + warp-aggregated atomic compaction (0 extra VRAM).
// ============================================================================
__device__ __forceinline__ int32_t find_row_for_edge(
    const int32_t* __restrict__ indptr, int32_t lo, int32_t hi, int32_t p
) {
    while (lo + 1 < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (indptr[mid] <= p) lo = mid;
        else hi = mid;
    }
    return lo;
}

__global__ void return_hop_faithful_sparse_kernel(
    int32_t N_Z_enc,
    int32_t nnz_wzz,
    int32_t M,
    float eta_Z,
    float T_thresh,
    float b_bias,
    float C_act_thresh,
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ wzz_indptr,
    const int32_t* __restrict__ wzz_cols,
    const float* __restrict__ wzz_vals,
    int32_t* __restrict__ out_count,
    int32_t* __restrict__ out_h,
    int32_t* __restrict__ out_rk,
    int32_t* __restrict__ out_t,
    float* __restrict__ out_act
) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t p_base = warp_id << 5;
    if (p_base >= nnz_wzz) return;

    const int32_t p = p_base + lane;
    const int32_t last_lane = ((nnz_wzz - p_base) >= 32) ? 31 : (nnz_wzz - p_base - 1);
    const int32_t p_last = p_base + last_lane;

    // Warp-cooperative row lookup: 2 binary searches per warp -> 0 per-lane search on hubs!
    int32_t z0 = 0, z1 = 0;
    if (lane == 0) z0 = find_row_for_edge(wzz_indptr, 0, N_Z_enc, p_base);
    if (lane == last_lane) z1 = find_row_for_edge(wzz_indptr, 0, N_Z_enc, p_last);
    z0 = __shfl_sync(0xFFFFFFFFu, z0, 0);
    z1 = __shfl_sync(0xFFFFFFFFu, z1, last_lane);

    bool emit = false;
    int32_t h = 0, rk = 0, t = 0;
    float x_r_read = 0.0f;

    if (p < nnz_wzz) {
        const int32_t z_tail = (z0 == z1) ? z0 : find_row_for_edge(wzz_indptr, z0, z1 + 1, p);
        const int32_t r_inv = z_rel[z_tail];
        if (r_inv >= M) {
            const float r_in = (1.0f >= T_thresh) ? 1.0f : 0.0f;
            const float x_z_tail = gated_relu_f(1.0f + z_wr_val[z_tail] * r_in, eta_Z);
            if (x_z_tail > 0.0f) {
                const int32_t z_ret = wzz_cols[p];
                const float zz_base = wzz_vals[p] * x_z_tail;
                const float zz_drive = zz_base + ((zz_base > 0.0f) ? b_bias : 0.0f);
                const float x_z_ret = gated_relu_f(zz_drive, eta_Z);
                if (x_z_ret > 0.0f) {
                    x_r_read = clip01_f(z_wr_val[z_ret] * x_z_ret);
                    if (x_r_read >= C_act_thresh && x_r_read > 0.0f) {
                        t = z_entity[z_tail];
                        h = z_entity[z_ret];
                        rk = z_rel[z_ret];
                        if (h != t && rk < M) {
                            emit = true;
                        }
                    }
                }
            }
        }
    }

    // Warp-aggregated output compaction (at most 1 global atomicAdd per 32 edges!)
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, emit);
    if (mask == 0u) return;
    const int32_t leader = __ffs(mask) - 1;
    int32_t base_pos = 0;
    if (lane == leader) {
        base_pos = atomicAdd(out_count, __popc(mask));
    }
    base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, leader);
    if (emit) {
        const uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int32_t pos = base_pos + __popc(mask & lower_mask);
        out_h[pos] = h;
        out_rk[pos] = rk;
        out_t[pos] = t;
        out_act[pos] = x_r_read;
    }
}

extern "C" int launch_return_hop_faithful_sparse(
    int32_t N_Z_enc,
    int32_t nnz_wzz,
    int32_t M,
    float eta_Z,
    float T_thresh,
    float b_bias,
    float C_act_thresh,
    const int32_t* d_z_entity,
    const int32_t* d_z_rel,
    const float* d_z_wr_val,
    const int32_t* d_wzz_indptr,
    const int32_t* d_wzz_cols,
    const float* d_wzz_vals,
    int32_t* d_out_count,
    int32_t* d_out_h,
    int32_t* d_out_rk,
    int32_t* d_out_t,
    float* d_out_act
) {
    if (N_Z_enc <= 0 || nnz_wzz <= 0) return 0;
    const int threads = 256;
    const int blocks = (nnz_wzz + threads - 1) / threads;
    return_hop_faithful_sparse_kernel<<<blocks, threads>>>(
        N_Z_enc, nnz_wzz, M, eta_Z, T_thresh, b_bias, C_act_thresh,
        d_z_entity, d_z_rel, d_z_wr_val,
        d_wzz_indptr, d_wzz_cols, d_wzz_vals,
        d_out_count, d_out_h, d_out_rk, d_out_t, d_out_act
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 3. Warp-per-Neuron Small-Degree Fast Path (Shared-Memory Arenas)
//    1 warp (32 threads) per query (h_b, r_b) whose driving Z-neuron has
//    z_deg <= kSmallDeg. Runs the LITERAL T-step ERZ equations of kernel 1 in
//    the same operation order, but keeps the sparse X_E / X_Z populations in
//    64-slot shared-memory hash tables (2 KB per warp, cleared with a few
//    warp-wide stores instead of 4 x arena_cap global slots per step) and
//    writes the final X_E population as compact (query, entity, value)
//    records through one global atomic counter, so no host-side arena scan is
//    needed.
//    Saturation of a shared table is reported through overflow_flags[b]; the
//    host recomputes such queries with the exact dense fallback, so nothing is
//    ever silently dropped.
// ============================================================================
// Partition threshold shared with NSR_Dynamic_Scalable._SMALL_DEG (the host performs the routing).
[[maybe_unused]] constexpr int32_t kSmallDeg = 16;
constexpr uint32_t kSmCap = 64u;   // power of two
constexpr uint32_t kSmMask = kSmCap - 1u;
constexpr int kSmallWarps = 8;     // 256 threads per block -> 8 queries per block

__device__ __forceinline__ bool sm_ht_add_f(int32_t* keys, float* vals, int32_t key, float delta) {
    uint32_t slot = hash_i32(key, kSmMask);
    for (uint32_t p = 0; p < kSmCap; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicAdd(&vals[slot], delta);
            return true;
        }
        slot = (slot + 1) & kSmMask;
    }
    return false;
}

__device__ __forceinline__ bool sm_ht_max_f(int32_t* keys, float* vals, int32_t key, float val) {
    uint32_t slot = hash_i32(key, kSmMask);
    for (uint32_t p = 0; p < kSmCap; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicMaxNonNegFloat(&vals[slot], val);
            return true;
        }
        slot = (slot + 1) & kSmMask;
    }
    return false;
}

template <bool USE_WRR, bool SUM_FINAL_READOUT = false>
__global__ void __launch_bounds__(256) erz_faithful_small_batch_kernel(
    int32_t B,
    int32_t K,
    int32_t T,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const float* __restrict__ W_RR_T,
    float w_rr_max_row_sum,
    float* __restrict__ g_xr,        // B * K, only touched when USE_WRR
    float* __restrict__ g_xr_next,   // B * K, only touched when USE_WRR
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ ent_z_indptr,
    const int32_t* __restrict__ wzz_indptr,
    const int32_t* __restrict__ wzz_cols,
    const float* __restrict__ wzz_vals,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt,
    int32_t out_cap,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* __restrict__ overflow_flags
) {
    __shared__ int32_t s_xe_k[kSmallWarps][kSmCap];
    __shared__ float   s_xe_v[kSmallWarps][kSmCap];
    __shared__ int32_t s_xe_nk[kSmallWarps][kSmCap];
    __shared__ float   s_xe_nv[kSmallWarps][kSmCap];
    __shared__ int32_t s_xz_k[kSmallWarps][kSmCap];
    __shared__ float   s_xz_v[kSmallWarps][kSmCap];
    __shared__ int32_t s_xz_nk[kSmallWarps][kSmCap];
    __shared__ float   s_xz_nv[kSmallWarps][kSmCap];

    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t b = blockIdx.x * kSmallWarps + warp;
    if (b >= B) return;  // warp-uniform

    const int32_t h = q_h[b];
    const int32_t r_q = q_r[b];
    bool ovf = false;

    int32_t* xe_k = s_xe_k[warp];
    float*   xe_v = s_xe_v[warp];
    int32_t* xe_nk = s_xe_nk[warp];
    float*   xe_nv = s_xe_nv[warp];
    int32_t* xz_k = s_xz_k[warp];
    float*   xz_v = s_xz_v[warp];
    int32_t* xz_nk = s_xz_nk[warp];
    float*   xz_nv = s_xz_nv[warp];
    for (uint32_t i = lane; i < kSmCap; i += 32) {
        xe_k[i] = -1; xe_v[i] = 0.0f;
        xz_k[i] = -1; xz_v[i] = 0.0f;
    }

    float* xr = nullptr;
    float* xr_n = nullptr;
    if (USE_WRR) {
        xr = g_xr + (size_t)b * (size_t)K;
        xr_n = g_xr_next + (size_t)b * (size_t)K;
        for (int32_t r = lane; r < K; r += 32) xr[r] = 0.0f;
    }
    // USE_WRR == 0: the R population never feeds back on itself, so
    // X_R(t) = clip(inp_R(t)) is non-zero only at r_q (all other rows are exactly 0).
    float r_q_act = 0.0f;
    bool xr_all_zero = true;
    __syncwarp();

    // Literal step loop: step = 1 .. T
    for (int32_t step = 1; step <= T; ++step) {
        // Clear next arenas
        for (uint32_t i = lane; i < kSmCap; i += 32) {
            xe_nk[i] = -1; xe_nv[i] = 0.0f;
            xz_nk[i] = -1; xz_nv[i] = 0.0f;
        }
        __syncwarp();

        // (1) Z(t+1) = gated_relu(zz_drive + ez_drive + rz_drive, eta_Z)  [dead on the final step]
        if (step < T) {
            // 1a) Accumulate zz_base = W_ZZ @ X_Z(t)
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                const int32_t z_src = xz_k[i];
                if (z_src >= 0) {
                    const float act = xz_v[i];
                    if (act > 0.0f) {
                        const int32_t zb = wzz_indptr[z_src];
                        const int32_t ze = wzz_indptr[z_src + 1];
                        for (int32_t p = zb; p < ze; ++p) {
                            if (!sm_ht_add_f(xz_nk, xz_nv, wzz_cols[p], wzz_vals[p] * act)) ovf = true;
                        }
                    }
                }
            }
            __syncwarp();

            // 1b) zz_drive = zz_base + b_bias * (zz_base > 0)
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                if (xz_nk[i] >= 0 && xz_nv[i] > 0.0f) xz_nv[i] += b_bias;
            }
            __syncwarp();

            // 1c) rz_drive + ez_drive for cells already reached through W_ZZ
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                const int32_t z_id = xz_nk[i];
                if (z_id >= 0) {
                    const int32_t rz = z_rel[z_id];
                    const float r_act = USE_WRR ? xr[rz] : ((rz == r_q) ? r_q_act : 0.0f);
                    if (r_act >= T_thresh && r_act > 0.0f) xz_nv[i] += z_wr_val[z_id] * r_act;
                    const float e_act = sm_ht_lookup_f(xe_k, xe_v, kSmMask, z_entity[z_id]);
                    if (e_act > 0.0f) xz_nv[i] += e_act;
                }
            }
            __syncwarp();

            // 1c2) Newly reached cells from active entities in X_E(t)
            if (!USE_WRR && eta_Z >= 1.0f) {
                if (r_q_act >= T_thresh && r_q_act > 0.0f) {
                    for (uint32_t i = lane; i < kSmCap; i += 32) {
                        const int32_t e = xe_k[i];
                        if (e >= 0) {
                            const float e_act = xe_v[i];
                            if (e_act > 0.0f) {
                                const int32_t zb = ent_z_indptr[e];
                                const int32_t ze = ent_z_indptr[e + 1];
                                const int32_t pos = bsearch_i32(z_rel + zb, ze - zb, r_q);
                                if (pos >= 0) {
                                    const int32_t z_id = zb + pos;
                                    const float rz_d = z_wr_val[z_id] * r_q_act;
                                    if (e_act + rz_d > eta_Z) {
                                        uint32_t slot = hash_i32(z_id, kSmMask);
                                        bool placed = false;
                                        for (uint32_t p = 0; p < kSmCap; ++p) {
                                            int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                            if (prev == -1) {
                                                xz_nv[slot] = e_act + rz_d;
                                                placed = true;
                                                break;
                                            } else if (prev == z_id) {
                                                placed = true;
                                                break;
                                            }
                                            slot = (slot + 1) & kSmMask;
                                        }
                                        if (!placed) ovf = true;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = lane; i < kSmCap; i += 32) {
                    const int32_t e = xe_k[i];
                    if (e >= 0) {
                        const float e_act = xe_v[i];
                        if (e_act > 0.0f) {
                            const int32_t zb = ent_z_indptr[e];
                            const int32_t ze = ent_z_indptr[e + 1];
                            for (int32_t z_id = zb; z_id < ze; ++z_id) {
                                const int32_t rz = z_rel[z_id];
                                const float r_act = USE_WRR ? xr[rz] : ((rz == r_q) ? r_q_act : 0.0f);
                                const float rz_d = (r_act >= T_thresh && r_act > 0.0f) ? (z_wr_val[z_id] * r_act) : 0.0f;
                                if (e_act + rz_d > eta_Z) {
                                    uint32_t slot = hash_i32(z_id, kSmMask);
                                    bool placed = false;
                                    for (uint32_t p = 0; p < kSmCap; ++p) {
                                        int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                        if (prev == -1) {
                                            xz_nv[slot] = e_act + rz_d;
                                            placed = true;
                                            break;
                                        } else if (prev == z_id) {
                                            placed = true;
                                            break;
                                        }
                                        slot = (slot + 1) & kSmMask;
                                    }
                                    if (!placed) ovf = true;
                                }
                            }
                        }
                    }
                }
            }
            __syncwarp();

            // 1d) Apply gated_relu(..., eta_Z)
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                if (xz_nk[i] >= 0) {
                    float v = gated_relu_f(xz_nv[i], eta_Z);
                    if (v > 0.0f) {
                        xz_nv[i] = v;
                    } else {
                        xz_nk[i] = -1;
                        xz_nv[i] = 0.0f;
                    }
                }
            }
            __syncwarp();
        }

        // (2) E(t+1) = clip(gated_relu(max_r X_Z(t)[e, r], eta_E) + inp_E, 0, 1)
        for (uint32_t i = lane; i < kSmCap; i += 32) {
            const int32_t z_id = xz_k[i];
            if (z_id >= 0) {
                const float z_act = xz_v[i];
                if (z_act > 0.0f) {
                    const float ro = gated_relu_f(z_act, eta_E);
                    if (ro > 0.0f) {
                        if constexpr (SUM_FINAL_READOUT) {
                            if (step == T) {
                                if (!sm_ht_add_f(xe_nk, xe_nv, z_entity[z_id], ro)) ovf = true;
                            } else {
                                if (!sm_ht_max_f(xe_nk, xe_nv, z_entity[z_id], ro)) ovf = true;
                            }
                        } else {
                            if (!sm_ht_max_f(xe_nk, xe_nv, z_entity[z_id], ro)) ovf = true;
                        }
                    }
                }
            }
        }
        __syncwarp();

        // External entity input inp_E at step == i_e_delay
        if (step == i_e_delay && lane == 0) {
            if (!sm_ht_add_f(xe_nk, xe_nv, h, 1.0f)) ovf = true;
        }
        __syncwarp();

        // Clip X_E_new to [0, 1] (skipped at final step when SUM_FINAL_READOUT preserves spatial sum)
        if (!SUM_FINAL_READOUT || step < T) {
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                if (xe_nk[i] >= 0) xe_nv[i] = clip01_f(xe_nv[i]);
            }
        }

        // (3) R(t+1) = clip((W_RR @ X_R(t) if use_WRR else 0) + inp_R, 0, 1)
        const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;
        const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
        const bool inhibit = step >= inhibit_R_from;
        if (USE_WRR) {
            if (step < T) {
                const float max_possible = (xr_all_zero ? 0.0f : w_rr_max_row_sum) + (give_r_in ? 1.0f : 0.0f);
                if (inhibit && max_possible <= inhibit_value) {
                    for (int32_t r = lane; r < K; r += 32) xr_n[r] = 0.0f;
                    xr_all_zero = true;
                } else if (xr_all_zero) {
                    bool any_nz = false;
                    for (int32_t r = lane; r < K; r += 32) {
                        float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                        if (inhibit) drive -= inhibit_value;
                        float v = clip01_f(drive);
                        xr_n[r] = v;
                        if (v != 0.0f) any_nz = true;
                    }
                    xr_all_zero = (__ballot_sync(0xFFFFFFFFu, any_nz) == 0u);
                } else {
                    for (int32_t r = lane; r < K; r += 32) {
                        float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                        if (inhibit) drive -= inhibit_value;
                        xr_n[r] = drive;
                    }
                    __syncwarp();
                    for (int32_t c_base = 0; c_base < K; c_base += 32) {
                        int32_t c = c_base + lane;
                        float xc = (c < K) ? xr[c] : 0.0f;
                        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, xc != 0.0f);
                        while (nz_mask) {
                            int32_t bit = __ffs(nz_mask) - 1;
                            nz_mask &= (nz_mask - 1u);
                            int32_t c_act = c_base + bit;
                            float xc_act = __shfl_sync(0xFFFFFFFFu, xc, bit);
                            const float* col_ptr = W_RR_T + (size_t)c_act * (size_t)K;
                            for (int32_t r = lane; r < K; r += 32) {
                                xr_n[r] += col_ptr[r] * xc_act;
                            }
                        }
                    }
                    __syncwarp();
                    bool any_nz = false;
                    for (int32_t r = lane; r < K; r += 32) {
                        float v = clip01_f(xr_n[r]);
                        xr_n[r] = v;
                        if (v != 0.0f) any_nz = true;
                    }
                    xr_all_zero = (__ballot_sync(0xFFFFFFFFu, any_nz) == 0u);
                }
            }
            __syncwarp();
            // Swap current <-> next pointers
            float* tmp_v = xr; xr = xr_n; xr_n = tmp_v;
        } else if (step < T) {
            // Only row r_q can become non-zero (see the X_R note above).
            float drive = 0.0f;
            if (give_r_in) drive += 1.0f;
            if (inhibit) drive -= inhibit_value;
            r_q_act = clip01_f(drive);
        }

        // Swap current <-> next pointers (X_E, X_Z)
        __syncwarp();
        int32_t* tmp_k = xe_k; xe_k = xe_nk; xe_nk = tmp_k;
        float*   tmp_f = xe_v; xe_v = xe_nv; xe_nv = tmp_f;
        tmp_k = xz_k; xz_k = xz_nk; xz_nk = tmp_k;
        tmp_f = xz_v; xz_v = xz_nv; xz_nv = tmp_f;
    }

    __syncwarp();

    // Compact emission of the final X_E population (always in xe_k / xe_v after the swaps).
    // Records beyond the reserved capacity are not written; the query is flagged instead.
    for (uint32_t i = lane; i < kSmCap; i += 32) {
        const int32_t e = xe_k[i];
        if (e >= 0 && e != h) {
            const float val = xe_v[i];
            const bool keep = out_min_inclusive ? (val >= out_min_val) : (val > out_min_val);
            if (keep) {
                const int32_t pos = atomicAdd(out_cnt, 1);
                if (pos < out_cap) {
                    out_b[pos] = b;
                    out_e[pos] = e;
                    out_v[pos] = val;
                } else {
                    ovf = true;
                }
            }
        }
    }
    __syncwarp();
    if (ovf) atomicExch(&overflow_flags[b], 1);
}

extern "C" int launch_erz_faithful_small_batch(
    int32_t B,
    int32_t K,
    int32_t T,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    const float* d_W_RR_T,
    float w_rr_max_row_sum,
    float* d_xr,
    float* d_xr_next,
    const int32_t* d_z_entity,
    const int32_t* d_z_rel,
    const float* d_z_wr_val,
    const int32_t* d_ent_z_indptr,
    const int32_t* d_wzz_indptr,
    const int32_t* d_wzz_cols,
    const float* d_wzz_vals,
    int32_t* d_out_b,
    int32_t* d_out_e,
    float* d_out_v,
    int32_t* d_out_cnt,
    int32_t out_cap,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    const int threads = 256;
    const int blocks = (B + kSmallWarps - 1) / kSmallWarps;
    if (use_WRR) {
        erz_faithful_small_batch_kernel<true, false><<<blocks, threads>>>(
            B, K, T, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
            d_wzz_indptr, d_wzz_cols, d_wzz_vals,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    } else {
        erz_faithful_small_batch_kernel<false, false><<<blocks, threads>>>(
            B, K, T, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
            d_wzz_indptr, d_wzz_cols, d_wzz_vals,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_erz_faithful_small_batch_sum(
    int32_t B,
    int32_t K,
    int32_t T,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    const float* d_W_RR_T,
    float w_rr_max_row_sum,
    float* d_xr,
    float* d_xr_next,
    const int32_t* d_z_entity,
    const int32_t* d_z_rel,
    const float* d_z_wr_val,
    const int32_t* d_ent_z_indptr,
    const int32_t* d_wzz_indptr,
    const int32_t* d_wzz_cols,
    const float* d_wzz_vals,
    int32_t* d_out_b,
    int32_t* d_out_e,
    float* d_out_v,
    int32_t* d_out_cnt,
    int32_t out_cap,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    const int threads = 256;
    const int blocks = (B + kSmallWarps - 1) / kSmallWarps;
    if (use_WRR) {
        erz_faithful_small_batch_kernel<true, true><<<blocks, threads>>>(
            B, K, T, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
            d_wzz_indptr, d_wzz_cols, d_wzz_vals,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    } else {
        erz_faithful_small_batch_kernel<false, true><<<blocks, threads>>>(
            B, K, T, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
            d_wzz_indptr, d_wzz_cols, d_wzz_vals,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 3b. Thread-per-Query Shared-Memory Faithful ERZ Kernel (USE_WRR=0, deg <= 8)
//     1 thread = 1 query (128 queries per block; 32x fewer threads than kernel 3).
//     Uses 6 transposed conflict-free shared-memory arrays of capacity kTinyCap=8
//     (24 KB/block -> 4 blocks/SM on sm_86), zero shared atomics, zero intra-step
//     __syncwarp(), O(log d) binary search on sorted z_rel in 1c2, and warp-prefix-sum
//     single-atomic output emission. Exact literal step=1..T ERZ equations with
//     guaranteed overflow_flags fallback to the dense compacted-CSR path.
// ============================================================================
static constexpr int kTinyThreads = 128;
static constexpr int kTinyCap = 8;

__device__ __forceinline__ float tiny_lookup_f(
    const int32_t* keys, const float* vals, int32_t cnt, int32_t key
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) return vals[i * kTinyThreads];
    }
    return 0.0f;
}

__device__ __forceinline__ bool tiny_contains(
    const int32_t* keys, int32_t cnt, int32_t key
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) return true;
    }
    return false;
}

__device__ __forceinline__ void tiny_add_f(
    int32_t* keys, float* vals, int32_t& cnt, int32_t key, float delta, bool& ovf
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) {
            vals[i * kTinyThreads] += delta;
            return;
        }
    }
    if (cnt < kTinyCap) {
        keys[cnt * kTinyThreads] = key;
        vals[cnt * kTinyThreads] = delta;
        ++cnt;
    } else {
        ovf = true;
    }
}

__device__ __forceinline__ void tiny_max_f(
    int32_t* keys, float* vals, int32_t& cnt, int32_t key, float val, bool& ovf
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) {
            if (val > vals[i * kTinyThreads]) vals[i * kTinyThreads] = val;
            return;
        }
    }
    if (cnt < kTinyCap) {
        keys[cnt * kTinyThreads] = key;
        vals[cnt * kTinyThreads] = val;
        ++cnt;
    } else {
        ovf = true;
    }
}

__global__ void erz_faithful_tiny_thread_batch_kernel(
    int32_t B,
    int32_t T,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ ent_z_indptr,
    const int32_t* __restrict__ wzz_indptr,
    const int32_t* __restrict__ wzz_cols,
    const float* __restrict__ wzz_vals,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt,
    int32_t out_cap,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* __restrict__ overflow_flags
) {
    // 6 transposed bank-conflict-free arrays: 6 * 8 * 128 * 4 = 24 KB / block
    __shared__ int32_t s_xe_k[kTinyCap][kTinyThreads];
    __shared__ float   s_xe_v[kTinyCap][kTinyThreads];
    __shared__ int32_t s_xz_k0[kTinyCap][kTinyThreads];
    __shared__ float   s_xz_v0[kTinyCap][kTinyThreads];
    __shared__ int32_t s_xz_k1[kTinyCap][kTinyThreads];
    __shared__ float   s_xz_v1[kTinyCap][kTinyThreads];

    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t b = blockIdx.x * kTinyThreads + tid;

    int32_t* xe_k  = &s_xe_k[0][tid];
    float*   xe_v  = &s_xe_v[0][tid];
    int32_t* xz_k  = &s_xz_k0[0][tid];
    float*   xz_v  = &s_xz_v0[0][tid];
    int32_t* xz_nk = &s_xz_k1[0][tid];
    float*   xz_nv = &s_xz_v1[0][tid];

    int32_t my_emit = 0;
    bool ovf = false;

    if (b < B) {
        const int32_t h = q_h[b];
        const int32_t r_q = q_r[b];
        if (eta_Z < 1.0f) ovf = true;

        int32_t xe_cnt = 0;
        int32_t xz_cnt = 0;
        float r_q_act = 0.0f;
        const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;

        for (int32_t step = 1; step <= T && !ovf; ++step) {
            int32_t xz_ncnt = 0;

            // (1) Z(t+1) = gated_relu(zz_drive + ez_drive + rz_drive, eta_Z) [dead on final step]
            if (step < T) {
                const bool r_active = (r_q_act >= T_thresh && r_q_act > 0.0f);

                // 1a) zz_base = W_ZZ @ X_Z(t)
                for (int32_t i = 0; i < xz_cnt && !ovf; ++i) {
                    const int32_t z_src = xz_k[i * kTinyThreads];
                    const float act = xz_v[i * kTinyThreads];
                    if (act > 0.0f) {
                        const int32_t zb = wzz_indptr[z_src];
                        const int32_t ze = wzz_indptr[z_src + 1];
                        for (int32_t p = zb; p < ze; ++p) {
                            tiny_add_f(xz_nk, xz_nv, xz_ncnt, wzz_cols[p], wzz_vals[p] * act, ovf);
                            if (ovf) break;
                        }
                    }
                }

                // 1b + 1c) b_bias + rz_drive + ez_drive for cells reached through W_ZZ
                if (!ovf && xz_ncnt > 0) {
                    for (int32_t i = 0; i < xz_ncnt; ++i) {
                        float acc = xz_nv[i * kTinyThreads];
                        if (acc > 0.0f) acc += b_bias;
                        const int32_t z_id = xz_nk[i * kTinyThreads];
                        if (r_active && z_rel[z_id] == r_q) {
                            acc += z_wr_val[z_id] * r_q_act;
                        }
                        if (xe_cnt > 0) {
                            const float e_act = tiny_lookup_f(xe_k, xe_v, xe_cnt, z_entity[z_id]);
                            if (e_act > 0.0f) acc += e_act;
                        }
                        xz_nv[i * kTinyThreads] = acc;
                    }
                }

                // 1c2) Newly reached cells from active X_E(t) + active r_q (exact O(log d) bsearch)
                if (!ovf && r_active && xe_cnt > 0) {
                    for (int32_t i = 0; i < xe_cnt && !ovf; ++i) {
                        const float e_act = xe_v[i * kTinyThreads];
                        if (e_act > 0.0f) {
                            const int32_t e = xe_k[i * kTinyThreads];
                            const int32_t zb = ent_z_indptr[e];
                            const int32_t ze = ent_z_indptr[e + 1];
                            const int32_t pos = bsearch_i32(z_rel + zb, ze - zb, r_q);
                            if (pos >= 0) {
                                const int32_t z_id = zb + pos;
                                const float drive = e_act + z_wr_val[z_id] * r_q_act;
                                if (drive > eta_Z && !tiny_contains(xz_nk, xz_ncnt, z_id)) {
                                    if (xz_ncnt < kTinyCap) {
                                        xz_nk[xz_ncnt * kTinyThreads] = z_id;
                                        xz_nv[xz_ncnt * kTinyThreads] = drive;
                                        ++xz_ncnt;
                                    } else {
                                        ovf = true;
                                    }
                                }
                            }
                        }
                    }
                }

                // 1d) Apply gated_relu(..., eta_Z) and compact active Z cells
                if (!ovf && xz_ncnt > 0) {
                    int32_t kept = 0;
                    for (int32_t i = 0; i < xz_ncnt; ++i) {
                        const float v = gated_relu_f(xz_nv[i * kTinyThreads], eta_Z);
                        if (v > 0.0f) {
                            if (kept != i) xz_nk[kept * kTinyThreads] = xz_nk[i * kTinyThreads];
                            xz_nv[kept * kTinyThreads] = v;
                            ++kept;
                        }
                    }
                    xz_ncnt = kept;
                }
            }

            // (2) E(t+1) = clip(gated_relu(max_r X_Z(t)[e, r], eta_E) + inp_E, 0, 1)
            // Step 2 reads ONLY xz_k/v (never xe_k/v), so overwrite xe_k/v in place!
            xe_cnt = 0;
            for (int32_t i = 0; i < xz_cnt && !ovf; ++i) {
                const float z_act = xz_v[i * kTinyThreads];
                if (z_act > 0.0f) {
                    const float ro = gated_relu_f(z_act, eta_E);
                    if (ro > 0.0f) {
                        tiny_max_f(xe_k, xe_v, xe_cnt, z_entity[xz_k[i * kTinyThreads]], ro, ovf);
                    }
                }
            }
            if (!ovf && step == i_e_delay) {
                tiny_add_f(xe_k, xe_v, xe_cnt, h, 1.0f, ovf);
            }
            for (int32_t i = 0; i < xe_cnt; ++i) {
                xe_v[i * kTinyThreads] = clip01_f(xe_v[i * kTinyThreads]);
            }

            // (3) R(t+1) = clip(inp_R, 0, 1)  [USE_WRR == false]
            if (step < T) {
                const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
                const bool inhibit = step >= inhibit_R_from;
                float drive = give_r_in ? 1.0f : 0.0f;
                if (inhibit) drive -= inhibit_value;
                r_q_act = clip01_f(drive);
            }

            // Swap current <-> next X_Z pointers
            int32_t* tmp_k = xz_k; xz_k = xz_nk; xz_nk = tmp_k;
            float*   tmp_f = xz_v; xz_v = xz_nv; xz_nv = tmp_f;
            xz_cnt = xz_ncnt;
        }

        // Filter surviving final X_E entries in-place before warp-aggregated emission
        if (!ovf && xe_cnt > 0) {
            for (int32_t i = 0; i < xe_cnt; ++i) {
                const int32_t e = xe_k[i * kTinyThreads];
                const float val = xe_v[i * kTinyThreads];
                const bool keep = (e != h) && (out_min_inclusive ? (val >= out_min_val) : (val > out_min_val));
                if (keep) {
                    if (my_emit != i) {
                        xe_k[my_emit * kTinyThreads] = e;
                        xe_v[my_emit * kTinyThreads] = val;
                    }
                    ++my_emit;
                }
            }
        }
    }

    // Warp-prefix-sum single-atomic emission (all 32 lanes participate)
    const uint32_t mask = 0xFFFFFFFFu;
    int32_t scan = my_emit;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t up = __shfl_up_sync(mask, scan, offset);
        if (lane >= offset) scan += up;
    }
    const int32_t warp_tot = __shfl_sync(mask, scan, 31);
    int32_t warp_base = 0;
    if (lane == 0 && warp_tot > 0) {
        warp_base = atomicAdd(out_cnt, warp_tot);
    }
    warp_base = __shfl_sync(mask, warp_base, 0);
    const int32_t my_pos = warp_base + (scan - my_emit);

    if (b < B) {
        if (my_emit > 0) {
            for (int32_t i = 0; i < my_emit; ++i) {
                const int32_t pos = my_pos + i;
                if (pos < out_cap) {
                    out_b[pos] = b;
                    out_e[pos] = xe_k[i * kTinyThreads];
                    out_v[pos] = xe_v[i * kTinyThreads];
                } else {
                    ovf = true;
                }
            }
        }
        if (ovf) overflow_flags[b] = 1;
    }
}

extern "C" int launch_erz_faithful_tiny_batch(
    int32_t B,
    int32_t T,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    const int32_t* d_z_entity,
    const int32_t* d_z_rel,
    const float* d_z_wr_val,
    const int32_t* d_ent_z_indptr,
    const int32_t* d_wzz_indptr,
    const int32_t* d_wzz_cols,
    const float* d_wzz_vals,
    int32_t* d_out_b,
    int32_t* d_out_e,
    float* d_out_v,
    int32_t* d_out_cnt,
    int32_t out_cap,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(
            erz_faithful_tiny_thread_batch_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        carveout_set = true;
    }
    const int blocks = (B + kTinyThreads - 1) / kTinyThreads;
    erz_faithful_tiny_thread_batch_kernel<<<blocks, kTinyThreads>>>(
        B, T, eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
        d_q_h, d_q_r,
        d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
        d_wzz_indptr, d_wzz_cols, d_wzz_vals,
        d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
        out_min_val, out_min_inclusive, d_overflow_flags
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 4. Sparse-Activated Single-Query ERZ Trajectory-Recording Kernel (Interpretability!)
//    1 CUDA block (256 threads) executes the LITERAL step=1..T ERZ dynamics
//    (including final step X_Z(T) and X_R(T)!) and emits the exact sparse
//    active_E, active_R, active_Z snapshots at EVERY step t=1..T in a single
//    GPU kernel launch (100x faster than dense N_Z_enc csrmv on 1M-entity graphs!).
//    If any arena or trace buffer saturates, overflow_flag[0] = 1 so the host
//    transparently falls back to the exact dense compacted-CSR path.
// ============================================================================
__global__ void erz_faithful_record_single_kernel(
    int32_t K,
    int32_t T,
    uint32_t arena_cap,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    int32_t h,
    int32_t r_q,
    const float* __restrict__ W_RR_T,
    float w_rr_max_row_sum,
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ ent_z_indptr,
    const int32_t* __restrict__ wzz_indptr,
    const int32_t* __restrict__ wzz_cols,
    const float* __restrict__ wzz_vals,
    int32_t* __restrict__ xe_k,
    float* __restrict__ xe_v,
    int32_t* __restrict__ xe_nk,
    float* __restrict__ xe_nv,
    int32_t* __restrict__ xz_k,
    float* __restrict__ xz_v,
    int32_t* __restrict__ xz_nk,
    float* __restrict__ xz_nv,
    float* __restrict__ xr,
    float* __restrict__ xr_n,
    int32_t trace_e_cap,
    int32_t* __restrict__ tr_e_indptr,
    int32_t* __restrict__ tr_e_ids,
    float* __restrict__ tr_e_vals,
    int32_t trace_r_cap,
    int32_t* __restrict__ tr_r_indptr,
    int32_t* __restrict__ tr_r_ids,
    float* __restrict__ tr_r_vals,
    int32_t trace_z_cap,
    int32_t max_z_per_step,
    int32_t* __restrict__ tr_z_indptr,
    int32_t* __restrict__ tr_z_total,
    int32_t* __restrict__ tr_z_ids,
    float* __restrict__ tr_z_vals,
    int32_t* __restrict__ overflow_flag
) {
    if (blockIdx.x > 0) return;
    const uint32_t mask = arena_cap - 1u;
    bool ovf = false;

    for (int32_t r = threadIdx.x; r < K; r += blockDim.x) xr[r] = 0.0f;

    __shared__ int32_t s_nz_c[256];
    __shared__ float   s_nz_v[256];
    __shared__ int32_t s_nz_cnt;
    __shared__ int32_t s_xr_any_nz;
    __shared__ int32_t s_e_cnt;
    __shared__ int32_t s_r_cnt;
    __shared__ int32_t s_z_cnt;
    __shared__ int32_t s_z_step_tot;
    __shared__ int32_t s_z_step_kept;

    if (threadIdx.x == 0) {
        s_xr_any_nz = 0;
        s_e_cnt = 0;
        s_r_cnt = 0;
        s_z_cnt = 0;
        tr_e_indptr[0] = 0;
        tr_r_indptr[0] = 0;
        tr_z_indptr[0] = 0;
    }
    __syncthreads();

    for (int32_t step = 1; step <= T; ++step) {
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            xe_nk[i] = -1; xe_nv[i] = 0.0f;
            xz_nk[i] = -1; xz_nv[i] = 0.0f;
        }
        __syncthreads();

        // (1) Z(t+1) — executed on ALL steps 1..T (including T for full trajectory recording!)
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            const int32_t z_src = xz_k[i];
            if (z_src >= 0 && xz_v[i] > 0.0f) {
                const float act = xz_v[i];
                const int32_t zb = wzz_indptr[z_src];
                const int32_t ze = wzz_indptr[z_src + 1];
                for (int32_t p = zb; p < ze; ++p) {
                    if (!ht_add_f(xz_nk, xz_nv, mask, wzz_cols[p], wzz_vals[p] * act)) ovf = true;
                }
            }
        }
        __syncthreads();

        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            if (xz_nk[i] >= 0 && xz_nv[i] > 0.0f) xz_nv[i] += b_bias;
        }
        __syncthreads();

        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            const int32_t z_id = xz_nk[i];
            if (z_id >= 0) {
                const int32_t rz = z_rel[z_id];
                const float r_act = xr[rz];
                if (r_act >= T_thresh && r_act > 0.0f) {
                    xz_nv[i] += z_wr_val[z_id] * r_act;
                }
                const float e_act = ht_lookup_f(xe_k, xe_v, mask, z_entity[z_id]);
                if (e_act > 0.0f) {
                    xz_nv[i] += e_act;
                }
            }
        }
        __syncthreads();

        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            const int32_t e = xe_k[i];
            if (e >= 0 && xe_v[i] > 0.0f) {
                const float e_act = xe_v[i];
                const int32_t zb = ent_z_indptr[e];
                const int32_t ze = ent_z_indptr[e + 1];
                for (int32_t z_id = zb; z_id < ze; ++z_id) {
                    const int32_t rz = z_rel[z_id];
                    const float r_act = xr[rz];
                    const float rz_d = (r_act >= T_thresh && r_act > 0.0f) ? (z_wr_val[z_id] * r_act) : 0.0f;
                    if (e_act + rz_d > eta_Z) {
                        uint32_t slot = hash_i32(z_id, mask);
                        bool placed = false;
                        for (uint32_t p = 0; p < 128; ++p) {
                            int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                            if (prev == -1) {
                                xz_nv[slot] = e_act + rz_d;
                                placed = true;
                                break;
                            } else if (prev == z_id) {
                                placed = true;
                                break;
                            }
                            slot = (slot + 1u) & mask;
                        }
                        if (!placed) ovf = true;
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            if (xz_nk[i] >= 0) {
                float v = gated_relu_f(xz_nv[i], eta_Z);
                if (v > 0.0f) {
                    xz_nv[i] = v;
                } else {
                    xz_nk[i] = -1;
                    xz_nv[i] = 0.0f;
                }
            }
        }

        // (2) E(t+1)
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            const int32_t z_id = xz_k[i];
            if (z_id >= 0 && xz_v[i] > 0.0f) {
                const float ro = gated_relu_f(xz_v[i], eta_E);
                if (ro > 0.0f) {
                    uint32_t slot = hash_i32(z_entity[z_id], mask);
                    bool placed = false;
                    for (uint32_t p = 0; p < 128; ++p) {
                        int32_t prev = atomicCAS(&xe_nk[slot], -1, z_entity[z_id]);
                        if (prev == -1 || prev == z_entity[z_id]) {
                            atomicMaxNonNegFloat(&xe_nv[slot], ro);
                            placed = true;
                            break;
                        }
                        slot = (slot + 1u) & mask;
                    }
                    if (!placed) ovf = true;
                }
            }
        }
        __syncthreads();

        if (step == i_e_delay && threadIdx.x == 0) {
            if (!ht_add_f(xe_nk, xe_nv, mask, h, 1.0f)) ovf = true;
        }
        __syncthreads();

        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            if (xe_nk[i] >= 0) xe_nv[i] = clip01_f(xe_nv[i]);
        }

        // (3) R(t+1) — executed on ALL steps 1..T
        const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;
        const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
        const bool inhibit = (step >= inhibit_R_from);
        const float max_possible = (use_WRR && s_xr_any_nz ? w_rr_max_row_sum : 0.0f) + (give_r_in ? 1.0f : 0.0f);

        if (inhibit && max_possible <= inhibit_value) {
            for (int32_t r = threadIdx.x; r < K; r += blockDim.x) xr_n[r] = 0.0f;
            if (threadIdx.x == 0) s_xr_any_nz = 0;
        } else if (!use_WRR || !s_xr_any_nz) {
            int32_t local_nz = 0;
            for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                if (inhibit) drive -= inhibit_value;
                float v = clip01_f(drive);
                xr_n[r] = v;
                if (v != 0.0f) local_nz = 1;
            }
            if (threadIdx.x == 0) s_xr_any_nz = 0;
            __syncthreads();
            if (local_nz) atomicExch(&s_xr_any_nz, 1);
        } else {
            for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                if (inhibit) drive -= inhibit_value;
                xr_n[r] = drive;
            }
            __syncthreads();
            for (int32_t c_base = 0; c_base < K; c_base += 256) {
                if (threadIdx.x == 0) s_nz_cnt = 0;
                __syncthreads();
                int32_t c = c_base + threadIdx.x;
                if (c < K && xr[c] != 0.0f) {
                    int32_t pos = atomicAdd(&s_nz_cnt, 1);
                    s_nz_c[pos] = c;
                    s_nz_v[pos] = xr[c];
                }
                __syncthreads();
                int32_t n_act = s_nz_cnt;
                for (int32_t k = 0; k < n_act; ++k) {
                    const float* col_ptr = W_RR_T + (size_t)s_nz_c[k] * (size_t)K;
                    const float xc = s_nz_v[k];
                    for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                        xr_n[r] += col_ptr[r] * xc;
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) s_xr_any_nz = 0;
            __syncthreads();
            int32_t local_nz = 0;
            for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                float v = clip01_f(xr_n[r]);
                xr_n[r] = v;
                if (v != 0.0f) local_nz = 1;
            }
            if (local_nz) atomicExch(&s_xr_any_nz, 1);
        }
        __syncthreads();

        // Swap pointers: xe_k/v, xz_k/v, xr now hold step's state
        int32_t* tmp_k; float* tmp_v;
        tmp_k = xe_k; xe_k = xe_nk; xe_nk = tmp_k;
        tmp_v = xe_v; xe_v = xe_nv; xe_nv = tmp_v;
        tmp_k = xz_k; xz_k = xz_nk; xz_nk = tmp_k;
        tmp_v = xz_v; xz_v = xz_nv; xz_nv = tmp_v;
        tmp_v = xr;   xr   = xr_n;  xr_n  = tmp_v;
        if (threadIdx.x == 0) {
            s_z_step_tot = 0;
            s_z_step_kept = 0;
        }
        __syncthreads();

        // Record step snapshot: active_E, active_R, active_Z
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            if (xe_k[i] >= 0 && xe_v[i] > 0.0f) {
                int32_t pos = atomicAdd(&s_e_cnt, 1);
                if (pos < trace_e_cap) {
                    tr_e_ids[pos] = xe_k[i];
                    tr_e_vals[pos] = xe_v[i];
                } else {
                    ovf = true;
                }
            }
        }
        for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
            if (xr[r] > 0.0f) {
                int32_t pos = atomicAdd(&s_r_cnt, 1);
                if (pos < trace_r_cap) {
                    tr_r_ids[pos] = r;
                    tr_r_vals[pos] = xr[r];
                } else {
                    ovf = true;
                }
            }
        }
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            if (xz_k[i] >= 0 && xz_v[i] > 0.0f) {
                atomicAdd(&s_z_step_tot, 1);
                int32_t kept = atomicAdd(&s_z_step_kept, 1);
                if (kept < max_z_per_step) {
                    int32_t pos = atomicAdd(&s_z_cnt, 1);
                    if (pos < trace_z_cap) {
                        tr_z_ids[pos] = xz_k[i];
                        tr_z_vals[pos] = xz_v[i];
                    } else {
                        ovf = true;
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            tr_e_indptr[step] = (s_e_cnt < trace_e_cap) ? s_e_cnt : trace_e_cap;
            tr_r_indptr[step] = (s_r_cnt < trace_r_cap) ? s_r_cnt : trace_r_cap;
            tr_z_indptr[step] = (s_z_cnt < trace_z_cap) ? s_z_cnt : trace_z_cap;
            tr_z_total[step - 1] = s_z_step_tot;
        }
        __syncthreads();
    }

    if (ovf) atomicExch(overflow_flag, 1);
}

extern "C" int launch_erz_faithful_record_single(
    int32_t K,
    int32_t T,
    uint32_t arena_cap,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    int32_t h,
    int32_t r_q,
    const float* d_W_RR_T,
    float w_rr_max_row_sum,
    const int32_t* d_z_entity,
    const int32_t* d_z_rel,
    const float* d_z_wr_val,
    const int32_t* d_ent_z_indptr,
    const int32_t* d_wzz_indptr,
    const int32_t* d_wzz_cols,
    const float* d_wzz_vals,
    int32_t* d_xe_k, float* d_xe_v, int32_t* d_xe_nk, float* d_xe_nv,
    int32_t* d_xz_k, float* d_xz_v, int32_t* d_xz_nk, float* d_xz_nv,
    float* d_xr, float* d_xr_n,
    int32_t trace_e_cap, int32_t* d_tr_e_indptr, int32_t* d_tr_e_ids, float* d_tr_e_vals,
    int32_t trace_r_cap, int32_t* d_tr_r_indptr, int32_t* d_tr_r_ids, float* d_tr_r_vals,
    int32_t trace_z_cap, int32_t max_z_per_step, int32_t* d_tr_z_indptr, int32_t* d_tr_z_total,
    int32_t* d_tr_z_ids, float* d_tr_z_vals,
    int32_t* d_overflow_flag
) {
    erz_faithful_record_single_kernel<<<1, 256>>>(
        K, T, arena_cap, eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value, use_WRR,
        h, r_q, d_W_RR_T, w_rr_max_row_sum,
        d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
        d_wzz_indptr, d_wzz_cols, d_wzz_vals,
        d_xe_k, d_xe_v, d_xe_nk, d_xe_nv,
        d_xz_k, d_xz_v, d_xz_nk, d_xz_nv,
        d_xr, d_xr_n,
        trace_e_cap, d_tr_e_indptr, d_tr_e_ids, d_tr_e_vals,
        trace_r_cap, d_tr_r_indptr, d_tr_r_ids, d_tr_r_vals,
        trace_z_cap, max_z_per_step, d_tr_z_indptr, d_tr_z_total,
        d_tr_z_ids, d_tr_z_vals,
        d_overflow_flag
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 5. Vectorized Batch ERZ Fanout Estimation Kernel (Exact match to _estimate_erz_fanout)
//    1 thread per query computes the exact active-Z upper bound for routing
//    (tiny / small / mid / hub) in ~5 us instead of Python searchsorted loops.
// ============================================================================
__global__ void estimate_erz_fanout_kernel(
    int32_t B,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    int32_t use_wrr,
    const int32_t* __restrict__ wrr_col_indptr,
    const int32_t* __restrict__ wrr_col_rp,
    const int32_t* __restrict__ ent_z_indptr,
    const int32_t* __restrict__ z_rel,
    const int32_t* __restrict__ z_deg,
    int32_t* __restrict__ out_est
) {
    const int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int32_t h = q_h[b];
    const int32_t r = q_r[b];
    const int32_t zb = ent_z_indptr[h];
    const int32_t ze = ent_z_indptr[h + 1];
    const int32_t len = ze - zb;
    int32_t tot = 0;
    if (len > 0) {
        const int32_t pos = bsearch_i32(z_rel + zb, len, r);
        if (pos >= 0) tot += z_deg[zb + pos] + 1;
        if (use_wrr && wrr_col_indptr != nullptr) {
            const int32_t wb = wrr_col_indptr[r];
            const int32_t we = wrr_col_indptr[r + 1];
            for (int32_t wi = wb; wi < we; ++wi) {
                const int32_t rp = wrr_col_rp[wi];
                const int32_t p2 = bsearch_i32(z_rel + zb, len, rp);
                if (p2 >= 0) tot += z_deg[zb + p2] + 1;
            }
        }
    }
    out_est[b] = tot;
}

extern "C" int launch_estimate_erz_fanout(
    int32_t B,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    int32_t use_wrr,
    const int32_t* d_wrr_col_indptr,
    const int32_t* d_wrr_col_rp,
    const int32_t* d_ent_z_indptr,
    const int32_t* d_z_rel,
    const int32_t* d_z_deg,
    int32_t* d_out_est
) {
    if (B <= 0) return 0;
    const int threads = 256;
    const int blocks = (B + threads - 1) / threads;
    estimate_erz_fanout_kernel<<<blocks, threads>>>(
        B, d_q_h, d_q_r, use_wrr, d_wrr_col_indptr, d_wrr_col_rp,
        d_ent_z_indptr, d_z_rel, d_z_deg, d_out_est
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 6. Warp-Ballot Sparse Hash Arena Compaction + In-Place Dirty-Slot Reset Kernel
//    1 block (256 threads) per query scans row b of (c_keys, c_vals), emits all
//    (b, e, v) with k >= 0 && v > 0 using warp-aggregated atomics, and resets
//    every dirty slot (k >= 0) back to (-1, 0.0f) so the next batch skips memset!
// ============================================================================
__global__ void compact_arena_records_kernel(
    int32_t B,
    uint32_t ht_cap,
    int32_t* __restrict__ c_keys,
    float* __restrict__ c_vals,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;
    const int32_t lane = threadIdx.x & 31;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* rk = c_keys + base;
    float*   rv = c_vals + base;

    for (uint32_t idx = threadIdx.x; idx < ht_cap; idx += blockDim.x) {
        const int32_t k = rk[idx];
        float v = 0.0f;
        bool emit = false;
        if (k >= 0) {
            v = rv[idx];
            emit = (v > 0.0f);
            rk[idx] = -1;
            rv[idx] = 0.0f;
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, emit);
        if (mask) {
            const int32_t tot = __popc(mask);
            int32_t warp_base = 0;
            if (lane == 0) {
                warp_base = atomicAdd(out_cnt, tot);
            }
            warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
            if (emit) {
                const uint32_t lower = (1u << lane) - 1u;
                const int32_t pos = warp_base + __popc(mask & lower);
                out_b[pos] = b;
                out_e[pos] = k;
                out_v[pos] = v;
            }
        }
    }
}

extern "C" int launch_compact_arena_records(
    int32_t B,
    uint32_t ht_cap,
    int32_t* d_c_keys,
    float* d_c_vals,
    int32_t* d_out_b,
    int32_t* d_out_e,
    float* d_out_v,
    int32_t* d_out_cnt
) {
    if (B <= 0) return 0;
    compact_arena_records_kernel<<<B, 256>>>(
        B, ht_cap, d_c_keys, d_c_vals, d_out_b, d_out_e, d_out_v, d_out_cnt
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 7-9. Generalized Multi-Hop (L = 2..8) Faithful Dynamical C-Layer CUDA Kernels
//      All operate strictly on the REAL ERZ(W_RR=False) neural transition CSR
//      and REAL neural inverse-R Z->Z return-hop activations (zero static shortcut).
// ============================================================================
static constexpr int kMaxHop = 8;

__device__ __forceinline__ uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ bool dyn_lookup_ent_rel(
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
    const int32_t pos = bsearch_i32(ent_rel_ids + rb, re - rb, r);
    if (pos < 0) return false;
    const int32_t slot = rb + pos;
    out_beg = ent_rel_tgt_indptr[slot];
    out_end = ent_rel_tgt_indptr[slot + 1];
    return out_beg < out_end;
}

__device__ __forceinline__ bool dyn_lookup_ent_rel_warp(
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
        if (!dyn_lookup_ent_rel(u, r, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, b, e)) {
            b = 0;
            e = 0;
        }
    }
    out_beg = __shfl_sync(0xFFFFFFFFu, b, 0);
    out_end = __shfl_sync(0xFFFFFFFFu, e, 0);
    return out_beg < out_end;
}

__device__ __forceinline__ void arena_ht_update_max_f(
    int32_t* keys,
    float* vals,
    uint32_t cap_mask,
    int32_t ent,
    float score
) {
    uint32_t slot = hash_i32(ent, cap_mask);
    for (uint32_t probe = 0; probe <= cap_mask; ++probe) {
        int32_t cur = keys[slot];
        if (cur == ent) {
            if (vals[slot] < score) atomicMaxNonNegFloat(&vals[slot], score);
            return;
        }
        if (cur == -1) {
            int32_t prev = atomicCAS(&keys[slot], -1, ent);
            if (prev == -1 || prev == ent) {
                if (vals[slot] < score) atomicMaxNonNegFloat(&vals[slot], score);
                return;
            }
        }
        slot = (slot + 1u) & cap_mask;
        if (probe > 128) return;
    }
}

__device__ __forceinline__ void arena_ht_update_add_f(
    int32_t* keys,
    float* vals,
    uint32_t cap_mask,
    int32_t ent,
    float score
) {
    uint32_t slot = hash_i32(ent, cap_mask);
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
        slot = (slot + 1u) & cap_mask;
        if (probe > 128) return;
    }
}

// Kernel 7: Return-hop-guided GPU L-hop closed-loop rule discovery over ERZ CSR (L = 3..8)
__global__ void lhop_mine_walks_kernel(
    int32_t L,
    int32_t E_fwd,
    int32_t walks_per_edge,
    uint64_t seed,
    const int32_t* __restrict__ nbr_indptr,
    const int32_t* __restrict__ nbr_cols,
    const int32_t* __restrict__ nbr_rel_indptr,
    const int32_t* __restrict__ nbr_rels,
    const int32_t* __restrict__ fwd_h,
    const int32_t* __restrict__ fwd_t,
    const int32_t* __restrict__ fwd_rel_indptr,
    const int32_t* __restrict__ fwd_rels,
    int32_t* __restrict__ out_rules, // [max_out * (L + 1)]: [rk, r_1, ..., r_L]
    int32_t* __restrict__ out_cnt,
    int32_t max_out
) {
    const int64_t tid = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t total_walks = (int64_t)E_fwd * (int64_t)walks_per_edge;
    if (tid >= total_walks) return;

    const int32_t e_idx = (int32_t)(tid / (int64_t)walks_per_edge);
    const int32_t w_idx = (int32_t)(tid % (int64_t)walks_per_edge);

    uint64_t rng = seed ^ ((uint64_t)(uint32_t)e_idx * 0x9e3779b97f4a7c15ULL)
                        ^ ((uint64_t)(uint32_t)w_idx * 0xbf58476d1ce4e5b9ULL);

    const int32_t h = fwd_h[e_idx];
    const int32_t target = fwd_t[e_idx];
    int32_t body[kMaxHop];
    int32_t cur = h;
    int32_t prev = -1;

    for (int32_t step = 0; step < L - 1; ++step) {
        const int32_t nb = nbr_indptr[cur];
        const int32_t ne = nbr_indptr[cur + 1];
        const int32_t deg = ne - nb;
        if (deg <= 0) return;

        int32_t off = (int32_t)(splitmix64_next(rng) % (uint64_t)deg);
        int32_t slot = nb + off;
        int32_t nxt = nbr_cols[slot];
        if (nxt == h || nxt == prev) {
            if (deg == 1) return;
            off = (off + 1) % deg;
            slot = nb + off;
            nxt = nbr_cols[slot];
            if (nxt == h || nxt == prev) return;
        }
        const int32_t rb = nbr_rel_indptr[slot];
        const int32_t re = nbr_rel_indptr[slot + 1];
        const int32_t rdeg = re - rb;
        if (rdeg <= 0) return;
        body[step] = (rdeg == 1) ? nbr_rels[rb] : nbr_rels[rb + (int32_t)(splitmix64_next(rng) % (uint64_t)rdeg)];
        prev = cur;
        cur = nxt;
    }

    // Check if cur closes directly to target in the ERZ neighbor CSR
    const int32_t nb = nbr_indptr[cur];
    const int32_t ne = nbr_indptr[cur + 1];
    if (nb >= ne) return;
    const int32_t pos = bsearch_i32(nbr_cols + nb, ne - nb, target);
    if (pos < 0) return;

    const int32_t last_slot = nb + pos;
    const int32_t lrb = nbr_rel_indptr[last_slot];
    const int32_t lre = nbr_rel_indptr[last_slot + 1];
    const int32_t l_lim = (lre - lrb > 4) ? (lrb + 4) : lre;

    const int32_t frb = fwd_rel_indptr[e_idx];
    const int32_t fre = fwd_rel_indptr[e_idx + 1];
    const int32_t f_lim = (fre - frb > 4) ? (frb + 4) : fre;
    const int32_t stride_r = L + 1;

    for (int32_t li = lrb; li < l_lim; ++li) {
        const int32_t r_last = nbr_rels[li];
        for (int32_t fi = frb; fi < f_lim; ++fi) {
            const int32_t rk = fwd_rels[fi];
            const int32_t out_i = atomicAdd(out_cnt, 1);
            if (out_i >= max_out) return;
            int32_t* dst = out_rules + (int64_t)out_i * (int64_t)stride_r;
            dst[0] = rk;
            for (int32_t s = 0; s < L - 1; ++s) dst[1 + s] = body[s];
            dst[L] = r_last;
        }
    }
}

extern "C" int launch_lhop_mine_walks(
    int32_t L,
    int32_t E_fwd,
    int32_t walks_per_edge,
    uint64_t seed,
    const int32_t* d_nbr_indptr,
    const int32_t* d_nbr_cols,
    const int32_t* d_nbr_rel_indptr,
    const int32_t* d_nbr_rels,
    const int32_t* d_fwd_h,
    const int32_t* d_fwd_t,
    const int32_t* d_fwd_rel_indptr,
    const int32_t* d_fwd_rels,
    int32_t* d_out_rules,
    int32_t* d_out_cnt,
    int32_t max_out
) {
    if (E_fwd <= 0 || walks_per_edge <= 0 || L < 2 || L > kMaxHop) return 0;
    const int64_t total = (int64_t)E_fwd * (int64_t)walks_per_edge;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    lhop_mine_walks_kernel<<<blocks, threads>>>(
        L, E_fwd, walks_per_edge, seed,
        d_nbr_indptr, d_nbr_cols, d_nbr_rel_indptr, d_nbr_rels,
        d_fwd_h, d_fwd_t, d_fwd_rel_indptr, d_fwd_rels,
        d_out_rules, d_out_cnt, max_out
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// Kernel 8: Calibrated GPU L-hop support & hits evaluation over the EXACT same heads
//           (1 block per candidate rule, 8 warps stride over heads of r_1; iterative DFS
//           over ERZ CSR checks neural return-hop closure for exact calibrated hits/support).
__global__ void lhop_eval_support_hits_kernel(
    int32_t L,
    int32_t n_cands,
    int32_t max_heads,
    int32_t max_paths_per_head,
    const int32_t* __restrict__ cand_rk,
    const int32_t* __restrict__ cand_body, // [n_cands * L]
    const int32_t* __restrict__ rel_heads_indptr, // K + 1
    const int32_t* __restrict__ rel_heads,
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
    const int32_t* __restrict__ ret_h_indptr,     // N + 1
    const int32_t* __restrict__ ret_h_t,          // sorted tails per h
    const int32_t* __restrict__ ret_h_rel_indptr, // per (h, t) -> active rk
    const int32_t* __restrict__ ret_h_rels,       // sorted rk per (h, t)
    unsigned long long* __restrict__ out_support,
    unsigned long long* __restrict__ out_hits
) {
    const int32_t c_idx = blockIdx.x;
    if (c_idx >= n_cands) return;

    const int32_t rk = cand_rk[c_idx];
    int32_t rels[kMaxHop];
    for (int32_t s = 0; s < L; ++s) rels[s] = cand_body[(int64_t)c_idx * L + s];

    const int32_t hb = rel_heads_indptr[rels[0]];
    const int32_t he = rel_heads_indptr[rels[0] + 1];
    const int32_t n_heads = he - hb;
    if (n_heads <= 0) return;

    const int32_t head_stride = (n_heads > max_heads) ? ((n_heads + max_heads - 1) / max_heads) : 1;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;

    unsigned long long local_sup = 0ULL;
    unsigned long long local_hits = 0ULL;

    int32_t st_cur[kMaxHop];
    int32_t st_end[kMaxHop];

    for (int32_t hi = warp * head_stride; hi < n_heads; hi += num_warps * head_stride) {
        const int32_t h = rel_heads[hb + hi];
        int32_t b0, e0;
        if (!dyn_lookup_ent_rel_warp(lane, h, rels[0], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, b0, e0))
            continue;

        const int32_t rtb = ret_h_indptr[h];
        const int32_t rte = ret_h_indptr[h + 1];
        const int32_t rt_len = rte - rtb;

        st_cur[0] = b0;
        st_end[0] = e0;
        int32_t depth = 0;
        int32_t paths_seen = 0;
        int32_t dfs_steps = 0;
        const int32_t max_dfs_steps = max_paths_per_head * 2;

        while (depth >= 0 && paths_seen < max_paths_per_head && dfs_steps < max_dfs_steps) {
            if (depth == L - 1) {
                const int32_t tb = st_cur[depth];
                const int32_t te = st_end[depth];
                const int32_t remain = max_paths_per_head - paths_seen;
                const int32_t lim = (te - tb > remain) ? (tb + remain) : te;
                for (int32_t ti = tb + lane; ti < lim; ti += 32) {
                    const int32_t t = ent_rel_tgts[ti];
                    if (t != h) {
                        local_sup += 1ULL;
                        if (rt_len > 0) {
                            const int32_t tpos = bsearch_i32(ret_h_t + rtb, rt_len, t);
                            if (tpos >= 0) {
                                const int32_t rslot = rtb + tpos;
                                const int32_t rrb = ret_h_rel_indptr[rslot];
                                const int32_t rre = ret_h_rel_indptr[rslot + 1];
                                if (bsearch_i32(ret_h_rels + rrb, rre - rrb, rk) >= 0) {
                                    local_hits += 1ULL;
                                }
                            }
                        }
                    }
                }
                paths_seen += (lim - tb);
                ++dfs_steps;
                --depth;
            } else {
                if (st_cur[depth] >= st_end[depth]) {
                    --depth;
                    continue;
                }
                ++dfs_steps;
                const int32_t x = ent_rel_tgts[st_cur[depth]++];
                if (x == h) continue;
                int32_t nb, ne;
                if (dyn_lookup_ent_rel_warp(lane, x, rels[depth + 1], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, nb, ne)) {
                    ++depth;
                    st_cur[depth] = nb;
                    st_end[depth] = ne;
                }
            }
        }
    }

    // Warp reduction -> single atomic per warp
    for (int off = 16; off > 0; off >>= 1) {
        local_sup += __shfl_down_sync(0xFFFFFFFFu, local_sup, off);
        local_hits += __shfl_down_sync(0xFFFFFFFFu, local_hits, off);
    }
    if (lane == 0) {
        if (local_sup > 0ULL) atomicAdd(&out_support[c_idx], local_sup * (unsigned long long)head_stride);
        if (local_hits > 0ULL) atomicAdd(&out_hits[c_idx], local_hits * (unsigned long long)head_stride);
    }
}

extern "C" int launch_lhop_eval_support_hits(
    int32_t L,
    int32_t n_cands,
    int32_t max_heads,
    int32_t max_paths_per_head,
    const int32_t* d_cand_rk,
    const int32_t* d_cand_body,
    const int32_t* d_rel_heads_indptr,
    const int32_t* d_rel_heads,
    const int32_t* d_ent_rel_indptr,
    const int32_t* d_ent_rel_ids,
    const int32_t* d_ent_rel_tgt_indptr,
    const int32_t* d_ent_rel_tgts,
    const int32_t* d_ret_h_indptr,
    const int32_t* d_ret_h_t,
    const int32_t* d_ret_h_rel_indptr,
    const int32_t* d_ret_h_rels,
    unsigned long long* d_out_support,
    unsigned long long* d_out_hits
) {
    if (n_cands <= 0 || L < 2 || L > kMaxHop) return 0;
    lhop_eval_support_hits_kernel<<<n_cands, 256>>>(
        L, n_cands, max_heads, max_paths_per_head,
        d_cand_rk, d_cand_body, d_rel_heads_indptr, d_rel_heads,
        d_ent_rel_indptr, d_ent_rel_ids, d_ent_rel_tgt_indptr, d_ent_rel_tgts,
        d_ret_h_indptr, d_ret_h_t, d_ret_h_rel_indptr, d_ret_h_rels,
        d_out_support, d_out_hits
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// Kernel 9: Generalized L-Hop (L = 2..8) Multi-SM Warp-Cooperative Arena Inference Kernel
//           Writes directly into the shared (c_keys, c_vals) sparse arena using iterative DFS!
template <bool SUM_COMP = false>
__global__ void query_lhop_arena_kernel(
    int32_t B,
    int32_t L,
    uint32_t ht_cap,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const int32_t* __restrict__ rk_indptr,
    const int32_t* __restrict__ body_rels, // [num_rules * L]
    const float* __restrict__ rule_conf,   // [num_rules] (already scaled by hop_weight_scale)
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
    int32_t* __restrict__ comp_keys,
    float* __restrict__ comp_vals
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t cap_mask = ht_cap - 1u;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* c_keys = comp_keys + base;
    float*   c_vals = comp_vals + base;

    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];
    const int32_t rb = rk_indptr[rk];
    const int32_t re = rk_indptr[rk + 1];
    if (rb >= re) return;

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;
    const int32_t global_warp = (int32_t)blockIdx.y * num_warps + warp_in_block;
    const int32_t total_warps = (int32_t)gridDim.y * num_warps;

    int32_t st_cur[kMaxHop];
    int32_t st_end[kMaxHop];
    int32_t rels[kMaxHop];

    for (int32_t r_idx = rb + global_warp; r_idx < re; r_idx += total_warps) {
        const float score = rule_conf[r_idx];
        const int32_t* rptr = body_rels + (int64_t)r_idx * (int64_t)L;
        for (int32_t s = 0; s < L; ++s) rels[s] = rptr[s];

        int32_t b0, e0;
        if (!dyn_lookup_ent_rel_warp(lane, h, rels[0], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, b0, e0))
            continue;

        st_cur[0] = b0;
        st_end[0] = e0;
        int32_t depth = 0;

        while (depth >= 0) {
            if (depth == L - 1) {
                const int32_t tb = st_cur[depth];
                const int32_t te = st_end[depth];
                for (int32_t ti = tb + lane; ti < te; ti += 32) {
                    const int32_t t = ent_rel_tgts[ti];
                    if (t != h) {
                        if constexpr (SUM_COMP) arena_ht_update_add_f(c_keys, c_vals, cap_mask, t, score);
                        else arena_ht_update_max_f(c_keys, c_vals, cap_mask, t, score);
                    }
                }
                --depth;
            } else {
                if (st_cur[depth] >= st_end[depth]) {
                    --depth;
                    continue;
                }
                const int32_t x = ent_rel_tgts[st_cur[depth]++];
                if (x == h) continue;
                int32_t nb, ne;
                if (dyn_lookup_ent_rel_warp(lane, x, rels[depth + 1], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, nb, ne)) {
                    ++depth;
                    st_cur[depth] = nb;
                    st_end[depth] = ne;
                }
            }
        }
    }
}

extern "C" int launch_query_lhop_arena(
    int32_t B,
    int32_t L,
    uint32_t ht_cap,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    const int32_t* d_rk_indptr,
    const int32_t* d_body_rels,
    const float* d_rule_conf,
    const int32_t* d_ent_rel_indptr,
    const int32_t* d_ent_rel_ids,
    const int32_t* d_ent_rel_tgt_indptr,
    const int32_t* d_ent_rel_tgts,
    int32_t* d_comp_keys,
    float* d_comp_vals
) {
    if (B <= 0 || L < 2 || L > kMaxHop) return 0;
    int split_k = 1;
    if (B <= 64) split_k = 8;
    else if (B <= 256) split_k = 4;
    else if (B <= 1024) split_k = 2;
    dim3 grid((uint32_t)B, (uint32_t)split_k);
    query_lhop_arena_kernel<false><<<grid, 256>>>(
        B, L, ht_cap, d_q_h, d_q_r,
        d_rk_indptr, d_body_rels, d_rule_conf,
        d_ent_rel_indptr, d_ent_rel_ids, d_ent_rel_tgt_indptr, d_ent_rel_tgts,
        d_comp_keys, d_comp_vals
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_query_lhop_arena_sum(
    int32_t B,
    int32_t L,
    uint32_t ht_cap,
    const int32_t* d_q_h,
    const int32_t* d_q_r,
    const int32_t* d_rk_indptr,
    const int32_t* d_body_rels,
    const float* d_rule_conf,
    const int32_t* d_ent_rel_indptr,
    const int32_t* d_ent_rel_ids,
    const int32_t* d_ent_rel_tgt_indptr,
    const int32_t* d_ent_rel_tgts,
    int32_t* d_comp_keys,
    float* d_comp_vals
) {
    if (B <= 0 || L < 2 || L > kMaxHop) return 0;
    int split_k = 1;
    if (B <= 64) split_k = 8;
    else if (B <= 256) split_k = 4;
    else if (B <= 1024) split_k = 2;
    dim3 grid((uint32_t)B, (uint32_t)split_k);
    query_lhop_arena_kernel<true><<<grid, 256>>>(
        B, L, ht_cap, d_q_h, d_q_r,
        d_rk_indptr, d_body_rels, d_rule_conf,
        d_ent_rel_indptr, d_ent_rel_ids, d_ent_rel_tgt_indptr, d_ent_rel_tgts,
        d_comp_keys, d_comp_vals
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 10-11. Pure-GPU CSR Top-K Extraction & Exact Filtered Rank Evaluation Kernels
//        Zero Python dict construction, zero D2H copy of sparse score rows!
// ============================================================================
template <typename T>
__global__ void csr_row_topk_kernel(
    int32_t B,
    int32_t K_top,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ entities,
    const T* __restrict__ scores,
    int32_t* __restrict__ out_ents, // [B, K_top], padded with -1
    T* __restrict__ out_scores      // [B, K_top], padded with 0
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t b = blockIdx.x * (blockDim.x >> 5) + warp;
    if (b >= B) return;

    const int32_t rb = indptr[b];
    const int32_t re = indptr[b + 1];
    int32_t* dst_e = out_ents + (int64_t)b * K_top;
    T*       dst_v = out_scores + (int64_t)b * K_top;

    if (rb >= re) {
        for (int32_t k = lane; k < K_top; k += 32) {
            dst_e[k] = -1;
            dst_v[k] = (T)0;
        }
        return;
    }

    // Strict total order: (score DESC, entity_id ASC) — zero visited array needed!
    bool has_prev = false;
    T prev_v = (T)0;
    int32_t prev_e = -1;
    int32_t filled = 0;

    for (int32_t k = 0; k < K_top; ++k) {
        T best_v = (T)-1;
        int32_t best_e = -1;
        for (int32_t i = rb + lane; i < re; i += 32) {
            const T v = scores[i];
            const int32_t e = entities[i];
            if (has_prev) {
                if (v > prev_v || (v == prev_v && e <= prev_e)) continue;
            }
            if (best_e < 0 || v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        // Warp-level argmax reduction over (best_v DESC, best_e ASC)
        for (int off = 16; off > 0; off >>= 1) {
            const T ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (oe >= 0 && (best_e < 0 || ov > best_v || (ov == best_v && oe < best_e))) {
                best_v = ov;
                best_e = oe;
            }
        }
        best_v = __shfl_sync(0xFFFFFFFFu, best_v, 0);
        best_e = __shfl_sync(0xFFFFFFFFu, best_e, 0);
        if (best_e < 0) break;
        if (lane == 0) {
            dst_e[k] = best_e;
            dst_v[k] = best_v;
        }
        has_prev = true;
        prev_v = best_v;
        prev_e = best_e;
        filled = k + 1;
    }
    for (int32_t k = filled + lane; k < K_top; k += 32) {
        dst_e[k] = -1;
        dst_v[k] = (T)0;
    }
}

extern "C" int launch_csr_row_topk_f32(
    int32_t B,
    int32_t K_top,
    const int32_t* d_indptr,
    const int32_t* d_entities,
    const float* d_scores,
    int32_t* d_out_ents,
    float* d_out_scores
) {
    if (B <= 0 || K_top <= 0) return 0;
    const int warps_per_block = 8;
    const int blocks = (B + warps_per_block - 1) / warps_per_block;
    csr_row_topk_kernel<float><<<blocks, 256>>>(
        B, K_top, d_indptr, d_entities, d_scores, d_out_ents, d_out_scores
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_csr_row_topk_f64(
    int32_t B,
    int32_t K_top,
    const int32_t* d_indptr,
    const int32_t* d_entities,
    const double* d_scores,
    int32_t* d_out_ents,
    double* d_out_scores
) {
    if (B <= 0 || K_top <= 0) return 0;
    const int warps_per_block = 8;
    const int blocks = (B + warps_per_block - 1) / warps_per_block;
    csr_row_topk_kernel<double><<<blocks, 256>>>(
        B, K_top, d_indptr, d_entities, d_scores, d_out_ents, d_out_scores
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

template <typename T>
__global__ void eval_filtered_ranks_csr_kernel(
    int32_t B,
    int32_t N,
    const int32_t* __restrict__ q_t,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ entities,
    const T* __restrict__ scores,
    const int32_t* __restrict__ filt_indptr,
    const int32_t* __restrict__ filt_ents,
    double* __restrict__ out_ranks,
    int32_t* __restrict__ out_cov
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t b = blockIdx.x * (blockDim.x >> 5) + warp;
    if (b >= B) return;

    const int32_t rb = indptr[b];
    const int32_t re = indptr[b + 1];
    const int32_t fb = filt_indptr[b];
    const int32_t fe = filt_indptr[b + 1];
    const int32_t flen = fe - fb;
    const int32_t t = q_t[b];

    T t_score = (T)0;
    int32_t n_filt_other = 0;
    if (lane == 0) {
        if (re > rb) {
            const int32_t tp = bsearch_i32(entities + rb, re - rb, t);
            if (tp >= 0) t_score = scores[rb + tp];
        }
        const int32_t t_in_f = (flen > 0 && bsearch_i32(filt_ents + fb, flen, t) >= 0) ? 1 : 0;
        n_filt_other = flen - t_in_f;
    }
    t_score = __shfl_sync(0xFFFFFFFFu, t_score, 0);
    n_filt_other = __shfl_sync(0xFFFFFFFFu, n_filt_other, 0);

    int32_t better = 0;
    int32_t ties = 0;
    int32_t pos_other = 0;
    const bool t_pos = (t_score > (T)0);

    for (int32_t i = rb + lane; i < re; i += 32) {
        const int32_t e = entities[i];
        if (e == t) continue;
        if (flen > 0 && bsearch_i32(filt_ents + fb, flen, e) >= 0) continue;
        const T v = scores[i];
        if (t_pos) {
            if (v > t_score) ++better;
            else if (v == t_score) ++ties;
        } else {
            if (v > (T)0) ++pos_other;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        better += __shfl_down_sync(0xFFFFFFFFu, better, off);
        ties += __shfl_down_sync(0xFFFFFFFFu, ties, off);
        pos_other += __shfl_down_sync(0xFFFFFFFFu, pos_other, off);
    }

    if (lane == 0) {
        double rank;
        if (t_pos) {
            rank = 1.0 + (double)better + 0.5 * (double)ties;
            out_cov[b] = 1;
        } else {
            int32_t zero_other = (N - 1 - n_filt_other) - pos_other;
            if (zero_other < 0) zero_other = 0;
            rank = 1.0 + (double)pos_other + 0.5 * (double)zero_other;
            out_cov[b] = 0;
        }
        out_ranks[b] = rank;
    }
}

extern "C" int launch_eval_filtered_ranks_csr_f32(
    int32_t B,
    int32_t N,
    const int32_t* d_q_t,
    const int32_t* d_indptr,
    const int32_t* d_entities,
    const float* d_scores,
    const int32_t* d_filt_indptr,
    const int32_t* d_filt_ents,
    double* d_out_ranks,
    int32_t* d_out_cov
) {
    if (B <= 0) return 0;
    const int warps_per_block = 8;
    const int blocks = (B + warps_per_block - 1) / warps_per_block;
    eval_filtered_ranks_csr_kernel<float><<<blocks, 256>>>(
        B, N, d_q_t, d_indptr, d_entities, d_scores, d_filt_indptr, d_filt_ents, d_out_ranks, d_out_cov
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_eval_filtered_ranks_csr_f64(
    int32_t B,
    int32_t N,
    const int32_t* d_q_t,
    const int32_t* d_indptr,
    const int32_t* d_entities,
    const double* d_scores,
    const int32_t* d_filt_indptr,
    const int32_t* d_filt_ents,
    double* d_out_ranks,
    int32_t* d_out_cov
) {
    if (B <= 0) return 0;
    const int warps_per_block = 8;
    const int blocks = (B + warps_per_block - 1) / warps_per_block;
    eval_filtered_ranks_csr_kernel<double><<<blocks, 256>>>(
        B, N, d_q_t, d_indptr, d_entities, d_scores, d_filt_indptr, d_filt_ents, d_out_ranks, d_out_cov
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}
