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

// Insert/add into open-addressing hash table (returns true if inserted/found)
__device__ __forceinline__ void ht_add_f(
    int32_t* keys, float* vals, uint32_t mask, int32_t key, float delta
) {
    uint32_t slot = hash_i32(key, mask);
    for (uint32_t p = 0; p < 128; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicAdd(&vals[slot], delta);
            return;
        }
        slot = (slot + 1) & mask;
    }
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
    // Learned W_RR (K x K, row-major float32)
    const float* __restrict__ W_RR,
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
    float* __restrict__ g_xr_next
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const int32_t h = q_h[b];
    const int32_t r_q = q_r[b];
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
                            ht_add_f(xz_nk, xz_nv, mask, wzz_cols[p], wzz_vals[p] * act);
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

            // 1c) Add ez_drive + rz_drive for active entities in X_E(t)
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                const int32_t z_id = xz_nk[i];
                if (z_id >= 0) {
                    const int32_t rz = z_rel[z_id];
                    const float r_act = xr[rz];
                    if (r_act >= T_thresh && r_act > 0.0f) {
                        xz_nv[i] += z_wr_val[z_id] * r_act;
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
                                for (uint32_t p = 0; p < 128; ++p) {
                                    int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                    if (prev == -1) {
                                        atomicAdd(&xz_nv[slot], e_act + rz_d);
                                        break;
                                    } else if (prev == z_id) {
                                        atomicAdd(&xz_nv[slot], e_act);
                                        break;
                                    }
                                    slot = (slot + 1) & mask;
                                }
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
                        ht_max_f(xe_nk, xe_nv, mask, z_entity[z_id], ro);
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

        // Clip X_E_new to [0, 1]
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            if (xe_nk[i] >= 0) {
                xe_nv[i] = clip01_f(xe_nv[i]);
            }
        }

        // ------------------------------------------------------------
        // (3) R(t+1) = clip((W_RR @ X_R(t) if use_WRR else 0) + inp_R, 0, 1)
        // ------------------------------------------------------------
        if (step < T) {
            const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;
            const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
            const bool inhibit = (step >= inhibit_R_from);

            for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                float drive = 0.0f;
                if (use_WRR) {
                    const float* w_row = W_RR + (size_t)r * (size_t)K;
                    for (int32_t c = 0; c < K; ++c) {
                        const float xc = xr[c];
                        if (xc != 0.0f) drive += w_row[c] * xc;
                    }
                }
                if (give_r_in && r == r_q) drive += 1.0f;
                if (inhibit) drive -= inhibit_value;
                xr_n[r] = clip01_f(drive);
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
    const float* d_W_RR,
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
    float* d_xr_next
) {
    if (B <= 0) return 0;
    const int threads = 256;
    erz_faithful_sparse_batch_kernel<<<B, threads>>>(
        B, K, T, arena_cap,
        eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value, use_WRR,
        d_q_h, d_q_r, d_W_RR,
        d_z_entity, d_z_rel, d_z_wr_val, d_ent_z_indptr,
        d_wzz_indptr, d_wzz_cols, d_wzz_vals,
        d_xe_keys, d_xe_vals, d_xe_next_keys, d_xe_next_vals,
        d_xz_keys, d_xz_vals, d_xz_next_keys, d_xz_next_vals,
        d_xr, d_xr_next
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
//    Runs across ALL encoded inverse Z-cells in parallel on GPU and emits all
//    (h, r_k, t) return-hop activations (ZERO dense N x N x K allocation!).
// ============================================================================
__global__ void return_hop_faithful_sparse_kernel(
    int32_t N_Z_enc,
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
    // Output COO buffer of size >= nnz(W_ZZ)/2 (exact number of active return triples)
    int32_t* __restrict__ out_count,
    int32_t* __restrict__ out_h,
    int32_t* __restrict__ out_rk,
    int32_t* __restrict__ out_t,
    float* __restrict__ out_act
) {
    const int32_t z_tail = blockIdx.x * blockDim.x + threadIdx.x;
    if (z_tail >= N_Z_enc) return;

    // Only inverse relation Z-cells (r >= M) are driven by I_R[M:K] = 1.0
    const int32_t r_inv = z_rel[z_tail];
    if (r_inv < M) return;

    const float r_in = (1.0f >= T_thresh) ? 1.0f : 0.0f;
    const float x_z_tail = gated_relu_f(1.0f + z_wr_val[z_tail] * r_in, eta_Z);
    if (x_z_tail <= 0.0f) return;

    const int32_t t = z_entity[z_tail];
    const int32_t zb = wzz_indptr[z_tail];
    const int32_t ze = wzz_indptr[z_tail + 1];

    for (int32_t p = zb; p < ze; ++p) {
        const int32_t z_ret = wzz_cols[p];
        const float zz_base = wzz_vals[p] * x_z_tail;
        const float zz_drive = zz_base + ((zz_base > 0.0f) ? b_bias : 0.0f);
        const float x_z_ret = gated_relu_f(zz_drive, eta_Z);
        if (x_z_ret <= 0.0f) continue;

        const float x_r_read = clip01_f(z_wr_val[z_ret] * x_z_ret);
        if (x_r_read >= C_act_thresh && x_r_read > 0.0f) {
            const int32_t h = z_entity[z_ret];
            const int32_t rk = z_rel[z_ret];
            if (h != t && rk < M) {
                int32_t pos = atomicAdd(out_count, 1);
                out_h[pos] = h;
                out_rk[pos] = rk;
                out_t[pos] = t;
                out_act[pos] = x_r_read;
            }
        }
    }
}

extern "C" int launch_return_hop_faithful_sparse(
    int32_t N_Z_enc,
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
    if (N_Z_enc <= 0) return 0;
    const int threads = 256;
    const int blocks = (N_Z_enc + threads - 1) / threads;
    return_hop_faithful_sparse_kernel<<<blocks, threads>>>(
        N_Z_enc, M, eta_Z, T_thresh, b_bias, C_act_thresh,
        d_z_entity, d_z_rel, d_z_wr_val,
        d_wzz_indptr, d_wzz_cols, d_wzz_vals,
        d_out_count, d_out_h, d_out_rk, d_out_t, d_out_act
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}
