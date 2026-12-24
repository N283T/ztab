// Metal compute kernels for ztab (TabICL v2, TabPFN v3.5, and tabular transformers).
// Precise fp32 arithmetic (compiled with fastMathEnabled = false).

#include <metal_stdlib>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

// Exact erf(x) approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
inline float erf_exact(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf_exact(x * 0.7071067811865475244f));
}

// ============================================================================
// 1. Tiled simdgroup_8x8 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    has_bias bits: bit 0 = add_bias, bit 1 = accumulate (+=), bit 2 = apply_gelu
// ============================================================================

struct GemmParams {
    uint M, N, K;
    uint has_bias;
};

template <typename InT, typename OutT, typename AT, typename WT, typename MMA_T>
inline void gemm_nt_64x64_impl(
    device const InT *X,
    device const WT *W,
    device const float *bias,
    device OutT *Y,
    constant GemmParams &p,
    threadgroup AT *shared,
    uint3 tg,
    uint tid,
    uint sg
) {
    constexpr uint BM = 64, BN = 64, BK = 32, LD = 36;
    constexpr uint TM = 4, TN = 4;

    threadgroup AT *As = shared;
    threadgroup AT *Bs = shared + BM * LD;

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const vec<InT, 4> xv = *((device const vec<InT, 4> *)(X + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup AT *dst = As + rm * LD + rk;
                dst[0] = AT(xv.x);
                dst[1] = AT(xv.y);
                dst[2] = AT(xv.z);
                dst[3] = AT(xv.w);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup AT *dst = As + rm * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? AT(X[(ulong)gm * p.K + gk]) : AT(0.0f);
                }
            }
        }

        if (full_n && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const vec<WT, 4> wv = *((device const vec<WT, 4> *)(W + (ulong)(n0 + rn) * p.K + (k0 + rk)));
                threadgroup AT *dst = Bs + rn * LD + rk;
                dst[0] = AT(wv.x);
                dst[1] = AT(wv.y);
                dst[2] = AT(wv.z);
                dst[3] = AT(wv.w);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gn = n0 + rn;
                threadgroup AT *dst = Bs + rn * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gn < p.N && gk < p.K) ? AT(W[(ulong)gn * p.K + gk]) : AT(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            MMA_T a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (sm + i * 8) * LD + kk, LD);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + (sn + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    const bool apply_gelu = (p.has_bias & 4u) != 0u;

    if constexpr (sizeof(OutT) == 4) {
        if (!add_bias && !accum && !apply_gelu && full_m && full_n) {
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_store(acc[i][j], Y + (ulong)(m0 + sm + i * 8) * p.N + (n0 + sn + j * 8), p.N);
            return;
        }
    }

    // 2-pass 32x64 threadgroup staging fits inside 9 KiB (half/bfloat) shared buffer.
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(shared);
    constexpr uint CLD = 64;
    const uint c_row_base = (sg >> 1) * 16u;
    UNROLL for (uint p_half = 0; p_half < 2; p_half++) {
        UNROLL for (uint i_loc = 0; i_loc < 2; i_loc++) {
            const uint i = p_half * 2 + i_loc;
            UNROLL for (uint j = 0; j < TN; j++) {
                simdgroup_store(acc[i][j], Cs + (c_row_base + i_loc * 8) * CLD + (sn + j * 8), CLD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * 64; idx += 128) {
            const uint rm = idx >> 6;
            const uint rn = idx & 63u;
            const uint gm = m0 + ((rm < 16u) ? (rm + p_half * 16u) : (rm + 16u + p_half * 16u));
            const uint gn = n0 + rn;
            if (gm < p.M && gn < p.N) {
                float v = Cs[rm * CLD + rn];
                if (add_bias) v += bias[gn];
                if (apply_gelu) v = gelu_exact(v);
                const ulong out_idx = (ulong)gm * p.N + gn;
                Y[out_idx] = OutT(accum ? (float(Y[out_idx]) + v) : v);
            }
        }
        if (p_half == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gemm_f32_nt(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float shared[64 * 72]; // 18 KiB (As + Bs, aliased to 32x64 float C staging)
    gemm_nt_64x64_impl<float, float, float, float, simdgroup_float8x8>(X, W, bias, Y, p, shared, tg, tid, sg);
}

kernel void gemm_bf16_nt(
    device const float *X [[buffer(0)]],
    device const bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat shared[64 * 72]; // 9 KiB (As + Bs, aliased to 32x64 float C staging)
    gemm_nt_64x64_impl<float, float, bfloat, bfloat, simdgroup_bfloat8x8>(X, W, bias, Y, p, shared, tg, tid, sg);
}

kernel void gemm_f16_nt(
    device const float *X [[buffer(0)]],
    device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half shared[64 * 72]; // 9 KiB (As + Bs, aliased to 32x64 float C staging)
    gemm_nt_64x64_impl<float, float, half, half, simdgroup_half8x8>(X, W, bias, Y, p, shared, tg, tid, sg);
}

kernel void gemm_f16_x16_y32_nt(
    device const half *X [[buffer(0)]],
    device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half shared[64 * 72];
    gemm_nt_64x64_impl<half, float, half, half, simdgroup_half8x8>(X, W, bias, Y, p, shared, tg, tid, sg);
}

kernel void gemm_f16_x16_y16_nt(
    device const half *X [[buffer(0)]],
    device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half shared[64 * 72];
    gemm_nt_64x64_impl<half, half, half, half, simdgroup_half8x8>(X, W, bias, Y, p, shared, tg, tid, sg);
}

kernel void gemm_f16_x32_y16_nt(
    device const float *X [[buffer(0)]],
    device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half shared[64 * 72];
    gemm_nt_64x64_impl<float, half, half, half, simdgroup_half8x8>(X, W, bias, Y, p, shared, tg, tid, sg);
}

// ============================================================================
// 1b. Fused Group-32 INT8 Quantized GEMM (on-the-fly dequant -> simdgroup_half8x8)
//     W_q: [N, K_pad] int8, W_s: [N, n_groups] float (one scale per 32 weights)
// ============================================================================

struct GemmQ8Params {
    uint M, N, K;
    uint has_bias;
    uint n_groups;
};

kernel void gemm_q8_nt(
    device const float *X [[buffer(0)]],
    device const char *Wq [[buffer(1)]],
    device const float *Ws [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant GemmQ8Params &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64, BN = 64, BK = 32, LD = 36;
    constexpr uint TM = 4, TN = 4;

    threadgroup half shared[64 * 72]; // 9 KiB (As + Bs, aliased to 32x64 float C staging)
    threadgroup half *As = shared;
    threadgroup half *Bs = shared + BM * LD;

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const uint K_pad = p.n_groups * 32u;
    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const uint grp = k0 >> 5;
        const bool full_k = (k0 + BK <= p.K);
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const float4 xv = *((device const float4 *)(X + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup half *dst = As + rm * LD + rk;
                dst[0] = half(xv.x);
                dst[1] = half(xv.y);
                dst[2] = half(xv.z);
                dst[3] = half(xv.w);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup half *dst = As + rm * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? half(X[(ulong)gm * p.K + gk]) : half(0.0f);
                }
            }
        }
        if (full_n && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gn = n0 + rn;
                const float sc = Ws[(ulong)gn * p.n_groups + grp];
                const char4 qv = *((device const char4 *)(Wq + (ulong)gn * K_pad + (k0 + rk)));
                threadgroup half *dst = Bs + rn * LD + rk;
                dst[0] = half(float(qv.x) * sc);
                dst[1] = half(float(qv.y) * sc);
                dst[2] = half(float(qv.z) * sc);
                dst[3] = half(float(qv.w) * sc);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gn = n0 + rn;
                threadgroup half *dst = Bs + rn * LD + rk;
                if (gn < p.N) {
                    const float sc = Ws[(ulong)gn * p.n_groups + grp];
                    const ulong wbase = (ulong)gn * K_pad + (k0 + rk);
                    UNROLL for (uint c = 0; c < 4; c++) {
                        const uint gk = k0 + rk + c;
                        dst[c] = (gk < p.K) ? half(float(Wq[wbase + c]) * sc) : half(0.0f);
                    }
                } else {
                    UNROLL for (uint c = 0; c < 4; c++) dst[c] = half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (sm + i * 8) * LD + kk, LD);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + (sn + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    const bool apply_gelu = (p.has_bias & 4u) != 0u;

    if (!add_bias && !accum && !apply_gelu && full_m && full_n) {
        UNROLL for (uint i = 0; i < TM; i++)
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_store(acc[i][j], Y + (ulong)(m0 + sm + i * 8) * p.N + (n0 + sn + j * 8), p.N);
        return;
    }

    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(shared);
    constexpr uint CLD = 64;
    const uint c_row_base = (sg >> 1) * 16u;
    UNROLL for (uint p_half = 0; p_half < 2; p_half++) {
        UNROLL for (uint i_loc = 0; i_loc < 2; i_loc++) {
            const uint i = p_half * 2 + i_loc;
            UNROLL for (uint j = 0; j < TN; j++) {
                simdgroup_store(acc[i][j], Cs + (c_row_base + i_loc * 8) * CLD + (sn + j * 8), CLD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * 64; idx += 128) {
            const uint rm = idx >> 6;
            const uint rn = idx & 63u;
            const uint gm = m0 + ((rm < 16u) ? (rm + p_half * 16u) : (rm + 16u + p_half * 16u));
            const uint gn = n0 + rn;
            if (gm < p.M && gn < p.N) {
                float v = Cs[rm * CLD + rn];
                if (add_bias) v += bias[gn];
                if (apply_gelu) v = gelu_exact(v);
                const ulong out_idx = (ulong)gm * p.N + gn;
                Y[out_idx] = accum ? (Y[out_idx] + v) : v;
            }
        }
        if (p_half == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 2. LayerNorm & RMSNorm (1-simdgroup warp for dim <= 256, 128-thread TG for larger)
//    + Fused Residual-Add & FP16 AMP output variants
// ============================================================================

struct NormParams {
    uint rows;
    uint dim;
    float eps;
    uint flags; // bit 0: has_weight, bit 1: has_bias (layer_norm) / clamp_eps (rms_norm)
};

template <typename OutT, bool AddRes>
inline void layer_norm_warp_impl(
    device float *X,
    device const float *delta,
    device const float *W,
    device const float *B,
    device OutT *Y,
    constant NormParams &p,
    uint row,
    uint lane
) {
    if (row >= p.rows) return;
    device float *xr = X + (ulong)row * p.dim;
    device const float *dr = AddRes ? (delta + (ulong)row * p.dim) : nullptr;
    device OutT *yr = Y + (ulong)row * p.dim;

    float vals[8];
    uint k = 0;
    float sum = 0.0f;
    for (uint c = lane; c < p.dim; c += 32) {
        float v = xr[c];
        if constexpr (AddRes) {
            v += dr[c];
            xr[c] = v;
        }
        vals[k++] = v;
        sum += v;
    }
    const float mean = simd_sum(sum) / float(p.dim);
    float vsum = 0.0f;
    for (uint i = 0; i < k; i++) {
        const float d = vals[i] - mean;
        vsum += d * d;
    }
    const float inv_std = rsqrt(simd_sum(vsum) / float(p.dim) + p.eps);
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    uint i = 0;
    for (uint c = lane; c < p.dim; c += 32) {
        float v = (vals[i++] - mean) * inv_std;
        if (has_w) v *= W[c];
        if (has_b) v += B[c];
        yr[c] = OutT(v);
    }
}

template <typename OutT, bool AddRes>
inline void layer_norm_tg_impl(
    device float *X,
    device const float *delta,
    device const float *W,
    device const float *B,
    device OutT *Y,
    constant NormParams &p,
    threadgroup float *s_sum,
    threadgroup float *s_vsum,
    uint row,
    uint tid,
    uint sg,
    uint lane
) {
    if (row >= p.rows) return;
    device float *xr = X + (ulong)row * p.dim;
    device const float *dr = AddRes ? (delta + (ulong)row * p.dim) : nullptr;
    device OutT *yr = Y + (ulong)row * p.dim;

    float sum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128) {
        float v = xr[c];
        if constexpr (AddRes) {
            v += dr[c];
            xr[c] = v;
        }
        sum += v;
    }
    sum = simd_sum(sum);
    if (lane == 0) s_sum[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / float(p.dim);

    float vsum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128) {
        const float d = xr[c] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0) s_vsum[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt((s_vsum[0] + s_vsum[1] + s_vsum[2] + s_vsum[3]) / float(p.dim) + p.eps);

    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    for (uint c = tid; c < p.dim; c += 128) {
        float v = (xr[c] - mean) * inv_std;
        if (has_w) v *= W[c];
        if (has_b) v += B[c];
        yr[c] = OutT(v);
    }
}

template <typename OutT, bool AddRes>
inline void rms_norm_warp_impl(
    device float *X,
    device const float *delta,
    device const float *W,
    device OutT *Y,
    constant NormParams &p,
    uint row,
    uint lane
) {
    if (row >= p.rows) return;
    device float *xr = X + (ulong)row * p.dim;
    device const float *dr = AddRes ? (delta + (ulong)row * p.dim) : nullptr;
    device OutT *yr = Y + (ulong)row * p.dim;

    float vals[8];
    uint k = 0;
    float vsum = 0.0f;
    for (uint c = lane; c < p.dim; c += 32) {
        float v = xr[c];
        if constexpr (AddRes) {
            v += dr[c];
            xr[c] = v;
        }
        vals[k++] = v;
        vsum += v * v;
    }
    const float mean_sq = simd_sum(vsum) / float(p.dim);
    const bool clamp_eps = (p.flags & 2u) != 0u;
    const float inv_rms = rsqrt(clamp_eps ? max(mean_sq, p.eps) : (mean_sq + p.eps));
    const bool has_w = (p.flags & 1u) != 0u;
    uint i = 0;
    for (uint c = lane; c < p.dim; c += 32) {
        float v = vals[i++] * inv_rms;
        if (has_w) v *= W[c];
        yr[c] = OutT(v);
    }
}

template <typename OutT, bool AddRes>
inline void rms_norm_tg_impl(
    device float *X,
    device const float *delta,
    device const float *W,
    device OutT *Y,
    constant NormParams &p,
    threadgroup float *scratch,
    uint row,
    uint tid,
    uint sg,
    uint lane
) {
    if (row >= p.rows) return;
    device float *xr = X + (ulong)row * p.dim;
    device const float *dr = AddRes ? (delta + (ulong)row * p.dim) : nullptr;
    device OutT *yr = Y + (ulong)row * p.dim;

    float vsum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128) {
        float v = xr[c];
        if constexpr (AddRes) {
            v += dr[c];
            xr[c] = v;
        }
        vsum += v * v;
    }
    vsum = simd_sum(vsum);
    if (lane == 0) scratch[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean_sq = (scratch[0] + scratch[1] + scratch[2] + scratch[3]) / float(p.dim);
    const bool clamp_eps = (p.flags & 2u) != 0u;
    const float inv_rms = rsqrt(clamp_eps ? max(mean_sq, p.eps) : (mean_sq + p.eps));

    const bool has_w = (p.flags & 1u) != 0u;
    for (uint c = tid; c < p.dim; c += 128) {
        float v = xr[c] * inv_rms;
        if (has_w) v *= W[c];
        yr[c] = OutT(v);
    }
}

kernel void layer_norm(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device const float *B [[buffer(2)]], device float *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_sum[4], s_vsum[4];
    layer_norm_tg_impl<float, false>(X, nullptr, W, B, Y, p, s_sum, s_vsum, row, tid, sg, lane);
}
kernel void layer_norm_warp(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device const float *B [[buffer(2)]], device float *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    layer_norm_warp_impl<float, false>(X, nullptr, W, B, Y, p, row, lane);
}
kernel void layer_norm_f16(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device const float *B [[buffer(2)]], device half *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_sum[4], s_vsum[4];
    layer_norm_tg_impl<half, false>(X, nullptr, W, B, Y, p, s_sum, s_vsum, row, tid, sg, lane);
}
kernel void layer_norm_warp_f16(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device const float *B [[buffer(2)]], device half *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    layer_norm_warp_impl<half, false>(X, nullptr, W, B, Y, p, row, lane);
}

kernel void add_layer_norm(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device const float *B [[buffer(3)]], device float *Y [[buffer(4)]], constant NormParams &p [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_sum[4], s_vsum[4];
    layer_norm_tg_impl<float, true>(X, delta, W, B, Y, p, s_sum, s_vsum, row, tid, sg, lane);
}
kernel void add_layer_norm_warp(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device const float *B [[buffer(3)]], device float *Y [[buffer(4)]], constant NormParams &p [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    layer_norm_warp_impl<float, true>(X, delta, W, B, Y, p, row, lane);
}
kernel void add_layer_norm_f16(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device const float *B [[buffer(3)]], device half *Y [[buffer(4)]], constant NormParams &p [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_sum[4], s_vsum[4];
    layer_norm_tg_impl<half, true>(X, delta, W, B, Y, p, s_sum, s_vsum, row, tid, sg, lane);
}
kernel void add_layer_norm_warp_f16(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device const float *B [[buffer(3)]], device half *Y [[buffer(4)]], constant NormParams &p [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    layer_norm_warp_impl<half, true>(X, delta, W, B, Y, p, row, lane);
}

kernel void rms_norm(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device float *Y [[buffer(2)]], constant NormParams &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4];
    rms_norm_tg_impl<float, false>(X, nullptr, W, Y, p, scratch, row, tid, sg, lane);
}
kernel void rms_norm_warp(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device float *Y [[buffer(2)]], constant NormParams &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    rms_norm_warp_impl<float, false>(X, nullptr, W, Y, p, row, lane);
}
kernel void rms_norm_f16(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device half *Y [[buffer(2)]], constant NormParams &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4];
    rms_norm_tg_impl<half, false>(X, nullptr, W, Y, p, scratch, row, tid, sg, lane);
}
kernel void rms_norm_warp_f16(device float *X [[buffer(0)]], device const float *W [[buffer(1)]], device half *Y [[buffer(2)]], constant NormParams &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    rms_norm_warp_impl<half, false>(X, nullptr, W, Y, p, row, lane);
}

kernel void add_rms_norm(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device float *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4];
    rms_norm_tg_impl<float, true>(X, delta, W, Y, p, scratch, row, tid, sg, lane);
}
kernel void add_rms_norm_warp(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device float *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    rms_norm_warp_impl<float, true>(X, delta, W, Y, p, row, lane);
}
kernel void add_rms_norm_f16(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device half *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4];
    rms_norm_tg_impl<half, true>(X, delta, W, Y, p, scratch, row, tid, sg, lane);
}
kernel void add_rms_norm_warp_f16(device float *X [[buffer(0)]], device const float *delta [[buffer(1)]], device const float *W [[buffer(2)]], device half *Y [[buffer(3)]], constant NormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    rms_norm_warp_impl<half, true>(X, delta, W, Y, p, row, lane);
}

// ============================================================================
// 3. Elementwise activations & residual ops
// ============================================================================

struct ElemParams {
    uint n;
    float alpha;
};

kernel void gelu_inplace(
    device float *X [[buffer(0)]],
    constant ElemParams &p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    X[i] = gelu_exact(X[i]);
}

kernel void silu_inplace(
    device float *X [[buffer(0)]],
    constant ElemParams &p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    float x = X[i];
    X[i] = x / (1.0f + exp(-x));
}

kernel void relu_inplace(
    device float *X [[buffer(0)]],
    constant ElemParams &p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    X[i] = max(X[i], 0.0f);
}

kernel void add_scaled(
    device float *Y [[buffer(0)]],
    device const float *X [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    Y[i] += p.alpha * X[i];
}

kernel void swiglu_mul(
    device const float *gate [[buffer(0)]],
    device const float *val [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ElemParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * val[i];
}

// ============================================================================
// 4. Rotary Positional Embeddings (RoPE) on layout [B, L, H, D]
// ============================================================================

struct RopeParams {
    uint B, L, H, D;
    float base;
    uint interleaved; // 0 = split-half [0:D/2],[D/2:D] (TabICL v2), 1 = interleaved pairs (2i, 2i+1)
};

kernel void rope_1d(
    device float *X [[buffer(0)]],
    constant RopeParams &p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_d = p.D >> 1;
    const uint pair_idx = gid.x;
    const uint h = gid.y;
    const uint bl = gid.z;
    if (pair_idx >= half_d || h >= p.H || bl >= p.B * p.L) return;

    const uint l = bl % p.L;
    const float inv_freq = pow(p.base, -float(2u * pair_idx) / float(p.D));
    const float angle = float(l) * inv_freq;
    const float cs = cos(angle);
    const float sn = sin(angle);

    const ulong base_off = ((ulong)bl * p.H + h) * p.D;
    if (p.interleaved == 0u) {
        const float x0 = X[base_off + pair_idx];
        const float x1 = X[base_off + half_d + pair_idx];
        X[base_off + pair_idx] = x0 * cs - x1 * sn;
        X[base_off + half_d + pair_idx] = x0 * sn + x1 * cs;
    } else {
        const float x0 = X[base_off + 2u * pair_idx];
        const float x1 = X[base_off + 2u * pair_idx + 1u];
        X[base_off + 2u * pair_idx] = x0 * cs - x1 * sn;
        X[base_off + 2u * pair_idx + 1u] = x0 * sn + x1 * cs;
    }
}

// ============================================================================
// 5. QASSMax scaling on Q[B, L, H, D]
//    q[b,l,h,d] *= base_scale[h*D + d] * (1 + tanh(q_mod[b,l,h,d]))
// ============================================================================

struct QassmaxParams {
    uint BL;
    uint H;
    uint D;
    uint has_qmod; // 0 = base_scale only, 1 = base_scale * (1 + tanh(q_mod)), 2 = bounded_multiplier(q_mod, 2.0)
};

kernel void qassmax_apply(
    device float *Q [[buffer(0)]],
    device const float *base_scale [[buffer(1)]],
    device const float *q_mod [[buffer(2)]],
    constant QassmaxParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.BL * p.H * p.D;
    if (i >= total) return;
    const uint hd = i % (p.H * p.D);
    float s = base_scale[hd];
    if (p.has_qmod == 1u) {
        s *= (1.0f + tanh(q_mod[i]));
    } else if (p.has_qmod == 2u) {
        constexpr float LN2 = 0.6931471805599453f;
        constexpr float INV_LN2 = 1.4426950408889634f;
        s *= exp(LN2 * tanh(q_mod[i] * INV_LN2));
    }
    Q[i] *= s;
}

// ============================================================================
// 6. Batched Online-Softmax SDPA (MHA, GQA, Cross-Attention, Train-Cut Mask)
//    Q: [B, Lq, Hq, D], K: [B, Lk, Hkv, D], V: [B, Lk, Hkv, D], O: [B, Lq, Hq, D]
//    One simdgroup (32 threads) per (b, hq, q_idx) query row; supports D <= 256.
// ============================================================================

struct SdpaParams {
    uint B;
    uint Lq;
    uint Lk;
    uint Hq;
    uint Hkv;
    uint D;
    float scale;
    uint k_limit; // if > 0 and < Lk, attend only to keys k < k_limit
};

kernel void sdpa_batched(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint q_idx = tg.x;
    const uint hq = tg.y;
    const uint b = tg.z;
    if (q_idx >= p.Lq || hq >= p.Hq || b >= p.B) return;

    const uint gqa_ratio = p.Hq / p.Hkv;
    const uint hkv = hq / gqa_ratio;
    const uint k_end = (p.k_limit > 0u && p.k_limit < p.Lk) ? p.k_limit : p.Lk;

    device const float *q_ptr = Q + (((ulong)b * p.Lq + q_idx) * p.Hq + hq) * p.D;
    device float *o_ptr = O + (((ulong)b * p.Lq + q_idx) * p.Hq + hq) * p.D;

    // Cache Q in registers (up to 8 floats per lane -> D <= 256)
    float q_reg[8];
    float o_reg[8];
    uint n_reg = 0;
    for (uint d = lane; d < p.D; d += 32) {
        q_reg[n_reg] = q_ptr[d] * p.scale;
        o_reg[n_reg] = 0.0f;
        n_reg++;
    }

    float m = -INFINITY;
    float l = 0.0f;

    const ulong kv_batch_base = (ulong)b * p.Lk * p.Hkv * p.D + (ulong)hkv * p.D;
    const ulong kv_stride = (ulong)p.Hkv * p.D;

    for (uint k = 0; k < k_end; k++) {
        device const float *k_ptr = K + kv_batch_base + (ulong)k * kv_stride;
        float dot = 0.0f;
        uint r = 0;
        for (uint d = lane; d < p.D; d += 32) {
            dot += q_reg[r] * k_ptr[d];
            r++;
        }
        dot = simd_sum(dot);

        float m_new = max(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float beta = exp(dot - m_new);
        l = l * alpha + beta;

        device const float *v_ptr = V + kv_batch_base + (ulong)k * kv_stride;
        r = 0;
        for (uint d = lane; d < p.D; d += 32) {
            o_reg[r] = o_reg[r] * alpha + beta * v_ptr[d];
            r++;
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint r = 0;
    for (uint d = lane; d < p.D; d += 32) {
        o_ptr[d] = o_reg[r] * inv_l;
        r++;
    }
}

kernel void sdpa_batched_f16out(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device half *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint q_idx = tg.x;
    const uint hq = tg.y;
    const uint b = tg.z;
    if (q_idx >= p.Lq || hq >= p.Hq || b >= p.B) return;

    const uint gqa_ratio = p.Hq / p.Hkv;
    const uint hkv = hq / gqa_ratio;
    const uint k_end = (p.k_limit > 0u && p.k_limit < p.Lk) ? p.k_limit : p.Lk;

    device const float *q_ptr = Q + (((ulong)b * p.Lq + q_idx) * p.Hq + hq) * p.D;
    device half *o_ptr = O + (((ulong)b * p.Lq + q_idx) * p.Hq + hq) * p.D;

    float q_reg[8];
    float o_reg[8];
    uint n_reg = 0;
    for (uint d = lane; d < p.D; d += 32) {
        q_reg[n_reg] = q_ptr[d] * p.scale;
        o_reg[n_reg] = 0.0f;
        n_reg++;
    }

    float m = -INFINITY;
    float l = 0.0f;

    const ulong kv_batch_base = (ulong)b * p.Lk * p.Hkv * p.D + (ulong)hkv * p.D;
    const ulong kv_stride = (ulong)p.Hkv * p.D;

    for (uint k = 0; k < k_end; k++) {
        device const float *k_ptr = K + kv_batch_base + (ulong)k * kv_stride;
        float dot = 0.0f;
        uint r = 0;
        for (uint d = lane; d < p.D; d += 32) {
            dot += q_reg[r] * k_ptr[d];
            r++;
        }
        dot = simd_sum(dot);

        float m_new = max(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float beta = exp(dot - m_new);
        l = l * alpha + beta;

        device const float *v_ptr = V + kv_batch_base + (ulong)k * kv_stride;
        r = 0;
        for (uint d = lane; d < p.D; d += 32) {
            o_reg[r] = o_reg[r] * alpha + beta * v_ptr[d];
            r++;
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint r = 0;
    for (uint d = lane; d < p.D; d += 32) {
        o_ptr[d] = half(o_reg[r] * inv_l);
        r++;
    }
}

// ============================================================================
// 7. Zero-sync layout helpers: transpose [R, C, E] <-> [C, R, E] & slice KV heads
// ============================================================================

struct TransposeParams {
    uint R, C, E;
};

kernel void transpose_rce(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant TransposeParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.R * p.C * p.E;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint rc = i / p.E;
    const uint c = rc % p.C;
    const uint r = rc / p.C;
    dst[((ulong)c * p.R + r) * p.E + e] = src[i];
}

struct SliceHeadsParams {
    uint rows;      // B * L
    uint in_stride; // H_in * D
    uint out_width; // H_out * D
};

kernel void slice_kv_heads(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant SliceHeadsParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.rows * p.out_width;
    if (i >= total) return;
    const uint col = i % p.out_width;
    const uint row = i / p.out_width;
    dst[i] = src[(ulong)row * p.in_stride + col];
}

// ============================================================================
// 8. Generalized FlashAttention-2 Tiled SDPA (D = 16, 32, 64, 128; FP32 & FP16 MMA)
//    Register-only accumulator rescaling via 1 KiB diag(alpha) simdgroup_multiply
//    and 1 KiB O_tile epilogue so ALL head dims run BN = 32 cleanly.
//    Grid: (ceil(Lq / 32), Hq, B), Threadgroup: 128 threads (4 simdgroups)
// ============================================================================

template <uint D, uint BN, typename ST, typename MMA_T, typename OutT = float>
inline void sdpa_flash_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device OutT *O,
    constant SdpaParams &p,
    threadgroup ST *KV,
    threadgroup float *Ss,
    threadgroup ST *Ps,
    threadgroup float *alpha_mat,
    threadgroup float *O_tile,
    threadgroup float *row_m,
    threadgroup float *row_l,
    uint3 tg,
    uint tid,
    uint sg,
    uint lane
) {
    constexpr uint BM = 32;
    constexpr uint LD_KV = D + 4;
    constexpr uint D4 = D / 4;
    constexpr uint NT = D / 8;
    constexpr uint NJ = BN / 8;
    constexpr uint COLS_PER_LANE_S = BN / 4;

    const uint q0 = tg.x * BM;
    const uint hq = tg.y;
    const uint b = tg.z;
    if (q0 >= p.Lq || hq >= p.Hq || b >= p.B) return;

    const uint gqa_ratio = p.Hq / p.Hkv;
    const uint hkv = hq / gqa_ratio;
    const uint k_end = (p.k_limit > 0u && p.k_limit < p.Lk) ? p.k_limit : p.Lk;

    const ulong q_batch_base = (ulong)b * p.Lq * p.Hq * D + (ulong)hq * D;
    const ulong q_stride = (ulong)p.Hq * D;
    const ulong kv_batch_base = (ulong)b * p.Lk * p.Hkv * D + (ulong)hkv * D;
    const ulong kv_stride = (ulong)p.Hkv * D;

    threadgroup float *Ss_sg = Ss + sg * (8 * BN);
    threadgroup ST *Ps_sg = (sizeof(ST) == 4) ? (Ps + sg * (8 * BN)) : reinterpret_cast<threadgroup ST *>(Ss_sg);
    threadgroup float *alpha_sg = alpha_mat + sg * 64;
    threadgroup float *Ot_sg = O_tile + sg * 64;

    // Zero-init 1 KiB diag(alpha) matrix once per threadgroup
    for (uint idx = tid; idx < 4 * 64; idx += 128) {
        alpha_mat[idx] = 0.0f;
    }

    // Vectorized float4 load of Q[BM, D] into KV, pre-multiplied by scale
    for (uint idx = tid; idx < BM * D4; idx += 128) {
        const uint r = idx / D4;
        const uint d4 = idx % D4;
        const uint gq = q0 + r;
        threadgroup ST *dst = KV + r * LD_KV + d4 * 4;
        if (gq < p.Lq) {
            const float4 qv = *((device const float4 *)(Q + q_batch_base + (ulong)gq * q_stride + d4 * 4));
            dst[0] = ST(qv.x * p.scale);
            dst[1] = ST(qv.y * p.scale);
            dst[2] = ST(qv.z * p.scale);
            dst[3] = ST(qv.w * p.scale);
        } else {
            dst[0] = ST(0.0f);
            dst[1] = ST(0.0f);
            dst[2] = ST(0.0f);
            dst[3] = ST(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    MMA_T q_frag[NT];
    UNROLL for (uint kk = 0; kk < NT; kk++) {
        simdgroup_load(q_frag[kk], KV + (sg * 8) * LD_KV + kk * 8, LD_KV);
    }

    simdgroup_float8x8 o_frag[NT];
    UNROLL for (uint d = 0; d < NT; d++) {
        o_frag[d] = simdgroup_float8x8(0.0f);
    }

    if (lane < 8) {
        row_m[sg * 8 + lane] = -INFINITY;
        row_l[sg * 8 + lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr = lane >> 2;
    const uint lc = lane & 3u;

    for (uint k0 = 0; k0 < k_end; k0 += BN) {
        for (uint idx = tid; idx < BN * D4; idx += 128) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup ST *dst = KV + r * LD_KV + d4 * 4;
            if (gk < k_end) {
                const float4 kv = *((device const float4 *)(K + kv_batch_base + (ulong)gk * kv_stride + d4 * 4));
                dst[0] = ST(kv.x);
                dst[1] = ST(kv.y);
                dst[2] = ST(kv.z);
                dst[3] = ST(kv.w);
            } else {
                dst[0] = ST(0.0f);
                dst[1] = ST(0.0f);
                dst[2] = ST(0.0f);
                dst[3] = ST(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint j = 0; j < NJ; j++) {
            simdgroup_float8x8 s_frag = simdgroup_float8x8(0.0f);
            UNROLL for (uint kk = 0; kk < NT; kk++) {
                MMA_T k_frag;
                simdgroup_load(k_frag, KV + (j * 8) * LD_KV + kk * 8, LD_KV, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_frag, q_frag[kk], k_frag, s_frag);
            }
            simdgroup_store(s_frag, Ss_sg + j * 8, BN);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float lmax = -INFINITY;
        float vals[COLS_PER_LANE_S];
        UNROLL for (uint t = 0; t < COLS_PER_LANE_S; t++) {
            const uint c = lc * COLS_PER_LANE_S + t;
            const float s = (k0 + c < k_end) ? Ss_sg[lr * BN + c] : -INFINITY;
            vals[t] = s;
            lmax = max(lmax, s);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2));

        const float m_old = row_m[sg * 8 + lr];
        const float m_new = max(m_old, lmax);
        const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);

        simdgroup_barrier(mem_flags::mem_threadgroup);
        float lsum = 0.0f;
        UNROLL for (uint t = 0; t < COLS_PER_LANE_S; t++) {
            const uint c = lc * COLS_PER_LANE_S + t;
            const float w = (k0 + c < k_end) ? exp(vals[t] - m_new) : 0.0f;
            Ps_sg[lr * BN + c] = ST(w);
            lsum += w;
        }
        lsum += simd_shuffle_xor(lsum, 1);
        lsum += simd_shuffle_xor(lsum, 2);

        if (lc == 0) {
            row_m[sg * 8 + lr] = m_new;
            row_l[sg * 8 + lr] = row_l[sg * 8 + lr] * alpha + lsum;
            if (k0 > 0) alpha_sg[lr * 8 + lr] = alpha;
        }

        // Register-only O rescaling: O = diag(alpha) * O (zero shared-mem round-trip!)
        if (k0 > 0) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 a_frag;
            simdgroup_load(a_frag, alpha_sg, 8);
            UNROLL for (uint d = 0; d < NT; d++) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, a_frag, o_frag[d]);
                o_frag[d] = tmp;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BN * D4; idx += 128) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup ST *dst = KV + r * LD_KV + d4 * 4;
            if (gk < k_end) {
                const float4 vv = *((device const float4 *)(V + kv_batch_base + (ulong)gk * kv_stride + d4 * 4));
                dst[0] = ST(vv.x);
                dst[1] = ST(vv.y);
                dst[2] = ST(vv.z);
                dst[3] = ST(vv.w);
            } else {
                dst[0] = ST(0.0f);
                dst[1] = ST(0.0f);
                dst[2] = ST(0.0f);
                dst[3] = ST(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint j = 0; j < NJ; j++) {
            MMA_T p_frag;
            simdgroup_load(p_frag, Ps_sg + j * 8, BN);
            UNROLL for (uint d = 0; d < NT; d++) {
                MMA_T v_frag;
                simdgroup_load(v_frag, KV + (j * 8) * LD_KV + d * 8, LD_KV);
                simdgroup_multiply_accumulate(o_frag[d], p_frag, v_frag, o_frag[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gq = q0 + sg * 8 + lr;
    const float inv_l = (gq < p.Lq && row_l[sg * 8 + lr] > 0.0f) ? (1.0f / row_l[sg * 8 + lr]) : 0.0f;
    device OutT *o_ptr = O + q_batch_base + (ulong)gq * q_stride;
    UNROLL for (uint d = 0; d < NT; d++) {
        simdgroup_store(o_frag[d], Ot_sg, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gq < p.Lq) {
            const uint c0 = d * 8 + lc * 2;
            o_ptr[c0] = OutT(Ot_sg[lr * 8 + lc * 2] * inv_l);
            o_ptr[c0 + 1] = OutT(Ot_sg[lr * 8 + lc * 2 + 1] * inv_l);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sdpa_flash_f32_d16(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float KV[32 * 20];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<16, 32, float, simdgroup_float8x8>(Q, K, V, O, p, KV, Ss, Ss, alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f32_d32(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float KV[32 * 36];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<32, 32, float, simdgroup_float8x8>(Q, K, V, O, p, KV, Ss, Ss, alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f32_d64(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float KV[32 * 68];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<64, 32, float, simdgroup_float8x8>(Q, K, V, O, p, KV, Ss, Ss, alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f32_d128(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float KV[32 * 132];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<128, 32, float, simdgroup_float8x8>(Q, K, V, O, p, KV, Ss, Ss, alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_d16(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 20];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<16, 32, half, simdgroup_half8x8>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_d32(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 36];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<32, 32, half, simdgroup_half8x8>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_d64(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 68];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<64, 32, half, simdgroup_half8x8>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_d128(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 132];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<128, 32, half, simdgroup_half8x8>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_out16_d16(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device half *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 20];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<16, 32, half, simdgroup_half8x8, half>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_out16_d32(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device half *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 36];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<32, 32, half, simdgroup_half8x8, half>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_out16_d64(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device half *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 68];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<64, 32, half, simdgroup_half8x8, half>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

kernel void sdpa_flash_f16_out16_d128(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device half *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half KV[32 * 132];
    threadgroup float Ss[4 * 8 * 32];
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64];
    threadgroup float rm[32], rl[32];
    sdpa_flash_impl<128, 32, half, simdgroup_half8x8, half>(Q, K, V, O, p, KV, Ss, reinterpret_cast<threadgroup half *>(Ss), alpha_mat, O_tile, rm, rl, tg, tid, sg, lane);
}

// ============================================================================
// 8b. Lean Theorem 2 Fused Head Post-Ops (1 simdgroup per head, 0 barriers!)
//     - split_kv_rope_rmsnorm: splits kv[BL, 2*H*D] -> K,V with fused RoPE + QK-RMSNorm on K
//     - q_rope_rmsnorm_scale:  in-place RoPE + QK-RMSNorm + optional LogScale on Q
// ============================================================================

struct QkPostParams {
    uint B, L, H, D;
    float rope_base;
    float eps;
    float log_k;
    uint flags; // bit0=use_rope, bit1=has_norm, bit2=clamp_eps, bit3=has_scale
};

kernel void split_kv_rope_rmsnorm(
    device const float *kv_in [[buffer(0)]],
    device float *K_out [[buffer(1)]],
    device float *V_out [[buffer(2)]],
    constant QkPostParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    const uint bl = tg.y;
    if (h >= p.H || bl >= p.B * p.L) return;

    const uint HD = p.H * p.D;
    device const float *k_src = kv_in + (ulong)bl * (2u * HD) + (ulong)h * p.D;
    device const float *v_src = k_src + HD;
    device float *k_dst = K_out + (ulong)bl * HD + (ulong)h * p.D;
    device float *v_dst = V_out + (ulong)bl * HD + (ulong)h * p.D;

    // Copy V directly in parallel
    for (uint d = lane; d < p.D; d += 32) {
        v_dst[d] = v_src[d];
    }

    const bool use_rope = (p.flags & 1u) != 0u;
    const bool has_norm = (p.flags & 2u) != 0u;
    const bool clamp_eps = (p.flags & 4u) != 0u;

    if (use_rope) {
        const uint half_d = p.D >> 1;
        const uint l = bl % p.L;
        float r0[4], r1[4];
        float vsum = 0.0f;
        uint cnt = 0;
        for (uint idx = lane; idx < half_d; idx += 32) {
            const float inv_freq = pow(p.rope_base, -float(2u * idx) / float(p.D));
            const float angle = float(l) * inv_freq;
            const float cs = cos(angle);
            const float sn = sin(angle);
            const float x0 = k_src[idx];
            const float x1 = k_src[half_d + idx];
            const float y0 = x0 * cs - x1 * sn;
            const float y1 = x0 * sn + x1 * cs;
            r0[cnt] = y0;
            r1[cnt] = y1;
            vsum += y0 * y0 + y1 * y1;
            cnt++;
        }
        float inv_rms = 1.0f;
        if (has_norm) {
            vsum = simd_sum(vsum);
            const float mean_sq = vsum / float(p.D);
            inv_rms = rsqrt(clamp_eps ? max(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint idx = lane; idx < half_d; idx += 32) {
            k_dst[idx] = r0[cnt] * inv_rms;
            k_dst[half_d + idx] = r1[cnt] * inv_rms;
            cnt++;
        }
    } else {
        float regs[8];
        float vsum = 0.0f;
        uint cnt = 0;
        for (uint d = lane; d < p.D; d += 32) {
            const float x = k_src[d];
            regs[cnt] = x;
            vsum += x * x;
            cnt++;
        }
        float inv_rms = 1.0f;
        if (has_norm) {
            vsum = simd_sum(vsum);
            const float mean_sq = vsum / float(p.D);
            inv_rms = rsqrt(clamp_eps ? max(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint d = lane; d < p.D; d += 32) {
            k_dst[d] = regs[cnt] * inv_rms;
            cnt++;
        }
    }
}

kernel void q_rope_rmsnorm_scale(
    device float *Q [[buffer(0)]],
    device const float *head_scale [[buffer(1)]],
    constant QkPostParams &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    const uint bl = tg.y;
    if (h >= p.H || bl >= p.B * p.L) return;

    device float *q_ptr = Q + ((ulong)bl * p.H + h) * p.D;
    const bool use_rope = (p.flags & 1u) != 0u;
    const bool has_norm = (p.flags & 2u) != 0u;
    const bool clamp_eps = (p.flags & 4u) != 0u;
    const bool has_scale = (p.flags & 8u) != 0u;
    const float hscale = has_scale ? (head_scale[h] * p.log_k) : 1.0f;

    if (use_rope) {
        const uint half_d = p.D >> 1;
        const uint l = bl % p.L;
        float r0[4], r1[4];
        float vsum = 0.0f;
        uint cnt = 0;
        for (uint idx = lane; idx < half_d; idx += 32) {
            const float inv_freq = pow(p.rope_base, -float(2u * idx) / float(p.D));
            const float angle = float(l) * inv_freq;
            const float cs = cos(angle);
            const float sn = sin(angle);
            const float x0 = q_ptr[idx];
            const float x1 = q_ptr[half_d + idx];
            const float y0 = x0 * cs - x1 * sn;
            const float y1 = x0 * sn + x1 * cs;
            r0[cnt] = y0;
            r1[cnt] = y1;
            vsum += y0 * y0 + y1 * y1;
            cnt++;
        }
        float scale = hscale;
        if (has_norm) {
            vsum = simd_sum(vsum);
            const float mean_sq = vsum / float(p.D);
            scale *= rsqrt(clamp_eps ? max(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint idx = lane; idx < half_d; idx += 32) {
            q_ptr[idx] = r0[cnt] * scale;
            q_ptr[half_d + idx] = r1[cnt] * scale;
            cnt++;
        }
    } else {
        float regs[8];
        float vsum = 0.0f;
        uint cnt = 0;
        for (uint d = lane; d < p.D; d += 32) {
            const float x = q_ptr[d];
            regs[cnt] = x;
            vsum += x * x;
            cnt++;
        }
        float scale = hscale;
        if (has_norm) {
            vsum = simd_sum(vsum);
            const float mean_sq = vsum / float(p.D);
            scale *= rsqrt(clamp_eps ? max(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint d = lane; d < p.D; d += 32) {
            q_ptr[d] = regs[cnt] * scale;
            cnt++;
        }
    }
}

// ============================================================================
// 9. Zero-Sync Layout & LogScale Helpers
// ============================================================================

kernel void copy_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ElemParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    dst[i] = src[i];
}

struct BroadcastParams { uint B, M, D; };
kernel void broadcast_rows(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant BroadcastParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.B * p.M * p.D;
    if (i >= total) return;
    dst[i] = src[i % (p.M * p.D)];
}

struct Slice3dParams { uint B, L_src, L_dst, D; };
kernel void slice_3d_prefix(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant Slice3dParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.B * p.L_dst * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % p.L_dst;
    const uint b = bl / p.L_dst;
    dst[i] = src[((ulong)b * p.L_src + l) * p.D + d];
}

struct Concat3dParams { uint B, La, Lb, D; };
kernel void concat_3d_tokens(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant Concat3dParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint Lab = p.La + p.Lb;
    const uint total = p.B * Lab * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % Lab;
    const uint bi = bl / Lab;
    if (l < p.La) {
        dst[i] = a[((ulong)bi * p.La + l) * p.D + d];
    } else {
        dst[i] = b[((ulong)bi * p.Lb + (l - p.La)) * p.D + d];
    }
}

kernel void split_3d_tokens(
    device const float *src [[buffer(0)]],
    device float *a [[buffer(1)]],
    device float *b [[buffer(2)]],
    constant Concat3dParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint Lab = p.La + p.Lb;
    const uint total = p.B * Lab * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % Lab;
    const uint bi = bl / Lab;
    if (l < p.La) {
        a[((ulong)bi * p.La + l) * p.D + d] = src[i];
    } else {
        b[((ulong)bi * p.Lb + (l - p.La)) * p.D + d] = src[i];
    }
}

struct KumoColParams { uint R, C, K, n_train, D; };
kernel void extract_kumo_col(
    device const float *buf [[buffer(0)]],
    device float *col [[buffer(1)]],
    device float *kv_tr [[buffer(2)]],
    constant KumoColParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.C * p.R * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint cr = i / p.D;
    const uint r = cr % p.R;
    const uint c = cr / p.R;
    const uint KC = p.K + p.C;
    const float v = buf[((ulong)r * KC + p.K + c) * p.D + d];
    col[i] = v;
    if (r < p.n_train) {
        kv_tr[((ulong)c * p.n_train + r) * p.D + d] = v;
    }
}

kernel void scatter_kumo_col(
    device const float *col [[buffer(0)]],
    device float *buf [[buffer(1)]],
    constant KumoColParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.C * p.R * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint cr = i / p.D;
    const uint r = cr % p.R;
    const uint c = cr / p.R;
    const uint KC = p.K + p.C;
    buf[((ulong)r * KC + p.K + c) * p.D + d] = col[i];
}

struct LogScaleParams { uint BL, H, D; float log_k; uint has_gate; };
kernel void log_scale_apply(
    device float *Q [[buffer(0)]],
    device const float *head_scale [[buffer(1)]],
    device const float *q_mod [[buffer(2)]],
    constant LogScaleParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint HD = p.H * p.D;
    const uint total = p.BL * HD;
    if (i >= total) return;
    const uint h = (i % HD) / p.D;
    float s = head_scale[h] * p.log_k;
    if (p.has_gate != 0u) s *= (1.0f + tanh(q_mod[i]));
    Q[i] *= s;
}

struct CausiloEmbPostParams { uint R, C, W, n_train; };
kernel void causilo_emb_post(
    device float *feat [[buffer(0)]],
    device const float *nan_mask [[buffer(1)]],
    device const float *missing_emb [[buffer(2)]],
    device const float *y_emb [[buffer(3)]],
    constant CausiloEmbPostParams &p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.R * p.C * p.W;
    if (i >= total) return;
    const uint d = i % p.W;
    const uint rc = i / p.W;
    const uint r = rc / p.C;
    float v = feat[i];
    if (nan_mask[rc] != 0.0f) v += missing_emb[d];
    if (r < p.n_train) v += y_emb[(ulong)r * p.W + d];
    feat[i] = v;
}

struct SplitQkvParams { uint M, D; };
kernel void split_qkv(
    device const float *qkv [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *v [[buffer(3)]],
    constant SplitQkvParams &p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.M * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint r = i / p.D;
    const ulong base = (ulong)r * 3u * p.D;
    q[i] = qkv[base + d];
    k[i] = qkv[base + p.D + d];
    v[i] = qkv[base + 2u * p.D + d];
}

kernel void split_kv(
    device const float *kv [[buffer(0)]],
    device float *k [[buffer(1)]],
    device float *v [[buffer(2)]],
    constant SplitQkvParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.M * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint r = i / p.D;
    const ulong base = (ulong)r * 2u * p.D;
    k[i] = kv[base + d];
    v[i] = kv[base + p.D + d];
}

struct SwigluSplitParams { uint rows, d_ff; };
kernel void swiglu_split_mul_f32(
    device const float *gv [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant SwigluSplitParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.rows * p.d_ff;
    if (i >= total) return;
    const uint j = i % p.d_ff;
    const uint r = i / p.d_ff;
    const ulong base = (ulong)r * 2u * p.d_ff;
    const float g = gv[base + j];
    const float v = gv[base + p.d_ff + j];
    out[i] = (g / (1.0f + exp(-g))) * v;
}

kernel void swiglu_split_mul_f16(
    device const half *gv [[buffer(0)]],
    device half *out [[buffer(1)]],
    constant SwigluSplitParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.rows * p.d_ff;
    if (i >= total) return;
    const uint j = i % p.d_ff;
    const uint r = i / p.d_ff;
    const ulong base = (ulong)r * 2u * p.d_ff;
    const float g = float(gv[base + j]);
    const float v = float(gv[base + p.d_ff + j]);
    out[i] = half((g / (1.0f + exp(-g))) * v);
}

// ============================================================================
// 10. Phase 5: FP16 Layout Kernels & Zero-Sync Single-CB Assembly Helpers
// ============================================================================

kernel void slice_3d_prefix_f16(
    device const half *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant Slice3dParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.B * p.L_dst * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % p.L_dst;
    const uint b = bl / p.L_dst;
    dst[i] = src[((ulong)b * p.L_src + l) * p.D + d];
}

kernel void concat_3d_tokens_f16(
    device const half *a [[buffer(0)]],
    device const half *b [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant Concat3dParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint Lab = p.La + p.Lb;
    const uint total = p.B * Lab * p.D;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % Lab;
    const uint bi = bl / Lab;
    if (l < p.La) {
        dst[i] = a[((ulong)bi * p.La + l) * p.D + d];
    } else {
        dst[i] = b[((ulong)bi * p.Lb + (l - p.La)) * p.D + d];
    }
}

struct AddColYParams { uint G, T, n_train, E; };
kernel void add_col_y_emb(
    device float *col_emb [[buffer(0)]],
    device const float *y_emb [[buffer(1)]],
    constant AddColYParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.G * p.n_train * p.E;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint gr = i / p.E;
    const uint r = gr % p.n_train;
    const uint g = gr / p.n_train;
    col_emb[((ulong)g * p.T + r) * p.E + e] += y_emb[(ulong)r * p.E + e];
}

struct ColToRowParams { uint G, T, n_cls, E; };
kernel void col_to_row_cls(
    device const float *col_emb [[buffer(0)]],
    device const float *cls_tokens [[buffer(1)]],
    device float *row_in [[buffer(2)]],
    constant ColToRowParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint L_row = p.n_cls + p.G;
    const uint total = p.T * L_row * p.E;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint rc = i / p.E;
    const uint c = rc % L_row;
    const uint r = rc / L_row;
    if (c < p.n_cls) {
        row_in[i] = cls_tokens[(ulong)c * p.E + e];
    } else {
        const uint g = c - p.n_cls;
        row_in[i] = col_emb[((ulong)g * p.T + r) * p.E + e];
    }
}

struct TabPfnV26AssembleParams { uint T_think, Ri, G, E; };
kernel void assemble_tabpfn_v26(
    device const float *thinking [[buffer(0)]],
    device const float *feat_emb [[buffer(1)]],
    device const float *col_pos [[buffer(2)]],
    device const float *y_emb [[buffer(3)]],
    device float *x_rce [[buffer(4)]],
    constant TabPfnV26AssembleParams &p [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    const uint C_tot = p.G + 1u;
    const uint R = p.T_think + p.Ri;
    const uint total = R * C_tot * p.E;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint rc = i / p.E;
    const uint c = rc % C_tot;
    const uint r = rc / C_tot;
    if (r < p.T_think) {
        x_rce[i] = thinking[(ulong)r * p.E + e];
    } else {
        const uint ri = r - p.T_think;
        if (c < p.G) {
            x_rce[i] = feat_emb[((ulong)ri * p.G + c) * p.E + e] + col_pos[(ulong)c * p.E + e];
        } else {
            x_rce[i] = y_emb[(ulong)ri * p.E + e];
        }
    }
}

struct ExtractColParams { uint r_off, n_rows, C_tot, col_idx, E; };
kernel void extract_col_slice(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ExtractColParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint total = p.n_rows * p.E;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint r = i / p.E;
    dst[i] = src[((ulong)(p.r_off + r) * p.C_tot + p.col_idx) * p.E + e];
}
