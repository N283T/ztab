// Metal compute kernels for ztab (TabICL v2, TabPFN v3.5, and tabular transformers).
// Precise fp32 arithmetic (compiled with fastMathEnabled = false).

#include <metal_stdlib>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

// ============================================================================
// 1. Tiled simdgroup_8x8 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    has_bias: 0 = overwrite without bias, 1 = overwrite + bias[n], 2 = accumulate (+=), 3 = accumulate + bias[n]
// ============================================================================

struct GemmParams {
    uint M, N, K;
    uint has_bias;
};

template <typename AT, typename WT, typename MMA_T>
inline void gemm_nt_64x64_impl(
    device const float *X,
    device const WT *W,
    device const float *bias,
    device float *Y,
    constant GemmParams &p,
    threadgroup AT *As,
    threadgroup AT *Bs,
    uint3 tg,
    uint tid,
    uint sg
) {
    constexpr uint BM = 64, BN = 64, BK = 32, LD = 36;
    constexpr uint TM = 4, TN = 4;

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
                const float4 xv = *((device const float4 *)(X + (ulong)(m0 + rm) * p.K + (k0 + rk)));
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
                device const WT *src = W + (ulong)(n0 + rn) * p.K + (k0 + rk);
                threadgroup AT *dst = Bs + rn * LD + rk;
                dst[0] = AT(src[0]);
                dst[1] = AT(src[1]);
                dst[2] = AT(src[2]);
                dst[3] = AT(src[3]);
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

    // Store via threadgroup staging buffer so bias/accumulate/bounds are exact.
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As);
    constexpr uint CLD = 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], Cs + (sm + i * 8) * CLD + (sn + j * 8), CLD);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 64x64 = 4096 floats -> 32 floats per thread.
    const bool add_bias = (p.has_bias == 1u || p.has_bias == 3u);
    const bool accum = (p.has_bias == 2u || p.has_bias == 3u);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        const uint rm = idx >> 6;
        const uint rn = idx & 63u;
        const uint gm = m0 + rm;
        const uint gn = n0 + rn;
        if (gm < p.M && gn < p.N) {
            float v = Cs[rm * CLD + rn];
            if (add_bias) v += bias[gn];
            const ulong out_idx = (ulong)gm * p.N + gn;
            Y[out_idx] = accum ? (Y[out_idx] + v) : v;
        }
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
    threadgroup float As[64 * 64]; // 16 KiB (also used as 64x64 C staging)
    threadgroup float Bs[64 * 36]; // 9 KiB
    gemm_nt_64x64_impl<float, float, simdgroup_float8x8>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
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
    threadgroup bfloat As[64 * 128]; // 16 KiB (reinterpreted as 64x64 float C staging)
    threadgroup bfloat Bs[64 * 36];
    gemm_nt_64x64_impl<bfloat, bfloat, simdgroup_bfloat8x8>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
}

// ============================================================================
// 1b. Fused Group-32 INT8 Quantized GEMM (on-the-fly dequant -> simdgroup_bfloat8x8)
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

    threadgroup bfloat As[64 * 128]; // 16 KiB (reinterpreted as 64x64 float C staging)
    threadgroup bfloat Bs[64 * 36];

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const uint K_pad = p.n_groups * 32u;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const uint grp = k0 >> 5;
        UNROLL for (uint s = 0; s < 4; s++) {
            const uint vidx = tid + s * 128;
            const uint rm = vidx >> 3;
            const uint rk = (vidx & 7u) << 2;
            const uint gm = m0 + rm;
            threadgroup bfloat *dst = As + rm * LD + rk;
            UNROLL for (uint c = 0; c < 4; c++) {
                const uint gk = k0 + rk + c;
                dst[c] = (gm < p.M && gk < p.K) ? bfloat(X[(ulong)gm * p.K + gk]) : bfloat(0.0f);
            }
        }
        UNROLL for (uint s = 0; s < 4; s++) {
            const uint vidx = tid + s * 128;
            const uint rn = vidx >> 3;
            const uint rk = (vidx & 7u) << 2;
            const uint gn = n0 + rn;
            threadgroup bfloat *dst = Bs + rn * LD + rk;
            if (gn < p.N) {
                const float sc = Ws[(ulong)gn * p.n_groups + grp];
                const ulong wbase = (ulong)gn * K_pad + (k0 + rk);
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gk < p.K) ? bfloat(float(Wq[wbase + c]) * sc) : bfloat(0.0f);
                }
            } else {
                UNROLL for (uint c = 0; c < 4; c++) dst[c] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_bfloat8x8 a[TM], b[TN];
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

    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As);
    constexpr uint CLD = 64;
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            simdgroup_store(acc[i][j], Cs + (sm + i * 8) * CLD + (sn + j * 8), CLD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool add_bias = (p.has_bias == 1u || p.has_bias == 3u);
    const bool accum = (p.has_bias == 2u || p.has_bias == 3u);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        const uint rm = idx >> 6;
        const uint rn = idx & 63u;
        const uint gm = m0 + rm;
        const uint gn = n0 + rn;
        if (gm < p.M && gn < p.N) {
            float v = Cs[rm * CLD + rn];
            if (add_bias) v += bias[gn];
            const ulong out_idx = (ulong)gm * p.N + gn;
            Y[out_idx] = accum ? (Y[out_idx] + v) : v;
        }
    }
}

// ============================================================================
// 2. LayerNorm & RMSNorm (one threadgroup of 128 threads per row)
// ============================================================================

struct NormParams {
    uint rows;
    uint dim;
    float eps;
    uint flags; // bit 0: has_weight, bit 1: has_bias (layer_norm) / clamp_eps (rms_norm)
};

kernel void layer_norm(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant NormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    device const float *xr = X + (ulong)row * p.dim;
    device float *yr = Y + (ulong)row * p.dim;

    float sum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128) sum += xr[c];
    sum = simd_sum(sum);
    threadgroup float scratch[4];
    if (lane == 0) scratch[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (scratch[0] + scratch[1] + scratch[2] + scratch[3]) / float(p.dim);

    float vsum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128) {
        float d = xr[c] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0) scratch[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt((scratch[0] + scratch[1] + scratch[2] + scratch[3]) / float(p.dim) + p.eps);

    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    for (uint c = tid; c < p.dim; c += 128) {
        float v = (xr[c] - mean) * inv_std;
        if (has_w) v *= W[c];
        if (has_b) v += B[c];
        yr[c] = v;
    }
}

kernel void rms_norm(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant NormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    device const float *xr = X + (ulong)row * p.dim;
    device float *yr = Y + (ulong)row * p.dim;

    float vsum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128) {
        float v = xr[c];
        vsum += v * v;
    }
    vsum = simd_sum(vsum);
    threadgroup float scratch[4];
    if (lane == 0) scratch[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean_sq = (scratch[0] + scratch[1] + scratch[2] + scratch[3]) / float(p.dim);
    const bool clamp_eps = (p.flags & 2u) != 0u;
    float inv_rms = rsqrt(clamp_eps ? max(mean_sq, p.eps) : (mean_sq + p.eps));

    const bool has_w = (p.flags & 1u) != 0u;
    for (uint c = tid; c < p.dim; c += 128) {
        float v = xr[c] * inv_rms;
        if (has_w) v *= W[c];
        yr[c] = v;
    }
}

// ============================================================================
// 3. Elementwise activations & residual ops
// ============================================================================

struct ElemParams {
    uint n;
    float alpha;
};

// Exact erf(x) approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
inline float erf_exact(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

kernel void gelu_inplace(
    device float *X [[buffer(0)]],
    constant ElemParams &p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    float x = X[i];
    X[i] = 0.5f * x * (1.0f + erf_exact(x * 0.7071067811865475244f));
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
// 8. FlashAttention-2 Tiled simdgroup_float8x8 SDPA for D=64
//    Grid: (ceil(Lq / 32), Hq, B), Threadgroup: 128 threads (4 simdgroups)
//    Requires D == 64, Lq >= 32, k_end >= 64.
// ============================================================================

kernel void sdpa_flash_d64(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint D = 64;
    constexpr uint LD_KV = 68;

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

    threadgroup float KV[BN * LD_KV];       // 8704 B (reused for Q stage, K tile, V tile)
    threadgroup float Ss[4 * 8 * BN];       // 4096 B
    threadgroup float Os[4 * 8 * D];        // 8192 B
    threadgroup float row_m[4][8];
    threadgroup float row_l[4][8];
    threadgroup float row_alpha[4][8];

    threadgroup float *Ss_sg = Ss + sg * (8 * BN);
    threadgroup float *Os_sg = Os + sg * (8 * D);

    // Stage Q[BM, 64] into KV, pre-multiplied by scale
    for (uint idx = tid; idx < BM * D; idx += 128) {
        const uint r = idx >> 6;
        const uint d = idx & 63u;
        const uint gq = q0 + r;
        KV[r * LD_KV + d] = (gq < p.Lq) ? (Q[q_batch_base + (ulong)gq * q_stride + d] * p.scale) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_frag[8];
    UNROLL for (uint kk = 0; kk < 8; kk++) {
        simdgroup_load(q_frag[kk], KV + (sg * 8) * LD_KV + kk * 8, LD_KV);
    }

    simdgroup_float8x8 o_frag[8];
    UNROLL for (uint d = 0; d < 8; d++) {
        o_frag[d] = simdgroup_float8x8(0.0f);
    }

    if (lane < 8) {
        row_m[sg][lane] = -INFINITY;
        row_l[sg][lane] = 0.0f;
        row_alpha[sg][lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr = lane >> 2;   // 0..7 (8 query rows per simdgroup)
    const uint lc = lane & 3u;   // 0..3 (4 lanes cooperate per query row)

    for (uint k0 = 0; k0 < k_end; k0 += BN) {
        // Load K[BN, 64]
        for (uint idx = tid; idx < BN * D; idx += 128) {
            const uint r = idx >> 6;
            const uint d = idx & 63u;
            const uint gk = k0 + r;
            KV[r * LD_KV + d] = (gk < k_end) ? K[kv_batch_base + (ulong)gk * kv_stride + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T -> [8, 32] per simdgroup
        simdgroup_float8x8 s_frag[4];
        UNROLL for (uint j = 0; j < 4; j++) {
            s_frag[j] = simdgroup_float8x8(0.0f);
            UNROLL for (uint kk = 0; kk < 8; kk++) {
                simdgroup_float8x8 k_frag;
                simdgroup_load(k_frag, KV + (j * 8) * LD_KV + kk * 8, LD_KV, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_frag[j], q_frag[kk], k_frag, s_frag[j]);
            }
            simdgroup_store(s_frag[j], Ss_sg + j * 8, BN);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across the 32 keys of this tile (4 lanes per row, 8 cols per lane)
        float lmax = -INFINITY;
        float vals[8];
        UNROLL for (uint t = 0; t < 8; t++) {
            const uint c = lc * 8 + t;
            const float s = (k0 + c < k_end) ? Ss_sg[lr * BN + c] : -INFINITY;
            vals[t] = s;
            lmax = max(lmax, s);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2));

        const float m_old = row_m[sg][lr];
        const float m_new = max(m_old, lmax);
        const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);

        float lsum = 0.0f;
        UNROLL for (uint t = 0; t < 8; t++) {
            const uint c = lc * 8 + t;
            const float w = (k0 + c < k_end) ? exp(vals[t] - m_new) : 0.0f;
            Ss_sg[lr * BN + c] = w;
            lsum += w;
        }
        lsum += simd_shuffle_xor(lsum, 1);
        lsum += simd_shuffle_xor(lsum, 2);

        if (lc == 0) {
            row_m[sg][lr] = m_new;
            row_l[sg][lr] = row_l[sg][lr] * alpha + lsum;
            row_alpha[sg][lr] = alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale O accumulator on tiles after k0 == 0
        if (k0 > 0) {
            UNROLL for (uint d = 0; d < 8; d++) {
                simdgroup_store(o_frag[d], Os_sg + d * 8, D);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float a = row_alpha[sg][lr];
            UNROLL for (uint t = 0; t < 16; t++) {
                const uint col = lc * 16 + t;
                Os_sg[lr * D + col] *= a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint d = 0; d < 8; d++) {
                simdgroup_load(o_frag[d], Os_sg + d * 8, D);
            }
        }

        // Load V[BN, 64] into KV (all threads done reading K)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BN * D; idx += 128) {
            const uint r = idx >> 6;
            const uint d = idx & 63u;
            const uint gk = k0 + r;
            KV[r * LD_KV + d] = (gk < k_end) ? V[kv_batch_base + (ulong)gk * kv_stride + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += P @ V
        UNROLL for (uint j = 0; j < 4; j++) {
            simdgroup_float8x8 p_frag;
            simdgroup_load(p_frag, Ss_sg + j * 8, BN);
            UNROLL for (uint d = 0; d < 8; d++) {
                simdgroup_float8x8 v_frag;
                simdgroup_load(v_frag, KV + (j * 8) * LD_KV + d * 8, LD_KV);
                simdgroup_multiply_accumulate(o_frag[d], p_frag, v_frag, o_frag[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized O
    UNROLL for (uint d = 0; d < 8; d++) {
        simdgroup_store(o_frag[d], Os_sg + d * 8, D);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint gq = q0 + sg * 8 + lr;
    if (gq < p.Lq) {
        const float inv_l = (row_l[sg][lr] > 0.0f) ? (1.0f / row_l[sg][lr]) : 0.0f;
        device float *o_ptr = O + q_batch_base + (ulong)gq * q_stride;
        UNROLL for (uint t = 0; t < 16; t++) {
            const uint col = lc * 16 + t;
            o_ptr[col] = Os_sg[lr * D + col] * inv_l;
        }
    }
}
