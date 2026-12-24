// Metal 4 TensorOps (mpp::tensor_ops::matmul2d) Neural Accelerator GEMMs for ztab.
// Dynamically compiled at runtime with MTLLanguageVersion4_0 (0x40000); automatically
// falls back to MSL 3.1 simdgroup_8x8 kernels in ops.metal on older macOS/GPUs.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float mpp_erf_exact(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

inline float mpp_gelu_exact(float x) {
    return 0.5f * x * (1.0f + mpp_erf_exact(x * 0.7071067811865475244f));
}

struct GemmParams {
    uint M, N, K;
    uint has_bias;
};

template <typename InT, typename OutT, typename WT, int BM, int BN>
inline void mpp_gemm_nt_impl(
    device InT *X,
    device WT *W,
    device const float *bias,
    device OutT *Y,
    constant GemmParams &p,
    uint2 tg
) {
    constexpr auto desc = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false, // transpose_left = false (X is M x K row-major)
        true,  // transpose_right = true (W is N x K row-major -> W^T is K x N)
        false, // relaxed_precision = false
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);

    // Metal tensor extents list inner (contiguous, stride-1) dimension first.
    auto tA = tensor<device InT, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device WT, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    const bool apply_gelu = (p.has_bias & 4u) != 0u;
    const bool full_m = (m0 + BM <= M);
    const bool full_n = (n0 + BN <= N);

    if constexpr (sizeof(OutT) == 4) {
        if (!add_bias && !accum && !apply_gelu && full_m && full_n) {
            auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(N, M));
            auto mC = tC.slice(n0, m0);
            op.run(mA, mB, mC);
            return;
        }
    }

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto ids = cT.get_multidimensional_index(i);
            const int gn = n0 + int(ids[0]);
            const int gm = m0 + int(ids[1]);
            if (gm < M && gn < N) {
                float v = cT[i];
                if (add_bias) v += bias[gn];
                if (apply_gelu) v = mpp_gelu_exact(v);
                const ulong idx = (ulong)gm * (ulong)N + (ulong)gn;
                Y[idx] = OutT(accum ? (float(Y[idx]) + v) : v);
            }
        }
    }
}

kernel void mpp_gemm_f32_nt(
    device float *X [[buffer(0)]],
    device float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, float, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f16_nt(
    device float *X [[buffer(0)]],
    device half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, half, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f16_x16_y32_nt(
    device half *X [[buffer(0)]],
    device half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<half, float, half, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f16_x16_y16_nt(
    device half *X [[buffer(0)]],
    device half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<half, half, half, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f16_x32_y16_nt(
    device float *X [[buffer(0)]],
    device half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, half, half, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_nt(
    device float *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, bfloat, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f16_x16_y16_64x64_nt(
    device half *X [[buffer(0)]],
    device half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<half, half, half, 64, 64>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f16_x16_y32_64x64_nt(
    device half *X [[buffer(0)]],
    device half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<half, float, half, 64, 64>(X, W, bias, Y, p, tg);
}

// ============================================================================
// Metal 4 TensorOps FlashAttention-2 (BM=32, BN=32, execution_simdgroups<4>)
// Register-only accumulator rescaling verified by Lean Theorem 6
// (`mpp_sdpa_register_rescale`): oT[i] *= row_alpha[ids[1]].
// ============================================================================

struct SdpaParams {
    uint B;
    uint Lq;
    uint Lk;
    uint Hq;
    uint Hkv;
    uint D;
    float scale;
    uint k_limit;
};

template <int D, int BN, typename OutT>
inline void mpp_sdpa_flash_f16_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device OutT *O,
    constant SdpaParams &p,
    threadgroup half *Q_tg,
    threadgroup half *KV_tg,
    threadgroup float *Ss,
    threadgroup float *row_m,
    threadgroup float *row_l,
    threadgroup float *row_alpha,
    uint3 tg,
    uint tid,
    uint sg,
    uint lane
) {
    constexpr int BM = 32;
    constexpr uint D4 = uint(D) / 4u;
    threadgroup half *Ps = reinterpret_cast<threadgroup half *>(Ss);

    const uint q0 = tg.x * uint(BM);
    const uint hq = tg.y;
    const uint b = tg.z;
    if (q0 >= p.Lq || hq >= p.Hq || b >= p.B) return;

    const uint gqa_ratio = p.Hq / p.Hkv;
    const uint hkv = hq / gqa_ratio;
    const uint k_end = (p.k_limit > 0u && p.k_limit < p.Lk) ? p.k_limit : p.Lk;

    const ulong q_batch_base = (ulong)b * p.Lq * p.Hq * uint(D) + (ulong)hq * uint(D);
    const ulong q_stride = (ulong)p.Hq * uint(D);
    const ulong kv_batch_base = (ulong)b * p.Lk * p.Hkv * uint(D) + (ulong)hkv * uint(D);
    const ulong kv_stride = (ulong)p.Hkv * uint(D);

    // Load Q[BM, D] once into threadgroup half memory, pre-scaled by p.scale.
    for (uint idx = tid; idx < uint(BM) * D4; idx += 128u) {
        const uint r = idx / D4;
        const uint d4 = idx % D4;
        const uint gq = q0 + r;
        threadgroup half *dst = Q_tg + r * uint(D) + d4 * 4u;
        if (gq < p.Lq) {
            const float4 qv = *((device const float4 *)(Q + q_batch_base + (ulong)gq * q_stride + d4 * 4u));
            dst[0] = half(qv.x * p.scale);
            dst[1] = half(qv.y * p.scale);
            dst[2] = half(qv.z * p.scale);
            dst[3] = half(qv.w * p.scale);
        } else {
            dst[0] = half(0.0f);
            dst[1] = half(0.0f);
            dst[2] = half(0.0f);
            dst[3] = half(0.0f);
        }
    }
    if (tid < uint(BM)) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 0.0f;
    }

    constexpr auto qk_desc = matmul2d_descriptor(
        BM, BN, D,
        false, // Q is [BM, D] row-major
        true,  // K is [BN, D] row-major -> K^T is [D, BN]
        false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto pv_desc = matmul2d_descriptor(
        BM, D, BN,
        false, // P is [BM, BN] row-major
        false, // V is [BN, D] row-major
        false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Q_tg, dextents<int32_t, 2>(D, BM));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(KV_tg, dextents<int32_t, 2>(D, BN));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ss, dextents<int32_t, 2>(BN, BM));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(BN, BM));
    auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(KV_tg, dextents<int32_t, 2>(D, BN));

    auto oT = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    for (uint k0 = 0; k0 < k_end; k0 += uint(BN)) {
        // 1. Load K[BN, D] -> KV_tg
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup half *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < k_end) {
                const float4 kv = *((device const float4 *)(K + kv_batch_base + (ulong)gk * kv_stride + d4 * 4u));
                dst[0] = half(kv.x);
                dst[1] = half(kv.y);
                dst[2] = half(kv.z);
                dst[3] = half(kv.w);
            } else {
                dst[0] = half(0.0f);
                dst[1] = half(0.0f);
                dst[2] = half(0.0f);
                dst[3] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Direct S = Q @ K^T -> threadgroup Ss (zero sT register-to-smem scatter!)
        qk_op.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax in-place (Ps aliases Ss safely per row after loading into registers).
        if constexpr (BN == 64) {
            const bool v0 = (k0 + lane < k_end);
            const bool v1 = (k0 + 32u + lane < k_end);
            float s0_buf[8];
            float s1_buf[8];
            float m_new_buf[8];
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                const float s0 = v0 ? Ss[r * 64u + lane] : -INFINITY;
                const float s1 = v1 ? Ss[r * 64u + 32u + lane] : -INFINITY;
                s0_buf[r_loc] = s0;
                s1_buf[r_loc] = s1;
                const float m_blk = simd_max(max(s0, s1));
                const float m_cur = row_m[r];
                const float m_new = max(m_cur, m_blk);
                m_new_buf[r_loc] = m_new;
                const float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
                const float p0 = v0 ? exp(s0 - m_new) : 0.0f;
                const float p1 = v1 ? exp(s1 - m_new) : 0.0f;
                const float l_blk = simd_sum(p0 + p1);
                s0_buf[r_loc] = p0;
                s1_buf[r_loc] = p1;
                if (lane == 0u) {
                    row_m[r] = m_new;
                    row_l[r] = row_l[r] * alpha + l_blk;
                    row_alpha[r] = alpha;
                }
            }
            // All 8 rows read from Ss BEFORE writing Ps (which aliases first half of Ss).
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                Ps[r * 64u + lane] = half(s0_buf[r_loc]);
                Ps[r * 64u + 32u + lane] = half(s1_buf[r_loc]);
            }
        } else {
            const bool key_valid = (k0 + lane < k_end);
            float p_buf[8];
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                const float s = key_valid ? Ss[r * uint(BN) + lane] : -INFINITY;
                const float m_blk = simd_max(s);
                const float m_cur = row_m[r];
                const float m_new = max(m_cur, m_blk);
                const float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
                const float pv = key_valid ? exp(s - m_new) : 0.0f;
                const float l_blk = simd_sum(pv);
                p_buf[r_loc] = pv;
                if (lane == 0u) {
                    row_m[r] = m_new;
                    row_l[r] = row_l[r] * alpha + l_blk;
                    row_alpha[r] = alpha;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                Ps[r * uint(BN) + lane] = half(p_buf[r_loc]);
            }
        }

        // 4. Overlap V[BN, D] global load into KV_tg.
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup half *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < k_end) {
                const float4 vv = *((device const float4 *)(V + kv_batch_base + (ulong)gk * kv_stride + d4 * 4u));
                dst[0] = half(vv.x);
                dst[1] = half(vv.y);
                dst[2] = half(vv.z);
                dst[3] = half(vv.w);
            } else {
                dst[0] = half(0.0f);
                dst[1] = half(0.0f);
                dst[2] = half(0.0f);
                dst[3] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Register-only rescaling + O += P @ V via Metal 4 TensorOps matmul2d
        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto ids = oT.get_multidimensional_index(i);
                    oT[i] *= row_alpha[int(ids[1])];
                }
            }
        }
        pv_op.run(tP, tV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Final normalized store directly to float or half output buffer.
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto ids = oT.get_multidimensional_index(i);
            const uint r = uint(ids[1]);
            const uint d = uint(ids[0]);
            const uint gq = q0 + r;
            if (gq < p.Lq) {
                const float l = row_l[r];
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                O[q_batch_base + (ulong)gq * q_stride + d] = OutT(oT[i] * inv_l);
            }
        }
    }
}

#define DEFINE_MPP_SDPA(NAME, DIM, BN_VAL, OUT_T) \
kernel void NAME( \
    device const float *Q [[buffer(0)]], \
    device const float *K [[buffer(1)]], \
    device const float *V [[buffer(2)]], \
    device OUT_T *O [[buffer(3)]], \
    constant SdpaParams &p [[buffer(4)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half Q_tg[32 * (DIM)]; \
    threadgroup half KV_tg[(BN_VAL) * (DIM)]; \
    threadgroup float Ss[32 * (BN_VAL)]; \
    threadgroup float rm[32], rl[32], ra[32]; \
    mpp_sdpa_flash_f16_impl<DIM, BN_VAL, OUT_T>(Q, K, V, O, p, Q_tg, KV_tg, Ss, rm, rl, ra, tg, tid, sg, lane); \
}

DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_d16, 16, 64, float)
DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_d32, 32, 64, float)
DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_d64, 64, 64, float)
DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_d128, 128, 32, float)
DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_out16_d16, 16, 64, half)
DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_out16_d32, 32, 64, half)
DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_out16_d64, 64, 64, half)
DEFINE_MPP_SDPA(mpp_sdpa_flash_f16_out16_d128, 128, 32, half)
