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
