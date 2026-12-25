// CUDA compute kernels for ztab (TabICL v2, TabPFN v3.5/v2.6, Kumo, Causilo).
// Zero external header dependencies (compiled at runtime via NVRTC).

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned long long ulong;

__device__ __forceinline__ float f16_to_f32(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ ushort f32_to_f16_bits(float f) {
    ushort h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float bf16_to_f32(ushort h) {
    return __uint_as_float(((uint)h) << 16);
}

__device__ __forceinline__ ushort f32_to_bf16_bits(float f) {
    uint bits = __float_as_uint(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (ushort)((bits >> 16) | 0x0040u);
    uint rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    return (ushort)((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Exact erf(x) approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
__device__ __forceinline__ float erf_exact(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * expf(-ax * ax);
    return sign * y;
}

__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf_exact(x * 0.7071067811865475244f));
}

// ============================================================================
// 0. cuBLAS helper kernels (cast & epilogue)
// ============================================================================

extern "C" __global__ void f32_to_f16(const float *src, ushort *dst, uint n) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_f16_bits(src[i]);
}

extern "C" __global__ void f32_to_bf16(const float *src, ushort *dst, uint n) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_bits(src[i]);
}

struct GemmParams {
    uint M, N, K;
    uint has_bias; // bit 0 = add_bias, bit 1 = accumulate, bit 2 = apply_gelu
};

extern "C" __global__ void gemm_epilogue_f32(float *Y, const float *bias, GemmParams p) {
    ulong total = (ulong)p.M * p.N;
    ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = Y[i];
    if ((p.has_bias & 1u) != 0u) v += bias[i % p.N];
    if ((p.has_bias & 4u) != 0u) v = gelu_exact(v);
    Y[i] = v;
}

extern "C" __global__ void gemm_epilogue_f16(ushort *Y, const float *bias, GemmParams p) {
    ulong total = (ulong)p.M * p.N;
    ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = f16_to_f32(Y[i]);
    if ((p.has_bias & 1u) != 0u) v += bias[i % p.N];
    if ((p.has_bias & 4u) != 0u) v = gelu_exact(v);
    Y[i] = f32_to_f16_bits(v);
}

// ============================================================================
// 1. Tiled 64x64 GEMM kernels (128 threads/block -> 8x4 thread tile, BK=16)
//    Used when cuBLAS is absent, for fused accum+GELU, and for Group-32 Q8.
// ============================================================================

template <int X_MODE, int W_MODE, int Y_MODE>
__device__ __forceinline__ void gemm_nt_64x64_impl(
    const void *X_raw,
    const void *W_raw,
    const float *bias,
    void *Y_raw,
    GemmParams p
) {
    // 128 threads = 16 (n) x 8 (m), each thread computes 8 (m) x 4 (n) outputs -> 64x64 tile
    const uint tid = threadIdx.x;
    const uint tx = tid & 15u;  // 0..15 -> 4 cols each = 64
    const uint ty = tid >> 4;   // 0..7  -> 8 rows each = 64
    const uint m0 = blockIdx.y * 64u;
    const uint n0 = blockIdx.x * 64u;

    __shared__ float As[64][17];
    __shared__ float Bs[64][17];

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < p.K; k0 += 16u) {
        // Load 64x16 = 1024 elements using 128 threads (8 loads/thread)
        #pragma unroll
        for (uint s = 0; s < 8; s++) {
            uint idx = tid + s * 128u;
            uint r = idx >> 4;
            uint c = idx & 15u;
            uint gm = m0 + r;
            uint gk = k0 + c;
            float xv = 0.0f;
            if (gm < p.M && gk < p.K) {
                ulong off = (ulong)gm * p.K + gk;
                if (X_MODE == 0) xv = ((const float *)X_raw)[off];
                else xv = f16_to_f32(((const ushort *)X_raw)[off]);
            }
            As[r][c] = xv;

            uint gn = n0 + r;
            float wv = 0.0f;
            if (gn < p.N && gk < p.K) {
                ulong off = (ulong)gn * p.K + gk;
                if (W_MODE == 0) wv = ((const float *)W_raw)[off];
                else if (W_MODE == 1) wv = f16_to_f32(((const ushort *)W_raw)[off]);
                else wv = bf16_to_f32(((const ushort *)W_raw)[off]);
            }
            Bs[r][c] = wv;
        }
        __syncthreads();

        #pragma unroll
        for (uint kk = 0; kk < 16u; kk++) {
            float a[8], b[4];
            #pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[ty * 8u + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[tx * 4u + j][kk];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    const bool apply_gelu = (p.has_bias & 4u) != 0u;

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint gm = m0 + ty * 8u + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint gn = n0 + tx * 4u + j;
            if (gn >= p.N) continue;
            float v = acc[i][j];
            if (add_bias) v += bias[gn];
            if (apply_gelu) v = gelu_exact(v);
            ulong out_idx = (ulong)gm * p.N + gn;
            if (Y_MODE == 0) {
                float *Y = (float *)Y_raw;
                Y[out_idx] = accum ? (Y[out_idx] + v) : v;
            } else {
                ushort *Y = (ushort *)Y_raw;
                Y[out_idx] = f32_to_f16_bits(accum ? (f16_to_f32(Y[out_idx]) + v) : v);
            }
        }
    }
}

extern "C" __global__ void gemm_f32_nt(const float *X, const float *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_64x64_impl<0, 0, 0>(X, W, bias, Y, p);
}
extern "C" __global__ void gemm_f16_nt(const float *X, const ushort *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_64x64_impl<0, 1, 0>(X, W, bias, Y, p);
}
extern "C" __global__ void gemm_f16_x16_y32_nt(const ushort *X, const ushort *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_64x64_impl<1, 1, 0>(X, W, bias, Y, p);
}
extern "C" __global__ void gemm_f16_x16_y16_nt(const ushort *X, const ushort *W, const float *bias, ushort *Y, GemmParams p) {
    gemm_nt_64x64_impl<1, 1, 1>(X, W, bias, Y, p);
}
extern "C" __global__ void gemm_f16_x32_y16_nt(const float *X, const ushort *W, const float *bias, ushort *Y, GemmParams p) {
    gemm_nt_64x64_impl<0, 1, 1>(X, W, bias, Y, p);
}
extern "C" __global__ void gemm_bf16_nt(const float *X, const ushort *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_64x64_impl<0, 2, 0>(X, W, bias, Y, p);
}

struct GemmQ8Params {
    uint M, N, K;
    uint has_bias;
    uint n_groups;
};

extern "C" __global__ void gemm_q8_nt(
    const float *X,
    const signed char *Wq,
    const float *Ws,
    const float *bias,
    float *Y,
    GemmQ8Params p
) {
    const uint tid = threadIdx.x;
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint m0 = blockIdx.y * 64u;
    const uint n0 = blockIdx.x * 64u;
    const uint K_pad = p.n_groups * 32u;

    __shared__ float As[64][33];
    __shared__ float Bs[64][33];

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        const uint grp = k0 >> 5;
        // Load 64x32 = 2048 elements using 128 threads (16 loads/thread)
        #pragma unroll
        for (uint s = 0; s < 16; s++) {
            uint idx = tid + s * 128u;
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gk = k0 + c;
            As[r][c] = (gm < p.M && gk < p.K) ? X[(ulong)gm * p.K + gk] : 0.0f;

            uint gn = n0 + r;
            if (gn < p.N && gk < p.K) {
                float sc = Ws[(ulong)gn * p.n_groups + grp];
                Bs[r][c] = (float)Wq[(ulong)gn * K_pad + gk] * sc;
            } else {
                Bs[r][c] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk++) {
            float a[8], b[4];
            #pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[ty * 8u + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[tx * 4u + j][kk];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    const bool apply_gelu = (p.has_bias & 4u) != 0u;

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint gm = m0 + ty * 8u + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint gn = n0 + tx * 4u + j;
            if (gn >= p.N) continue;
            float v = acc[i][j];
            if (add_bias) v += bias[gn];
            if (apply_gelu) v = gelu_exact(v);
            ulong out_idx = (ulong)gm * p.N + gn;
            Y[out_idx] = accum ? (Y[out_idx] + v) : v;
        }
    }
}

// ============================================================================
// 2. LayerNorm & RMSNorm (warp dim<=256, 128-thread block dim>256)
//    + Fused Residual-Add & FP16 AMP output variants
// ============================================================================

struct NormParams {
    uint rows;
    uint dim;
    float eps;
    uint flags; // bit 0: has_weight, bit 1: has_bias (LN) / clamp_eps (RMS)
};

template <bool OUT_F16, bool ADD_RES>
__device__ __forceinline__ void layer_norm_warp_impl(
    float *X, const float *delta, const float *W, const float *B, void *Y_raw, NormParams p
) {
    const uint row = blockIdx.x;
    const uint lane = threadIdx.x;
    if (row >= p.rows) return;
    float *xr = X + (ulong)row * p.dim;
    const float *dr = ADD_RES ? (delta + (ulong)row * p.dim) : nullptr;

    float vals[8];
    uint k = 0;
    float sum = 0.0f;
    for (uint c = lane; c < p.dim; c += 32u) {
        float v = xr[c];
        if (ADD_RES) {
            v += dr[c];
            xr[c] = v;
        }
        vals[k++] = v;
        sum += v;
    }
    const float mean = warp_sum(sum) / (float)p.dim;
    float vsum = 0.0f;
    for (uint i = 0; i < k; i++) {
        float d = vals[i] - mean;
        vsum += d * d;
    }
    const float inv_std = rsqrtf(warp_sum(vsum) / (float)p.dim + p.eps);
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    uint i = 0;
    for (uint c = lane; c < p.dim; c += 32u) {
        float v = (vals[i++] - mean) * inv_std;
        if (has_w) v *= W[c];
        if (has_b) v += B[c];
        if (OUT_F16) ((ushort *)Y_raw)[(ulong)row * p.dim + c] = f32_to_f16_bits(v);
        else ((float *)Y_raw)[(ulong)row * p.dim + c] = v;
    }
}

template <bool OUT_F16, bool ADD_RES>
__device__ __forceinline__ void layer_norm_tg_impl(
    float *X, const float *delta, const float *W, const float *B, void *Y_raw, NormParams p
) {
    __shared__ float s_sum[4], s_vsum[4];
    const uint row = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (row >= p.rows) return;
    float *xr = X + (ulong)row * p.dim;
    const float *dr = ADD_RES ? (delta + (ulong)row * p.dim) : nullptr;

    float sum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128u) {
        float v = xr[c];
        if (ADD_RES) {
            v += dr[c];
            xr[c] = v;
        }
        sum += v;
    }
    sum = warp_sum(sum);
    if (lane == 0) s_sum[sg] = sum;
    __syncthreads();
    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float)p.dim;

    float vsum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128u) {
        float d = xr[c] - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if (lane == 0) s_vsum[sg] = vsum;
    __syncthreads();
    const float inv_std = rsqrtf((s_vsum[0] + s_vsum[1] + s_vsum[2] + s_vsum[3]) / (float)p.dim + p.eps);

    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    for (uint c = tid; c < p.dim; c += 128u) {
        float v = (xr[c] - mean) * inv_std;
        if (has_w) v *= W[c];
        if (has_b) v += B[c];
        if (OUT_F16) ((ushort *)Y_raw)[(ulong)row * p.dim + c] = f32_to_f16_bits(v);
        else ((float *)Y_raw)[(ulong)row * p.dim + c] = v;
    }
}

template <bool OUT_F16, bool ADD_RES>
__device__ __forceinline__ void rms_norm_warp_impl(
    float *X, const float *delta, const float *W, void *Y_raw, NormParams p
) {
    const uint row = blockIdx.x;
    const uint lane = threadIdx.x;
    if (row >= p.rows) return;
    float *xr = X + (ulong)row * p.dim;
    const float *dr = ADD_RES ? (delta + (ulong)row * p.dim) : nullptr;

    float vals[8];
    uint k = 0;
    float vsum = 0.0f;
    for (uint c = lane; c < p.dim; c += 32u) {
        float v = xr[c];
        if (ADD_RES) {
            v += dr[c];
            xr[c] = v;
        }
        vals[k++] = v;
        vsum += v * v;
    }
    const float mean_sq = warp_sum(vsum) / (float)p.dim;
    const bool clamp_eps = (p.flags & 2u) != 0u;
    const float inv_rms = rsqrtf(clamp_eps ? fmaxf(mean_sq, p.eps) : (mean_sq + p.eps));
    const bool has_w = (p.flags & 1u) != 0u;
    uint i = 0;
    for (uint c = lane; c < p.dim; c += 32u) {
        float v = vals[i++] * inv_rms;
        if (has_w) v *= W[c];
        if (OUT_F16) ((ushort *)Y_raw)[(ulong)row * p.dim + c] = f32_to_f16_bits(v);
        else ((float *)Y_raw)[(ulong)row * p.dim + c] = v;
    }
}

template <bool OUT_F16, bool ADD_RES>
__device__ __forceinline__ void rms_norm_tg_impl(
    float *X, const float *delta, const float *W, void *Y_raw, NormParams p
) {
    __shared__ float scratch[4];
    const uint row = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (row >= p.rows) return;
    float *xr = X + (ulong)row * p.dim;
    const float *dr = ADD_RES ? (delta + (ulong)row * p.dim) : nullptr;

    float vsum = 0.0f;
    for (uint c = tid; c < p.dim; c += 128u) {
        float v = xr[c];
        if (ADD_RES) {
            v += dr[c];
            xr[c] = v;
        }
        vsum += v * v;
    }
    vsum = warp_sum(vsum);
    if (lane == 0) scratch[sg] = vsum;
    __syncthreads();
    const float mean_sq = (scratch[0] + scratch[1] + scratch[2] + scratch[3]) / (float)p.dim;
    const bool clamp_eps = (p.flags & 2u) != 0u;
    const float inv_rms = rsqrtf(clamp_eps ? fmaxf(mean_sq, p.eps) : (mean_sq + p.eps));

    const bool has_w = (p.flags & 1u) != 0u;
    for (uint c = tid; c < p.dim; c += 128u) {
        float v = xr[c] * inv_rms;
        if (has_w) v *= W[c];
        if (OUT_F16) ((ushort *)Y_raw)[(ulong)row * p.dim + c] = f32_to_f16_bits(v);
        else ((float *)Y_raw)[(ulong)row * p.dim + c] = v;
    }
}

extern "C" __global__ void layer_norm(float *X, const float *W, const float *B, float *Y, NormParams p) { layer_norm_tg_impl<false, false>(X, nullptr, W, B, Y, p); }
extern "C" __global__ void layer_norm_warp(float *X, const float *W, const float *B, float *Y, NormParams p) { layer_norm_warp_impl<false, false>(X, nullptr, W, B, Y, p); }
extern "C" __global__ void layer_norm_f16(float *X, const float *W, const float *B, ushort *Y, NormParams p) { layer_norm_tg_impl<true, false>(X, nullptr, W, B, Y, p); }
extern "C" __global__ void layer_norm_warp_f16(float *X, const float *W, const float *B, ushort *Y, NormParams p) { layer_norm_warp_impl<true, false>(X, nullptr, W, B, Y, p); }

extern "C" __global__ void add_layer_norm(float *X, const float *delta, const float *W, const float *B, float *Y, NormParams p) { layer_norm_tg_impl<false, true>(X, delta, W, B, Y, p); }
extern "C" __global__ void add_layer_norm_warp(float *X, const float *delta, const float *W, const float *B, float *Y, NormParams p) { layer_norm_warp_impl<false, true>(X, delta, W, B, Y, p); }
extern "C" __global__ void add_layer_norm_f16(float *X, const float *delta, const float *W, const float *B, ushort *Y, NormParams p) { layer_norm_tg_impl<true, true>(X, delta, W, B, Y, p); }
extern "C" __global__ void add_layer_norm_warp_f16(float *X, const float *delta, const float *W, const float *B, ushort *Y, NormParams p) { layer_norm_warp_impl<true, true>(X, delta, W, B, Y, p); }

extern "C" __global__ void rms_norm(float *X, const float *W, float *Y, NormParams p) { rms_norm_tg_impl<false, false>(X, nullptr, W, Y, p); }
extern "C" __global__ void rms_norm_warp(float *X, const float *W, float *Y, NormParams p) { rms_norm_warp_impl<false, false>(X, nullptr, W, Y, p); }
extern "C" __global__ void rms_norm_f16(float *X, const float *W, ushort *Y, NormParams p) { rms_norm_tg_impl<true, false>(X, nullptr, W, Y, p); }
extern "C" __global__ void rms_norm_warp_f16(float *X, const float *W, ushort *Y, NormParams p) { rms_norm_warp_impl<true, false>(X, nullptr, W, Y, p); }

extern "C" __global__ void add_rms_norm(float *X, const float *delta, const float *W, float *Y, NormParams p) { rms_norm_tg_impl<false, true>(X, delta, W, Y, p); }
extern "C" __global__ void add_rms_norm_warp(float *X, const float *delta, const float *W, float *Y, NormParams p) { rms_norm_warp_impl<false, true>(X, delta, W, Y, p); }
extern "C" __global__ void add_rms_norm_f16(float *X, const float *delta, const float *W, ushort *Y, NormParams p) { rms_norm_tg_impl<true, true>(X, delta, W, Y, p); }
extern "C" __global__ void add_rms_norm_warp_f16(float *X, const float *delta, const float *W, ushort *Y, NormParams p) { rms_norm_warp_impl<true, true>(X, delta, W, Y, p); }

// ============================================================================
// 3. Elementwise activations & residual ops
// ============================================================================

struct ElemParams {
    uint n;
    float alpha;
};

extern "C" __global__ void gelu_inplace(float *X, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) X[i] = gelu_exact(X[i]);
}

extern "C" __global__ void silu_inplace(float *X, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) {
        float x = X[i];
        X[i] = x / (1.0f + expf(-x));
    }
}

extern "C" __global__ void relu_inplace(float *X, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) X[i] = fmaxf(X[i], 0.0f);
}

extern "C" __global__ void add_scaled(float *Y, const float *X, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) Y[i] += p.alpha * X[i];
}

extern "C" __global__ void swiglu_mul(const float *gate, const float *val, float *out, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * val[i];
    }
}

// ============================================================================
// 4. Rotary Positional Embeddings (RoPE) on layout [B, L, H, D]
// ============================================================================

struct RopeParams {
    uint B, L, H, D;
    float base;
    uint interleaved;
};

extern "C" __global__ void rope_1d(float *X, RopeParams p) {
    const uint half_d = p.D >> 1;
    const uint pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint h = blockIdx.y * blockDim.y + threadIdx.y;
    const uint bl = blockIdx.z * blockDim.z + threadIdx.z;
    if (pair_idx >= half_d || h >= p.H || bl >= p.B * p.L) return;

    const uint l = bl % p.L;
    const float inv_freq = powf(p.base, -(float)(2u * pair_idx) / (float)p.D);
    const float angle = (float)l * inv_freq;
    const float cs = cosf(angle);
    const float sn = sinf(angle);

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
// ============================================================================

struct QassmaxParams {
    uint BL, H, D;
    uint has_qmod;
};

extern "C" __global__ void qassmax_apply(float *Q, const float *base_scale, const float *q_mod, QassmaxParams p) {
    const uint total = p.BL * p.H * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint hd = i % (p.H * p.D);
    float s = base_scale[hd];
    if (p.has_qmod == 1u) {
        s *= (1.0f + tanhf(q_mod[i]));
    } else if (p.has_qmod == 2u) {
        const float LN2 = 0.6931471805599453f;
        const float INV_LN2 = 1.4426950408889634f;
        s *= expf(LN2 * tanhf(q_mod[i] * INV_LN2));
    }
    Q[i] *= s;
}

// ============================================================================
// 6. Batched Online-Softmax SDPA & Tiled FlashAttention-2 SDPA
// ============================================================================

struct SdpaParams {
    uint B, Lq, Lk, Hq, Hkv, D;
    float scale;
    uint k_limit;
};

template <bool OUT_F16>
__device__ __forceinline__ void sdpa_batched_impl(
    const float *Q, const float *K, const float *V, void *O_raw, SdpaParams p
) {
    const uint q_idx = blockIdx.x;
    const uint hq = blockIdx.y;
    const uint b = blockIdx.z;
    const uint lane = threadIdx.x;
    if (q_idx >= p.Lq || hq >= p.Hq || b >= p.B) return;

    const uint gqa_ratio = p.Hq / p.Hkv;
    const uint hkv = hq / gqa_ratio;
    const uint k_end = (p.k_limit > 0u && p.k_limit < p.Lk) ? p.k_limit : p.Lk;

    const ulong q_off = (((ulong)b * p.Lq + q_idx) * p.Hq + hq) * p.D;
    const float *q_ptr = Q + q_off;

    float q_reg[8];
    float o_reg[8];
    uint n_reg = 0;
    for (uint d = lane; d < p.D; d += 32u) {
        q_reg[n_reg] = q_ptr[d] * p.scale;
        o_reg[n_reg] = 0.0f;
        n_reg++;
    }

    float m = -1e38f;
    bool has_m = false;
    float l = 0.0f;

    const ulong kv_batch_base = (ulong)b * p.Lk * p.Hkv * p.D + (ulong)hkv * p.D;
    const ulong kv_stride = (ulong)p.Hkv * p.D;

    for (uint k = 0; k < k_end; k++) {
        const float *k_ptr = K + kv_batch_base + (ulong)k * kv_stride;
        float dot = 0.0f;
        uint r = 0;
        for (uint d = lane; d < p.D; d += 32u) {
            dot += q_reg[r] * k_ptr[d];
            r++;
        }
        dot = warp_sum(dot);

        float m_new = has_m ? fmaxf(m, dot) : dot;
        float alpha = has_m ? expf(m - m_new) : 0.0f;
        float beta = expf(dot - m_new);
        l = l * alpha + beta;

        const float *v_ptr = V + kv_batch_base + (ulong)k * kv_stride;
        r = 0;
        for (uint d = lane; d < p.D; d += 32u) {
            o_reg[r] = o_reg[r] * alpha + beta * v_ptr[d];
            r++;
        }
        m = m_new;
        has_m = true;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint r = 0;
    for (uint d = lane; d < p.D; d += 32u) {
        float ov = o_reg[r] * inv_l;
        if (OUT_F16) ((ushort *)O_raw)[q_off + d] = f32_to_f16_bits(ov);
        else ((float *)O_raw)[q_off + d] = ov;
        r++;
    }
}

extern "C" __global__ void sdpa_batched(const float *Q, const float *K, const float *V, float *O, SdpaParams p) {
    sdpa_batched_impl<false>(Q, K, V, O, p);
}
extern "C" __global__ void sdpa_batched_f16out(const float *Q, const float *K, const float *V, ushort *O, SdpaParams p) {
    sdpa_batched_impl<true>(Q, K, V, O, p);
}

// Tiled FlashAttention-2: Grid (ceil(Lq/32), Hq, B), Block 128 threads (4 warps).
// Each 4-lane sub-warp (lr = lane >> 2, lc = lane & 3) owns 1 query row and D/4 dims.
template <uint D, uint BN, bool OUT_F16>
__device__ __forceinline__ void sdpa_flash_cuda_impl(
    const float *Q, const float *K, const float *V, void *O_raw, SdpaParams p
) {
    constexpr uint BM = 32;
    constexpr uint LD_KV = D + 4;
    constexpr uint D4 = D / 4;

    const uint q0 = blockIdx.x * BM;
    const uint hq = blockIdx.y;
    const uint b = blockIdx.z;
    if (q0 >= p.Lq || hq >= p.Hq || b >= p.B) return;

    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint lr = lane >> 2;
    const uint lc = lane & 3u;
    const uint gq = q0 + sg * 8u + lr;

    const uint gqa_ratio = p.Hq / p.Hkv;
    const uint hkv = hq / gqa_ratio;
    const uint k_end = (p.k_limit > 0u && p.k_limit < p.Lk) ? p.k_limit : p.Lk;

    const ulong q_batch_base = (ulong)b * p.Lq * p.Hq * D + (ulong)hq * D;
    const ulong q_stride = (ulong)p.Hq * D;
    const ulong kv_batch_base = (ulong)b * p.Lk * p.Hkv * D + (ulong)hkv * D;
    const ulong kv_stride = (ulong)p.Hkv * D;

    __shared__ float KV[BN * LD_KV];

    float q_reg[D4];
    float o_reg[D4];
    if (gq < p.Lq) {
        const float *q_ptr = Q + q_batch_base + (ulong)gq * q_stride;
        #pragma unroll
        for (uint t = 0; t < D4; t++) {
            q_reg[t] = q_ptr[t * 4u + lc] * p.scale;
            o_reg[t] = 0.0f;
        }
    } else {
        #pragma unroll
        for (uint t = 0; t < D4; t++) {
            q_reg[t] = 0.0f;
            o_reg[t] = 0.0f;
        }
    }

    float m = -1e38f;
    bool has_m = false;
    float l = 0.0f;

    for (uint k0 = 0; k0 < k_end; k0 += BN) {
        // Cooperative load K[BN, D]
        for (uint idx = tid; idx < BN * D4; idx += 128u) {
            uint r = idx / D4;
            uint d4 = idx % D4;
            uint gk = k0 + r;
            float *dst = KV + r * LD_KV + d4 * 4u;
            if (gk < k_end) {
                const float *src = K + kv_batch_base + (ulong)gk * kv_stride + d4 * 4u;
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
                dst[3] = 0.0f;
            }
        }
        __syncthreads();

        float scores[BN];
        float tile_max = -1e38f;
        bool has_tile = false;
        const uint valid_bn = (k0 + BN <= k_end) ? BN : (k_end - k0);

        #pragma unroll
        for (uint j = 0; j < BN; j++) {
            float dot = 0.0f;
            if (j < valid_bn) {
                const float *k_row = KV + j * LD_KV;
                #pragma unroll
                for (uint t = 0; t < D4; t++) {
                    dot += q_reg[t] * k_row[t * 4u + lc];
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                scores[j] = dot;
                tile_max = has_tile ? fmaxf(tile_max, dot) : dot;
                has_tile = true;
            } else {
                scores[j] = -1e38f;
            }
        }

        float m_new = has_m ? fmaxf(m, tile_max) : tile_max;
        float alpha = has_m ? expf(m - m_new) : 0.0f;
        float lsum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < BN; j++) {
            if (j < valid_bn) {
                float w = expf(scores[j] - m_new);
                scores[j] = w;
                lsum += w;
            } else {
                scores[j] = 0.0f;
            }
        }
        l = l * alpha + lsum;
        if (has_m) {
            #pragma unroll
            for (uint t = 0; t < D4; t++) o_reg[t] *= alpha;
        }
        m = m_new;
        has_m = true;

        __syncthreads();

        // Cooperative load V[BN, D]
        for (uint idx = tid; idx < BN * D4; idx += 128u) {
            uint r = idx / D4;
            uint d4 = idx % D4;
            uint gk = k0 + r;
            float *dst = KV + r * LD_KV + d4 * 4u;
            if (gk < k_end) {
                const float *src = V + kv_batch_base + (ulong)gk * kv_stride + d4 * 4u;
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
                dst[3] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint j = 0; j < BN; j++) {
            if (j < valid_bn) {
                const float w = scores[j];
                const float *v_row = KV + j * LD_KV;
                #pragma unroll
                for (uint t = 0; t < D4; t++) {
                    o_reg[t] += w * v_row[t * 4u + lc];
                }
            }
        }
        __syncthreads();
    }

    if (gq < p.Lq) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const ulong o_off = q_batch_base + (ulong)gq * q_stride;
        #pragma unroll
        for (uint t = 0; t < D4; t++) {
            float ov = o_reg[t] * inv_l;
            if (OUT_F16) ((ushort *)O_raw)[o_off + t * 4u + lc] = f32_to_f16_bits(ov);
            else ((float *)O_raw)[o_off + t * 4u + lc] = ov;
        }
    }
}

extern "C" __global__ void sdpa_flash_f32_d16(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<16, 32, false>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f32_d32(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<32, 32, false>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f32_d64(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<64, 32, false>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f32_d128(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<128, 16, false>(Q, K, V, O, p); }

extern "C" __global__ void sdpa_flash_f16_d16(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<16, 32, false>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f16_d32(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<32, 32, false>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f16_d64(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<64, 32, false>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f16_d128(const float *Q, const float *K, const float *V, float *O, SdpaParams p) { sdpa_flash_cuda_impl<128, 16, false>(Q, K, V, O, p); }

extern "C" __global__ void sdpa_flash_f16_out16_d16(const float *Q, const float *K, const float *V, ushort *O, SdpaParams p) { sdpa_flash_cuda_impl<16, 32, true>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f16_out16_d32(const float *Q, const float *K, const float *V, ushort *O, SdpaParams p) { sdpa_flash_cuda_impl<32, 32, true>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f16_out16_d64(const float *Q, const float *K, const float *V, ushort *O, SdpaParams p) { sdpa_flash_cuda_impl<64, 32, true>(Q, K, V, O, p); }
extern "C" __global__ void sdpa_flash_f16_out16_d128(const float *Q, const float *K, const float *V, ushort *O, SdpaParams p) { sdpa_flash_cuda_impl<128, 16, true>(Q, K, V, O, p); }

// ============================================================================
// 7. Fused Head Post-Ops (1 warp per head)
// ============================================================================

struct QkPostParams {
    uint B, L, H, D;
    float rope_base;
    float eps;
    float log_k;
    uint flags; // bit0=use_rope, bit1=has_norm, bit2=clamp_eps, bit3=has_scale
};

extern "C" __global__ void split_kv_rope_rmsnorm(const float *kv_in, float *K_out, float *V_out, QkPostParams p) {
    const uint h = blockIdx.x;
    const uint bl = blockIdx.y;
    const uint lane = threadIdx.x;
    if (h >= p.H || bl >= p.B * p.L) return;

    const uint HD = p.H * p.D;
    const float *k_src = kv_in + (ulong)bl * (2u * HD) + (ulong)h * p.D;
    const float *v_src = k_src + HD;
    float *k_dst = K_out + (ulong)bl * HD + (ulong)h * p.D;
    float *v_dst = V_out + (ulong)bl * HD + (ulong)h * p.D;

    for (uint d = lane; d < p.D; d += 32u) v_dst[d] = v_src[d];

    const bool use_rope = (p.flags & 1u) != 0u;
    const bool has_norm = (p.flags & 2u) != 0u;
    const bool clamp_eps = (p.flags & 4u) != 0u;

    if (use_rope) {
        const uint half_d = p.D >> 1;
        const uint l = bl % p.L;
        float r0[4], r1[4];
        float vsum = 0.0f;
        uint cnt = 0;
        for (uint idx = lane; idx < half_d; idx += 32u) {
            const float inv_freq = powf(p.rope_base, -(float)(2u * idx) / (float)p.D);
            const float angle = (float)l * inv_freq;
            const float cs = cosf(angle);
            const float sn = sinf(angle);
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
            vsum = warp_sum(vsum);
            const float mean_sq = vsum / (float)p.D;
            inv_rms = rsqrtf(clamp_eps ? fmaxf(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint idx = lane; idx < half_d; idx += 32u) {
            k_dst[idx] = r0[cnt] * inv_rms;
            k_dst[half_d + idx] = r1[cnt] * inv_rms;
            cnt++;
        }
    } else {
        float regs[8];
        float vsum = 0.0f;
        uint cnt = 0;
        for (uint d = lane; d < p.D; d += 32u) {
            const float x = k_src[d];
            regs[cnt] = x;
            vsum += x * x;
            cnt++;
        }
        float inv_rms = 1.0f;
        if (has_norm) {
            vsum = warp_sum(vsum);
            const float mean_sq = vsum / (float)p.D;
            inv_rms = rsqrtf(clamp_eps ? fmaxf(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint d = lane; d < p.D; d += 32u) {
            k_dst[d] = regs[cnt] * inv_rms;
            cnt++;
        }
    }
}

extern "C" __global__ void q_rope_rmsnorm_scale(float *Q, const float *head_scale, QkPostParams p) {
    const uint h = blockIdx.x;
    const uint bl = blockIdx.y;
    const uint lane = threadIdx.x;
    if (h >= p.H || bl >= p.B * p.L) return;

    float *q_ptr = Q + ((ulong)bl * p.H + h) * p.D;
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
        for (uint idx = lane; idx < half_d; idx += 32u) {
            const float inv_freq = powf(p.rope_base, -(float)(2u * idx) / (float)p.D);
            const float angle = (float)l * inv_freq;
            const float cs = cosf(angle);
            const float sn = sinf(angle);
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
            vsum = warp_sum(vsum);
            const float mean_sq = vsum / (float)p.D;
            scale *= rsqrtf(clamp_eps ? fmaxf(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint idx = lane; idx < half_d; idx += 32u) {
            q_ptr[idx] = r0[cnt] * scale;
            q_ptr[half_d + idx] = r1[cnt] * scale;
            cnt++;
        }
    } else {
        float regs[8];
        float vsum = 0.0f;
        uint cnt = 0;
        for (uint d = lane; d < p.D; d += 32u) {
            const float x = q_ptr[d];
            regs[cnt] = x;
            vsum += x * x;
            cnt++;
        }
        float scale = hscale;
        if (has_norm) {
            vsum = warp_sum(vsum);
            const float mean_sq = vsum / (float)p.D;
            scale *= rsqrtf(clamp_eps ? fmaxf(mean_sq, p.eps) : (mean_sq + p.eps));
        }
        cnt = 0;
        for (uint d = lane; d < p.D; d += 32u) {
            q_ptr[d] = regs[cnt] * scale;
            cnt++;
        }
    }
}

// ============================================================================
// 8. Zero-Sync Layout, LogScale & Assembly Helpers
// ============================================================================

struct TransposeParams { uint R, C, E; };
extern "C" __global__ void transpose_rce(const float *src, float *dst, TransposeParams p) {
    const uint total = p.R * p.C * p.E;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint rc = i / p.E;
    const uint c = rc % p.C;
    const uint r = rc / p.C;
    dst[((ulong)c * p.R + r) * p.E + e] = src[i];
}

struct SliceHeadsParams { uint rows, in_stride, out_width; };
extern "C" __global__ void slice_kv_heads(const float *src, float *dst, SliceHeadsParams p) {
    const uint total = p.rows * p.out_width;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint col = i % p.out_width;
    const uint row = i / p.out_width;
    dst[i] = src[(ulong)row * p.in_stride + col];
}

extern "C" __global__ void copy_f32(const float *src, float *dst, ElemParams p) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) dst[i] = src[i];
}

struct BroadcastParams { uint B, M, D; };
extern "C" __global__ void broadcast_rows(const float *src, float *dst, BroadcastParams p) {
    const uint total = p.B * p.M * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = src[i % (p.M * p.D)];
}

struct Slice3dParams { uint B, L_src, L_dst, D; };
extern "C" __global__ void slice_3d_prefix(const float *src, float *dst, Slice3dParams p) {
    const uint total = p.B * p.L_dst * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % p.L_dst;
    const uint b = bl / p.L_dst;
    dst[i] = src[((ulong)b * p.L_src + l) * p.D + d];
}

extern "C" __global__ void slice_3d_prefix_f16(const ushort *src, ushort *dst, Slice3dParams p) {
    const uint total = p.B * p.L_dst * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % p.L_dst;
    const uint b = bl / p.L_dst;
    dst[i] = src[((ulong)b * p.L_src + l) * p.D + d];
}

struct Concat3dParams { uint B, La, Lb, D; };
extern "C" __global__ void concat_3d_tokens(const float *a, const float *b, float *dst, Concat3dParams p) {
    const uint Lab = p.La + p.Lb;
    const uint total = p.B * Lab * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % Lab;
    const uint bi = bl / Lab;
    if (l < p.La) dst[i] = a[((ulong)bi * p.La + l) * p.D + d];
    else dst[i] = b[((ulong)bi * p.Lb + (l - p.La)) * p.D + d];
}

extern "C" __global__ void concat_3d_tokens_f16(const ushort *a, const ushort *b, ushort *dst, Concat3dParams p) {
    const uint Lab = p.La + p.Lb;
    const uint total = p.B * Lab * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % Lab;
    const uint bi = bl / Lab;
    if (l < p.La) dst[i] = a[((ulong)bi * p.La + l) * p.D + d];
    else dst[i] = b[((ulong)bi * p.Lb + (l - p.La)) * p.D + d];
}

extern "C" __global__ void split_3d_tokens(const float *src, float *a, float *b, Concat3dParams p) {
    const uint Lab = p.La + p.Lb;
    const uint total = p.B * Lab * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint bl = i / p.D;
    const uint l = bl % Lab;
    const uint bi = bl / Lab;
    if (l < p.La) a[((ulong)bi * p.La + l) * p.D + d] = src[i];
    else b[((ulong)bi * p.Lb + (l - p.La)) * p.D + d] = src[i];
}

struct KumoColParams { uint R, C, K, n_train, D; };
extern "C" __global__ void extract_kumo_col(const float *buf, float *col, float *kv_tr, KumoColParams p) {
    const uint total = p.C * p.R * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint cr = i / p.D;
    const uint r = cr % p.R;
    const uint c = cr / p.R;
    const uint KC = p.K + p.C;
    const float v = buf[((ulong)r * KC + p.K + c) * p.D + d];
    col[i] = v;
    if (r < p.n_train) kv_tr[((ulong)c * p.n_train + r) * p.D + d] = v;
}

extern "C" __global__ void scatter_kumo_col(const float *col, float *buf, KumoColParams p) {
    const uint total = p.C * p.R * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint cr = i / p.D;
    const uint r = cr % p.R;
    const uint c = cr / p.R;
    const uint KC = p.K + p.C;
    buf[((ulong)r * KC + p.K + c) * p.D + d] = col[i];
}

struct LogScaleParams { uint BL, H, D; float log_k; uint has_gate; };
extern "C" __global__ void log_scale_apply(float *Q, const float *head_scale, const float *q_mod, LogScaleParams p) {
    const uint HD = p.H * p.D;
    const uint total = p.BL * HD;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint h = (i % HD) / p.D;
    float s = head_scale[h] * p.log_k;
    if (p.has_gate != 0u) s *= (1.0f + tanhf(q_mod[i]));
    Q[i] *= s;
}

struct CausiloEmbPostParams { uint R, C, W, n_train; };
extern "C" __global__ void causilo_emb_post(float *feat, const float *nan_mask, const float *missing_emb, const float *y_emb, CausiloEmbPostParams p) {
    const uint total = p.R * p.C * p.W;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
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
extern "C" __global__ void split_qkv(const float *qkv, float *q, float *k, float *v, SplitQkvParams p) {
    const uint total = p.M * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint r = i / p.D;
    const ulong base = (ulong)r * 3u * p.D;
    q[i] = qkv[base + d];
    k[i] = qkv[base + p.D + d];
    v[i] = qkv[base + 2u * p.D + d];
}

extern "C" __global__ void split_kv(const float *kv, float *k, float *v, SplitQkvParams p) {
    const uint total = p.M * p.D;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint d = i % p.D;
    const uint r = i / p.D;
    const ulong base = (ulong)r * 2u * p.D;
    k[i] = kv[base + d];
    v[i] = kv[base + p.D + d];
}

struct SwigluSplitParams { uint rows, d_ff; };
extern "C" __global__ void swiglu_split_mul_f32(const float *gv, float *out, SwigluSplitParams p) {
    const uint total = p.rows * p.d_ff;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint j = i % p.d_ff;
    const uint r = i / p.d_ff;
    const ulong base = (ulong)r * 2u * p.d_ff;
    const float g = gv[base + j];
    const float v = gv[base + p.d_ff + j];
    out[i] = (g / (1.0f + expf(-g))) * v;
}

extern "C" __global__ void swiglu_split_mul_f16(const ushort *gv, ushort *out, SwigluSplitParams p) {
    const uint total = p.rows * p.d_ff;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint j = i % p.d_ff;
    const uint r = i / p.d_ff;
    const ulong base = (ulong)r * 2u * p.d_ff;
    const float g = f16_to_f32(gv[base + j]);
    const float v = f16_to_f32(gv[base + p.d_ff + j]);
    out[i] = f32_to_f16_bits((g / (1.0f + expf(-g))) * v);
}

struct AddColYParams { uint G, T, n_train, E; };
extern "C" __global__ void add_col_y_emb(float *col_emb, const float *y_emb, AddColYParams p) {
    const uint total = p.G * p.n_train * p.E;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint gr = i / p.E;
    const uint r = gr % p.n_train;
    const uint g = gr / p.n_train;
    col_emb[((ulong)g * p.T + r) * p.E + e] += y_emb[(ulong)r * p.E + e];
}

struct ColToRowParams { uint G, T, n_cls, E; };
extern "C" __global__ void col_to_row_cls(const float *col_emb, const float *cls_tokens, float *row_in, ColToRowParams p) {
    const uint L_row = p.n_cls + p.G;
    const uint total = p.T * L_row * p.E;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint rc = i / p.E;
    const uint c = rc % L_row;
    const uint r = rc / L_row;
    if (c < p.n_cls) row_in[i] = cls_tokens[(ulong)c * p.E + e];
    else {
        const uint g = c - p.n_cls;
        row_in[i] = col_emb[((ulong)g * p.T + r) * p.E + e];
    }
}

struct TabPfnV26AssembleParams { uint T_think, Ri, G, E; };
extern "C" __global__ void assemble_tabpfn_v26(
    const float *thinking, const float *feat_emb, const float *col_pos, const float *y_emb, float *x_rce, TabPfnV26AssembleParams p
) {
    const uint C_tot = p.G + 1u;
    const uint R = p.T_think + p.Ri;
    const uint total = R * C_tot * p.E;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint rc = i / p.E;
    const uint c = rc % C_tot;
    const uint r = rc / C_tot;
    if (r < p.T_think) {
        x_rce[i] = thinking[(ulong)r * p.E + e];
    } else {
        const uint ri = r - p.T_think;
        if (c < p.G) x_rce[i] = feat_emb[((ulong)ri * p.G + c) * p.E + e] + col_pos[(ulong)c * p.E + e];
        else x_rce[i] = y_emb[(ulong)ri * p.E + e];
    }
}

struct ExtractColParams { uint r_off, n_rows, C_tot, col_idx, E; };
extern "C" __global__ void extract_col_slice(const float *src, float *dst, ExtractColParams p) {
    const uint total = p.n_rows * p.E;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint e = i % p.E;
    const uint r = i / p.E;
    dst[i] = src[((ulong)(p.r_off + r) * p.C_tot + p.col_idx) * p.E + e];
}
