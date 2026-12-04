// src/ergo/ergo_kernels.cu - CUDA kernels for Strata-Ergo (Volta sm_70 + Ampere sm_86).
#include "ergo_kernels.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ergo::k {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256

__device__ __forceinline__ uint16_t f2bf16(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float kv_dec(uint16_t bits, bool kv_bf16) {
    return kv_bf16 ? __uint_as_float((uint32_t) bits << 16) : __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t kv_enc(float val, bool kv_bf16) {
    if (kv_bf16) return f2bf16(val);
    const float cl = fminf(fmaxf(val, -65504.0f), 65504.0f);
    return __half_as_ushort(__float2half_rn(cl));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s[8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) s[w] = v;
    __syncthreads();
    if (w == 0) {
        v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s[0] = v;
    }
    __syncthreads();
    return s[0];
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_max_256(float v) {
    __shared__ float s[8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) s[w] = v;
    __syncthreads();
    if (w == 0) {
        v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) s[0] = v;
    }
    __syncthreads();
    return s[0];
}

__global__ void __launch_bounds__(256) rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                       int dim, float eps, float* __restrict__ y,
                                                       uint16_t* __restrict__ y16) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t) r * dim;
    float* yr = y ? (y + (size_t) r * dim) : nullptr;
    uint16_t* y16r = y16 ? (y16 + (size_t) r * dim) : nullptr;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum_256(ss);
    const float sc = rsqrtf(ss / (float) dim + eps);
    for (int d = tid; d < dim; d += 256) {
        const float o = xr[d] * sc * w[d];
        if (yr) yr[d] = o;
        if (y16r) y16r[d] = __half_as_ushort(__float2half_rn(fminf(fmaxf(o, -65504.0f), 65504.0f)));
    }
}

__global__ void __launch_bounds__(256) rms_norm_inplace_kernel(float* __restrict__ x, const float* __restrict__ w,
                                                               int dim, float eps) {
    const int r = blockIdx.x, tid = threadIdx.x;
    float* xr = x + (size_t) r * dim;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum_256(ss);
    const float sc = rsqrtf(ss / (float) dim + eps);
    for (int d = tid; d < dim; d += 256) {
        xr[d] = xr[d] * sc * w[d];
    }
}

__global__ void __launch_bounds__(256) post_norm_resid_kernel(float* __restrict__ h, const float* __restrict__ b1,
                                                              const float* __restrict__ b2,
                                                              const float* __restrict__ pw,
                                                              const float* __restrict__ rscale, int dim, float eps) {
    const int r = blockIdx.x, tid = threadIdx.x;
    float* hr = h + (size_t) r * dim;
    const float* b1r = b1 + (size_t) r * dim;
    const float* b2r = b2 ? (b2 + (size_t) r * dim) : nullptr;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = b2r ? (b1r[d] + b2r[d]) : b1r[d];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum_256(ss);
    const float sc = rsqrtf(ss / (float) dim + eps);
    for (int d = tid; d < dim; d += 256) {
        const float v = b2r ? (b1r[d] + b2r[d]) : b1r[d];
        hr[d] = fmaf(v * sc, pw[d], hr[d] * rscale[d]);
    }
}

__global__ void __launch_bounds__(256) relu2_kernel(const float* __restrict__ x, size_t n, float* __restrict__ y,
                                                    uint16_t* __restrict__ y16) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float m = fmaxf(x[i], 0.0f);
    const float o = m * m;
    if (y) y[i] = o;
    if (y16) y16[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(o, -65504.0f), 65504.0f)));
}

__global__ void __launch_bounds__(256) silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                       size_t n, float* __restrict__ out,
                                                       uint16_t* __restrict__ out16) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float o = (gv / (1.0f + expf(-gv))) * u[i];
    if (out) out[i] = o;
    if (out16) out16[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(o, -65504.0f), 65504.0f)));
}

__global__ void __launch_bounds__(256) f32_to_f16_kernel(const float* __restrict__ x, size_t n,
                                                         uint16_t* __restrict__ y) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(x[i], -65504.0f), 65504.0f)));
}

// Per-row dynamic FP16 quantization (`amax -> 2048.0f`) so squared-ReLU (`relu2`) prefill activations > 65504 never clip!
__global__ void __launch_bounds__(256) f32_to_f16_rowscale_kernel(const float* __restrict__ x, int K,
                                                                  uint16_t* __restrict__ y,
                                                                  float* __restrict__ row_scale) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t) r * K;
    uint16_t* yr = y + (size_t) r * K;
    float am = 0.0f;
    for (int d = tid; d < K; d += 256) {
        am = fmaxf(am, fabsf(xr[d]));
    }
    am = block_max_256(am);
    const float sc = (am > 1e-30f) ? (am * (1.0f / 2048.0f)) : 1.0f;
    const float inv_sc = (am > 1e-30f) ? (2048.0f / am) : 0.0f;
    if (tid == 0) row_scale[r] = sc;
    for (int d = tid; d < K; d += 256) {
        const float sv = fminf(fmaxf(xr[d] * inv_sc, -65504.0f), 65504.0f);
        yr[d] = __half_as_ushort(__float2half_rn(sv));
    }
}

__global__ void __launch_bounds__(256) scale_rows_f32_kernel(float* __restrict__ y,
                                                             const float* __restrict__ row_scale, int N) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c < N) y[(size_t) r * N + c] *= row_scale[r];
}

__global__ void __launch_bounds__(256) f32_to_bf16_kernel(const float* __restrict__ x, size_t n,
                                                          uint16_t* __restrict__ y) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = f2bf16(x[i]);
}

__global__ void __launch_bounds__(256) bf16_to_f16_kernel(const uint16_t* __restrict__ bf16, size_t n,
                                                          uint16_t* __restrict__ f16) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float v = __uint_as_float((uint32_t) bf16[i] << 16);
        f16[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f)));
    }
}

// Quantize BF16 [N, K] to ggml Q8_0 (34 bytes per 32 values: FP16 d + 32 int8)
__global__ void __launch_bounds__(256) bf16_to_q8_0_kernel(const uint16_t* __restrict__ bf16, int N, int K,
                                                           uint8_t* __restrict__ out) {
    const int b_idx = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_blocks = N * (K / 32);
    if (b_idx >= total_blocks) return;
    const size_t elem = (size_t) b_idx * 32 + lane;
    const float v = __uint_as_float((uint32_t) bf16[elem] << 16);
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am / 127.0f;
    const half dh = __float2half_rn(fminf(d, 65504.0f));
    const float d_dec = __half2float(dh);
    const int qi = (d_dec > 0.0f) ? max(-127, min(127, __float2int_rn(v / d_dec))) : 0;
    uint8_t* dst = out + (size_t) b_idx * 34;
    if (lane == 0) {
        const uint16_t dbits = __half_as_ushort(dh);
        dst[0] = (uint8_t) (dbits & 0xffu);
        dst[1] = (uint8_t) (dbits >> 8);
    }
    dst[2 + lane] = (uint8_t) (int8_t) qi;
}

// L2-refined BF16/FP16 [N, K] -> ggml Q4_K (144 bytes per 256 values, 16-byte aligned for mm3::gv Raw<kQ4_K>)
template <bool IsBf16>
__global__ void __launch_bounds__(256) to_q4_k_kernel(const uint16_t* __restrict__ src, size_t n_sb,
                                                      uint8_t* __restrict__ out) {
    const size_t sb = (size_t) blockIdx.x;
    if (sb >= n_sb) return;
    const int tid = threadIdx.x;
    const int ib = tid >> 5;
    const int lane = tid & 31;

    const float v = kv_dec(src[sb * 256 + (size_t) tid], IsBf16);
    float w_min = v, w_max = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        w_min = fminf(w_min, __shfl_xor_sync(0xffffffffu, w_min, o));
        w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, o));
    }

    float min_pos = fmaxf(0.0f, -w_min);
    float sc_f = fmaxf(0.0f, (w_max + min_pos) * (1.0f / 15.0f));

    if (sc_f > 1e-20f) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const float qf = fminf(15.0f, fmaxf(0.0f, rintf((v + min_pos) / sc_f)));
            float sv = v, sq = qf, sqq = qf * qf, svq = v * qf;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sv += __shfl_xor_sync(0xffffffffu, sv, o);
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sqq += __shfl_xor_sync(0xffffffffu, sqq, o);
                svq += __shfl_xor_sync(0xffffffffu, svq, o);
            }
            const float den = 32.0f * sqq - sq * sq;
            if (den > 1e-6f) {
                const float sc_new = (32.0f * svq - sq * sv) / den;
                const float m_new = (sc_new * sq - sv) * (1.0f / 32.0f);
                if (sc_new > 1e-20f) {
                    if (m_new >= 0.0f) {
                        sc_f = sc_new;
                        min_pos = m_new;
                    } else if (sqq > 1e-6f) {
                        min_pos = 0.0f;
                        sc_f = fmaxf(1e-20f, svq / sqq);
                    }
                }
            }
        }
    }

    __shared__ float s_sc[8], s_min[8];
    __shared__ uint8_t s_sci[8], s_mi[8], s_q[8][32];
    if (lane == 0) {
        s_sc[ib] = sc_f;
        s_min[ib] = min_pos;
    }
    __syncthreads();

    float max_sc = 0.0f, max_min = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        max_sc = fmaxf(max_sc, s_sc[j]);
        max_min = fmaxf(max_min, s_min[j]);
    }
    const half dh = __float2half_rn(fminf(max_sc * (1.0f / 63.0f), 65504.0f));
    const half dmh = __float2half_rn(fminf(max_min * (1.0f / 63.0f), 65504.0f));
    const float d_dec = __half2float(dh);
    const float dm_dec = __half2float(dmh);

    const int sci = (d_dec > 0.0f) ? min(63, max(0, __float2int_rn(s_sc[ib] / d_dec))) : 0;
    const int mi = (dm_dec > 0.0f) ? min(63, max(0, __float2int_rn(s_min[ib] / dm_dec))) : 0;
    const float eff_d = d_dec * (float) sci;
    const float eff_m = dm_dec * (float) mi;
    const int qi = (eff_d > 0.0f) ? min(15, max(0, __float2int_rn((v + eff_m) / eff_d))) : 0;

    s_q[ib][lane] = (uint8_t) qi;
    if (lane == 0) {
        s_sci[ib] = (uint8_t) sci;
        s_mi[ib] = (uint8_t) mi;
    }
    __syncthreads();

    uint8_t* dst = out + sb * 144;
    if (tid == 0) {
        const uint16_t db = __half_as_ushort(dh);
        const uint16_t dmb = __half_as_ushort(dmh);
        dst[0] = (uint8_t) (db & 0xffu);
        dst[1] = (uint8_t) (db >> 8);
        dst[2] = (uint8_t) (dmb & 0xffu);
        dst[3] = (uint8_t) (dmb >> 8);
    }
    if (tid < 4) {
        dst[4 + tid] = (uint8_t) ((s_sci[tid] & 63u) | ((s_sci[tid + 4] >> 4) << 6));
        dst[8 + tid] = (uint8_t) ((s_mi[tid] & 63u) | ((s_mi[tid + 4] >> 4) << 6));
        dst[12 + tid] = (uint8_t) ((s_sci[tid + 4] & 0xFu) | ((s_mi[tid + 4] & 0xFu) << 4));
    }
    if (tid < 128) {
        const int p = tid >> 5;
        const int l = tid & 31;
        dst[16 + tid] = (uint8_t) (s_q[2 * p][l] | (s_q[2 * p + 1][l] << 4));
    }
}

// Exact match to mm3_gguf.cu's q8s_kernel (per-32 int8 + scale + packed 16-value sums)
__global__ void __launch_bounds__(kThreads) q8s_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                       int8_t* __restrict__ q, float* __restrict__ d,
                                                       int* __restrict__ sums) {
    const int r = blockIdx.y, b = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b * 32 >= k) return;
    const float v = x[(size_t) r * ldx + (size_t) b * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    const int qi = am > 0.0f ? __float2int_rn(v / sc) : 0;
    q[(size_t) r * k + (size_t) b * 32 + lane] = (int8_t) qi;
    if (lane == 0) d[(size_t) r * (k / 32) + b] = sc;
    if (sums) {
        int sm = qi;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        const int hi = __shfl_sync(0xffffffffu, sm, 16);
        if (lane == 0) sums[(size_t) r * (k / 32) + b] = (sm & 0xffff) | (hi << 16);
    }
}

__device__ __forceinline__ int q8k_nearest(float fval) {
    const float val = __fadd_rn(fval, 12582912.0f);
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

// Exact match to mm3_gguf.cu's q8k_kernel
__global__ void __launch_bounds__(256) q8k_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                  int8_t* __restrict__ q, float* __restrict__ d) {
    __shared__ float s_am[8];
    __shared__ int s_at[8];
    const int r = blockIdx.y, j = (int) threadIdx.x, lane = j & 31, w = j >> 5;
    const size_t at = (size_t) blockIdx.x * 256 + (size_t) j;
    const float v = x[(size_t) r * ldx + at];
    float am = fabsf(v);
    int ix = j;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, am, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (oa > am || (oa == am && oi < ix)) am = oa, ix = oi;
    }
    if (lane == 0) s_am[w] = am, s_at[w] = ix;
    __syncthreads();
    if (j == 0) {
        for (int i = 1; i < 8; ++i) {
            if (s_am[i] > s_am[0] || (s_am[i] == s_am[0] && s_at[i] < s_at[0])) {
                s_am[0] = s_am[i];
                s_at[0] = s_at[i];
            }
        }
    }
    __syncthreads();
    const float amax = s_am[0];
    int8_t qv = 0;
    float dv = 0.0f;
    if (amax > 0.0f) {
        const float mx = x[(size_t) r * ldx + (size_t) blockIdx.x * 256 + (size_t) s_at[0]];
        const float iscale = __fdiv_rn(-127.0f, mx);
        qv = (int8_t) min(127, q8k_nearest(__fmul_rn(iscale, v)));
        dv = __fdiv_rn(1.0f, iscale);
    }
    q[(size_t) r * k + at] = qv;
    if (lane == 0) d[(size_t) r * (k / 32) + at / 32] = dv;
}

// Per-head Q/K RMSNorm + RoPE (None / Adjacent / NeoX) + FP16 or BF16 ring KV cache write
// Grid: (T, Hq + 2*Hkv), Block: 128 threads (hd == 128)
__global__ void __launch_bounds__(128) qk_norm_rope_kernel(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ qnw, const float* __restrict__ knw, const int* __restrict__ pos,
    int Hq, int Hkv, int rope_mode, const float* __restrict__ inv_freq, float eps,
    uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int ring, bool kv_bf16) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];

    const int t = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int d = threadIdx.x;  // 0..127
    const int slot = pos[t] % ring;

    if (head_idx >= Hq + Hkv) {
        const int hk = head_idx - (Hq + Hkv);
        const float val = v[((size_t) t * Hkv + hk) * 128 + d];
        vc[((size_t) slot * Hkv + hk) * 128 + d] = kv_enc(val, kv_bf16);
        return;
    }

    const bool is_q = (head_idx < Hq);
    if (is_q && !q) return;

    const int h = is_q ? head_idx : (head_idx - Hq);
    const float* src = is_q ? (q + ((size_t) t * Hq + h) * 128) : (k + ((size_t) t * Hkv + h) * 128);
    const float* nw = is_q ? qnw : knw;

    const float xv = src[d];
    float ss = xv * xv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) s_red[d >> 5] = ss;
    __syncthreads();
    if (d < 4) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    const float normed = xv * s_red[0] * nw[d];
    s_buf[d] = normed;
    __syncthreads();

    float out_v = normed;
    if (rope_mode == kRopeAdjacent) {
        const int pair = d >> 1;
        const float ang = (float) pos[t] * inv_freq[pair];
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float x0 = s_buf[2 * pair];
        const float x1 = s_buf[2 * pair + 1];
        out_v = ((d & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    } else if (rope_mode == kRopeNeox) {
        const int pair = d & 63;
        const float ang = (float) pos[t] * inv_freq[pair];
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float x0 = s_buf[pair];
        const float x1 = s_buf[pair + 64];
        out_v = (d < 64) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }

    if (is_q) {
        q[((size_t) t * Hq + h) * 128 + d] = out_v;
    } else {
        kc[((size_t) slot * Hkv + h) * 128 + d] = kv_enc(out_v, kv_bf16);
    }
}

// Fast GQA Attention (G = Hq / Hkv = 8, hd = 128).
constexpr int kAttnTile = 32;
constexpr int kAttnPartStride = 132;  // 16-byte aligned

__global__ void __launch_bounds__(256) gqa_split_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    int ring, const int* __restrict__ pos, const int* __restrict__ lo_arr, int hi_noncausal,
    int win, bool causal, int Hq, int Hkv, int splits, float scale,
    float* __restrict__ out, float* __restrict__ part, bool kv_bf16) {
    __shared__ uint2 s_k[kAttnTile][33];
    __shared__ uint2 s_v[kAttnTile][33];

    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + w;

    int lo = 0, hi = 0;
    if (causal) {
        hi = pos[t];
        lo = (win > 0) ? max(0, hi - win + 1) : 0;
    } else {
        lo = lo_arr[t];
        hi = hi_noncausal;
    }

    const int total_keys = max(0, hi - lo + 1);
    const int per_split = ((total_keys + splits - 1) / splits + kAttnTile - 1) & ~(kAttnTile - 1);
    const int k_start = lo + sp * per_split;
    const int k_end = min(hi + 1, k_start + per_split);

    const float4 qv = *(const float4*) (q + ((size_t) t * Hq + hq) * 128 + lane * 4);
    const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int k0 = k_start; k0 < k_end; k0 += kAttnTile) {
        const int n_tile = min(kAttnTile, k_end - k0);
#pragma unroll
        for (int idx = tid; idx < kAttnTile * 32; idx += 256) {
            const int j = idx >> 5, c = idx & 31;
            if (j < n_tile) {
                const int slot = (k0 + j) % ring;
                const size_t base = ((size_t) slot * Hkv + hkv) * 128 + c * 4;
                s_k[j][c] = *(const uint2*) (kc + base);
                s_v[j][c] = *(const uint2*) (vc + base);
            }
        }
        __syncthreads();

        for (int j = 0; j < n_tile; ++j) {
            const uint2 kw = s_k[j][lane];
            const float k_0 = kv_dec((uint16_t) (kw.x & 0xffffu), kv_bf16);
            const float k_1 = kv_dec((uint16_t) (kw.x >> 16), kv_bf16);
            const float k_2 = kv_dec((uint16_t) (kw.y & 0xffffu), kv_bf16);
            const float k_3 = kv_dec((uint16_t) (kw.y >> 16), kv_bf16);

            float dot = q0 * k_0 + q1 * k_1 + q2 * k_2 + q3 * k_3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

            const float m_new = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            const float beta = expf(dot - m_new);
            l = l * alpha + beta;
            m = m_new;

            const uint2 vw = s_v[j][lane];
            const float v_0 = kv_dec((uint16_t) (vw.x & 0xffffu), kv_bf16);
            const float v_1 = kv_dec((uint16_t) (vw.x >> 16), kv_bf16);
            const float v_2 = kv_dec((uint16_t) (vw.y & 0xffffu), kv_bf16);
            const float v_3 = kv_dec((uint16_t) (vw.y >> 16), kv_bf16);

            o0 = o0 * alpha + beta * v_0;
            o1 = o1 * alpha + beta * v_1;
            o2 = o2 * alpha + beta * v_2;
            o3 = o3 * alpha + beta * v_3;
        }
        __syncthreads();
    }

    if (splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        *(float4*) (out + ((size_t) t * Hq + hq) * 128 + lane * 4) =
            make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    } else {
        float* dst = part + ((((size_t) t * Hkv + hkv) * splits + sp) * 8 + w) * kAttnPartStride;
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
            dst[2] = 0.0f;
            dst[3] = 0.0f;
        }
        *(float4*) (dst + 4 + lane * 4) = make_float4(o0, o1, o2, o3);
    }
}

__global__ void __launch_bounds__(128) gqa_reduce_kernel(const float* __restrict__ part, int Hq, int Hkv, int splits,
                                                         float* __restrict__ out) {
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    const int hkv = hq >> 3;
    const int w = hq & 7;
    const int d = threadIdx.x;

    float m = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        const float* p = part + ((((size_t) t * Hkv + hkv) * splits + sp) * 8 + w) * kAttnPartStride;
        m = fmaxf(m, p[0]);
    }
    if (m == -INFINITY) {
        out[((size_t) t * Hq + hq) * 128 + d] = 0.0f;
        return;
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float* p = part + ((((size_t) t * Hkv + hkv) * splits + sp) * 8 + w) * kAttnPartStride;
        const float ps_m = p[0], ps_l = p[1];
        if (ps_l <= 0.0f || ps_m == -INFINITY) continue;
        const float w_sp = expf(ps_m - m);
        l_sum += ps_l * w_sp;
        o_sum += p[4 + d] * w_sp;
    }
    out[((size_t) t * Hq + hq) * 128 + d] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}

__global__ void __launch_bounds__(256) exp_post_norm_kernel(float* __restrict__ part, const int* __restrict__ ent_exp,
                                                            const float* __restrict__ ent_w,
                                                            const float* __restrict__ post_exp_norm, int dim,
                                                            float eps) {
    const int idx = blockIdx.x, tid = threadIdx.x;
    float* pr = part + (size_t) idx * dim;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = pr[d];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum_256(ss);
    const float sc = rsqrtf(ss / (float) dim + eps) * ent_w[idx];
    const float* nw = post_exp_norm + (size_t) ent_exp[idx] * dim;
    for (int d = tid; d < dim; d += 256) {
        pr[d] = pr[d] * sc * nw[d];
    }
}

__global__ void __launch_bounds__(256) exp_accum_overwrite_kernel(const float* __restrict__ part,
                                                                  const int* __restrict__ ent_tok, int n_ent, int dim,
                                                                  float* __restrict__ moe_out) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= dim) return;
    float acc = 0.0f;
    for (int i = 0; i < n_ent; ++i) {
        if (ent_tok[i] == t) acc += part[(size_t) i * dim + d];
    }
    moe_out[(size_t) t * dim + d] = acc;
}

__global__ void __launch_bounds__(256) exp_post_norm_indexed_kernel(float* __restrict__ part,
                                                                    const int* __restrict__ active_slots,
                                                                    const int* __restrict__ ent_exp,
                                                                    const float* __restrict__ ent_w,
                                                                    const float* __restrict__ post_exp_norm, int dim,
                                                                    float eps) {
    const int idx = active_slots[blockIdx.x];
    const int tid = threadIdx.x;
    float* pr = part + (size_t) idx * dim;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = pr[d];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum_256(ss);
    const float sc = rsqrtf(ss / (float) dim + eps) * ent_w[idx];
    const float* nw = post_exp_norm + (size_t) ent_exp[idx] * dim;
    for (int d = tid; d < dim; d += 256) {
        pr[d] = pr[d] * sc * nw[d];
    }
}

__global__ void __launch_bounds__(256) exp_accum_indexed_kernel(const float* __restrict__ part,
                                                                const int* __restrict__ active_slots,
                                                                const int* __restrict__ ent_tok, int n_active, int dim,
                                                                float* __restrict__ moe_out) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= dim) return;
    float acc = 0.0f;
    for (int i = 0; i < n_active; ++i) {
        const int slot = active_slots[i];
        if (ent_tok[slot] == t) acc += part[(size_t) slot * dim + d];
    }
    moe_out[(size_t) t * dim + d] = acc;
}

__global__ void __launch_bounds__(256) add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                                          size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Vectorized BAR1 P2P FP16 add: reads 4x FP16 (8 bytes) per thread over PCIe BAR1 and adds into local FP32 dst
__global__ void __launch_bounds__(256) add_f16_vec4_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src_f16,
                                                           size_t n_vec4) {
    const size_t idx = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (idx >= n_vec4) return;
    const uint2 pk = ((const uint2*) src_f16)[idx];
    float4 dv = ((const float4*) dst)[idx];
    dv.x += __half2float(__ushort_as_half((uint16_t) (pk.x & 0xffffu)));
    dv.y += __half2float(__ushort_as_half((uint16_t) (pk.x >> 16)));
    dv.z += __half2float(__ushort_as_half((uint16_t) (pk.y & 0xffffu)));
    dv.w += __half2float(__ushort_as_half((uint16_t) (pk.y >> 16)));
    ((float4*) dst)[idx] = dv;
}

__global__ void __launch_bounds__(256) add_f16_scalar_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src_f16,
                                                             size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += __half2float(__ushort_as_half(src_f16[i]));
}

__global__ void __launch_bounds__(64) fill_pos_iota_kernel(int* __restrict__ pos, int n, int pos0) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    if (i < n) pos[i] = pos0 + i;
}

__global__ void __launch_bounds__(256) dspark_init_block_kernel(const uint16_t* __restrict__ anc_bf16,
                                                                const float* __restrict__ mask_f32, int dim, int B,
                                                                int pos0, int window, float* __restrict__ h,
                                                                int* __restrict__ pos, int* __restrict__ lo) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < dim) {
        h[d] = __uint_as_float((uint32_t) anc_bf16[d] << 16);
        const float mv = mask_f32[d];
        for (int b = 1; b < B; ++b) h[(size_t) b * dim + d] = mv;
    }
    if (blockIdx.x == 0 && threadIdx.x < (unsigned) B) {
        const int b = (int) threadIdx.x;
        const int p = pos0 + b;
        pos[b] = p;
        lo[b] = max(0, p - window + 1);
    }
}

}  // namespace

void rope_inv_freq(float theta, int hd, float* out_host) {
    for (int i = 0; i < hd / 2; ++i) {
        out_host[i] = std::pow(theta, -2.0f * (float) i / (float) hd);
    }
}

void rms_norm(const float* x, const float* w, int rows, int dim, float eps, float* y, uint16_t* y16, cudaStream_t s) {
    if (rows > 0) rms_norm_kernel<<<(unsigned) rows, 256, 0, s>>>(x, w, dim, eps, y, y16);
}

void rms_norm_inplace(float* x, const float* w, int rows, int dim, float eps, cudaStream_t s) {
    if (rows > 0) rms_norm_inplace_kernel<<<(unsigned) rows, 256, 0, s>>>(x, w, dim, eps);
}

void post_norm_resid_scale(float* h, const float* branch, const float* add_branch, const float* post_norm_w,
                           const float* resid_scale, int rows, int dim, float eps, cudaStream_t s) {
    if (rows > 0) post_norm_resid_kernel<<<(unsigned) rows, 256, 0, s>>>(h, branch, add_branch, post_norm_w,
                                                                         resid_scale, dim, eps);
}

void relu2(const float* x, size_t n, float* y, uint16_t* y16, cudaStream_t s) {
    if (n > 0) relu2_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n, y, y16);
}

void silu_mul(const float* gate, const float* up, size_t n, float* out, uint16_t* out16, cudaStream_t s) {
    if (n > 0) silu_mul_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(gate, up, n, out, out16);
}

void f32_to_f16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (n > 0) f32_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n, y);
}

void f32_to_f16_rowscale(const float* x, int rows, int K, uint16_t* y, float* row_scale, cudaStream_t s) {
    if (rows > 0 && K > 0) f32_to_f16_rowscale_kernel<<<(unsigned) rows, 256, 0, s>>>(x, K, y, row_scale);
}

void scale_rows_f32(float* y, const float* row_scale, int rows, int N, cudaStream_t s) {
    if (rows > 0 && N > 0) {
        scale_rows_f32_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) rows), 256, 0, s>>>(y, row_scale, N);
    }
}

void f32_to_bf16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (n > 0) f32_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n, y);
}

void bf16_to_f16(const uint16_t* bf16, size_t n, uint16_t* f16, cudaStream_t s) {
    if (n > 0) bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(bf16, n, f16);
}

void bf16_to_q8_0(const uint16_t* bf16, int N, int K, uint8_t* q8_out, cudaStream_t s) {
    const int total_blocks = N * (K / 32);
    if (total_blocks > 0) bf16_to_q8_0_kernel<<<(unsigned) ((total_blocks + kWarps - 1) / kWarps), 256, 0, s>>>(bf16, N, K, q8_out);
}

void bf16_to_q4_k(const uint16_t* bf16, int N, int K, uint8_t* q4k_out, cudaStream_t s) {
    const size_t n_sb = (size_t) N * (size_t) (K / 256);
    if (n_sb > 0) to_q4_k_kernel<true><<<(unsigned) n_sb, 256, 0, s>>>(bf16, n_sb, q4k_out);
}

void f16_to_q4_k(const uint16_t* f16, int N, int K, uint8_t* q4k_out, cudaStream_t s) {
    const size_t n_sb = (size_t) N * (size_t) (K / 256);
    if (n_sb > 0) to_q4_k_kernel<false><<<(unsigned) n_sb, 256, 0, s>>>(f16, n_sb, q4k_out);
}

void quant_q8_sums(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, int* sums, cudaStream_t s) {
    if (rows > 0 && k > 0) {
        q8s_kernel<<<dim3((unsigned) ((k / 32 + kWarps - 1) / kWarps), (unsigned) rows), kThreads, 0, s>>>(
            x, ldx, k, q, d, sums);
    }
}

void quant_q8k(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    if (rows > 0 && k > 0) {
        if (k % 256 == 0) {
            q8k_kernel<<<dim3((unsigned) (k / 256), (unsigned) rows), 256, 0, s>>>(x, ldx, k, q, d);
        } else {
            q8s_kernel<<<dim3((unsigned) ((k / 32 + kWarps - 1) / kWarps), (unsigned) rows), kThreads, 0, s>>>(
                x, ldx, k, q, d, nullptr);
        }
    }
}

void qk_norm_rope(float* q, const float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
                  const int* pos, int T, int Hq, int Hkv, int hd, int rope_mode, const float* inv_freq, float eps,
                  uint16_t* k_cache, uint16_t* v_cache, int ring, cudaStream_t s, bool kv_bf16) {
    (void) hd;
    if (T > 0) {
        qk_norm_rope_kernel<<<dim3((unsigned) T, (unsigned) (Hq + 2 * Hkv)), 128, 0, s>>>(
            q, k, v, q_norm_w, k_norm_w, pos, Hq, Hkv, rope_mode, inv_freq, eps, k_cache, v_cache, ring, kv_bf16);
    }
}

size_t attn_scratch_floats(int max_T, int max_Hkv, int max_splits, int hd) {
    return (size_t) max_T * (size_t) max_Hkv * (size_t) max_splits * 8 * (size_t) (hd + 4);
}

void gqa_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int ring, const int* pos,
              const int* lo_arr, int hi_noncausal, int win, bool causal, int T, int Hq, int Hkv, float scale,
              float* out, float* split_scratch, cudaStream_t s, bool kv_bf16, int eff_keys_hint) {
    if (T <= 0) return;
    int splits = 1;
    if (T <= 16 && split_scratch != nullptr) {
        if (eff_keys_hint > 0) {
            if (eff_keys_hint <= 128) splits = 1;
            else if (eff_keys_hint <= 512) splits = 4;
            else if (eff_keys_hint <= 2048) splits = 8;
            else splits = 16;
        } else {
            splits = (win > 0 && win <= 512) ? 4 : 16;
        }
    }
    gqa_split_kernel<<<dim3((unsigned) T, (unsigned) Hkv, (unsigned) splits), 256, 0, s>>>(
        q, k_cache, v_cache, ring, pos, lo_arr, hi_noncausal, win, causal, Hq, Hkv, splits, scale, out, split_scratch, kv_bf16);
    if (splits > 1) {
        gqa_reduce_kernel<<<dim3((unsigned) T, (unsigned) Hq), 128, 0, s>>>(split_scratch, Hq, Hkv, splits, out);
    }
}

void expert_post_norm_accum(float* part, const int* ent_exp, const int* ent_tok, const float* ent_w, int n_ent,
                            const float* post_exp_norm, int T, int dim, float eps, float* moe_out, cudaStream_t s) {
    if (n_ent <= 0 || T <= 0) return;
    exp_post_norm_kernel<<<(unsigned) n_ent, 256, 0, s>>>(part, ent_exp, ent_w, post_exp_norm, dim, eps);
    exp_accum_overwrite_kernel<<<dim3((unsigned) ((dim + 255) / 256), (unsigned) T), 256, 0, s>>>(part, ent_tok, n_ent,
                                                                                                  dim, moe_out);
}

void expert_post_norm_accum_indexed(float* part, const int* active_slots, const int* ent_exp, const int* ent_tok,
                                    const float* ent_w, int n_active, const float* post_exp_norm, int T, int dim,
                                    float eps, float* moe_out, cudaStream_t s) {
    if (n_active <= 0 || T <= 0) return;
    exp_post_norm_indexed_kernel<<<(unsigned) n_active, 256, 0, s>>>(part, active_slots, ent_exp, ent_w, post_exp_norm,
                                                                     dim, eps);
    exp_accum_indexed_kernel<<<dim3((unsigned) ((dim + 255) / 256), (unsigned) T), 256, 0, s>>>(
        part, active_slots, ent_tok, n_active, dim, moe_out);
}

void add_inplace(float* dst, const float* src, size_t n, cudaStream_t s) {
    if (n > 0) add_inplace_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(dst, src, n);
}

void add_f16_inplace(float* dst, const uint16_t* src_f16, size_t n, cudaStream_t s) {
    if (n == 0) return;
    if ((n & 3ULL) == 0 && (((uintptr_t) dst | (uintptr_t) src_f16) & 15ULL) == 0) {
        const size_t nv = n >> 2;
        add_f16_vec4_kernel<<<(unsigned) ((nv + 255) / 256), 256, 0, s>>>(dst, src_f16, nv);
    } else {
        add_f16_scalar_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(dst, src_f16, n);
    }
}

void zero_f32(float* dst, size_t n, cudaStream_t s) {
    if (n > 0) cudaMemsetAsync(dst, 0, n * sizeof(float), s);
}

void fill_pos_iota(int* pos, int n, int pos0, cudaStream_t s) {
    if (n > 0) fill_pos_iota_kernel<<<(unsigned) ((n + 63) / 64), 64, 0, s>>>(pos, n, pos0);
}

void dspark_init_block(const uint16_t* anchor_bf16, const float* mask_f32, int dim, int B, int pos0, int window,
                       float* h_out, int* pos_out, int* lo_out, cudaStream_t s) {
    dspark_init_block_kernel<<<(unsigned) ((dim + 255) / 256), 256, 0, s>>>(
        anchor_bf16, mask_f32, dim, B, pos0, window, h_out, pos_out, lo_out);
}

}  // namespace ergo::k
