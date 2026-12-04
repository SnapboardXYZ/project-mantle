// src/ergo/ergo_dspark.cu - Amazon-FMR/Ergo-dspark (3.24B Qwen3 Block-8 Speculative Draft) on CUDA (v3.9 Q4_K Turbo).
#include "ergo_dspark.hpp"

#include "../ds4/ds4_iq.cuh"
#include "../mm3/mm3_gv.cuh"
#include "ergo_kernels.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ergo {

namespace iq = strata::ds4::gguf::iq;

namespace {

#define ERGO_CK(call)                                                                          \
    do {                                                                                       \
        const cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                               \
            err = std::string("dspark cuda: ") + cudaGetErrorString(_e);                       \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

#define ERGO_CB(call)                                                                          \
    do {                                                                                       \
        const cublasStatus_t _s = (call);                                                      \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                     \
            err = "dspark cublas error " + std::to_string((int) _s);                           \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

static void dbg_chk(const char* tag, const float* d_ptr, size_t n, cudaStream_t s) {
    static const bool on = (std::getenv("ERGO_DSPARK_DBG") != nullptr);
    if (!on) return;
    cudaStreamSynchronize(s);
    std::vector<float> hv(std::min<size_t>(n, 65536));
    cudaMemcpy(hv.data(), d_ptr, hv.size() * 4, cudaMemcpyDeviceToHost);
    size_t n_nan = 0, n_inf = 0;
    double ss = 0.0;
    for (float v : hv) {
        if (std::isnan(v)) ++n_nan;
        else if (std::isinf(v)) ++n_inf;
        else ss += (double) v * (double) v;
    }
    std::fprintf(stderr, "[DSPARK_DBG %s] n=%zu sample=%zu nan=%zu inf=%zu rms=%.6f first=%.6f\n",
                 tag, n, hv.size(), n_nan, n_inf, std::sqrt(ss / std::max<size_t>(1, hv.size())),
                 hv.empty() ? 0.0f : hv[0]);
}

// Architecture-independent BF16 [V, R=256] x F32 [R=256] -> F32 [V] GEMV for sampled Markov bias
__global__ void __launch_bounds__(256) markov_bias_kernel(const uint16_t* __restrict__ w2,
                                                          const float* __restrict__ emb, int V,
                                                          float* __restrict__ bias) {
    __shared__ float s_emb[256];
    const int tid = threadIdx.x;
    s_emb[tid] = emb[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= V) return;

    const uint16_t* wr = w2 + (size_t) row * 256;
    float sum = 0.0f;
#pragma unroll
    for (int c = lane * 2; c < 256; c += 64) {
        const uint32_t pair = *(const uint32_t*) (wr + c);
        const float w0 = __uint_as_float(pair << 16);
        const float w1 = __uint_as_float(pair & 0xffff0000u);
        sum = fmaf(w0, s_emb[c], sum);
        sum = fmaf(w1, s_emb[c + 1], sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) bias[row] = sum;
}

struct QMat {
    uint8_t* w = nullptr;
    int N = 0;
    int K = 0;
    int type = iq::kQ4_K;
    size_t row_bytes = 0;
};

struct DraftLayer {
    QMat q, k, v, o, g, u, d;
    float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
};

}  // namespace

struct ErgoDspark::Impl {
    DraftGeo g;
    int dev = 0;
    int ring = 0;
    int max_rows = 512;
    bool fc_bf16 = true;
    bool use_q4k_layers = true;
    bool use_q4k_head = true;
    bool use_q4k_fc = true;
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;

    std::vector<void*> owned;
    size_t bytes = 0;

    std::function<void(int, uint16_t*)> emb_row_fn;

    // Weights
    uint16_t* fc_w = nullptr;   // [D, 5*D] BF16 on sm_80+, FP16 on sm_70 (used for prefill n > 16)
    std::vector<QMat> fc_qmat;  // [NT] contiguous [D, D] Q4_K/Q8_0 matrices for fast n <= 16 decode taps
    uint16_t *w1 = nullptr, *w2 = nullptr;  // [V, R] BF16
    float *hid_norm = nullptr, *fin_norm = nullptr, *cw = nullptr, *cb = nullptr, *inv_freq = nullptr;
    const uint8_t* lm_head = nullptr;
    int lm_head_type = iq::kQ6_K;
    size_t lm_head_rb = 0;
    std::vector<DraftLayer> layers;

    // Scratch
    float* tap_in = nullptr;
    float* beta_tmp = nullptr;
    uint16_t* x16 = nullptr;      // [max_rows, max(D, F)] BF16 or FP16
    float *ctx = nullptr, *xn = nullptr, *h = nullptr;
    float *q = nullptr, *kk = nullptr, *vv = nullptr, *att = nullptr;
    float *gt = nullptr, *up = nullptr, *hid = nullptr;
    float *logit = nullptr, *bias = nullptr, *embf = nullptr, *conf = nullptr;
    uint16_t* embb = nullptr;
    float *apart = nullptr, *mkpart = nullptr;

    int8_t* xq = nullptr;
    float* xd = nullptr;
    int* xs = nullptr;

    int *pos = nullptr, *lo = nullptr, *prev = nullptr, *out_ids = nullptr;
    float* mask_f32 = nullptr;

    // Pinned host buffers
    uint16_t* anc_pinned = nullptr;
    int* host_out = nullptr;
    mm3::k::QRow* qh = nullptr;

    ~Impl() {
        cudaSetDevice(dev);
        for (void* p : owned) cudaFree(p);
        if (anc_pinned) cudaFreeHost(anc_pinned);
        if (host_out) cudaFreeHost(host_out);
        if (qh) cudaFreeHost(qh);
        if (blas) cublasDestroy(blas);
        if (s) cudaStreamDestroy(s);
    }

    template <typename T>
    bool alloc(T*& ptr, size_t count, std::string& err) {
        void* v = nullptr;
        const size_t nb = std::max<size_t>(count * sizeof(T), 16);
        if (cudaMalloc(&v, nb) != cudaSuccess) {
            err = "dspark: OOM allocating " + std::to_string(nb >> 20) + " MiB on CUDA" + std::to_string(dev);
            return false;
        }
        owned.push_back(v);
        bytes += nb;
        ptr = (T*) v;
        return true;
    }

    bool load_bf16_raw(const Pack& pk, const std::string& name, uint16_t*& out, size_t want, std::string& err) {
        const Tensor* t = pk.get(name);
        if (!t || t->dtype != "BF16" || t->bytes != want * 2) {
            err = "dspark: missing/invalid BF16 tensor " + name;
            return false;
        }
        if (!alloc(out, want, err)) return false;
        ERGO_CK(cudaMemcpyAsync(out, pk.data(*t), t->bytes, cudaMemcpyHostToDevice, s));
        return true;
    }

    bool load_norm_vec(const Pack& pk, const std::string& name, float*& out, size_t want, std::string& err) {
        const Tensor* t = pk.get(name);
        if (!t || t->dtype != "BF16" || t->bytes != want * 2) {
            err = "dspark: missing/invalid BF16 norm " + name;
            return false;
        }
        std::vector<float> hv(want);
        const uint16_t* src = (const uint16_t*) pk.data(*t);
        for (size_t i = 0; i < want; ++i) {
            const uint32_t u = (uint32_t) src[i] << 16;
            std::memcpy(&hv[i], &u, 4);
        }
        if (!alloc(out, want, err)) return false;
        ERGO_CK(cudaMemcpyAsync(out, hv.data(), want * 4, cudaMemcpyHostToDevice, s));
        return true;
    }

    bool load_qmat(const Pack& pk, const std::string& name, int N, int K, int qtype, uint16_t* tmp_bf16, QMat& m,
                   std::string& err) {
        const Tensor* t = pk.get(name);
        if (!t || t->dtype != "BF16" || t->bytes != (uint64_t) N * (uint64_t) K * 2) {
            err = "dspark: missing/invalid BF16 matrix " + name;
            return false;
        }
        m.N = N;
        m.K = K;
        m.type = qtype;
        m.row_bytes = iq::row_bytes(qtype, K);
        if (!alloc(m.w, (size_t) N * m.row_bytes, err)) return false;
        ERGO_CK(cudaMemcpyAsync(tmp_bf16, pk.data(*t), t->bytes, cudaMemcpyHostToDevice, s));
        if (qtype == iq::kQ4_K) {
            k::bf16_to_q4_k(tmp_bf16, N, K, m.w, s);
        } else {
            k::bf16_to_q8_0(tmp_bf16, N, K, m.w, s);
        }
        return true;
    }

    // Run quantized Q4_K / Q8_0 linear in 16-row tiles with F32 per-block dynamic scales
    bool run_qmat(const QMat& m, const float* x, int rows, float* y, float beta, std::string& err) {
        const bool need_s = mm3::gv::needs_sums(m.type);
        for (int r0 = 0; r0 < rows; r0 += 16) {
            const int nr = std::min(16, rows - r0);
            const float* xr = x + (size_t) r0 * m.K;
            float* yr = y + (size_t) r0 * m.N;
            k::quant_q8_sums(xr, (size_t) m.K, nr, m.K, xq, xd, need_s ? xs : nullptr, s);

            float* dst = (beta == 0.0f) ? yr : beta_tmp;
            mm3::gv::Job j{};
            j.w = m.w;
            j.ld = m.row_bytes;
            j.type = m.type;
            j.k = m.K;
            j.n = m.N;
            j.ncol = nr;
            j.xq = xq;
            j.xd = xd;
            j.xs = need_s ? xs : nullptr;
            j.y = dst;
            j.ycs = (size_t) m.N;
            j.alpha = 1.0f;
            bool ok = mm3::gv::covered(j) && mm3::gv::run(&j, 1, s);
            if (!ok) {
                iq::MvJob mj{};
                mj.w = m.w;
                mj.ld = m.row_bytes;
                mj.type = m.type;
                mj.k = m.K;
                mj.n = m.N;
                mj.ncol = nr;
                mj.xq = xq;
                mj.xd = xd;
                mj.y = dst;
                mj.ycs = (size_t) m.N;
                mj.alpha = 1.0f;
                ok = iq::mv(&mj, 1, s);
            }
            if (!ok) {
                err = "dspark: quantized GEMV failed";
                return false;
            }
            if (beta != 0.0f) {
                k::add_inplace(yr, beta_tmp, (size_t) nr * (size_t) m.N, s);
            }
        }
        return true;
    }

    // Fused multi-matrix Q4_K / Q8_0 GEMV (beta == 0) sharing 1 activation quantization + 1 mm3::gv kernel launch
    bool run_qmat_multi(const QMat* const* mats, float* const* outs, int n_mats, const float* x, int rows,
                        std::string& err) {
        const int K = mats[0]->K;
        const int qtype = mats[0]->type;
        const bool need_s = mm3::gv::needs_sums(qtype);
        for (int r0 = 0; r0 < rows; r0 += 16) {
            const int nr = std::min(16, rows - r0);
            const float* xr = x + (size_t) r0 * K;
            k::quant_q8_sums(xr, (size_t) K, nr, K, xq, xd, need_s ? xs : nullptr, s);

            mm3::gv::Job jobs[3];
            bool all_cov = true;
            for (int m = 0; m < n_mats; ++m) {
                jobs[m] = mm3::gv::Job{};
                jobs[m].w = mats[m]->w;
                jobs[m].ld = mats[m]->row_bytes;
                jobs[m].type = mats[m]->type;
                jobs[m].k = mats[m]->K;
                jobs[m].n = mats[m]->N;
                jobs[m].ncol = nr;
                jobs[m].xq = xq;
                jobs[m].xd = xd;
                jobs[m].xs = need_s ? xs : nullptr;
                jobs[m].y = outs[m] + (size_t) r0 * mats[m]->N;
                jobs[m].ycs = (size_t) mats[m]->N;
                jobs[m].alpha = 1.0f;
                if (!mm3::gv::covered(jobs[m])) all_cov = false;
            }
            if (all_cov && mm3::gv::run(jobs, n_mats, s)) continue;

            for (int m = 0; m < n_mats; ++m) {
                if (!run_qmat(*mats[m], xr, nr, outs[m] + (size_t) r0 * mats[m]->N, 0.0f, err)) return false;
            }
        }
        return true;
    }

    bool load(const Pack& pk, int dev_id, int max_ctx, int max_chunk, const uint8_t* head_ptr, int head_type,
              std::function<void(int, uint16_t*)> emb_fn, std::string& err) {
        if (!g.read(pk)) {
            err = "dspark: pack has no dspark metadata";
            return false;
        }
        dev = dev_id;
        max_rows = std::max(16, max_chunk);
        ring = std::max(2048, max_ctx);
        emb_row_fn = std::move(emb_fn);

        use_q4k_layers = true;
        use_q4k_head = true;
        use_q4k_fc = true;
        if (const char* qenv = std::getenv("ERGO_DSPARK_QUANT")) {
            if (std::strcmp(qenv, "q8") == 0) {
                use_q4k_layers = false;
                use_q4k_head = false;
                use_q4k_fc = false;
            } else if (std::strcmp(qenv, "q4k_layers") == 0) {
                use_q4k_layers = true;
                use_q4k_head = false;
                use_q4k_fc = true;
            }
        }

        ERGO_CK(cudaSetDevice(dev));
        cudaDeviceProp pr{};
        ERGO_CK(cudaGetDeviceProperties(&pr, dev));
        fc_bf16 = (pr.major >= 8);

        ERGO_CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        ERGO_CB(cublasCreate(&blas));
        ERGO_CB(cublasSetStream(blas, s));

        const int D = g.dim;
        const int Q = g.n_head * g.hd;
        const int KV = g.n_kv * g.hd;
        const int F = g.ff;
        const int V = g.vocab;
        const int R = g.rank;
        const int NT = (int) g.taps.size();
        const int layer_qtype = use_q4k_layers ? iq::kQ4_K : iq::kQ8_0;
        const int fc_qtype = use_q4k_fc ? iq::kQ4_K : iq::kQ8_0;

        const size_t tmp_elems = (size_t) D * (size_t) NT * (size_t) D;
        uint16_t* tmp_bf16 = nullptr;
        uint16_t* tmp_sub = nullptr;
        if (cudaMalloc(&tmp_bf16, tmp_elems * 2) != cudaSuccess) {
            err = "dspark: temp BF16 alloc failed";
            return false;
        }
        if (cudaMalloc(&tmp_sub, (size_t) D * (size_t) D * 2) != cudaSuccess) {
            cudaFree(tmp_bf16);
            err = "dspark: temp sub-BF16 alloc failed";
            return false;
        }
        auto free_tmps = [&]() {
            if (tmp_sub) { cudaFree(tmp_sub); tmp_sub = nullptr; }
            if (tmp_bf16) { cudaFree(tmp_bf16); tmp_bf16 = nullptr; }
        };

        const Tensor* t_fc = pk.get("dspark.fc.weight");
        if (!t_fc || t_fc->dtype != "BF16" || t_fc->bytes != tmp_elems * 2) {
            free_tmps();
            err = "dspark: invalid dspark.fc.weight";
            return false;
        }
        if (!alloc(fc_w, tmp_elems, err)) {
            free_tmps();
            return false;
        }
        ERGO_CK(cudaMemcpyAsync(tmp_bf16, pk.data(*t_fc), t_fc->bytes, cudaMemcpyHostToDevice, s));
        if (fc_bf16) {
            ERGO_CK(cudaMemcpyAsync(fc_w, tmp_bf16, t_fc->bytes, cudaMemcpyDeviceToDevice, s));
        } else {
            k::bf16_to_f16(tmp_bf16, tmp_elems, fc_w, s);
        }

        // Split [D, NT * D] BF16 into NT contiguous [D, D] Q4_K / Q8_0 matrices for fast n <= 16 decode tap GEMVs
        fc_qmat.resize((size_t) NT);
        for (int j = 0; j < NT; ++j) {
            auto& fm = fc_qmat[(size_t) j];
            fm.N = D;
            fm.K = D;
            fm.type = fc_qtype;
            fm.row_bytes = iq::row_bytes(fc_qtype, D);
            if (!alloc(fm.w, (size_t) D * fm.row_bytes, err)) {
                free_tmps();
                return false;
            }
            ERGO_CK(cudaMemcpy2DAsync(tmp_sub, (size_t) D * 2, tmp_bf16 + (size_t) j * D, (size_t) NT * D * 2,
                                      (size_t) D * 2, (size_t) D, cudaMemcpyDeviceToDevice, s));
            if (fc_qtype == iq::kQ4_K) {
                k::bf16_to_q4_k(tmp_sub, D, D, fm.w, s);
            } else {
                k::bf16_to_q8_0(tmp_sub, D, D, fm.w, s);
            }
        }

        if (!load_norm_vec(pk, "dspark.hidden_norm.weight", hid_norm, (size_t) D, err) ||
            !load_norm_vec(pk, "dspark.norm.weight", fin_norm, (size_t) D, err) ||
            !load_bf16_raw(pk, "dspark.markov_head.markov_w1.weight", w1, (size_t) V * R, err) ||
            !load_bf16_raw(pk, "dspark.markov_head.markov_w2.weight", w2, (size_t) V * R, err) ||
            !load_norm_vec(pk, "dspark.confidence_head.proj.weight", cw, (size_t) (D + R), err) ||
            !load_norm_vec(pk, "dspark.confidence_head.proj.bias", cb, 1, err)) {
            free_tmps();
            return false;
        }

        layers.resize((size_t) g.n_layers);
        for (int i = 0; i < g.n_layers; ++i) {
            const std::string P = "dspark.layers." + std::to_string(i) + ".";
            auto& l = layers[(size_t) i];
            if (!load_qmat(pk, P + "self_attn.q_proj.weight", Q, D, layer_qtype, tmp_bf16, l.q, err) ||
                !load_qmat(pk, P + "self_attn.k_proj.weight", KV, D, layer_qtype, tmp_bf16, l.k, err) ||
                !load_qmat(pk, P + "self_attn.v_proj.weight", KV, D, layer_qtype, tmp_bf16, l.v, err) ||
                !load_qmat(pk, P + "self_attn.o_proj.weight", D, Q, layer_qtype, tmp_bf16, l.o, err) ||
                !load_qmat(pk, P + "mlp.gate_proj.weight", F, D, layer_qtype, tmp_bf16, l.g, err) ||
                !load_qmat(pk, P + "mlp.up_proj.weight", F, D, layer_qtype, tmp_bf16, l.u, err) ||
                !load_qmat(pk, P + "mlp.down_proj.weight", D, F, layer_qtype, tmp_bf16, l.d, err) ||
                !load_norm_vec(pk, P + "input_layernorm.weight", l.in_norm, (size_t) D, err) ||
                !load_norm_vec(pk, P + "post_attention_layernorm.weight", l.post_norm, (size_t) D, err) ||
                !load_norm_vec(pk, P + "self_attn.q_norm.weight", l.q_norm, (size_t) g.hd, err) ||
                !load_norm_vec(pk, P + "self_attn.k_norm.weight", l.k_norm, (size_t) g.hd, err) ||
                !alloc(l.kc, (size_t) ring * KV, err) ||
                !alloc(l.vc, (size_t) ring * KV, err)) {
                free_tmps();
                return false;
            }
            ERGO_CK(cudaMemsetAsync(l.kc, 0, (size_t) ring * KV * 2, s));
            ERGO_CK(cudaMemsetAsync(l.vc, 0, (size_t) ring * KV * 2, s));
        }

        if (head_ptr != nullptr) {
            lm_head_type = head_type;
            lm_head_rb = iq::row_bytes(head_type, D);
            lm_head = head_ptr;
        } else {
            const size_t src_rb = iq::row_bytes(head_type, D);
            const Tensor* th = pk.get("lm_head.weight");
            if (!th || th->bytes != (uint64_t) V * src_rb) {
                free_tmps();
                err = "dspark: missing lm_head.weight";
                return false;
            }
            if (use_q4k_head && head_type != iq::kQ4_K) {
                lm_head_type = iq::kQ4_K;
                lm_head_rb = iq::row_bytes(iq::kQ4_K, D);
                uint8_t* h_own = nullptr;
                if (!alloc(h_own, (size_t) V * lm_head_rb, err)) {
                    free_tmps();
                    return false;
                }
                // Stream Q6_K -> FP16 -> Q4_K in 4096-row bands using tmp_bf16 + tmp_sub (zero extra alloc)
                constexpr int kBand = 4096;
                uint8_t* src_band = (uint8_t*) tmp_bf16;
                uint16_t* f16_band = tmp_sub;
                const uint8_t* h_host = pk.data(*th);
                for (int r0 = 0; r0 < V; r0 += kBand) {
                    const int nr = std::min(kBand, V - r0);
                    ERGO_CK(cudaMemcpyAsync(src_band, h_host + (size_t) r0 * src_rb, (size_t) nr * src_rb,
                                            cudaMemcpyHostToDevice, s));
                    if (!iq::f16_rows(head_type, src_band, D, nr, f16_band, D, s)) {
                        free_tmps();
                        err = "dspark: iq::f16_rows failed converting lm_head to Q4_K";
                        return false;
                    }
                    k::f16_to_q4_k(f16_band, nr, D, h_own + (size_t) r0 * lm_head_rb, s);
                }
                lm_head = h_own;
            } else {
                lm_head_type = head_type;
                lm_head_rb = src_rb;
                uint8_t* h_own = nullptr;
                if (!alloc(h_own, th->bytes, err)) {
                    free_tmps();
                    return false;
                }
                ERGO_CK(cudaMemcpyAsync(h_own, pk.data(*th), th->bytes, cudaMemcpyHostToDevice, s));
                lm_head = h_own;
            }
        }

        ERGO_CK(cudaStreamSynchronize(s));
        free_tmps();

        std::vector<float> inv_h((size_t) (g.hd / 2));
        k::rope_inv_freq(g.theta, g.hd, inv_h.data());
        if (!alloc(inv_freq, inv_h.size(), err)) return false;
        ERGO_CK(cudaMemcpyAsync(inv_freq, inv_h.data(), inv_h.size() * 4, cudaMemcpyHostToDevice, s));

        const int B = g.block;
        const int maxK = std::max(D, F);
        if (!alloc(tap_in, (size_t) std::max(max_rows, 16) * maxK, err) ||
            !alloc(beta_tmp, (size_t) 16 * maxK, err) ||
            !alloc(x16, (size_t) max_rows * maxK, err) ||
            !alloc(ctx, (size_t) max_rows * D, err) ||
            !alloc(xn, (size_t) max_rows * D, err) ||
            !alloc(h, (size_t) B * D, err) ||
            !alloc(q, (size_t) B * Q, err) ||
            !alloc(kk, (size_t) max_rows * KV, err) ||
            !alloc(vv, (size_t) max_rows * KV, err) ||
            !alloc(att, (size_t) B * Q, err) ||
            !alloc(gt, (size_t) B * F, err) ||
            !alloc(up, (size_t) B * F, err) ||
            !alloc(hid, (size_t) B * D, err) ||
            !alloc(logit, (size_t) B * V, err) ||
            !alloc(bias, (size_t) V, err) ||
            !alloc(embf, (size_t) R, err) ||
            !alloc(embb, (size_t) R, err) ||
            !alloc(conf, (size_t) B, err) ||
            !alloc(apart, k::attn_scratch_floats(B, g.n_kv, 16, g.hd), err) ||
            !alloc(mkpart, mm3::k::markov_part_floats(), err) ||
            !alloc(xq, (size_t) 16 * maxK, err) ||
            !alloc(xd, (size_t) 16 * (maxK / 32), err) ||
            !alloc(xs, (size_t) 16 * (maxK / 32), err) ||
            !alloc(pos, (size_t) max_rows, err) ||
            !alloc(lo, (size_t) B, err) ||
            !alloc(prev, 1, err) ||
            !alloc(out_ids, (size_t) B, err) ||
            !alloc(mask_f32, (size_t) D, err)) {
            return false;
        }

        ERGO_CK(cudaHostAlloc((void**) &anc_pinned, (size_t) D * 2, cudaHostAllocMapped | cudaHostAllocPortable));
        ERGO_CK(cudaHostAlloc((void**) &host_out, (size_t) B * 2 * sizeof(int), cudaHostAllocPortable));
        ERGO_CK(cudaHostAlloc((void**) &qh, (size_t) B * sizeof(mm3::k::QRow), cudaHostAllocMapped | cudaHostAllocPortable));

        std::vector<uint16_t> m_bf16((size_t) D);
        std::vector<float> m_f32((size_t) D);
        emb_row_fn(g.mask_id, m_bf16.data());
        for (int i = 0; i < D; ++i) {
            const uint32_t u = (uint32_t) m_bf16[(size_t) i] << 16;
            std::memcpy(&m_f32[(size_t) i], &u, 4);
        }
        ERGO_CK(cudaMemcpyAsync(mask_f32, m_f32.data(), (size_t) D * 4, cudaMemcpyHostToDevice, s));
        ERGO_CK(cudaStreamSynchronize(s));
        return true;
    }

    bool accept_tap(int j, const float* src_rows, int n, std::string& err) {
        if (n <= 0) return true;
        const int D = g.dim;
        const int NT = (int) g.taps.size();
        ERGO_CK(cudaSetDevice(dev));
        ERGO_CK(cudaMemcpyAsync(tap_in, src_rows, (size_t) n * D * sizeof(float), cudaMemcpyDefault, s));
        const float beta = (j == 0) ? 0.0f : 1.0f;
        if (n <= 16 && (size_t) j < fc_qmat.size() && fc_qmat[(size_t) j].w != nullptr) {
            return run_qmat(fc_qmat[(size_t) j], tap_in, n, ctx, beta, err);
        }
        const float one = 1.0f;
        if (fc_bf16) {
            k::f32_to_bf16(tap_in, (size_t) n * D, x16, s);
            ERGO_CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, n, D, &one, fc_w + (size_t) j * D, CUDA_R_16BF,
                                 NT * D, x16, CUDA_R_16BF, D, &beta, ctx, CUDA_R_32F, D, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            k::f32_to_f16(tap_in, (size_t) n * D, x16, s);
            ERGO_CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, n, D, &one, fc_w + (size_t) j * D, CUDA_R_16F,
                                 NT * D, x16, CUDA_R_16F, D, &beta, ctx, CUDA_R_32F, D, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return true;
    }

    bool finish_context(int n, int pos0, std::string& err) {
        if (n <= 0) return true;
        const int D = g.dim;
        ERGO_CK(cudaSetDevice(dev));
        dbg_chk("ctx", ctx, (size_t) n * D, s);
        k::rms_norm(ctx, hid_norm, n, D, g.eps, xn, nullptr, s);
        dbg_chk("xn_ctx", xn, (size_t) n * D, s);
        k::fill_pos_iota(pos, n, pos0, s);
        for (size_t li = 0; li < layers.size(); ++li) {
            auto& l = layers[li];
            const QMat* kv_mats[2] = {&l.k, &l.v};
            float* kv_outs[2] = {kk, vv};
            if (!run_qmat_multi(kv_mats, kv_outs, 2, xn, n, err)) return false;
            k::qk_norm_rope(nullptr, kk, vv, nullptr, l.k_norm, pos, n, 0, g.n_kv, g.hd, k::kRopeNeox, inv_freq,
                            g.eps, l.kc, l.vc, ring, s, true);
        }
        return true;
    }

    bool ingest_context(const float* all_taps, int T, int pos0, size_t stride, std::string& err) {
        const int NT = (int) g.taps.size();
        if (stride == 0) stride = (size_t) T;
        for (int a = 0; a < T; a += max_rows) {
            const int n = std::min(max_rows, T - a);
            for (int j = 0; j < NT; ++j) {
                if (!accept_tap(j, all_taps + ((size_t) j * stride + (size_t) a) * g.dim, n, err)) return false;
            }
            if (!finish_context(n, pos0 + a, err)) return false;
        }
        return true;
    }

    bool propose(int anchor, int pos0, int n, std::vector<int>& drafts, std::vector<float>& confs,
                 const mm3::k::SampleArgs* sa, const float* u_draws,
                 std::vector<std::vector<std::pair<int, float>>>* q_out, std::string& err) {
        const int D = g.dim, F = g.ff, V = g.vocab, R = g.rank, B = g.block;
        n = std::max(1, std::min(n, B));
        ERGO_CK(cudaSetDevice(dev));

        const int win_eff = std::min(g.window, ring - 32);
        emb_row_fn(anchor, anc_pinned);
        k::dspark_init_block(anc_pinned, mask_f32, D, B, pos0, win_eff, h, pos, lo, s);

        const float scale = 1.0f / std::sqrt((float) g.hd);
        const int eff_keys = std::min(pos0 + B, win_eff + B);
        for (size_t li = 0; li < layers.size(); ++li) {
            auto& l = layers[li];
            k::rms_norm(h, l.in_norm, B, D, g.eps, xn, nullptr, s);
            const QMat* qkv_mats[3] = {&l.q, &l.k, &l.v};
            float* qkv_outs[3] = {q, kk, vv};
            if (!run_qmat_multi(qkv_mats, qkv_outs, 3, xn, B, err)) return false;

            k::qk_norm_rope(q, kk, vv, l.q_norm, l.k_norm, pos, B, g.n_head, g.n_kv, g.hd, k::kRopeNeox, inv_freq,
                            g.eps, l.kc, l.vc, ring, s, true);
            k::gqa_attn(q, l.kc, l.vc, ring, pos, lo, pos0 + B - 1, 0, false, B, g.n_head, g.n_kv, scale, att, apart,
                        s, true, eff_keys);
            if (!run_qmat(l.o, att, B, h, 1.0f, err)) return false;

            k::rms_norm(h, l.post_norm, B, D, g.eps, xn, nullptr, s);
            const QMat* gu_mats[2] = {&l.g, &l.u};
            float* gu_outs[2] = {gt, up};
            if (!run_qmat_multi(gu_mats, gu_outs, 2, xn, B, err)) return false;

            k::silu_mul(gt, up, (size_t) B * F, gt, nullptr, s);
            if (!run_qmat(l.d, gt, B, h, 1.0f, err)) return false;
        }

        dbg_chk("post_layers_h", h, (size_t) B * D, s);
        k::rms_norm(h, fin_norm, n, D, g.eps, hid, nullptr, s);
        dbg_chk("hid", hid, (size_t) n * D, s);

        const bool need_s = mm3::gv::needs_sums(lm_head_type);
        k::quant_q8_sums(hid, (size_t) D, n, D, xq, xd, need_s ? xs : nullptr, s);
        {
            mm3::gv::Job hj{};
            hj.w = lm_head;
            hj.ld = lm_head_rb;
            hj.type = lm_head_type;
            hj.k = D;
            hj.n = V;
            hj.ncol = n;
            hj.xq = xq;
            hj.xd = xd;
            hj.xs = need_s ? xs : nullptr;
            hj.y = logit;
            hj.ycs = (size_t) V;
            hj.alpha = 1.0f;
            bool ok = mm3::gv::covered(hj) && mm3::gv::run(&hj, 1, s);
            if (!ok) {
                iq::MvJob mj{};
                mj.w = lm_head;
                mj.ld = lm_head_rb;
                mj.type = lm_head_type;
                mj.k = D;
                mj.n = V;
                mj.ncol = n;
                mj.xq = xq;
                mj.xd = xd;
                mj.y = logit;
                mj.ycs = (size_t) V;
                mj.alpha = 1.0f;
                ok = iq::mv(&mj, 1, s);
            }
            if (!ok) {
                err = "dspark: lm_head GEMV failed";
                return false;
            }
        }

        dbg_chk("logit0", logit, (size_t) V, s);
        mm3::k::set_int(prev, anchor, s);
        for (int i = 0; i < n; ++i) {
            if (!sa && mm3::k::markov_greedy(logit + (size_t) i * V, w2, w1, V, R, prev, out_ids + i, cw, cb,
                                             hid + (size_t) i * D, D, conf + i, mkpart, nullptr, s)) {
                continue;
            }
            mm3::k::gather_row(w1, R, prev, embb, embf, s);
            markov_bias_kernel<<<(unsigned) ((V + 7) / 8), 256, 0, s>>>(w2, embf, V, bias);
            if (sa) {
                mm3::k::SampleArgs a = *sa;
                a.u = u_draws[i];
                mm3::k::markov_sample(logit + (size_t) i * V, bias, V, prev, out_ids + i, cw, cb,
                                      hid + (size_t) i * D, D, embf, R, conf + i, a, qh + i, s);
            } else {
                mm3::k::markov_pick(logit + (size_t) i * V, bias, V, prev, out_ids + i, nullptr, cw, cb,
                                    hid + (size_t) i * D, D, embf, R, conf + i, s);
            }
        }

        ERGO_CK(cudaMemcpyAsync(host_out, out_ids, (size_t) n * sizeof(int), cudaMemcpyDeviceToHost, s));
        ERGO_CK(cudaMemcpyAsync(host_out + B, conf, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, s));
        ERGO_CK(cudaStreamSynchronize(s));

        drafts.assign(host_out, host_out + n);
        confs.resize((size_t) n);
        std::memcpy(confs.data(), host_out + B, (size_t) n * sizeof(float));
        if (sa && q_out) {
            q_out->assign((size_t) n, {});
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < qh[i].n; ++j) {
                    (*q_out)[(size_t) i].push_back({qh[i].id[j], qh[i].q[j]});
                }
            }
        }
        return true;
    }
};

ErgoDspark::ErgoDspark() : p_(std::make_unique<Impl>()) {}
ErgoDspark::~ErgoDspark() = default;

bool ErgoDspark::load(const Pack& pack, int dev, int max_ctx, int max_chunk, const uint8_t* lm_head_dev_ptr,
                      int lm_head_type, std::function<void(int, uint16_t*)> emb_row_fn, std::string& err) {
    return p_->load(pack, dev, max_ctx, max_chunk, lm_head_dev_ptr, lm_head_type, std::move(emb_row_fn), err);
}
const DraftGeo& ErgoDspark::geo() const { return p_->g; }
int ErgoDspark::device() const { return p_->dev; }
size_t ErgoDspark::vram_bytes() const { return p_->bytes; }
bool ErgoDspark::accept_tap(int j, const float* rows, int n, std::string& err) { return p_->accept_tap(j, rows, n, err); }
bool ErgoDspark::finish_context(int n, int pos0, std::string& err) { return p_->finish_context(n, pos0, err); }
bool ErgoDspark::ingest_context(const float* all_taps, int n, int pos0, size_t stride, std::string& err) {
    return p_->ingest_context(all_taps, n, pos0, stride, err);
}
bool ErgoDspark::propose(int anchor, int pos0, int n, std::vector<int>& drafts, std::vector<float>& confs,
                         const mm3::k::SampleArgs* sa, const float* u_draws,
                         std::vector<std::vector<std::pair<int, float>>>* q_out, std::string& err) {
    return p_->propose(anchor, pos0, n, drafts, confs, sa, u_draws, q_out, err);
}

}  // namespace ergo
