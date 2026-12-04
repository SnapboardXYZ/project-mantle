// src/ergo/ergo_engine.cu - Hybrid TP=2 + EP=2 + DDR4 O_DIRECT + CUDA2 DSpark Engine for Strata-Ergo (v3.9c).
#include "ergo_engine.hpp"

#include "../ds4/ds4_iq.cuh"
#include "../mm3/mm3_gguf_host.hpp"
#include "../mm3/mm3_gv.cuh"
#include "ergo_dspark.hpp"
#include "ergo_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace ergo {

namespace iq = strata::ds4::gguf::iq;

namespace {

static double eng_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#define EG_CK(call)                                                                            \
    do {                                                                                       \
        const cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                               \
            err = std::string("ergo cuda: ") + cudaGetErrorString(_e);                         \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

#define EG_CB(call)                                                                            \
    do {                                                                                       \
        const cublasStatus_t _s = (call);                                                      \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                     \
            err = "ergo cublas error " + std::to_string((int) _s);                             \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

int parse_ggml_type(const std::string& dt) {
    if (dt == "Q8_0") return iq::kQ8_0;
    if (dt == "Q2_K") return iq::kQ2_K;
    if (dt == "Q3_K") return iq::kQ3_K;
    if (dt == "Q4_K") return iq::kQ4_K;
    if (dt == "Q5_K") return iq::kQ5_K;
    if (dt == "Q6_K") return iq::kQ6_K;
    if (dt == "IQ2_XXS") return iq::kIQ2_XXS;
    if (dt == "IQ2_XS") return iq::kIQ2_XS;
    if (dt == "IQ3_XXS") return iq::kIQ3_XXS;
    if (dt == "IQ1_S") return iq::kIQ1_S;
    if (dt == "IQ4_NL") return iq::kIQ4_NL;
    if (dt == "IQ3_S") return iq::kIQ3_S;
    if (dt == "IQ2_S") return iq::kIQ2_S;
    if (dt == "IQ4_XS") return iq::kIQ4_XS;
    if (dt == "IQ1_M") return iq::kIQ1_M;
    return -1;
}

static size_t align256(size_t x) { return (x + 255) & ~(size_t) 255; }

struct GGMat {
    uint8_t* w = nullptr;
    int type = 0;
    int N = 0;
    int K = 0;
    size_t rb = 0;
};

struct DevLayer {
    float *attn_norm = nullptr, *post_attn_norm = nullptr, *attn_resid_scale = nullptr;
    float *q_norm = nullptr, *k_norm = nullptr;
    float *ffn_norm = nullptr, *post_ffn_norm = nullptr, *ffn_resid_scale = nullptr;

    GGMat q_proj, k_proj, v_proj, o_proj;
    uint16_t *kc = nullptr, *vc = nullptr;
    int ring = 0;
    bool is_swa = true;

    GGMat dense_up, dense_down;

    float* gate_w = nullptr;          // [256, 8192] F32 (on GPU 0 only)
    float* post_shexp_norm = nullptr; // [8192] F32
    float* post_exp_norm = nullptr;   // [256, 8192] F32
    GGMat shexp_up, shexp_down;
};

struct GpuMoEPlanHost {
    unsigned long long plan_ptr[128];
    unsigned long long grp_ptr[128];
    int grp_start[129];
    int grp_ent[128];
    int n_groups = 0;
    int ent_exp[128];
    int ent_tok[128];
    float ent_w[128];
};

struct DevCtx {
    int id = 0;
    cudaStream_t s = nullptr;
    cudaStream_t s_aux = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t ev_sync = nullptr;
    cudaEvent_t ev_tap = nullptr;
    cudaEvent_t ev_xn_ready = nullptr;
    cudaEvent_t ev_xn_done = nullptr;
    cudaEvent_t ev_ar[4] = {};
    cudaEvent_t ev_ar_done[4] = {};
    cudaEvent_t ev_ar_big[2] = {};

    std::vector<void*> owned;
    size_t used_bytes = 0;

    int Hq_local = 32;
    int Hkv_local = 4;
    int V_local = 131072;
    int V_offset = 0;

    float* final_norm = nullptr;
    float* inv_freq = nullptr;
    GGMat lm_head;
    std::vector<DevLayer> layers;

    uint8_t* exp_arena = nullptr;
    size_t exp_slot_stride = 0;
    size_t exp_off_d = 0;
    int n_exp_slots = 0;
    int exp_type_u = iq::kIQ2_S;
    int exp_type_d = iq::kIQ2_S;

    float *h = nullptr, *xn = nullptr;
    float *q = nullptr, *kk = nullptr, *vv = nullptr, *att = nullptr, *o_part = nullptr, *peer_rx = nullptr;
    float *peer_tx = nullptr;          // [4 * 32 * 8192] FP32 BAR1 P2P 4-slot ring staging
    float *tap_dev = nullptr;          // [C * 8192] D2D snapshot for race-free Ergo-dspark taps (D[0] only)
    float *mlp_mid = nullptr;
    float *sh_moe_buf = nullptr;
    float *cpu_moe_rx = nullptr;
    float *router_logits = nullptr;
    float *logits = nullptr;
    float *attn_scratch = nullptr;

    uint16_t *x16 = nullptr, *w16_band = nullptr;
    float *x16_scale = nullptr;        // [C] per-row FP16 dynamic range scale for prefill Tensor Core GEMMs
    int band_rows = 2048;

    int8_t *xq = nullptr, *hq = nullptr;
    float *xd = nullptr, *hd = nullptr;
    int *xs = nullptr;
    float *exp_h = nullptr;
    float *exp_part = nullptr;
    int *pos_dev = nullptr;
    int *extra_dev = nullptr;

    GpuMoEPlanHost* plan_host = nullptr;
    GpuMoEPlanHost* plan_dev = nullptr;
    mm3::k::CandRow* cand_pinned = nullptr;
};

}  // namespace

struct ErgoEngine::Impl {
    EngineOptions opt;
    Pack pack;
    Geo g;
    RouterConfig rcfg;
    std::vector<std::string> infos;

    int tp = 2;
    bool p2p_ok = false;
    uint64_t ar_seq = 0;
    std::vector<DevCtx> D;

    const Tensor* emb_tensor = nullptr;
    std::vector<std::vector<float>> router_bias;
    std::vector<std::vector<float>> post_exp_norm_h;
    std::vector<std::vector<ExpertMeta>> exp_meta;
    int gpu_slot[2][64][256];

    mutable std::vector<std::vector<uint64_t>> prof_counts;

    float* emb_pinned = nullptr;
    float* router_pinned = nullptr;
    float* xn_pinned = nullptr;
    float* cpu_moe_pinned = nullptr;
    float* ar_pinned[2] = {nullptr, nullptr};
    float* tap_pinned[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_tap_gpu[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_tap_host[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    ExpertStore store;
    CpuExpertLane cpu_lane;
    std::unique_ptr<ErgoDspark> dspark;
    std::vector<int> tap_index_of;

    EngineStats st{};

    ~Impl() {
        store.shutdown();
        for (auto& d : D) {
            cudaSetDevice(d.id);
            for (void* p : d.owned) cudaFree(p);
            if (d.plan_host) cudaFreeHost(d.plan_host);
            if (d.cand_pinned) cudaFreeHost(d.cand_pinned);
            if (d.ev_sync) cudaEventDestroy(d.ev_sync);
            if (d.ev_tap) cudaEventDestroy(d.ev_tap);
            if (d.ev_xn_ready) cudaEventDestroy(d.ev_xn_ready);
            if (d.ev_xn_done) cudaEventDestroy(d.ev_xn_done);
            for (int s = 0; s < 4; ++s) {
                if (d.ev_ar[s]) cudaEventDestroy(d.ev_ar[s]);
                if (d.ev_ar_done[s]) cudaEventDestroy(d.ev_ar_done[s]);
            }
            for (int b = 0; b < 2; ++b) {
                if (d.ev_ar_big[b]) cudaEventDestroy(d.ev_ar_big[b]);
            }
            if (d.blas) cublasDestroy(d.blas);
            if (d.s_aux) cudaStreamDestroy(d.s_aux);
            if (d.s) cudaStreamDestroy(d.s);
        }
        if (emb_pinned) cudaFreeHost(emb_pinned);
        if (router_pinned) cudaFreeHost(router_pinned);
        if (xn_pinned) cudaFreeHost(xn_pinned);
        if (cpu_moe_pinned) cudaFreeHost(cpu_moe_pinned);
        for (int i = 0; i < 2; ++i) if (ar_pinned[i]) cudaFreeHost(ar_pinned[i]);
        for (int j = 0; j < 5; ++j) {
            if (tap_pinned[j]) cudaFreeHost(tap_pinned[j]);
            if (ev_tap_gpu[j]) { cudaSetDevice(D[0].id); cudaEventDestroy(ev_tap_gpu[j]); }
            if (ev_tap_host[j]) { cudaSetDevice(D[0].id); cudaEventDestroy(ev_tap_host[j]); }
        }
    }

    template <typename T>
    bool dalloc(DevCtx& d, T*& ptr, size_t count, std::string& err) {
        void* v = nullptr;
        const size_t nb = std::max<size_t>(count * sizeof(T), 16);
        if (cudaMalloc(&v, nb) != cudaSuccess) {
            err = "ergo: OOM allocating " + std::to_string(nb >> 20) + " MiB on CUDA" + std::to_string(d.id);
            return false;
        }
        d.owned.push_back(v);
        d.used_bytes += nb;
        ptr = (T*) v;
        return true;
    }

    bool upload_f32_vec(DevCtx& d, const std::string& name, float*& out, size_t want, std::string& err) {
        const Tensor* t = pack.get(name);
        if (!t || t->dtype != "F32" || t->bytes != want * 4) {
            err = "ergo: missing/invalid F32 tensor " + name;
            return false;
        }
        if (!dalloc(d, out, want, err)) return false;
        EG_CK(cudaMemcpyAsync(out, pack.data(*t), t->bytes, cudaMemcpyHostToDevice, d.s));
        return true;
    }

    bool upload_gg_sharded(DevCtx& d, const std::string& name, int full_N, int full_K, int shard_mode, int tp_idx,
                           int tp_cnt, GGMat& out, std::string& err) {
        const Tensor* t = pack.get(name);
        if (!t) {
            err = "ergo: missing tensor " + name;
            return false;
        }
        const int gtype = parse_ggml_type(t->dtype);
        if (gtype < 0) {
            err = "ergo: unsupported dtype " + t->dtype + " on " + name;
            return false;
        }
        const size_t full_rb = iq::row_bytes(gtype, full_K);
        if (t->bytes != (uint64_t) full_N * full_rb) {
            err = "ergo: byte size mismatch on " + name;
            return false;
        }
        out.type = gtype;
        if (shard_mode == 0 || tp_cnt == 1) {
            out.N = full_N;
            out.K = full_K;
            out.rb = full_rb;
            if (!dalloc(d, out.w, t->bytes, err)) return false;
            EG_CK(cudaMemcpyAsync(out.w, pack.data(*t), t->bytes, cudaMemcpyHostToDevice, d.s));
            return true;
        } else if (shard_mode == 1) {
            out.N = full_N / tp_cnt;
            out.K = full_K;
            out.rb = full_rb;
            const size_t slice_bytes = (size_t) out.N * out.rb;
            const uint8_t* src = pack.data(*t) + (size_t) tp_idx * slice_bytes;
            if (!dalloc(d, out.w, slice_bytes, err)) return false;
            EG_CK(cudaMemcpyAsync(out.w, src, slice_bytes, cudaMemcpyHostToDevice, d.s));
            return true;
        } else {
            out.N = full_N;
            out.K = full_K / tp_cnt;
            out.rb = iq::row_bytes(gtype, out.K);
            const size_t slice_bytes = (size_t) out.N * out.rb;
            std::vector<uint8_t> packed(slice_bytes);
            const uint8_t* src = pack.data(*t);
            const size_t col_off = (size_t) tp_idx * out.rb;
            for (int r = 0; r < out.N; ++r) {
                std::memcpy(packed.data() + (size_t) r * out.rb, src + (size_t) r * full_rb + col_off, out.rb);
            }
            if (!dalloc(d, out.w, slice_bytes, err)) return false;
            EG_CK(cudaMemcpy(out.w, packed.data(), slice_bytes, cudaMemcpyHostToDevice));
            return true;
        }
    }

    bool run_gg(DevCtx& d, const GGMat& m, const float* x, int rows, float* y, std::string& err,
                bool x16_ready = false) {
        if (rows <= 16) {
            const bool need_s = mm3::gv::needs_sums(m.type);
            k::quant_q8_sums(x, (size_t) m.K, rows, m.K, d.xq, d.xd, need_s ? d.xs : nullptr, d.s);
            mm3::gv::Job j{};
            j.w = m.w;
            j.ld = m.rb;
            j.type = m.type;
            j.k = m.K;
            j.n = m.N;
            j.ncol = rows;
            j.xq = d.xq;
            j.xd = d.xd;
            j.xs = need_s ? d.xs : nullptr;
            j.y = y;
            j.ycs = (size_t) m.N;
            j.alpha = 1.0f;
            if (mm3::gv::covered(j) && mm3::gv::run(&j, 1, d.s)) return true;

            iq::MvJob mj{};
            mj.w = m.w;
            mj.ld = m.rb;
            mj.type = m.type;
            mj.k = m.K;
            mj.n = m.N;
            mj.ncol = rows;
            mj.xq = d.xq;
            mj.xd = d.xd;
            mj.y = y;
            mj.ycs = (size_t) m.N;
            mj.alpha = 1.0f;
            if (iq::mv(&mj, 1, d.s)) return true;
            err = "ergo: dense GEMV failed";
            return false;
        }

        if (!x16_ready) {
            k::f32_to_f16_rowscale(x, rows, m.K, d.x16, d.x16_scale, d.s);
        }
        const float one = 1.0f, zero = 0.0f;
        for (int r0 = 0; r0 < m.N; r0 += d.band_rows) {
            const int nr = std::min(d.band_rows, m.N - r0);
            if (!iq::f16_rows(m.type, m.w + (size_t) r0 * m.rb, m.K, nr, d.w16_band, m.K, d.s)) {
                err = "ergo: f16_rows failed";
                return false;
            }
            EG_CB(cublasGemmEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, nr, rows, m.K, &one, d.w16_band, CUDA_R_16F, m.K,
                               d.x16, CUDA_R_16F, m.K, &zero, y + r0, CUDA_R_32F, m.N, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        k::scale_rows_f32(y, d.x16_scale, rows, m.N, d.s);
        return true;
    }

    bool run_qkv_gg(DevCtx& d, const GGMat& mq, const GGMat& mk, const GGMat& mv, const float* x, int rows, float* yq,
                    float* yk, float* yv, std::string& err) {
        if (rows <= 16) {
            const bool need_s =
                mm3::gv::needs_sums(mq.type) || mm3::gv::needs_sums(mk.type) || mm3::gv::needs_sums(mv.type);
            k::quant_q8_sums(x, (size_t) mq.K, rows, mq.K, d.xq, d.xd, need_s ? d.xs : nullptr, d.s);

            const GGMat* ms[3] = {&mq, &mk, &mv};
            float* ys[3] = {yq, yk, yv};
            mm3::gv::Job jobs[3];
            bool all_cov = true;
            for (int i = 0; i < 3; ++i) {
                jobs[i] = mm3::gv::Job{};
                jobs[i].w = ms[i]->w;
                jobs[i].ld = ms[i]->rb;
                jobs[i].type = ms[i]->type;
                jobs[i].k = ms[i]->K;
                jobs[i].n = ms[i]->N;
                jobs[i].ncol = rows;
                jobs[i].xq = d.xq;
                jobs[i].xd = d.xd;
                jobs[i].xs = mm3::gv::needs_sums(ms[i]->type) ? d.xs : nullptr;
                jobs[i].y = ys[i];
                jobs[i].ycs = (size_t) ms[i]->N;
                jobs[i].alpha = 1.0f;
                if (!mm3::gv::covered(jobs[i])) all_cov = false;
            }
            if (all_cov && mm3::gv::run(jobs, 3, d.s)) return true;

            return run_gg(d, mq, x, rows, yq, err) && run_gg(d, mk, x, rows, yk, err) &&
                   run_gg(d, mv, x, rows, yv, err);
        }

        k::f32_to_f16_rowscale(x, rows, mq.K, d.x16, d.x16_scale, d.s);
        return run_gg(d, mq, x, rows, yq, err, true) && run_gg(d, mk, x, rows, yk, err, true) &&
               run_gg(d, mv, x, rows, yv, err, true);
    }

    // All-reduce `buf` of `n_floats` across D[0] and D[1] in-place.
    // Decode / speculative windows (`n_floats <= 32 * g.dim`) with BAR1 P2P use a 4-slot IEEE FP32 BAR1 P2P ring
    // with explicit read-completion barriers (`ev_ar_done[slot]`).
    // Prefill chunks (`n_floats > 32 * g.dim`) snapshot `buf` into local HBM2 `peer_rx` (`2 * C * g.dim`) before
    // BAR1 P2P `add_inplace`, with dedicated `ev_ar_big[0..1]` barriers — 100% deterministic & WAR-race-free!
    bool allreduce_tp2(float* buf0, float* buf1, size_t n_floats, std::string& err) {
        if (tp == 1) return true;
        if (p2p_ok && n_floats <= (size_t) 32 * (size_t) g.dim) {
            const uint64_t seq = ar_seq++;
            const int slot = (int) (seq & 3ULL);
            const size_t slot_stride = (size_t) 32 * (size_t) g.dim;
            float* tx0 = D[0].peer_tx + (size_t) slot * slot_stride;
            float* tx1 = D[1].peer_tx + (size_t) slot * slot_stride;
            const size_t nb = n_floats * sizeof(float);

            EG_CK(cudaSetDevice(D[0].id));
            if (seq >= 4) {
                EG_CK(cudaStreamWaitEvent(D[0].s, D[1].ev_ar_done[slot], 0));
            }
            EG_CK(cudaMemcpyAsync(tx0, buf0, nb, cudaMemcpyDeviceToDevice, D[0].s));
            EG_CK(cudaEventRecord(D[0].ev_ar[slot], D[0].s));

            EG_CK(cudaSetDevice(D[1].id));
            if (seq >= 4) {
                EG_CK(cudaStreamWaitEvent(D[1].s, D[0].ev_ar_done[slot], 0));
            }
            EG_CK(cudaMemcpyAsync(tx1, buf1, nb, cudaMemcpyDeviceToDevice, D[1].s));
            EG_CK(cudaEventRecord(D[1].ev_ar[slot], D[1].s));

            EG_CK(cudaStreamWaitEvent(D[1].s, D[0].ev_ar[slot], 0));
            k::add_inplace(buf1, tx0, n_floats, D[1].s);
            EG_CK(cudaEventRecord(D[1].ev_ar_done[slot], D[1].s));

            EG_CK(cudaSetDevice(D[0].id));
            EG_CK(cudaStreamWaitEvent(D[0].s, D[1].ev_ar[slot], 0));
            k::add_inplace(buf0, tx1, n_floats, D[0].s);
            EG_CK(cudaEventRecord(D[0].ev_ar_done[slot], D[0].s));
            return true;
        }

        const size_t nb = n_floats * sizeof(float);
        if (p2p_ok) {
            EG_CK(cudaSetDevice(D[0].id));
            EG_CK(cudaMemcpyAsync(D[0].peer_rx, buf0, nb, cudaMemcpyDeviceToDevice, D[0].s));
            EG_CK(cudaEventRecord(D[0].ev_ar_big[0], D[0].s));

            EG_CK(cudaSetDevice(D[1].id));
            EG_CK(cudaMemcpyAsync(D[1].peer_rx, buf1, nb, cudaMemcpyDeviceToDevice, D[1].s));
            EG_CK(cudaEventRecord(D[1].ev_ar_big[0], D[1].s));

            EG_CK(cudaSetDevice(D[0].id));
            EG_CK(cudaStreamWaitEvent(D[0].s, D[1].ev_ar_big[0], 0));
            k::add_inplace(buf0, D[1].peer_rx, n_floats, D[0].s);
            EG_CK(cudaEventRecord(D[0].ev_ar_big[1], D[0].s));

            EG_CK(cudaSetDevice(D[1].id));
            EG_CK(cudaStreamWaitEvent(D[1].s, D[0].ev_ar_big[0], 0));
            k::add_inplace(buf1, D[0].peer_rx, n_floats, D[1].s);
            EG_CK(cudaEventRecord(D[1].ev_ar_big[1], D[1].s));

            EG_CK(cudaSetDevice(D[0].id));
            EG_CK(cudaStreamWaitEvent(D[0].s, D[1].ev_ar_big[1], 0));
            EG_CK(cudaSetDevice(D[1].id));
            EG_CK(cudaStreamWaitEvent(D[1].s, D[0].ev_ar_big[1], 0));
            return true;
        }

        EG_CK(cudaSetDevice(D[0].id));
        EG_CK(cudaMemcpyAsync(ar_pinned[0], buf0, nb, cudaMemcpyDeviceToHost, D[0].s));
        EG_CK(cudaEventRecord(D[0].ev_ar_big[0], D[0].s));

        EG_CK(cudaSetDevice(D[1].id));
        EG_CK(cudaMemcpyAsync(ar_pinned[1], buf1, nb, cudaMemcpyDeviceToHost, D[1].s));
        EG_CK(cudaEventRecord(D[1].ev_ar_big[0], D[1].s));

        EG_CK(cudaSetDevice(D[0].id));
        EG_CK(cudaStreamWaitEvent(D[0].s, D[1].ev_ar_big[0], 0));
        EG_CK(cudaMemcpyAsync(D[0].peer_rx, ar_pinned[1], nb, cudaMemcpyHostToDevice, D[0].s));
        k::add_inplace(buf0, D[0].peer_rx, n_floats, D[0].s);
        EG_CK(cudaEventRecord(D[0].ev_ar_big[1], D[0].s));

        EG_CK(cudaSetDevice(D[1].id));
        EG_CK(cudaStreamWaitEvent(D[1].s, D[0].ev_ar_big[0], 0));
        EG_CK(cudaMemcpyAsync(D[1].peer_rx, ar_pinned[0], nb, cudaMemcpyHostToDevice, D[1].s));
        k::add_inplace(buf1, D[1].peer_rx, n_floats, D[1].s);
        EG_CK(cudaEventRecord(D[1].ev_ar_big[1], D[1].s));

        EG_CK(cudaSetDevice(D[0].id));
        EG_CK(cudaStreamWaitEvent(D[0].s, D[1].ev_ar_big[1], 0));
        EG_CK(cudaSetDevice(D[1].id));
        EG_CK(cudaStreamWaitEvent(D[1].s, D[0].ev_ar_big[1], 0));
        return true;
    }

    bool launch_gpu_experts(int di, int layer, int win_idx, const float* xn_mb, int mb_T,
                            const std::vector<RouteEntry>& plan, float* moe_dst, std::string& err) {
        DevCtx& d = D[(size_t) di];
        EG_CK(cudaSetDevice(d.id));
        if (plan.empty()) {
            k::zero_f32(moe_dst, (size_t) mb_T * g.dim, d.s);
            return true;
        }

        k::quant_q8k(xn_mb, (size_t) g.dim, mb_T, g.dim, d.xq, d.xd, d.s);

        GpuMoEPlanHost& ph = d.plan_host[win_idx];
        GpuMoEPlanHost* pd = d.plan_dev + win_idx;
        iq::Args a{};
        a.tr[0] = 0;
        a.tr[1] = 0;
        a.tr[2] = d.exp_off_d;
        a.n_embd = g.dim;
        a.n_ff = g.ff_exp;
        a.xq = d.xq;
        a.xd = d.xd;
        a.hq = d.hq;
        a.hd = d.hd;
        a.h = d.exp_h;
        a.part = d.exp_part;
        a.tg = d.exp_type_u;
        a.td = d.exp_type_d;
        a.act = iq::kActRelu2;

        const int NE = (int) plan.size();
        if (mb_T == 1) {
            for (int i = 0; i < NE; ++i) {
                ph.plan_ptr[i] = (unsigned long long) (d.exp_arena + (size_t) plan[(size_t) i].dev_slot * d.exp_slot_stride);
                ph.ent_exp[i] = plan[(size_t) i].exp;
                ph.ent_tok[i] = 0;
                ph.ent_w[i] = plan[(size_t) i].weight;
            }
            EG_CK(cudaMemcpyAsync(pd, &ph, sizeof(GpuMoEPlanHost), cudaMemcpyHostToDevice, d.s));
            a.plan_ptr = pd->plan_ptr;
            if (!iq::gate_up(a, NE, 1, d.s)) {
                err = "ergo: iq::gate_up(kActRelu2) failed";
                return false;
            }
            k::quant_q8k(d.exp_h, (size_t) g.ff_exp, NE, g.ff_exp, d.hq, d.hd, d.s);
            if (!iq::down(a, NE, 1, d.s)) {
                err = "ergo: iq::down failed";
                return false;
            }
            k::expert_post_norm_accum(d.exp_part, pd->ent_exp, pd->ent_tok, pd->ent_w, NE,
                                      d.layers[(size_t) layer].post_exp_norm, 1, g.dim, g.eps, moe_dst, d.s);
            return true;
        }

        int tok_cnt[16] = {};
        struct WinItem {
            int dev_slot;
            int exp;
            int tok;
            int e_id;
            float w;
        };
        WinItem items[128];
        int max_slot = 0;
        for (int i = 0; i < NE; ++i) {
            const auto& re = plan[(size_t) i];
            const int k_in_t = tok_cnt[re.tok]++;
            const int e_id = re.tok * 8 + k_in_t;
            max_slot = std::max(max_slot, e_id);
            items[i] = {re.dev_slot, re.exp, re.tok, e_id, re.weight};
        }
        std::sort(items, items + NE, [](const WinItem& x, const WinItem& y) {
            if (x.dev_slot != y.dev_slot) return x.dev_slot < y.dev_slot;
            return x.e_id < y.e_id;
        });

        int ng = 0;
        int ne_max = 1;
        ph.grp_start[0] = 0;
        for (int i = 0; i < NE;) {
            int j = i + 1;
            while (j < NE && items[j].dev_slot == items[i].dev_slot) ++j;
            ph.grp_ptr[ng] = (unsigned long long) (d.exp_arena + (size_t) items[i].dev_slot * d.exp_slot_stride);
            ne_max = std::max(ne_max, j - i);
            for (int m = i; m < j; ++m) {
                ph.grp_ent[m] = items[m].e_id;
                ph.ent_exp[items[m].e_id] = items[m].exp;
                ph.ent_tok[items[m].e_id] = items[m].tok;
                ph.ent_w[items[m].e_id] = items[m].w;
            }
            ph.grp_start[++ng] = j;
            i = j;
        }
        ph.n_groups = ng;

        EG_CK(cudaMemcpyAsync(pd, &ph, sizeof(GpuMoEPlanHost), cudaMemcpyHostToDevice, d.s));
        a.grp_ptr = pd->grp_ptr;
        a.grp_start = pd->grp_start;
        a.grp_ent = pd->grp_ent;
        a.n_groups = &pd->n_groups;

        if (!iq::gate_up(a, ng, ne_max, d.s)) {
            err = "ergo: windowed iq::gate_up failed";
            return false;
        }
        k::quant_q8k(d.exp_h, (size_t) g.ff_exp, max_slot + 1, g.ff_exp, d.hq, d.hd, d.s);
        if (!iq::down(a, ng, ne_max, d.s)) {
            err = "ergo: windowed iq::down failed";
            return false;
        }
        k::expert_post_norm_accum_indexed(d.exp_part, pd->grp_ent, pd->ent_exp, pd->ent_tok,
                                          pd->ent_w, NE, d.layers[(size_t) layer].post_exp_norm, mb_T, g.dim,
                                          g.eps, moe_dst, d.s);
        return true;
    }

    bool load_profile_counts(const std::string& path, std::vector<std::vector<double>>& raw_cnt) {
        if (path.empty()) return false;
        std::ifstream f(path);
        if (!f) return false;
        bool any = false;
        for (std::string line; std::getline(f, line);) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line);
            int l = -1, e = -1;
            double cnt = 0.0;
            if ((is >> l >> e >> cnt) && l >= 1 && l < g.n_layers && e >= 0 && e < g.n_exp && cnt > 0.0) {
                raw_cnt[(size_t) l][(size_t) e] += cnt;
                any = true;
            }
        }
        return any;
    }

    bool load(const EngineOptions& o, std::string& err) {
        opt = o;
        rcfg.load_env();
        iq::set_persist(0);

        if (!pack.load(opt.pack_dir, err)) return false;
        if (!g.read(pack, err)) return false;

        tp = (int) opt.tp_gpus.size();
        if (tp != 1 && tp != 2) {
            err = "ergo: tp_gpus must contain 1 or 2 GPUs";
            return false;
        }
        opt.chunk = std::max(16, std::min(opt.chunk, 512));

        emb_tensor = pack.get("model.embed_tokens.weight");
        if (!emb_tensor) {
            err = "ergo: missing model.embed_tokens.weight";
            return false;
        }

        if (tp == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, opt.tp_gpus[0], opt.tp_gpus[1]);
            cudaDeviceCanAccessPeer(&can10, opt.tp_gpus[1], opt.tp_gpus[0]);
            if (can01 && can10) {
                cudaSetDevice(opt.tp_gpus[0]);
                cudaDeviceEnablePeerAccess(opt.tp_gpus[1], 0);
                cudaGetLastError();
                cudaSetDevice(opt.tp_gpus[1]);
                cudaDeviceEnablePeerAccess(opt.tp_gpus[0], 0);
                cudaGetLastError();
                p2p_ok = true;
            }
            infos.push_back(std::string("TP2 AllReduce: ") +
                            (p2p_ok ? "direct BAR1 P2P FP32 4-slot ring active" : "host-pinned fallback"));
        }

        std::vector<float> inv_f(g.hd / 2);
        k::rope_inv_freq(g.theta, g.hd, inv_f.data());

        router_bias.assign((size_t) g.n_layers, std::vector<float>((size_t) g.n_exp, 0.0f));
        post_exp_norm_h.assign((size_t) g.n_layers, {});
        exp_meta.assign((size_t) g.n_layers, {});
        prof_counts.assign((size_t) g.n_layers, std::vector<uint64_t>((size_t) g.n_exp, 0));

        for (int l = g.n_dense; l < g.n_layers; ++l) {
            const std::string P = "layers." + std::to_string(l) + ".";
            const Tensor* tb = pack.get(P + "moe.router_bias.weight");
            if (!tb || tb->bytes != (size_t) g.n_exp * 4) {
                err = "ergo: missing router bias on layer " + std::to_string(l);
                return false;
            }
            std::memcpy(router_bias[(size_t) l].data(), pack.data(*tb), tb->bytes);

            const Tensor* tpn = pack.get(P + "moe.post_exp_norm.weight");
            if (!tpn || tpn->bytes != (size_t) g.n_exp * g.dim * 4) {
                err = "ergo: missing post_exp_norm on layer " + std::to_string(l);
                return false;
            }
            post_exp_norm_h[(size_t) l].resize((size_t) g.n_exp * g.dim);
            std::memcpy(post_exp_norm_h[(size_t) l].data(), pack.data(*tpn), tpn->bytes);

            exp_meta[(size_t) l].resize((size_t) g.n_exp);
            for (int e = 0; e < g.n_exp; ++e) {
                const std::string ep = P + "experts." + std::to_string(e) + ".";
                const Tensor* tu = pack.get(ep + "up.weight");
                const Tensor* td = pack.get(ep + "down.weight");
                if (!tu || !td) {
                    err = "ergo: missing expert " + ep;
                    return false;
                }
                ExpertMeta& em = exp_meta[(size_t) l][(size_t) e];
                em.file_u = tu->file;
                em.off_u = tu->off;
                em.bytes_u = (uint32_t) tu->bytes;
                em.type_u = parse_ggml_type(tu->dtype);
                em.file_d = td->file;
                em.off_d = td->off;
                em.bytes_d = (uint32_t) td->bytes;
                em.type_d = parse_ggml_type(td->dtype);
            }
        }

        D.resize((size_t) tp);
        for (int di = 0; di < tp; ++di) {
            DevCtx& d = D[(size_t) di];
            d.id = opt.tp_gpus[(size_t) di];
            d.Hq_local = g.n_head / tp;
            d.Hkv_local = g.n_kv / tp;
            d.V_local = g.vocab / tp;
            d.V_offset = di * d.V_local;

            EG_CK(cudaSetDevice(d.id));
            EG_CK(cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking));
            EG_CK(cudaStreamCreateWithFlags(&d.s_aux, cudaStreamNonBlocking));
            EG_CB(cublasCreate(&d.blas));
            EG_CB(cublasSetStream(d.blas, d.s));
            EG_CK(cudaEventCreateWithFlags(&d.ev_sync, cudaEventDisableTiming));
            EG_CK(cudaEventCreateWithFlags(&d.ev_tap, cudaEventDisableTiming));
            EG_CK(cudaEventCreateWithFlags(&d.ev_xn_ready, cudaEventDisableTiming));
            EG_CK(cudaEventCreateWithFlags(&d.ev_xn_done, cudaEventDisableTiming));
            for (int s = 0; s < 4; ++s) {
                EG_CK(cudaEventCreateWithFlags(&d.ev_ar[s], cudaEventDisableTiming));
                EG_CK(cudaEventCreateWithFlags(&d.ev_ar_done[s], cudaEventDisableTiming));
            }
            for (int b = 0; b < 2; ++b) {
                EG_CK(cudaEventCreateWithFlags(&d.ev_ar_big[b], cudaEventDisableTiming));
            }

            if (!dalloc(d, d.inv_freq, inv_f.size(), err)) return false;
            EG_CK(cudaMemcpyAsync(d.inv_freq, inv_f.data(), inv_f.size() * 4, cudaMemcpyHostToDevice, d.s));

            if (!upload_f32_vec(d, "model.norm.weight", d.final_norm, (size_t) g.dim, err)) return false;
            if (!upload_gg_sharded(d, "lm_head.weight", g.vocab, g.dim, 1, di, tp, d.lm_head, err)) return false;

            d.layers.resize((size_t) g.n_layers);
            for (int l = 0; l < g.n_layers; ++l) {
                DevLayer& dl = d.layers[(size_t) l];
                dl.is_swa = g.is_swa[(size_t) l] != 0;
                dl.ring = dl.is_swa ? std::min(opt.max_ctx, std::max(2048, g.swa_win + opt.chunk)) : opt.max_ctx;
                const std::string P = "layers." + std::to_string(l) + ".";

                if (!upload_f32_vec(d, P + "attn_norm.weight", dl.attn_norm, (size_t) g.dim, err) ||
                    !upload_f32_vec(d, P + "post_attn_norm.weight", dl.post_attn_norm, (size_t) g.dim, err) ||
                    !upload_f32_vec(d, P + "attn_resid_scale.weight", dl.attn_resid_scale, (size_t) g.dim, err) ||
                    !upload_f32_vec(d, P + "attn.q_norm.weight", dl.q_norm, (size_t) g.hd, err) ||
                    !upload_f32_vec(d, P + "attn.k_norm.weight", dl.k_norm, (size_t) g.hd, err) ||
                    !upload_f32_vec(d, P + "ffn_norm.weight", dl.ffn_norm, (size_t) g.dim, err) ||
                    !upload_f32_vec(d, P + "post_ffn_norm.weight", dl.post_ffn_norm, (size_t) g.dim, err) ||
                    !upload_f32_vec(d, P + "ffn_resid_scale.weight", dl.ffn_resid_scale, (size_t) g.dim, err))
                    return false;

                if (!upload_gg_sharded(d, P + "attn.q_proj.weight", g.n_head * g.hd, g.dim, 1, di, tp, dl.q_proj, err) ||
                    !upload_gg_sharded(d, P + "attn.k_proj.weight", g.n_kv * g.hd, g.dim, 1, di, tp, dl.k_proj, err) ||
                    !upload_gg_sharded(d, P + "attn.v_proj.weight", g.n_kv * g.hd, g.dim, 1, di, tp, dl.v_proj, err) ||
                    !upload_gg_sharded(d, P + "attn.o_proj.weight", g.dim, g.n_head * g.hd, 2, di, tp, dl.o_proj, err))
                    return false;

                const size_t kv_elems = (size_t) dl.ring * d.Hkv_local * g.hd;
                if (!dalloc(d, dl.kc, kv_elems, err) || !dalloc(d, dl.vc, kv_elems, err)) return false;
                EG_CK(cudaMemsetAsync(dl.kc, 0, kv_elems * 2, d.s));
                EG_CK(cudaMemsetAsync(dl.vc, 0, kv_elems * 2, d.s));

                if (l < g.n_dense) {
                    if (!upload_gg_sharded(d, P + "mlp.up_proj.weight", g.ff_dense, g.dim, 1, di, tp, dl.dense_up, err) ||
                        !upload_gg_sharded(d, P + "mlp.down_proj.weight", g.dim, g.ff_dense, 2, di, tp, dl.dense_down, err))
                        return false;
                } else {
                    if (di == 0) {
                        if (!upload_f32_vec(d, P + "moe.gate.weight", dl.gate_w, (size_t) g.n_exp * g.dim, err))
                            return false;
                    }
                    if (!upload_f32_vec(d, P + "shared_expert.post_norm.weight", dl.post_shexp_norm, (size_t) g.dim, err) ||
                        !upload_f32_vec(d, P + "moe.post_exp_norm.weight", dl.post_exp_norm, (size_t) g.n_exp * g.dim, err) ||
                        !upload_gg_sharded(d, P + "shared_expert.up_proj.weight", g.ff_shared, g.dim, 1, di, tp, dl.shexp_up, err) ||
                        !upload_gg_sharded(d, P + "shared_expert.down_proj.weight", g.dim, g.ff_shared, 2, di, tp, dl.shexp_down, err))
                        return false;
                }
            }

            const int C = opt.chunk;
            const int n_win = (C + 15) / 16;
            const int maxK = std::max(g.dim, g.ff_dense / tp);
            const int mlp_w = std::max(g.ff_dense / tp, g.ff_shared / tp);

            if (!dalloc(d, d.h, (size_t) C * g.dim, err) ||
                !dalloc(d, d.xn, (size_t) C * g.dim, err) ||
                !dalloc(d, d.q, (size_t) C * d.Hq_local * g.hd, err) ||
                !dalloc(d, d.kk, (size_t) C * d.Hkv_local * g.hd, err) ||
                !dalloc(d, d.vv, (size_t) C * d.Hkv_local * g.hd, err) ||
                !dalloc(d, d.att, (size_t) C * d.Hq_local * g.hd, err) ||
                !dalloc(d, d.o_part, (size_t) C * g.dim, err) ||
                !dalloc(d, d.peer_rx, (size_t) 2 * C * g.dim, err) ||
                !dalloc(d, d.peer_tx, (size_t) 4 * 32 * g.dim, err) ||
                !dalloc(d, d.mlp_mid, (size_t) C * mlp_w, err) ||
                !dalloc(d, d.sh_moe_buf, (size_t) 2 * C * g.dim, err) ||
                !dalloc(d, d.logits, (size_t) 16 * d.V_local, err) ||
                !dalloc(d, d.attn_scratch, k::attn_scratch_floats(16, d.Hkv_local, 16, g.hd), err) ||
                !dalloc(d, d.x16, (size_t) C * maxK, err) ||
                !dalloc(d, d.x16_scale, (size_t) C, err) ||
                !dalloc(d, d.w16_band, (size_t) d.band_rows * maxK, err) ||
                !dalloc(d, d.xq, (size_t) 16 * maxK, err) ||
                !dalloc(d, d.xd, (size_t) 16 * (maxK / 32), err) ||
                !dalloc(d, d.xs, (size_t) 16 * (maxK / 32), err) ||
                !dalloc(d, d.hq, (size_t) 128 * g.ff_exp, err) ||
                !dalloc(d, d.hd, (size_t) 128 * (g.ff_exp / 32), err) ||
                !dalloc(d, d.exp_h, (size_t) 128 * g.ff_exp, err) ||
                !dalloc(d, d.exp_part, (size_t) 128 * g.dim, err) ||
                !dalloc(d, d.pos_dev, (size_t) C, err) ||
                !dalloc(d, d.extra_dev, 128, err) ||
                !dalloc(d, d.plan_dev, (size_t) n_win, err))
                return false;

            EG_CK(cudaMemsetAsync(d.exp_h, 0, (size_t) 128 * g.ff_exp * sizeof(float), d.s));
            EG_CK(cudaMemsetAsync(d.exp_part, 0, (size_t) 128 * g.dim * sizeof(float), d.s));

            if (di == 0) {
                if (!dalloc(d, d.cpu_moe_rx, (size_t) C * g.dim, err) ||
                    !dalloc(d, d.router_logits, (size_t) C * g.n_exp, err) ||
                    !dalloc(d, d.tap_dev, (size_t) C * g.dim, err))
                    return false;
            }

            EG_CK(cudaHostAlloc((void**) &d.plan_host, (size_t) n_win * sizeof(GpuMoEPlanHost), cudaHostAllocPortable));
            EG_CK(cudaHostAlloc((void**) &d.cand_pinned, 16 * sizeof(mm3::k::CandRow), cudaHostAllocMapped | cudaHostAllocPortable));

            {
                const float one = 1.0f, zero = 0.0f;
                cublasGemmEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, 256, 32, 256, &one, d.w16_band, CUDA_R_16F, 256,
                             d.x16, CUDA_R_16F, 256, &zero, d.o_part, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            EG_CK(cudaStreamSynchronize(d.s));
        }

        tap_index_of.assign((size_t) g.n_layers, -1);
        DraftGeo dg;
        if (opt.use_dspark && opt.draft_gpu >= 0 && dg.read(pack)) {
            dspark = std::make_unique<ErgoDspark>();
            auto emb_cb = [this](int tok_id, uint16_t* dst_bf16) {
                thread_local std::vector<float> row;
                if ((int) row.size() != g.dim) row.resize((size_t) g.dim);
                mm3::gg::host_row(emb_tensor->dtype, pack.data(*emb_tensor), g.dim, tok_id, row.data());
                for (int i = 0; i < g.dim; ++i) {
                    uint32_t u;
                    std::memcpy(&u, &row[(size_t) i], 4);
                    dst_bf16[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                }
            };
            const uint8_t* shared_head = (tp == 1 && opt.draft_gpu == D[0].id) ? D[0].lm_head.w : nullptr;
            if (!dspark->load(pack, opt.draft_gpu, opt.max_ctx, opt.chunk, shared_head, D[0].lm_head.type, emb_cb, err))
                return false;

            const auto& taps = dspark->geo().taps;
            for (size_t j = 0; j < taps.size(); ++j) {
                if (taps[j] >= 0 && taps[j] < g.n_layers) tap_index_of[(size_t) taps[j]] = (int) j;
            }
            infos.push_back("Ergo-dspark: " + std::to_string(dspark->vram_bytes() >> 20) + " MiB on CUDA" +
                            std::to_string(opt.draft_gpu) + " (block=" + std::to_string(dspark->geo().block) +
                            ", taps=1,16,31,46,61)");
        }

        size_t max_u = 0, max_d = 0;
        int dom_type_u = iq::kIQ2_S, dom_type_d = iq::kIQ2_S;
        for (int l = g.n_dense; l < g.n_layers; ++l) {
            for (int e = 0; e < g.n_exp; ++e) {
                max_u = std::max<size_t>(max_u, exp_meta[(size_t) l][(size_t) e].bytes_u);
                max_d = std::max<size_t>(max_d, exp_meta[(size_t) l][(size_t) e].bytes_d);
                dom_type_u = exp_meta[(size_t) l][(size_t) e].type_u;
                dom_type_d = exp_meta[(size_t) l][(size_t) e].type_d;
            }
        }
        const size_t off_d = align256(max_u);
        const size_t slot_stride = align256(off_d + max_d);

        for (int di = 0; di < tp; ++di) {
            DevCtx& d = D[(size_t) di];
            EG_CK(cudaSetDevice(d.id));
            size_t free_b = 0, total_b = 0;
            EG_CK(cudaMemGetInfo(&free_b, &total_b));
            const size_t reserve_b = (size_t) (opt.reserve_gb * (double) (1ULL << 30));
            const size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
            d.n_exp_slots = (int) (avail_b / slot_stride);
            d.exp_off_d = off_d;
            d.exp_slot_stride = slot_stride;
            d.exp_type_u = dom_type_u;
            d.exp_type_d = dom_type_d;
            if (d.n_exp_slots > 0) {
                if (!dalloc(d, d.exp_arena, (size_t) d.n_exp_slots * slot_stride, err)) return false;
            }
            infos.push_back("CUDA" + std::to_string(d.id) + ": backbone+KV+scratch=" +
                            std::to_string((d.used_bytes - (size_t) d.n_exp_slots * slot_stride) >> 20) +
                            " MiB, whole-expert VRAM slots=" + std::to_string(d.n_exp_slots) + " (" +
                            std::to_string(((size_t) d.n_exp_slots * slot_stride) >> 20) + " MiB)");
        }

        std::vector<std::vector<double>> raw_cnt((size_t) g.n_layers, std::vector<double>((size_t) g.n_exp, 0.0));
        const bool has_prof = load_profile_counts(opt.profile_in, raw_cnt);

        std::vector<std::vector<double>> prob((size_t) g.n_layers, std::vector<double>((size_t) g.n_exp, 0.0));
        std::vector<std::vector<int>> layer_order((size_t) g.n_layers);
        for (int l = g.n_dense; l < g.n_layers; ++l) {
            double lsum = 0.0;
            for (int e = 0; e < g.n_exp; ++e) lsum += raw_cnt[(size_t) l][(size_t) e];
            for (int e = 0; e < g.n_exp; ++e) {
                const float* nw = post_exp_norm_h[(size_t) l].data() + (size_t) e * g.dim;
                double e_l2 = 0.0;
                for (int i = 0; i < g.dim; i += 8) e_l2 += (double) nw[i] * (double) nw[i];
                const double tie = std::sqrt(e_l2) + 0.01 * router_bias[(size_t) l][(size_t) e];
                if (has_prof && lsum > 0.0) {
                    prob[(size_t) l][(size_t) e] =
                        0.96 * (raw_cnt[(size_t) l][(size_t) e] / lsum) + 0.04 * (1.0 / (double) g.n_exp) + 1e-8 * tie;
                } else {
                    prob[(size_t) l][(size_t) e] = (1.0 / (double) g.n_exp) + 1e-4 * tie;
                }
            }
            auto& ord = layer_order[(size_t) l];
            ord.resize((size_t) g.n_exp);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                if (prob[(size_t) l][(size_t) a] != prob[(size_t) l][(size_t) b])
                    return prob[(size_t) l][(size_t) a] > prob[(size_t) l][(size_t) b];
                return a < b;
            });
        }

        double early_w = 2.20;
        double mid_w = 1.45;
        int min_vram_per_layer = 16;
        if (const char* v = std::getenv("ERGO_EARLY_WEIGHT")) early_w = std::max(0.5, std::atof(v));
        if (const char* v = std::getenv("ERGO_MID_WEIGHT")) mid_w = std::max(0.5, std::atof(v));
        if (const char* v = std::getenv("ERGO_MIN_VRAM_PER_LAYER"))
            min_vram_per_layer = std::max(0, std::min(64, std::atoi(v)));

        auto layer_imp = [&](int l) -> double {
            if (l <= 6) return early_w;
            if (l <= 12) return mid_w;
            return 1.0;
        };

        for (int di = 0; di < 2; ++di)
            for (int l = 0; l < 64; ++l)
                for (int e = 0; e < 256; ++e) gpu_slot[di][l][e] = -1;

        int cur_slot[2] = {0, 0};
        int cap_slot[2] = {D[0].n_exp_slots, (tp == 2 ? D[1].n_exp_slots : 0)};
        int layer_vram_cnt[64] = {};
        std::vector<std::pair<int, int>> ram_candidates;
        ram_candidates.reserve((size_t) (g.n_layers * g.n_exp));

        struct VramSlice {
            int di;
            int file;
            uint64_t off;
            uint32_t bytes;
            uint8_t* dst;
        };
        std::vector<VramSlice> vram_slices;
        vram_slices.reserve((size_t) (cap_slot[0] + cap_slot[1]) * 2);

        auto try_place_vram = [&](int l, int e) -> bool {
            const ExpertMeta& em = exp_meta[(size_t) l][(size_t) e];
            int target_d = (tp == 2) ? ((layer_vram_cnt[l] + (l & 1)) & 1) : 0;
            if (cur_slot[target_d] >= cap_slot[target_d] && tp == 2 && cur_slot[1 - target_d] < cap_slot[1 - target_d]) {
                target_d = 1 - target_d;
            }
            if (em.type_u == D[(size_t) target_d].exp_type_u &&
                em.type_d == D[(size_t) target_d].exp_type_d &&
                cur_slot[target_d] < cap_slot[target_d]) {
                const int s_idx = cur_slot[target_d]++;
                gpu_slot[target_d][l][e] = s_idx;
                store.set_gpu_resident(l, e);
                layer_vram_cnt[l]++;

                DevCtx& d = D[(size_t) target_d];
                uint8_t* dst = d.exp_arena + (size_t) s_idx * d.exp_slot_stride;
                vram_slices.push_back({target_d, em.file_u, em.off_u, em.bytes_u, dst});
                vram_slices.push_back({target_d, em.file_d, em.off_d, em.bytes_d, dst + d.exp_off_d});
                return true;
            }
            return false;
        };

        struct PqItem {
            double gain;
            int l;
            int e;
        };
        std::vector<PqItem> pq;
        pq.reserve((size_t) (g.n_layers * g.n_exp));

        for (int rank = 0; rank < min_vram_per_layer && rank < g.n_exp; ++rank) {
            for (int l = g.n_dense; l < g.n_layers; ++l) {
                const int e = layer_order[(size_t) l][(size_t) rank];
                if (!try_place_vram(l, e)) {
                    pq.push_back({layer_imp(l) * prob[(size_t) l][(size_t) e], l, e});
                }
            }
        }

        for (int l = g.n_dense; l < g.n_layers; ++l) {
            const double wl = layer_imp(l);
            for (int rank = min_vram_per_layer; rank < g.n_exp; ++rank) {
                const int e = layer_order[(size_t) l][(size_t) rank];
                pq.push_back({wl * prob[(size_t) l][(size_t) e], l, e});
            }
        }
        std::sort(pq.begin(), pq.end(), [](const PqItem& a, const PqItem& b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            if (a.l != b.l) return a.l < b.l;
            return a.e < b.e;
        });

        for (const auto& item : pq) {
            if (!try_place_vram(item.l, item.e)) {
                ram_candidates.push_back({item.l, item.e});
            }
        }
        st.vram_experts_total = cur_slot[0] + cur_slot[1];

        std::sort(vram_slices.begin(), vram_slices.end(), [](const VramSlice& a, const VramSlice& b) {
            if (a.file != b.file) return a.file < b.file;
            return a.off < b.off;
        });

        if (!vram_slices.empty()) {
            const int n_up_th = 8;
            const size_t stage_cap = align256(std::max(max_u, max_d) + 8192);
            std::vector<uint8_t*> stage_bufs(n_up_th, nullptr);
            for (int ti = 0; ti < n_up_th; ++ti) {
                EG_CK(cudaHostAlloc((void**) &stage_bufs[(size_t) ti], stage_cap, cudaHostAllocPortable));
            }
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> copy_ok{true};
            std::mutex dev_mu[2];

            std::vector<std::thread> workers;
            for (int ti = 0; ti < n_up_th; ++ti) {
                workers.emplace_back([&, ti]() {
                    uint8_t* buf = stage_bufs[(size_t) ti];
                    for (;;) {
                        const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= vram_slices.size() || !copy_ok.load(std::memory_order_relaxed)) break;
                        const VramSlice& s = vram_slices[idx];
                        const int dfd = pack.direct_fds[(size_t) s.file];
                        const int bfd = pack.buf_fds[(size_t) s.file];
                        const uint64_t head = s.off & 4095ULL;
                        bool read_done = false;
                        if (dfd >= 0) {
                            const uint64_t a_off = s.off - head;
                            const size_t a_len = (head + s.bytes + 4095ULL) & ~4095ULL;
                            if (a_len <= stage_cap) {
                                size_t got = 0;
                                while (got < a_len) {
                                    const ssize_t r = pread(dfd, buf + got, a_len - got, (off_t) (a_off + got));
                                    if (r <= 0) break;
                                    got += (size_t) r;
                                }
                                if (got >= head + s.bytes) read_done = true;
                            }
                        }
                        uint8_t* src_ptr = buf + head;
                        if (!read_done) {
                            src_ptr = buf;
                            size_t got = 0;
                            while (got < s.bytes) {
                                const ssize_t r = pread(bfd, buf + got, s.bytes - got, (off_t) (s.off + got));
                                if (r <= 0) break;
                                got += (size_t) r;
                            }
                            if (got != s.bytes) {
                                copy_ok.store(false);
                                break;
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(dev_mu[s.di]);
                            cudaSetDevice(D[(size_t) s.di].id);
                            if (cudaMemcpy(s.dst, src_ptr, s.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                                copy_ok.store(false);
                                break;
                            }
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
            for (int ti = 0; ti < n_up_th; ++ti) cudaFreeHost(stage_bufs[(size_t) ti]);
            if (!copy_ok.load()) {
                err = "ergo: parallel VRAM expert upload failed";
                return false;
            }
        }

        pack.drop_page_cache();

        const int io_th = std::max(opt.io_threads, 12);
        if (!store.init(&pack, exp_meta, opt.ssd_cache_gb, io_th, err)) return false;
        st.ram_experts_cap = store.capacity();
        if ((int) ram_candidates.size() > st.ram_experts_cap) {
            ram_candidates.resize((size_t) st.ram_experts_cap);
        }
        const int preloaded = store.preload(ram_candidates);

        int min_v = 999, max_v = 0, early_warm_sum = 0, mid_warm_sum = 0;
        double prof_tot = 0.0, prof_vram = 0.0, prof_warm = 0.0;
        for (int l = g.n_dense; l < g.n_layers; ++l) {
            min_v = std::min(min_v, layer_vram_cnt[l]);
            max_v = std::max(max_v, layer_vram_cnt[l]);
            int lw = layer_vram_cnt[l];
            for (int e = 0; e < g.n_exp; ++e) {
                if (store.is_ram_resident(l, e)) ++lw;
                const double c = raw_cnt[(size_t) l][(size_t) e];
                prof_tot += c;
                if (store.is_gpu_resident(l, e)) {
                    prof_vram += c;
                    prof_warm += c;
                } else if (store.is_ram_resident(l, e)) {
                    prof_warm += c;
                }
            }
            if (l <= 6) early_warm_sum += lw;
            if (l >= 20 && l <= 40) mid_warm_sum += lw;
        }

        if (!cpu_lane.init(opt.cpu_threads, g.dim, g.ff_exp, g.eps, err)) return false;

        EG_CK(cudaHostAlloc((void**) &emb_pinned, (size_t) opt.chunk * g.dim * sizeof(float), cudaHostAllocPortable));
        EG_CK(cudaHostAlloc((void**) &router_pinned, (size_t) opt.chunk * g.n_exp * sizeof(float), cudaHostAllocPortable));
        EG_CK(cudaHostAlloc((void**) &xn_pinned, (size_t) opt.chunk * g.dim * sizeof(float), cudaHostAllocPortable));
        EG_CK(cudaHostAlloc((void**) &cpu_moe_pinned, (size_t) opt.chunk * g.dim * sizeof(float), cudaHostAllocPortable));
        if (tp == 2 && !p2p_ok) {
            for (int i = 0; i < 2; ++i) {
                EG_CK(cudaHostAlloc((void**) &ar_pinned[i], (size_t) 2 * opt.chunk * g.dim * sizeof(float), cudaHostAllocPortable));
            }
        }
        if (dspark) {
            EG_CK(cudaSetDevice(D[0].id));
            for (int j = 0; j < 5; ++j) {
                EG_CK(cudaHostAlloc((void**) &tap_pinned[j], (size_t) opt.chunk * g.dim * sizeof(float), cudaHostAllocPortable));
                EG_CK(cudaEventCreateWithFlags(&ev_tap_gpu[j], cudaEventDisableTiming));
                EG_CK(cudaEventCreateWithFlags(&ev_tap_host[j], cudaEventDisableTiming));
            }
        }

        pack.drop_page_cache();

        char pbuf[256];
        std::snprintf(pbuf, sizeof(pbuf),
                      "PQ Placement: VRAM=%d (per-layer %d..%d) + DDR4=%d/%d = %d/16128 warm | "
                      "L01..06 avg_warm=%.1f, L20..40 avg_warm=%.1f | est_hit VRAM=%.1f%% warm=%.1f%%",
                      st.vram_experts_total, min_v, max_v, preloaded, st.ram_experts_cap,
                      st.vram_experts_total + preloaded, early_warm_sum / 6.0, mid_warm_sum / 21.0,
                      prof_tot > 0.0 ? 100.0 * prof_vram / prof_tot : 0.0,
                      prof_tot > 0.0 ? 100.0 * prof_warm / prof_tot : 0.0);
        infos.push_back(pbuf);
        return true;
    }

    bool flush_dspark_chunk(int T, int pos0, bool* tap_sent, std::string& err) {
        if (!dspark) return true;
        const int NT = (int) dspark->geo().taps.size();
        for (int j = 0; j < NT; ++j) {
            if (!tap_sent[j]) {
                EG_CK(cudaSetDevice(D[0].id));
                EG_CK(cudaEventSynchronize(ev_tap_host[j]));
                if (!dspark->accept_tap(j, tap_pinned[j], T, err)) return false;
                tap_sent[j] = true;
            }
        }
        return dspark->finish_context(T, pos0, err);
    }

    bool run_chunk(const int* ids, int T, int pos0, bool emit_taps, bool defer_dspark_finish, int prefill_tail_from,
                   bool* tap_sent_out, std::string& err) {
        for (int t = 0; t < T; ++t) {
            if (!mm3::gg::host_row(emb_tensor->dtype, pack.data(*emb_tensor), g.dim, ids[t],
                                   emb_pinned + (size_t) t * g.dim)) {
                err = "ergo: embed_tokens host_row failed";
                return false;
            }
        }
        for (int di = 0; di < tp; ++di) {
            DevCtx& d = D[(size_t) di];
            EG_CK(cudaSetDevice(d.id));
            EG_CK(cudaMemcpyAsync(d.h, emb_pinned, (size_t) T * g.dim * sizeof(float), cudaMemcpyHostToDevice, d.s));
            k::fill_pos_iota(d.pos_dev, T, pos0, d.s);
        }

        const float attn_scale = 1.0f / std::sqrt((float) g.hd);
        LayerRoutePlan plan;
        bool tap_sent[8] = {};

        for (int l = 0; l < g.n_layers; ++l) {
            for (int di = 0; di < tp; ++di) {
                DevCtx& d = D[(size_t) di];
                DevLayer& dl = d.layers[(size_t) l];
                EG_CK(cudaSetDevice(d.id));
                k::rms_norm(d.h, dl.attn_norm, T, g.dim, g.eps, d.xn, nullptr, d.s);
                if (!run_qkv_gg(d, dl.q_proj, dl.k_proj, dl.v_proj, d.xn, T, d.q, d.kk, d.vv, err)) return false;
                const int rope_mode = dl.is_swa ? k::kRopeAdjacent : k::kRopeNone;
                k::qk_norm_rope(d.q, d.kk, d.vv, dl.q_norm, dl.k_norm, d.pos_dev, T, d.Hq_local, d.Hkv_local, g.hd,
                                rope_mode, d.inv_freq, g.eps, dl.kc, dl.vc, dl.ring, d.s, false);
                const int max_seen = pos0 + T;
                const int eff_keys = dl.is_swa ? std::min(max_seen, std::min(dl.ring, g.swa_win + T))
                                               : std::min(max_seen, dl.ring);
                k::gqa_attn(d.q, dl.kc, dl.vc, dl.ring, d.pos_dev, nullptr, 0, dl.is_swa ? g.swa_win : 0, true, T,
                            d.Hq_local, d.Hkv_local, attn_scale, d.att, d.attn_scratch, d.s, false, eff_keys);
                if (!run_gg(d, dl.o_proj, d.att, T, d.o_part, err)) return false;
            }
            if (!allreduce_tp2(D[0].o_part, tp == 2 ? D[1].o_part : nullptr, (size_t) T * g.dim, err)) return false;
            for (int di = 0; di < tp; ++di) {
                DevCtx& d = D[(size_t) di];
                DevLayer& dl = d.layers[(size_t) l];
                EG_CK(cudaSetDevice(d.id));
                k::post_norm_resid_scale(d.h, d.o_part, nullptr, dl.post_attn_norm, dl.attn_resid_scale, T, g.dim,
                                         g.eps, d.s);
            }

            if (l < g.n_dense) {
                for (int di = 0; di < tp; ++di) {
                    DevCtx& d = D[(size_t) di];
                    DevLayer& dl = d.layers[(size_t) l];
                    EG_CK(cudaSetDevice(d.id));
                    k::rms_norm(d.h, dl.ffn_norm, T, g.dim, g.eps, d.xn, nullptr, d.s);
                    if (!run_gg(d, dl.dense_up, d.xn, T, d.mlp_mid, err)) return false;
                    k::relu2(d.mlp_mid, (size_t) T * dl.dense_up.N, d.mlp_mid, nullptr, d.s);
                    if (!run_gg(d, dl.dense_down, d.mlp_mid, T, d.o_part, err)) return false;
                }
                if (!allreduce_tp2(D[0].o_part, tp == 2 ? D[1].o_part : nullptr, (size_t) T * g.dim, err)) return false;
                for (int di = 0; di < tp; ++di) {
                    DevCtx& d = D[(size_t) di];
                    DevLayer& dl = d.layers[(size_t) l];
                    EG_CK(cudaSetDevice(d.id));
                    k::post_norm_resid_scale(d.h, d.o_part, nullptr, dl.post_ffn_norm, dl.ffn_resid_scale, T, g.dim,
                                             g.eps, d.s);
                }
            } else {
                for (int di = 0; di < tp; ++di) {
                    DevCtx& d = D[(size_t) di];
                    DevLayer& dl = d.layers[(size_t) l];
                    EG_CK(cudaSetDevice(d.id));
                    k::rms_norm(d.h, dl.ffn_norm, T, g.dim, g.eps, d.xn, nullptr, d.s);
                }

                // Pre-stage `xn_pinned` asynchronously on `D[0].s_aux` for decode/spec windows (`T <= 16`)
                // while `rows_dot` + `shexp` + `route_layer` + `launch_gpu_experts` execute concurrently!
                {
                    DevCtx& d0 = D[0];
                    EG_CK(cudaSetDevice(d0.id));
                    EG_CK(cudaEventRecord(d0.ev_xn_ready, d0.s));
                    if (T <= 16) {
                        EG_CK(cudaStreamWaitEvent(d0.s_aux, d0.ev_xn_ready, 0));
                        EG_CK(cudaMemcpyAsync(xn_pinned, d0.xn, (size_t) T * g.dim * sizeof(float),
                                              cudaMemcpyDeviceToHost, d0.s_aux));
                        EG_CK(cudaEventRecord(d0.ev_xn_done, d0.s_aux));
                    }
                    mm3::k::rows_dot(d0.layers[(size_t) l].gate_w, g.n_exp, g.dim, d0.xn, T, d0.router_logits, d0.s);
                    EG_CK(cudaMemcpyAsync(router_pinned, d0.router_logits, (size_t) T * g.n_exp * sizeof(float),
                                          cudaMemcpyDeviceToHost, d0.s));
                    EG_CK(cudaEventRecord(d0.ev_sync, d0.s));
                }

                for (int di = 0; di < tp; ++di) {
                    DevCtx& d = D[(size_t) di];
                    DevLayer& dl = d.layers[(size_t) l];
                    EG_CK(cudaSetDevice(d.id));
                    float* shexp_dst = d.sh_moe_buf;
                    if (!run_gg(d, dl.shexp_up, d.xn, T, d.mlp_mid, err)) return false;
                    k::relu2(d.mlp_mid, (size_t) T * dl.shexp_up.N, d.mlp_mid, nullptr, d.s);
                    if (!run_gg(d, dl.shexp_down, d.mlp_mid, T, shexp_dst, err)) return false;
                }

                EG_CK(cudaEventSynchronize(D[0].ev_sync));

                uint64_t* p_cnt = (!opt.profile_out.empty()) ? prof_counts[(size_t) l].data() : nullptr;
                route_layer(l, router_pinned, T, router_bias[(size_t) l].data(), g.routed_scale, gpu_slot[0][l],
                            tp == 2 ? gpu_slot[1][l] : nullptr, &store, rcfg, plan, p_cnt, ids, prefill_tail_from);

                st.total_lookups += (uint64_t) T * g.k_exp;
                st.gpu_hits += (uint64_t) plan.n_gpu_hits;
                st.ram_hits += (uint64_t) plan.n_ram_hits;
                st.substituted += (uint64_t) plan.n_substituted;
                st.pruned += (uint64_t) plan.n_pruned;

                if (T <= 16) {
                    for (int di = 0; di < tp; ++di) {
                        float* moe_dst = D[(size_t) di].sh_moe_buf + (size_t) T * g.dim;
                        if (!launch_gpu_experts(di, l, 0, D[(size_t) di].xn, T, plan.gpu[di], moe_dst, err))
                            return false;
                    }
                } else {
                    std::vector<RouteEntry> sub_plan;
                    sub_plan.reserve(128);
                    for (int di = 0; di < tp; ++di) {
                        for (int t0 = 0, widx = 0; t0 < T; t0 += 16, ++widx) {
                            const int mb_T = std::min(16, T - t0);
                            sub_plan.clear();
                            for (const auto& re : plan.gpu[di]) {
                                if (re.tok >= t0 && re.tok < t0 + mb_T) {
                                    sub_plan.push_back({re.tok - t0, re.exp, re.dev_slot, re.weight});
                                }
                            }
                            float* moe_dst = D[(size_t) di].sh_moe_buf + (size_t) (T + t0) * g.dim;
                            if (!launch_gpu_experts(di, l, widx, D[(size_t) di].xn + (size_t) t0 * g.dim, mb_T,
                                                    sub_plan, moe_dst, err))
                                return false;
                        }
                    }
                }

                if (!plan.cpu.empty()) {
                    const double tc0 = eng_now_ms();
                    EG_CK(cudaSetDevice(D[0].id));
                    if (T <= 16) {
                        EG_CK(cudaEventSynchronize(D[0].ev_xn_done));
                    } else {
                        EG_CK(cudaStreamWaitEvent(D[0].s_aux, D[0].ev_xn_ready, 0));
                        EG_CK(cudaMemcpyAsync(xn_pinned, D[0].xn, (size_t) T * g.dim * sizeof(float),
                                              cudaMemcpyDeviceToHost, D[0].s_aux));
                        EG_CK(cudaEventRecord(D[0].ev_xn_done, D[0].s_aux));
                        EG_CK(cudaEventSynchronize(D[0].ev_xn_done));
                    }

                    int n_cold = 0;
                    const bool do_cache = opt.profile_out.empty();
                    if (!cpu_lane.run(l, xn_pinned, T, plan.cpu, post_exp_norm_h[(size_t) l].data(), &store,
                                      cpu_moe_pinned, n_cold, err, do_cache))
                        return false;
                    st.cold_loads += (uint64_t) n_cold;

                    EG_CK(cudaSetDevice(D[0].id));
                    EG_CK(cudaMemcpyAsync(D[0].cpu_moe_rx, cpu_moe_pinned, (size_t) T * g.dim * sizeof(float),
                                          cudaMemcpyHostToDevice, D[0].s));
                    k::add_inplace(D[0].sh_moe_buf + (size_t) T * g.dim, D[0].cpu_moe_rx, (size_t) T * g.dim, D[0].s);
                    st.cpu_ms += (eng_now_ms() - tc0);
                }

                if (!allreduce_tp2(D[0].sh_moe_buf, tp == 2 ? D[1].sh_moe_buf : nullptr, (size_t) 2 * T * g.dim, err))
                    return false;

                for (int di = 0; di < tp; ++di) {
                    DevCtx& d = D[(size_t) di];
                    DevLayer& dl = d.layers[(size_t) l];
                    EG_CK(cudaSetDevice(d.id));
                    float* shexp_sum = d.sh_moe_buf;
                    float* moe_sum = d.sh_moe_buf + (size_t) T * g.dim;
                    k::rms_norm_inplace(shexp_sum, dl.post_shexp_norm, T, g.dim, g.eps, d.s);
                    k::post_norm_resid_scale(d.h, moe_sum, shexp_sum, dl.post_ffn_norm, dl.ffn_resid_scale, T, g.dim,
                                             g.eps, d.s);
                }
            }

            if (emit_taps && dspark) {
                if (tap_index_of[(size_t) l] >= 0) {
                    const int j = tap_index_of[(size_t) l];
                    EG_CK(cudaSetDevice(D[0].id));
                    if (j > 0) {
                        EG_CK(cudaStreamWaitEvent(D[0].s, ev_tap_host[j - 1], 0));
                    }
                    EG_CK(cudaMemcpyAsync(D[0].tap_dev, D[0].h, (size_t) T * g.dim * sizeof(float),
                                          cudaMemcpyDeviceToDevice, D[0].s));
                    EG_CK(cudaEventRecord(ev_tap_gpu[j], D[0].s));
                    EG_CK(cudaStreamWaitEvent(D[0].s_aux, ev_tap_gpu[j], 0));
                    EG_CK(cudaMemcpyAsync(tap_pinned[j], D[0].tap_dev, (size_t) T * g.dim * sizeof(float),
                                          cudaMemcpyDeviceToHost, D[0].s_aux));
                    EG_CK(cudaEventRecord(ev_tap_host[j], D[0].s_aux));
                }

                const auto& taps = dspark->geo().taps;
                for (size_t tj = 0; tj < taps.size() && tj < 8; ++tj) {
                    if (!tap_sent[tj] && l == taps[tj] + 2) {
                        if (defer_dspark_finish && l == g.n_layers - 1) continue;
                        EG_CK(cudaSetDevice(D[0].id));
                        EG_CK(cudaEventSynchronize(ev_tap_host[tj]));
                        if (!dspark->accept_tap((int) tj, tap_pinned[tj], T, err)) return false;
                        tap_sent[tj] = true;
                    }
                }
            }
        }

        if (emit_taps && dspark) {
            if (defer_dspark_finish && tap_sent_out) {
                std::memcpy(tap_sent_out, tap_sent, sizeof(tap_sent));
            } else {
                if (!flush_dspark_chunk(T, pos0, tap_sent, err)) return false;
            }
        }
        return true;
    }

    bool forward(const int* ids, int n, int pos0, int want, const int* extra_ids, int n_extra,
                 std::vector<mm3::k::CandRow>& cands_out, float* full_logits_out, std::string& err,
                 std::function<bool(int)> on_chunk_progress) {
        if (n <= 0) return true;
        const double tf0 = eng_now_ms();
        const bool is_prefill = (want <= 1 && n > 1);
        want = std::max(0, std::min(want, std::min(n, 16)));

        bool last_tap_sent[8] = {};
        int last_chunk_T = 0;
        int last_chunk_pos0 = pos0;
        bool has_deferred_dspark = false;

        const int prefix_n = (is_prefill && want == 1 && n > 16) ? (n - 1) : n;
        int last_T = 0;

        for (int a = 0; a < prefix_n; a += opt.chunk) {
            const int T = std::min(opt.chunk, prefix_n - a);
            const bool is_final_call = (prefix_n == n) && (a + T == n);
            const bool emit_taps = (dspark != nullptr);
            const bool defer_dspark = (emit_taps && want > 0 && is_final_call);
            const int prefill_tail_from = is_prefill ? std::max(0, (n - 4) - a) : 999999;
            if (!run_chunk(ids + a, T, pos0 + a, emit_taps, defer_dspark, prefill_tail_from, last_tap_sent, err))
                return false;
            last_T = T;
            if (defer_dspark) {
                has_deferred_dspark = true;
                last_chunk_T = T;
                last_chunk_pos0 = pos0 + a;
            }
            if (on_chunk_progress && !on_chunk_progress(a + T)) {
                err = "cancelled";
                return false;
            }
        }

        if (prefix_n < n) {
            const int a = prefix_n;
            const int T = n - prefix_n;
            const bool emit_taps = (dspark != nullptr);
            const bool defer_dspark = (emit_taps && want > 0);
            for (int j = 0; j < 8; ++j) last_tap_sent[j] = false;
            if (!run_chunk(ids + a, T, pos0 + a, emit_taps, defer_dspark, 0, last_tap_sent, err))
                return false;
            last_T = T;
            if (defer_dspark) {
                has_deferred_dspark = true;
                last_chunk_T = T;
                last_chunk_pos0 = pos0 + a;
            }
            if (on_chunk_progress && !on_chunk_progress(n)) {
                err = "cancelled";
                return false;
            }
        }

        if (want == 0) {
            for (int di = 0; di < tp; ++di) {
                EG_CK(cudaSetDevice(D[(size_t) di].id));
                EG_CK(cudaStreamSynchronize(D[(size_t) di].s));
            }
            st.fwd_ms += (eng_now_ms() - tf0);
            st.fwd_steps++;
            return true;
        }
        const int row_off = last_T - want;
        n_extra = std::max(0, std::min(n_extra, mm3::k::kCandExtra));

        std::vector<int> ex_local[2];
        std::vector<int> ex_orig_idx[2];
        for (int i = 0; i < n_extra; ++i) {
            const int id = extra_ids[i];
            if (id < 0 || id >= g.vocab) continue;
            const int di = (tp == 2 && id >= D[1].V_offset) ? 1 : 0;
            ex_local[di].push_back(id - D[(size_t) di].V_offset);
            ex_orig_idx[di].push_back(i);
        }

        constexpr int kLocalTopK = 128;
        for (int di = 0; di < tp; ++di) {
            DevCtx& d = D[(size_t) di];
            EG_CK(cudaSetDevice(d.id));
            k::rms_norm(d.h + (size_t) row_off * g.dim, d.final_norm, want, g.dim, g.eps, d.xn, nullptr, d.s);
            if (!run_gg(d, d.lm_head, d.xn, want, d.logits, err)) return false;

            const int ne = (int) ex_local[di].size();
            if (ne > 0) {
                EG_CK(cudaMemcpyAsync(d.extra_dev, ex_local[di].data(), (size_t) ne * sizeof(int),
                                      cudaMemcpyHostToDevice, d.s));
            }
            mm3::k::topk_rows(d.logits, want, d.V_local, kLocalTopK, ne > 0 ? d.extra_dev : nullptr, ne,
                              d.cand_pinned, d.s);

            if (full_logits_out != nullptr) {
                for (int r = 0; r < want; ++r) {
                    EG_CK(cudaMemcpyAsync(full_logits_out + (size_t) r * g.vocab + d.V_offset,
                                          d.logits + (size_t) r * d.V_local, (size_t) d.V_local * sizeof(float),
                                          cudaMemcpyDeviceToHost, d.s));
                }
            }
        }

        // Overlap CUDA2 (`Ergo-dspark` 5-layer context pass) with CUDA0/CUDA1 layer 63 + `1.76 GB` `lm_head` + `topk_rows`!
        if (has_deferred_dspark) {
            if (!flush_dspark_chunk(last_chunk_T, last_chunk_pos0, last_tap_sent, err)) return false;
        }

        for (int di = 0; di < tp; ++di) {
            EG_CK(cudaSetDevice(D[(size_t) di].id));
            EG_CK(cudaStreamSynchronize(D[(size_t) di].s));
        }

        cands_out.resize((size_t) want);
        for (int r = 0; r < want; ++r) {
            mm3::k::CandRow& dst = cands_out[(size_t) r];
            for (int i = 0; i < n_extra; ++i) dst.ex[i] = -1e30f;

            struct Pair {
                int id;
                float v;
            };
            Pair merged[2 * kLocalTopK];
            int nm = 0;

            for (int di = 0; di < tp; ++di) {
                const mm3::k::CandRow& src = D[(size_t) di].cand_pinned[r];
                const int cnt = (src.n < 0) ? kLocalTopK : std::min(src.n, kLocalTopK);
                for (int j = 0; j < cnt; ++j) {
                    merged[nm++] = {src.id[j] + D[(size_t) di].V_offset, src.v[j]};
                }
                for (size_t j = 0; j < ex_orig_idx[di].size(); ++j) {
                    dst.ex[ex_orig_idx[di][j]] = src.ex[j];
                }
            }

            std::sort(merged, merged + nm, [](const Pair& a, const Pair& b) {
                if (a.v != b.v) return a.v > b.v;
                return a.id < b.id;
            });

            const int keep = std::min(nm, mm3::k::kCandCap);
            dst.n = keep;
            for (int j = 0; j < keep; ++j) {
                dst.id[j] = merged[j].id;
                dst.v[j] = merged[j].v;
            }
        }
        st.fwd_ms += (eng_now_ms() - tf0);
        st.fwd_steps++;
        return true;
    }

    bool save_profile(const std::string& path, std::string& err) const {
        std::ofstream f(path);
        if (!f) {
            err = "cannot write profile " + path;
            return false;
        }
        f << "# Strata-Ergo expert activation profile (layer expert count)\n";
        for (int l = g.n_dense; l < g.n_layers; ++l) {
            for (int e = 0; e < g.n_exp; ++e) {
                if (prof_counts[(size_t) l][(size_t) e] > 0) {
                    f << l << " " << e << " " << prof_counts[(size_t) l][(size_t) e] << "\n";
                }
            }
        }
        return true;
    }
};

ErgoEngine::ErgoEngine() : p_(std::make_unique<Impl>()) {}
ErgoEngine::~ErgoEngine() = default;

bool ErgoEngine::load(const EngineOptions& opt, std::string& err) { return p_->load(opt, err); }
const Geo& ErgoEngine::geo() const { return p_->g; }
int ErgoEngine::max_ctx() const { return p_->opt.max_ctx; }
int ErgoEngine::vocab() const { return p_->g.vocab; }
int ErgoEngine::bos() const { return p_->g.bos; }
int ErgoEngine::eos() const { return p_->g.eos; }
int ErgoEngine::eos_alt() const { return p_->g.eos_alt; }
bool ErgoEngine::has_dspark() const { return p_->dspark != nullptr; }
int ErgoEngine::draft_block() const { return p_->dspark ? p_->dspark->geo().block : 0; }
const std::vector<std::string>& ErgoEngine::info_lines() const { return p_->infos; }
EngineStats ErgoEngine::stats() const { return p_->st; }
RouterConfig& ErgoEngine::router_config() { return p_->rcfg; }
const RouterConfig& ErgoEngine::router_config() const { return p_->rcfg; }
void ErgoEngine::reset_decode_stats() {
    p_->st.total_lookups = 0;
    p_->st.gpu_hits = 0;
    p_->st.ram_hits = 0;
    p_->st.cold_loads = 0;
    p_->st.substituted = 0;
    p_->st.pruned = 0;
    p_->st.fwd_steps = 0;
    p_->st.fwd_ms = 0.0;
    p_->st.cpu_ms = 0.0;
    p_->st.dspark_ms = 0.0;
}
bool ErgoEngine::forward(const int* ids, int n, int pos0, int want, const int* extra_ids, int n_extra,
                         std::vector<mm3::k::CandRow>& cands_out, float* full_logits_out, std::string& err,
                         std::function<bool(int)> on_chunk_progress) {
    return p_->forward(ids, n, pos0, want, extra_ids, n_extra, cands_out, full_logits_out, err,
                       std::move(on_chunk_progress));
}
bool ErgoEngine::draft_propose(int anchor, int pos0, int n, std::vector<int>& drafts, std::vector<float>& confs,
                               const mm3::k::SampleArgs* sa, const float* u_draws,
                               std::vector<std::vector<std::pair<int, float>>>* q_out, std::string& err) {
    if (!p_->dspark) {
        err = "dspark not loaded";
        return false;
    }
    const double td0 = eng_now_ms();
    const bool ok = p_->dspark->propose(anchor, pos0, n, drafts, confs, sa, u_draws, q_out, err);
    p_->st.dspark_ms += (eng_now_ms() - td0);
    return ok;
}
bool ErgoEngine::save_profile(const std::string& path, std::string& err) const { return p_->save_profile(path, err); }

}  // namespace ergo
