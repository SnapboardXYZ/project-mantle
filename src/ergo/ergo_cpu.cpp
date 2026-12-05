// src/ergo/ergo_cpu.cpp - 8-core AVX2 DDR4 CPU Expert Lane + Strata v3.9d post_exp_norm-Safe Router.
#include "ergo_cpu.hpp"

#include "../ds4/ds4_gguf_cpu.hpp"
#include "../ds4/ds4_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ergo {

namespace {
size_t host_iq_row_bytes(int type, int k) {
    switch (type) {
        case 8:  return (size_t)(k / 32) * 34;    // Q8_0
        case 10: return (size_t)(k / 256) * 84;   // Q2_K
        case 11: return (size_t)(k / 256) * 110;  // Q3_K
        case 12: return (size_t)(k / 256) * 144;  // Q4_K
        case 13: return (size_t)(k / 256) * 176;  // Q5_K
        case 14: return (size_t)(k / 256) * 210;  // Q6_K
        case 16: return (size_t)(k / 256) * 66;   // IQ2_XXS
        case 17: return (size_t)(k / 256) * 74;   // IQ2_XS
        case 18: return (size_t)(k / 256) * 98;   // IQ3_XXS
        case 19: return (size_t)(k / 256) * 50;   // IQ1_S
        case 20: return (size_t)(k / 32) * 18;    // IQ4_NL
        case 21: return (size_t)(k / 256) * 110;  // IQ3_S
        case 22: return (size_t)(k / 256) * 82;   // IQ2_S
        case 23: return (size_t)(k / 256) * 136;  // IQ4_XS
        case 29: return (size_t)(k / 256) * 56;   // IQ1_M
        default: return 0;
    }
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif
}  // namespace

namespace ds_gg = strata::ds4::gguf;

void RouterConfig::load_env() {
    if (const char* v = std::getenv("ERGO_GPU_AFFINITY")) gpu_affinity = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_GPU_AFFINITY_LOW")) gpu_affinity_low = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_AFF_MIN_VRAM")) aff_min_vram = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("ERGO_RAM_AFFINITY")) ram_affinity = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_COLD_MODE")) {
        if (std::strcmp(v, "strata") == 0 || std::strcmp(v, "ctc") == 0 || std::strcmp(v, "3") == 0)
            cold_mode = kColdStrata;
        else if (std::strcmp(v, "sub") == 0 || std::strcmp(v, "substitute") == 0 || std::strcmp(v, "1") == 0)
            cold_mode = kColdSubstitute;
        else if (std::strcmp(v, "prune") == 0 || std::strcmp(v, "2") == 0)
            cold_mode = kColdPrune;
        else if (std::strcmp(v, "exact") == 0 || std::strcmp(v, "0") == 0)
            cold_mode = kColdExact;
    }
    if (const char* v = std::getenv("ERGO_SUB_KEEP")) sub_keep = std::max(0, std::min(8, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_RAM_KEEP")) ram_keep = std::max(0, std::min(8, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_EARLY_KEEP")) early_keep = std::max(0, std::min(8, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_MIN_KEEP")) min_keep = std::max(0, std::min(8, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_R0_RAM_SHARE")) r0_ram_share = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_VRAM_STRICT")) vram_strict = (std::atoi(v) != 0);
    if (const char* v = std::getenv("ERGO_EXACT_CTRL")) exact_ctrl = (std::atoi(v) != 0);
    if (const char* v = std::getenv("ERGO_SUB_KC")) sub_kc = std::max(8, std::min(64, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_DDR4_TOK_CAP")) ddr4_tok_cap = std::max(0, std::min(8, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_DDR4_LAYER_CAP")) ddr4_layer_cap = std::max(0, std::min(256, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_DDR4_MIN_SHARE")) ddr4_min_share = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_DDR4_HEAVY_SHARE")) ddr4_heavy_share = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_ALLOW_SUB")) allow_sub = (std::atoi(v) != 0);
    if (const char* v = std::getenv("ERGO_SUB_MIN_RATIO")) sub_min_ratio = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_SUB_MAX_DROP")) sub_max_drop = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_NORM_MODE")) norm_mode = std::atoi(v);
    if (const char* v = std::getenv("ERGO_L2_MAX_BOOST")) l2_max_boost = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_COLD_EXACT_W")) cold_exact_w = (float) std::atof(v);
    if (const char* v = std::getenv("ERGO_PREFETCH")) enable_prefetch = (std::atoi(v) != 0);
    if (const char* v = std::getenv("ERGO_COLD_MIN_K")) cold_min_k = std::max(1, std::min(8, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_COLD_MAX_SHARE")) cold_max_share = (float) std::atof(v);
}

void route_layer(int layer, const float* logits, int T, const float* router_bias, float routed_scale,
                 const int* gpu0_slot, const int* gpu1_slot, ExpertStore* store, const RouterConfig& cfg,
                 LayerRoutePlan& out, uint64_t* prof_counts, const int* tok_ids, int prefill_tail_from) {
    // `prefill_tail_from` marks the final 4 prompt tokens (`999999` during decode).
    out.gpu[0].clear();
    out.gpu[1].clear();
    out.cpu.clear();
    out.n_gpu_hits = 0;
    out.n_ram_hits = 0;
    out.n_cold_hits = 0;
    out.n_substituted = 0;
    out.n_pruned = 0;
    if (T <= 0) return;

    constexpr int E = 256;
    constexpr int K = 8;
    const int kc = std::max(K, std::min(64, cfg.sub_kc));
    const int eff_ram_keep = (layer <= 6) ? std::max(cfg.ram_keep, cfg.early_keep) : cfg.ram_keep;

    bool is_gpu[E];
    bool is_ram[E];
    int n_vram_avail = 0;
    int n_warm_avail = 0;
    for (int e = 0; e < E; ++e) {
        const bool g = (gpu0_slot && gpu0_slot[e] >= 0) || (gpu1_slot && gpu1_slot[e] >= 0);
        is_gpu[e] = g;
        if (g) ++n_vram_avail;
        is_ram[e] = (!g && store) ? store->is_ram_resident(layer, e) : false;
        if (g || is_ram[e]) ++n_warm_avail;
    }

    const float eff_gpu_aff = (cfg.gpu_affinity > 0.0f)
                                  ? ((n_vram_avail >= cfg.aff_min_vram)
                                         ? cfg.gpu_affinity
                                         : (cfg.gpu_affinity_low > 0.0f ? cfg.gpu_affinity_low
                                                                        : cfg.gpu_affinity * 0.30f))
                                  : 0.0f;

    auto emit_tok = [&](int t, const int* keep, int n_keep, const float* raw_s, float s_orig, float q2_orig) {
        float s_kept = 1e-20f;
        float q2_kept = 1e-24f;
        for (int k = 0; k < n_keep; ++k) {
            const float q = raw_s[keep[k]];
            s_kept += q;
            q2_kept += q * q;
        }
        float scale_all = routed_scale / s_orig;
        if (cfg.norm_mode == 3) {
            scale_all = routed_scale / s_kept;
            if (n_keep < K && s_orig > 1e-18f) {
                const float boost = std::min(cfg.l2_max_boost, std::max(1.0f, s_orig / s_kept));
                scale_all = (routed_scale * boost) / s_orig;
            }
        } else if (cfg.norm_mode == 2 && s_orig > 1e-18f) {
            const float target_l2 = routed_scale * std::sqrt(std::max(1e-24f, q2_orig)) / s_orig;
            const float raw_scale = target_l2 / std::sqrt(q2_kept);
            const float max_scale = (routed_scale * std::max(1.0f, cfg.l2_max_boost)) / s_orig;
            scale_all = std::min(raw_scale, max_scale);
        } else if (cfg.norm_mode == 1 && s_orig > 1e-18f) {
            const float boost = std::min(cfg.l2_max_boost, std::max(1.0f, s_orig / s_kept));
            scale_all = (routed_scale * boost) / s_orig;
        }

        for (int k = 0; k < n_keep; ++k) {
            const int e = keep[k];
            const float w = raw_s[e] * scale_all;
            if (gpu0_slot && gpu0_slot[e] >= 0) {
                out.gpu[0].push_back({t, e, gpu0_slot[e], w});
                out.n_gpu_hits++;
            } else if (gpu1_slot && gpu1_slot[e] >= 0) {
                out.gpu[1].push_back({t, e, gpu1_slot[e], w});
                out.n_gpu_hits++;
            } else {
                out.cpu.push_back({t, e, -1, w});
                if (is_ram[e]) out.n_ram_hits++;
                else out.n_cold_hits++;
            }
        }
    };

    // =========================================================================
    // Strata v3.9d post_exp_norm-Safe Forward-Cursor Router
    // =========================================================================
    if (cfg.cold_mode == kColdStrata && n_warm_avail >= K) {
        const bool apply_layer_cap = (T <= 16) && (cfg.ddr4_layer_cap > 0) && (cfg.ddr4_layer_cap < 64);
        const int eff_layer_cap = (layer <= 6) ? std::max(cfg.ddr4_layer_cap, cfg.early_keep * 2 + 1)
                                               : cfg.ddr4_layer_cap;
        bool layer_ram_used[E] = {};
        int layer_ram_cnt = 0;

        for (int t0 = 0; t0 < T; t0 += 16) {
            const int B = std::min(16, T - t0);
            float raw_all[16][E];
            float ub_all[16][E];
            int pick_all[16][64];
            int warm_ctrl_all[16][K];
            int tids_b[16];
            bool ctrl_tok[16] = {};
            float s_orig_all[16];
            float q2_orig_all[16];

            for (int b = 0; b < B; ++b) {
                const int t = t0 + b;
                const int tid = tok_ids ? tok_ids[t] : -1;
                const bool is_ctrl_boundary = (tid == 2) || (tid >= 7 && tid <= 11) || (tid == 247) || (tid == 248);
                tids_b[b] = tid;
                const bool is_prefill_tail = (t >= prefill_tail_from);
                ctrl_tok[b] = is_prefill_tail || (cfg.exact_ctrl && is_ctrl_boundary);

                const float* lg = logits + (size_t) t * E;
                float* raw_s = raw_all[b];
                float* ub_s = ub_all[b];
                float sel_s[E];

                for (int e = 0; e < E; ++e) {
                    const float s = 1.0f / (1.0f + std::exp(-lg[e]));
                    const float bi = router_bias ? router_bias[e] : 0.0f;
                    raw_s[e] = s;
                    ub_s[e] = s + bi;
                    // On <ctrl0..2> (tid 7..9, turn/thinking boundaries), avoid GPU-affinity skew so specialist rank order stays intact
                    float bonus = 0.0f;
                    if (!is_ctrl_boundary) {
                        if (is_gpu[e]) bonus = eff_gpu_aff;
                        else if (is_ram[e]) bonus = cfg.ram_affinity;
                    }
                    sel_s[e] = s + bi + bonus;
                }

                if (prof_counts) {
                    int p_top[K];
                    for (int k = 0; k < K; ++k) p_top[k] = -1;
                    for (int e = 0; e < E; ++e) {
                        const float sv = ub_s[e];
                        int pos = K;
                        while (pos > 0 && (p_top[pos - 1] < 0 || sv > ub_s[p_top[pos - 1]])) {
                            if (pos < K) p_top[pos] = p_top[pos - 1];
                            --pos;
                        }
                        if (pos < K) p_top[pos] = e;
                    }
                    for (int k = 0; k < K; ++k) {
                        if (p_top[k] >= 0) prof_counts[p_top[k]]++;
                    }
                }

                if (ctrl_tok[b]) {
                    int* wt = warm_ctrl_all[b];
                    for (int k = 0; k < K; ++k) wt[k] = -1;
                    for (int e = 0; e < E; ++e) {
                        if (!is_gpu[e] && !is_ram[e]) continue;
                        const float sv = ub_s[e];
                        int pos = K;
                        while (pos > 0 && (wt[pos - 1] < 0 || sv > ub_s[wt[pos - 1]])) {
                            if (pos < K) wt[pos] = wt[pos - 1];
                            --pos;
                        }
                        if (pos < K) wt[pos] = e;
                    }
                }

                int* pick = pick_all[b];
                for (int m = 0; m < kc; ++m) pick[m] = -1;
                for (int e = 0; e < E; ++e) {
                    const float sv = sel_s[e];
                    if (pick[kc - 1] >= 0 && sv <= sel_s[pick[kc - 1]]) continue;
                    int pos = kc;
                    while (pos > 0 && (pick[pos - 1] < 0 || sv > sel_s[pick[pos - 1]])) {
                        if (pos < kc) pick[pos] = pick[pos - 1];
                        --pos;
                    }
                    if (pos < kc) pick[pos] = e;
                }

                float s_orig = 1e-20f;
                float q2_orig = 1e-24f;
                for (int k = 0; k < K; ++k) {
                    const float q = raw_s[pick[k]];
                    s_orig += q;
                    q2_orig += q * q;
                }
                s_orig_all[b] = s_orig;
                q2_orig_all[b] = q2_orig;
            }

            for (int b = 0; b < B; ++b) {
                const int t = t0 + b;
                const float* raw_s = raw_all[b];
                const float* ub_s = ub_all[b];

                if (ctrl_tok[b]) {
                    const int* wt = warm_ctrl_all[b];
                    float s_wt = 1e-20f;
                    float q2_wt = 1e-24f;
                    for (int k = 0; k < K; ++k) {
                        const float q = raw_s[wt[k]];
                        s_wt += q;
                        q2_wt += q * q;
                    }
                    emit_tok(t, wt, K, raw_s, s_wt, q2_wt);
                    continue;
                }

                const int* pick = pick_all[b];
                const float s_orig = s_orig_all[b];
                const float q2_orig = q2_orig_all[b];
                const bool is_ctrl_boundary = (tids_b[b] == 2) || (tids_b[b] >= 7 && tids_b[b] <= 11) || (tids_b[b] == 247) || (tids_b[b] == 248);

                // Token-ID intrinsic boundary protection on <ctrl2> (`tid == 9`, end-of-thinking):
                const int tok_ram_keep = eff_ram_keep;
                const int tok_min_keep = is_ctrl_boundary ? std::max(cfg.min_keep, 5) : cfg.min_keep;

                bool used[E] = {};
                for (int k = 0; k < K; ++k) used[pick[k]] = true;

                int keep[K];
                int n_keep = 0;
                int tok_ram_kept = 0;
                int cur_gpu = K;
                int cur_warm = K;

                auto can_take_ram = [&](int e, float share) -> bool {
                    if (tok_ram_kept >= cfg.ddr4_tok_cap) return false;
                    if (!apply_layer_cap || is_ctrl_boundary || layer_ram_used[e]) return true;
                    if (layer_ram_cnt < eff_layer_cap) return true;
                    return (cfg.ddr4_heavy_share > 0.0f && share >= cfg.ddr4_heavy_share);
                };

                auto mark_ram_kept = [&](int e) {
                    if (is_ram[e]) {
                        ++tok_ram_kept;
                        if (!layer_ram_used[e]) {
                            layer_ram_used[e] = true;
                            ++layer_ram_cnt;
                        }
                    }
                };

                auto find_gpu_sub = [&](int orig_e, float max_drop) -> int {
                    while (cur_gpu < kc) {
                        const int c = pick[cur_gpu];
                        if (c < 0 || used[c] || !is_gpu[c]) {
                            ++cur_gpu;
                            continue;
                        }
                        if (max_drop < 9.0f && ub_s[c] < ub_s[orig_e] - max_drop) return -1;
                        if (cfg.sub_min_ratio > 0.0f && raw_s[c] < raw_s[orig_e] * cfg.sub_min_ratio) {
                            for (int idx = cur_gpu + 1; idx < kc; ++idx) {
                                const int c2 = pick[idx];
                                if (c2 < 0 || used[c2] || !is_gpu[c2]) continue;
                                if (max_drop < 9.0f && ub_s[c2] < ub_s[orig_e] - max_drop) break;
                                if (raw_s[c2] >= raw_s[orig_e] * cfg.sub_min_ratio) return c2;
                            }
                            return -1;
                        }
                        ++cur_gpu;
                        return c;
                    }
                    return -1;
                };

                auto find_warm_sub = [&](int orig_e, float max_drop, bool unrestricted_fallback, float orig_share) -> int {
                    while (cur_warm < kc) {
                        const int c0 = pick[cur_warm];
                        if (c0 < 0 || used[c0] || (!is_gpu[c0] && !is_ram[c0])) {
                            ++cur_warm;
                            continue;
                        }
                        break;
                    }
                    for (int idx = cur_warm; idx < kc; ++idx) {
                        const int c = pick[idx];
                        if (c < 0 || used[c] || (!is_gpu[c] && !is_ram[c])) continue;
                        if (is_ram[c] && !can_take_ram(c, orig_share)) continue;
                        if (cfg.sub_min_ratio > 0.0f && raw_s[c] < raw_s[orig_e] * cfg.sub_min_ratio) continue;
                        if (!unrestricted_fallback && max_drop < 9.0f && ub_s[c] < ub_s[orig_e] - max_drop) continue;
                        if (idx == cur_warm) ++cur_warm;
                        return c;
                    }
                    if (!unrestricted_fallback) return -1;
                    int best_c = -1;
                    float best_u = -1e30f;
                    for (int c = 0; c < E; ++c) {
                        if (!used[c] && (is_gpu[c] || (is_ram[c] && can_take_ram(c, orig_share))) && ub_s[c] > best_u) {
                            best_u = ub_s[c];
                            best_c = c;
                        }
                    }
                    return best_c;
                };

                const float r0_thresh = (layer <= 6) ? (cfg.r0_ram_share * 0.85f) : cfg.r0_ram_share;
                const bool allow_unrestricted = (cfg.min_keep >= K) && (cfg.sub_max_drop >= 9.0f);

                for (int r = 0; r < K; ++r) {
                    const int e = pick[r];
                    const float share = raw_s[e] / s_orig;

                    // 1. Already in GPU VRAM -> always exact at 1,800 GB/s HBM2!
                    if (is_gpu[e]) {
                        keep[n_keep++] = e;
                        continue;
                    }

                    int rem_gpu = 0;
                    for (int j = r + 1; j < K; ++j) {
                        if (is_gpu[pick[j]]) ++rem_gpu;
                    }

                    const bool want_ram_here =
                        can_take_ram(e, share) &&
                        ((r < tok_ram_keep) ||
                         (r == 0 && cfg.r0_ram_share > 0.0f && share >= r0_thresh) ||
                         (!cfg.allow_sub));

                    // 2. Explicit DDR4 specialist (`r < tok_ram_keep` or heavy Rank-0 specialist)
                    if (is_ram[e] && want_ram_here) {
                        keep[n_keep++] = e;
                        mark_ram_kept(e);
                        continue;
                    }

                    // 3. Explicit cold NVMe->DDR4 fetch (disabled when sub_keep == 0)
                    if (!is_ram[e] && (r < cfg.sub_keep) && (share >= cfg.cold_exact_w)) {
                        keep[n_keep++] = e;
                        continue;
                    }

                    // 4. Heavy cold Rank-0/boundary specialist -> check closest warm (`VRAM` or `DDR4`) substitute first
                    if (!is_ram[e] && (r == 0 || (is_ctrl_boundary && r < tok_ram_keep)) && want_ram_here) {
                        const int cw = find_warm_sub(e, cfg.sub_max_drop + 0.12f, allow_unrestricted, share);
                        if (cw >= 0) {
                            used[cw] = true;
                            mark_ram_kept(cw);
                            keep[n_keep++] = cw;
                            out.n_substituted++;
                            continue;
                        }
                    }

                    // 5. Try genuinely activated VRAM substitute in `pick[8..kc-1]` within `sub_max_drop`
                    if (cfg.allow_sub && n_vram_avail > 0) {
                        const int cg = find_gpu_sub(e, cfg.sub_max_drop);
                        if (cg >= 0) {
                            used[cg] = true;
                            keep[n_keep++] = cg;
                            out.n_substituted++;
                            continue;
                        }
                    }

                    // 6. No VRAM expert within `sub_max_drop`: keep DDR4 expert if needed for `tok_min_keep`, else prune cleanly
                    if ((!cfg.vram_strict || (n_keep + rem_gpu) < tok_min_keep) && can_take_ram(e, share)) {
                        if (is_ram[e]) {
                            keep[n_keep++] = e;
                            mark_ram_kept(e);
                            continue;
                        }
                        const int cw = find_warm_sub(e, cfg.sub_max_drop + 0.10f, allow_unrestricted, share);
                        if (cw >= 0) {
                            used[cw] = true;
                            mark_ram_kept(cw);
                            keep[n_keep++] = cw;
                            out.n_substituted++;
                            continue;
                        }
                    }

                    out.n_pruned++;
                }

                if (n_keep == 0) {
                    int best_e = -1;
                    float best_u = -1e30f;
                    for (int e = 0; e < E; ++e) {
                        const bool ok = (cfg.vram_strict && n_vram_avail > 0) ? is_gpu[e] : (is_gpu[e] || is_ram[e]);
                        if (ok && ub_s[e] > best_u) {
                            best_u = ub_s[e];
                            best_e = e;
                        }
                    }
                    if (best_e < 0) best_e = pick[0];
                    keep[n_keep++] = best_e;
                }

                emit_tok(t, keep, n_keep, raw_s, s_orig, q2_orig);
            }
        }
        return;
    }

    // Exact / Legacy modes (`kColdExact`, `kColdPrune`, `kColdSubstitute`)
    float raw_s[E];
    float ub_s[E];
    float sel_s[E];

    for (int t = 0; t < T; ++t) {
        const float* lg = logits + (size_t) t * E;
        for (int e = 0; e < E; ++e) {
            const float s = 1.0f / (1.0f + std::exp(-lg[e]));
            const float b = router_bias ? router_bias[e] : 0.0f;
            raw_s[e] = s;
            ub_s[e] = s + b;
            float bonus = 0.0f;
            if (is_gpu[e]) bonus = eff_gpu_aff;
            else if (is_ram[e]) bonus = cfg.ram_affinity;
            sel_s[e] = s + b + bonus;
        }

        if (prof_counts) {
            int p_top[K];
            for (int k = 0; k < K; ++k) p_top[k] = -1;
            for (int e = 0; e < E; ++e) {
                const float sv = ub_s[e];
                int pos = K;
                while (pos > 0 && (p_top[pos - 1] < 0 || sv > ub_s[p_top[pos - 1]])) {
                    if (pos < K) p_top[pos] = p_top[pos - 1];
                    --pos;
                }
                if (pos < K) p_top[pos] = e;
            }
            for (int k = 0; k < K; ++k) {
                if (p_top[k] >= 0) prof_counts[p_top[k]]++;
            }
        }

        int orig_top[K];
        for (int k = 0; k < K; ++k) orig_top[k] = -1;
        for (int e = 0; e < E; ++e) {
            const float sv = (cfg.cold_mode == kColdExact) ? ub_s[e] : sel_s[e];
            int pos = K;
            while (pos > 0 &&
                   (orig_top[pos - 1] < 0 ||
                    sv > ((cfg.cold_mode == kColdExact) ? ub_s[orig_top[pos - 1]] : sel_s[orig_top[pos - 1]]))) {
                if (pos < K) orig_top[pos] = orig_top[pos - 1];
                --pos;
            }
            if (pos < K) orig_top[pos] = e;
        }

        float s_orig = 1e-20f;
        float q2_orig = 1e-24f;
        for (int k = 0; k < K; ++k) {
            const float q = raw_s[orig_top[k]];
            s_orig += q;
            q2_orig += q * q;
        }

        int keep[K];
        int n_keep = 0;

        if (cfg.cold_mode == kColdExact) {
            for (int k = 0; k < K; ++k) keep[k] = orig_top[k];
            n_keep = K;
        } else {
            for (int k = 0; k < K; ++k) {
                const int e = orig_top[k];
                if (is_gpu[e] || is_ram[e]) keep[n_keep++] = e;
                else out.n_pruned++;
            }
            if (n_keep == 0) keep[n_keep++] = orig_top[0];
        }

        emit_tok(t, keep, n_keep, raw_s, s_orig, q2_orig);
    }
}

struct CpuExpertLane::Impl {
    int dim = 8192;
    int n_ff = 4096;
    float eps = 1e-12f;
    int total_threads = 8;
    std::unique_ptr<strata::ds4::Pool> pool;

    std::vector<uint8_t> act_u_buf;
    std::vector<uint8_t> act_d_buf;
    std::vector<float> ff_buf;
    std::vector<float> dn_buf;

    std::vector<int> u_exps;
    std::vector<int> grp_starts;
    std::vector<int> grp_ents;
    std::vector<SlotView> views;
    std::vector<int> active_toks;
    std::vector<uint8_t> tok_seen;
};

CpuExpertLane::CpuExpertLane() : p_(std::make_unique<Impl>()) {}
CpuExpertLane::~CpuExpertLane() = default;

int CpuExpertLane::num_threads() const { return p_->total_threads; }

bool CpuExpertLane::init(int n_threads, int dim, int n_ff, float eps, std::string& err) {
    if (n_threads <= 0) {
        const int hw = (int) std::thread::hardware_concurrency();
        n_threads = hw > 0 ? std::min(hw, 16) : 8;
    }
    p_->total_threads = std::max(1, n_threads);
    p_->dim = dim;
    p_->n_ff = n_ff;
    p_->eps = eps;

    ds_gg::IqCpu fmt{};
    if (!ds_gg::iq_cpu_fmt(22, 22, dim, n_ff, fmt, err)) {
        return false;
    }
    p_->pool = std::make_unique<strata::ds4::Pool>(std::max(0, p_->total_threads - 1), std::vector<int>{}, 2500);
    p_->u_exps.reserve(256);
    p_->grp_starts.reserve(257);
    p_->grp_ents.reserve(512);
    p_->views.reserve(256);
    p_->active_toks.reserve(256);
    return true;
}

bool CpuExpertLane::run(int layer, const float* x_in, int T, const std::vector<RouteEntry>& entries,
                        const float* post_exp_norm, ExpertStore* store, float* y_out, int& n_cold_loads,
                        std::string& err, bool cache_cold) {
    const int D = p_->dim;
    const int F = p_->n_ff;
    n_cold_loads = 0;
    if (entries.empty()) {
        std::memset(y_out, 0, (size_t) T * (size_t) D * sizeof(float));
        return true;
    }

    const int NE = (int) entries.size();

    int exp_cnt[256] = {};
    int exp_to_grp[256];
    std::fill(std::begin(exp_to_grp), std::end(exp_to_grp), -1);
    p_->u_exps.clear();
    for (int i = 0; i < NE; ++i) {
        const int e = entries[(size_t) i].exp;
        if (exp_to_grp[e] < 0) {
            exp_to_grp[e] = (int) p_->u_exps.size();
            p_->u_exps.push_back(e);
        }
        exp_cnt[exp_to_grp[e]]++;
    }

    const int G = (int) p_->u_exps.size();
    p_->grp_starts.resize((size_t) (G + 1));
    p_->grp_starts[0] = 0;
    int grp_cur[256];
    for (int g = 0; g < G; ++g) {
        grp_cur[g] = p_->grp_starts[(size_t) g];
        p_->grp_starts[(size_t) (g + 1)] = grp_cur[g] + exp_cnt[g];
    }
    p_->grp_ents.resize((size_t) NE);
    for (int i = 0; i < NE; ++i) {
        const int g = exp_to_grp[entries[(size_t) i].exp];
        p_->grp_ents[(size_t) (grp_cur[g]++)] = i;
    }

    p_->views.resize((size_t) G);
    store->pin_batch(layer, p_->u_exps.data(), G, p_->views.data(), n_cold_loads, cache_cold);

    const int type_u0 = p_->views[0].type_u;
    const int type_d0 = p_->views[0].type_d;
    ds_gg::IqCpu fmt{};
    if (!ds_gg::iq_cpu_fmt(type_u0, type_d0, D, F, fmt, err)) {
        store->unpin_batch(p_->views.data(), G);
        return false;
    }

    if (p_->act_u_buf.size() < (size_t) T * fmt.act_bytes) p_->act_u_buf.resize((size_t) T * fmt.act_bytes);
    if (p_->act_d_buf.size() < (size_t) NE * fmt.h_bytes) p_->act_d_buf.resize((size_t) NE * fmt.h_bytes);
    if (p_->ff_buf.size() < (size_t) NE * (size_t) F) p_->ff_buf.resize((size_t) NE * (size_t) F);
    if (p_->dn_buf.size() < (size_t) NE * (size_t) D) p_->dn_buf.resize((size_t) NE * (size_t) D);

    p_->active_toks.clear();
    p_->tok_seen.assign((size_t) T, 0);
    for (const auto& re : entries) {
        if (!p_->tok_seen[(size_t) re.tok]) {
            p_->tok_seen[(size_t) re.tok] = 1;
            p_->active_toks.push_back(re.tok);
        }
    }

    const int n_act_toks = (int) p_->active_toks.size();
    if (n_act_toks <= 2) {
        for (int idx = 0; idx < n_act_toks; ++idx) {
            const int t = p_->active_toks[(size_t) idx];
            ds_gg::iq_cpu_quant(fmt.gu_act, x_in + (size_t) t * D, D, p_->act_u_buf.data() + (size_t) t * fmt.act_bytes);
        }
    } else {
        p_->pool->run(n_act_toks, [&](int idx) {
            const int t = p_->active_toks[(size_t) idx];
            ds_gg::iq_cpu_quant(fmt.gu_act, x_in + (size_t) t * D, D, p_->act_u_buf.data() + (size_t) t * fmt.act_bytes);
        });
    }

    const int up_tile = (G <= 3) ? 256 : 512;
    const int n_up_tiles = (F + up_tile - 1) / up_tile;
    const bool fused_hq = (F % 256 == 0) && (up_tile % 256 == 0) && (fmt.h_bytes % (size_t) (F / 256) == 0);
    const size_t hq_blk256 = fused_hq ? (fmt.h_bytes / (size_t) (F / 256)) : 0;

    p_->pool->run(G * n_up_tiles, [&](int job) {
        const int g = job / n_up_tiles;
        const int tile = job % n_up_tiles;
        const int r0 = tile * up_tile;
        const int r1 = std::min(F, r0 + up_tile);
        const SlotView& sv = p_->views[(size_t) g];
        const size_t rb_u = host_iq_row_bytes(sv.type_u, D);
        const int e_beg = p_->grp_starts[(size_t) g];
        const int total_nt = p_->grp_starts[(size_t) (g + 1)] - e_beg;

        for (int c0 = 0; c0 < total_nt; c0 += ds_gg::kMxCpuMaxN) {
            const int nt = std::min(ds_gg::kMxCpuMaxN, total_nt - c0);
            const void* act_ptrs[ds_gg::kMxCpuMaxN];
            float* out_ptrs[ds_gg::kMxCpuMaxN];
            int eis[ds_gg::kMxCpuMaxN];
            for (int i = 0; i < nt; ++i) {
                const int ei = p_->grp_ents[(size_t) (e_beg + c0 + i)];
                eis[i] = ei;
                const int tok = entries[(size_t) ei].tok;
                act_ptrs[i] = p_->act_u_buf.data() + (size_t) tok * fmt.act_bytes;
                out_ptrs[i] = p_->ff_buf.data() + (size_t) ei * F;
            }
            ds_gg::iq_cpu_rows(sv.type_u, sv.up, rb_u, D, act_ptrs, nt, out_ptrs, r0, r1);
            for (int i = 0; i < nt; ++i) {
                float* __restrict__ row = out_ptrs[i];
                for (int r = r0; r < r1; ++r) {
                    const float m = row[r] > 0.0f ? row[r] : 0.0f;
                    row[r] = m * m;
                }
                if (fused_hq && ((r1 - r0) % 256 == 0)) {
                    ds_gg::iq_cpu_quant(fmt.d_act, row + r0, r1 - r0,
                                        p_->act_d_buf.data() + (size_t) eis[i] * fmt.h_bytes +
                                            (size_t) (r0 / 256) * hq_blk256);
                }
            }
        }
    });

    if (!fused_hq || (F % up_tile != 0)) {
        if (NE <= 4) {
            for (int ei = 0; ei < NE; ++ei) {
                ds_gg::iq_cpu_quant(fmt.d_act, p_->ff_buf.data() + (size_t) ei * F, F,
                                    p_->act_d_buf.data() + (size_t) ei * fmt.h_bytes);
            }
        } else {
            p_->pool->run(NE, [&](int ei) {
                ds_gg::iq_cpu_quant(fmt.d_act, p_->ff_buf.data() + (size_t) ei * F, F,
                                    p_->act_d_buf.data() + (size_t) ei * fmt.h_bytes);
            });
        }
    }

    const int dn_tile = (G == 1) ? 256 : ((G <= 3) ? 512 : 1024);
    const int n_dn_tiles = (D + dn_tile - 1) / dn_tile;
    p_->pool->run(G * n_dn_tiles, [&](int job) {
        const int g = job / n_dn_tiles;
        const int tile = job % n_dn_tiles;
        const int r0 = tile * dn_tile;
        const int r1 = std::min(D, r0 + dn_tile);
        const SlotView& sv = p_->views[(size_t) g];
        const size_t rb_d = host_iq_row_bytes(sv.type_d, F);
        const int e_beg = p_->grp_starts[(size_t) g];
        const int total_nt = p_->grp_starts[(size_t) (g + 1)] - e_beg;

        for (int c0 = 0; c0 < total_nt; c0 += ds_gg::kMxCpuMaxN) {
            const int nt = std::min(ds_gg::kMxCpuMaxN, total_nt - c0);
            const void* hq_ptrs[ds_gg::kMxCpuMaxN];
            float* out_ptrs[ds_gg::kMxCpuMaxN];
            for (int i = 0; i < nt; ++i) {
                const int ei = p_->grp_ents[(size_t) (e_beg + c0 + i)];
                hq_ptrs[i] = p_->act_d_buf.data() + (size_t) ei * fmt.h_bytes;
                out_ptrs[i] = p_->dn_buf.data() + (size_t) ei * D;
            }
            ds_gg::iq_cpu_rows(sv.type_d, sv.down, rb_d, F, hq_ptrs, nt, out_ptrs, r0, r1);
        }
    });

    store->unpin_batch(p_->views.data(), G);

    auto norm_scale_of = [&](const float* __restrict__ row, float weight) -> float {
        float ss = 0.0f;
#if defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 15 < D; d += 16) {
            __m256 v0 = _mm256_loadu_ps(row + d);
            __m256 v1 = _mm256_loadu_ps(row + d + 8);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        ss = hsum256_ps(_mm256_add_ps(acc0, acc1));
        for (; d < D; ++d) ss += row[d] * row[d];
#else
        for (int d = 0; d < D; ++d) ss += row[d] * row[d];
#endif
        return (1.0f / std::sqrt(ss / (float) D + p_->eps)) * weight;
    };

    if (NE == 1) {
        const int tok0 = entries[0].tok;
        for (int t = 0; t < T; ++t) {
            if (t != tok0) std::memset(y_out + (size_t) t * D, 0, (size_t) D * sizeof(float));
        }
        const float* __restrict__ src = p_->dn_buf.data();
        const float sc = norm_scale_of(src, entries[0].weight);
        const float* __restrict__ nw = post_exp_norm + (size_t) entries[0].exp * D;
        float* __restrict__ dst = y_out + (size_t) tok0 * D;
#if defined(__AVX2__)
        const __m256 vsc = _mm256_set1_ps(sc);
        int d = 0;
        for (; d + 7 < D; d += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + d), vsc);
            _mm256_storeu_ps(dst + d, _mm256_mul_ps(v, _mm256_loadu_ps(nw + d)));
        }
        for (; d < D; ++d) dst[d] = src[d] * sc * nw[d];
#else
        for (int d = 0; d < D; ++d) dst[d] = src[d] * sc * nw[d];
#endif
        return true;
    }

    auto norm_one = [&](int ei) {
        float* __restrict__ row = p_->dn_buf.data() + (size_t) ei * D;
        const float sc = norm_scale_of(row, entries[(size_t) ei].weight);
        const float* __restrict__ nw = post_exp_norm + (size_t) entries[(size_t) ei].exp * D;
#if defined(__AVX2__)
        const __m256 vsc = _mm256_set1_ps(sc);
        int d = 0;
        for (; d + 7 < D; d += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(row + d), vsc);
            _mm256_storeu_ps(row + d, _mm256_mul_ps(v, _mm256_loadu_ps(nw + d)));
        }
        for (; d < D; ++d) row[d] = row[d] * sc * nw[d];
#else
        for (int d = 0; d < D; ++d) row[d] = row[d] * sc * nw[d];
#endif
    };

    if (NE <= 3) {
        std::memset(y_out, 0, (size_t) T * (size_t) D * sizeof(float));
        for (int ei = 0; ei < NE; ++ei) {
            norm_one(ei);
            float* __restrict__ dst = y_out + (size_t) entries[(size_t) ei].tok * D;
            const float* __restrict__ src = p_->dn_buf.data() + (size_t) ei * D;
#if defined(__AVX2__)
            int d = 0;
            for (; d + 7 < D; d += 8) {
                _mm256_storeu_ps(dst + d, _mm256_add_ps(_mm256_loadu_ps(dst + d), _mm256_loadu_ps(src + d)));
            }
            for (; d < D; ++d) dst[d] += src[d];
#else
            for (int d = 0; d < D; ++d) dst[d] += src[d];
#endif
        }
    } else {
        p_->pool->run(NE, norm_one);
        constexpr int kColSlices = 8;
        const int col_step = (D + kColSlices - 1) / kColSlices;
        p_->pool->run(kColSlices, [&](int sl) {
            const int d0 = sl * col_step;
            const int d1 = std::min(D, d0 + col_step);
            const int len = d1 - d0;
            alignas(32) float acc[1024];
            for (int t = 0; t < T; ++t) {
                float* __restrict__ dst = y_out + (size_t) t * D + d0;
                if (!p_->tok_seen[(size_t) t]) {
                    std::memset(dst, 0, (size_t) len * sizeof(float));
                    continue;
                }
                bool first = true;
                for (int ei = 0; ei < NE; ++ei) {
                    if (entries[(size_t) ei].tok != t) continue;
                    const float* __restrict__ src = p_->dn_buf.data() + (size_t) ei * D + d0;
                    if (first) {
                        std::memcpy(acc, src, (size_t) len * sizeof(float));
                        first = false;
                    } else {
#if defined(__AVX2__)
                        int i = 0;
                        for (; i + 7 < len; i += 8) {
                            _mm256_store_ps(acc + i, _mm256_add_ps(_mm256_load_ps(acc + i), _mm256_loadu_ps(src + i)));
                        }
                        for (; i < len; ++i) acc[i] += src[i];
#else
                        for (int i = 0; i < len; ++i) acc[i] += src[i];
#endif
                    }
                }
                if (first) std::memset(dst, 0, (size_t) len * sizeof(float));
                else std::memcpy(dst, acc, (size_t) len * sizeof(float));
            }
        });
    }

    return true;
}

}  // namespace ergo
