// src/ergo/ergo_cpu.hpp - 8-core AVX2 DDR4 CPU Expert Lane + Strata v3.9f post_exp_norm-Safe Router.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ergo_store.hpp"

namespace ergo {

enum ColdMode {
    kColdExact = 0,       // Demand-load every cold expert via parallel O_DIRECT
    kColdSubstitute = 1,  // Legacy substitute cold tail ranks with warm VRAM/DDR4 experts
    kColdPrune = 2,       // Legacy prune cold NVMe misses
    kColdStrata = 3       // Strata v3.9f: post_exp_norm-Safe VRAM-First Router
};

struct RouterConfig {
    float gpu_affinity = 0.05f;        // ERGO_GPU_AFFINITY: selection bonus for GPU-resident experts on high-VRAM layers
    float gpu_affinity_low = 0.0f;     // ERGO_GPU_AFFINITY_LOW: selection bonus on low-VRAM layers (< aff_min_vram -> 0.30x)
    int aff_min_vram = 40;             // ERGO_AFF_MIN_VRAM: min VRAM experts on layer to apply full gpu_affinity (PQ 18..103)
    float ram_affinity = 0.0f;         // ERGO_RAM_AFFINITY: additive selection bonus for DDR4-resident experts
    int cold_mode = kColdStrata;       // ERGO_COLD_MODE: exact|sub|prune|strata
    int sub_keep = 0;                  // ERGO_SUB_KEEP: top ranks (0..sub_keep-1) protected for cold NVMe->DDR4 LRU fetch
    int ram_keep = 0;                  // ERGO_RAM_KEEP: top ranks (0..ram_keep-1) unconditionally kept in DDR4
    int early_keep = 2;                // ERGO_EARLY_KEEP: min ram_keep on early MoE layers (L01..L06)
    int min_keep = 3;                  // ERGO_MIN_KEEP: min genuinely activated experts (prunes dead post_exp_norm tail)
    float r0_ram_share = 0.20f;        // ERGO_R0_RAM_SHARE: when ram_keep==0, keep Rank-0 DDR4 specialist iff share >= r0_ram_share
    bool vram_strict = true;           // ERGO_VRAM_STRICT: prune unmatched tail ranks >= min_keep instead of stalling DDR4
    bool exact_ctrl = true;            // ERGO_EXACT_CTRL: full-8 warm specialist routing on <ctrl2> (`tid == 9`)
    int sub_kc = 24;                   // ERGO_SUB_KC: Promethevs ordered candidate pool size (8..64)
    int ddr4_tok_cap = 8;              // ERGO_DDR4_TOK_CAP: max exact DDR4 experts per token (0..8)
    int ddr4_layer_cap = 4;            // ERGO_DDR4_LAYER_CAP: max unique new DDR4 experts per layer in decode/spec batch
    float ddr4_min_share = 0.0f;       // ERGO_DDR4_MIN_SHARE: optional min share for non-protected DDR4 expert
    float ddr4_heavy_share = 0.22f;    // ERGO_DDR4_HEAVY_SHARE: mandatory DDR4 share bypass when ddr4_layer_cap active
    bool allow_sub = true;             // ERGO_ALLOW_SUB: forward-cursor warm substitution from pick[8..kc-1]
    float sub_min_ratio = 0.65f;       // ERGO_SUB_MIN_RATIO: min raw_s ratio floor to prevent post_exp_norm noise amplification
    float sub_max_drop = 0.14f;        // ERGO_SUB_MAX_DROP: max ub_s drop allowed for genuine substitute
    int norm_mode = 3;                 // ERGO_NORM_MODE: 3 = Capped Sum-of-8 (`min(l2_max_boost, s_orig / s_kept)`), 2 = L2, 1 = L1
    float l2_max_boost = 1.65f;        // ERGO_L2_MAX_BOOST: max per-expert weight multiplier cap vs routed_scale / s_orig
    float cold_exact_w = 0.26f;        // ERGO_COLD_EXACT_W: min weight share for protected rank-0..sub_keep-1 NVMe fetch
    bool enable_prefetch = false;      // ERGO_PREFETCH: async NVMe->DDR4 prefetch (off by default to preserve DDR4 BW)
    int cold_min_k = 4;                // Legacy kColdSubstitute
    float cold_max_share = 0.14f;      // Legacy kColdSubstitute

    void load_env();
};

struct RouteEntry {
    int tok = 0;
    int exp = 0;
    int dev_slot = -1;  // slot index on GPU0/GPU1 (for GPU plans), or -1 for CPU plan
    float weight = 0.0f;
};

struct LayerRoutePlan {
    std::vector<RouteEntry> gpu[2];  // entries assigned to GPU 0 and GPU 1
    std::vector<RouteEntry> cpu;     // entries assigned to DDR4/NVMe CPU lane
    int n_gpu_hits = 0;
    int n_ram_hits = 0;
    int n_cold_hits = 0;
    int n_substituted = 0;
    int n_pruned = 0;
};

// Route T tokens for layer `layer` (1..63).
// `tok_ids`: optional token IDs [T]; `prefill_tail_from`: first local token index in [0..T) belonging to final prompt turn anchor.
void route_layer(int layer, const float* logits, int T, const float* router_bias, float routed_scale,
                 const int* gpu0_slot, const int* gpu1_slot, ExpertStore* store, const RouterConfig& cfg,
                 LayerRoutePlan& out, uint64_t* prof_counts = nullptr, const int* tok_ids = nullptr,
                 int prefill_tail_from = 999999);

class CpuExpertLane {
public:
    CpuExpertLane();
    ~CpuExpertLane();

    bool init(int n_threads, int dim, int n_ff, float eps, std::string& err);

    bool run(int layer, const float* x_in, int T, const std::vector<RouteEntry>& entries,
             const float* post_exp_norm, ExpertStore* store, float* y_out, int& n_cold_loads, std::string& err,
             bool cache_cold = true);

    int num_threads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ergo
