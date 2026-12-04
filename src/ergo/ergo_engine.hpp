// src/ergo/ergo_engine.hpp - Hybrid TP=2 + EP=2 + DDR4 O_DIRECT + CUDA2 DSpark Engine for Strata-Ergo.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../mm3/mm3_kernels.cuh"
#include "ergo_cpu.hpp"
#include "ergo_pack.hpp"

namespace ergo {

struct EngineOptions {
    std::string pack_dir;
    std::vector<int> tp_gpus = {0, 1};  // TP=2 + EP=2 backbone GPUs (e.g. 2x V100 32GB)
    int draft_gpu = 2;                  // Dedicated DSpark GPU (e.g. CUDA2 RTX 3060 12GB; <0 disables DSpark)
    bool use_dspark = true;
    int max_ctx = 16384;
    int chunk = 256;
    double reserve_gb = 0.35;           // Free VRAM headroom kept per TP GPU (all scratch/KV allocated beforehand)
    double ssd_cache_gb = 48.0;         // DDR4 O_DIRECT ExpertStore size in GiB
    int cpu_threads = 8;
    int io_threads = 8;
    std::string profile_in;
    std::string profile_out;
};

struct EngineStats {
    uint64_t total_lookups = 0;
    uint64_t gpu_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t cold_loads = 0;
    uint64_t substituted = 0;
    uint64_t pruned = 0;
    uint64_t fwd_steps = 0;
    double fwd_ms = 0.0;
    double cpu_ms = 0.0;
    double dspark_ms = 0.0;
    int vram_experts_total = 0;
    int ram_experts_cap = 0;
};

class ErgoEngine {
public:
    ErgoEngine();
    ~ErgoEngine();

    bool load(const EngineOptions& opt, std::string& err);

    const Geo& geo() const;
    int max_ctx() const;
    int vocab() const;
    int bos() const;
    int eos() const;
    int eos_alt() const;
    bool has_dspark() const;
    int draft_block() const;

    const std::vector<std::string>& info_lines() const;
    EngineStats stats() const;
    void reset_decode_stats();
    RouterConfig& router_config();
    const RouterConfig& router_config() const;

    bool forward(const int* ids, int n, int pos0, int want, const int* extra_ids, int n_extra,
                 std::vector<mm3::k::CandRow>& cands_out, float* full_logits_out, std::string& err,
                 std::function<bool(int)> on_chunk_progress = nullptr);

    bool draft_propose(int anchor, int pos0, int n, std::vector<int>& drafts, std::vector<float>& confs,
                       const mm3::k::SampleArgs* sa, const float* u_draws,
                       std::vector<std::vector<std::pair<int, float>>>* q_out, std::string& err);

    bool save_profile(const std::string& path, std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ergo
