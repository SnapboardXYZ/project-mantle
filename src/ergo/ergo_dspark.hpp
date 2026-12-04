// src/ergo/ergo_dspark.hpp - Amazon-FMR/Ergo-dspark (3.24B Qwen3 Block-8 Speculative Draft) on CUDA (RTX 3060 / V100).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../mm3/mm3_kernels.cuh"
#include "ergo_pack.hpp"

namespace ergo {

class ErgoDspark {
public:
    ErgoDspark();
    ~ErgoDspark();

    // Load Ergo-dspark onto device `dev` (e.g. CUDA2 RTX 3060 12GB).
    // `lm_head_dev_ptr`: if non-null and already on `dev`, reuses target's Q6_K lm_head; otherwise uploads its own copy
    // from `pack` ("lm_head.weight").
    // `emb_row_fn`: host callback filling BF16[dim] for a token id from target's Q4_K embed_tokens.
    bool load(const Pack& pack, int dev, int max_ctx, int max_chunk, const uint8_t* lm_head_dev_ptr, int lm_head_type,
              std::function<void(int, uint16_t*)> emb_row_fn, std::string& err);

    const DraftGeo& geo() const;
    int device() const;
    size_t vram_bytes() const;

    // Stream tap j (0..4) rows [n, dim] from host/peer buffer into dspark's `ctx` accumulator (`ctx = sum_j tap_j @ fc_j^T`)
    bool accept_tap(int j, const float* dev_or_host_rows, int n, std::string& err);

    // Finalize context K/V cache writes at positions [pos0 .. pos0 + n - 1] after all 5 taps for `n` tokens are accumulated
    bool finish_context(int n, int pos0, std::string& err);

    // Convenience wrapper when all 5 taps are contiguous [5, stride, dim]
    bool ingest_context(const float* all_taps, int n, int pos0, size_t stride, std::string& err);

    // Propose up to `n` (<= 8) draft tokens starting from `anchor` at position `pos0`:
    //   - Greedy when `sa == nullptr`
    //   - Rejection-sampling ready (returns per-step proposal distributions `q_out`) when `sa != nullptr`
    bool propose(int anchor, int pos0, int n, std::vector<int>& drafts, std::vector<float>& confs,
                 const mm3::k::SampleArgs* sa, const float* u_draws,
                 std::vector<std::vector<std::pair<int, float>>>* q_out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ergo
