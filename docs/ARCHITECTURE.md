# Project Mantle Architecture (`mantle-ergo` v0.1 / Engine `v3.9f`)

## 1. Amazon Ergo 1.04T Geometry & Memory Roofline

`Amazon-FMR/Ergo` is a `1.04`-trillion-parameter Mixture-of-Experts transformer (`53 B` active parameters per token):

- **Backbone:** `64` layers (`Layer 0` dense + `Layers 1..63` MoE), `d_model = 8,192`, `V = 262,144` (`SentencePiece` Metaspace + `ByteFallback` BPE with `<ctrl0>`..`<ctrl100>` control tokens).
- **Hybrid GQA Attention (`7:1` SWA / Full):** `64` Q heads, `8` KV heads, `head_dim = 128`, partial RoPE (`64 / 128` dims). `56` layers use `128`-token sliding-window attention (`θ = 10,000`); layers `7, 15, 23, 31, 39, 47, 55, 63` use full causal attention (`θ = 5,000,000`) with NoPE or full RoPE.
- **MoE FFN (`Layers 1..63`):** `256` routed experts (`k = 8` active per token, `d_ff = 4,096`, non-gated `relu²(x)` activation, sigmoid + learned `router_bias` selection, `routed_scale = 2.826`) + `1` shared expert (`d_shexp = 8,192`), with **individual per-expert RMSNorm (`post_exp_norm[256, 8192]`)** applied prior to weighted summation.
- **Footprint in `IQ2_S`:** `~330 GiB` across `63 × 256 = 16,128` experts (`~20.5 MiB` per expert: `up_proj` + `down_proj`).

On dual-channel `DDR4-2666/3200` (`~38 GB/s` sustained), reading `63 × 8 × 20.5 MiB = 10.33 GiB` per token limits naive CPU/RAM offloading to **`~3.6 tok/s`**. Exceeding **`25 tok/s`** requires serving `>72%` of active expert evaluations directly from `1,800 GB/s` `TP=2` GPU HBM2, capping DDR4 traffic to `<= 3.5%`, eliminating NVMe stalls (`0.00%`), and verifying `4–6` tokens per forward pass via `Ergo-dspark`.

---

## 2. Six Core Engine Subsystems

### 2.1 Water-Filling Priority Placement (`src/ergo/ergo_engine.cu`, `data/ergo_coder.prof`)
Instead of a uniform per-layer slot cap, `ErgoEngine::load` scores all `16,128` `(layer, expert)` pairs using empirical activation counts (`data/ergo_coder.prof`) and distributes:
- **`L1` GPU HBM2 (`EP=2` across `CUDA0` + `CUDA1`):** `2,346` whole `IQ2_S` experts (`1,159` on `CUDA0`, `1,187` on `CUDA1`, `18..102` experts per layer depending on router entropy).
- **`L2` Host RAM (`O_DIRECT` `ExpertStore`, `src/ergo/ergo_store.hpp`):** `2,097` whole `IQ2_S` experts in `42 GiB` page-aligned DDR4.
- **`L3` NVMe (`O_DIRECT` Zero-Copy Shards):** Symlinked GGUF byte ranges read directly via 8-thread `pread` without OS page-cache thrashing.

### 2.2 `post_exp_norm`-Safe Forward-Cursor Router (`src/ergo/ergo_cpu.cpp`)
Because `post_exp_norm[e]` normalizes each expert's output vector to unit RMS before multiplying by `w_e`, substituting a cold expert with a warm expert whose `relu²` activations are sparse/near-zero injects amplified unit-norm noise. `route_layer` (`kColdStrata`) solves this via:
1. Ranking the top `sub_kc = 24` candidates per token (`sel_s = sigmoid(logit) + bias + gpu_affinity`).
2. Keeping all GPU-resident hits in `top-8` at zero PCIe cost.
3. Protecting heavy `Rank-0` DDR4 specialists (`share >= r0_ram_share`) and early-layer foundations (`L01..L06`, `early_keep = 2`), while capping unique new DDR4 experts per speculative batch (`ddr4_layer_cap = 3..4`, free reuse across all `k + 1` tokens in the speculative window via `layer_ram_used[e]`).
4. Substituting cold misses only when a warm candidate in `pick[8..23]` satisfies **both** `raw_s[c] >= raw_s[orig] * sub_min_ratio` (`0.65`) and `ub_s[c] >= ub_s[orig] - sub_max_drop` (`0.14`); otherwise pruning dead tail ranks down to `min_keep = 3` with capped sum-of-8 renormalization (`norm_mode = 3`, `l2_max_boost = 1.65`).

### 2.3 Single-Write AVX2 L1 Column-Slice CPU Lane (`src/ergo/ergo_cpu.cpp`)
When `DDR4` experts fire, `CpuExpertLane::run` fuses `up_proj` (`IQ2_S -> Q8_K` dot), `relu²` activation, `Q8_K` re-quantization, `down_proj`, `post_exp_norm`, and token accumulation. During reduction, the `8` CPU threads partition the `8,192` output columns (`1,024` floats = `4 KB` L1 slice per thread) rather than writing per-task `[T, 8192]` buffers, cutting host memory write traffic by `8×`.

### 2.4 L2-Refined `Q4_K` `Ergo-dspark` on Dedicated Helper GPU (`src/ergo/ergo_dspark.cu`, `ergo_kernels.cu`)
`Amazon-FMR/Ergo-dspark` (`5` layers, tapped from hidden states after layers `1, 16, 31, 46, 61`) ships as `9.5 GB` `BF16` safetensors, which overflows a `12 GB` helper GPU once the `262,144`-vocab `lm_head` and KV cache are allocated. At load time, `bf16_to_q4_k` and `f16_to_q4_k` quantize all `5` draft layers, fusion matrices `fc_qmat[0..4]`, and `lm_head` via a 2-step L2-refinement pass into `4,091 MiB` total VRAM (`14.5 – 18.4 ms/step` `propose()`), with a full `16,384`-slot KV ring and asynchronous stream overlap against backbone layer `63` + `lm_head`.

### 2.5 Race-Free BAR1 P2P `TP=2` AllReduce & FP16 Row-Scale Prefill (`src/ergo/ergo_engine.cu`, `ergo_kernels.cu`)
- **BAR1 P2P Ring:** Small decode/speculative reductions (`T <= 32`) use a 4-slot BAR1 P2P FP32 ring; larger prefill chunks (`T > 32`) stage peer buffers into a local HBM2 `peer_rx` snapshot guarded by `ev_ar_big[0..1]` CUDA events so neither V100 can overwrite its peer's buffer mid-read.
- **Overflow-Safe Prefill GEMM:** Because `relu²` intermediate activations exceed FP16 `65,504`, `f32_to_f16_rowscale` normalizes each row prior to V100 Tensor Core `cublasGemmEx` and `scale_rows_f32` restores exact scale afterward.

### 2.6 Bit-Exact Warm KV Prefix Reuse (`src/ergo/ergo_engine.cu`, `ergo_main.cpp`)
To ensure multi-turn / warm KV reuse (`reused = n - 1`) matches cold prefill (`reused = 0`) bit-for-bit:
1. V100 SWA KV rings are sized to `max(2048, swa_win + chunk)` (`2,048` slots) with a rewind guard in `run_serve`.
2. During cold prefill (`want == 1 && n > 16`), tokens `0..n-2` run via chunked Tensor Core GEMM while the final prompt anchor (`n - 1`) executes via the exact `T = 1` `Q8` GEMV path — eliminating FP16 vs Q8 anchor rounding drift (`prefix_match == True`).
