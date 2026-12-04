<h1 align="center">Project Mantle</h1>

<p align="center">
  <b>Run Amazon Ergo (1.04 T Total · 53 B Active · 64L × 256 MoE + 5L Ergo-dspark) on Your Own GPUs</b><br>
  Three-Tier HBM2 / O_DIRECT DDR4 / NVMe Offloading · Volta V100 (<code>sm_70</code>) through Blackwell (<code>sm_120</code>) · Browser Studio &amp; Live Gear Switching · OpenAI, Responses &amp; Anthropic APIs
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0ab887" alt="MIT License"></a>
  <a href="#measured-performance"><img src="https://img.shields.io/badge/1.04T_Ergo_IQ2__S-25.6--27.6_tok%2Fs-blue" alt="25.6-27.6 tok/s"></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/CUDA-sm__70--sm__120-76b900?logo=nvidia" alt="CUDA sm_70-sm_120"></a>
</p>

---

**Project Mantle** is a Strata-inspired tiered MoE offloading engine built specifically for **[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo)** (`1.04 T` total parameters, `53 B` active per token, `1` dense + `63` MoE layers × `256` routed experts with `relu²` activations and per-expert `post_exp_norm`, hybrid `7:1` `128`-token SWA / full GQA) paired with **[Amazon Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark)** (`5`-layer block-diffusion speculative drafter tapped from backbone layers `1, 16, 31, 46, 61`).

Named in the geological lineage of **[Strata](https://github.com/Niko1221/Strata)**, Project Mantle places the hottest experts in **GPU VRAM (`L1` HBM2/GDDR6)** via water-filling priority placement, the next tier in **4K-aligned `O_DIRECT` Host RAM (`L2` DDR4/DDR5)** evaluated by a single-write AVX2/AVX-512 column-slice CPU lane, and the cold tail on **NVMe (`L3`)** — while running `Ergo-dspark` quantized in **L2-refined `Q4_K` (`4,091 MiB` VRAM)** on an auxiliary GPU.

On a **`~$2,200` PCIe Gen3 workstation** (`2× Tesla V100 32 GB` + `1× RTX 3060 12 GB` + `64 GB` dual-channel DDR4 + `1× 2 TB` NVMe), Project Mantle sustains **`25.4 – 25.6 tokens/s`** over live OpenAI SSE streaming (**`27.63 tokens/s`** peak in `--serve`, **`48 – 161 ms`** warm KV-reuse TTFT, **`51.8 s`** cold boot) — **`6.7×` faster** than the dual-channel DDR4 bandwidth ceiling (`~3.8 tok/s`) with **`0.00%` NVMe disk stalls**.

---

## Quick Start

```bash
git clone https://github.com/SnapboardXYZ/project-mantle.git
cd project-mantle

# 1. Inspect GPUs, RAM, and auto-tuned TP + Ergo-dspark + DDR4 cache plan
./mantle.sh --check

# 2a. Build & configure from existing downloaded weights (zero-copy pack, 0 bytes duplicated)
./mantle.sh --setup \
  --gguf-dir /path/to/Ergo-IQ2_S-GGUF \
  --dspark-dir /path/to/Ergo-dspark \
  --tok-dir /path/to/Ergo-tokenizer \
  --pack ./pack-ergo-iq2s

# 2b. Or resumably fetch Firworks/Ergo-IQ2_S-GGUF + Amazon-FMR/Ergo-dspark + tokenizer from HuggingFace
./mantle.sh --setup --fetch-dest /mnt/nvme/ergo-weights

# 3. Launch Web Studio + OpenAI / Responses / Anthropic gateway on :8080
./mantle.sh --daemon
```

---

## Measured Performance (`2× Tesla V100 32 GB + RTX 3060 12 GB + 64 GB DDR4 + NVMe`)

Switch gears live at any time via `./mantle.sh --gear <sprint|turbo|precision|lossless>`, `POST /api/gear`, or by choosing the model alias (`ergo-sprint`, `ergo-turbo`, `ergo-full`, `ergo-precision`, `ergo-lossless`) with **zero server restart**:

| Live Gear / Alias | Sustained Speed | Peak (`--serve`) | Warm KV TTFT | `Ergo-dspark` Accept | VRAM Hit / NVMe Stall | Recommended Use |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sprint` (`ergo-sprint`)** | **`25.6 tok/s`** | **`27.63 tok/s`** | `71 – 161 ms` | `52 – 65%` | `75.5 – 78.5%` / **`0.00%`** | Fastest interactive chat & rapid prototyping |
| **`turbo` (`ergo-turbo`, Default)** | **`25.4 – 25.6 tok/s`** | **`25.61 tok/s`** | `74 – 161 ms` | `51.8%` (`541/1045`) | `72.8 – 75.5%` / **`0.00%`** | Fast no-think code & general assistant |
| **`full` (`ergo-full`)** | **`22.8 – 23.7 tok/s`** | **`27.63 tok/s`** | **`48 – 53 ms`** | `49.3 – 54.6%` | `72.5 – 72.8%` / **`0.00%`** | `<ctrl1>...<ctrl2>` reasoning + answer |
| **`precision` (`ergo-precision`)** | `14.5 – 17.2 tok/s` | `18.3 tok/s` | `75 ms` | `58 – 64%` | `64.0%` + DDR4 `L2` / **`0.00%`** | Preserves top DDR4 specialists (`min_keep=5, ram_keep=2`) |
| **`lossless` (`ergo-lossless`)** | `2.5 – 3.8 tok/s` | `3.8 tok/s` | `190 ms` | `72%+` | Exact `8 / 256` (`O_DIRECT` LRU) | Uncut `8`-expert reference verification |

---

## Why Naive Offloading Breaks on Amazon Ergo (and How Mantle Solves It)

1. **The `post_exp_norm` Unactivated-Expert Noise Trap:** Unlike Qwen or DeepSeek MoE, every one of Ergo's `63 × 256 = 16,128` experts passes its output through an individual per-expert RMSNorm (`post_exp_norm[e]`) *before* multiplying by the router weight:
   $$y_{\text{moe}} = \sum_{e \in S} w_e \cdot \text{RMSNorm}_{\text{post\_exp}[e]}\!\left(W_{\text{down},e}\,\text{relu}^2(W_{\text{up},e}\,x)\right)$$
   Substituting a cold expert with a near-zero `relu²` expert amplifies near-zero noise up to unit RMS scale and destroys generation. Mantle's **`kColdStrata` Forward-Cursor Router** (`src/ergo/ergo_cpu.cpp`) enforces a strict raw-sigmoid activation ratio (`sub_min_ratio=0.65`) and logit-drop bound (`sub_max_drop=0.14`) over an ordered `kc=24` candidate pool, cleanly pruning dead tail ranks (`min_keep=3`) with capped sum-of-8 renormalization (`norm_mode=3`, `l2_max_boost=1.65`).
2. **Water-Filling PQ Placement (`data/ergo_coder.prof`):** Allocates `2,346` whole `IQ2_S` experts across `2× 32 GB` V100s (`18..102` slots per layer — heavy on concentrated early layers `L01..L06`, lean on flat middle layers) + `2,097` experts in `42 GiB` DDR4 = **`4,443 / 16,128` warm experts**, booting in **`51.82 seconds`** with zero shard duplication.
3. **L2-Refined `Q4_K` `Ergo-dspark` (`4,091 MiB` VRAM):** Quantizes all `5` draft layers, fusion projections (`fc_qmat[0..4]`), and the `262,144`-vocab `lm_head` on GPU at load time via 2-step L2-refined `block_q4_K` kernels (`bf16_to_q4_k` / `f16_to_q4_k`), overlapping `CUDA2` context updates with `CUDA0`/`CUDA1` layer 63 + `lm_head` (`14.5 – 18.4 ms/step`).
4. **100% Bit-Exact Warm KV Prefix Reuse:** Combines a `2,048`-slot V100 SWA KV ring, a `16,384`-slot `Ergo-dspark` KV ring, a local HBM2 `peer_rx` snapshot in `TP=2` BAR1 P2P `allreduce_tp2`, and an exact `T=1` `Q8` GEMV split on the final prompt anchor (`n - 1`), guaranteeing cold prefill (`reused = 0`) and warm KV reuse (`reused = n - 1`) produce **100.000% identical token streams**.

See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for the complete technical walkthrough.

---

## Plug Into Coding Agents & Tools (`:8080`)

Project Mantle serves **OpenAI Chat Completions**, **OpenAI Responses**, and **Anthropic Messages** on a single port (`http://127.0.0.1:8080`), plus a zero-dependency **Browser Studio** on the internal port (`http://127.0.0.1:8052/`):

- **OpenAI SDK / Cursor / Continue / Pi (`/v1/chat/completions`):**
  ```bash
  curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"ergo-turbo","messages":[{"role":"user","content":"Write a C++20 lock-free SPSC ring buffer."}]}'
  ```
- **Claude Code (`Anthropic /v1/messages`):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=mantle claude --model ergo-full
  ```
- **Live Zero-Restart Gear Switch (`/api/gear`):**
  ```bash
  ./mantle.sh --gear sprint      # 25.6 - 27.6 tok/s
  ./mantle.sh --gear precision   # strict C++/Rust/SQL specialist fidelity
  ```

---

## Hardware Requirements

- **OS:** Linux `x86_64` (`Ubuntu 22.04/24.04`, Debian, Fedora, Arch; WSL2 on Windows) with `CUDA Toolkit >= 12.0` and a C++20 compiler (`GCC >= 11` or `Clang >= 15`).
- **GPUs:** `1` or `2` NVIDIA GPUs (`sm_70` Volta `V100` through `sm_120` Blackwell, `>= 24 GB` VRAM total; `2× 24–32 GB` + optional `>= 8 GB` helper GPU for `Ergo-dspark` recommended for `25+ tok/s`).
- **System RAM:** `32 GB` minimum (`64 – 128 GB` recommended for `O_DIRECT` DDR4/DDR5 `L2` expert cache).
- **NVMe SSD:** `~340 GB` free for `Firworks/Ergo-IQ2_S-GGUF` (`330 GB`) + `Amazon-FMR/Ergo-dspark` (`9.5 GB` safetensors, quantized on GPU to `4.09 GB` `Q4_K`). Zero additional disk space is needed for packing (`pack_ergo.py` creates a zero-copy symlinked index).

---

## Credits & License

Code is licensed under **MIT** ([`LICENSE`](LICENSE)). Built upon **[Strata](https://github.com/Niko1221/Strata)** and **[Project Maya](https://github.com/mw00/project-maya)** (`@mw00` & `@needmorevram`), with ordered candidate-pool warm substitution inspired by **[PROMETHEVS](https://github.com/Magnvs7/Promethevs)** (Ryan Flavell / MAGNVS Ltd) and CPU quantized dot-product traits via **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**. See [`NOTICE`](NOTICE) for full attributions.
