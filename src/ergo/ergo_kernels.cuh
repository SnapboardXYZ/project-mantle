// src/ergo/ergo_kernels.cuh - CUDA kernels for Strata-Ergo (Amazon-FMR/Ergo 64L MoE + Ergo-dspark 5L Draft).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ergo::k {

constexpr int kRopeNone = 0;      // Ergo Global layers (3, 7, ..., 63): NoPE after QK RMSNorm
constexpr int kRopeAdjacent = 1;  // Ergo SWA layers: LLAMA_ROPE_TYPE_NORM (adjacent pairs 2i, 2i+1)
constexpr int kRopeNeox = 2;      // Ergo-dspark (Qwen3): LLAMA_ROPE_TYPE_NEOX (half-split i, i+hd/2)

void rope_inv_freq(float theta, int hd, float* out_host);

void rms_norm(const float* x, const float* w, int rows, int dim, float eps, float* y, uint16_t* y16, cudaStream_t s);

void post_norm_resid_scale(float* h, const float* branch, const float* add_branch, const float* post_norm_w,
                           const float* resid_scale, int rows, int dim, float eps, cudaStream_t s);

void rms_norm_inplace(float* x, const float* w, int rows, int dim, float eps, cudaStream_t s);

void relu2(const float* x, size_t n, float* y, uint16_t* y16, cudaStream_t s);

void silu_mul(const float* gate, const float* up, size_t n, float* out, uint16_t* out16, cudaStream_t s);

void f32_to_f16(const float* x, size_t n, uint16_t* y, cudaStream_t s);
void f32_to_f16_rowscale(const float* x, int rows, int K, uint16_t* y, float* row_scale, cudaStream_t s);
void scale_rows_f32(float* y, const float* row_scale, int rows, int N, cudaStream_t s);
void f32_to_bf16(const float* x, size_t n, uint16_t* y, cudaStream_t s);
void bf16_to_f16(const uint16_t* bf16, size_t n, uint16_t* f16, cudaStream_t s);

void bf16_to_q8_0(const uint16_t* bf16, int N, int K, uint8_t* q8_out, cudaStream_t s);
void bf16_to_q4_k(const uint16_t* bf16, int N, int K, uint8_t* q4k_out, cudaStream_t s);
void f16_to_q4_k(const uint16_t* f16, int N, int K, uint8_t* q4k_out, cudaStream_t s);

void quant_q8_sums(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, int* sums, cudaStream_t s);

void quant_q8k(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s);

void qk_norm_rope(float* q, const float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
                  const int* pos, int T, int Hq, int Hkv, int hd, int rope_mode, const float* inv_freq, float eps,
                  uint16_t* k_cache, uint16_t* v_cache, int ring, cudaStream_t s, bool kv_bf16 = false);

size_t attn_scratch_floats(int max_T, int max_Hkv, int max_splits = 16, int hd = 128);

void gqa_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int ring, const int* pos,
              const int* lo_arr, int hi_noncausal, int win, bool causal, int T, int Hq, int Hkv, float scale,
              float* out, float* split_scratch, cudaStream_t s, bool kv_bf16 = false, int eff_keys_hint = -1);

void expert_post_norm_accum(float* part, const int* ent_exp, const int* ent_tok, const float* ent_w, int n_ent,
                            const float* post_exp_norm, int T, int dim, float eps, float* moe_out, cudaStream_t s);

void expert_post_norm_accum_indexed(float* part, const int* active_slots, const int* ent_exp, const int* ent_tok,
                                    const float* ent_w, int n_active, const float* post_exp_norm, int T, int dim,
                                    float eps, float* moe_out, cudaStream_t s);

void add_inplace(float* dst, const float* src, size_t n, cudaStream_t s);
void add_f16_inplace(float* dst, const uint16_t* src_f16, size_t n, cudaStream_t s);
void zero_f32(float* dst, size_t n, cudaStream_t s);
void fill_pos_iota(int* pos, int n, int pos0, cudaStream_t s);

void dspark_init_block(const uint16_t* anchor_bf16, const float* mask_f32, int dim, int B, int pos0, int window,
                       float* h_out, int* pos_out, int* lo_out, cudaStream_t s);

}  // namespace ergo::k
