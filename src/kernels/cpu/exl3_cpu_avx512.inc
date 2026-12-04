// STUB (not in the recovered tarball): AVX-512 EXL3 bands, never called for MXFP4 on an AVX2 CPU
template <int K2> void band_avx512(const Exl3Part&, const float*, int, int, int, float*) { std::abort(); }
template <int K2, int N> void band_avx512_n(const Exl3Part&, const float* const*, int, int, int, float* const*) { std::abort(); }
template <int K2, int N> void rows_avx512_n(const Exl3Part&, const float* const*, int, int, int, int, float* const*) { std::abort(); }
template <int K2> void band_gemm_avx512(const Exl3Part&, const float* const*, int, int, int, float* const*, void*) { std::abort(); }
