// STUB (not in the recovered tarball): AVX-512 IQ rows, never called with MXFP4 packs on an AVX2 CPU
namespace IQX_NS {
template <int NT> void rows_iq1m(const uint8_t*, size_t, int, const block_q8_K* const*, float* const*, int, int) { std::abort(); }
template <int TY, int NT> void rows(const uint8_t*, size_t, int, const block_q8_K* const*, float* const*, int, int) { std::abort(); }
}
#undef IQX_NS
#undef IQX_ATTR
#undef IQX_POP
