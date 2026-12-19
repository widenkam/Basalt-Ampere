// include/basalt/kernels/cpu/iq_avx512.hpp - AVX-512 multi-token dot products for the i-quant
// expert formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) against Q8_K activations (ggml's block_q8_K).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace basalt::kernels::cpu {

/// ggml's quantize_row_q8_K for `k` floats (a multiple of 256), bit for bit.
void quantize_q8_K_avx512(const float* x, void* dst, int64_t k);
bool iq512_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void iq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void iq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// IQ1_S (type 19) rows, every token bit for bit ggml's single-token dot; a block is decoded once for up to four tokens.  n is the row length (a multiple of 256).
bool iq1s_512_fits(int n) noexcept;
/// ff[t][r] = silu(g) * u for g, u the gate and up dots; `scaled` multiplies g, u by sg, su first; limit > 0 caps g
/// above and clamps u to +-limit (the same expressions as the ggml path).
void iq1s_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled,
                      float limit, const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t] for IQ1_S rows.
void iq1s_512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1);

/// IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22) and IQ1_M (29) rows, the same way: every token
/// bit for bit ggml's single-token dot.
bool iq_exact_512_supported(int ggml_type) noexcept;
/// As iq1s_512_gu_rows, for a supported type.
void iq_exact_512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                          bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], for a supported type.
void iq_exact_512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                       float* const* out, int r0, int r1);

// ---- the Skylake-SP rung (`_base`) ----
//
// iq_avx512_base.cpp includes iq_avx512.cpp with BASALT_IQ512_EXPORT appending `_base` to every exported name, so
// the VNNI/VBMI rung and the base rung live side by side in one library and native_expert.cpp picks one per CPU
// (05-solution-design.md §3.1).  Inside the i-quant value ranges the replaced sequences below are bit for bit the
// same arithmetic as the instructions they stand in for (§3.2), verified by
// tests/kernels/cpu/iq_avx512_skylake_parity_test.cpp.
void quantize_q8_K_avx512_base(const float* x, void* dst, int64_t k);
bool iq512_supported_base(int ggml_type) noexcept;
/// As iq512_gu_rows / iq512_rows, for the Skylake-SP rung.
void iq512_gu_rows_base(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                        int nt, float* const* ff, int r0, int r1);
void iq512_rows_base(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1);
/// As iq1s_512_gu_rows / iq1s_512_rows, for the Skylake-SP rung.
void iq1s_512_gu_rows_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled,
                           float limit, const void* const* act, int nt, float* const* ff, int r0, int r1);
void iq1s_512_rows_base(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                        int r0, int r1);
/// As iq_exact_512_gu_rows / iq_exact_512_rows, for the Skylake-SP rung.
void iq_exact_512_gu_rows_base(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg,
                               float su, bool scaled, float limit, const void* const* act, int nt, float* const* ff,
                               int r0, int r1);
void iq_exact_512_rows_base(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                            float* const* out, int r0, int r1);

#if defined(__AVX512F__) && defined(__AVX512BW__)
// ---- the sequences the base rung replaces, shared by the kernels and the parity test ----
//
// Visible only to a TU compiled with the base rung's flags (AVX-512 F + BW; the VNNI/VBMI rung adds VNNI/VBMI).
// The dispatch files compile without them and never see these.

/// vpdpwssd without the VNNI instruction: madd_epi16 makes the two signed 16x16 products of a 32-bit lane and
/// add_epi32 folds them into the accumulator; both wrap at 32 bits exactly as vpdpwssd does, so the result is
/// bit for bit the same for every input (05-solution-design.md §3.2).
inline __m512i dpwssd_compat(__m512i acc, __m512i a16, __m512i b16) {
#if defined(__AVX512VNNI__)
    return _mm512_dpwssd_epi32(acc, a16, b16);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(a16, b16));
#endif
}

/// vpdpbusd without the VNNI instruction: maddubs_epi16 makes the saturated int16 pair sums of the unsigned x
/// signed bytes, madd_epi16 against one widens the pair sums to int32, add_epi32 folds them in.  Bit for bit
/// vpdpbusd wherever the pair sums stay inside int16 - which the i-quant kernels guarantee (scales at most 15,
/// activations int8: 15 * 128 + 15 * 128 = 3840 per pair).
inline __m512i dpbusd_compat(__m512i acc, __m512i u8, __m512i s8) {
#if defined(__AVX512VNNI__)
    return _mm512_dpbusd_epi32(acc, u8, s8);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(u8, s8), _mm512_set1_epi16(1)));
#endif
}

/// The four 4-bit scales of an IQ1_M block as bytes.  vpermb (VBMI) is replaced by vpshufb (AVX512BW): the index
/// bytes are only ever 0..3 and `packed` is replicated into every 128-bit lane, so the shuffle's lane-local read
/// produces the same bytes as the permutation's whole-register gather (05-solution-design.md §3.2.1).
inline __m512i scales4_u8(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi32(
        0x03030303, 0x03030303, 0x03030303, 0x03030303,
        0x02020202, 0x02020202, 0x02020202, 0x02020202,
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
        0x00000000, 0x00000000, 0x00000000, 0x00000000);
    const uint32_t packed = (uint32_t) s0 | ((uint32_t) s1 << 8) | ((uint32_t) s2 << 16) | ((uint32_t) s3 << 24);
    return _mm512_shuffle_epi8(_mm512_set1_epi32((int) packed), idx);
}
#endif  // __AVX512F__ && __AVX512BW__

}  // namespace basalt::kernels::cpu
