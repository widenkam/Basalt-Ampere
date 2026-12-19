// tests/kernels/cpu/iq_avx512_skylake_parity_test.cpp - the Skylake-SP rung's replacements for the VNNI and VBMI
// instructions must be bit for bit the same arithmetic the i-quant kernels get on the VNNI rung.
//
// The sequences under test are the shipped ones: scales4_u8, dpwssd_compat and dpbusd_compat from
// basalt/kernels/cpu/iq_avx512.hpp - the very code iq_avx512_base.cpp compiles (05-solution-design.md §3.2).  On
// x86 they are checked against a scalar model of the instruction each replaces, over the i-quant value ranges'
// boundary cases and random blocks.  The invariants that make the replacements exact - maddubs' int16 saturation
// cannot trigger inside the kernels' domains - are checked exhaustively and run on every host.  The intrinsic half
// needs the ISA the test was compiled for: on a host without it it is skipped with a note, on Arm64 it is compiled
// out (the test TU carries the base rung's flags on x86 only).
//
// The x86 TU is compiled with the base rung's flags, so the compat functions take their madd/shuffle paths
// whatever the host has; a VNNI host still checks the replacements, not the instructions themselves (the VNNI
// rung's own kernels are covered by iq_avx512_test).
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx512.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

// Tree vectorization is off so no code outside the runtime-gated intrinsic half can put an EVEX instruction
// into the binary: a host without the ISA must still run the portable invariants (GCC honours the pragma;
// MSVC compiles the whole TU with /arch:AVX512, whose test hosts carry the ISA).
#pragma GCC optimize("no-tree-vectorize")

namespace {

// ---- scalar models of the instructions the base rung replaces ----

// vpdpwssd per 32-bit lane: acc + a[2i]*b[2i] + a[2i+1]*b[2i+1], wrapped (VPDPWSSDS saturates; this one does not).
int32_t model_dpwssd(int32_t acc, int16_t a0, int16_t a1, int16_t b0, int16_t b1) {
    return (int32_t) ((uint32_t) acc + (uint32_t) ((int32_t) a0 * b0) + (uint32_t) ((int32_t) a1 * b1));
}

// vpdpbusd per 32-bit lane: acc + u0*s0 + u1*s1 + u2*s2 + u3*s3, wrapped; u unsigned bytes, s signed bytes.
int32_t model_dpbusd(int32_t acc, uint8_t u0, uint8_t u1, uint8_t u2, uint8_t u3, int8_t s0, int8_t s1, int8_t s2,
                     int8_t s3) {
    return (int32_t) ((uint32_t) acc + (uint32_t) ((int32_t) u0 * s0) + (uint32_t) ((int32_t) u1 * s1) +
                      (uint32_t) ((int32_t) u2 * s2) + (uint32_t) ((int32_t) u3 * s3));
}

// vpshufb of the replicated scale bytes: the index bytes of scales4_u8 are j/16 - 0 for bytes 0-15, 1 for bytes
// 16-31, 2 for 32-47, 3 for 48-63, one scale per 16-byte lane - so byte j of the result is packed[j / 16].  The
// shuffle's lane-local read (lane j/16, offset j/16) equals vpermb's whole-register gather, because every lane of
// the replicated data holds the same four bytes.
uint8_t model_scales4(int s0, int s1, int s2, int s3, int byte) {
    const uint8_t packed[4] = {(uint8_t) s0, (uint8_t) s1, (uint8_t) s2, (uint8_t) s3};
    return packed[byte / 16];
}

// ---- the portable invariants: what makes the replacements exact, on every host ----

// The dpbusd replacement rests on maddubs_epi16's int16 pair sums never saturating: vpdpbusd does not saturate,
// so the two agree wherever the sums stay inside int16.  The kernels feed at most 15 (the scales) and int8
// activations; every product of those domains is checked exhaustively, and the worst pair sum is reported.
int check_dpbusd_saturation_domain() {
    int fails = 0;
    int worst_pair = 0;
    for (int u = 0; u <= 15; ++u) {
        for (int s = -128; s <= 127; ++s) {
            const int p = u * s;                       // one byte product, |p| <= 15 * 128 = 1920
            if (p > 32767 || p < -32768) {
                std::printf("FAIL: byte product %d * %d = %d outside int16\n", u, s, p);
                ++fails;
            }
            const int pair = 2 * (p < 0 ? -p : p);     // a pair is two products of the same domains
            if (pair > worst_pair) worst_pair = pair;
        }
    }
    if (worst_pair > 32767) {
        std::printf("FAIL: worst pair sum %d exceeds int16\n", worst_pair);
        ++fails;
    }
    std::printf("dpbusd domain: worst pair sum %d (int16 bound 32767)\n", worst_pair);
    return fails;
}

// The model of vpdpwssd against the instruction's wrap computed exactly in 64 bits: the products (at most 2^30)
// and their sum stay inside int64, so the reference is unambiguous - the definition the intrinsic half checks
// against, and a sanity check of the model itself on hosts that cannot run the instructions.
int check_dpwssd_model(std::mt19937_64& rng) {
    int fails = 0;
    const int16_t extremes[] = {0, 1, -1, 32767, -32768, 127, -128, 300, -300};
    for (int iter = 0; iter < 20000; ++iter) {
        const int32_t acc = iter < 9 ? (iter % 2 ? INT32_MIN : INT32_MAX) : (int32_t) rng();
        int16_t a0, a1, b0, b1;
        if (iter < 9) {
            a0 = a1 = b0 = b1 = extremes[iter];
        } else {
            const uint64_t r = rng();
            a0 = (int16_t) (r & 0xffffu);
            a1 = (int16_t) ((r >> 16) & 0xffffu);
            b0 = (int16_t) ((r >> 32) & 0xffffu);
            b1 = (int16_t) ((r >> 48) & 0xffffu);
        }
        const int64_t exact = (int64_t) acc + (int64_t) a0 * b0 + (int64_t) a1 * b1;
        const int32_t want = (int32_t) ((uint64_t) exact & 0xffffffffull);
        const int32_t got = model_dpwssd(acc, a0, a1, b0, b1);
        if (got != want) {
            if (fails < 5)
                std::printf("FAIL: dpwssd model acc=%d a=(%d,%d) b=(%d,%d): %d vs %d\n", acc, a0, a1, b0, b1, got, want);
            ++fails;
        }
    }
    return fails;
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
using basalt::kernels::cpu::dpbusd_compat;
using basalt::kernels::cpu::dpwssd_compat;
using basalt::kernels::cpu::scales4_u8;

// scales4_u8: every lane's byte j must be packed[j & 3], for every combination of the boundary scales and for
// random ones alike.
int check_scales4(std::mt19937_64& rng) {
    int fails = 0;
    alignas(64) uint8_t buf[64];
    const int bounds[] = {0, 1, 2, 15, 127, 128, 255};
    auto check_one = [&](int s0, int s1, int s2, int s3) {
        _mm512_storeu_si512(buf, scales4_u8(s0, s1, s2, s3));
        for (int b = 0; b < 64; ++b) {
            const uint8_t want = model_scales4(s0, s1, s2, s3, b);
            if (buf[b] != want) {
                if (fails < 5)
                    std::printf("FAIL: scales4_u8(%d,%d,%d,%d) byte %d = %u, want %u\n", s0, s1, s2, s3, b, buf[b], want);
                ++fails;
                return;
            }
        }
    };
    for (int i = 0; i < 2401; ++i) {   // every combination of the seven boundary values
        check_one(bounds[i % 7], bounds[(i / 7) % 7], bounds[(i / 49) % 7], bounds[(i / 343) % 7]);
    }
    for (int iter = 0; iter < 4096; ++iter)
        check_one((int) (rng() & 0xffu), (int) ((rng() >> 8) & 0xffu), (int) ((rng() >> 16) & 0xffu),
                  (int) ((rng() >> 24) & 0xffu));
    return fails;
}

// dpwssd_compat against the model: random vectors and the wrap extremes, every 32-bit lane.
int check_dpwssd(std::mt19937_64& rng) {
    int fails = 0;
    alignas(64) int32_t acca[16], outa[16];
    alignas(64) int16_t a16a[32], b16a[32];
    const int16_t extremes[] = {0, 1, -1, 32767, -32768, 255, -256, 16383, -16384};
    for (int iter = 0; iter < 20000; ++iter) {
        __m512i accv, a16v, b16v;
        if (iter < 160) {   // boundary lanes: the extremes in every word, acc at the wrap edges
            const int16_t e = extremes[iter % 9];
            accv = _mm512_set1_epi32(iter % 2 ? INT32_MIN : INT32_MAX);
            a16v = _mm512_set1_epi16(e);
            b16v = _mm512_set1_epi16(e);
        } else {
            alignas(64) uint64_t scratch[8];
            for (auto& w : scratch) w = rng();
            accv = _mm512_loadu_si512((const void*) scratch);
            for (auto& w : scratch) w = rng();
            a16v = _mm512_loadu_si512((const void*) scratch);
            for (auto& w : scratch) w = rng();
            b16v = _mm512_loadu_si512((const void*) scratch);
        }
        const __m512i out = dpwssd_compat(accv, a16v, b16v);
        _mm512_storeu_si512(acca, accv);
        _mm512_storeu_si512(a16a, a16v);
        _mm512_storeu_si512(b16a, b16v);
        _mm512_storeu_si512(outa, out);
        for (int i = 0; i < 16; ++i) {
            const int32_t want = model_dpwssd(acca[i], a16a[2 * i], a16a[2 * i + 1], b16a[2 * i], b16a[2 * i + 1]);
            if (outa[i] != want) {
                if (fails < 5)
                    std::printf("FAIL: dpwssd_compat lane %d: %d vs %d (acc=%d a=(%d,%d) b=(%d,%d))\n", i, outa[i],
                                want, acca[i], a16a[2 * i], a16a[2 * i + 1], b16a[2 * i], b16a[2 * i + 1]);
                ++fails;
            }
        }
    }
    return fails;
}

// dpbusd_compat against the model: random vectors within the i-quant domains (u8 at most 15, s8 any int8) and
// the boundary bytes, every 32-bit lane.  The saturation precondition holds for all of them by construction.
int check_dpbusd(std::mt19937_64& rng) {
    int fails = 0;
    alignas(64) int32_t acca[16], outa[16];
    alignas(64) uint8_t u8a[64];
    alignas(64) int8_t s8a[64];
    const int8_t sext[] = {0, 1, -1, 127, -128, 2, -2, 63, -64};
    for (int iter = 0; iter < 20000; ++iter) {
        __m512i accv, u8v, s8v;
        if (iter < 180) {   // boundary lanes: the extreme bytes, acc at the wrap edges
            const int8_t e = sext[iter % 9];
            accv = _mm512_set1_epi32(iter % 2 ? INT32_MIN : INT32_MAX);
            u8v = _mm512_set1_epi8(iter % 3 ? 15 : 0);
            s8v = _mm512_set1_epi8((char) e);
        } else {
            alignas(64) uint64_t scratch[8];
            for (auto& w : scratch) w = rng();
            accv = _mm512_loadu_si512((const void*) scratch);
            for (auto& w : scratch) w = rng();
            u8v = _mm512_and_si512(_mm512_loadu_si512((const void*) scratch), _mm512_set1_epi8(15));
            for (auto& w : scratch) w = rng();
            s8v = _mm512_loadu_si512((const void*) scratch);
        }
        const __m512i out = dpbusd_compat(accv, u8v, s8v);
        _mm512_storeu_si512(acca, accv);
        _mm512_storeu_si512(u8a, u8v);
        _mm512_storeu_si512(s8a, s8v);
        _mm512_storeu_si512(outa, out);
        for (int i = 0; i < 16; ++i) {
            const int32_t want =
                model_dpbusd(acca[i], u8a[4 * i], u8a[4 * i + 1], u8a[4 * i + 2], u8a[4 * i + 3], s8a[4 * i],
                             s8a[4 * i + 1], s8a[4 * i + 2], s8a[4 * i + 3]);
            if (outa[i] != want) {
                if (fails < 5)
                    std::printf("FAIL: dpbusd_compat lane %d: %d vs %d\n", i, outa[i], want);
                ++fails;
            }
        }
    }
    return fails;
}
#endif  // __AVX512F__ && __AVX512BW__

}  // namespace

int main() {
    std::mt19937_64 rng(20261220);   // a fixed seed: a failure reproduces run for run
    int fails = check_dpbusd_saturation_domain();
    fails += check_dpwssd_model(rng);
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (!basalt::kernels::cpu::cpu_avx512_base_ok()) {
        std::printf("iq_avx512_skylake_parity_test: the intrinsic half is SKIPPED - this host lacks the AVX-512 "
                    "F/BW/VL/DQ base rung (the portable invariants passed)\n");
    } else {
        fails += check_scales4(rng);
        fails += check_dpwssd(rng);
        fails += check_dpbusd(rng);
    }
#else
    std::printf("iq_avx512_skylake_parity_test: the x86 half is compiled out (not an AVX-512 F/BW build); the "
                "portable invariants passed\n");
#endif
    if (fails) {
        std::printf("%d parity check(s) FAILED\n", fails);
        return 1;
    }
    std::printf("iq_avx512_skylake_parity_test: all parity checks passed\n");
    return 0;
}