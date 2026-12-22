// The AVX-512 capability predicates must stay consistent with each other: the full rung has to imply the
// base rung, and any AVX-512 rung has to imply AVX2. The qfn start-up warning picks its wording from the
// pair, so a divergence here silently turns "AVX-512 base rung" back into "no AVX-512".
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cstdio>

using basalt::kernels::cpu::cpu_avx2_ok;
using basalt::kernels::cpu::cpu_avx512_base_ok;
using basalt::kernels::cpu::cpu_avx512_ok;

static int g_fail = 0;
static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

int main() {
    const bool avx2 = cpu_avx2_ok();
    const bool base = cpu_avx512_base_ok();
    const bool full = cpu_avx512_ok();
    std::printf("avx2=%d avx512_base=%d avx512_full=%d\n", avx2 ? 1 : 0, base ? 1 : 0, full ? 1 : 0);

    // cpu_avx512_ok() asks for VNNI and VBMI on top of F/BW/VL/BMI2, so it cannot be true where the base is not.
    require(!full || base, "cpu_avx512_ok() implies cpu_avx512_base_ok()");
    // Neither AVX-512 rung is dispatched below AVX2.
    require(!base || avx2, "the AVX-512 base rung implies AVX2");
    require(!full || avx2, "the full AVX-512 rung implies AVX2");
    // Both probes cache their answer; asking again must not change it.
    require(cpu_avx512_base_ok() == base, "the base probe is stable across calls");
    require(cpu_avx512_ok() == full, "the full probe is stable across calls");

    // The host's model is not something a portable test can assert on, but naming the branch tells a CI log
    // which wording the start-up warning would print here.
    if (base && !full) std::printf("host runs the AVX-512 base rung without VNNI/VBMI (Skylake-SP class)\n");
    if (!base && !full) std::printf("host has no AVX-512 rung: the warning names AVX-2 or ggml-cpu\n");
    if (!avx2) std::printf("host has no AVX2: the expert kernels fall back to ggml-cpu vec_dot\n");

    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("avx512_caps_test: ok\n");
    return 0;
}
