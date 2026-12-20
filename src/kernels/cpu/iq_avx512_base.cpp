// src/kernels/cpu/iq_avx512_base.cpp - the i-quant expert rows for the Skylake-SP rung.
//
// The same source as iq_avx512.cpp, compiled without the VNNI and VBMI intrinsics (CMake's
// _isa_avx512_base_flags: F/BW/VL/DQ + F16C + FMA + BMI2) and exported with a `_base` suffix, so the VNNI/VBMI
// rung and the base rung live side by side in one library and native_expert.cpp picks one per CPU.  Inside the
// i-quant value ranges the replaced sequences (madd for vpdpwssd/vpdpbusd, vpshufb for vpermb) are bit for bit
// the same arithmetic - 05-solution-design.md §3.2, verified by tests/kernels/cpu/iq_avx512_skylake_parity_test.cpp.
#define BASALT_IQ512_EXPORT(name) name##_base
#include "iq_avx512.cpp"