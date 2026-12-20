# Agentenauftrag WP-2 — Skylake-SP `avx512base`-CPU-ISA-Rung

## 1. Rollenauftrag
Führe einen plattformneutralen, zur Laufzeit per CPUID/XGETBV geprüften `avx512base`-ISA-Rung (`AVX-512 F/BW/VL/DQ + BMI2 + F16C + FMA`, **ohne** `AVX-512 VNNI` und **ohne** `AVX-512 VBMI`) für die i-Quant-Expertenkernels (`iq_avx512`) und `ggml`-Dot-/Quantisierungskernels ein, sodass Xeon-Skylake-SP-CPUs (wie Xeon Gold 6130) echte 512-Bit-ZMM-Kernels ohne `SIGILL`-Risiko und ohne Regression auf VNNI/VBMI-CPUs ausführen.

## 2. Erforderliche Eingangsdokumente
- `CONTRIBUTING.md` (Plattformneutralität, knappe zustandslose Kommentare)
- `docs/qwen4-a4000-remediation/01-evidence-register.md` (`EV-09`, `EV-10`)
- `docs/qwen4-a4000-remediation/05-solution-design.md` (§3)

## 3. Erlaubte und ausgeschlossene Änderungen
- **Erlaubt:** Änderungen ausschließlich an den in §4 gelisteten CPU-Kernel-, CMake-, ISA-Check- und CPU-Testdateien.
- **Ausgeschlossen:** Abschalten oder Verlangsamen der bestehenden VNNI/VBMI-Kernels (`iq_avx512.cpp` mit `_isa_avx512_flags`, `expert.cpp` Q2_0 `vpmultishiftqb`), Verwendung von `-march=native` oder herstellerspezifischen CPU-Namen im Code, Änderungen an `serve/`, `tools/convert/` oder `src/models/qwen4exp/`.

## 4. Zuständige Dateien
- `CMakeLists.txt`
- `cmake/arm64.cmake`
- `include/basalt/ggml/ggml.h`
- `include/basalt/kernels/cpu/expert_layout.hpp`
- `include/basalt/kernels/cpu/iq_avx512.hpp`
- `src/kernels/cpu/expert_layout.cpp`
- `src/kernels/cpu/iq_avx512.cpp`
- `src/kernels/cpu/iq_avx512_base.cpp` (neu)
- `src/kernels/cpu/native_expert.cpp`
- `src/kernels/cpu/x86_absent.cpp`
- `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp`
- `tools/check_isa_isolation.py`
- `tests/kernels/cpu/iq_avx512_skylake_parity_test.cpp` (neu)

## 5. Schnittstellen und Invarianten
1. `_isa_avx512_base_flags`: auf GCC/Clang `-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-mbmi2`; auf MSVC `/arch:AVX512;-D__F16C__=1` (ohne `__AVX512VNNI__`/`__AVX512VBMI__`).
2. `cpu_avx512_base_ok()` verlangt OS-ZMM-Support (`XCR0` Bits `1,2,5,6,7`) sowie `AVX512F`, `AVX512BW`, `AVX512VL`, `AVX512DQ`, `BMI2`, `F16C` und `FMA`. `cpu_avx512_ok()` verlangt weiterhin zusätzlich `AVX512VNNI` und `AVX512VBMI`.
3. `scales4_u8` in `iq_avx512.cpp` nutzt `_mm512_shuffle_epi8(_mm512_set1_epi32((int) packed), idx)` (`AVX512BW`) statt `_mm512_permutexvar_epi8` (`AVX512VBMI`).
4. Unter `#if !defined(__AVX512VNNI__)` nutzen `dpwssd` und `dpbusd` in `iq_avx512.cpp` `_mm512_madd_epi16` + `_mm512_add_epi32` bzw. `_mm512_maddubs_epi16` + `_mm512_madd_epi16(..., 1)` + `_mm512_add_epi32` — mathematisch bitidentisch im gesamten IQ1/IQ2/IQ3-Wertebereich.
5. `x86_absent.cpp` stellt auf Nicht-x86-Plattformen (z. B. Arm64) saubere `nullptr`-Stubs für die `_avx512_base`-Symbole bereit.
6. `tools/check_isa_isolation.py` akzeptiert EVEX in `iq_avx512_base` und `ggml_dots_avx512_base`, schlägt aber fehl, falls in einem `*_avx512_base`-Objekt `vpdp*`, `vpermb`, `vpermi2b`, `vpermt2b` oder `vpmultishiftqb` auftritt.

## 6. Abhängigkeiten
- Unabhängig von WP-1, WP-3, WP-4, WP-5; setzt Planungsfreigabe (`10-plan-freeze.md`) voraus.

## 7. Konkrete Lieferobjekte
- Dual-Rung AVX-512 Build & Dispatch (`VNNI+VBMI` → `AVX512-Base` → `AVX-VNNI`/`AVX2` → `Scalar`).
- Erweiterter `tools/check_isa_isolation.py` inkl. Selbsttest.
- Host-kompilierbarer Paritätstest `tests/kernels/cpu/iq_avx512_skylake_parity_test.cpp`, der die mathematische Bitidentität der Skylake-Ersatzsequenzen (`scales4_u8`, `dpwssd_compat`, `dpbusd_compat`) über alle IQ1/IQ2/IQ3-Grenzwerte und Zufallsblöcke verifiziert.

## 8. Notwendige Tests
- Lokal (macOS Arm64): Kompilierung und Ausführung von `iq_avx512_skylake_parity_test.cpp` + Kompilierprüfung von `x86_absent.cpp` + Unit-Test der `check_isa_isolation.py`-Disassembly-Regeln gegen synthetische VNNI/VBMI-Objdump-Zeilen.
- Auf Zielsystem `pythia` (x86_64): `python3 tools/check_isa_isolation.py build` + `ctest -R iq_avx512`.

## 9. Definition of Done
- Paritätstest und `check_isa_isolation.py`-Tests bestehen zu 100 %; Arm64-Stubs und x86_64-Pfade sind plattformneutral und frei von Layering-/Logging-Verstößen.

## 10. Eskalations- und Stop-Bedingungen
- Sofortiger Stopp, falls ein Compiler im `avx512_base`-TU trotz fehlender `-mavx512vnni`/`-mavx512vbmi`-Flags VNNI/VBMI-Instruktionen emittiert oder ein Integer-Überlauffall gefunden wird.
