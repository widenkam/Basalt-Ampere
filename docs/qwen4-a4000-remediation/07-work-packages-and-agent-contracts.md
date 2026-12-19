# 07 — Arbeitspakete, Dateigrenzen und Agentenverträge

## 1. Übersicht und disjunkte Schreibbereiche (Zero Write Contention)

Alle fünf freigegebenen Arbeitspakete besitzen **vollständig disjunkte Dateimengen** (keine zwei Arbeitspakete editieren dieselbe Produktiv- oder Testdatei). Dadurch können unabhängige Pakete konfliktfrei entwickelt und deterministisch in der Abhängigkeitsreihenfolge integriert werden.

| WP | Titel | Zuständiger Agentenvertrag | Exklusiver Schreibbereich (Dateien) |
|---|---|---|---|
| **WP-1** | Vier-Uhren-Telemetrie, ehrliche `ttfc_ms`-Semantik & Pack-Identität | `agents/wp1-telemetry-and-identity.md` | `serve/engine/modelfile.py`, `serve/server.py`, `serve/service.py`, `serve/tests/test_four_clocks_and_identity.py` |
| **WP-2** | Skylake-SP `avx512base`-CPU-ISA-Rung & ISA-Isolationswächter | `agents/wp2-cpu-avx512-skylake.md` | `CMakeLists.txt`, `cmake/arm64.cmake`, `include/basalt/ggml/ggml.h`, `include/basalt/kernels/cpu/expert_layout.hpp`, `include/basalt/kernels/cpu/iq_avx512.hpp`, `src/kernels/cpu/expert_layout.cpp`, `src/kernels/cpu/iq_avx512.cpp`, `src/kernels/cpu/iq_avx512_base.cpp`, `src/kernels/cpu/native_expert.cpp`, `src/kernels/cpu/x86_absent.cpp`, `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp`, `tools/check_isa_isolation.py`, `tests/kernels/cpu/iq_avx512_skylake_parity_test.cpp` |
| **WP-3** | `sm_86`- & `DFlash2`-Korrektheits- und Profil-Fixes | `agents/wp3-cuda-sm86-and-dflash2-fixes.md` | `src/models/qwen4exp/decode/dflash2.cpp`, `src/models/qwen4exp/kernels/hc_fused.cu`, `src/models/qwen4exp/cli/options.cpp`, `tests/models/qwen4exp/shipped_profiles_test.cpp` |
| **WP-4** | Residenz-bewusstes Single-GPU-Prefill-Chunking & Kooperatives `BYIELD` | `agents/wp4-prefill-memory-and-scheduling.md` | `src/models/qwen4exp/load/resident_plan.cpp`, `include/basalt/models/qwen4exp/prefill_auto_cap.hpp`, `src/models/qwen4exp/serve/qfn_session.hpp`, `src/models/qwen4exp/serve/qfn_session.cpp`, `src/models/qwen4exp/serve/qfn_read.cpp`, `tests/models/qwen4exp/prefill_auto_cap_test.cpp` |
| **WP-5** | Qwen4-35B-A3B-Konverter, Modellidentität & MTP-Unterstützung | `agents/wp5-converter-and-mtp.md` | `tools/convert/arch/qwen4exp.py`, `tools/convert/model_sections.py`, `tools/convert/mtp_fetch.py`, `tools/convert/test_qwen4_a3b_convert.py` |

---

## 2. Abhängigkeitsgraph (DAG) und Integrationsreihenfolge

```
        [Plan Freeze: 10-plan-freeze.md auf Branch feat/qwen4-a4000-remediation]
                 │
    ┌────────────┼────────────┬────────────┬────────────┐
    ▼            ▼            ▼            ▼            ▼
 [WP-5]       [WP-1]       [WP-3]       [WP-4]       [WP-2]
Konverter    Telemetrie   sm_86/DF2    Prefill &    Skylake-SP
& MTP        & Identity   Bugfixes      BYIELD       AVX-512
    │            │            │            │            │
    └────────────┴─────┬──────┴────────────┴────────────┘
                       ▼
      [Lokale Verifikation (Phase G.1): Python-Tests, Host-C++20-Tests, Layering-/Log-Checks]
                       ▼
      [Zielhardware-Abnahme-Runbook auf pythia (Phase G.2): Build sm_86, check_isa_isolation, ABBA & 96Ki-Suite]
```

**Begründung der Integrationsreihenfolge der Commits:**
1. **Commit 0 (`docs`):** Vollständiger, geprüfter und eingefrorener Planungsbereich `docs/qwen4-a4000-remediation/`.
2. **Commit 1 (`WP-5`, `convert:`):** Unabhängige Python-Konverter- und MTP-Fixes inkl. Unittests.
3. **Commit 2 (`WP-1`, `serve:`):** Vier-Uhren-Telemetrie, ehrliches `ttfc_ms = null` bei fehlendem Content und Pack-Identität in `/v1/models` inkl. Server-Unittests.
4. **Commit 3 (`WP-3`, `qwen4exp:`):** Isolierte Korrektheitsfixes (`dflash2` Mutex-Lock, `hc_fused` `< sm_90` Nullzeiger-Guard, `qwen4exp-40x256.prof` Registrierung) inkl. Host-Test.
5. **Commit 4 (`WP-4`, `qwen4exp:`):** Residenz-bewusster Single-GPU-Auto-Chunk-Deckel und kooperatives `prefill_alone_rows()` für `BYIELD` inkl. Host-Test.
6. **Commit 5 (`WP-2`, `cpu:`):** Skylake-SP-sicherer `avx512base`-ISA-Rung (`iq_avx512_base`, `ggml_dots_avx512_base`, Laufzeit-Dispatch, `check_isa_isolation.py`) inkl. mathematischem Paritätstest.

---

## 3. Übergabe- und Änderungsregeln zwischen Paketen

1. **Verbindliche Spezifikation:** Jedes Arbeitspaket setzt exakt den Entwurf in `05-solution-design.md` um. Eigenmächtige Architekturerweiterungen, zusätzliche CLI-Flags ohne Spezifikation oder Eingriffe in fremde Dateien sind verboten.
2. **Code-Hygiene gemäß `CONTRIBUTING.md` & `AGENTS.md`:**
   - Keine persönlichen Namen, Hostnamen (`ares`, `pythia`) oder Benchmarkzahlen in Quellcode-Kommentaren oder Commit-Messages; C++/CUDA-Kommentare sind kurz und zustandslos.
   - Kein `fprintf(stderr, ...)` oder `std::cerr` im Engine-Code — ausschließlich `basalt::log::*`.
   - Keine neuen Modell-Layering-Verstöße (`python3 tools/check_model_layering.py`).
   - Keine `.cu`-Includes in anderen `.cu`-Dateien.
   - Keine `git commit --amend` und keine Force-Pushes; kein Push auf externe Remotes.
3. **Stop- & Änderungsantrags-Protokoll:** Stößt ein Arbeitspaket bei der Umsetzung oder beim Testen auf einen Widerspruch zu einer Invariante aus `05-solution-design.md`, wird das Paket gestoppt, der Befund dokumentiert und der Plan vor einer Weiterarbeit explizit revidiert — kein stilles Weiterpatchen.
