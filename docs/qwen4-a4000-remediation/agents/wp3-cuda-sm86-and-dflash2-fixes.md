# Agentenauftrag WP-3 — `sm_86`- & `DFlash2`-Korrektheitsfixes

## 1. Rollenauftrag
Behebe drei im Quellcode verifizierte Korrektheits- und Stabilitätsmängel in `qwen4exp`: (1) den ungeschützten Thread-Zugriff auf `from_` in `Dflash2Drafter::draft_pass`, (2) den `< sm_90`-Nullzeiger-Pfad in `hc_fused_read_tile` für `dense_i8 + hc8`-Packs und (3) die fehlende Registrierung des mitgelieferten A3B-Profils `qwen4exp-40x256.prof` in `cli::shipped_profiles()`.

## 2. Erforderliche Eingangsdokumente
- `CONTRIBUTING.md`
- `docs/qwen4-a4000-remediation/01-evidence-register.md` (`EV-12`, `EV-13`)
- `docs/qwen4-a4000-remediation/02-source-and-runtime-map.md` (§2.1, §2.3, §2.5)
- `docs/qwen4-a4000-remediation/05-solution-design.md` (§4)

## 3. Erlaubte und ausgeschlossene Änderungen
- **Erlaubt:** Minimalinvasive Korrekturen an den vier in §4 genannten Dateien.
- **Ausgeschlossen:** Unvalidierte FP8-Kernel-Neuentwicklungen (`fp8_gemm.cu`), Änderungen an `Prefill`-Layouts, CPU-Kernels oder Python-Servercode.

## 4. Zuständige Dateien
- `src/models/qwen4exp/decode/dflash2.cpp`
- `src/models/qwen4exp/kernels/hc_fused.cu`
- `src/models/qwen4exp/cli/options.cpp`
- `tests/models/qwen4exp/shipped_profiles_test.cpp` (neu)

## 5. Schnittstellen und Invarianten
1. **`dflash2.cpp:1266`:** `from_[(size_t) sess[i]]` wird unter `std::lock_guard<std::mutex> guard(from_mu_);` in ein lokales Array kopiert, bevor der Lock freigegeben wird. Es darf kein weiterer Mutex innerhalb dieses Blocks gesperrt werden (keine Lock-Order-Inversion zu `ctx_mu_`).
2. **`hc_fused.cu:2219,2326`:** `use_i8` prüft `d.major >= 9 && a.i8_down != nullptr && a.i8_up != nullptr`; wenn `!use_i8`, müssen `L.a.i8_down = nullptr;` und `L.a.i8_up = nullptr;` vor Übergabe von `L.a` an `kKernels[0]` gesetzt sein, und `:2326` ergänzt `dev_info().major >= 9 &&` (Fatbinary-Schutz).
3. **`options.cpp:37-40`:** `cli::shipped_profiles()` prüft sowohl `data/profiles/qwen4exp-48x512.prof` als auch `data/profiles/qwen4exp-40x256.prof` relativ zu `repo_root` und gibt alle vorhandenen Pfade in stabiler Reihenfolge zurück.

## 6. Abhängigkeiten
- Unabhängig von WP-1, WP-2, WP-4, WP-5; setzt Planungsfreigabe (`10-plan-freeze.md`) voraus.

## 7. Konkrete Lieferobjekte
- Korrigierte `dflash2.cpp`, `hc_fused.cu`, `options.cpp`.
- Host-C++20-Unittest `tests/models/qwen4exp/shipped_profiles_test.cpp`, der verifiziert, dass `shipped_profiles()` im Repository `qwen4exp-40x256.prof` findet.

## 8. Notwendige Tests
- Lokal: Kompilierung und Ausführung von `tests/models/qwen4exp/shipped_profiles_test.cpp` mit `clang++ -std=c++20`; statischer Check auf `.cu`-Include-Regeln und Logging-Hygiene.
- Auf Zielsystem `pythia` (`sm_86`): Build mit `CMAKE_CUDA_ARCHITECTURES=86`, `ctest -R hc_fused`, Multi-Slot-DFlash2-Lauf (`C1-Mixed`).

## 9. Definition of Done
- Alle drei Fixes exakt gemäß §5 umgesetzt, lokaler Host-Test grün, keine Layering- oder Stilverstöße.

## 10. Eskalations- und Stop-Bedingungen
- Stopp, falls in `dflash2.cpp` weitere ungeschützte Zugriffe auf `from_` außerhalb von `init`/`free` entdeckt werden (vollständiger Scan von `from_` in `dflash2.cpp` ist Pflichtbestandteil der Umsetzung).
