# 10 — Planungsabschluss und Freigabeentscheidung (Phase E — Plan Freeze)

## 1. Prüfung der 9 Pflichtvoraussetzungen vor Implementierungsbeginn (Abschnitt 9)

| # | Gate-Kriterium | Nachweisartefakt | Status |
|---|---|---|---|
| 1 | Beide Eingabedokumente vollständig ausgewertet, Widersprüche bereinigt | `00-scope-and-constraints.md`, `01-evidence-register.md` | **Erfüllt** |
| 2 | Ausgangs- (`a9e0d930a` / `307cd4c0a`) und Zielstand (`feat/qwen4-a4000-remediation`) festgelegt | `02-source-and-runtime-map.md`, `08-integration-rollout-rollback.md` | **Erfüllt** |
| 3 | Alle relevanten C++-, CUDA- und Python-Codepfade direkt am Quellcode untersucht | `02-source-and-runtime-map.md`, `03-causal-and-resource-model.md` | **Erfüllt** |
| 4 | Lösungswahl, verworfene/zurückgestellte Alternativen (`O1`, `O5`, `layout.cpp max_blocks`) dokumentiert | `04-options-and-decisions.md`, `05-solution-design.md` | **Erfüllt** |
| 5 | Monotone Messdefinitionen, ehrliche `ttfc_ms = null`-Regel & 8-teilige 96Ki-Qualitätssuite definiert | `06-measurement-and-acceptance.md` | **Erfüllt** |
| 6 | Alle 5 Arbeitspakete (`WP-1`..`WP-5`) mit disjunkten Schreibmengen und ausführbaren Agentenverträgen fertig | `07-work-packages-and-agent-contracts.md`, `agents/wp1..wp5.md` | **Erfüllt** |
| 7 | Abhängigkeiten und atomare Commit-/Integrationsreihenfolge festgelegt | `07-work-packages-and-agent-contracts.md §2` | **Erfüllt** |
| 8 | Kritische Gegenprüfung durchgeführt, alle blockierenden Befunde (`BF-01`, `BF-02`) aufgelöst | `09-independent-design-review.md` | **Erfüllt (0 offen)** |
| 9 | Betriebsschutz (keine parallele Voll-VRAM-Instanz auf 16-GB-A4000!) und 1-Kommando-Rollback beschrieben | `08-integration-rollout-rollback.md` | **Erfüllt** |

---

## 2. Eingefrorener Umsetzungsumfang (Approved Scope)

Für **Phase F (Umsetzung auf Branch `feat/qwen4-a4000-remediation`)** sind ausschließlich folgende fünf Arbeitspakete freigegeben:

1. **WP-5 (`convert`):** Korrekte `Qwen4-35B-A3B`-Modellbenennung in `qwen4exp.py`, manifestbasierte MTP-Shapes & Text-`draft_vocab` in `model_sections.py`, `--repo` & Single-Safetensors-Fallback in `mtp_fetch.py` + `test_qwen4_a3b_convert.py`.
2. **WP-1 (`serve`):** Monotone Vier-Uhren-Telemetrie (`queue_ms`, `ttft_ms`, `ttfc_ms` mit `None` + `content_missing=True` bei fehlendem sichtbarem Text, Reasoning-/Content-Trennung, Inter-Chunk-Gaps) in `Service.run()` & `Service.run_text()` sowie Pack-Identität (`pack_name`, `arch`, `quant`) in `/v1/models` `meta` bei unverändertem Alias `"local"` + `test_four_clocks_and_identity.py`.
3. **WP-3 (`qwen4exp` Fixes):** Mutex-Schutz `from_mu_` in `Dflash2Drafter::draft_pass` (`dflash2.cpp:1266`), `< sm_90`-Nullzeiger- und Fatbinary-Guard in `hc_fused.cu:2219,2326`, Registrierung von `qwen4exp-40x256.prof` in `options.cpp` + `shipped_profiles_test.cpp`.
4. **WP-4 (`qwen4exp` Prefill & Scheduling):** Residenz-bewusste Single-GPU-Obergrenze `16.384` bei `>= 80 %` VRAM-Expertenanteil (`prefill_auto_cap.hpp` / `resident_plan.cpp`), kooperatives Chunk-Raster in `QfnSession::prefill_alone_rows()` für `BYIELD` sowie Loan-Reuse-Fastpath in `QfnRead::lend()` + `prefill_auto_cap_test.cpp`.
5. **WP-2 (`cpu` Skylake-SP AVX-512):** `_isa_avx512_base_flags` (ohne VNNI/VBMI), `cpu_avx512_base_ok()`, `AVX512BW`-`scales4_u8` und VNNI-freie Integer-Pfade in `iq_avx512_base.cpp`, `ggml_dots_avx512_base`, Arm64-Schutz in `cmake/arm64.cmake` & `x86_absent.cpp`, erweiterter `tools/check_isa_isolation.py` + `iq_avx512_skylake_parity_test.cpp`.

**Ausdrücklich ausgeschlossen / zurückgestellt (kein Scope Creep in Phase F):**
- Kein Wholesale-Rebase auf `v0.7.3`/`v0.8.0+`;
- Keine Änderung an `m.max_blocks` in `src/models/qwen4exp/prefill/layout.cpp`;
- Kein ungetesteter `sm_86`-Fallback-Kernel für `hc_fp8` (`fp8_gemm.cu`);
- Keine Eingriffe in Remote-Repositories oder laufende Dienste.

---

## 3. Offene nichtblockierende Punkte für die Zielhardware-Phase

- Quantitativer Wandzeitanteil von `WP-2` (`avx512base` vs. `avx2`) und `WP-4` (`auto<=16384` vs. `21248`, `C_solo_96ki` vs. `C_target_2slot`) auf Xeon Gold 6130 + RTX A4000 (`EV-06`, `EV-10`).
- Empirischer A/B/C-Vergleich `dflash2` vs. neu konvertiertes `qwen4-mtp.basalt` vs. `--spec 0` über die 8-teilige 96Ki-Qualitätssuite (`EV-15`, `EV-17`).

---

## 4. Ausdrückliche Go-/No-Go-Entscheidung

1. **GO für Phase F (Code-Implementierung auf isoliertem Branch `feat/qwen4-a4000-remediation`) und Phase G.1 (Lokale Kompilier-, Host-C++20-, Konverter-, Server- und Statik-Verifikation):**
   - *Begründung:* Alle 9 Planungs-Gates sind erfüllt, kein blockierender Review-Befund ist offen, alle Dateigrenzen sind disjunkt und rückwärtskompatibel.
2. **BEDINGTES NO-GO / BLOCKIERT für die abschließende Produktiv-Umschaltung auf `pythia` (Phase G.2) bis zur Ausführung der Zielhardware-Abnahme:**
   - *Exakte Blockade:* Auf der lokalen Entwickler-Workstation (macOS arm64) fehlen `nvcc` (CUDA 13 / `sm_86`), die NVIDIA RTX A4000 (`16.376 MiB`), der Intel Xeon Gold 6130, der Netzwerk-/SSH-Zugriff auf LXC `pythia` sowie `/opt/qwen4-iq3xxs.basalt`.
   - *Konsequenz:* Es wird **keine vollständige Produktionsfreigabe behauptet**; stattdessen werden alle lokal ausführbaren Prüfungen erbracht und die exakten, reproduzierbaren Build-, ISA-Check-, ABBA- und 96Ki-Abnahmekommandos für `pythia` im Abschlussbericht übergeben.
