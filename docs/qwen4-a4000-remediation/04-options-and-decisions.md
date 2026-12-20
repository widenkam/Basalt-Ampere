# 04 — Lösungsoptionen, Entscheidungsmatrix und Auswahl

## 1. Bewertete Lösungsrichtungen (jeweils mit allen 13 Pflichtattributen)

### Option O1 — Wholesale-Repository-Update auf PR #7 (`v0.7.3`) oder PR #23 (`v0.8.0+`)
- **Konkreter Mechanismus:** Rebase von `ampere-sm86` auf Upstream `Basalt-Ada` (`v0.7.3` / `v0.8.0`).
- **Zugehöriger Quellcode:** Gesamter Baum (>630 bzw. >1.000 Commits).
- **Adressierte Ursache:** Allgemeine Upstream-Weiterentwicklung.
- **Betroffene Zielgrößen:** Alle vier Uhren und Stabilität (unvorhersehbar).
- **Voraussetzungen:** Vollständige Neukompilierung und Regressionsprüfung aller `sm_86`-Pfade.
- **Erwartete Nutzenrichtung:** Unklar; hohes Regressionsrisiko (in PR #23/Ada dokumentiert: stiller `hc_fp8`-Numerikfehler, Draft-Akzeptanzeinbruch #60, `k8v4`-Multi-Chunk-Bug #61, `i8 gemm`-Abort #62).
- **Ressourcenkosten:** Potenziell höhere 1M-Tabellenbelegung (Ada #64).
- **Qualität & Semantik:** Hohes Risiko stiller numerischer Abweichungen auf `sm_86`.
- **Nebenläufigkeit & Lebensdauer:** Großflächig geänderte Slot-/Session-Invarianten.
- **Kompatibilitäts-/Migrationsrisiko:** Hoch (CLI/Config-Änderungen).
- **Testbarkeit:** Ohne Zielhardware vorab nicht absicherbar.
- **Abbruchkriterien:** Jede nicht lokal verifizierbare Großänderung an `sm_86`-Kernels.
- **Verhältnis zu vorhandenen Funktionen:** Ersetzt stabilen `v0.7.2-ampere.1`-Stand unkontrolliert. → **Verworfen.**

### Option O2 — Vier-Uhren-Telemetrie, ehrliche `ttfc_ms`-Semantik & Pack-Identität (`serve/`)
- **Konkreter Mechanismus:** Monotone Erfassung (`time.perf_counter()`) von Queue-Zeit, Engine-TTFT (`ttft_ms`), erstem nichtleeren sichtbaren Content/Tool-Call (`ttfc_ms`, bei Ausbleiben explizit `null` + `content_missing: true`), getrennten Reasoning-/Content-Tokenzählern und -Dauern sowie Inter-Chunk-Lücken (`gap_p50_ms`, `gap_max_ms`) in `request_timings` und `Service.history`; Pack-Metadaten (`pack_name`, `arch`, `quant`) in `/v1/models` `meta` unter Beibehaltung von `id: "local"`.
- **Zugehöriger Quellcode:** `serve/service.py`, `serve/api/openai.py`, `serve/startup.py`.
- **Adressierte Ursache:** EV-02, EV-03, EV-04, EV-16 (Vermischung von `<think>`, leerem Rollen-Chunk und sichtbarem Text; blinde Modellidentität `"local"`).
- **Betroffene Zielgrößen:** Messgenauigkeit aller vier Uhren, Diagnosefähigkeit, API-Transparenz.
- **Voraussetzungen:** Python 3.12+ (vorhanden im Serverbetrieb).
- **Erwartete Nutzenrichtung:** Beseitigt 100 % der `1,02 s`-TTFT- und `205,4 t/s`-Messartefakte ohne Protokollbruch.
- **Ressourcenkosten:** Vernachlässigbar (<0,05 ms CPU, wenige Bytes pro Request).
- **Qualität & Semantik:** Unverändert (keine Änderung an Sampling oder Modellausgabe; kein Fake-Frühchunk).
- **Nebenläufigkeit & Lebensdauer:** Request-lokale Zeitstempel; Thread-sicher pro Stream-Generator.
- **Kompatibilitäts-/Migrationsrisiko:** Minimal; bestehende OpenAI- und llama.cpp-`timings`-Felder bleiben erhalten.
- **Testbarkeit:** Vollständig lokal über `serve/tests/` prüfbar.
- **Abbruchkriterien:** Bruch bestehender `test_openai_surface.py`- oder `test_server.py`-Verträge.
- **Verhältnis zu vorhandenen Funktionen:** Baut direkt auf `request_timings()` (`serve/service.py:2770`) und `model_entry()` (`:113`) auf. → **Ausgewählt (WP-1).**

### Option O3 — Skylake-SP-sicherer `avx512base`-CPU-ISA-Rung (ohne VNNI/VBMI)
- **Konkreter Mechanismus:** Trennung von `_isa_avx512_base_flags` (`F+BW+VL+DQ+BMI2+F16C+FMA`, **ohne** VNNI/VBMI) und `_isa_avx512_flags` (mit VNNI/VBMI). Laufzeit-Prädikat `cpu_avx512_base_ok()` in `expert_layout.cpp`. In `iq_avx512.cpp` Nutzung von `_mm512_shuffle_epi8` statt VBMI-`permutexvar_epi8` in `scales4_u8` sowie `#ifndef __AVX512VNNI__`-Fallback auf `vpmaddwd`+`vpaddd` (`dpwssd`) bzw. `vpmaddubsw`+`vpmaddwd` (`dpbusd`). Separates `iq_avx512_base`- und `ggml_dots_avx512_base`-Objekt für Skylake-SP; VNNI/VBMI-Objekte bleiben für neuere CPUs unverändert. Erweiterung von `tools/check_isa_isolation.py` um Verbot von `vpdp*`/`vpermb`/`vpmultishiftqb` in `*_avx512_base`-Objekten.
- **Zugehöriger Quellcode:** `CMakeLists.txt`, `include/basalt/kernels/cpu/expert_layout.hpp`, `iq_avx512.hpp`, `src/kernels/cpu/expert_layout.cpp`, `iq_avx512.cpp`, `native_expert.cpp`, `ggml/ggml_cpu_dispatch.cpp`, `tools/check_isa_isolation.py`.
- **Adressierte Ursache:** EV-09, EV-10 (unnötiger 256-Bit-AVX2-Fallback auf Xeon Gold 6130).
- **Betroffene Zielgrößen:** Ausgabeuhr (dünne CPU-Decode-Misses am kritischen Layer-Combine-Pfad) und Eingabeuhr (60 % CPU-Anteil auf uncached K-Quant-/IQ-Experten nicht-fusionierter Prefill-Layer).
- **Voraussetzungen:** CPU mit `AVX-512 F/BW/VL/DQ + BMI2` (auf Xeon Gold 6130 bestätigt).
- **Erwartete Nutzenrichtung:** Beschleunigung der CPU-Experten- und Quantisierungspfade gegenüber AVX2; Gesamtgewinn im Decode moderat (da Hit-Rate ~99 %), im uncached-Prefill und bei Cache-Druck spürbar.
- **Ressourcenkosten:** +2 kleine Objektdateien im Binary (~200 KiB); kein RAM-/VRAM-Mehrbedarf.
- **Qualität & Semantik:** Bitidentische Integer-Akkumulation (`vpmaddubsw` + `vpmaddwd` entspricht exakt `vpdpwssd`/`vpdpbusd` im Wertebereich der IQ-Skalen); identische FP32-Reduktion.
- **Nebenläufigkeit & Lebensdauer:** Zustandslose Funktionszeiger-Initialisierung vor Worker-Start.
- **Kompatibilitäts-/Migrationsrisiko:** Gering; AVX2- und AVX-512-VNNI/VBMI-Pfade bleiben erhalten.
- **Testbarkeit:** Mathematische Äquivalenz per Host-C++-Test, Binär-Instruktionsfreiheit per `objdump`/`check_isa_isolation.py`, Performance per ABBA auf Xeon 6130.
- **Abbruchkriterien:** Jedes Auftreten einer VNNI/VBMI-Instruktion im `avx512_base`-Disassembly oder Paritätsabweichung > 0 ULP im Integer-Teil.
- **Verhältnis zu vorhandenen Funktionen:** Nutzt den in `ggml_cpu_dots.c:96,1965` bereits angelegten `#ifdef __AVX512VNNI__`-Split endlich auf Skylake-SP aus. → **Ausgewählt (WP-2).**

### Option O4 — `sm_86`- & `DFlash2`-Korrektheits-/Stabilitätsfixes (`dflash2.cpp`, `hc_fused.cu`, `options.cpp`)
- **Konkreter Mechanismus:** (a) Mutex-Lock (`from_mu_`) um `from_[sess[i]]` in `Dflash2Drafter::draft_pass` (`dflash2.cpp:1266`); (b) Nullsetzen von `L.a.i8_down`/`i8_up` bei `!use_i8` in `hc_fused_read_tile` (`hc_fused.cu:2219`); (c) Registrierung von `"qwen4exp-40x256.prof"` in `cli::shipped_profiles()` (`options.cpp:37-40`).
- **Zugehöriger Quellcode:** `src/models/qwen4exp/decode/dflash2.cpp`, `src/models/qwen4exp/kernels/hc_fused.cu`, `src/models/qwen4exp/cli/options.cpp`.
- **Adressierte Ursache:** EV-12 (C++-Datenrace unter Parallelslots), EV-13 (Illegal Memory Access auf `< sm_90` bei `dense_i8 + hc8`), `02-source-and-runtime-map.md §2.1` (fehlendes A3B-Profil in `shipped_profiles`).
- **Betroffene Zielgrößen:** Speicher-/Nebenläufigkeitsstabilität, `sm_86`-Pack-Sicherheit, Profil-Erkennung.
- **Voraussetzungen:** Keine.
- **Erwartete Nutzenrichtung:** Verhindert sporadische Multi-Slot-Races in DFlash2 und GPU-Crashes auf `dense_i8 + hc8`-Packs.
- **Ressourcenkosten:** Ein uncontended Mutex-Lock pro Draft-Batch (~20 ns); 0 B VRAM/RAM.
- **Qualität & Semantik:** Behebt undefiniertes Verhalten ohne Änderung gültiger Rechenergebnisse.
- **Nebenläufigkeit & Lebensdauer:** Schließt exakt die Lock-Lücke zwischen `skip_prompt_gap` (Prefill-Chunk) und `draft_pass` (Batch-Decode).
- **Kompatibilitäts-/Migrationsrisiko:** Minimal (lokale 3-Zeilen-Fixes).
- **Testbarkeit:** Host-Test für `shipped_profiles`, Code-/Thread-Audit, `compute-sanitizer` auf `sm_86`.
- **Abbruchkriterien:** Keine (reine Fehlerbehebungen).
- **Verhältnis zu vorhandenen Funktionen:** Vervollständigt vorhandene `< sm_90`- und Threading-Guards. → **Ausgewählt (WP-3).**

### Option O5 — `sm_86`-Fallback für `hc_fp8` (`fp8_a8_gemm` / `gr_up_mix_f8`)
- **Konkreter Mechanismus:** Dequantisierung von FP8-E4M3 nach BF16/INT8 auf `< sm_89` in `fp8_gemm.cu` und `kernels_body.inc` (analog PR #6).
- **Zugehöriger Quellcode:** `src/kernels/cuda/fp8_gemm.cu`, `src/models/qwen4exp/prefill/kernels_body.inc`.
- **Adressierte Ursache:** EV-14 (`fp8_a8_gemm requires sm_89` bei `hc_fp8`-Packs).
- **Betroffene Zielgrößen:** Pack-Kompatibilität für *fremde* `hc_fp8`-Packs (nicht für `/opt/qwen4-iq3xxs.basalt`, das bereits `hc8` nutzt!).
- **Bewertung & Grund für Zurückstellung:** Ohne lokales `nvcc` und `sm_86`-GPU kann ein neuer CUDA-FP8-Dequant-Kernel vorab nicht numerisch gegen den stillen `hc_fp8`-Korruptionsfall aus PR #23 validiert werden, und das Zielpack auf `pythia` nutzt bereits `--compat-bf16` (`hc8`). → **Zurückgestellt** (explizit als separates Hardware-Folgeticket dokumentiert, kein ungeprüfter CUDA-Kernel-Blindflug).

### Option O6 — Residenz-bewusstes Single-GPU-Prefill-Chunking & Kooperatives Multi-Slot-`BYIELD` (`qwen4exp`)
- **Konkreter Mechanismus:**
  1. **Single-GPU `kMaxAutoChunk` bei hoher VRAM-Residenz (`resident_plan.cpp:104-106`):** Auf einer einzelnen GPU (`o.gpus.cards.size() <= 1`), deren VRAM-Cache bereits `>= 80 %` der gesamten Expertenbytes hält (`5 * cache_fill_bytes >= 4 * expert_total_bytes`), bleibt `kMaxAutoChunk` für `prefill=auto` bei `16.384` statt wegen einzelner dynamischer `UD`-Layer (`max_blob > 1,5 MiB`) auf `65.536` zu springen. Explizites `--prefill N` und `--prefill auto:N` bleiben unangetastet.
  2. **Kooperatives Chunk-Raster für `BYIELD` (`qfn_session.hpp:21`, `qfn_read.cpp:381`):** `QfnSession::prefill_alone_rows()` gibt im Single-GPU-Batchmodus (`prefill_window_rows() > 0 && (!e_.draft_cells() || e_.batch_spec)`) ein am `kBetweenRows`-Raster (`8.192`) ausgerichtetes Chunk-Maß zurück (z. B. `16.384` bzw. `8.192`), analog `deepseek41` (`session.cpp:1112`). In `QfnRead::lend()` wird bei bereits offenem, passendem Loan (`!p.lent.empty()`) die redundante `own_buffers_fit`-Abfrage und doppelte Logausgabe übersprungen.
  3. **Verworfene Untervariante (`m.max_blocks`-Kürzung in `layout.cpp`):** Mathematisch geprüft und **verworfen**, weil `moe_set_bytes` (`~2,85 GiB` @ 21k, `~1,1 GiB` @ 8k) in `std::max(others, qsa_set_bytes)` für alle `T >= 2.048` ohnehin größer als `qsa_set_bytes` ist (0 Byte Ersparnis!) und eine kleinere `max_blocks`-Stride bei späteren Chunks jenseits der Anfangstiefe `sel_scores` korrumpieren könnte. Stattdessen senkt `max-context = 131072` im Zielprofil regulär sowohl `suffix-draft` (-224 MiB/Slot) als auch `sel_scores` für Kleinchunks.
- **Zugehöriger Quellcode:** `src/models/qwen4exp/load/resident_plan.cpp`, `src/models/qwen4exp/serve/qfn_session.hpp`, `src/models/qwen4exp/serve/qfn_session.cpp`, `src/models/qwen4exp/serve/qfn_read.cpp`.
- **Adressierte Ursache:** EV-06, EV-07, EV-11 (`5,41 GiB`-Loan verdrängt 45 % des Experten-Caches; 25-s-Blockade kurzer Requests während eines 96Ki-Prefills).
- **Betroffene Zielgrößen:** Eingabeuhr (weniger PCIe-Eviction/Refill), Sichtbarkeits- & Ausgabeuhr unter Parallelbetrieb (`BYIELD` an 8k/16k-Chunkgrenzen statt nach 98k Tokens!).
- **Voraussetzungen:** `max-running >= 2` und `prompt-cache` aktiv (Default `1`) für `BYIELD`; für `max-running = 1` bleibt `prefill_window_rows() == 0` und damit `prefill_alone_rows() == 0` (null Overhead im 1-Slot-Modus!).
- **Erwartete Nutzenrichtung:** Drastische Senkung der Wartezeit kurzer interaktiver Anfragen während laufender 96Ki-Prefills (von voller Rest-Prefilldauer auf maximal einen `8.192`/`16.384`-Chunk); geringere Cache-Verdrängung bei `prefill=auto` auf 16-GB-Karten mit `UD-IQ3_XXS`.
- **Ressourcenkosten:** Bei `max-running = 2` ca. `+180 MiB` VRAM für zweiten DFlash2-Ring/Slot-State; `> 82 %` Experten-Cache bleiben bei 96Ki aktiv im VRAM.
- **Qualität & Semantik:** Unverändert (Chunk-Grenzen ändern höchstens FP-Rundungs-Near-Ties auf dem regulären 8k/16k-Grid, dokumentiert in `qfn_read.cpp:319`).
- **Nebenläufigkeit & Lebensdauer:** Bei `r.between == false` bleibt `p.lent` über alle Chunks offen (kein Zusatz-Refill ohne `BYIELD`); bei `BYIELD` ruft `yield_admission()` regulär `end_prompt()` → `read_finish()` auf und gibt den Loan sauber frei.
- **Kompatibilitäts-/Migrationsrisiko:** Gering; explizite `--prefill`-Werte behalten Vorrang.
- **Testbarkeit:** Unit-Tests für Chunk-Deckel und `BYIELD`-Protokoll (`serve/tests/test_parallel.py`), Parallel-Abnahmetest auf `pythia`.
- **Abbruchkriterien:** Jeglicher Zustandskonflikt bei `BYIELD`-Resume mit `dflash2` oder `mtp` oder Regression der Solo-Prefillrate > 3 % im ABBA-Lauf.
- **Verhältnis zu vorhandenen Funktionen:** Aktiviert das in `session_engine.cpp:2204,2301` und `deepseek41` bereits vorhandene `yield_admission()`-Protokoll für `qwen4exp`. → **Ausgewählt (WP-4).**

### Option O7 — Konverter- und MTP-Korrekturen (`tools/convert/`)
- **Konkreter Mechanismus:** (a) `Qwen4Exp.default_name()` erkennt Qwen4-35B-A3B anhand `qwen4exp.embedding_length == 2048` bzw. Dateinamenstamm `qwen4[-.]35b[-.]a3b` und setzt `"Qwen4-35B-A3B <quant>"` statt `"Qwen3.8-Flash-Next"`; (b) `Mtp` liest `(ne, ff, h)` dynamisch aus `mtp-manifest.json` (`gate_up_proj`/`down_proj` Shapes, Fallback `512/640/2560`); (c) `mtp_fetch.py` erhält `--repo`; (d) `draft_vocab_bytes()` akzeptiert neben binärem `int32` auch das Repo-Textformat (`data/draft-vocab/qwen4-mtp.txt` mit `# n_vocab=...` und einer Token-ID pro Zeile).
- **Zugehöriger Quellcode:** `tools/convert/arch/qwen4exp.py`, `tools/convert/model_sections.py`, `tools/convert/mtp_fetch.py`, `tools/convert/test_convert.py`.
- **Adressierte Ursache:** EV-15, EV-16 (falscher Pack-Headername `"Qwen3.8-Flash-Next"`, scheiternde Qwen4-MTP-Konvertierung).
- **Betroffene Zielgrößen:** Reproduzierbare Modellidentität, sauberer A/B-Vergleich `dflash2` vs. `mtp` ohne Drittanbieter-Patch.
- **Voraussetzungen:** Python 3.10+ mit `numpy`.
- **Erwartete Nutzenrichtung:** Behebt 100 % der Konverter-Blockaden für Qwen4-35B-A3B.
- **Ressourcenkosten:** Keine Laufzeitkosten.
- **Qualität & Semantik:** Bestehende `.basalt`-Packs bleiben voll kompatibel; neu konvertierte Packs tragen den korrekten Namen.
- **Nebenläufigkeit & Lebensdauer:** Offline-Tool.
- **Kompatibilitäts-/Migrationsrisiko:** Sehr gering; Flash-Next-Tests (`embedding_length == 2560`) bleiben unverändert grün.
- **Testbarkeit:** Vollständig lokal über `tools/convert/test_*.py` testbar.
- **Abbruchkriterien:** Bruch bestehender `test_convert.py`-Tests.
- **Verhältnis zu vorhandenen Funktionen:** Macht bestehende MTP-/Qwen4-Konvertierung generisch für beide `qwen4exp`-Modellgrößen (`kFlash` und `kA3b`). → **Ausgewählt (WP-5).**

---

## 2. Entscheidungsmatrix und gewähltes Maßnahmenpaket

| Option | Ursache belegt? | Kritischer Pfad / Zielnutzen | Risiko | Lokal testbar? | Entscheidung |
|---|---|---|---|---|---|
| **O1** Wholesale-Rebase (`v0.7.3`/`v0.8.0`) | Nein | Unbestimmt, hohe Regressionsgefahr | Sehr hoch | Nein | **Verworfen** |
| **O2** Vier-Uhren-Telemetrie & Pack-Identität | Ja (K2) | Ehrliche TTFT/TTFC, Reasoning-Trennung, Pack-Meta | Sehr gering | **Ja (100 %)** | **WP-1 (Freigegeben)** |
| **O3** Skylake-SP `avx512base`-ISA-Rung | Ja (K2) | 512-Bit-ZMM statt AVX2 für CPU-Misses & Prefill-Share | Gering | **Teilweise (Math + Disasm)** | **WP-2 (Freigegeben)** |
| **O4** `dflash2`-Race, `hc_fused`-`<sm_90`, A3B-Profil | Ja (K2) | Multi-Slot-Racefix & `sm_86`-Crashschutz | Sehr gering | **Teilweise (Host + Audit)** | **WP-3 (Freigegeben)** |
| **O5** `sm_86`-Fallback für `hc_fp8` | Ja (K2, anderes Pack) | Nicht aktiv auf bestehendem `hc8`-Pack | Mittel–hoch ohne GPU | Nein | **Zurückgestellt** |
| **O6** Residenz-`kMaxAutoChunk` & `BYIELD`-Grid | Ja (K2) | Weniger Cache-Eviction + schnelle Kurzrequests parallel zu 96Ki | Gering–mittel | **Teilweise (Protokoll + Host)** | **WP-4 (Freigegeben)** |
| **O7** Konverter- & Qwen4-MTP-Fixes | Ja (K2) | Korrekter Modellname + baubares Qwen4-MTP-Pack | Sehr gering | **Ja (100 %)** | **WP-5 (Freigegeben)** |

Zusätzlich wird das **Betriebs- und Konfigurationsprofil v2** (`max-context = 131072` für das 96Ki-Ziel, `max-running = 2`, explizites `answer-room` / `reasoning-budget-tokens`, `drafter = dflash2`, unveränderter Alias `"local"`) als risikoarme Konfigurationsreferenz in `06` und `08` spezifiziert und gegen die unveränderte Baseline (`1048576`, `max-running = 1`) abgegrenzt.
