# 09 — Kritische Gegenprüfung des Entwurfs (Phase D)

## 1. Offenlegung zur organisatorischen Unabhängigkeit (Abschnitt 8)

Der Aufruf getrennter Review-Subagenten (`research`, IDs `30312d2c-c6ef-433a-8377-63ba7d21d2ea` und `dbdb18a2-742c-4834-bec2-ddba47a50d95`) scheiterte seitens der Plattform mit `RESOURCE_EXHAUSTED (code 429): Individual quota reached`. Gemäß Abschnitt 8 des Auftrags wurden daher **vier getrennte, rollenspezifische Gegenprüfungs-Durchgänge direkt gegen den Quellcode** durchgeführt (`CUDA/Performance`, `Speicher/Nebenläufigkeit`, `Qualität/Benchmark`, `Integration/Betrieb`). Es wird hiermit ausdrücklich und ehrlich gekennzeichnet, dass **keine organisatorisch getrennte Mehr-Agenten-Prüfung**, sondern eine methodisch getrennte Vier-Rollen-Selbstprüfung stattgefunden hat.

---

## 2. Prüfung der 13 Pflichtfragen zur aktiven Widerlegung

1. **Ist die Ursache belegt oder nur plausibel?**
   - *Belegt (K2):* Reasoning-/Leerchunk-Verzerrung (`EV-03/04`), Skylake-AVX2-Fallback (`EV-10`), `dflash2`-Race (`EV-12`), `hc_fused`-`<sm_90`-Nullzeiger (`EV-13`), `kMaxAutoChunk=65536` durch `max_blob > 1,5 MiB` (`EV-07`), `prefill_alone_rows() == 0` (`EV-11`), Konverterfehler (`EV-16`).
   - *Nur als Hypothese (K4) geführt:* Höhe des End-to-End-Wandzeitgewinns von WP-2 und WP-4 auf `pythia` (da Hit-Rate im Decode ~99 % beträgt und PCIe 3.0 x16 die Loan-Dynamik mitbestimmt).
2. **Gibt es bereits eine passende Implementierung im Zielstand?**
   - Ja, teilweise: `ggml_cpu_dots.c:96,1965` hat bereits `#ifdef __AVX512VNNI__`-Pfade; `session_engine.cpp:2204,2301` und `deepseek41` (`session.cpp:1112`) haben bereits `yield_admission()` + `prefill_alone_rows()`; `iq_avx2_vnni.cpp` zeigt das `BASALT_IQ_EXPORT`-Muster. Unser Entwurf nutzt genau diese vorhandenen Mechanismen, statt neue Subsysteme zu erfinden.
3. **Ist der erwartete Gewinn auf dem kritischen Pfad wirksam?**
   - `BYIELD` wirkt bei Parallelbetrieb (`C1-Mixed`) direkt auf dem kritischen Wartezeitpfad des kurzen Requests (~15–25 s → <= 1 Chunk). `avx512base` wirkt auf dem synchronen Layer-Combine-Tail dünner CPU-Misses und dem 60 %-CPU-Anteil uncached nicht-fusionierter Prefill-Layer.
4. **Wird die Wartezeit nur an eine andere Stelle verschoben?**
   - **Treffer (`WF-01`):** `max-running = 2` deaktiviert in `qfn_read.cpp:144` (`o.batch > 1`) den asynchronen `begin_loan_return` und verschiebt ~0,25–0,35 s PCIe-3.0-Refill ans Ende des Prefills! Deshalb werden `C_solo_96ki` (`max-running = 1`) und `C_target_2slot` (`max-running = 2`) im Plan sauber getrennt.
5. **Wird ein seltener Miss mit einer dominanten Ursache verwechselt?**
   - Nein: In `01` (`EV-09`) und `04` (`O3`) ist explizit festgehalten, dass CPU-Decode-Misses nur ~0,5–1,0 % der Routings ausmachen und von WP-2 im reinen Decode nur ein moderater Tail-Gewinn erwartet werden darf.
6. **Entstehen Race Conditions, Use-after-free oder Synchronisationsfallen?**
   - Geprüft an `ReadingClaims` (`reading_claims.hpp:21`), `QfnRead::lend` (`qfn_read.cpp:448`), `yield_admission()` → `end_prompt()` → `read_finish()` und `Dflash2Drafter::from_mu_`. Keine verschachtelten Mutex-Locks; kein Use-after-free.
7. **Bleiben Speicherzusagen unter Parallelbetrieb gültig?**
   - Ja: Bei `98.304` `int8`-KV-Zellen (~100 MiB) + 2 Slots (~180 MiB zweiter DFlash2-Ring/Slot-State) + `700 MiB` Reserve bleiben > 82 % der Experten im VRAM; bei noch engerem VRAM greift `BWAIT` (`session_engine.cpp:2220`) statt OOM.
8. **Werden Cache-Effekte fair gemessen?**
   - Ja (`06 §2`): Vier getrennte Cache-Regime mit Nonce-erzwungenem `cache_n = 0` für Neu-Prefill-Tests und expliziter Ausweisung von `cache_n` in jedem Lauf.
9. **Ist die Lösung auf `sm_86` und ohne VNNI/VBMI tatsächlich ausführbar?**
   - Ja: `_isa_avx512_base_flags` schließt `-mavx512vnni`/`-mavx512vbmi` aus, `scales4_u8` nutzt `AVX512BW`-`vpshufb`, und `check_isa_isolation.py` prüft die Objektdateien auf verbotene Mnemonics.
10. **Wird Qualität gegen Geschwindigkeit eingetauscht?**
    - Nein: Integer-Pfade in `iq_avx512_base` sind bitidentisch; `dflash2`/`mtp` sind für Greedy-Decode verlustfrei verifiziert; keine Trunkierung oder Präzisionsabsenkung.
11. **Bleibt der Zielkontext vollständig nutzbar?**
    - Ja: `96 KiTokens = 98.304` Tokens werden in `L5-96Ki-Target` und `Q1`–`Q8` ungekürzt geprüft.
12. **Ist eine kleinere, risikoärmere Maßnahme ausreichend?**
    - Ein früher erwogener Eingriff in `Prefill::carve` (`m.max_blocks`-Kürzung in `layout.cpp:408`) wurde **verworfen**, weil `std::max(others, qsa_set_bytes)` für `T >= 2.048` durch `moe_set_bytes` dominiert wird (0 Byte Gewinn, hohes Stride-Risiko!). Ebenso wurde ein ungetesteter `hc_fp8`-CUDA-Kernel (`O5`) zurückgestellt.
13. **Kann das Projekt einen Nullbefund erkennen und akzeptieren?**
    - Ja: `06 §5` schreibt gepaarte ABBA-Läufe und die ehrliche Einstufung nicht-signifikanter Differenzen als Nullbefund verbindlich vor.

---

## 3. Klassifizierte Review-Befunde und dokumentierte Auflösung

| ID | Schweregrad | Rolle / Betroffenes Paket | Befund (mit Datei & Zeile) | Verbindliche Auflösung vor Plan Freeze | Status |
|---|---|---|---|---|---|
| **BF-01** | **BLOCKIEREND** | CUDA & Integration (`WP-2`) | `cmake/arm64.cmake:34-35` entfernt mit Regex `(_avx[0-9]*(_vnni\|_dpbusd)?\\.cpp$)` weder `iq_avx512_base.cpp` noch `ggml_dots_avx512_base`; zudem fehlte `include/basalt/ggml/ggml.h` für die C-Prototypen `*_avx512_base`. Arm64- und x86-Builds wären gebrochen. | `cmake/arm64.cmake` und `include/basalt/ggml/ggml.h` in `05 §3.1`, `07` und `agents/wp2-cpu-avx512-skylake.md` aufgenommen; Regex um `\|_base` und `EXCLUDE_FROM_ALL` um `ggml_dots_avx512_base` ergänzt. | **Gelöst** |
| **BF-02** | **BLOCKIEREND** | Integration & Benchmark (`WP-1`) | `serve/engine/modelfile.py:112` verwirft `meta.get("name")` zugunsten von `spec.alias` (`"local"`), und `serve/server.py:441` übergab keine Pack-Metadaten an `Service`. Zudem rief `Service.run_text()` (`serve/service.py:2675`) `request_timings` separat von `Service.run()` (`:2403`) auf. | Schreibbereich von `WP-1` in `05 §2`, `07` und `agents/wp1-telemetry-and-identity.md` auf `serve/engine/modelfile.py`, `serve/server.py`, `serve/service.py` korrigiert (`startup.py` ausgeschlossen) und beide Completion-Pfade (`run` + `run_text`) instrumentiert. | **Gelöst** |
| **WF-01** | **WESENTLICH** | Speicher & Performance (`WP-4`) | `o.batch > 1` (`max-running >= 2`) schaltet in `qfn_read.cpp:144` `begin_loan_return` ab → synchroner Refill kostet auf Xeon 6130 (PCIe 3.0 x16) ~0,25–0,35 s im Einzelbetrieb. | Trade-off in `03`, `06` und `08` offengelegt; getrennte Profile `C_solo_96ki` (`max-running=1`) und `C_target_2slot` (`max-running=2`) in Testmatrix verankert. | **Gelöst** |
| **WF-02** | **WESENTLICH** | CUDA (`WP-3`) | `hc_fused.cu:2219` prüfte nur `a.i8_down != nullptr` (nicht `a.i8_up`), und `:2326` prüfte unter `#if BASALT_CUDA_CC >= 90` nicht `dev_info().major >= 9` zur Laufzeit. Vollscan von `dflash2.cpp` bestätigte `:1266` als einzige ungeschützte Laufzeitstelle auf `from_`. | Beide Prüfungen in `05 §4.2` und `agents/wp3-cuda-sm86-and-dflash2-fixes.md` präzisiert. | **Gelöst** |
| **WF-03** | **WESENTLICH** | CUDA/CPU (`WP-2`) | `nvfp4_avx512.cpp` und `mxfp4_avx512.cpp` nutzen `_mm512_dpbusd_epi32` und dürfen **nicht** über `cpu_avx512_base_ok()` aufgerufen werden; `quantize_q8_K_avx512_base` und `kq256_use_type(..., cpu512)` mussten explizit zugeordnet werden. | Exakte Dispatch-Grenze in `05 §3.3` und `agents/wp2-cpu-avx512-skylake.md` festgelegt (`nvfp4_512`/`mxfp4_512` bleiben exklusiv hinter `cpu_avx512_ok()`). | **Gelöst** |
| **GF-01** | **GERINGFÜGIG** | Qualität (`WP-5`) | Binärdatei mit führendem Byte `0x23` (`'#'`) in `draft_vocab_bytes()` darf nicht als Text fehlinterpretiert werden. | Strikte UTF-8- + Nur-Ziffern/Kommentarzeilen-Prüfung vor Text-Parse in `05 §6.2` festgeschrieben. | **Gelöst** |

**Ergebnis von Phase D:** **0 offene blockierende Befunde.** Alle Planungsdokumente (`00`–`09` und `agents/*`) sind widerspruchsfrei synchronisiert.
