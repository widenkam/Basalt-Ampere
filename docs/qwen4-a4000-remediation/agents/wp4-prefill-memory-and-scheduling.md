# Agentenauftrag WP-4 — Residenz-bewusstes Prefill-Chunking & Kooperatives `BYIELD`

## 1. Rollenauftrag
Verhindere auf Einzel-GPUs mit hoher VRAM-Expertenresidenz (`>= 80 %`, wie der 16-GB-RTX-A4000 mit Qwen4-35B-A3B `UD-IQ3_XXS`), dass `prefill=auto` unnötig auf `65.536`-Obergrenzen (`21.248`-Chunks mit `5,41 GiB` Cache-Eviction) eskaliert, und aktiviere für `qwen4exp` im Multi-Slot-Modus (`max-running >= 2`) das kooperative Chunk-Raster (`prefill_alone_rows()`), damit kurze interaktive Anfragen während eines laufenden 96Ki-Prefills per `BYIELD` an einer `8.192`/`16.384`-Chunkgrenze vorgelassen werden.

## 2. Erforderliche Eingangsdokumente
- `CONTRIBUTING.md`
- `docs/qwen4-a4000-remediation/01-evidence-register.md` (`EV-06`, `EV-07`, `EV-11`)
- `docs/qwen4-a4000-remediation/03-causal-and-resource-model.md` (§2, §3)
- `docs/qwen4-a4000-remediation/04-options-and-decisions.md` (Option O6)
- `docs/qwen4-a4000-remediation/05-solution-design.md` (§5)

## 3. Erlaubte und ausgeschlossene Änderungen
- **Erlaubt:** Änderungen ausschließlich an den in §4 gelisteten `qwen4exp`-Dateien und dem zugehörigen Host-Unittest.
- **Ausgeschlossen:** Kürzung von `m.max_blocks` in `src/models/qwen4exp/prefill/layout.cpp` (in `04-options-and-decisions.md` wegen `std::max(others, qsa_set_bytes)` und Stride-Risiko verworfen!), Änderung des gemeinsamen Schedulers in `src/program/serve/session_engine.cpp` oder `serve/engine/process.py`, Überschreiben expliziter Operator-Werte (`--prefill N` oder `--prefill auto:N`).

## 4. Zuständige Dateien
- `include/basalt/models/qwen4exp/prefill_auto_cap.hpp` (neu, reine Header-Hilfsfunktion für Host-Testbarkeit)
- `src/models/qwen4exp/load/resident_plan.cpp`
- `src/models/qwen4exp/serve/qfn_session.hpp`
- `src/models/qwen4exp/serve/qfn_session.cpp`
- `src/models/qwen4exp/serve/qfn_read.cpp`
- `tests/models/qwen4exp/prefill_auto_cap_test.cpp` (neu)

## 5. Schnittstellen und Invarianten
1. **`single_gpu_auto_chunk_cap(size_t n_cards, uint64_t cache_fill_bytes, uint64_t expert_total_bytes, uint64_t max_blob)` in `prefill_auto_cap.hpp`:**
   - Liefert `16384`, wenn `n_cards <= 1 && expert_total_bytes > 0 && 5 * cache_fill_bytes >= 4 * expert_total_bytes` (d. h. `>= 80 %` der Expertenbytes im VRAM, z. B. `11,85 / 13,33 GiB = 88,9 %`).
   - Liefert andernfalls exakt den bisherigen Wert `max_blob > (3u << 19) ? 65536 : 16384` (große Streaming-Modelle mit `< 80 %` VRAM-Anteil sowie Multi-GPU-Modi bleiben zu 100 % unverändert).
2. **`QfnSession::prefill_alone_rows()` (`qfn_session.hpp` / `qfn_session.cpp`):**
   - Liefert `0`, wenn `prefill_window_rows() <= 0 || (e_.draft_cells() && !e_.batch_spec)` (insbesondere bei `max-running = 1`, Layer-Split, `--turns`, Peer-GPU oder ungeteiltem MTP-Draft-Store).
   - Liefert sonst `(int) std::min<int64_t>(16384, (std::max<int64_t>(kBetweenRows, e_.read_cap()) / kBetweenRows) * kBetweenRows)` (`8192` oder `16384`).
3. **`QfnRead::lend()` (`qfn_read.cpp:381`):**
   - Prüft vor dem `own_buffers_fit`-Block, ob `!p.lent.empty()` den aktuellen Chunk `want` bereits vollständig abdeckt (`want <= p.lent_chunk && p.sp->ring_depth() == ring_now && !ov_copied && p.first_now == first && (fixed_chunk <= 0 || want == p.sp->chunk())`). Falls ja, sofort `continue;` (kein erneutes `gpu_mem_info`, kein doppeltes `"a read lends cache slots..."`-Log und kein Zwischen-Refill bei aufeinanderfolgenden Chunks ohne `BYIELD`).

## 6. Abhängigkeiten
- Unabhängig von WP-1, WP-2, WP-3, WP-5; setzt Planungsfreigabe (`10-plan-freeze.md`) voraus.

## 7. Konkrete Lieferobjekte
- Sauber gekapselte Auto-Chunk-Funktion `prefill_auto_cap.hpp` + Einbindung in `resident_plan.cpp`.
- Kooperatives `QfnSession::prefill_alone_rows()` + Loan-Reuse-Fastpath in `qfn_read.cpp`.
- Host-C++20-Unittest `tests/models/qwen4exp/prefill_auto_cap_test.cpp` (prüft A4000-89 %-Residenzfall, 397B-Streamingfall < 80 %, 100 %-VRAM-Fall, Multi-GPU-Fall und Chunk-Grid-Rundung).

## 8. Notwendige Tests
- Lokal: Kompilierung und Ausführung von `tests/models/qwen4exp/prefill_auto_cap_test.cpp` mit `clang++ -std=c++20` sowie bestehender `serve/tests/test_parallel.py` (`BYIELD`-Protokolltests).
- Auf Zielsystem `pythia`: `L4-58k-Repro`, `L5-96Ki-Target` und `C1-Mixed` (92k-Prefill + 512-Token-Kurzrequest bei `max-running = 2`).

## 9. Definition of Done
- Alle Invarianten aus §5 erfüllt, Host-Test und `test_parallel.py` grün, 1-Slot-Pfad (`max-running = 1`) hat `prefill_alone_rows() == 0`.

## 10. Eskalations- und Stop-Bedingungen
- Stopp, falls ein Pfad identifiziert wird, bei dem `yield_admission()` den offenen Loan nicht über `end_prompt()` → `read_finish()` zurückgibt.
