# Agentenauftrag WP-1 — Vier-Uhren-Telemetrie & Pack-Identität

## 1. Rollenauftrag
Implementiere im Python-Serving-Layer (`serve/`) eine monotone Vier-Uhren-Telemetrie (Queue, Prefill/Engine-TTFT, erster sichtbarer Content `ttfc_ms` mit expliziter `content_missing`-Markierung, Reasoning-/Content-Trennung, Inter-Chunk-Gaps) sowie die Ausweisung der Pack-Identität in `/v1/models` `meta` unter vollständiger Wahrung der bestehenden OpenAI-API und des Modell-Alias `"local"`.

## 2. Erforderliche Eingangsdokumente
- `docs/qwen4-a4000-remediation/00-scope-and-constraints.md`
- `docs/qwen4-a4000-remediation/01-evidence-register.md` (`EV-02`, `EV-03`, `EV-04`, `EV-16`)
- `docs/qwen4-a4000-remediation/05-solution-design.md` (§2)
- `docs/qwen4-a4000-remediation/06-measurement-and-acceptance.md` (§1)

## 3. Erlaubte und ausgeschlossene Änderungen
- **Erlaubt:** Erweiterung von `serve/engine/modelfile.py` (`pack_name`), `serve/server.py` (Weitergabe `pack_name`/`arch` an `Service`), `serve/service.py` (`request_timings()`, `Service.run()`, `Service.run_text()`, `Service.model_entry()`) sowie Erstellung von `serve/tests/test_four_clocks_and_identity.py`.
- **Ausgeschlossen:** Veränderung des initialen SSE-Rollenchunks in `serve/api/openai.py:99`, Änderung von `row["id"]` in `/v1/models`, Änderung des Positionsformats von `done_line()`, Eingriffe in `serve/startup.py`, C++/CUDA-Dateien oder `tools/convert/`.

## 4. Zuständige Dateien
- `serve/engine/modelfile.py`
- `serve/server.py`
- `serve/service.py`
- `serve/tests/test_four_clocks_and_identity.py` (neu)

## 5. Schnittstellen und Invarianten
1. Alle Zeitdifferenzen in `Service.run()` und `Service.run_text()` für `queue_ms`, `ttft_ms`, `ttfc_ms`, `reasoning_ms`, `content_ms`, `gap_p50_ms`, `gap_max_ms` basieren auf `time.perf_counter()`.
2. **Ehrliche `ttfc_ms`-Invariante:** Wurde bis Request-Ende kein nichtleeres `Event(kind="content", text=...)` und kein `tool_start`/`tool_call` erzeugt, MUSS `timings["ttfc_ms"] is None` und `timings["content_missing"] is True` gelten. Niemals darf die Gesamtlaufzeit ersatzweise in `ttfc_ms` stehen.
3. Alle bestehenden 3-Argument-Aufrufe `request_timings(prompt_tokens, generated, last)` geben exakt dasselbe Dict wie zuvor zurück (keine unerwarteten Zusatzschlüssel, wenn die neuen Keyword-Argumente nicht übergeben wurden).
4. `/v1/models` liefert weiterhin `id: self.model` (`"local"`), ergänzt aber in `meta` (neben `n_ctx`) vorhandene Pack-Headerfelder `pack_name`, `arch` und optional `quant` (keine Dateisystempfade leaken!).

## 6. Abhängigkeiten
- Keine Code-Abhängigkeit zu WP-2..WP-5; setzt Planungsfreigabe (`10-plan-freeze.md`) voraus.

## 7. Konkrete Lieferobjekte
- Aktualisierte `serve/service.py` und `serve/startup.py`.
- Umfassende Unit-Tests in `serve/tests/test_four_clocks_and_identity.py` für: (a) Reasoning-only-Antwort (`max_tokens=16` → `ttfc_ms=None`, `content_missing=True`, `ttft_ms != None`), (b) Reasoning + Content (`ttft_ms < ttfc_ms`, `reasoning_n`, `content_n`, Gap-Statistik), (c) Rückwärtskompatibilität von `request_timings()` und `done_line()`, (d) `/v1/models` `id == "local"` mit `meta.pack_name` & `meta.arch`.

## 8. Notwendige Tests
- `python3 -m unittest serve/tests/test_four_clocks_and_identity.py`
- Gesamte bestehende Server-Testsuite (`serve/tests/test_openai_surface.py`, `test_server.py`, `test_parallel.py`, `test_done_line_tallies.py`, `test_startup.py`).

## 9. Definition of Done
- Alle neuen und bestehenden `serve/tests` laufen grün; alle 4 Invarianten aus §5 sind durch automatisierte Assertions abgedeckt.

## 10. Eskalations- und Stop-Bedingungen
- Stopp und Eskalation, falls ein bestehender OpenAI-/Router-/Startup-Test durch zusätzliche Felder in `timings` oder `meta` bricht.
