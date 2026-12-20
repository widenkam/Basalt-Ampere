# Agentenauftrag WP-5 — Konverter, Qwen4-Modellidentität & MTP-Support

## 1. Rollenauftrag
Behebe die im Konverter (`tools/convert/`) verifizierten Qwen4-35B-A3B-Fehler: (1) korrekter Default-Modellname `"Qwen4-35B-A3B ..."` statt `"Qwen3.8-Flash-Next"`, (2) dynamische MTP-Dimensionen aus `mtp-manifest.json` statt hartcodierter `2560/640/512`, (3) `--repo`-Option und Single-Safetensors-Fallback in `mtp_fetch.py` sowie (4) Unterstützung des Text-Draft-Vokabulars (`data/draft-vocab/qwen4-mtp.txt`) in `draft_vocab_bytes()`.

## 2. Erforderliche Eingangsdokumente
- `CONTRIBUTING.md`
- `docs/qwen4-a4000-remediation/01-evidence-register.md` (`EV-15`, `EV-16`)
- `docs/qwen4-a4000-remediation/02-source-and-runtime-map.md` (§2.2)
- `docs/qwen4-a4000-remediation/05-solution-design.md` (§6)

## 3. Erlaubte und ausgeschlossene Änderungen
- **Erlaubt:** Änderungen ausschließlich an den vier in §4 genannten Dateien unter `tools/convert/`.
- **Ausgeschlossen:** Änderungen am `.basalt`-v2-Binärformat, Bruch bestehender `Qwen3.8-Flash-Next`-Konvertertests, Änderungen an C++/CUDA- oder `serve/`-Dateien.

## 4. Zuständige Dateien
- `tools/convert/arch/qwen4exp.py`
- `tools/convert/model_sections.py`
- `tools/convert/mtp_fetch.py`
- `tools/convert/test_qwen4_a3b_convert.py` (neu)

## 5. Schnittstellen und Invarianten
1. **`Qwen4Exp.default_name(first_gguf, kv, sections_from=False)` (`qwen4exp.py:165`):**
   - Erkennt Qwen4-35B-A3B, wenn `kv.get("qwen4exp.embedding_length") == 2048` oder der Dateiname `qwen4[-.]35b[-.]a3b` (case-insensitive) matcht.
   - Extrahiert optionales Quant-Tag nach `qwen4[-.]35b[-.]a3b[-.](.+)$` (bzw. bei generischem Dateinamen ohne Tag nur `"Qwen4-35B-A3B"`).
   - Für `embedding_length == 2560` / `flash-next` bleibt der Rückgabewert exakt `"Qwen3.8-Flash-Next ..."` (100 % kompatibel zu `test_convert.py`).
2. **`Mtp` (`model_sections.py:567-633`):**
   - Liest `gu_shape` und `dn_shape` der beiden `MTP_EXPERTS` aus `self.manifest`, prüft Konsistenz (`len == 3`, `ne > 0`, `gu_shape == [ne, 2 * ff, h]`, `dn_shape == [ne, h, ff]`, `h % 64 == 0`, `ff % 64 == 0`) und verwendet diese Dimensionen für `expert_bytes` und `expert_chunks` (statt global festem `512/640/2560`). Ungültige Shapes werfen weiterhin `ConvertError`.
3. **`draft_vocab_bytes(path, n_vocab=None)` (`model_sections.py:635`):**
   - Unterstützt weiterhin binäre `<i4`-Dateien unverändert.
   - Erkennt Text-Draft-Vokabulare (wie `data/draft-vocab/qwen4-mtp.txt`: `#`-Kommentarzeilen + eine Dezimal-Token-ID pro Zeile), konvertiert sie nach `<i4`-Bytes und prüft Nichtleerheit sowie `0 <= id < n_vocab`.
4. **`mtp_fetch.py`:**
   - Akzeptiert `--repo` (Default `"Qwen/Qwen3.8-Flash-Next"`), sodass `--repo Qwen/Qwen4-35B-A3B` ohne Code-Edit nutzbar ist; fällt bei fehlender `model.safetensors.index.json` (HTTP 404) sauber auf `model.safetensors` zurück.

## 6. Abhängigkeiten
- Unabhängig von WP-1..WP-4; setzt Planungsfreigabe (`10-plan-freeze.md`) voraus.

## 7. Konkrete Lieferobjekte
- Aktualisierte `qwen4exp.py`, `model_sections.py`, `mtp_fetch.py`.
- Neue Unittest-Suite `tools/convert/test_qwen4_a3b_convert.py` (prüft `default_name` für Qwen4-35B-A3B & Flash-Next, `Mtp` mit `256 × 512 × 2048`-Manifest + Fehlerfälle, `draft_vocab_bytes` auf echter `data/draft-vocab/qwen4-mtp.txt` + Out-of-Range-Prüfung, `mtp_fetch` CLI-Parser).

## 8. Notwendige Tests
- `python3 -m unittest discover -s tools/convert -p 'test_*.py'`

## 9. Definition of Done
- Alle bestehenden und neuen Konverter-Unittests bestehen lokal ohne Warnungen oder Regressionen.

## 10. Eskalations- und Stop-Bedingungen
- Stopp, falls eine Binärdatei mit zufälligem `#` (`0x23`) am Anfang fälschlich als Textdatei geparst werden könnte (Text-Erkennung muss strikt prüfen, dass sämtliche Nicht-Kommentarzeilen reine ASCII-Dezimalzahlen sind oder die Datei auf `.txt` endet!).
