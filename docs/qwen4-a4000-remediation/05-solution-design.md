# 05 — Vollständiger Technischer Lösungsentwurf

## 1. Architekturprinzipien und Kompatibilitätsgarantien

1. **Keine stillen Semantik- oder API-Brüche:** `/v1/chat/completions` (Streaming & Non-Streaming) und `/v1/models` behalten ihr OpenAI-Schema und die Modell-ID `"local"`. Bestehende `.basalt`-v2-Packs (`/opt/qwen4-iq3xxs.basalt`) und Config-Dateien (`/opt/local-llm.json`) laden ohne Konvertierungszwang.
2. **Strikte Plattform- und Schichttrennung (`CONTRIBUTING.md`):** CPU-Pfade prüfen Fähigkeiten ausschließlich per CPUID/XGETBV zur Laufzeit; Modellcode in `src/models/qwen4exp/` verletzt keine `check_model_layering.py`-Grenzen; C++-Logging läuft ausschließlich über `basalt::log::*`.

---

## 2. Detailentwurf WP-1: Vier-Uhren-Telemetrie & Pack-Identität (`serve/`)

### 2.1 Monotone Zeitstempel und Metrik-Invarianten in `Service.run()` und `Service.run_text()` (`serve/service.py`)
In beiden Ausführungspfaden (`Service.run()` für `/v1/chat/completions`, `/v1/responses`, `/v1/messages` sowie `Service.run_text()` für `/v1/completions`) wird eine monotone Uhr (`time.perf_counter()`) geführt:
- `t_arrive`: Eintritt in `Service.run()` vor Slot-/FIFO-Warteschlange;
- `t_start`: Zuteilung des Engine-Slots / Übergabe an `engine.generate()`;
- `t_first_tok`: Empfang des ersten intern erzeugten Tokens aus der Engine (unabhängig davon, ob der Reply-Parser es als `reasoning`, `content` oder `tool_*` klassifiziert);
- `t_first_content`: Empfang des **ersten nichtleeren sichtbaren Ereignisses** (`ev.kind == "content" and bool(ev.text)` oder `ev.kind in ("tool_start", "tool_call")`); bleibt `None`, falls bis Streamende kein sichtbarer Content/Tool-Call emittiert wurde!
- `t_last_visible` & `visible_gaps_ms`: Zeitabstände aufeinanderfolgender sichtbarer Ausgabe-Ereignisse (`content` / `tool_*`), daraus `gap_p50_ms` und `gap_max_ms` (nur gesetzt bei `>= 2` sichtbaren Chunks).
- `t_done`: Abschluss nach Engine-`DONE`.

**Kritische Invariante gegen Schein-TTFT (EV-03):**
- Wenn `t_first_content is None` (z. B. `max_tokens=16` erschöpft in `<think>` oder leere Antwort), ist **`ttfc_ms = None`** und **`content_missing = True`**. Es wird **niemals** `t_done - t_arrive` als `ttfc_ms` eingesetzt.
- Der initiale SSE-Headerchunk `delta={"role": "assistant", "content": ""}` in `openai_chunks()` (`serve/api/openai.py:99`) bleibt für OpenAI-Client-Kompatibilität unverändert, fließt aber **nicht** in `ttft_ms` oder `ttfc_ms` ein.

### 2.2 Erweiterung von `request_timings()` (`serve/service.py:2770`)
Signatur bleibt rückwärtskompatibel für alle bestehenden 3-Argument-Aufrufe:
```python
def request_timings(
    prompt_tokens: int,
    generated: int,
    last: dict,
    *,
    windows: int = 0,
    window_tokens: int = 0,
    queue_ms: float | None = None,
    ttft_ms: float | None = None,
    ttfc_ms: float | None = None,
    content_missing: bool | None = None,
    reasoning_n: int | None = None,
    reasoning_ms: float | None = None,
    content_n: int | None = None,
    content_ms: float | None = None,
    gap_p50_ms: float | None = None,
    gap_max_ms: float | None = None,
) -> dict | None:
```
- Alle bestehenden llama.cpp-Felder (`cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_token_ms`, `predicted_per_second`, `decode_windows`, `decode_window_tokens`, `draft_n`, `draft_n_accepted`) bleiben unverändert.
- Optionale Vier-Uhren-Felder werden nur serialisiert, wenn sie vom Aufrufer übergeben wurden (`is not None`), wobei `ttfc_ms` bei `content_missing is True` explizit als `"ttfc_ms": None, "content_missing": True` im JSON erscheint!
- `Service.history` speichert zusätzlich `queue_ms`, `ttfc_s` (`None` falls `content_missing`), `content_missing`, `reasoning_tokens` und `gap_max_ms`. `done_line()` behält sein exaktes Positionsformat für alle bestehenden Tests bei.

### 2.3 Pack-Identität in `/v1/models` (`serve/engine/modelfile.py`, `serve/server.py`, `serve/service.py`)
- `serve/engine/modelfile.py:112` bewahrt `pack_name = meta.get("name")` (zusätzlich zu `model_name = spec.alias or meta.get("name") or "basalt"`) im `cfg`-Dict und reicht `pack_name` sowie `arch` in `serve/server.py:441` an `Service` weiter.
- `row["id"]` in `Service.model_entry()` bleibt unverändert `self.model` (`"local"`).
- `row["meta"]` behält `"n_ctx": n_ctx` und ergänzt (ohne Dateisystempfade offenzulegen), sofern vorhanden:
  - `"pack_name"` (aus dem `.basalt`-Header `meta.name`, z. B. `"Qwen4-35B-A3B UD-IQ3_XXS"` bzw. im Altpack `"Qwen3.8-Flash-Next"`),
  - `"arch"` (aus `gguf_kv["general.architecture"]`, z. B. `"qwen4exp"`),
  - `"quant"` (aus `self.engine.info.get("quant")` nach Engine-`INFO`).

---

## 3. Detailentwurf WP-2: Skylake-SP `avx512base`-CPU-ISA-Rung

### 3.1 Compiler-Flags, Header und Arm64-Schutz (`CMakeLists.txt`, `cmake/arm64.cmake`, `include/basalt/ggml/ggml.h`)
- Definition eines neuen Flag-Satzes neben `_isa_avx512_flags`:
  - **GCC/Clang:** `set(_isa_avx512_base_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-mbmi2")` (keine `-mavx512vnni`, keine `-mavx512vbmi`).
  - **MSVC:** `set(_isa_avx512_base_flags "/arch:AVX512;-D__F16C__=1")` (keine `-D__AVX512VNNI__=1`, keine `-D__AVX512VBMI__=1`).
- **Dedizierte Übersetzungseinheiten für Skylake-SP (`x86_64`):**
  1. `src/kernels/cpu/iq_avx512_base.cpp` (übersetzt `iq_avx512.cpp` unter `#define BASALT_IQ512_EXPORT(name) name##_base` mit `_isa_avx512_base_flags`). Ein eigener `ggml_dots_avx512_base`-Build wurde bewusst **weggelassen** — Begründung und Beleg im Erratum §3.4.
- **Arm64-Buildschutz (`cmake/arm64.cmake:34-35`):** Erweiterung des Drop-Regex auf `(_avx[0-9]*(_vnni|_dpbusd|_base)?\\.cpp$|...)`, ergänzt um `_base`-Stubs in `src/kernels/cpu/x86_absent.cpp`.
- Die bestehenden VNNI+VBMI-Objekte (`iq_avx512.cpp`, `ggml_dots_avx512`, `nvfp4_avx512.cpp`, `mxfp4_avx512.cpp`, `expert.cpp` Q2_0) bleiben mit `_isa_avx512_flags` hinter `cpu_avx512_ok()` vollständig erhalten.

### 3.2 Intrinsics-Anpassungen in `src/kernels/cpu/iq_avx512.cpp`
1. **`scales4_u8` (`:172-180`):** Ersetzt `_mm512_permutexvar_epi8(idx, _mm512_set1_epi32((int) packed))` generell durch `_mm512_shuffle_epi8(_mm512_set1_epi32((int) packed), idx)` (`vpshufb zmm`, reines `AVX512BW`, 1 Zyklus Latenz, bitidentisch auf allen AVX-512-CPUs, da `packed` in jeder 128-Bit-Lane identisch wiederholt wird und `idx` nur Indizes `0..3` enthält).
2. **VNNI-freie Punktprodukte (`#if defined(__AVX512VNNI__)` vs. `#else`):**
   - `dpwssd_epi32_compat(acc, a16, b16)`: unter `__AVX512VNNI__` `_mm512_dpwssd_epi32(acc, a16, b16)`, sonst `_mm512_add_epi32(acc, _mm512_madd_epi16(a16, b16))`.
   - `dpbusd_epi32_compat(acc, u8, s8)`: unter `__AVX512VNNI__` `_mm512_dpbusd_epi32(acc, u8, s8)`, sonst `_mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(u8, s8), _mm512_set1_epi16(1)))`.
   - **Wertebereichs-Invariante (kein Überlauf/Sättigungsunterschied):** In `iq1s/iq1m/iq2/iq3` sind die positiven Vorfaktoren in `u8` höchstens `15` (`|g| * ls <= 15`) bzw. in `a16` Ergebnisse von `_mm512_maddubs_epi16(g, ys)` mit `g <= 11`, `|ys| <= 127` (`|a16| <= 2.794`) und `|sc| <= 130`; `2.794 * 130 * 2 = 726.440 << INT32_MAX`, und `-32768 * -32768` tritt unmöglich auf. Damit sind beide Pfade **exakt bitidentisch**.

### 3.3 Laufzeit-CPUID-Dispatch & ISA-Isolationswächter
- `src/kernels/cpu/expert_layout.cpp`:
  - `cpu_avx512_ok()` bleibt unverändert (`OS-ZMM && F && BW && VL && DQ && VNNI && VBMI && BMI2`).
  - Neu: `cpu_avx512_base_ok()` prüft `OS-ZMM (`XCR0[7:5] == 0b111 && XCR0[2:1] == 0b11`) && F && BW && VL && DQ && BMI2 && F16C && FMA`.
- Dispatch-Kaskade in `native_expert.cpp` und `ggml_cpu_dispatch.cpp`:
  - `if (cpu_avx512_ok())` → VNNI/VBMI (`iq512_*`, `quantize_q8_K_avx512`, `ggml_dots_avx512`, sowie exklusiv `nvfp4_512_*` und `mxfp4_512_*`);
  - `else if (cpu_avx512_base_ok())` → Skylake-512-Bit-ZMM (`iq512_*_base`, `iq1s_512_*_base`, `iq_exact_512_*_base`, `quantize_q8_K_avx512_base`; `kq256_use_type` erhält `cpu512 = avx512 || avx512_base`);
  - `else if (avx_vnni / avx2)` → AVX2-Pfade → `scalar`.
- `tools/check_isa_isolation.py`:
  - Erlaubt EVEX in `iq_avx512_base` (außerhalb statischer Initialisierer), **verbietet** in `*_avx512_base`-Objekten jedoch explizit VNNI-/VBMI-/VBMI2-/GFNI-Mnemonics (`vpdpbusd`, `vpdpbusds`, `vpdpwssd`, `vpdpwssds`, `vpermb`, `vpermi2b`, `vpermt2b`, `vpmultishiftqb`).

### 3.4 Erratum (2026-12-19): `ggml_dots_avx512_base` entfällt — Bit-Exaktheits-Vertrag der ggml-Dot-Produkte

Der ursprüngliche Entwurf (§3.1, §3.3) sah einen `ggml_dots_avx512_base`-Build vor
(`ggml_get_type_traits_cpu_avx512_base`, `ggml_mxfp8_q8_0_prep/rows_avx512_base`), der auf
Nicht-VNNI-CPUs die Traits-Tabelle und die MXFP8-Zeilen übernimmt. Die Verifikation auf pythia
(Xeon Gold 6130, Skylake-SP: F/BW/VL/DQ ohne VNNI/VBMI, CT 201, CUDA 13.3, `sm_86`) hat gezeigt,
dass dieser Build den Bit-Exaktheits-Vertrag bricht:

- **Symptom:** `nvfp4_cpu_rows_test` („the card's formula bit for bit: FAIL") und
  `iq1s_parity --cpu` („NVFP4 … ggml-identical NO") auf WP-2-HEAD — beide Tests bestehen
  bitidentisch auf der Baseline `a9e0d93` (gleiche Maschine, gleiches Build-Setup).
- **Ursache:** Die Referenz in `tests/kernels/cpu/nvfp4_cpu_rows_test.cpp:268` holt den Dot über
  `ggml_get_type_traits_cpu(...)->vec_dot` — den Runtime-Dispatcher. Auf Base-CPUs lieferte er
  daraufhin die Base-kompilierte Tabelle. NVFP4/MXFP8-Dot-Produkte sind Float-Akkumulationen:
  eine Base-Flag-Kompilierung (512-Bit-Auto-Vektorisierung ohne VNNI) reassociiert die Summation
  gegenüber dem AVX2-Build, mit dem die tatsächlich laufenden Zeilen-Kernels (`nvfp4_256_gu_rows`,
  `mxfp8_*_avx2`) bitweise gleich sind. `memcmp` schlägt daher fehl, obwohl beide Seiten für sich
  korrekt sind. Q8_0/Q5_0-K-Quant-Dots sind Integer-Akkumulationen (exakt, ordnungsunabhängig) —
  ihre Tests bestehen beide Varianten, was die Ursache eingrenzt.
- **Fix:** Der ggml-Dispatch (`src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp`) kennt die Base-Stufe
  nicht mehr: `ggml_get_type_traits_cpu`, `ggml_mxfp8_q8_0_prep` und `ggml_mxfp8_q8_0_rows`
  wählen auf Nicht-VNNI-CPUs den AVX2-Build — derselbe Bit-Vertrag wie die Baseline. Die
  Base-Stufe deckt weiterhin ausschließlich die i-quant-Zeilen (`iq_avx512_base.cpp`,
  `iq512_*_base` in `native_expert.cpp`) und `quantize_q8_K_avx512_base` (explizite Intrinsics,
  keine Float-Reduktion — `max` ist exakt); der Parity-Test
  `iq_avx512_skylake_parity_test` vergleicht diese direkt gegen das skalarreferenz-Modell.
- **Beleg nach dem Fix:** `iq1s_parity --cpu` und `nvfp4_cpu_rows_test` bitidentisch grün auf
  pythia (CT 201); `ctest -L cpu` 136/138 — die zwei roten (`model_layering`, `pdl_order`) sind
  Vorbestand und auf der Baseline identisch rot; `check_isa_isolation.py --selftest` und
  Build-Scan ohne Verstöße.
- **Nebenbefund (dokumentiert, nicht geändert):** `kq256_use_type` erhält weiterhin
  `cpu512 = avx512 || avx512_base` (§3.3). Auf Base-CPUs bedeutet das für `Q5_0`/`Q8_0`
  (`return !avx512`, `native_expert.cpp:90`) den Wechsel vom `gu_rows_kq`-Fastpfad in den
  generischen Pfad — bit-exakt gegen die Kartenformel verifiziert (Q8_0-Test grün),
  Performance-Neutralität für Nicht-VNNI-CPUs aber nicht gemessen. `Q2_K`–`Q6_K`
  (`kq256_kquant`) sind unberührt (`return true`), `Q5_1` nur bei `nt < 3`.

---

## 4. Detailentwurf WP-3: `sm_86`- & `DFlash2`-Korrektheitsfixes

1. **`src/models/qwen4exp/decode/dflash2.cpp:1266` (`Dflash2Drafter::draft_pass`):**
   - Vor der Schleife `for (int i = 0; i < count; ++i)` wird `from_[(size_t) sess[i]]` unter `std::lock_guard<std::mutex> guard(from_mu_);` in ein lokales Stack-Array `int64_t sess_from[kMaxBatch]` kopiert, exakt passend zum bestehenden Lock in `:1190` und `skip_prompt_gap`. Lock-Haltedauer < 50 ns, keine Verschachtelung mit anderen Locks (`ctx_mu_` wird nicht gleichzeitig gehalten → Deadlock-frei).
2. **`src/models/qwen4exp/kernels/hc_fused.cu:2219,2326` (`hc_fused_read_tile` & `HC_FUSED_READ`):**
   - In `:2219` wird `const bool use_i8 = d.major >= 9 && a.i8_down != nullptr && a.i8_up != nullptr;` geprüft und direkt danach `if (!use_i8) { L.a.i8_down = nullptr; L.a.i8_up = nullptr; }` gesetzt. In `:2326` wird zusätzlich `dev_info().major >= 9 &&` geprüft (Fatbinary-Schutz). Da `hc_fused_a3b.cu` `hc_fused.cu` einbindet, deckt dies sowohl `kFlash` als auch `kA3b` (`N=2048`) ab.
3. **`src/models/qwen4exp/cli/options.cpp:37-40` (`shipped_profiles`):**
   - Prüft in `cli::shipped_profiles()` zusätzlich `data/profiles/qwen4exp-40x256.prof` und nimmt es bei Existenz in den Rückgabevektor auf.

---

## 5. Detailentwurf WP-4: Residenz-bewusstes Prefill-Chunking & Kooperatives `BYIELD`

1. **`src/models/qwen4exp/load/resident_plan.cpp:104-106`:**
   - Einführung von `const bool mostly_in_vram = expert_total_bytes > 0 && 5 * cache_fill_bytes >= 4 * expert_total_bytes;` (`>= 80 %` der Experten im VRAM).
   - `kMaxAutoChunk`: Auf Einzel-GPU (`o.gpus.cards.size() <= 1`) gilt `16384`, sobald `experts_in_vram || mostly_in_vram` zutrifft; nur wenn auf einer Einzel-GPU weniger als 80 % der Experten im VRAM liegen (echtes Streaming-Regime großer Modelle) und `max_blob > (3u << 19)`, bleibt `65536` aktiv.
   - **Invariante:** Explizite Operatorvorgaben (`--prefill 24576`, `--prefill auto:32768`, d. h. `!o.prefill_auto_fit`) überschreiben `kMaxAutoChunk` weiterhin über `read_cap()`.
2. **`src/models/qwen4exp/serve/qfn_session.hpp:21` & `qfn_session.cpp`:**
   - `QfnSession::prefill_alone_rows()` gibt zurück:
     ```cpp
     int QfnSession::prefill_alone_rows() const {
         if (prefill_window_rows() <= 0 || (e_.draft_cells() && !e_.batch_spec)) return 0;
         const int64_t cap = std::max<int64_t>(kBetweenRows, e_.read_cap());
         return (int) std::min<int64_t>(16384, (cap / kBetweenRows) * kBetweenRows);
     }
     ```
   - **Sicherheits- und Lebensdauer-Invarianten:**
     - Bei `max-running = 1` (`o.batch <= 1`) ist `prefill_window_rows() == 0` → `prefill_alone_rows() == 0` (1-Slot-Pfad zu 100 % unverändert).
     - Bei Layer-Split (`!stages.empty()`), `--turns`, Peer-GPU oder ungeteiltem Draft-Store (`draft_cells() && !batch_spec`) liefert die Funktion `0` (exklusiver Read).
     - Bei `max-running >= 2` auf der Einzel-A4000 liest ein Solo-Langprefill im `16.384`- (bzw. `8.192`-)Raster. Solange kein `BYIELD` eintrifft, bleibt `p.lent` zwischen den Chunks offen (`r.between == false`, kein Zwischen-Refill). Trifft `BYIELD` für einen kurzen Request ein, ruft `SessionRequest::yield_admission()` am Chunk-Ende `end_prompt()` → `read_finish()` auf, gibt den Loan vollständig zurück, bedient den kurzen Request und setzt den geparkten Slot danach verlustfrei ab `at` fort.
3. **`src/models/qwen4exp/serve/qfn_read.cpp:381`:**
   - Wenn `!p.lent.empty()` den angeforderten Chunk `want` bereits exakt abdeckt (`want <= p.lent_chunk && p.sp->ring_depth() == ring_now && !ov_copied && p.first_now == first && (fixed_chunk <= 0 || want == p.sp->chunk())`), kehrt die Schleife sofort per `continue` zurück, ohne pro Chunk erneut `gpu_mem_info` abzufragen oder die Logzeile `"a read lends cache slots..."` mehrfach auszugeben.

---

## 6. Detailentwurf WP-5: Konverter- und Qwen4-MTP-Korrekturen (`tools/convert/`)

1. **`tools/convert/arch/qwen4exp.py:165-169` (`Qwen4Exp.default_name`):**
   - Prüft `kv.get("qwen4exp.embedding_length") == 2048` oder Regex `qwen4[-.]35b[-.]a3b` im Dateinamenstamm:
     - Falls Qwen4-35B-A3B: extrahiert optionales Quant-Suffix nach `a3b[-.](.+)$` und liefert `f"Qwen4-35B-A3B {tag}"` bzw. `"Qwen4-35B-A3B"`.
     - Sonst (z. B. `embedding_length == 2560`, Flash-Next): bisheriges Verhalten `"Qwen3.8-Flash-Next ..."`.
2. **`tools/convert/model_sections.py:567-643` (`Mtp`, `draft_vocab_bytes`):**
   - `Mtp.__init__` liest `gu_shape = self.manifest[MTP_EXPERTS[0]]["shape"]` und `dn_shape = self.manifest[MTP_EXPERTS[1]]["shape"]`, validiert `len == 3`, `gu_shape[0] == dn_shape[0]`, `gu_shape[1] == 2 * dn_shape[2]`, `gu_shape[2] == dn_shape[1]`, `(h % 64 == 0) and (ff % 64 == 0)` und nutzt diese `(self.mtp_ne, self.mtp_ff, self.mtp_h)` in `expert_bytes` und `expert_chunks`.
   - `draft_vocab_bytes(path, n_vocab=None)` prüft zuerst auf gültiges UTF-8-Textformat, bei dem jede Nicht-Leerzeile entweder mit `#` beginnt oder ausschließlich aus optionalem Vorzeichen/Whitespace und ASCII-Dezimalziffern besteht (wie `data/draft-vocab/qwen4-mtp.txt`); nur dann wird das Textformat nach `<i4`-Bytes konvertiert, andernfalls greift unverändert der Binärpfad (`len(data) % 4 == 0`). Beide Pfade prüfen Nichtleerheit und `0 <= id < n_vocab`.
3. **`tools/convert/mtp_fetch.py`:**
   - Ergänzt CLI-Option `--repo` (Default `Qwen/Qwen3.8-Flash-Next`, für Qwen4 nutzbar mit `--repo Qwen/Qwen4-35B-A3B`) und unterstützt Single-File-`model.safetensors` neben `model.safetensors.index.json`.
