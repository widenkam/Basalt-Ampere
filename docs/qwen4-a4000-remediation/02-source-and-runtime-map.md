# 02 — Quellcode- und Laufzeitkarte (`ampere-sm86`)

## 1. Untersuchter Repository-Stand und Update-Bewertung

- **Untersuchter Branch / HEAD:** `ampere-sm86`, Commit `307cd4c0ad7127ada4ee1f1715cd83682a4bef7f`
- **Eltern-Commit (aktiver Produktivstand laut Problemakte):** `a9e0d930aff45fe4e0ab9fe926a65cf43d31ea84` (Tag `v0.7.2-ampere.1`, identisch mit `dunkman/Basalt-Ampere` `HEAD` vom 19.12.2026).
- **Code-Differenz `a9e0d930a..307cd4c0a`:** Keine Codeänderung; ausschließlich Hinzufügen von `qwen4-problem-description.md` und `qwen4-problem-description_2.md`.
- **Bewertung eines Upstream-Updates (PR #7 `v0.7.3` / PR #23 `v0.8.0+` auf `dunkman/Basalt-Ampere`):**
  - PR #7 (632 Commits, ohne Ampere-GPU-Test des Autors) und PR #23 (1.000+ Commits aus `KurrynDev13/Basalt-Ada`) bringen massive Umbauten, geänderte Konfig-/Launch-Oberflächen und dokumentierte Ada-Regressionen (u. a. Ada #60 Draft-Akzeptanzeinbruch, #61 `k8v4` Multi-Chunk-Fehler, #62 `i8 gemm` Batch-Abort, #64 vergrößerte 1M-Tabellen, sowie ein erst spät entdeckter stiller `hc_fp8`-Rechenfehler beim v0.8.0-Rebase).
  - **Architekturentscheidung:** Kein blindes Wholesale-Rebase; stattdessen gezielte, minimalinvasive und einzeln getestete Maßnahmen auf einem isolierten Branch ab `307cd4c0a` unter Wahrung voller `.basalt`-Pack- (Format v2), Config-v2- und OpenAI-API-Kompatibilität.

## 2. Quellcodekarte der relevanten Subsysteme

### 2.1 `qwen4exp`-Modell, Geometrie und Startplanung
- `docs/models/qwen4-35b-a3b.md`, `src/models/qwen4exp/adapter.cpp`, `src/models/qwen4exp/cli/options.cpp`:
  - **Qwen4-35B-A3B (`kA3b`):** 40 Layer (30× Gated Delta-Net `GDN` rekurrent + 10× `QSA` Sparse Attention mit 4-Token-Block-Indexer, 16 Q-Heads / 2 KV-Heads à 256), `n_embd = 2048`, `n_ff = 512`, 4 Hyper-Connection-Streams (`D = 8192`, Rank `LR = 256`), 1 Shared Expert + 256 Routed Experts (Top-8) pro Layer (`10.240` Experten gesamt), PLE/n-Gram-Tabelle (`--ple-io ram` sperrt ~10,7 GiB im Host-RAM).
- `src/models/qwen4exp/load/sessions.cpp`, `cache_size.cpp`, `cache_fill.cpp`, `sources.cpp`, `pin_plan.hpp`:
  - Lädt zuerst Dense-Gewichte, Drafter (`dflash2` / `mtp`) und `NativeHead` + `d_logits` (`sessions.cpp:518-571`), prüft dann freies VRAM abzüglich `vram-reserve-mib` (`700 MiB`), Verify-Window-Arenen/Graphen und Pinned-Host-Mapping-Steuer (`cache_size.cpp:110-266`) und legt im verbleibenden VRAM den segmentierten `ExpertCache` an (~11,85 GiB / ~9.190 Slots ≈ 90 % der Experten auf der RTX A4000; Rest ~1,4 GiB in pinned RAM über `ExpertSource`).
  - `data/profiles/qwen4exp-40x256.prof` existiert im Repo (`81.940` B), wird in `src/program/generate/adapter.cpp:452-456` automatisch gefunden, fehlt aber in `cli::shipped_profiles()` (`src/models/qwen4exp/cli/options.cpp:37-40`, prüft nur `48x512`).

### 2.2 Modellkonvertierung und Pack-Metadaten (`.basalt` v2)
- `tools/convert/convert.py`, `tools/convert/arch/qwen4exp.py`, `tools/convert/model_sections.py`, `tools/convert/mtp_fetch.py`:
  - `Qwen4Exp.drop_nextn()` (`qwen4exp.py:96-136`) entfernt eingebettete `blk.40.nextn.*`-Tensoren aus Unsloth-GGUFs.
  - `--compat-bf16` (`model_sections.py:204-252`, Commit `06fd7ec4c`) konvertiert Router/HC/Alpha/Beta/PLE-Keys nach BF16 und legt `hc8` (8-Bit-Kopien der Hyper-Connections) an — dadurch läuft `/opt/qwen4-iq3xxs.basalt` ohne `hc_fp8` auf `sm_86`.
  - **Verifizierte Fehler:** `Qwen4Exp.default_name()` (`qwen4exp.py:165-169`) gibt für Qwen4-GGUFs immer `"Qwen3.8-Flash-Next"` zurück; `Mtp` (`model_sections.py:618-627`) erzwingt `2560/640/512` statt Manifest-Dimensionen `2048/512/256`; `mtp_fetch.py:32` erlaubt kein `--repo Qwen/Qwen4-35B-A3B`; `draft_vocab_bytes()` (`model_sections.py:635-643`) akzeptiert im `--gguf`-Pfad die Textdatei `data/draft-vocab/qwen4-mtp.txt` nicht direkt.

### 2.3 Quantisierungs- und Kernel-Dispatch auf `sm_86` & Skylake-SP CPU
- **GPU (`sm_86`):**
  - `cmake/target_arch.cmake`, `include/basalt/core/cuda_cc.hpp`: erlaubt `CMAKE_CUDA_ARCHITECTURES=86`.
  - Prefill-Experten: `src/models/qwen4exp/prefill/moe_fused_iq.cu` (v2-`cp.async` + `mma.sync.m16n8k32.s8` für `IQ2/IQ3` Gate/Up + `IQ4_NL/Q2_0` Down) bzw. `src/prefill/mmq/` (`moe_mmq.cu`) für K-Quant-Layer (`Q4_K`/`Q5_K`/`Q6_K`) und `src/prefill/moe_fp4.cu` (FP16-MMA-Fallback auf `sm_86`).
  - Decode-Hyper-Connections: `src/models/qwen4exp/kernels/hc_fused.cu` + `hc_fused_a3b.cu` (`cp.async`-Pfad unter `#if __CUDA_ARCH__ < 900`). **Bug:** `hc_fused_read_tile` (`:2219`) löscht `L.a.i8_down`/`i8_up` bei `d.major < 9` nicht → Nullzeiger in `cn_issue` (`:505,546`) auf `dense_i8 + hc8`-Packs.
  - Prefill-FP8: `src/kernels/cuda/fp8_gemm.cu:146` und `src/models/qwen4exp/prefill/kernels_body.inc` brechen unter `BASALT_CUDA_CC < 89` ab (`hc_fp8`-Packs betroffen).
- **CPU (`Xeon Gold 6130`):**
  - `CMakeLists.txt:145` kompiliert alle AVX-512-Dateien mit `-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi`; `cpu_avx512_ok()` (`src/kernels/cpu/expert_layout.cpp:31-49`) sperrt den gesamten 512-Bit-Pfad ohne VNNI+VBMI (`src/kernels/cpu/native_expert.cpp:391,496`, `ggml_cpu_dispatch.cpp:14`).

### 2.4 Prefill, Chunk-Planung, Cache-Slot-Lending & KV/Präfixwiederverwendung
- **Prefill & Lending:** `src/models/qwen4exp/serve/loans.cpp`, `loan_moves.cpp`, `qfn_read.cpp`, `prompt.cpp`, `src/models/qwen4exp/prefill/layout.cpp`, `experts.cpp`, `expert_stream.cpp`, `cpu_experts.cpp`:
  - `QfnRead::lend()` (`qfn_read.cpp:304-503`) prüft `own_buffers_fit(free_b, reserve + 1 GiB, need)`. Reicht freies VRAM nicht, leiht es Slots vom kalten Ende von `xcache`, markiert deren `host_res` als `kNotResident`, streamt fehlende Experten pro Layer über PCIe-Ring (`expert_stream.cpp`) — auf nicht-fusionierten `Group`-Layern übernimmt der CPU-Pool `prefill-cpu-share = 0.6` der ursprünglich uncached Experten (`cpu_experts.cpp:59-89`) — und füllt die geliehenen Slots danach synchron (`refill`) oder asynchron (`begin_loan_return`, `qfn_read.cpp:140-276`) wieder auf.
- **Elastischer KV & Präfix-Checkpoints:** `src/models/qwen4exp/serve/kv.cpp`, `qfn_slots.cpp`, `src/program/serve/request_restore.cpp`, `request_prefill.cpp`:
  - `int8`-KV kostet auf Qwen4 `1.056` B/Zelle (~101 MiB bei 98.304 Zellen; ~1,01 GiB bei 1M Zellen). `kv_fit_side()` (`kv.cpp:483-602`) schrumpft bei Bedarf VMM-Segmente am Cache-Ende; `kv_release_side()` gibt sie frei.
  - Wegen der 30 rekurrenten GDN-Layer kann Qwen4 nicht an beliebigen KV-Positionen fortsetzen, sondern benötigt **Running-State-Checkpoints** (~90–118 MiB pro Checkpoint im `checkpoint-pool-mib = 4096` RAM-Pool): an Systemprompt-Ende (`--prompt-cache-root 2048`), alle `--prompt-cache-every 16384` Tokens und am letzten Turn-Header (`request_prefill.cpp:53-98`), inklusive Byte-Respelling (`respell_prompt`, `request_restore.cpp:23-58`).

### 2.5 Spekulatives Decode (`DFlash2` / `MTP`), Scheduling, Streaming und Messwerkzeuge
- **Drafter:** `src/models/qwen4exp/decode/dflash2.cpp` (liest 5 Ziel-Layer-Taps, entwirft Block à 7 Tokens auf GPU; **Race-Bug** auf `from_` in `:1266`) und `mtp.cpp` (1 MoE-Layer mit Q2_0-Experten). Verifikation in `src/models/qwen4exp/decode/verify.cpp` + `expert_dispatch.cpp` ist für Greedy-Decode bitidentisch zu `--spec 0`.
- **Scheduling:** `serve/service.py`, `serve/engine/process.py`, `serve/engine/slots.py`, `src/program/serve/session_engine.cpp`, `prompt_window.hpp`:
  - Mit `max-running = 1` (Default!) serialisiert `Service.fifo` alle Requests. Mit `max-running >= 2` laufen Decode-Windows zwischen `8.192`-Token-Prefill-Chunks (`QfnSession::prefill_window_rows`, `qfn_session.cpp:551`), aber kooperatives `BYIELD` für wartende Kurzrequests ist deaktiviert, weil `QfnSession::prefill_yieldable()` `false` liefert.
- **Streaming & Telemetrie:** `serve/api/openai.py` (SSE-Deltas, `usage.prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`, `timings`), `serve/service.py:2739-2787` (`done_line`, `request_timings`), `serve/monitor.py`, `serve/prometheus.py`.
- **Mess- & Testwerkzeuge:** `basalt-bench`, `basalt-plan`, `basalt-probe`, `tools/quality_suite/`, `tools/serve_soak.py`, `serve/tests/test_*.py`, `tools/convert/test_*.py`, `tests/models/qwen4exp/*`.
