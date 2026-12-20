# 03 — Kausales Latenz- und Ressourcenmodell

## 1. End-to-End-Kausalmodell eines Requests („Vier Uhren“)

```
[t0 Client-Start]
  │  Netzwerk / HTTP-Body-Transfer (LAN)
  ▼
[t1 Server-Annahme (serve/handler.py → openai_chunks)]
  │  SOFORT: SSE-Chunk #0 delta={"role":"assistant","content":""}  <-- KEIN Modelltoken!
  │  Warteschlange auf Slot / Control-Pipe (Service.fifo bei max-running=1, sonst AdmissionQueue)
  ▼
[t2 Queue-Ende / Slot-Zuteilung (serve/engine/process.py)]
  │  Qwen4-Encoding & Segment-Tokenisierung (serve/models/qwen4_encoding.py / C++ PROMPT/GENT)
  │  Präfix- & Checkpoint-Abgleich (PMATCH / Request::restore + respell_prompt)
  ▼
[t3 Prefill-Beginn (N_fresh = N_prompt - N_reused; letzte Position geht ins erste Verify-Window)]
  │  kv_back / df_rings (elastischer KV-Map, ggf. Cache-Tail-Shrink)
  │  QfnRead::lend (eigener Puffer falls frei, sonst Ausleihen von Cache-Tail-Slots)
  │  Chunk-Schleife über 40 Layer:
  │    ├─ Kritischer GPU-Pfad: Dense/GDN/QSA + residente Experten + fusionierte/gestreamte Experten
  │    ├─ Überlappbar (Copy-Stream): PCIe-H2D-DMA nicht-residenter & ausgeliehener Experten aus pinned RAM
  │    ├─ Überlappbar (PLE-Warmup): RAM-Lookup der n-Gram-Zeilen (ple-io=ram)
  │    └─ Bei nicht-fusionierten Layern: CPU-Pool (60 % uncached Experten, auf Skylake-SP aktuell AVX2!)
  │  Loan-Rückgabe (async begin_loan_return bei 1 Slot, sonst synchroner refill über PCIe)
  ▼
[t4 Prefill-Ende / Erster Verifier-Decode-Schritt (T=1 auf letztem Prompt-Token)]
  ▼
[t5 Erstes intern erzeugtes Modelltoken (Engine T / BT)]   ==> Eingabeuhr = t4 - t3; Engine-TTFT = t5 - t1
  │  FALL A (Thinking aktiv, Qwen4-Default): Tokens in <think>…</think>
  │    → SSE delta={"reasoning_content": "..."} (für reine Content-Clients unsichtbar!)
  │    → Bei max_tokens < 32 kein answer-room-Reserve → ggf. 0 Content-Tokens bis Stream-Ende!
  ▼
[t6 Erster nichtleerer sichtbarer Content-Chunk (delta.content / tool_calls)] ==> Sichtbarkeitsuhr = t6 - t0
  │  Spekulative Decode-Runden (DFlash2 schlägt 6 Drafts vor → 40-Layer-Verify prüft bis T=7):
  │    ├─ ~99 % Experten in VRAM (GPU grouped kernels)
  │    ├─ ~0,1–0,3 % Mehrzeilen-Misses per PCIe-DMA auf GPU
  │    ├─ ~0,5–1,0 % Dünne 1-Zeilen-Misses auf Xeon-CPU-Pool (aktuell AVX2 statt 512-Bit AVX-512!)
  │    └─ Hintergrund: adaptive Tier-Swaps (adapt-every=1, adapt-swaps=96)
  ▼
[t7 Fachlich brauchbare & richtige Schlussantwort vollständig übertragen / Stream-Ende [DONE]]
                                                           ==> Ausgabeuhr = Inter-Chunk-Profil (t6..t7)
                                                           ==> Antwortuhr = t7 - t0 (nur gültig falls Antwort korrekt!)
```

## 2. Zerlegung der beobachteten Phänomene (Nachweis vs. Hypothese)

1. **15,70 s Wartezeit bei 58.723 Prompt-Tokens (nachgewiesen, K1+K2):**
   - Ohne Präfix-Treffer (`N_reused = 0`) müssen `58.722` Tokens durch 40 Layer berechnet werden (`~3.740–3.957 tok/s` → `~14,8–15,4 s` reine Prefill-Zeit auf der RTX A4000 mit 48 SMs / 140 W), gefolgt von `~0,2–0,3 s` `<think>`-Vorlauf bis `answer-room` bei `max_tokens=64` nach ~30 Reasoning-Tokens schließt.
   - **Algorithmische Grenze:** Für einen *vollständig neuen* 58k–98k-Prompt ohne gemeinsamen Präfix kann kein exakter Transformer/GDN-Mechanismus die TTFT kontextlängenunabhängig machen; die TTFT sinkt dort nur durch höheren Prefill-Durchsatz (`R_pp`). Bei *Folgeanfragen einer Sitzung* oder geteiltem System-/Dokumentpräfix dagegen reduziert Checkpoint-Reuse `N_fresh` von `58.723` auf wenige hundert Tokens (`TTFT < 0,5 s`), sofern Tokenisierung, `tail-role-token` und Checkpoint-Pool zusammenpassen.
2. **Scheinbare 205,4 t/s Decode vs. reale 76–104 t/s & 1,02 s Warmup-Artefakt (nachgewiesen, K2):**
   - Vollständig durch den `<think>`-Vorlauf vor dem ersten `delta.content`-Chunk erklärt (EV-03, EV-04). Kein mysteriöser GPU-Jitter von `95` auf `205 t/s`, sondern ein Nennerfehler der Client-Stoppuhr!
3. **5,41 GiB Prefill-Loan und PCIe-Verkehr bei `chunk = 21.248` (nachgewiesen im Code, K2; Zeitanteil auf A4000 = K4):**
   - `resident_plan.cpp:104-106` setzt `kMaxAutoChunk = 65.536`, sobald nicht 100 % der Experten im VRAM liegen (`11,85 < 13,33 GiB`) und `max_blob > 1,5 MiB` (bei `UD-IQ3_XXS` durch dynamische K-Quant-Layer ausgelöst). Da `fused_ring()` bei gemischten UD-Quants `false` liefert, dominiert `moe_set_bytes` (`~2,85 GiB` @ 21k) die `region`-Union `std::max(others, qsa_set_bytes)` für alle `T >= 2.048`, sodass ein `21.248`-Chunk `5,41 GiB` Arbeitsfläche benötigt.
   - Dadurch verdrängt `QfnRead::lend()` ~4.200 der ~9.190 gecachten VRAM-Experten (~45 %), nur um ~1,48 GiB RAM-Experten einmal seltener zu streamen. Eine Deckelung von `kMaxAutoChunk` auf `16.384` bei hoher Single-GPU-VRAM-Residenz (`>= 80 %`) hält ~1.000–2.000 zusätzliche Experten im VRAM.
4. **Skylake-SP AVX2-Fallback im CPU-Pool (nachgewiesen im Code, K2; Wandzeitanteil = K4):**
   - Auf jedem Layer mit mindestens einem dünnen CPU-Decode-Miss (`kd = -1`) wartet das GPU-Combine am Layer-Ende synchron auf den CPU-Pool (`expert_dispatch.cpp`). Auch nicht-fusionierte Prefill-Layer nutzen den CPU-Pool (`prefill-cpu-share = 0.6`). Der unnötige Rückfall von 512-Bit-AVX-512 (`F+BW+VL+DQ`) auf 256-Bit-AVX2 verlangsamt genau diesen kritischen Tail-Pfad.
5. **Head-of-Line-Blocking vs. Asynchroner Loan-Return auf PCIe Gen 3.0 x16 (nachgewiesen im Code, K2):**
   - Bei `max-running = 1` (Default in `/opt/local-llm.json`!) blockiert ein 98k-Prefill (~25 s) jeden kurzen Request zu 100 %, nutzt dafür aber am Prefill-Ende `begin_loan_return` (`qfn_read.cpp:144`, asynchroner Hintergrund-Refill während `<think>`).
   - Bei `max-running >= 2` meldet `qwen4exp` `continuous=1` (`session_engine.cpp:169`), nutzt `BGEN`, deaktiviert jedoch `begin_loan_return` (`o.batch > 1` → synchroner PCIe-3.0-Refill auf Skylake-SP kostet ~0,25–0,35 s) und scheiterte bisher an `QfnSession::prefill_alone_rows() == 0` (`qfn_session.hpp:21`), wodurch `yield_admission()` (`session_engine.cpp:2204`) `BYIELD` erst nach Prefillende sah.

## 3. Quantitative Ressourcenbilanz (RTX A4000 `16.376 MiB` VRAM, Host `478 GiB` RAM)

| Ressource | Belegung im Ausgangszustand (`max-context=1M`, 1 Slot) | Belegung im Zielentwurf (`max-context=128Ki`, 2 Slots, 96Ki aktiv) |
|---|---|---|
| **VRAM: Feste Modellteile** | Dense + `hc8` (~1,3 GiB) + `NativeHead` (~0,5 GiB) + DFlash2 (~0,6 GiB) + Solo/Verify-Arenen & Graphen (~0,9 GiB) ≈ **3,3 GiB** | Unverändert ≈ **3,3 GiB** (+ ~180 MiB zweiter DFlash2-Ring & Batch-Arena bei 2 Slots) |
| **VRAM: Reserve** | `vram-reserve-mib = 700 MiB` (zwischen Requests frei gehalten) | `700 MiB` |
| **VRAM: Elastischer KV (`int8`)** | `1.056 B/Zelle`: Floor ~16k Zellen (~17 MiB); bei 62.872 Zellen ~66 MiB + Granularität (+348 MiB Segment); bei 1M Zellen ~1,01 GiB | Bei **98.304 Zellen (`96 Ki`)**: `~100 MiB` KV + ~75 MiB GDN/PLE-Slot-State pro aktivem Slot (elastisch aus Cache-Tail) |
| **VRAM: Experten-Cache** | Start: ~9.190 / 10.240 Slots (**~11,85 GiB**, ~90 %); bei ~63k KV: `8.519` Slots (**~83 %**) | Start (2 Slots): ~8.850–9.000 Slots (**~86–88 %**); bei 98.304 KV + Kurzslot: ~8.400+ Slots (**> 82 %**) |
| **VRAM: Prefill-Workspace** | `chunk=21.248` leiht **5,41 GiB** (~4.200 Slots) aus Experten-Cache | Residenz-bewusstes `kMaxAutoChunk = 16.384` (bzw. `8.192` bei Parallel-Interleaving) leiht **~2,15–4,17 GiB** (hält ~1.000–2.500 zusätzliche Experten im VRAM!) |
| **Host-RAM** | `ple-io=ram` (~10,7 GiB locked) + RAM-Experten-Kopie (`1,4–13,3 GiB` pinned) + Checkpoint-Pool (bis `4,0 GiB` pinned) + Suffix-Index (`256 MiB`/Slot @ 1M) ≈ **16,5–28,5 GiB** (weit unter 478 GiB Host-RAM) | Pinned RAM < 32 GiB; Suffix-Index sinkt bei 128Ki auf `32 MiB`/Slot; Checkpoint-Pool `4.096 MiB` hält ~34 GDN/PLE-Checkpoints für schnelles Multi-Turn-Reuse |
