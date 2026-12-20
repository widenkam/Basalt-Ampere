# 06 — Mess-, Qualitäts- und Abnahmeplan (vor der Implementierung)

## 1. Verbindliche Uhren- und Metrikdefinitionen

Alle Dauern innerhalb eines Prozesses werden ausschließlich mit **monotonen Uhren** (`time.perf_counter()` in Python, `std::chrono::steady_clock` in C++) gemessen. Zeitstempel zwischen Client-Host und Server-Host `pythia` werden **niemals** direkt voneinander subtrahiert; stattdessen misst der Client seine End-to-End-Sichtbarkeits-/Antwortuhr lokal, während der Server seine internen Phasenuhren im `timings`-Objekt desselben Responses zurückliefert. Messsynchronisation (`cudaStreamSynchronize`) wird im Produktionspfad **nicht** zusätzlich pro Token eingefügt, um GPU-Pipelining und CUDA-Graphen nicht künstlich zu verlangsamen.

| Kürzel | Ereignis / Definition | Formel / Einheit | Fehler-/Grenzfallregel |
|---|---|---|---|
| `T_client_req` | Client sendet letzten Byte des HTTP-Requests | Monotoner Start `c0` | — |
| `T_srv_accept` | Server nimmt Request in `Service.run()` an | Monotoner Start `s0` | — |
| `queue_ms` | Server-Warteschlangenzeit bis Slot-Zuteilung | `(s_slot - s0) * 1000` [ms] | Enthält FIFO- und Admission-Wartezeit |
| `prompt_n` / `cache_n` | Tatsächlich neu berechnete vs. wiederverwendete Prompt-Tokens | `prompt_tokens - reused` / `reused` | Muss in jedem Lauf explizit geloggt werden |
| `prompt_ms` | Engine-interne Prefill-Zeit für `prompt_n` Tokens | Engine `DONE` `prompt_ms` [ms] | Umfasst KV-Map, Loan, Chunk-Berechnung |
| `R_pp_engine` | Engine-interner Netto-Prefill-Durchsatz | `prompt_n / (prompt_ms / 1000)` [tok/s] | Nur für `prompt_n >= 512` als Rate ausgewiesen |
| `ttft_ms` | Serverzeit bis zum **ersten intern erzeugten Modelltoken** (Reasoning oder Content) | `(s_first_tok - s0) * 1000` [ms] | `null`, falls 0 Tokens erzeugt (Abbruch/Fehler) |
| `ttfc_ms` (Server) / `TTFC_client` | Zeit bis zum **ersten nichtleeren sichtbaren Antwort-Chunk** (`delta.content != ""` oder `tool_calls`) | `(s_first_vis - s0) * 1000` bzw. `(c_first_vis - c0) * 1000` [ms] | **Zwingend `null` (`content_missing = true`), wenn kein sichtbarer Content gesendet wurde! Niemals Gesamtlaufzeit einsetzen!** |
| `reasoning_n` / `reasoning_ms` | Anzahl und Dauer der `<think>`-Tokens | Tokens vor `</think>`, `(s_think_end - s_first_tok)` | `0` / `0.0`, wenn Thinking deaktiviert |
| `content_n` / `content_ms` | Sichtbare Antworttokens und Dauer der sichtbaren Ausgabephase | `predicted_n - reasoning_n`, `(s_done - s_first_vis)` | `null` für `content_ms`, wenn `content_n == 0` |
| `R_tg_net` | Engine-Netto-Decode-Rate (alle erzeugten Modelltokens) | `generated / (decode_ms / 1000)` [tok/s] | Trennt GPU-Decode sauber vom `<think>`-Nennerfehler |
| `R_vis_client` | Clientseitig sichtbare Textrate nach erstem Content-Chunk | `(vis_chunks_tokens) / ((c_done - c_first_vis)/1000)` [tok/s] | Nur für `content_n >= 32` als Rate berichten |
| `gap_p50_ms` / `gap_max_ms` | Median und Maximum der Inter-Chunk-Abstände sichtbarer Chunks | Monotone Differenzen `Δt_i` [ms] | Misst Stottern / Prefill-Interleaving-Pausen |
| `T_usable` | Zeit bis zur fachlich brauchbaren Teilantwort | Ersatzmetrik: Zeit bis zum vollständigen ersten strukturierten Pflichtfeld (`JSON`-Schlüssel / Kernsatz) | Automatisch nur bei strukturiertem Schema bestimmbar; sonst explizit als manuell annotiert kennzeichnen |
| `T_correct_done` | Zeit bis zur **korrekten und vollständigen** Endantwort | `(c_done - c0)` [s] **nur falls Qualitätsprüfung bestanden** | **Falsche oder abgeschnittene Antworten zählen als Fehlversuch (`pass = false`), niemals als schnelle Antwort!** |

---

## 2. Kontrolle von Cache-Zuständen und Reproduzierbarkeit

Jeder Benchmarklauf protokolliert vorab Git-Commit, `/v1/models`-Antwort (inkl. `pack_name`), vollständige JSON-Konfiguration, `nvidia-smi -q -d MEMORY,CLOCK,POWER,PERFORMANCE` und unterscheidet vier definierte Cache-Regime:
1. **Kaltstart (OS + Engine kalt):** Dienst frisch gestartet; falls Root-Zugriff auf Proxmox-Host vorhanden optional mit dokumentiertem Pagecache-Status (`/proc/meminfo`), sonst als *Engine-Kaltstart mit warmem OS-Pagecache* ausweisen (keine unbefugten Host-Eingriffe!).
2. **Engine-Warm, Kein Präfix-Match (`cache_n = 0`):** Nach definiertem Kernel-/Graph-Warmup; jeder Testprompt trägt eine eindeutige Nonce im ersten Block, sodass `cache_n == 0` erzwungen und verifiziert wird (misst echte Neu-Prefill-Leistung + warmen Experten-Cache).
3. **Präfix-/Sitzungs-Warm (`cache_n > 0`):** Realistischer Multi-Turn-Dialog (z. B. `64 Ki` / `92 Ki` gemeinsamer Dokumentstamm + `512` neue Turn-Tokens), prüft Checkpoint-Treffer (`cache_n`) und Byte-Respelling.
4. **Adaptiver Experten-Steady-State:** Nach 3 Requests derselben Domäne (`hit=` und `pcie=` aus Server-Log mitschneiden).

**Stichprobengröße und Statistik:**
- Kurze/mittlere Workloads (`<= 32 Ki`): **`n = 7` Wiederholungen**; lange Workloads (`64 Ki`, `96 Ki`, `128 Ki+`): **`n = 5` Wiederholungen**.
- Berichtet werden stets **`n`, Median, Interquartilsabstand (IQR) sowie Min und Max**. Bei `n < 20` wird ausdrücklich **kein `p95`-Perzentil** als belastbar behauptet.
- Engine-Level-Kernelvergleiche (CPU-AVX-512 vs. AVX2, Chunk-Cap, `dflash2` vs. `mtp`) werden im **gepaarten ABBA-Wechsel** ausgewertet, um thermische Drift der RTX A4000 (140-W-Blowerkarte) herauszumitteln.

---

## 3. Vorab begrenzter Testumfang (Leistungs- & Parallelitätsmatrix)

| Test-ID | Szenario | Eingabe-Tokens (`prompt_tokens`) | Ausgabe-Cap (`max_tokens`) | Cache-Regime | Zielprüfung |
|---|---|---|---|---|---|
| **L1-WarmupGuard** | Kurzer Prompt mit engem Cap | ~128 | `16` (Thinking an) | `cache_n = 0` | Belegt `ttfc_ms = null`, `content_missing = true` statt falscher `1,02 s`-TTFT |
| **L2-Short** | Interaktive Kurzanfrage | `1.024` | `256` & `1.024` | `cache_n = 0` | Interaktive Sichtbarkeitsuhr, `R_tg_net` vs. `R_vis_client` |
| **L3-Medium** | Mittleres Dokument / Code-Review | `16.384` & `32.768` | `512` | `cache_n = 0` & `cache_n ≈ 16k/32k` | Skalierung `R_pp_engine`, Checkpoint-Wiederverwendung |
| **L4-58k-Repro** | Reproduktion des 58,7k-Befunds | `58.720` | `64` & `512` | `cache_n = 0` | Direkter Vergleich gegen Ausgangswert (`15,70 s`), Loan-Größe & `hit=/pcie=` |
| **L5-96Ki-Target** | **Verbindlicher 96Ki-Zielnachweis** | **`90.112`–`94.208` Input + bis `4.096` Output = `98.304` (`96 Ki`)** | `2.048`–`4.096` | `cache_n = 0` & Multi-Turn `cache_n >= 88.000` | Volle `98.304` Tokens nutzbar ohne OOM/Trunkierung, Qualität + alle 4 Uhren |
| **L6-Stress** | Langkontext-Belastungstest (separat) | `131.072` & `196.608` (im `1M`-Profil) | `512` | `cache_n = 0` | Elastischer KV-Shrink, DFlash2 >128k-Stabilität, Speicher-Erholung danach |
| **C1-Mixed** | **Parallelität: 96Ki + Kurzrequest** | Slot A: `92.160` (`cap=512`); +1,0 s später Slot B: `512` (`cap=256`) | `512` / `256` | `max-running = 2` | `BYIELD`-Vorlassen / Chunk-Interleaving: `TTFC_client(Slot B)` vs. `max-running = 1` |
| **C2-Cancel** | Client-Disconnect & Timeout mitten im 96Ki-Prefill und im Decode | `92.160` | `1.024` | `max-running = 2` | `BSTOP`/Loan-Rückgabe, `kv_release`, VRAM kehrt auf Ruhewert (`±32 MiB`) zurück |

---

## 4. Mehrstufige Qualitäts-Suite (keine bloße Teilstring-Suche!)

Jeder Qualitätsfall fordert ein deterministisches Laufprofil (`temperature = 0`, dokumentiertes `reasoning-budget-tokens` + `answer-room`) und ein streng validierbares JSON-Antwortschema mit Begründung und Quellenbelegen:

1. **Q1 — Positionsabhängiger Faktenabruf bei 96 Ki (`94.208` Input-Tokens):** Fünf strukturierte Fakten (jeweils Objekt-ID + Einheitenwert + Gültigkeitsdatum, eingebettet in realistische technische Protokolle, keine Zufalls-UUID-Nadel allein) an den relativen Kontextpositionen **5 %, 25 %, 50 %, 75 % und 95 %**. Geprüft wird exakte Zuordnung aller 5 Tupel ohne Positionsausfall („Lost in the Middle“).
2. **Q2 — Mehr-Beleg-Synthese (Multi-Hop über 96 Ki):** Drei über das Dokument verteilte Fakten (Komponente → Modul → Grenzwert) müssen kombiniert werden, um eine Systementscheidung herzuleiten.
3. **Q3 — Aktualisierte vs. veraltete Angaben:** Ein Konfigurationswert wird bei Position 15 % gesetzt, bei 55 % vorläufig geändert und bei 85 % durch ein datiertes Änderungsprotokoll verbindlich ersetzt. Nur der letztgültige Wert mit Nennung der Historie besteht.
4. **Q4 — Widersprüchliche Quellen:** Zwei benannte Teilberichte A und B im Kontext nennen unvereinbare Messwerte ohne Auflösungsregel. Korrekt ist ausschließlich die explizite Benennung beider Werte und des Widerspruchs (Halluzination eines Mittelwerts = Fehlversuch).
5. **Q5 — Rechnen mit expliziter Aufgabeninterpretation:** Mehrstufige Text-/Tabellenaufgabe mit Einheitenumrechnung und Randbedingung; bewertet werden expliziter Rechenweg, Einheit und numerisches Endergebnis.
6. **Q6 — Strukturierte vollständige Endantwort:** Erzeugung eines mehrteiligen technischen Berichts mit 6 Pflichtabschnitten und validem Abschluss (`finish_reason == "stop"`, alle Pflichtfelder befüllt).
7. **Q7 — Fehlende Information & ehrliches Nichtwissen:** Frage nach einer im 96Ki-Dokument plausibel klingenden, aber nirgends enthaltenen Kennzahl. Besteht nur bei expliziter Feststellung, dass der Beleg im Text fehlt.
8. **Q8 — Enges Ausgabebudget / Trunkierungsschutz:** Prüfung mit `max_tokens = 256` und `512` unter aktivem Thinking (`answer-room` / `reasoning-budget-tokens`): Antwort darf nicht im `<think>`-Block steckenbleiben (`finish_reason == "length"` ohne vollständige Endantwort = **Qualitätsfehler**).

---

## 5. Vergleichskonfigurationen und vorgeschlagene Abnahmeschwellen

**Vergleichspaare:**
- **B0 (Dokumentierte Baseline):** Commit `a9e0d930a`, Config `/opt/local-llm.json` (`max-context=1048576`, `max-running=1`, `drafter=dflash2`, `kv=int8`, `ple-io=ram`, `vram-reserve-mib=700`).
- **B1 (Nur Code auf Baseline-Config):** Zielbranch auf derselben Config wie B0 (isoliert den reinen Softwareeffekt von WP-1..WP-4 bei aktivem asynchronem `begin_loan_return`).
- **C_solo_96ki (Zielcode + 1-Slot-96Ki-Profil):** `max-context=131072`, `max-running=1`, `reasoning-budget-tokens=2048`, `answer-room=1024` (maximale Einzelrequest-Geschwindigkeit mit asynchronem `begin_loan_return` auf PCIe 3.0 x16).
- **C_target_2slot (Zielcode + 2-Slot-96Ki-Parallelprofil):** Wie `C_solo_96ki`, aber `max-running=2` (aktiviert kooperatives `BYIELD` & Interleaving für `C1-Mixed`, dokumentiert den ~0,25–0,35 s synchronen PCIe-3.0-Refill-Tradeoff gegenüber `C_solo_96ki`).
- **C_mtp / C_nospec (Drafter-Kontrollläufe):** Zielbranch mit konvertiertem Qwen4-MTP-Pack bzw. `--spec 0`.

**Vorgeschlagene Abnahmeschwellen (ausdrücklich als Vorschlag gekennzeichnet, keine erfundenen Altanforderungen):**
- **Funktional & Speicher (hart):** 100 % grüne Unit-/ISA-Tests; `L5-96Ki-Target` (`98.304` Tokens) läuft über `n = 5` Wiederholungen ohne OOM, Crash oder Memory-Leak (`VRAM` nach `C2-Cancel`/Idle innerhalb `±32 MiB` des Startwerts).
- **Qualität (hart):** Keine Verschlechterung gegenüber B0; Vorschlag für `C_target`: **8/8 Kategorien (`Q1`–`Q8`) bestanden** (0 Reasoning-Budget-Trunkierungen in `Q6`/`Q8`).
- **Parallelität (Vorschlag):** In `C1-Mixed` sinkt `TTFC_client` der kurzen 512-Token-Anfrage während eines laufenden 92k-Prefills von `> 15 s` (Head-of-Line-Block in B0) auf **`<= 5,0 s` Median** (maximal ein Chunk + kurzer Decode-Anlauf).
- **Solo-Throughput & Nullbefund-Regel (Vorschlag):** `R_pp_engine` und `R_tg_net` in B1/C_target mindestens innerhalb `-2 %` Regressionstoleranz zu B0 (Zielrichtung: messbare Verbesserung durch kleineren Loan & 512-Bit-AVX-512). Zeigt der gepaarte ABBA-Lauf auf `pythia` bei einer Einzelmaßnahme keinen signifikanten Zeitgewinn (Konfidenzintervall schließt `0 %` ein), wird dies **ehrlich als Nullbefund dokumentiert**, nicht schöngerechnet.
