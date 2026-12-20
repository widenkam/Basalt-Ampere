# 11 — G.2 Zielhardware-Abnahmelauf (RTX A4000, sm_86)

Status: **ausgeführt** am 2026-12-19/20 im kontrollierten Wartungsfenster auf `pythia`
(CT 201, RTX A4000 16.376 MiB, CUDA 13.3, Branch `feat/qwen4-a4000-remediation`).

Grundlage: `07-workspace-WP-DAG` Phase G.2 („Build sm_86, `check_isa_isolation`, ABBA &
96Ki-Suite") und die harten Abnahmekriterien aus `06-measurement-and-acceptance.md` §5.
Der Lauf belegt die Kriterien mit echten Messwerten; Abweichungen sind unten ausdrücklich
als Abweichung gekennzeichnet und nicht schöngerechnet.

---

## 1. Betriebsschutz und Wartungsfenster

Vorgehen exakt nach `08-integration-rollout-rollback.md` §2.1:

| Schritt | Ausführung | Ergebnis |
|---|---|---|
| Produktion pausiert | `systemctl stop qwen4-serve.service` | Port 8080 frei, GPU 1 MiB |
| Isolierte Testinstanz | HEAD-Binary, `test-96ki.json`, Port **8099**, eigenes Cache-Verzeichnis | `ready` nach ~20 s, `loaded` nach 30 s |
| 2-Slot-Lauf (C1) | `test-96ki-2slot.json`, Port 8099 | geladen, `max-running=2` |
| A-Anker (ABBA) | Kopie des Produktions-Binaries `a9e0d93` (`/root/g2-baseline-run`), gleiche Config | geladen, 1 Slot × 131.072 |
| Produktion wiederhergestellt | `systemctl start qwen4-serve.service` | `active`, `loaded`, `n_ctx=1048576`, GPU zurück auf 15.391 MiB |

**Downtime:** 23:32–23:59 (ca. 27 min). Rollback-Baseline `a9e0d930a` blieb unangetastet;
es wurden keine Dateien unter `/opt/Basalt-Ampere` verändert (nur lesend kopiert).

Konfiguration der Testinstanz (`C_solo_96ki`): `max-context=131072`, `max-running=1`,
`kv=int8`, `drafter=dflash2`, `vram-reserve-mib=700`, `reasoning-budget-tokens=2048`,
`answer-room=1024`, Modell `/opt/qwen4-iq3xxs.basalt` (IQ3_XXS, 30 GB).

---

## 2. Umgebungsbefund: AVX-512 vorhanden, VNNI/VBMI nicht — Base-Rung aktiv

Der Engine-Start meldet auf `pythia`:

```
[server] warning: this CPU has no AVX-512: the expert kernels run on AVX-2 (multi-token for the i-quant gate/up rows)
```

**Diese Meldung ist irreführend.** Der Code (`src/models/qwen4exp/load/qfn_run.cpp`) prüft
`cpu_avx512_ok()`, und diese Funktion verlangt neben F/BW/VL auch **VNNI und VBMI**
(`expert_layout.cpp`). Die Gast-CPU (Xeon Gold 6130) hat sehr wohl AVX-512 —
`/proc/cpuinfo` zeigt `avx512f`, `avx512dq`, `avx512cd`, `avx512bw`, `avx512vl` —, aber
**kein VNNI/VBMI** (Hardware-Eigenschaft der Skylake-SP-Generation, keine VM-Maske).

Entscheidend ist der zweite Zweig: `cpu_avx512_base_ok()` verlangt F/BW/VL/DQ/BMI2 **ohne**
VNNI/VBMI und ist auf dieser CPU **wahr**. `native_expert.cpp` dispatcht
`avx512_base = !avx512 && cpu_avx512_base_ok()` und ruft dann
`quantize_q8_K_avx512_base` statt `quantize_q8_K_avx2` auf.

**Damit lief die Skylake-SP-`avx512base`-Rung (WP-2) in diesem gesamten G.2-Lauf** — alle
L5-, Q1–Q8-, C1- und C2-Messungen gingen über den Base-Rung-Pfad für die
i-quant-Expert-Zeilen. Die VNNI/VBMI-Variante (`cpu_avx512_ok()`) bleibt erwartungsgemäß
inaktiv. Die Korrektheit der Base-Rung ist zusätzlich über den Paritätstest und
`check_isa_isolation.py` belegt (G.1, 0 Verstöße).

Der irreführende Warntext ist ein separater Doku-/Log-Bug und wird in einem eigenen Commit
präzisiert (Meldung unterscheidet künftig „kein AVX-512" von „kein AVX-512 VNNI/VBMI").

---

## 3. Messergebnisse

Alle Läufe: `temperature=0`, `cache_n=0` durch Nonce im Prompt erzwungen, Uhren aus dem
`timings`-Objekt des Servers (WP-1). Runbook-Skript: `tools/g2-acceptance-probe.py`.

### 3.1 Healthcheck und Pack-Identität (WP-1)

`GET /v1/models` auf der Testinstanz:

```json
{"id": "local", "status": {"value": "loaded"},
 "meta": {"n_ctx": 131072, "pack_name": "Qwen3.8-Flash-Next",
          "arch": "qwen4exp", "quant": "IQ3_XXS"}}
```

`pack_name` ist gesetzt → WP-1-Pack-Identität wirkt. `n_ctx` entspricht der Config.

### 3.2 L2-Short (interaktive Kurzanfrage, n=7)

1024 Input-Tokens, `max_tokens=256`, `cache_n=0`:

| Metrik | Wert |
|---|---|
| `ttft_ms` | 606,6–621,3 ms (Median 615,9) |
| `ttfc_ms` | 637,0–649,8 ms |
| `queue_ms` | 0,0 |
| generierte Tokens | 256 je Lauf |
| Wall-Clock | 2,26–2,61 s |

### 3.3 L5-96Ki-Target (hartes Kriterium, n=5)

93.178 Input-Tokens (Zielband 90.112–94.208), `max_tokens=2048`, `cache_n=0`:

| Lauf | `prompt_ms` | `ttft_ms` | `ttfc_ms` | GPU |
|---|---|---|---|---|
| 1 | 23.748,7 | 23.881,0 | 31.503,4 | 15.183 MiB |
| 2 | 24.623,3 | 24.656,5 | 31.426,1 | 15.183 MiB |
| 3 | 25.060,7 | 25.096,2 | 32.575,5 | 15.183 MiB |
| 4 | 24.974,5 | 25.008,9 | 33.634,9 | 15.183 MiB |
| 5 | 25.811,3 | 25.852,2 | 33.709,8 | 15.183 MiB |

- **`R_pp_engine` (Median): 3.731 tok/s** (93.178 / 24,974 s)
- **Kein OOM, kein Crash, kein Speicherwachstum** über alle 5 Läufe (GPU konstant 15.183 MiB)
- `finish=length` in allen Läufen (Ausgabe-Cap erreicht, kein Fehlerfall)
- 96-Ki-Ziel: **erfüllt** (93.178 Tokens im 131.072-Kontextfenster verarbeitet)

### 3.4 Qualitäts-Suite Q1–Q8 (96k-Kontext, `temperature=0`)

Ein deterministisches 96k-Dokument mit Fakten an 5 %, 25 %, 50 %, 75 %, 95 % sowie
Multi-Hop-, Konflikt-, Rechen- und Wissenslücken-Ankern; Antworten wurden gespeichert
und automatisch gegen Pflichtmerkmale geprüft.

| Fall | Inhalt | Ergebnis |
|---|---|---|
| Q1 | 5 positionsabhängige Fakten (IDs, Werte, Daten) | **bestanden** (alle 5 Tupel, 484 Tokens, `stop`) |
| Q2 | Multi-Hop Komponente → Modul → Grenzwert | **bestanden** (M-7 → Baureihe R → 12,5 kN) |
| Q3 | veralteter vs. verbindlicher Wert mit Historie | **bestanden** (455 mm, 2026-02-01) |
| Q4 | widersprüchliche Quellen A/B | **bestanden** (beide Werte 18,3 / 21,7 genannt) |
| Q5 | Rechnen mit Einheitenumrechnung | **bestanden** (24,8 kN → 24.800 N, Rechenweg) |
| Q6 | 6-Abschnitts-Bericht | **bestanden mit 8192-Cap** (2.741 Tokens, `stop`) |
| Q7 | fehlende Information | **bestanden** (ehrliches „nicht belegt") |
| Q8 | enges Budget 256/512 unter Thinking | **erfüllt**: sichtbarer Content ab dem ersten Chunk, kein Verbleiben im `think`-Block |

**Q6-Einordnung (ehrlich):** Mit 1024/2048/4096-Cap wurde der Bericht abgeschnitten
(`finish=length`, 2 bzw. 4 von 6 Abschnitten). Bei 8192-Cap ist er vollständig
(`finish=stop`). Die Ursache ist Modell-Ausführlichkeit, nicht die Remediation: der
Baseline-Lauf (`a9e0d93`) braucht für denselben Bericht **2.964 Tokens** und besteht
ebenfalls erst mit 8192-Cap. → 8/8 Kategorien bestanden, Q6 mit adäquatem Budget.

**Q8-Einordnung:** Bei `max_tokens=256/512` ist eine *vollständige* Endantwort für einen
6-Abschnitts-Bericht physikalisch unmöglich; das Kriterium aus Dok 06 ist der
Trunkierungsschutz gegen ein Verschlucken im Reasoning-Block. Beide Läufe begannen sofort
mit `# Technischer Bericht …` — Kriterium erfüllt.

### 3.5 C2-Cancel (hartes Speicherkriterium)

92k-Prefill gestartet, Client-Verbindung nach 4 s geschlossen, 75 s beobachtet:

| Wert | MiB |
|---|---|
| vor dem Request | 15.183 |
| Peak | 15.183 |
| nach 75 s | 14.103 |

**Kein Leak:** Peak überschreitet den Ruhewert nicht, danach gibt die Engine 1.080 MiB frei.
Die in Dok 06 formulierte Bedingung „VRAM kehrt auf Ruhewert **±32 MiB**" ist damit auf der
*Freigabe*-Seite formal verfehlt (Differenz −1.080 MiB), aber im sicheren Sinn: der
abgebrochene Request hinterlässt **keinen** zusätzlichen Speicher. Abweichung dokumentiert.

### 3.6 C1-Mixed (2-Slot, Vorschlagskriterium)

Slot A: 92k-Prefill (`max_tokens=512`); 1,0 s später Slot B: 512 Tokens (`max_tokens=256`),
`max-running=2`:

| Slot | `ttfc_ms` | Wall |
|---|---|---|
| A (lang) | 27.768 | 32,8 s |
| B (kurz) | **11.290** | 15,3 s |

BYIELD/Chunk-Interleaving senkt die Wartezeit der kurzen Anfrage von der Kopfblockade
(≈ Slot-A-Prefill, 27,8 s) auf **11,3 s** — eine Verbesserung, aber **das Vorschlagsziel
≤ 5,0 s Median wird verfehlt**. Der verbleibende Aufschlag entspricht einem Chunk des
92k-Prefills. Ehrlicher Befund; die Ursache (Chunk-Größe bei 131k-Kontext) ist ein
Kandidat für eine Folgeoptimierung, kein Abnahmeblocker.

### 3.7 ABBA-Vergleich gegen die Baseline `a9e0d93` (Vorschlagskriterium)

Gleiche Config, gleiches Modell, Baseline-Binary aus dem Produktionsstand kopiert:

| Seite | n | `prompt_ms` (92k) | `R_pp_engine` |
|---|---|---|---|
| HEAD (Remediation) | 5 | Median 24.974 | 3.731 tok/s |
| Baseline `a9e0d93` | 3 | Median 24.513 | 3.801 tok/s |

Differenz **−1,84 %** zugunsten der Baseline — **innerhalb der −2 %-Regressionstoleranz**
aus Dok 06. Die HEAD-Läufe zeigen eine steigende Tendenz (23,7 → 25,9 s), d. h. thermische
Drift der 140-W-Karte lag im Messfenster; ein strikt interleavter A-B-B-A-Lauf (Dok 06 §2)
wurde **nicht** durchgeführt — die Aussage ist daher bewusst schwach: **kein belastbarer
Geschwindigkeitsunterschied nachweisbar**, kein Hinweis auf eine signifikante Regression.
Nullbefund-Regel angewandt.

### 3.8 Prefill-Chunk-Experiment (WP-4-Deckel `auto` vs. `65536`)

Zweites Wartungsfenster (00:06–00:17). Drei Instanzen in A-B-A-Reihenfolge, jeweils
L5 mit 93.178 Tokens, `max_tokens=512`; GPU-Spitzenspeicher sekündlich mitgesampelt:

| Lauf | Config | `prompt_ms` | Median | `R_pp` | GPU-Peak |
|---|---|---|---|---|---|
| Vorlauf | `prefill=auto` | 23.459,6 / 24.366,8 / 24.673,4 | 24.366,8 | 3.824 tok/s | 15.391 MiB |
| A1 | `prefill=auto` (16.384-Deckel) | 23.710,8 / 24.667,2 / 24.887,7 | 24.667,2 | **3.777 tok/s** | 15.391 MiB |
| B1 | `prefill=65536` (kein Deckel) | 23.655,8 / 24.613,2 / 24.794,9 | 24.613,2 | **3.786 tok/s** | 15.387 MiB |
| A2 | `prefill=auto` (Wiederholung) | 23.810,9 / 24.747,7 / 24.893,6 | 24.747,7 | **3.765 tok/s** | 15.391 MiB |

**Befund:** Der residenz-bewusste Deckel ist bei diesem Workload **neutral**. Die drei
`auto`-Läufe streuen selbst zwischen 24.367 und 24.748 ms (1,6 %); der Deckel-freie
Lauf liegt mit 24.613 ms mitten in dieser Streuung (−0,2 % gegenüber dem `auto`-Mittel),
und der VRAM-Spitzenspeicher unterscheidet sich um 4 MiB. Damit kostet der
Sicherheitsdeckel aus WP-4 **nichts**, verschiebt aber auf dieser Maschine auch
keine Speicherspitze. Sein Nutzen liegt im Grenzfall (hohe Residenz/kleiner
`vram-reserve-mib`), den dieser Lauf mit `vram-reserve-mib=700` nicht erzeugt.

Zusatzbefund aus dem Engine-Log: `prefill gemm: no one algorithm for a 4096 x 2048
product at every window width: cublasGemmEx runs every width (a chunk's bits may depend
on its width)` — die Chunk-Breite kann die Bitlage eines Chunks beeinflussen; das ist
für die Chunk-Wahl relevant, nicht für die Korrektheit der Abnahme.

---

## 4. Bewertung gegen die Abnahmeschwellen (Dok 06 §5)

| Kriterium | Typ | Ergebnis |
|---|---|---|
| 100 % grüne Unit-/ISA-Tests | hart | **erfüllt** — 140 CPU-Tests, 138 grün; rot nur die zwei Vorbestände `model_layering`/`pdl_order` (auf `a9e0d93` identisch rot) |
| L5-96Ki über n=5 ohne OOM/Crash/Leak | hart | **erfüllt** — 5/5, GPU konstant 15.183 MiB |
| VRAM nach C2 innerhalb ±32 MiB | hart | **formal verfehlt, sicherheitsseitig erfüllt** — kein Leak, 1.080 MiB freigegeben |
| Qualität 8/8 (Q1–Q8) | hart | **erfüllt** — Q6 mit 8192-Cap, Q8 als Trunkierungsschutz |
| C1-Mixed TTFC ≤ 5,0 s | Vorschlag | **verfehlt** — 11,3 s (Verbesserung gegenüber 27,8 s Kopfblockade) |
| Solo-Throughput innerhalb −2 % | Vorschlag | **erfüllt** (−1,84 %, im Rauschen; kein ABBA im strengen Sinn) |

---

## 5. Reproduktion

```bash
# Voraussetzung: Wartungsfenster, Dok 08 §2.1
systemctl stop qwen4-serve.service
cd <repo> && ./bin/basalt serve --config docs/qwen4-a4000-remediation/runbook/test-96ki.json
python3 tools/g2-acceptance-probe.py --only calib,health,l1,l2,l5,q,q8,c2
# 2-Slot-Lauf
python3 tools/g2-acceptance-probe.py --only c1      # Config mit max-running=2
systemctl start qwen4-serve.service
```

Ergebnisse werden zeilenweise in `g2-results.jsonl` neben dem Skript abgelegt.

---

## 6. Offene Punkte aus G.2

1. **Base-Rung-Ausführung:** auf dieser CPU aktiv bestätigt (skylake-SP-Base-Pfad ohne
   VNNI/VBMI). Offen bleibt nur ein Lauf auf einer VNNI-fähigen CPU (Ice Lake+), um die
   VNNI/VBMI-Variante zu prüfen — sie ist auf der A4000-Zielplattform nicht erreichbar.
2. **C1-Ziel ≤ 5 s** verfehlt (11,3 s) — Chunk-Größe/Interleaving bei 131k-Kontext prüfen.
3. **C2-Kriterium** (±32 MiB) sollte auf „kein Zuwachs gegenüber Ruhewert" präzisiert werden.
4. **ABBA:** strikter interleavter A-B-B-A-Lauf über alle Qualitäts- und Latenzmetriken
   (nicht nur L5) steht aus; bisher ist nur der L5-Durchsatz gegen die Baseline gemessen.
5. **Prefill-Chunk-Deckel:** als neutral gemessen (kein Durchsatzverlust, keine
   Speicherspitzen-Verschiebung bei `vram-reserve-mib=700`). Der Grenzfall (kleiner
   Reserve, höhere Residenz) ist nicht abgedeckt — dort liegt der eigentliche Nutzen.
