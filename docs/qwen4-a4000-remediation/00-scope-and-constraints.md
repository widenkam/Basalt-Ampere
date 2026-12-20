# 00 — Scope, Ziele und Randbedingungen

## 1. Auftrag und Geltungsbereich

Dieses Planungsdokument definiert den verbindlichen Rahmen für die softwaretechnische Verbesserung von **Basalt-Ampere** für **Qwen4-35B-A3B (`qwen4exp`)** auf der dokumentierten Einzel-GPU-Zielumgebung. Maßgebliche Problembeschreibung ist `qwen4-problem-description_2.md` (Version 2 vom 18.12.2026); `qwen4-problem-description.md` dient ausschließlich der historischen Abgrenzung widerlegter oder zurückgenommener Annahmen.

Es wurde vor Abschluss der Planungsphasen A–E kein Produktiv- oder Optimierungspatch geschrieben.

## 2. Zielsystem und feste Randbedingungen

| Komponente | Verbindliche Randbedingung |
|---|---|
| GPU | 1× NVIDIA RTX A4000, `16.376 MiB` VRAM, Compute Capability `sm_86` (Ampere, 48 SMs, kein Hardware-FP8/FP4-MMA, kein `sm_90+`-TMA) |
| CPU | Intel Xeon Gold 6130 (Skylake-SP): `AVX-512 F/DQ/CD/BW/VL`, `BMI2`, `FMA`, `F16C` vorhanden; **`AVX-512 VNNI` und `AVX-512 VBMI` fehlen** |
| Laufzeitumgebung | Proxmox-Host `ares`, LXC 201 `pythia`, Dienst `qwen4-serve.service`, Port `8080` |
| API-Vertrag | Bestehende OpenAI-kompatible HTTP/SSE-API (`/v1/chat/completions`, `/v1/models`) mit stabilem Modell-Alias `"local"` |
| Ausgangsstand | Branch `ampere-sm86`, Engine-Stand `a9e0d930aff45fe4e0ab9fe926a65cf43d31ea84` (`v0.7.2-ampere.1`), Arbeitsbaum `307cd4c0ad7127ada4ee1f1715cd83682a4bef7f` |
| Ausgangspack & Config | `/opt/qwen4-iq3xxs.basalt` (`30.005.876.154` B ≈ `27,95 GiB`), `max-context=1048576`, `kv=int8`, `ple-io=ram`, `drafter=dflash2`, `vram-reserve-mib=700` |

## 3. Verbindliche Kontextdefinition (`96k`-Betriebsziel)

Zur Vermeidung von Mehrdeutigkeiten zwischen dezimalen `96.000` Tokens und binären `96 KiTokens` legt dieser Plan fest:

- **Verbindliches nutzbares Mindest-Kontextziel:** **`96 KiTokens = 98.304 Tokens`** (`96 × 1.024`, exakt teilbar durch Basalts 256-Token-KV-/Chunk-Raster und QSA-4er-Indexblöcke; deckt `96.000` dezimale Tokens mit `+2.304` Tokens Reserve vollständig ab).
- **Pflicht-Tokenbudget einer einzelnen Sitzung bei `98.304` nutzbaren Tokens:**
  - Systemprompt, Qwen4-Chattemplate (`serve/models/qwen4_encoding.py`) und Tool-Schemata: bis `4.096` Tokens;
  - Nutzereingabe / Dokumentkontext / Historie: bis `86.016` Tokens (Standardprofil) bzw. bis `94.208` Tokens (Extraktionsprofil mit kurzem Antwortbudget);
  - Interner Reasoning-Kanal (`<think>…</think>`): explizit budgetiert (z. B. `2.048–4.096` Tokens über `reasoning-budget-tokens` bzw. `answer-room`);
  - Sichtbare Endantwort (`delta.content` / `tool_calls`): mindestens `2.048–4.096` reservierte Tokens (`answer-room`) zuzüglich `SLOT_MARGIN = 8` Tokens.
- **Konfiguriertes Kontextfenster (`max-context`):** Empfohlenes primäres Betriebsprofil ist `max-context = 131072` (`128 KiTokens`), sodass `98.304` aktive Tokens plus `32.768` Tokens Spielraum für parallele Kurzrequests/Ausgabe ohne unnötige 1M-Tabellen-Vorhaltung (`suffix-draft`, `qsa_set_bytes`) sicher abgedeckt sind. `max-context = 1048576` (`1 MiTokens`) bleibt als gesondertes Belastungs-/Kompatibilitätsprofil erhalten und wird separat getestet.
- **Verbot verdeckter Kürzung:** Keine Optimierung darf Eingaben trunkieren, das nutzbare Fenster unter `98.304` Tokens senken oder notwendige Korrektheitsprüfungen abschalten.

## 4. Optimierungsziele („Vier Uhren“)

Gemeinsam zu verbessern bzw. abzusichern sind:
1. **Eingabeuhr:** Tatsächlicher Prefill-Durchsatz auf neuen Tokens sowie wirksame Präfix-/Checkpoint-Wiederverwendung.
2. **Sichtbarkeitsuhr:** Clientseitige Zeit bis zum ersten nichtleeren sichtbaren Antworttext (`delta.content` bzw. `tool_calls`), sauber getrennt von leeren Rollen-Chunks (`content: ""`) und internem Reasoning (`delta.reasoning_content`).
3. **Ausgabeuhr:** Netto-Decode-Durchsatz, Inter-Chunk-Gleichmäßigkeit (Lückenarmut) und Verhalten unter gemischter Parallelität (langer Prefill + kurze interaktive Anfrage).
4. **Antwortuhr & Stabilität:** Zeit bis zur fachlich korrekten, vollständigen Endantwort ohne Reasoning-Budget-Abschnitt, bei stabiler VRAM-/RAM-Belegung und sauberem Ressourcen-Rollback bei Abbruch/Timeout.

## 5. Nichtziele und unzulässige Scheinoptimierungen

- **Nichtziele:** Hardwaretausch (GPU/CPU/RAM), Wechsel auf ein anderes Sprachmodell, ungeprüftes Wholesale-Rebase auf unvalidierte Upstream-Branches (`v0.8.0+`), sowie stillschweigende Approximation/Retrieval/Kompression anstelle vollständiger Kontextverarbeitung.
- **Verbotene Scheinoptimierungen:** Frühes Senden von Leerstrings/Floskeln als vermeintliche TTFT-Senkung, falsche Tokenzähler, unausgewiesenes Prefix-Caching in Cold-Benchmarks, heimliches Absenken von `max_tokens` oder Modellpräzision sowie unbelegte Versprechen einer kontextlängenunabhängigen TTFT für vollständig neue Prompts.

## 6. Aktuelle Zugriffsgrenzen und Umgebungsbefund

Die Analyse und Entwicklung erfolgt auf einer lokalen Entwickler-Workstation (**macOS Darwin arm64**, Apple Silicon):
- **Vorhanden:** Vollständiger Git-Klon (`307cd4c0a`), `clang++`/`gcc-15` (Host-C++20), Python `3.14` (`numpy`) und Python `3.10` (`numpy`, `jinja2`), Lesbarkeit öffentlicher GitHub-Issues/PRs von `dunkman/Basalt-Ampere` und `KurrynDev13/Basalt-Ada`.
- **Nicht lokal vorhanden (echte Blockaden für Endabnahme):** Kein Zugriff auf LXC `pythia` (`ares`), kein `nvcc` / CUDA-13-Toolkit, keine `sm_86`-GPU (RTX A4000), keine Xeon-Skylake-SP-CPU, keine Modellpacks (`/opt/qwen4-iq3xxs.basalt`, `/opt/qwen4-mtp.basalt`) und keine Rohlogs (`/root/.cache/basalt/.../engine.log`).
- **Konsequenz:** Lokale Host-/Python-Unittests und plattformneutrale C++-Tests werden lokal ausgeführt; CUDA-Kompilierung (`sm_86`), Skylake-AVX-512-Laufzeitmessungen, ABBA-Benchmarks und Qualitätssuite auf `pythia` werden als reproduzierbare Abnahmekommandos geliefert und bis zur Ausführung auf Zielhardware strikt als **noch nicht auf Zielhardware validiert** ausgewiesen.
