# 08 — Integration, Isolierter Testbetrieb, Rollout und Rollback

## 1. Git- und Branch-Isolation

- Der bestehende Branch `ampere-sm86` bleibt unverändert auf Commit `307cd4c0ad7127ada4ee1f1715cd83682a4bef7f` (Eltern-Engine-Stand `a9e0d930aff45fe4e0ab9fe926a65cf43d31ea84`).
- Alle Planungsartefakte und freigegebenen Arbeitspakete (`WP-1`..`WP-5`) werden ausschließlich auf dem isolierten lokalen Branch **`feat/qwen4-a4000-remediation`** in sauber getrennten, atomaren Commits (`area: what it does`) abgelegt.
- Es erfolgt **kein Push** auf GitHub oder andere Remotes ohne ausdrückliche Freigabe des Nutzers (`AGENTS.md`).

---

## 2. Betriebsschutz und isolierter Testbetrieb auf dem Zielsystem (`pythia`)

### 2.1 Verbot unkontrollierter Eingriffe und VRAM-Konkurrenzrisiko
- Der laufende Produktivdienst `qwen4-serve.service` (`10.10.22.241:8080`, `/opt/local-llm.json`) darf **nicht ungefragt beendet, überschrieben oder umkonfiguriert** werden.
- **Wichtige Ressourcenwarnung für parallele Instanzen auf einer einzelnen RTX A4000 (`16.376 MiB` VRAM):**
  - Da die aktive Produktivinstanz bereits `~15,7 GiB` VRAM (Dense + DFlash2 + Experten-Cache bis `vram-reserve-mib = 700`) und `~24+ GiB` gelocktes/gepinntes Host-RAM belegt, kann **keine zweite Qwen4-35B-A3B-GPU-Instanz gleichzeitig** auf derselben RTX A4000 gestartet werden (sofortiger CUDA-OOM und Störung des Produktivdienstes!).
  - **Sicheres Vorgehen auf `pythia`:**
    1. **Kompilierung & CPU-/Konverter-Tests parallel zum laufenden Dienst erlaubt:** Build in separatem Verzeichnis (z. B. `/opt/basalt-remediation/build-sm86`), `check_isa_isolation.py`, `ctest -L cpu` (Skylake-AVX-512-Tests) und `serve/tests` benötigen **0 MiB VRAM** und stören `:8080` nicht.
    2. **GPU-Tests & ABBA-Abnahme ausschließlich im geplanten Wartungsfenster:** Vor Start der isolierten Testinstanz auf Port **`8099`** mit separater Config (`/opt/basalt-remediation/test-96ki.json`) und eigenem Cache-Verzeichnis wird `qwen4-serve.service` durch den Operator kontrolliert pausiert (`systemctl stop qwen4-serve.service`) und nach Testende sofort wieder gestartet — oder nach bestandener Abnahme gezielt umgestellt.

### 2.2 Referenzkonfiguration v2 für den isolierten Testbetrieb (`test-96ki.json`)
Migriert die dokumentierte v1-artige `/opt/local-llm.json` auf das aktuelle `"version": 2`-Schema unter Beibehaltung des API-Alias `"local"` und Absicherung des `98.304`-Token-Ziels (`96 Ki`):

```json
{
  "version": 2,
  "host": "0.0.0.0",
  "port": 8099,
  "default-model": "local",
  "models": {
    "local": {
      "model": "/opt/qwen4-iq3xxs.basalt",
      "max-context": 131072,
      "max-running": 2,
      "kv": "int8",
      "ple-io": "ram",
      "drafter": "dflash2",
      "prefill": "auto",
      "vram-reserve-mib": 700,
      "checkpoint-pool-mib": 4096,
      "reasoning-budget-tokens": 2048,
      "answer-room": 1024
    }
  }
}
```
*(Hinweis zum PCIe-3.0-Tradeoff aus Reviewbefund `WF-01`: Für reinen Einzelnutzer-Betrieb mit aktivem asynchronem `begin_loan_return` wird `"max-running": 1` (`C_solo_96ki`) gesetzt; für interaktiven Mischbetrieb mit `BYIELD`-Vorlassen kurzer Anfragen `"max-running": 2` (`C_target_2slot`). Für den 1M-Belastungstest `L6-Stress` wird `"max-context": 1048576` verwendet.)*

---

## 3. Feature- und Konfigurationsschalter zur Risikoisolierung

Jede Verhaltensänderung lässt sich zur Laufzeit ohne Re-Kompilierung eingrenzen oder gegenprüfen:
1. **Prefill-Chunk-Deckel (WP-4):** `prefill: "auto"` nutzt den neuen residenz-bewussten `16.384`-Deckel; `"prefill": "21248"` oder `"prefill": "auto:32768"` erzwingt auf demselben Binary jederzeit die alte Chunkgröße für direkte ABBA-Läufe.
2. **Parallel-Slots & `BYIELD` (WP-4):** `"max-running": 1` deaktiviert Batch-Slots und `prefill_alone_rows()` komplett (100 % Solo-Pfad wie Baseline); `"max-running": 2` aktiviert kooperatives `BYIELD` und Chunk-Interleaving.
3. **Drafter-Vergleich (WP-3 / WP-5):** `"drafter": "dflash2"` (Primärpfad) vs. `"mtp": "/opt/qwen4-mtp-fixed.basalt"` vs. `"spec": 0`.
4. **Thinking-/Antwortbudget:** `"reasoning-budget-tokens"` und `"answer-room"` sind sowohl global in der Config als auch pro HTTP-Request steuerbar.

---

## 4. Rollout- und 1-Kommando-Rollback-Prozedur

### 4.1 Geordneter Rollout (erst nach bestandener Phase-G-Abnahme auf `pythia`)
1. Backup des bestehenden Binaries und der Config anlegen (`cp -a /opt/local-llm.json /opt/local-llm.json.bak-a9e0d93`).
2. Neues Binary in separaten Versionspfad installieren (z. B. `/opt/basalt-v0.7.2-remediation/build/basalt`), Symlink oder `ExecStart` in Systemd-Drop-in erst nach erfolgreichem `:8099`-Abnahmelauf umschalten.
3. Nach Umschaltung Healthcheck prüfen: `GET /v1/models` (`id == "local"`, `status.value == "loaded"`, `meta.n_ctx == 131072`, `meta.pack_name` gesetzt) + `L1-WarmupGuard` + `L2-Short`.

### 4.2 Sofortiger Rollback auf die Baseline (`< 30 Sekunden`)
Tritt im Zielbetrieb eine Regression (OOM, Qualitätsabfall, Instabilität, unerwartete Latenz) auf:
1. **Konfigurations-Rollback ohne Binary-Tausch:** Wiederherstellen von `/opt/local-llm.json.bak-a9e0d93` (`max-running = 1`, `max-context = 1048576`) und `systemctl restart qwen4-serve.service`.
2. **Vollständiger Binary- & Git-Rollback auf `a9e0d930a`:**
   - Umschalten von `ExecStart` auf das unveränderte Baseline-Binary (`a9e0d930a`) + Wiederherstellen von `/opt/local-llm.json.bak-a9e0d93` + `systemctl restart qwen4-serve.service`.
   - Da weder `.basalt`-Packdateien noch persistente Systemzustände destruktiv verändert wurden, ist der Rollback zu **100 % zustandslos und sofort wirksam**.
