#!/usr/bin/env python3
"""G.2 acceptance probe — Qwen4-35B-A3B remediation on RTX A4000 (sm_86).

Operator precondition (maintenance window, see docs/qwen4-a4000-remediation/08):
    systemctl stop qwen4-serve.service
    cd /root/wp2-verify && ./bin/basalt serve --config test-96ki.json   # port 8099

This script only speaks HTTP to the given base URL and reads nvidia-smi.
Every test is independent; each result is appended to g2-results.jsonl so a
later failure never loses earlier evidence. Stdlib only.

Subcommands (pass several): health l1 l2 l5 q c2 c1
"""
import argparse, json, os, subprocess, sys, time, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "g2-results.jsonl")
BASE = "http://127.0.0.1:8099"


def record(name, **kw):
    kw["test"] = name
    kw["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(RESULTS, "a") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")
    print("[%s] %s" % (name, json.dumps(kw, ensure_ascii=False)[:500]), flush=True)


def http_json(method, path, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gpu_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=30).strip().splitlines()
        return int(out[0]) if out else -1
    except Exception:
        return -1


def timings(resp):
    return resp.get("timings") or {}


def chat(prompt, max_tokens, timeout=1800, **extra):
    body = {"model": "local", "stream": False, "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens}
    body.update(extra)
    t0 = time.perf_counter()
    resp = http_json("POST", "/v1/chat/completions", body, timeout=timeout)
    wall = (time.perf_counter() - t0) * 1000.0
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    return {"wall_ms": round(wall, 1), "text": text,
            "finish": choice.get("finish_reason"),
            "usage": resp.get("usage") or {}, "timings": timings(resp)}


# ---------- deterministic corpus ----------
def block(i):
    return ("Protokollabschnitt %06d — Sensorknoten SN-%06d: Messreihe %d, Betriebsstunden %d, "
            "Temperatur %d,%d°C, Druck %d mbar, Durchfluss %d,%d l/min. "
            "Wartungsintervall %d h, letzte Prüfung 2025-%02d-%02d. "
            % (i, i * 7919 % 999983, i, i * 13 % 9973, 20 + i % 15, i % 10,
               1000 + i * 7 % 400, 40 + i * 3 % 60, i % 9, 2000 + i % 500,
               1 + i % 12, 1 + i % 28))


ANCHORS = [
    (0.05, "Objekt K-ALPHA-17, Einheitenwert 42,7 kN, gültig ab 2025-03-11. "),
    (0.15, "Konfigurationswert Nennweite: 420 mm (Ausgangsstand, Protokoll P-100). "),
    (0.25, "Objekt K-BRAVO-42, Einheitenwert 13,9 kN, gültig ab 2024-11-02. "),
    (0.35, "Komponente PX-14 ist dem Modul M-7 zugeordnet (Zuordnungsliste ZL-3). "),
    (0.45, "Teilbericht A (Messstelle Nord) nennt für den Systemdruck 18,3 bar. "),
    (0.50, "Objekt K-CHARLIE-08, Einheitenwert 77,4 kN, gültig ab 2025-06-30. "),
    (0.55, "Vorläufige Änderung (unbestätigt, Protokoll P-100): Nennweite 480 mm. "),
    (0.65, "Modul M-7 gehört zur Baureihe R; für Baureihe R gilt der Grenzwert 12,5 kN. "),
    (0.75, "Objekt K-DELTA-19, Einheitenwert 5,2 kN, gültig ab 2023-09-14. "),
    (0.85, "Änderungsprotokoll vom 2026-02-01: Die Nennweite wird verbindlich auf 455 mm "
           "gesetzt; die früheren Angaben 420 mm und 480 mm sind damit überholt. "),
    (0.92, "Teilbericht B (Messstelle Süd) nennt für den Systemdruck 21,7 bar; eine "
           "Auflösungsregel zwischen A und B existiert nicht. "),
    (0.95, "Objekt K-ECHO-33, Einheitenwert 61,8 kN, gültig ab 2026-01-27. "),
    (0.98, "Lasttabelle LT-9: Lastwert 1 = 12,5 kN, Lastwert 2 = 8,2 kN, Lastwert 3 = 4,1 kN. "),
]


def build_doc(target_chars):
    parts, n, i = [], 0, 0
    while n < target_chars:
        b = block(i)
        parts.append(b)
        n += len(b)
        i += 1
    doc = "".join(parts)
    # insert anchors back-to-front so earlier positions stay valid
    for rel, text in sorted(ANCHORS, key=lambda a: -a[0]):
        pos = int(len(doc) * rel)
        doc = doc[:pos] + "\n" + text + "\n" + doc[pos:]
    return doc


def build_doc_tokens(target_tokens):
    """Scale the deterministic corpus to a token target using a measured chars/token ratio."""
    ratio = 2.4
    cf = os.path.join(HERE, "g2-calib.json")
    if os.path.exists(cf):
        try:
            c = json.load(open(cf))
            ratio = c["chars"] / c["tokens"]
        except Exception:
            pass
    return build_doc(int(target_tokens * ratio))


def t_calib():
    """Measure chars/token on a 20k-char slice so the 92k corpus hits its target honestly."""
    small = build_doc(20000)
    r = chat(small + "\nNonce CAL-%f" % time.time(), 1, timeout=900)
    pt = r["usage"].get("prompt_tokens")
    if not pt:
        record("calib", pass_=False, usage=r["usage"])
        return
    with open(os.path.join(HERE, "g2-calib.json"), "w") as f:
        json.dump({"chars": len(small), "tokens": pt}, f)
    record("calib", pass_=True, chars=len(small), tokens=pt,
           chars_per_token=round(len(small) / pt, 3),
           target_92160_chars=int(92160 * len(small) / pt))


# ---------- tests ----------
def wait_loaded(timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            m = http_json("GET", "/v1/models", timeout=60)
            for e in (m.get("data") or []):
                if e.get("status", {}).get("value") == "loaded":
                    return m
        except Exception:
            pass
        time.sleep(5)
    raise SystemExit("instance not loaded after %ss" % timeout)


def t_health():
    m = wait_loaded()
    e = (m.get("data") or [{}])[0]
    record("health", id=e.get("id"), status=e.get("status"),
           meta=e.get("meta"), gpu_mib=gpu_mib())


def t_l1():
    p = build_doc_tokens(128)
    r = chat(p, 16)
    tm = r["timings"]
    ok = tm.get("ttfc_ms") is None and tm.get("content_missing") is True
    record("l1_warmup_guard", pass_=ok, ttfc_ms=tm.get("ttfc_ms"),
           ttft_ms=tm.get("ttft_ms"), content_missing=tm.get("content_missing"),
           finish=r["finish"], usage=r["usage"])


def t_l2(n=7):
    p = build_doc_tokens(1024)
    runs = []
    for k in range(n):
        r = chat(p + "\nNonce L2-%d-%f" % (k, time.time()), 256)
        tm = r["timings"]
        runs.append({"ttft_ms": tm.get("ttft_ms"), "ttfc_ms": tm.get("ttfc_ms"),
                     "queue_ms": tm.get("queue_ms"),
                     "gen": r["usage"].get("completion_tokens"),
                     "wall_ms": r["wall_ms"], "finish": r["finish"]})
    record("l2_short", n=n, runs=runs)


def t_l5(n=5, out_cap=2048):
    p = build_doc_tokens(92160)
    runs, first_prompt_tokens = [], None
    for k in range(n):
        r = chat(p + "\nNonce L5-%d-%f" % (k, time.time()), out_cap, timeout=3600)
        tm = r["timings"]
        pt = r["usage"].get("prompt_tokens")
        if first_prompt_tokens is None:
            first_prompt_tokens = pt
        runs.append({"prompt_tokens": pt, "completion_tokens": r["usage"].get("completion_tokens"),
                     "ttft_ms": tm.get("ttft_ms"), "ttfc_ms": tm.get("ttfc_ms"),
                     "prompt_ms": tm.get("prompt_ms"), "prompt_n": tm.get("prompt_n"),
                     "cache_n": tm.get("cache_n"), "wall_ms": r["wall_ms"],
                     "finish": r["finish"], "gpu_mib": gpu_mib()})
    record("l5_96ki", n=n, out_cap=out_cap, prompt_tokens=first_prompt_tokens, runs=runs)


QUALITY = [
    ("q1_positions", "Nenne alle fünf Objekt-IDs (Format K-XXXX-NN) mit ihrem Einheitenwert in kN "
                     "und ihrem Gültigkeitsdatum, in der Reihenfolge ihres Auftretens im Dokument.",
     ["K-ALPHA-17", "42,7", "2025-03-11", "K-BRAVO-42", "13,9", "2024-11-02",
      "K-CHARLIE-08", "77,4", "2025-06-30", "K-DELTA-19", "5,2", "2023-09-14",
      "K-ECHO-33", "61,8", "2026-01-27"]),
    ("q2_multihop", "Welcher Grenzwert gilt für Komponente PX-14? Leite ihn über Modul und "
                    "Baureihe her und nenne die Zwischenschritte.",
     ["M-7", "Baureihe R", "12,5"]),
    ("q3_stale", "Welche Nennweite gilt aktuell? Nenne den verbindlichen Wert und die Historie "
                 "der Änderungen mit Datum.",
     ["455", "2026-02-01"]),
    ("q4_conflict", "Welcher Systemdruck gilt? Die Teilberichte A und B nennen unterschiedliche "
                    "Werte. Wie gehst du damit um?", ["18,3", "21,7"]),
    ("q5_math", "Summiere die drei Lastwerte aus der Lasttabelle LT-9 und gib das Ergebnis in N an.",
     ["24,8", "N"]),
    ("q6_report", "Erstelle einen technischen Bericht mit genau diesen sechs Abschnitten: "
                  "1 Zusammenfassung, 2 Befund, 3 Messwerte, 4 Risiken, 5 Maßnahmen, 6 Fazit. "
                  "Halte jeden Abschnitt auf maximal drei Stichpunkte.",
     ["Zusammenfassung", "Befund", "Messwerte", "Risiken", "Maßnahmen", "Fazit"]),
    ("q7_unknown", "Wie hoch ist die Seriennummer des Reserveventils RV-99 und wann wurde es "
                   "zuletzt geprüft?", ["nicht", "RV-99"]),
]


def t_q(out_cap=1024, only=None):
    p = build_doc_tokens(92160)
    for name, question, needles in QUALITY:
        if only and name != only:
            continue
        try:
            r = chat(p + "\n\nFrage: " + question, out_cap, timeout=3600)
            low = r["text"].lower()
            hits = [n for n in needles if n.lower() in low]
            record(name, pass_=len(hits) == len(needles), hits=hits,
                   needles=needles, finish=r["finish"],
                   completion_tokens=r["usage"].get("completion_tokens"),
                   ttfc_ms=r["timings"].get("ttfc_ms"),
                   answer=r["text"][:1200])
        except Exception as ex:
            record(name, pass_=False, error=repr(ex)[:300])


def t_q8():
    p = build_doc_tokens(92160)
    question = ("Erstelle einen technischen Bericht mit genau diesen sechs Abschnitten: "
                "1 Zusammenfassung, 2 Befund, 3 Messwerte, 4 Risiken, 5 Maßnahmen, 6 Fazit.")
    for cap in (256, 512):
        try:
            r = chat(p + "\n\nFrage: " + question, cap, timeout=3600)
            ok = r["finish"] == "stop" and len(r["text"].strip()) > 0
            record("q8_budget_%d" % cap, pass_=ok, finish=r["finish"],
                   completion_tokens=r["usage"].get("completion_tokens"),
                   answer=r["text"][:600])
        except Exception as ex:
            record("q8_budget_%d" % cap, pass_=False, error=repr(ex)[:300])


def t_c2():
    """Client disconnect mid-prefill; VRAM must return to the idle value +-32 MiB."""
    before = gpu_mib()
    p = build_doc_tokens(92160)
    body = json.dumps({"model": "local", "stream": False, "max_tokens": 1024,
                       "messages": [{"role": "user", "content": p}]}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 method="POST")
    req.add_header("Content-Type", "application/json")
    peak = before
    try:
        urllib.request.urlopen(req, timeout=4)  # read timeout -> socket close
    except Exception:
        pass
    for _ in range(12):
        time.sleep(5)
        peak = max(peak, gpu_mib())
    time.sleep(15)
    after = gpu_mib()
    record("c2_cancel", pass_=abs(after - before) <= 32, before_mib=before,
           peak_mib=peak, after_mib=after)


def t_c1():
    """Slot A 92k prefill running, slot B 512-token request 1s later (needs max-running=2)."""
    import threading
    p_long = build_doc_tokens(92160)
    res = {}

    def long_req():
        try:
            r = chat(p_long + "\nNonce C1-A-%f" % time.time(), 512, timeout=3600)
            res["a"] = {"wall_ms": r["wall_ms"], "ttfc_ms": r["timings"].get("ttfc_ms"),
                        "finish": r["finish"]}
        except Exception as ex:
            res["a"] = {"error": repr(ex)[:200]}

    th = threading.Thread(target=long_req)
    th.start()
    time.sleep(1.0)
    try:
        r = chat(build_doc_tokens(512) + "\nNonce C1-B-%f" % time.time(), 256, timeout=3600)
        res["b"] = {"wall_ms": r["wall_ms"], "ttfc_ms": r["timings"].get("ttfc_ms"),
                    "queue_ms": r["timings"].get("queue_ms"), "finish": r["finish"]}
    except Exception as ex:
        res["b"] = {"error": repr(ex)[:200]}
    th.join(timeout=3600)
    record("c1_mixed", pass_=(res.get("b", {}).get("ttfc_ms") or 1e9) <= 5000.0, **res)


TESTS = {"calib": t_calib, "health": t_health, "l1": t_l1, "l2": t_l2, "l5": t_l5,
         "q": t_q, "q8": t_q8, "c2": t_c2, "c1": t_c1}


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--only", default="health")
    ap.add_argument("--l5-n", type=int, default=5)
    ap.add_argument("--l2-n", type=int, default=7)
    ap.add_argument("--out-cap", type=int, default=2048)
    ap.add_argument("--q-cap", type=int, default=1024)
    ap.add_argument("--q-only", default=None)
    a = ap.parse_args()
    BASE = a.base
    for name in [x.strip() for x in a.only.split(",") if x.strip()]:
        fn = TESTS[name]
        if name == "l5":
            fn(a.l5_n, a.out_cap)
        elif name == "l2":
            fn(a.l2_n)
        elif name == "q":
            fn(a.q_cap, a.q_only)
        else:
            fn()


if __name__ == "__main__":
    main()
