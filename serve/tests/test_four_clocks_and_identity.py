"""Unit tests for WP-1: Four-Clocks telemetry, honest missing-content ttfc_ms, and /v1/models pack identity."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.api.openai import openai_chunks, openai_collect  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service, done_line, request_timings  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


class TimedMockEngine(MockEngine):
    """MockEngine that simulates engine DONE figures (`prompt_ms`, `decode_ms`, `reused`) and per-token pacing."""

    def __init__(self, tok, script, *, max_context=131072, prompt_ms=120.0, decode_ms=80.0, reused=0, delay_s=0.002):
        super().__init__(tok, script, max_context=max_context)
        self._prompt_ms = prompt_ms
        self._decode_ms = decode_ms
        self._reused = reused
        self._delay_s = delay_s
        self.info = {"quant": "UD-IQ3_XXS"}

    def generate(self, prompt_ids, max_new, sampling, cancel, **kw):
        gen = super().generate(prompt_ids, max_new, sampling, cancel, **kw)
        count = 0
        try:
            for t in gen:
                if t is not None:
                    count += 1
                    if self._delay_s > 0:
                        time.sleep(self._delay_s)
                yield t
        finally:
            self.last = {
                "finish": "stop",
                "prompt_ms": self._prompt_ms,
                "decode_ms": self._decode_ms,
                "generated": count,
                "reused": self._reused,
                "drafts_offered": 12,
                "drafts_accepted": 9,
            }


class TestFourClocksAndIdentity(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")

    def test_request_timings_backward_compatibility(self):
        base = {"prompt_ms": 1000.0, "decode_ms": 500.0, "generated": 25, "reused": 100}
        tm = request_timings(612, 25, base)
        self.assertEqual(
            set(tm.keys()),
            {
                "cache_n",
                "prompt_n",
                "prompt_ms",
                "prompt_per_token_ms",
                "prompt_per_second",
                "predicted_n",
                "predicted_ms",
                "predicted_per_token_ms",
                "predicted_per_second",
            },
        )
        self.assertIn("512t/s", done_line(0, 612, 25, "stop", False, tm, 1.0, 40.0))

    def test_missing_visible_content_sets_ttfc_null_not_total_duration(self):
        # Simulates the 117-token warmup with max_tokens=16 where all tokens stay inside <think>
        eng = TimedMockEngine(self.tok, ["thinking only without closing tag"], prompt_ms=50.0, decode_ms=40.0)
        svc = Service(eng, self.tok, self.tpl, model_name="local", pack_name="Qwen4-35B-A3B UD-IQ3_XXS", arch="qwen4exp")
        req = {"model": "local", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": True}
        ids = [65] * 32
        chunks = [c for c in openai_chunks(svc, req, ids, True, None, 16, threading.Event()) if c is not None]
        # First chunk is the empty assistant role header; must NOT count as visible content!
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        final = chunks[-1]
        tm = final["timings"]
        self.assertIsNotNone(tm["ttft_ms"])
        self.assertIsNone(tm["ttfc_ms"])
        self.assertTrue(tm["content_missing"])
        self.assertEqual(tm["content_n"], 0)
        self.assertGreater(tm["reasoning_n"], 0)
        self.assertTrue(svc.history[-1]["content_missing"])
        self.assertIsNone(svc.history[-1]["ttfc_s"])

    def test_reasoning_then_visible_content_separates_ttft_ttfc_and_gaps(self):
        eng = TimedMockEngine(self.tok, ["plan</think>\n\nanswer ok"], prompt_ms=200.0, decode_ms=100.0, reused=10)
        svc = Service(eng, self.tok, self.tpl, model_name="local", pack_name="Qwen4-35B-A3B UD-IQ3_XXS", arch="qwen4exp")
        req = {"model": "local", "messages": [{"role": "user", "content": "solve"}], "max_tokens": 64, "stream": False}
        ids = [65] * 50
        resp = openai_collect(openai_chunks(svc, req, ids, True, None, 64, threading.Event()))
        tm = resp["timings"]
        self.assertFalse(tm["content_missing"])
        self.assertIsNotNone(tm["ttft_ms"])
        self.assertIsNotNone(tm["ttfc_ms"])
        self.assertGreaterEqual(tm["ttfc_ms"], tm["ttft_ms"])
        self.assertEqual(tm["cache_n"], 10)
        self.assertEqual(tm["prompt_n"], 40)
        self.assertGreater(tm["reasoning_n"], 0)
        self.assertGreater(tm["content_n"], 0)
        self.assertIsNotNone(tm["gap_p50_ms"])
        self.assertIsNotNone(tm["gap_max_ms"])
        self.assertGreaterEqual(tm["gap_max_ms"], tm["gap_p50_ms"])

    def test_model_entry_preserves_local_alias_and_exposes_pack_identity(self):
        eng = TimedMockEngine(self.tok, ["ok"], max_context=131072)
        svc = Service(
            eng,
            self.tok,
            self.tpl,
            model_name="local",
            pack_name="Qwen4-35B-A3B UD-IQ3_XXS",
            arch="qwen4exp",
        )
        entry = svc.model_entry()
        self.assertEqual(entry["id"], "local")
        self.assertEqual(entry["meta"]["n_ctx"], 131072)
        self.assertEqual(entry["meta"]["pack_name"], "Qwen4-35B-A3B UD-IQ3_XXS")
        self.assertEqual(entry["meta"]["arch"], "qwen4exp")
        self.assertEqual(entry["meta"]["quant"], "UD-IQ3_XXS")


if __name__ == "__main__":
    unittest.main()
