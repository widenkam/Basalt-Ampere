"""Unit tests for Qwen4-35B-A3B converter naming, dynamic MTP shapes, text draft vocab, and mtp_fetch --repo."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from arch import for_architecture  # noqa: E402
from model_sections import ConvertError, MTP_EXPERTS, Mtp, draft_vocab_bytes  # noqa: E402
import mtp_fetch  # noqa: E402


class TestQwen4A3bConvert(unittest.TestCase):
    def test_default_name_distinguishes_qwen4_a3b_and_flash_next(self):
        arch = for_architecture("qwen4exp")
        self.assertEqual(
            arch.default_name("Qwen4-35B-A3B-UD-IQ3_XXS.gguf", {"qwen4exp.embedding_length": 2048}),
            "Qwen4-35B-A3B UD-IQ3_XXS",
        )
        self.assertEqual(
            arch.default_name("model-00001-of-00002.gguf", {"qwen4exp.embedding_length": 2048}),
            "Qwen4-35B-A3B",
        )
        self.assertEqual(
            arch.default_name("Qwen3.8-Flash-Next-IQ3_XXS.gguf", {"qwen4exp.embedding_length": 2560}),
            "Qwen3.8-Flash-Next IQ3_XXS",
        )
        self.assertEqual(
            arch.default_name("model.gguf", {"qwen4exp.embedding_length": 2560}),
            "Qwen3.8-Flash-Next",
        )

    def test_mtp_supports_qwen4_a3b_manifest_shapes_and_rejects_mismatch(self):
        ne, h, ff = 4, 128, 64
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            gu = np.zeros((ne, 2 * ff, h), dtype="<u2")
            dn = np.zeros((ne, h, ff), dtype="<u2")
            (root / "gu.bin").write_bytes(gu.tobytes())
            (root / "dn.bin").write_bytes(dn.tobytes())
            manifest = [
                {"name": MTP_EXPERTS[0], "file": "gu.bin", "shape": [ne, 2 * ff, h], "sha256": "a" * 64},
                {"name": MTP_EXPERTS[1], "file": "dn.bin", "shape": [ne, h, ff], "sha256": "b" * 64},
            ]
            (root / "mtp-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            mtp = Mtp(root)
            self.assertEqual((mtp.mtp_ne, mtp.mtp_h, mtp.mtp_ff), (ne, h, ff))
            blobs = list(mtp.expert_chunks())
            self.assertEqual(len(blobs), ne)
            self.assertEqual(sum(len(b) for b in blobs), mtp.expert_bytes)

            bad = [
                {"name": MTP_EXPERTS[0], "file": "gu.bin", "shape": [ne, 2 * ff, h], "sha256": "a" * 64},
                {"name": MTP_EXPERTS[1], "file": "dn.bin", "shape": [ne, h, ff + 64], "sha256": "b" * 64},
            ]
            (root / "mtp-manifest.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ConvertError):
                Mtp(root)

    def test_draft_vocab_bytes_accepts_shipped_qwen4_text_and_binary(self):
        shipped = HERE.parent.parent / "data" / "draft-vocab" / "qwen4-mtp.txt"
        raw = draft_vocab_bytes(shipped, n_vocab=248320)
        ids = np.frombuffer(raw, dtype="<i4")
        self.assertEqual(ids.size, 40282 + 65774)
        self.assertGreaterEqual(int(ids.min()), 0)
        self.assertLess(int(ids.max()), 248320)

        with tempfile.TemporaryDirectory() as td:
            p_bin = pathlib.Path(td) / "vocab.bin"
            # Starts with 0x23 ('#') as low byte of token id 35: must still parse as binary int32!
            p_bin.write_bytes(struct.pack("<3i", 35, 100, 2047))
            self.assertEqual(draft_vocab_bytes(p_bin, n_vocab=4096), struct.pack("<3i", 35, 100, 2047))
            with self.assertRaises(ConvertError):
                draft_vocab_bytes(p_bin, n_vocab=1000)

    def test_mtp_fetch_configure_repo_pins_both_checkpoints(self):
        try:
            url_q4 = mtp_fetch.configure_repo("Qwen/Qwen4-35B-A3B", None)
            self.assertIn("/Qwen/Qwen4-35B-A3B/resolve/%s/" % mtp_fetch.PINS["Qwen/Qwen4-35B-A3B"], url_q4)
            self.assertTrue(mtp_fetch.pinned())
            url_main = mtp_fetch.configure_repo("Qwen/Qwen4-35B-A3B", "main")
            self.assertIn("/Qwen/Qwen4-35B-A3B/resolve/main/", url_main)
            self.assertFalse(mtp_fetch.pinned())      # an explicit revision is not hash-checked
            url_def = mtp_fetch.configure_repo(mtp_fetch.DEFAULT_REPO_ID, None)
            self.assertIn("/resolve/%s/" % mtp_fetch.PINNED_REVISION, url_def)
            self.assertTrue(mtp_fetch.pinned())
        finally:
            mtp_fetch.configure_repo(mtp_fetch.DEFAULT_REPO_ID, None)


if __name__ == "__main__":
    unittest.main()
