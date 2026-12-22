#!/usr/bin/env python3
"""Catalogue licence invariants after the legacy-model purge.

The only catalogued model (visionpsy2-490m) is downloaded from its Hugging
Face repo, whose Apache-2.0 licence travels with the weights. No entry uses
the old models-v1 re-host lane (committed licence sidecars under LICENSES/)
or a LiquidAI (LFM) source; those lanes were removed from this fork. The
tests guard that invariant and the withdrawn-model rule.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "uwp/models/manifest.json"
MODELS_V1 = "https://github.com/gianlucamazza/xllama/releases/download/models-v1"


def _file_by_name(entry: dict, filename: str) -> dict | None:
    for f in entry.get("files", []):
        if f.get("filename") == filename:
            return f
    return None


class CatalogLicenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.cat = {e["name"]: e for e in cls.manifest["models"]}

    def test_no_models_v1_rehost_entries(self) -> None:
        hosted = [
            name
            for name, e in self.cat.items()
            if e.get("hf_base_url") == MODELS_V1
        ]
        self.assertEqual(hosted, [], "the models-v1 re-host lane is removed")

    def test_no_liquidai_entries(self) -> None:
        liquid = [
            name
            for name, e in self.cat.items()
            if "huggingface.co/LiquidAI/" in e.get("hf_base_url", "")
        ]
        self.assertEqual(liquid, [], "the LFM catalogue lane is removed")

    def test_qwen25_coder_3b_not_rehosted(self) -> None:
        # Withdrawn by #361 (Qwen Research License); must never be re-hosted.
        entry = self.cat.get("qwen25-coder-3b")
        if entry is not None:
            self.assertNotIn("models-v1", entry.get("hf_base_url", ""))
            self.assertIsNone(_file_by_name(entry, "LICENSE"))


if __name__ == "__main__":
    unittest.main()
