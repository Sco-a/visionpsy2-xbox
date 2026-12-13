#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Offline tests for the cold Pithos bench: UUID prefix, 3 reps, PARITY gate."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/pithos-bench.py"
_spec = importlib.util.spec_from_file_location("pithos_bench", SCRIPT)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def measurement(decode, prefill, *, prefix=None, hardware="xbox-series-s", reps=3):
    prefix = prefix or str(uuid.uuid4())
    doc = {"hardware": hardware, "model": "lfm3-1.7b-Q4_K_M.gguf", "prefix": prefix,
           "cold": True, "prompt": f"Explain cold prefill. UUID {prefix}",
           "decode": [], "prefill": []}
    for mode, tokens, tps in (("decode", 64, decode), ("prefill", 1374, prefill)):
        for i in range(reps):
            doc[mode].append({"tokens": tokens, "seconds": tokens / tps,
                              "peak_mib": 1024 + i, "submits": 2048 + i})
    return doc


class PithosBenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_cli(self, *args, hardware="xbox-series-s", doc=None):
        cmd = [sys.executable, str(SCRIPT), "--hardware", hardware, *args]
        if doc is not None:
            path = self.root / "measurement.json"
            path.write_text(json.dumps(doc))
            cmd += ["--input", str(path)]
        env = dict(os.environ)
        env.pop("XLLAMA_BENCH_HARDWARE", None)
        return subprocess.run(cmd, capture_output=True, text=True, check=False, env=env,
                              timeout=30)

    def test_dry_run_is_cold_uuid_prefixed_three_reps_and_declares_hardware(self):
        result = self.run_cli("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("xbox-series-s (operator-declared)", result.stdout)
        self.assertIn("No model or console was launched", result.stdout)
        plan = json.loads(result.stdout[result.stdout.index("{"):result.stdout.index("No model")])
        self.assertEqual(uuid.UUID(plan["prefix"]).version, 4)
        self.assertTrue(plan["cold"])
        self.assertEqual(plan["reps"], 3)
        self.assertEqual(plan["targets"], {"decode": 29.5, "prefill": 146.0})

    def test_template_has_all_measured_fields(self):
        result = self.run_cli("--template")
        self.assertEqual(result.returncode, 0)
        template = json.loads(result.stdout)
        self.assertTrue({"prefix", "cold", "decode", "prefill"} <= set(template))
        self.assertEqual(uuid.UUID(template["prefix"]).version, 4)

    def test_parity_passes_at_30_decode_150_prefill(self):
        out = self.root / "summary.json"
        result = self.run_cli("--out", str(out), doc=measurement(30.0, 150.0))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = json.loads(out.read_text())
        self.assertEqual(summary["verdict"], "parity")
        self.assertGreaterEqual(summary["comparison"]["pithos"]["decode"], 1.0)
        self.assertGreaterEqual(summary["comparison"]["ggml"]["prefill"], 1.0)
        self.assertIn("vs Pithos", result.stdout)
        self.assertIn("vs ggml", result.stdout)

    def test_below_parity_and_regression_have_distinct_exit_codes(self):
        self.assertEqual(self.run_cli(doc=measurement(25.0, 130.0)).returncode, 1)
        result = self.run_cli(doc=measurement(15.0, 90.0))
        self.assertEqual(result.returncode, 3)
        self.assertIn("verdict: regression", result.stdout)

    def test_median_memory_and_submits_are_reported(self):
        doc = measurement(30.0, 150.0)
        doc["decode"][0]["tokens"] = 32
        doc["decode"][0]["seconds"] = 32 / 10.0
        summary = bench.summarize(bench.parse_measurement(doc, "xbox-series-s"),
                                  29.5, 146.0, 20.4, 106.9)
        self.assertEqual(summary["decode"]["tok_s"], [10.0, 30.0, 30.0])
        self.assertEqual(summary["decode"]["median"], 30.0)
        self.assertEqual(summary["decode"]["peak_mib"], 1025)
        self.assertEqual(summary["decode"]["submits"], 2049)

    def test_invalid_evidence_is_refused(self):
        good = measurement(30.0, 150.0)
        cases = []
        doc = dict(good); doc.pop("hardware"); cases.append(doc)
        doc = dict(good); doc["hardware"] = "unknown"; cases.append(doc)
        doc = dict(good); doc["prefix"] = "not-a-uuid"; cases.append(doc)
        doc = dict(good); doc["cold"] = False; cases.append(doc)
        doc = dict(good); doc["decode"] = good["decode"][:2]; cases.append(doc)
        doc = dict(good); doc["prompt"] = "no prefix here"; cases.append(doc)
        doc = dict(good); doc["prefill"][0]["seconds"] = -1; cases.append(doc)
        doc = dict(good); doc["decode"][0]["tokens"] = 1.5; cases.append(doc)
        for doc in cases:
            with self.subTest(doc=doc):
                self.assertEqual(self.run_cli(doc=doc).returncode, 2)
        self.assertEqual(self.run_cli(hardware="", doc=good).returncode, 2)

    def test_fixed_uuid_prefix_and_hardware_env_are_accepted(self):
        prefix = str(uuid.uuid4())
        result = self.run_cli("--prefix", prefix, doc=measurement(30.0, 150.0, prefix=prefix))
        self.assertEqual(result.returncode, 0, result.stdout)
        env = dict(os.environ)
        env["XLLAMA_BENCH_HARDWARE"] = "xbox-series-x"
        path = self.root / "measurement.json"
        path.write_text(json.dumps(measurement(30.0, 150.0, hardware="xbox-series-x")))
        result = subprocess.run([sys.executable, str(SCRIPT), "--input", str(path)],
                                capture_output=True, text=True, env=env, check=False)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("xbox-series-x", result.stdout)

    def test_no_input_and_no_dry_run_is_refused(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("no live runner", result.stderr)


if __name__ == "__main__":
    unittest.main()
