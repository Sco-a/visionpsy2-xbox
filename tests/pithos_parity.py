#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Offline tests for the Pithos parity harness (no model, no console)."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/pithos-parity.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parity = _load(SCRIPT, "pithos_parity")

VOCAB = 8
PROMPT = "cold prefix 6ac5f0c2-1e77-4d21-9c31-5f7a9b0d2e44"


def _digest(values):
    return "sha256:" + hashlib.sha256(np.asarray(values, dtype="<f4").tobytes()).hexdigest()


def make_run(root, name, *, text="Paris is the capital.", backend="ggml", scale=1.0,
             lower_target=0.0, vision_scale=1.0):
    run = root / name
    run.mkdir(parents=True)
    row = (np.arange(VOCAB, dtype=np.float32) * scale)
    logits = np.tile(row, (4, 1))
    logits[:, 3] -= lower_target
    np.asarray(logits[-1], dtype="<f4").tofile(run / "logits.bin")
    (run / "logits.bin.json").write_text(json.dumps({
        "prompt": PROMPT, "backend": backend, "vocab_size": VOCAB,
        "top1_id": int(np.argmax(logits[-1])), "top1_piece": " Paris",
        "tokenizer_sha256": "tok", "model": "lfm3-1.7b-Q4_K_M.gguf",
    }))
    logits.tofile(run / "logits.positions.bin")
    (run / "logits.positions.json").write_text(json.dumps({
        "prompt": PROMPT, "backend": backend, "vocab_size": VOCAB, "stride": 1,
        "positions": [0, 1, 2, 3], "target_ids": [3] * 4,
    }))
    (run / "text.json").write_text(json.dumps({"temp": 0, "text": text, "prompt": PROMPT}))
    (np.asarray([1., 2., 3., 4.], dtype="<f4") * vision_scale).tofile(run / "vision.bin")
    state = {
        "kv": {"0": {"n_kv": 128, "digest": _digest(logits), "dtype": "f16"}},
        "positions": list(range(128)),
        "snapshot": {"taken_kv_digest": "kv-1", "restored_kv_digest": "kv-1"},
        "context_shift": {"shift": 32, "before": list(range(32, 64)),
                          "after": list(range(32))},
    }
    (run / "state.json").write_text(json.dumps(state))
    return run


class PithosParityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ref = make_run(self.root, "ggml")
        self.cand = make_run(self.root, "pithos", backend="pithos")

    def cli(self, *args, reference=None, candidate=None):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--reference", str(reference or self.ref),
             "--candidate", str(candidate or self.cand), *args],
            capture_output=True, text=True, check=False, timeout=30,
        )

    def test_identical_runs_pass_all_rules(self):
        report = self.root / "report.json"
        result = self.cli("--report", str(report))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)
        self.assertEqual(json.loads(report.read_text())["verdict"], "PASS")

    def test_top1_flip_fails(self):
        run = make_run(self.root, "flip", backend="pithos")
        values = np.fromfile(run / "logits.bin", dtype="<f4")
        values[VOCAB - 1] = -100.0
        values.tofile(run / "logits.bin")
        result = self.cli(candidate=run)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL ggml/logits/top1:", result.stdout)

    def test_rel_l2_threshold_is_independent_of_exact_match(self):
        checks, metrics = parity.compare_last_logits(self.ref, self.cand, 1.0, 1e-9, 4, 0.5)
        self.assertTrue(all(c.ok for c in checks))
        slightly = make_run(self.root, "slightly", scale=1.001)
        checks, metrics = parity.compare_last_logits(self.ref, slightly, 1.0, 1e-9, 4, 0.5)
        self.assertFalse(next(c.ok for c in checks if c.name == "logits/rel_l2"))
        self.assertGreater(metrics["rel_l2"], 0)

    def test_nll_delta_gate_catches_target_probability_loss(self):
        shifted = make_run(self.root, "nll", lower_target=2.0)
        checks, metrics = parity.compare_positions(self.ref, shifted, 0.01, 0.99, False)
        self.assertTrue(next(c.ok for c in checks if c.name == "positions/top1"))
        self.assertFalse(next(c.ok for c in checks if c.name == "positions/nll_delta"))
        self.assertGreater(metrics["nll_delta"], 1.9)
        checks, _ = parity.compare_positions(self.ref, shifted, 0.01, 0.99, True)
        self.assertTrue(all(c.ok for c in checks))

    def test_text_gate_requires_temp0_and_reports_first_diff(self):
        drifted = make_run(self.root, "text", text="Paris is the capital of France.")
        result = self.cli(candidate=drifted)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL ggml/text/temp0_exact:", result.stdout)
        checks, details = parity.compare_text(self.ref, drifted)
        self.assertEqual(details["first_diff_offset"], len("Paris is the capital"))
        (drifted / "text.json").write_text(json.dumps({"text": "no temp field"}))
        self.assertEqual(self.cli(candidate=drifted).returncode, 2)

    def test_golden_record_verify_and_tamper(self):
        golden = self.root / "golden"
        manifest = parity.record_golden(self.ref, golden)
        self.assertEqual(parity.verify_golden(golden), golden)
        self.assertIn("logits.positions.bin", manifest["artifacts"])
        (golden / "logits.bin").write_bytes(b"\x00\x00\x00\x00")
        with self.assertRaises(parity.SchemaError):
            parity.verify_golden(golden)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--reference", str(self.ref),
             "--candidate", str(self.cand), "--golden", str(golden)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 2)

    def test_golden_comparison_catches_pithos_drift(self):
        golden = self.root / "golden"
        parity.record_golden(self.ref, golden)
        drifted = make_run(self.root, "drifted", backend="pithos", scale=1.05,
                           text="Lyon is the capital.", vision_scale=2.0)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--reference", str(self.ref),
             "--candidate", str(drifted), "--golden", str(golden)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL golden/vision/rel_l2:", result.stdout)
        self.assertIn("FAIL golden/text/temp0_exact:", result.stdout)

    def test_missing_evidence_never_passes(self):
        (self.cand / "vision.bin").unlink()
        self.assertEqual(self.cli().returncode, 2)
        (self.cand / "state.json").unlink()
        self.assertEqual(self.cli("--rule", "state").returncode, 2)

    def test_metadata_mismatch_is_not_numerical_parity(self):
        sidecar = json.loads((self.cand / "logits.bin.json").read_text())
        sidecar["tokenizer_sha256"] = "different-tokenizer"
        (self.cand / "logits.bin.json").write_text(json.dumps(sidecar))
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("ggml/logits/metadata", result.stdout)

    def test_vision_embedding_drift_fails_vision_rule(self):
        drifted = make_run(self.root, "vision", backend="pithos", vision_scale=2.0)
        result = self.cli("--rule", "vision", candidate=drifted)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL ggml/vision/rel_l2:", result.stdout)


if __name__ == "__main__":
    unittest.main()
