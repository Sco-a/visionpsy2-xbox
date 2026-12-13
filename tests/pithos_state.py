#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""KV, state, snapshot and context-shift gates for the Pithos parity harness."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/pithos-parity.py"
_spec = importlib.util.spec_from_file_location("pithos_parity_state", SCRIPT)
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)


def base_state():
    return {
        "kv": {
            "0": {"n_kv": 512, "digest": "kv0", "dtype": "f16"},
            "1": {"n_kv": 512, "digest": "kv1", "dtype": "f16"},
        },
        "positions": list(range(512)),
        "snapshot": {"taken_kv_digest": "kv0", "restored_kv_digest": "kv0"},
        "context_shift": {"shift": 128, "before": list(range(128, 160)),
                          "after": list(range(32))},
    }


class PithosStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ref_dir = self.root / "ggml"
        self.cand_dir = self.root / "pithos"
        self.ref_dir.mkdir()
        self.cand_dir.mkdir()
        self.state = base_state()
        self._write(self.ref_dir, self.state)
        self._write(self.cand_dir, copy.deepcopy(self.state))

    def _write(self, run, state):
        (run / "state.json").write_text(json.dumps(state))

    def checks(self):
        return parity.compare_state(self.ref_dir, self.cand_dir)[0]

    def cli(self):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--reference", str(self.ref_dir),
             "--candidate", str(self.cand_dir), "--rule", "state"],
            capture_output=True, text=True, check=False, timeout=30,
        )

    def test_identical_kv_and_state_passes(self):
        self.assertTrue(all(c.ok for c in self.checks()))
        self.assertEqual(self.cli().returncode, 0)

    def test_kv_digest_mismatch_fails(self):
        state = copy.deepcopy(self.state)
        state["kv"]["1"]["digest"] = "kv-changed"
        self._write(self.cand_dir, state)
        checks = self.checks()
        self.assertFalse(next(c.ok for c in checks if c.name == "state/kv"))
        self.assertEqual(self.cli().returncode, 1)

    def test_kv_layer_set_and_n_kv_mismatch_fail(self):
        state = copy.deepcopy(self.state)
        del state["kv"]["1"]
        self._write(self.cand_dir, state)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/layers"))
        state = copy.deepcopy(self.state)
        state["kv"]["0"]["n_kv"] = 511
        self._write(self.cand_dir, state)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/kv"))

    def test_snapshot_restore_must_match_taken_digest(self):
        state = copy.deepcopy(self.state)
        state["snapshot"]["restored_kv_digest"] = "kv-2"
        self._write(self.cand_dir, state)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/snapshot"))
        self.assertEqual(self.cli().returncode, 1)

    def test_missing_snapshot_in_either_arm_fails(self):
        state = copy.deepcopy(self.state)
        del state["snapshot"]
        self._write(self.cand_dir, state)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/snapshot"))

    def test_context_shift_rebase_is_exact(self):
        self.assertTrue(next(c.ok for c in self.checks() if c.name == "state/context_shift"))
        state = copy.deepcopy(self.state)
        state["context_shift"]["after"] = list(range(31))
        self._write(self.cand_dir, state)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/context_shift"))

    def test_context_shift_inputs_must_agree(self):
        state = copy.deepcopy(self.state)
        state["context_shift"]["shift"] = 64
        self._write(self.cand_dir, state)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/context_shift"))
        state = copy.deepcopy(self.state)
        state["positions"] = list(range(1, 513))
        self._write(self.cand_dir, state)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/positions"))

    def test_without_context_shift_positions_compare_exactly(self):
        state = copy.deepcopy(self.state)
        del state["context_shift"]
        self._write(self.ref_dir, state)
        self._write(self.cand_dir, copy.deepcopy(state))
        self.assertTrue(next(c.ok for c in self.checks() if c.name == "state/positions"))
        cand = copy.deepcopy(state)
        cand["positions"][0] = 1
        self._write(self.cand_dir, cand)
        self.assertFalse(next(c.ok for c in self.checks() if c.name == "state/positions"))

    def test_malformed_state_fails_closed(self):
        self._write(self.cand_dir, {"kv": {}, "positions": []})
        self.assertEqual(self.cli().returncode, 2)
        broken = copy.deepcopy(self.state)
        broken["kv"]["0"] = {"n_kv": "512", "digest": "kv0", "dtype": "f16"}
        self._write(self.cand_dir, broken)
        self.assertEqual(self.cli().returncode, 2)


if __name__ == "__main__":
    unittest.main()
