#!/usr/bin/env python3
"""Contract tests for release metadata and archive inputs."""

import json
import subprocess
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseMetadataTests(unittest.TestCase):
    def test_ssot_matches_generated_metadata(self):
        release = tomllib.loads((ROOT / "release.toml").read_text())["release"]
        citation = (ROOT / "CITATION.cff").read_text()
        zenodo = json.loads((ROOT / ".zenodo.json").read_text())
        self.assertIn(f'version: "{release["version"]}"', citation)
        self.assertEqual(zenodo["version"], release["version"])

    def test_checker_passes_without_publishing(self):
        result = subprocess.run(
            ["python3", "scripts/check-release-metadata.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_doi_is_recorded_after_reservation(self):
        # No DOI exists until a Zenodo deposit reserves one; when it does, the
        # citation must carry the same version DOI as the release SSOT.
        release = tomllib.loads((ROOT / "release.toml").read_text())["release"]
        citation = (ROOT / "CITATION.cff").read_text()
        if release.get("version_doi"):
            self.assertIn(f'doi: "{release["version_doi"]}"', citation)
        else:
            self.assertNotIn("\ndoi:", citation)

    def test_tag_gate_accepts_reserved_doi(self):
        # --require-doi is the tag gate: it passes only when a DOI was
        # reserved for this release, and must fail while there is none.
        release = tomllib.loads((ROOT / "release.toml").read_text())["release"]
        result = subprocess.run(
            ["python3", "scripts/check-release-metadata.py", "--require-doi"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if release.get("version_doi") and release.get("concept_doi"):
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
