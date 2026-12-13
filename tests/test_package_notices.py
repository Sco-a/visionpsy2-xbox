#!/usr/bin/env python3
"""MSIX packaging of redistributed runtime licence notices.

Linux CI cannot build the UWP package. This check asserts the project item
list that MSBuild copies into the MSIX: each notice file exists under
LICENSES/ and is DeploymentContent with TargetPath licenses\\<name>.
"""

from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VCXPROJ = ROOT / "uwp/xllama.vcxproj"
LICENSES = ROOT / "LICENSES"
MSBUILD_NS = "http://schemas.microsoft.com/developer/msbuild/2003"

# (LICENSES/ filename, expected TargetPath inside the MSIX)
PACKAGE_NOTICES = [
    ("llama.cpp-LICENSE", r"licenses\llama.cpp-LICENSE"),
]


def _norm(path: str) -> str:
    return path.replace("/", "\\").lower()


class PackageNoticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tree = ET.parse(VCXPROJ)
        ns = {"m": MSBUILD_NS}
        items = []
        for none in tree.getroot().findall(".//m:None", ns):
            include = none.get("Include") or ""
            dc = none.find("m:DeploymentContent", ns)
            tp = none.find("m:TargetPath", ns)
            cond = none.get("Condition")
            items.append(
                {
                    "include": include,
                    "deployment": (dc.text or "").strip() if dc is not None else "",
                    "target": (tp.text or "").strip() if tp is not None else "",
                    "condition": cond,
                }
            )
        cls.items = items

    def _item_for_source(self, filename: str) -> dict:
        want = _norm(rf"..\LICENSES\{filename}")
        matches = [it for it in self.items if _norm(it["include"]) == want]
        self.assertEqual(
            len(matches),
            1,
            f"expected one vcxproj None item for {want}, got {matches!r}",
        )
        return matches[0]

    def test_notice_source_files_exist(self) -> None:
        for filename, _target in PACKAGE_NOTICES:
            with self.subTest(file=filename):
                path = LICENSES / filename
                self.assertTrue(path.is_file(), f"missing {path}")
                self.assertGreater(path.stat().st_size, 0, f"empty {path}")

    def test_vcxproj_deploys_notices_under_licenses(self) -> None:
        for filename, target in PACKAGE_NOTICES:
            with self.subTest(file=filename):
                item = self._item_for_source(filename)
                self.assertEqual(item["deployment"].lower(), "true")
                self.assertEqual(_norm(item["target"]), _norm(target))
                self.assertTrue(
                    item["condition"] in (None, ""),
                    f"{filename} must always ship (no Condition)",
                )

    def test_llama_notice_is_mit(self) -> None:
        for filename in ("llama.cpp-LICENSE",):
            with self.subTest(file=filename):
                text = (LICENSES / filename).read_text(encoding="utf-8")
                self.assertIn("MIT License", text)
                self.assertIn("Permission is hereby granted", text)

    def test_pithos_mit_attribution_covers_code_not_weights(self) -> None:
        text = (ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("Copyright (c) 2026 benmaster82", text)
        self.assertIn("39f9b6f", text)
        self.assertIn("Permission is hereby granted", text)
        self.assertIn("THE SOFTWARE IS PROVIDED \"AS IS\"", text)
        # What was adapted and what was deliberately not copied (r67 §2).
        self.assertIn("reasoning_content", text)
        self.assertIn("content_to_reasoning", text)
        self.assertIn("Garlic is GPL-3.0", text)
        self.assertIn("xbAI has **no license**", text)
        self.assertIn("Pithos model weights are NOT MIT", text)
        # P1/P2 really ported the D3D12 path and kernels under the MIT notice.
        self.assertIn("Ported from Pithos under this MIT notice (P1/P2)", text)
        self.assertIn("src/bridge/pithos/", text)


class VcxprojSourceInventoryTests(unittest.TestCase):
    """C7 placeholders must never turn a worktree without the new TUs red.

    MSBuild silently ignores a ClCompile whose file does not exist, but a
    future owner may land the file and forget the entry. The gate below
    checks both directions: literal paths either exist or are Exists()-gated,
    and the known Pithos placeholders stay Exists()-gated until their owner
    replaces them with plain Includes.
    """

    PROJECTS = ("uwp/xllama.vcxproj", "uwp/llama-common-uwp.vcxproj")
    PLACEHOLDERS = (r"..\src\bridge\api_auth.cpp", r"..\include\xllama\api_auth.h")
    LANDED = (
        r"..\src\bridge\prefix_snapshot.cpp",
        r"..\include\xllama\startup_progress.h",
        r"pithos-tv-view.cpp",
        r"pithos-tv-view.h",
    )

    @staticmethod
    def _items(project: str) -> list[dict]:
        tree = ET.parse(ROOT / project)
        ns = {"m": MSBUILD_NS}
        result = []
        for tag in ("ClCompile", "ClInclude"):
            for item in tree.getroot().findall(f".//m:{tag}", ns):
                result.append(
                    {
                        "tag": tag,
                        "include": item.get("Include") or "",
                        "condition": item.get("Condition") or "",
                    }
                )
        return result

    def test_every_literal_source_path_exists_or_is_exists_gated(self) -> None:
        for project in self.PROJECTS:
            with self.subTest(project=project):
                errors = []
                for item in self._items(project):
                    include = item["include"]
                    if not include or "*" in include or "$(" in include:
                        continue  # wildcards and generated paths are checked elsewhere
                    path = (ROOT / "uwp" / include.replace("\\", "/")).resolve()
                    if not path.is_file() and "Exists(" not in item["condition"]:
                        errors.append(f"{item['tag']} Include={include!r} has no file and no Exists()")
                self.assertEqual(errors, [], "\n".join(errors))

    def test_pithos_placeholders_are_exists_gated(self) -> None:
        items = [i for i in self._items(self.PROJECTS[0]) if i["include"] in self.PLACEHOLDERS]
        self.assertEqual(len(items), len(self.PLACEHOLDERS))
        for item in items:
            with self.subTest(include=item["include"]):
                self.assertIn("Exists(", item["condition"])

    def test_landed_pithos_tus_are_plain_includes(self) -> None:
        # C2/C3/C6 requested explicit entries: a Condition would silently
        # drop the TU if a later merge moved the file.
        items = [i for i in self._items(self.PROJECTS[0]) if i["include"] in self.LANDED]
        self.assertEqual(len(items), len(self.LANDED))
        for item in items:
            with self.subTest(include=item["include"]):
                self.assertEqual(item["condition"], "")
                source = (ROOT / "uwp" / item["include"].replace("\\", "/")).resolve()
                self.assertTrue(source.is_file())

    def test_llama_common_has_no_pithos_entries(self) -> None:
        for item in self._items(self.PROJECTS[1]):
            self.assertNotIn("pithos", item["include"].lower())
            self.assertNotIn("api_auth", item["include"].lower())
            self.assertNotIn("startup_progress", item["include"].lower())


if __name__ == "__main__":
    unittest.main()
