# SPDX-License-Identifier: Apache-2.0
"""Release-tree policy checks against real synthetic filesystem entries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT / "tools" / "check_tree.py"


class CheckTreeTests(unittest.TestCase):
    def setUp(self):
        private = PROJECT / ".private" / "tooling-tests"
        private.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="tree-", dir=private)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "deliverable"
        self.root.mkdir()

    def put(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        return path

    def check(self, *extra, root=None):
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--root", str(root or self.root), *extra],
            capture_output=True, text=True, check=False,
        )
        self.assertIn(result.returncode, (0, 1), result.stderr)
        try:
            report = json.loads(result.stdout)
        except ValueError:
            self.fail("Checker must return a JSON report, not an import/launch failure")
        return result.returncode, report

    def link_directory(self, link, destination):
        try:
            link.symlink_to(destination, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            # Junction creation needs no elevated Windows symlink privilege.
            quote = lambda value: "'" + str(value).replace("'", "''") + "'"
            command = (
                "New-Item -ItemType Junction -Path " + quote(link)
                + " -Target " + quote(destination) + " | Out-Null"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, "Cannot create synthetic junction fixture")
        if os.name == "nt":
            self.addCleanup(lambda: os.rmdir(link) if (link.is_symlink() or link.exists()) else None)
        else:
            self.addCleanup(lambda: os.unlink(link) if (link.is_symlink() or link.exists()) else None)

    def test_clean_text_and_required_attribution_pass(self):
        self.put("native/core.cpp", "// SPDX-License-Identifier: Apache-2.0\nint value = 1;\n")
        self.put("NOTICE", "LocalTune contributors\nhttps://example.invalid/localtune\n")
        code, report = self.check()
        self.assertEqual(code, 0)
        self.assertEqual(report["scanned_files"], 2)
        self.assertEqual(report["issues"], [])

    def test_missing_root_is_rejected(self):
        code, report = self.check(root=self.base / "missing")
        self.assertEqual(code, 1)
        self.assertEqual(report["issues"][0]["reason"], "invalid-root")

    def test_weight_and_dataset_extensions_are_rejected(self):
        self.put("fixtures/base.safetensors", "synthetic")
        self.put("data/private.parquet", "synthetic")
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual({row["path"] for row in report["issues"]},
                         {"fixtures/base.safetensors", "data/private.parquet"})

    def test_private_data_directories_are_rejected_without_reading(self):
        self.put("models/README.md", "not an approved asset directory")
        self.put("datasets/samples.txt", "synthetic")
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(report["scanned_files"], 0)
        self.assertEqual({row["reason"] for row in report["issues"]}, {"private-data-directory"})

    def test_binary_suffix_and_disguised_binary_are_rejected(self):
        self.put("native/prebuilt.DLL", "synthetic")
        self.put("native/disguised.txt", b"\x7fELF\x00synthetic")
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual({row["path"] for row in report["issues"]},
                         {"native/prebuilt.DLL", "native/disguised.txt"})

    def test_oversized_file_is_rejected_at_boundary(self):
        self.put("below.txt", "a" * 15)
        self.put("exact.txt", "a" * 16)
        self.put("above.txt", "a" * 17)
        code, report = self.check("--max-file-bytes", "16")
        self.assertEqual(code, 1)
        self.assertEqual(report["issues"], [{"path": "above.txt", "reason": "oversized-file"}])

    def test_private_absolute_paths_rejected_without_echoing_contents(self):
        windows = "C:" + "\\" + "Users" + "\\" + "synthetic-person" + "\\" + "secret.txt"
        unix = "/" + "home" + "/" + "synthetic-person" + "/" + "secret.txt"
        self.put("docs/run.md", windows + "\n" + unix)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(report["issues"], [{"path": "docs/run.md", "reason": "private-absolute-path"}])
        self.assertNotIn("synthetic-person", json.dumps(report))

    def test_generated_roots_are_skipped(self):
        for name in (".git", ".private", "build", "out"):
            self.put(name + "/synthetic.bin", b"\x00generated")
        self.put("README.md", "clean")
        code, report = self.check()
        self.assertEqual(code, 0)
        self.assertEqual(report["scanned_files"], 1)

    def test_generated_name_nested_in_source_does_not_hide_binary(self):
        self.put("native/build/prebuilt.dll", "synthetic")
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(report["issues"][0]["path"], "native/build/prebuilt.dll")

    def test_external_directory_link_is_rejected_without_traversal(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "do-not-read.bin").write_bytes(b"\x00synthetic")
        self.link_directory(self.root / "linked", outside)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(report["scanned_files"], 0)
        self.assertEqual(report["issues"], [{"path": "linked", "reason": "link-or-reparse-point"}])

    def test_ignored_root_link_is_still_rejected(self):
        outside = self.base / "outside"
        outside.mkdir()
        self.link_directory(self.root / ".private", outside)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(report["issues"], [{"path": ".private", "reason": "link-or-reparse-point"}])

    def test_linked_root_is_rejected(self):
        alias = self.base / "alias"
        self.link_directory(alias, self.root)
        code, report = self.check(root=alias)
        self.assertEqual(code, 1)
        self.assertEqual(report["scanned_files"], 0)
        self.assertEqual(report["issues"][0]["reason"], "link-or-reparse-point")

    def test_legacy_demo_assets_are_rejected(self):
        self.put("android-visualizer/app/README.md", "old demo")
        self.put("scripts/federated/orchestrate.py", "# old network orchestration")
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual({row["reason"] for row in report["issues"]}, {"excluded-demo-or-federation"})

    def test_approved_tauri_icons_pass_but_unapproved_png_rejected(self):
        self.put("desktop/src-tauri/icons/32x32.png", b"\x89PNG\r\n\x1a\n\x00icon")
        code, report = self.check()
        self.assertEqual(code, 0)
        self.assertEqual(report["issues"], [])
        self.put("desktop/src-tauri/icons/extra.png", b"\x89PNG\r\n\x1a\n\x00extra")
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(report["issues"], [{"path": "desktop/src-tauri/icons/extra.png", "reason": "binary-content"}])


if __name__ == "__main__":
    unittest.main()
