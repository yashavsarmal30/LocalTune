# SPDX-License-Identifier: Apache-2.0
"""Audit a local source deliverable without following links or printing contents.

Run on a quiescent tree before packaging. This conservative source-tree policy is
not a credential detector or a substitute for reviewing licenses and artifacts.
Generated root directories are omitted; their distributable outputs need their
own artifact review. Approved binary assets require an explicit future policy.
"""

import argparse
import json
import os
from pathlib import Path
import re
import stat


GENERATED_ROOTS = frozenset({".git", ".private", "build", "out"})
PRIVATE_DIRECTORIES = frozenset({"models", "datasets", "checkpoints", "adapters", "runs", "traces"})
EXCLUDED_DIRECTORIES = frozenset({"android-visualizer", "federated", "pytorch_alignment"})
APPROVED_BINARY_ASSETS = frozenset({
    "desktop/src-tauri/icons/icon.ico",
    "desktop/src-tauri/icons/icon.png",
    "desktop/src-tauri/icons/32x32.png",
    "desktop/src-tauri/icons/128x128.png",
})
MAX_APPROVED_ASSET_BYTES = 256 * 1024
FORBIDDEN_SUFFIXES = frozenset({
    ".a", ".aar", ".apk", ".arrow", ".bin", ".class", ".db", ".dll", ".dylib",
    ".exe", ".gguf", ".jar", ".jks", ".keystore", ".lib", ".npy", ".npz", ".o",
    ".obj", ".onnx", ".parquet", ".pem", ".pickle", ".pkl", ".pt", ".pth",
    ".pyc", ".q8", ".safetensors", ".so", ".sqlite", ".sqlite3", ".zip",
})
PRIVATE_PATH = re.compile(
    r"(?:[A-Za-z]:|/mnt/[A-Za-z])[/\\]+(?:Users|Documents and Settings)[/\\]+[^\s/\\]+"
    r"|/(?:home|Users)/[^\s/]+/|\x2froot\x2f[^\s/]+",
    re.IGNORECASE,
)


def is_link(metadata):
    """Treat every Windows reparse point as unsafe, not only symbolic links."""
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def audit(root, max_file_bytes=8 * 1024 * 1024):
    """Return only relative paths/reasons; never include matched private text."""
    root = Path(os.path.abspath(root))
    report = {"scanned_files": 0, "issues": []}

    def issue(path, reason):
        report["issues"].append({"path": path, "reason": reason})

    # Inspect ancestors before scandir, so an aliased parent cannot escape scope.
    try:
        for component in (*reversed(root.parents), root):
            metadata = component.lstat()
            if is_link(metadata):
                issue(".", "link-or-reparse-point")
                return report
        if not stat.S_ISDIR(metadata.st_mode):
            issue(".", "invalid-root")
            return report
    except OSError:
        issue(".", "invalid-root")
        return report

    def walk(directory):
        try:
            with os.scandir(directory) as entries:
                ordered = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            issue(directory.relative_to(root).as_posix(), "unreadable-directory")
            return
        for entry in ordered:
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError:
                issue(relative, "unreadable-entry")
                continue
            if is_link(metadata):
                issue(relative, "link-or-reparse-point")
                continue
            if stat.S_ISDIR(metadata.st_mode):
                if directory == root and entry.name in GENERATED_ROOTS:
                    continue
                if entry.name.casefold() in PRIVATE_DIRECTORIES:
                    issue(relative, "private-data-directory")
                    continue
                if entry.name.casefold() in EXCLUDED_DIRECTORIES:
                    issue(relative, "excluded-demo-or-federation")
                    continue
                walk(path)
                continue
            if not stat.S_ISREG(metadata.st_mode):
                issue(relative, "non-regular-file")
                continue
            report["scanned_files"] += 1
            if path.suffix.casefold() in FORBIDDEN_SUFFIXES:
                issue(relative, "forbidden-artifact")
                continue
            if metadata.st_size > max_file_bytes:
                issue(relative, "oversized-file")
                continue
            if relative in APPROVED_BINARY_ASSETS:
                if metadata.st_size > MAX_APPROVED_ASSET_BYTES:
                    issue(relative, "oversized-approved-asset")
                continue
            try:
                with path.open("rb") as source:
                    content = source.read(max_file_bytes + 1)
            except OSError:
                issue(relative, "unreadable-file")
                continue
            if len(content) > max_file_bytes:
                issue(relative, "oversized-file")
                continue
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                issue(relative, "binary-content")
                continue
            if any(ord(char) < 32 and char not in "\t\r\n\f" for char in text):
                issue(relative, "binary-content")
                continue
            if PRIVATE_PATH.search(text):
                issue(relative, "private-absolute-path")

    walk(root)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parents[1])
    parser.add_argument("--max-file-bytes", type=int, default=8 * 1024 * 1024)
    args = parser.parse_args()
    if args.max_file_bytes < 1:
        parser.error("--max-file-bytes must be positive")
    report = audit(args.root, args.max_file_bytes)
    print(json.dumps(report, indent=2))
    return int(bool(report["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
