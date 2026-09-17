"""Verify the extracted code package against the archive-root file manifest.

Run from the extracted archive with: python package/verify_manifest.py
The manifest deliberately covers package members only; the ZIP and manifest
hashes are recorded separately in the release notes to avoid self-reference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> int:
    package = Path(__file__).resolve().parent
    root = package.parent
    manifest_path = root / "evidence" / "FILE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    expected = {entry["path"]: entry for entry in manifest["files"]}
    actual = {str(path.relative_to(package)): path for path in package.rglob("*") if path.is_file()}
    for rel, entry in expected.items():
        path = package / rel
        if not path.is_file():
            failures.append(f"missing:{rel}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            failures.append(f"mismatch:{rel}")
    for rel in sorted(set(actual) - set(expected)):
        failures.append(f"unexpected:{rel}")
    if failures:
        print("MANIFEST_FAIL")
        print("\n".join(failures))
        return 1
    print(f"MANIFEST_PASS files={len(expected)} bytes={manifest['total_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
