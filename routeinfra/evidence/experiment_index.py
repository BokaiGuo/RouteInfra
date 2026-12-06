# SPDX-License-Identifier: Apache-2.0
"""Generate an evidence index from explicitly scoped, content-addressed manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def validate_manifest(root: Path, data: dict) -> dict:
    if (not isinstance(data, dict) or data.get("version") != 1
            or data.get("scope") not in {"measured", "reanalysis", "simulated"}
            or any(not isinstance(data.get(k), str) or not data[k].strip()
                   for k in ("experiment", "runtime", "model", "device", "workload"))
            or not re.fullmatch(r"[0-9a-f]{40}", str(data.get("commit", "")))):
        raise ValueError("invalid experiment metadata")
    root = root.resolve(strict=True)
    files = data.get("files")
    if not isinstance(files, dict) or not {"config", "raw"} <= set(files):
        raise ValueError("config and raw artifacts are required")
    paths = set()
    for item in files.values():
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError("invalid artifact descriptor")
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("artifact path must be under evidence root")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or path in paths:
            raise ValueError("artifact must be a distinct file under evidence root")
        paths.add(path)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != item.get("sha256"):
            raise ValueError(f"artifact digest mismatch: {relative}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        rows = [validate_manifest(args.root, json.loads(p.read_text())) for p in args.manifests]
        if len({r["experiment"] for r in rows}) != len(rows):
            raise ValueError("duplicate experiment ID")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(sorted(rows, key=lambda r: r["experiment"]), indent=2))


if __name__ == "__main__":
    main()
