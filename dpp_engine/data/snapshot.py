"""Read-only input snapshot and checksum manifest.

Creates a byte-for-byte copy of the source DPP Atlas files that the engine
consumes, plus a SHA-256 manifest, so that the engine's results are
reproducible even while the upstream atlas is updated in parallel.

The source atlas is treated as READ-ONLY: only copy operations are performed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from .. import INPUT_SNAPSHOT_DIR

# Relative source paths to snapshot (relative to the atlas root).
SNAPSHOT_FILES = [
    "curation/structures.json",
    "data/atlas.sqlite",
    "data/measurements.csv",
    "data/material_aliases.json",
]

# Whole directories to snapshot (evidence crops and redrawn structures).
SNAPSHOT_DIRS = [
    "evidence/crops",
    "evidence/redrawn",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(atlas_dir: Path, out_dir: Path = INPUT_SNAPSHOT_DIR) -> Dict:
    """Copy the read-only inputs into *out_dir* and return the manifest dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_atlas_dir": str(atlas_dir),
        "files": [],
        "summary": {},
    }
    files: List[Dict] = []

    for rel in SNAPSHOT_FILES:
        src = atlas_dir / rel
        if not src.exists():
            files.append({"path": rel, "status": "missing"})
            continue
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        files.append(
            {
                "path": rel,
                "status": "copied",
                "size_bytes": dst.stat().st_size,
                "sha256": _sha256(dst),
            }
        )

    for d in SNAPSHOT_DIRS:
        src_dir = atlas_dir / d
        if not src_dir.exists():
            files.append({"path": d, "status": "missing_dir"})
            continue
        n = 0
        for f in sorted(src_dir.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(atlas_dir).as_posix()
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            files.append(
                {
                    "path": rel,
                    "status": "copied",
                    "size_bytes": dst.stat().st_size,
                    "sha256": _sha256(dst),
                }
            )
            n += 1
        # (the per-file entries above carry the count; nothing else needed)

    manifest["files"] = files
    n_copied = sum(1 for f in files if f.get("status") == "copied")
    n_missing = sum(1 for f in files if f.get("status", "").startswith("missing"))
    manifest["summary"] = {"copied": n_copied, "missing": n_missing, "total_entries": len(files)}

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
