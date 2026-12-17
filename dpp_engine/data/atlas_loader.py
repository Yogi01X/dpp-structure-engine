"""Read-only ingestion of the source DPP Atlas.

Two inputs are read:

* ``curation/structures.json`` -- 100 structure instances with full Layer A-D
  provenance (SMILES, decomposition, crops, redrawn SVGs, DOI/page/bbox).
* ``data/atlas.sqlite`` -- the normalised database (materials, samples,
  measurements, structure_instances, material aliases).

Nothing is written back to the atlas.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional


@dataclass
class MaterialRecord:
    material_id: str
    canonical_name: str
    material_class: str
    review_status: str


class AtlasDB:
    """Thin read-only wrapper over ``data/atlas.sqlite``."""

    def __init__(self, sqlite_path: Path):
        self.conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row

    def _rows(self, sql: str, params=()) -> List[Dict]:
        cur = self.conn.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]

    def materials(self) -> List[Dict]:
        return self._rows("SELECT * FROM materials")

    def structure_instances(self) -> List[Dict]:
        return self._rows("SELECT * FROM structure_instances")

    def samples(self) -> List[Dict]:
        return self._rows("SELECT * FROM samples")

    def measurements(self) -> List[Dict]:
        return self._rows("SELECT * FROM measurements")

    def material_aliases(self) -> List[Dict]:
        return self._rows("SELECT * FROM material_alias")

    def measurements_for_material(self, material_id: str) -> List[Dict]:
        return self._rows(
            "SELECT * FROM measurements WHERE material_id = ?", (material_id,)
        )

    def samples_for_material(self, material_id: str) -> List[Dict]:
        return self._rows(
            "SELECT * FROM samples WHERE material_id = ?", (material_id,)
        )

    def measurements_property_table(self, material_id: str) -> Dict[str, List[Dict]]:
        """Group a material's measurements by property_id (for property panels)."""
        out: Dict[str, List[Dict]] = {}
        for m in self.measurements_for_material(material_id):
            out.setdefault(m["property_id"], []).append(m)
        return out

    def paper_for_doi(self, doi: str) -> Optional[Dict]:
        rows = self._rows(
            "SELECT * FROM papers WHERE doi = ? ORDER BY year DESC LIMIT 1", (doi,)
        )
        return rows[0] if rows else None

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_structures(structures_json: Path) -> List[Dict]:
    """Load the structure instances from ``curation/structures.json``."""
    data = json.loads(structures_json.read_text(encoding="utf-8"))
    return data.get("structures", [])


def load_atlas(structures_json: Path, sqlite_path: Path):
    """Convenience: return (structures, AtlasDB)."""
    return load_structures(structures_json), AtlasDB(sqlite_path)
