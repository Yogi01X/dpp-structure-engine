"""The engine's own portable SQLite store.

Holds the computed features and decomposition for every ingested structure so
that similarity search, matched-pair analysis and the workbench run against a
snapshot independent of the live atlas.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS engine_structures (
    structure_id TEXT PRIMARY KEY,
    material_id TEXT,
    canonical_name TEXT,
    doi TEXT,
    smiles TEXT,
    canonical TEXT,
    backbone TEXT,
    n_dpp_cores INTEGER,
    architecture TEXT,
    repeat_symmetry TEXT,
    n_connection_points INTEGER,
    features_json TEXT,
    side_chain_descriptors_json TEXT,
    provenance_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_engine_structures_canonical ON engine_structures(canonical);
CREATE INDEX IF NOT EXISTS idx_engine_structures_backbone ON engine_structures(backbone);
CREATE INDEX IF NOT EXISTS idx_engine_structures_material ON engine_structures(material_id);
CREATE TABLE IF NOT EXISTS reviews (
    structure_id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    note TEXT,
    corrected_smiles TEXT,
    updated_at TEXT
);
"""


class EngineDB:
    """SQLite-backed store for computed structure features."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def upsert_structure(
        self,
        structure_id: str,
        material_id: Optional[str],
        canonical_name: Optional[str],
        doi: Optional[str],
        smiles: str,
        canonical: str,
        backbone: Optional[str],
        n_dpp_cores: int,
        architecture: str,
        repeat_symmetry: str,
        n_connection_points: int,
        features_json: Dict,
        side_chain_descriptors_json: List,
        provenance_json: Optional[Dict],
    ):
        self.conn.execute(
            """
            INSERT OR REPLACE INTO engine_structures (
                structure_id, material_id, canonical_name, doi, smiles,
                canonical, backbone, n_dpp_cores, architecture, repeat_symmetry,
                n_connection_points, features_json, side_chain_descriptors_json,
                provenance_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                structure_id, material_id, canonical_name, doi, smiles,
                canonical, backbone, n_dpp_cores, architecture, repeat_symmetry,
                n_connection_points,
                json.dumps(features_json, ensure_ascii=False),
                json.dumps(side_chain_descriptors_json, ensure_ascii=False),
                json.dumps(provenance_json, ensure_ascii=False) if provenance_json else None,
            ),
        )
        self.conn.commit()

    def all_records(self) -> List[Dict]:
        cur = self.conn.execute("SELECT * FROM engine_structures ORDER BY structure_id")
        return [dict(r) for r in cur.fetchall()]

    def record(self, structure_id: str) -> Optional[Dict]:
        cur = self.conn.execute(
            "SELECT * FROM engine_structures WHERE structure_id = ?", (structure_id,)
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def record_by_canonical(self, canonical: str) -> Optional[Dict]:
        cur = self.conn.execute(
            "SELECT * FROM engine_structures WHERE canonical = ? LIMIT 1", (canonical,)
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM engine_structures").fetchone()[0]

    def upsert_review(self, structure_id: str, action: str, note: str = "", corrected_smiles: str = ""):
        import datetime

        self.conn.execute(
            """
            INSERT OR REPLACE INTO reviews (structure_id, action, note, corrected_smiles, updated_at)
            VALUES (?,?,?,?,?)
            """,
            (structure_id, action, note, corrected_smiles,
             datetime.datetime.now(datetime.timezone.utc).isoformat()),
        )
        self.conn.commit()

    def reviews(self) -> List[Dict]:
        cur = self.conn.execute("SELECT * FROM reviews ORDER BY updated_at DESC")
        return [dict(r) for r in cur.fetchall()]

    def review(self, structure_id: str) -> Optional[Dict]:
        cur = self.conn.execute(
            "SELECT * FROM reviews WHERE structure_id = ?", (structure_id,)
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
