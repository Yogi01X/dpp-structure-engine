"""High-level pipeline: snapshot -> ingest -> compute features -> store."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from . import BOHRIUM_DIR, INPUT_SNAPSHOT_DIR, DEFAULT_ATLAS_DIR
from .chem.features import compute_features, features_to_dict
from .chem.sidechain import describe_side_chain, descriptors_to_dict
from .data.snapshot import snapshot
from .data.atlas_loader import load_structures
from .data.storage import EngineDB

DEFAULT_DB_PATH = BOHRIUM_DIR / "dpp_engine.db"


def ingest(
    atlas_dir: Path = DEFAULT_ATLAS_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    *,
    do_snapshot: bool = True,
) -> Dict:
    """Snapshot the read-only atlas, compute features for every structure, and
    store them in the engine SQLite database.  Returns a summary dict."""
    if do_snapshot:
        manifest = snapshot(atlas_dir, INPUT_SNAPSHOT_DIR)
    else:
        manifest = None

    structures_json = (INPUT_SNAPSHOT_DIR / "curation" / "structures.json")
    if not structures_json.exists():
        structures_json = atlas_dir / "curation" / "structures.json"
    structures = load_structures(structures_json)

    db = EngineDB(db_path)
    n_ok = 0
    n_fail = 0
    for s in structures:
        sid = s["structure_id"]
        doi = (s.get("provenance") or {}).get("doi")
        feats = compute_features(
            s["smiles"],
            structure_id=sid,
            material_id=s.get("material_id"),
            canonical_name=s.get("canonical_name"),
            doi=doi,
        )
        if feats is None:
            n_fail += 1
            continue

        # side-chain descriptors for every N-substituent
        sc_descriptors: List[Dict] = []
        for a, b in feats.n_side_chains:
            for sc in (a, b):
                if sc:
                    d = describe_side_chain(sc)
                    sc_descriptors.append(
                        {"side_chain": sc, "descriptors": descriptors_to_dict(d)}
                    )
        for osc in feats.other_side_chains:
            d = describe_side_chain(osc)
            sc_descriptors.append(
                {"side_chain": osc, "kind": "other", "descriptors": descriptors_to_dict(d)}
            )

        provenance = s.get("provenance")
        db.upsert_structure(
            structure_id=sid,
            material_id=s.get("material_id"),
            canonical_name=s.get("canonical_name"),
            doi=doi,
            smiles=s["smiles"],
            canonical=feats.canonical,
            backbone=feats.backbone,
            n_dpp_cores=feats.n_dpp_cores,
            architecture=feats.architecture,
            repeat_symmetry=feats.repeat_symmetry,
            n_connection_points=feats.n_connection_points,
            features_json=features_to_dict(feats),
            side_chain_descriptors_json=sc_descriptors,
            provenance_json=provenance,
        )
        n_ok += 1

    db.close()
    return {
        "structures_ingested": n_ok,
        "structures_failed": n_fail,
        "db_path": str(db_path),
        "snapshot_manifest": (
            str(INPUT_SNAPSHOT_DIR / "manifest.json") if manifest else None
        ),
    }


def load_feature_records(db_path: Path = DEFAULT_DB_PATH) -> List[Dict]:
    with EngineDB(db_path) as db:
        return db.all_records()


def reconstruct_features(record: Dict) -> Optional["StructureFeatures"]:
    """Reconstruct a searchable :class:`StructureFeatures` from a stored record
    (``mol`` is left as None; MCS is recomputed on demand from SMILES)."""
    import json as _json

    from .chem.features import StructureFeatures

    f = record.get("features_json")
    if isinstance(f, str):
        f = _json.loads(f)
    if not f:
        return None
    return StructureFeatures(
        smiles=record["smiles"],
        canonical=record["canonical"],
        backbone=record["backbone"],
        n_dpp_cores=record["n_dpp_cores"],
        flanking=tuple(f.get("flanking") or []),
        n_side_chains=[tuple(x) for x in (f.get("n_side_chains") or [])],
        other_side_chains=list(f.get("other_side_chains") or []),
        n_connection_points=record["n_connection_points"],
        architecture=record["architecture"],
        repeat_symmetry=record["repeat_symmetry"],
        morgan_bits=f.get("morgan_bits", ""),
        backbone_morgan_bits=f.get("backbone_morgan_bits", ""),
        errors=list(f.get("errors") or []),
        structure_id=record["structure_id"],
        material_id=record["material_id"],
        canonical_name=record["canonical_name"],
        doi=record["doi"],
    )


def load_database_features(db_path: Path = DEFAULT_DB_PATH) -> List["StructureFeatures"]:
    records = load_feature_records(db_path)
    return [f for f in (reconstruct_features(r) for r in records) if f is not None]
