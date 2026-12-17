"""Matched-material-pair analysis linked to measured properties.

Finds real structure-based matched pairs (same backbone, different side
chains; or same DPP core + flanking, different comonomer) and joins each
member to its measured properties in the atlas so that genuine experimental
comparisons can be inspected.  No correlation is asserted across different
experimental conditions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .chem.mmp import find_matched_pairs
from .pipeline import load_database_features, DEFAULT_DB_PATH
from .data.atlas_loader import AtlasDB

# Properties of primary interest for thermoelectric structure-property work.
INTEREST_PROPS = [
    "electrical_conductivity",
    "seebeck_coefficient",
    "power_factor",
    "homo",
    "lumo",
    "optical_gap",
    "hole_mobility",
    "electron_mobility",
    "mn",
    "lamellar_distance",
    "pi_pi_distance",
]


def _property_values(measurements: List[Dict], prop: str) -> List[float]:
    return [
        m["value_numeric"]
        for m in measurements
        if m["property_id"] == prop and m.get("value_numeric") is not None
    ]


def _material_property_map(atlas: AtlasDB, material_id: str) -> Dict[str, List[float]]:
    ms = atlas.measurements_for_material(material_id)
    out: Dict[str, List[float]] = {}
    for prop in INTEREST_PROPS:
        vals = _property_values(ms, prop)
        if vals:
            out[prop] = vals
    return out


def run_mmp_analysis(
    db_path: Path = DEFAULT_DB_PATH,
    atlas_sqlite: Optional[Path] = None,
) -> Dict:
    """Return matched pairs with property data, grouped by pair type."""
    feats = load_database_features(db_path)
    pairs = find_matched_pairs(feats)

    # resolve material_id -> structure mapping and atlas db
    atlas = None
    if atlas_sqlite and Path(atlas_sqlite).exists():
        atlas = AtlasDB(Path(atlas_sqlite))
    try:
        groups: Dict[str, List[Dict]] = {"side_chain_change": [], "comonomer_change": []}
        for p in pairs:
            a = p.structure_a
            b = p.structure_b
            entry = {
                "pair_type": p.pair_type,
                "scaffold": p.scaffold,
                "A": a.canonical_name or a.structure_id,
                "B": b.canonical_name or b.structure_id,
                "A_side_chains": sorted(a.all_side_chains),
                "B_side_chains": sorted(b.all_side_chains),
            }
            if atlas is not None and a.material_id and b.material_id:
                entry["A_properties"] = _material_property_map(atlas, a.material_id)
                entry["B_properties"] = _material_property_map(atlas, b.material_id)
            groups[p.pair_type].append(entry)

        # de-duplicate (A,B) unordered pairs
        for k in groups:
            seen = set()
            uniq = []
            for e in groups[k]:
                key = tuple(sorted([e["A"], e["B"]]))
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(e)
            groups[k] = uniq
        return {
            "n_pairs": {"side_chain_change": len(groups["side_chain_change"]),
                        "comonomer_change": len(groups["comonomer_change"])},
            "groups": groups,
        }
    finally:
        if atlas is not None:
            atlas.close()
