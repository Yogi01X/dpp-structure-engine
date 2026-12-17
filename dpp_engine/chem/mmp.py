"""Matched molecular pair (MMP) discovery.

Two kinds of real, structure-based pairs are produced:

* ``side_chain_change`` -- same N-stripped backbone, different side chains
  (alkyl length, branching, alkyl->EG, symmetric->asymmetric, ...).
* ``comonomer_change`` -- same DPP-core count and flanking units, different
  backbone (comonomer/linker).

Only pairs from the source database are reported; no synthetic interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .features import StructureFeatures


@dataclass
class MatchedPair:
    structure_a: StructureFeatures
    structure_b: StructureFeatures
    scaffold: str
    pair_type: str
    frag_a: List[str] = field(default_factory=list)
    frag_b: List[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        a = self.structure_a.structure_id or self.structure_a.canonical
        b = self.structure_b.structure_id or self.structure_b.canonical
        return f"{a}~~{b}"


def _pairs_in_group(
    members: List[StructureFeatures], scaffold: str, pair_type: str,
    frag_fn=None,
) -> List[MatchedPair]:
    out: List[MatchedPair] = []
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            a, b = members[i], members[j]
            out.append(
                MatchedPair(
                    structure_a=a,
                    structure_b=b,
                    scaffold=scaffold,
                    pair_type=pair_type,
                    frag_a=frag_fn(a) if frag_fn else [],
                    frag_b=frag_fn(b) if frag_fn else [],
                )
            )
    return out


def find_matched_pairs(database: Sequence[StructureFeatures]) -> List[MatchedPair]:
    """Return all MMPs in *database* (side-chain-change and comonomer-change)."""
    # --- side-chain change: group by N-stripped backbone --------------------
    by_backbone: Dict[str, List[StructureFeatures]] = {}
    for f in database:
        if f.backbone:
            by_backbone.setdefault(f.backbone, []).append(f)

    pairs: List[MatchedPair] = []
    for backbone, members in by_backbone.items():
        if len(members) >= 2:
            pairs.extend(
                _pairs_in_group(
                    members,
                    backbone,
                    "side_chain_change",
                    frag_fn=lambda f: sorted(f.all_side_chains),
                )
            )

    # --- comonomer change: same core count + flanking, different backbone ---
    by_core: Dict[tuple, List[StructureFeatures]] = {}
    for f in database:
        if f.n_dpp_cores > 0:
            key = (f.n_dpp_cores, f.flanking)
            by_core.setdefault(key, []).append(f)

    for key, members in by_core.items():
        if len(members) < 2:
            continue
        # only pair members whose backbone actually differs
        uniq_backbones = {m.backbone for m in members if m.backbone}
        if len(uniq_backbones) < 2:
            continue
        pairs.extend(
            _pairs_in_group(
                members,
                scaffold="DPP-core+flanking:" + "|".join(key[1]),
                pair_type="comonomer_change",
                frag_fn=lambda f: sorted(f.flanking),
            )
        )
    return pairs
