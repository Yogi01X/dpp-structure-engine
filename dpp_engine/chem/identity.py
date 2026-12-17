"""Structure identity rules.

Identity is classified into explicit, reproducible levels.  Each level is a
statement about what is *shared*, never a scalar distance:

* ``exact_repeat_unit`` -- identical canonical repeat-unit graph (includes
  side chains; invariant to numbering, direction, aromatic/Kekule form).
* ``same_backbone_modified_side_chain`` -- identical N-stripped backbone,
  differing side chains.
* ``same_dpp_core_different_comonomer`` -- same DPP-core count and flanking
  units, different backbone (comonomer/linker change).
* ``related_dpp_family`` -- both contain a DPP core but differ in flanking
  or core count.
* ``unresolved`` -- no DPP core, or not classifiable by the above rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .features import StructureFeatures


@dataclass
class IdentityResult:
    level: str
    match: bool
    reasons: List[str] = field(default_factory=list)


def _side_chain_change_summary(q: StructureFeatures, t: StructureFeatures) -> List[str]:
    """Human-readable summary of how the N-side chains differ (for same
    backbone)."""
    q_sc = sorted(q.all_side_chains)
    t_sc = sorted(t.all_side_chains)
    if q_sc == t_sc:
        return ["N-side chains identical"]
    out = []
    if len(q_sc) != len(t_sc):
        out.append(f"N-side-chain count differs ({len(q_sc)} vs {len(t_sc)})")
    for a in set(q_sc) - set(t_sc):
        out.append(f"side chain present in query only: {a}")
    for b in set(t_sc) - set(q_sc):
        out.append(f"side chain present in target only: {b}")
    return out


def classify_identity(q: StructureFeatures, t: StructureFeatures) -> IdentityResult:
    """Classify the identity relationship between two structures."""
    if q.canonical and q.canonical == t.canonical:
        return IdentityResult(
            level="exact_repeat_unit",
            match=True,
            reasons=["identical canonical repeat-unit graph"],
        )

    if q.backbone and t.backbone and q.backbone == t.backbone:
        return IdentityResult(
            level="same_backbone_modified_side_chain",
            match=True,
            reasons=["identical N-stripped backbone"]
            + _side_chain_change_summary(q, t),
        )

    if (
        q.n_dpp_cores > 0
        and t.n_dpp_cores > 0
        and q.n_dpp_cores == t.n_dpp_cores
        and q.flanking == t.flanking
    ):
        return IdentityResult(
            level="same_dpp_core_different_comonomer",
            match=False,
            reasons=[
                f"same DPP-core count ({q.n_dpp_cores}) and flanking units, "
                "different backbone (comonomer/linker)"
            ],
        )

    if q.n_dpp_cores > 0 and t.n_dpp_cores > 0:
        return IdentityResult(
            level="related_dpp_family",
            match=False,
            reasons=[
                "both contain a DPP core but differ in flanking units or core count"
            ],
        )

    return IdentityResult(
        level="unresolved",
        match=False,
        reasons=["no DPP core in one or both structures, or not classifiable"],
    )


# A human-readable ordering from "same" to "unrelated".
LEVEL_ORDER = [
    "exact_repeat_unit",
    "same_backbone_modified_side_chain",
    "same_dpp_core_different_comonomer",
    "related_dpp_family",
    "unresolved",
]
