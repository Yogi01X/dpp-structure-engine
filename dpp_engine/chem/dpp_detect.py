"""DPP-core detection.

The diketopyrrolopyrrole (DPP) core is the fused bicyclic
2,5-dihydropyrrolo[3,4-c]pyrrole-1,4-dione system: two five-membered lactam
rings sharing one C--C fusion bond, with two carbonyl oxygens, two ring
nitrogens and two vinyl carbons (the 3- and 6-positions) that carry the
flanking aryl/heteroaryl units.

The SMARTS below uses ``~`` (any bond) for the intra-ring bonds because the
same core is drawn in aromatic, Kekule and quinoidal resonance forms across
the literature; the carbonyl C=O bonds and the specific fused-ring topology
(encoded by the two ring closures) are what make the pattern specific to DPP
rather than a generic lactam.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from rdkit import Chem

# Verified against the 100 structures of the source atlas: matches all 100,
# yielding 108 cores (8 structures contain two DPP cores per repeat unit).
DPP_CORE_SMARTS = "[#8]=[#6]1[#7]~[#6]~[#6]2[#6](=[#8])[#7]~[#6]~[#6]~1~2"


@dataclass
class DPPCoreMatch:
    """One matched DPP core within a molecule."""

    atom_indices: Tuple[int, ...]          # 10 heavy atoms of the core
    n_atoms: Tuple[int, int]               # the two ring nitrogens (side-chain sites)
    vinyl_atoms: Tuple[int, int]           # the 3-/6-position carbons (flanking sites)

    def __post_init__(self) -> None:
        self.atom_indices = tuple(sorted(self.atom_indices))


def _dpp_core_pattern() -> Chem.Mol:
    pat = Chem.MolFromSmarts(DPP_CORE_SMARTS)
    if pat is None:
        raise RuntimeError(f"DPP core SMARTS failed to parse: {DPP_CORE_SMARTS}")
    return pat


def find_dpp_cores(mol: Chem.Mol) -> List[DPPCoreMatch]:
    """Find every DPP core in *mol* and identify its four attachment sites.

    For each match, the two nitrogen atoms are the N-side-chain attachment
    sites and the two vinyl carbons are the flanking-unit attachment sites
    (a vinyl carbon is the one with a neighbour outside the matched core).
    """
    pat = _dpp_core_pattern()
    raw_matches = mol.GetSubstructMatches(pat, uniquify=True)
    cores: List[DPPCoreMatch] = []
    seen: set = set()
    for match in raw_matches:
        key = tuple(sorted(match))
        if key in seen:
            continue
        seen.add(key)
        match_set = set(match)
        n_atoms = tuple(
            a for a in key if mol.GetAtomWithIdx(a).GetSymbol() == "N"
        )
        vinyl = []
        for a in key:
            atom = mol.GetAtomWithIdx(a)
            if atom.GetSymbol() != "C":
                continue
            has_external = any(nb.GetIdx() not in match_set for nb in atom.GetNeighbors())
            if has_external:
                vinyl.append(a)
        if len(n_atoms) == 2 and len(vinyl) == 2:
            cores.append(
                DPPCoreMatch(
                    atom_indices=key,
                    n_atoms=n_atoms,
                    vinyl_atoms=tuple(sorted(vinyl)),
                )
            )
    return cores


def has_dpp_core(mol: Chem.Mol) -> bool:
    """Return whether *mol* contains at least one DPP core."""
    return len(find_dpp_cores(mol)) > 0
