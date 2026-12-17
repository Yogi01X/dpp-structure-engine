"""Layer B -- repeat-unit molecular-graph handling.

A DPP polymer is represented as a *repeat unit*: a molecular graph in which
dangling ``*`` (atomic number 0) atoms mark the connection points to the next
repeat unit.  A linear polymer repeat unit has exactly two connection points;
a discrete molecule (e.g. a quinoidal model compound) has zero.

This module deliberately keeps connection points explicit instead of deleting
them, because the connection topology is part of the polymer identity.  The
canonical SMILES of the repeat-unit graph is invariant to atom numbering,
aromatic/Kekule representation and to reading direction, because it is the
canonical form of an *undirected* graph.  (The "alternative starting position"
and "reversed direction" equivalences therefore collapse to a single
canonical string; the remaining dimer-vs-monomer reduction is handled by the
identity layer, not here.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors


# Atomic number used by RDKit for the SMILES wildcard ``*``.
DUMMY_ATOMIC_NUM = 0


@dataclass
class ConnectionPoint:
    """One polymer connection point (a ``*`` dummy atom)."""

    dummy_idx: int
    attachment_idx: int
    attachment_symbol: str
    bond_type: str  # 'SINGLE' | 'DOUBLE' | 'TRIPLE' | 'AROMATIC'
    bond_type_num: float


@dataclass
class RepeatUnit:
    """A parsed polymer repeat unit or discrete molecule."""

    mol: Chem.Mol
    smiles: str
    canonical: str
    connection_points: List[ConnectionPoint] = field(default_factory=list)

    @property
    def n_connection_points(self) -> int:
        return len(self.connection_points)

    @property
    def is_linear_polymer(self) -> bool:
        return self.n_connection_points == 2

    @property
    def is_discrete_molecule(self) -> bool:
        return self.n_connection_points == 0

    @property
    def formula(self) -> str:
        return rdMolDescriptors.CalcMolFormula(self.mol)


def connection_points(mol: Chem.Mol) -> List[ConnectionPoint]:
    """Return the connection points (``*`` dummy atoms) of *mol*.

    Each dummy atom is expected to have exactly one neighbour (its attachment
    atom).  If a ``*`` has no neighbour or more than one, it is still returned
    but with ``attachment_idx = -1`` so callers can detect malformed input.
    """
    points: List[ConnectionPoint] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != DUMMY_ATOMIC_NUM:
            continue
        nbrs = atom.GetNeighbors()
        if len(nbrs) == 1:
            nbr = nbrs[0]
            bond = mol.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx())
            points.append(
                ConnectionPoint(
                    dummy_idx=atom.GetIdx(),
                    attachment_idx=nbr.GetIdx(),
                    attachment_symbol=nbr.GetSymbol(),
                    bond_type=str(bond.GetBondType()),
                    bond_type_num=bond.GetBondTypeAsDouble(),
                )
            )
        else:
            points.append(
                ConnectionPoint(
                    dummy_idx=atom.GetIdx(),
                    attachment_idx=-1,
                    attachment_symbol="?",
                    bond_type="?",
                    bond_type_num=-1.0,
                )
            )
    return points


def parse_repeat_unit(smiles: str, *, sanitize: bool = True) -> Optional[RepeatUnit]:
    """Parse a repeat-unit / molecule SMILES.

    Returns ``None`` when RDKit cannot parse or sanitize the input, so callers
    can keep an explicit ``unresolved`` record rather than guessing.
    """
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip(), sanitize=sanitize)
    if mol is None:
        return None
    # Ensure the graph is chemically coherent; MolFromSmiles already sanitizes
    # by default, but re-running lets us catch Kekulisation issues explicitly.
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    try:
        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except Exception:
        canon = smiles.strip()
    return RepeatUnit(
        mol=mol,
        smiles=smiles.strip(),
        canonical=canon,
        connection_points=connection_points(mol),
    )


def canonical_smiles(mol: Chem.Mol) -> str:
    """Canonical SMILES of a molecule (invariant to atom numbering)."""
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def mol_to_molblock(mol: Chem.Mol) -> str:
    """Export a molecule as an MDL V2000 molblock."""
    return Chem.MolToMolBlock(mol)


def mols_to_sdf(mols: List[Chem.Mol], titles: Optional[List[str]] = None) -> str:
    """Export a list of molecules as one SDF block."""
    writer = Chem.SDWriter
    import io

    buf = io.StringIO()
    w = Chem.SDWriter(buf)
    for i, m in enumerate(mols):
        if titles:
            m = Chem.Mol(m)
            m.SetProp("_Name", titles[i])
        w.write(m)
    w.close()
    return buf.getvalue()


def strip_dummies(mol: Chem.Mol) -> Chem.Mol:
    """Return a copy of *mol* with all ``*`` connection points removed.

    Used only when a capped small-molecule form is needed; the result is NOT
    the polymer identity (see module docstring).
    """
    em = Chem.RWMol(mol)
    for idx in sorted(
        (a.GetIdx() for a in em.GetAtoms() if a.GetAtomicNum() == DUMMY_ATOMIC_NUM),
        reverse=True,
    ):
        em.RemoveAtom(idx)
    m = em.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    return m


def close_repeat_unit(mol: Chem.Mol) -> Optional[Chem.Mol]:
    """Join the two connection points of a linear repeat unit into a ring.

    Returns the "closed" periodic form, or ``None`` if the repeat unit does not
    have exactly two well-formed connection points.  The closed form is a
    convenience for drawing and for MCS, not a statement about end groups.
    """
    pts = connection_points(mol)
    if len(pts) != 2 or any(p.attachment_idx < 0 for p in pts):
        return None
    a1, a2 = pts[0].attachment_idx, pts[1].attachment_idx
    em = Chem.RWMol(mol)
    # Remove the two dummy atoms (highest index first to preserve lower idx).
    dummy_indices = sorted((p.dummy_idx for p in pts), reverse=True)
    for d in dummy_indices:
        em.RemoveAtom(d)
    # Add the periodic bond between the two attachment atoms.
    try:
        em.AddBond(a1, a2, Chem.BondType.SINGLE)
    except Exception:
        return None
    m = em.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return m
