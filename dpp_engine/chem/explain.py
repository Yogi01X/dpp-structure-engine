"""Difference explanation and SVG rendering.

Given a query and a target, produce (a) a machine-readable atom-level
difference map and (b) a human-readable explanation of *what* is shared and
*where* the two structures differ, plus side-by-side SVGs with the shared
substructure highlighted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from rdkit import Chem
from rdkit.Chem import Draw, rdFMCS

from .features import StructureFeatures
from .identity import classify_identity
from .sidechain import describe_side_chain


@dataclass
class DifferenceExplanation:
    identity_level: str
    shared_atoms_q: List[int] = field(default_factory=list)
    shared_atoms_t: List[int] = field(default_factory=list)
    query_only_atoms: List[int] = field(default_factory=list)
    target_only_atoms: List[int] = field(default_factory=list)
    shared_backbone: bool = False
    side_chain_diffs: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


def _backbone_atom_diff(q: StructureFeatures, t: StructureFeatures):
    """Atom-level diff driven by the known backbone (for exact / same-backbone
    pairs): backbone atoms are 'shared', side-chain atoms are 'differing'."""
    from .repeat_unit import parse_repeat_unit
    from .decompose import side_chain_atom_sets

    q_ru = parse_repeat_unit(q.smiles)
    t_ru = parse_repeat_unit(t.smiles)
    q_sc = side_chain_atom_sets(q_ru) if q_ru else set()
    t_sc = side_chain_atom_sets(t_ru) if t_ru else set()
    q_all = set(range(q_ru.mol.GetNumAtoms())) if q_ru else set()
    t_all = set(range(t_ru.mol.GetNumAtoms())) if t_ru else set()
    q_backbone = q_all - q_sc
    t_backbone = t_all - t_sc
    return (sorted(q_backbone), sorted(t_backbone), sorted(q_sc), sorted(t_sc))


def _mcs_atom_map(
    mol_a: Chem.Mol, mol_b: Chem.Mol
) -> Tuple[List[int], List[int]]:
    """Atom indices of the MCS in each molecule (bond-order-aware)."""
    try:
        mcs = rdFMCS.FindMCS(
            [mol_a, mol_b],
            timeout=10,
            matchValences=False,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
        )
    except Exception:
        return [], []
    if mcs.numAtoms == 0 or not mcs.smartsString:
        return [], []
    try:
        pat = Chem.MolFromSmarts(mcs.smartsString)
    except Exception:
        return [], []
    if pat is None:
        return [], []
    m_a = mol_a.GetSubstructMatch(pat)
    m_b = mol_b.GetSubstructMatch(pat)
    return (list(m_a) if m_a else []), (list(m_b) if m_b else [])


def _side_chain_diff_summary(q: StructureFeatures, t: StructureFeatures) -> List[str]:
    from collections import Counter

    out: List[str] = []
    cq = Counter(q.all_side_chains)
    ct = Counter(t.all_side_chains)
    for sc in sorted(cq.keys() | ct.keys()):
        dq = cq.get(sc, 0)
        dt = ct.get(sc, 0)
        if dq == dt:
            continue
        desc = describe_side_chain(sc)
        cinfo = f"C={desc.total_carbon_count}, longest={desc.longest_carbon_chain}, branch@={desc.branching_positions_from_attachment}, etherO={desc.ether_oxygen_count}" if desc else "?"
        if dq > dt:
            out.append(f"side chain more in query ({dq} vs {dt}): {sc} ({cinfo})")
        else:
            out.append(f"side chain more in target ({dt} vs {dq}): {sc} ({cinfo})")
    return out


def explain_difference(q: StructureFeatures, t: StructureFeatures) -> DifferenceExplanation:
    ident = classify_identity(q, t)

    if ident.level in ("exact_repeat_unit", "same_backbone_modified_side_chain"):
        shared_q, shared_t, q_only, t_only = _backbone_atom_diff(q, t)
    elif q.mol is not None and t.mol is not None:
        shared_q, shared_t = _mcs_atom_map(q.mol, t.mol)
        q_all = set(range(q.mol.GetNumAtoms()))
        t_all = set(range(t.mol.GetNumAtoms()))
        q_only = sorted(q_all - set(shared_q))
        t_only = sorted(t_all - set(shared_t))
    else:
        shared_q, shared_t, q_only, t_only = [], [], [], []

    sc_diffs = _side_chain_diff_summary(q, t)

    return DifferenceExplanation(
        identity_level=ident.level,
        shared_atoms_q=shared_q,
        shared_atoms_t=shared_t,
        query_only_atoms=q_only,
        target_only_atoms=t_only,
        shared_backbone=(ident.level in ("exact_repeat_unit", "same_backbone_modified_side_chain")),
        side_chain_diffs=sc_diffs,
        reasons=ident.reasons,
    )


def render_comparison_svg(
    q: StructureFeatures,
    t: StructureFeatures,
    legend_q: Optional[str] = None,
    legend_t: Optional[str] = None,
    highlight_shared: bool = True,
) -> Optional[str]:
    """Render query and target side by side as an SVG string.

    Shared MCS atoms are highlighted in green; atoms unique to each molecule
    are highlighted in red.
    """
    if q.mol is None or t.mol is None:
        return None
    exp = explain_difference(q, t)
    highlight_q = list(exp.shared_atoms_q)
    highlight_t = list(exp.shared_atoms_t)
    q_red = [i for i in range(q.mol.GetNumAtoms()) if i not in set(exp.shared_atoms_q)]
    t_red = [i for i in range(t.mol.GetNumAtoms()) if i not in set(exp.shared_atoms_t)]

    mols = [Chem.Mol(q.mol), Chem.Mol(t.mol)]
    legends = [
        legend_q or (q.canonical_name or q.structure_id or "query"),
        legend_t or (t.canonical_name or t.structure_id or "target"),
    ]
    highlight_atoms = [highlight_q, highlight_t]
    highlight_atom_colors = []
    for reds, greens in [(q_red, exp.shared_atoms_q), (t_red, exp.shared_atoms_t)]:
        color_map = {i: (0.9, 0.3, 0.3) for i in reds}
        for i in greens:
            color_map[i] = (0.3, 0.7, 0.3)
        highlight_atom_colors.append(color_map)

    svg = Draw.MolsToGridImage(
        mols,
        legends=legends,
        subImgSize=(450, 300),
        highlightAtomLists=highlight_atoms,
        highlightAtomColors=highlight_atom_colors,
        useSVG=True,
    )
    return svg
