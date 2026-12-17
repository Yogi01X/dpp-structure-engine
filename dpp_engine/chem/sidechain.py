"""Layer D -- side-chain descriptors.

Each descriptor is computed from a canonical ``*...`` side-chain SMILES in
which ``*`` marks the attachment atom (the DPP nitrogen or a pendant
attachment site).  Distances such as "branching position" are counted in bonds
from that attachment (``*``), so a substituent ``*C-C(arm)(arm)`` has its
branch point at position 2.  All definitions are algorithmic and documented
inline; none of them is a validated physical distance.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Set, Tuple

from rdkit import Chem

_IONIC_SMARTS = {
    "quaternary_ammonium": "[N+]",
    "sulfonate": "[S](=O)(=O)[O-]",
    "carboxylate": "[C](=O)[O-]",
    "phosphonate": "[P](=O)([O-])([O-])",
}

_TERMINAL_SMARTS = {
    "hydroxyl": "[OX2H1]",
    "methoxy": "[OX2][CX4]",
    "trifluoromethyl": "C(F)(F)F",
    "nitrile": "C#N",
    "primary_amine": "[NX3H2]",
    "carboxyl": "C(=O)O",
    "ammonium": "[N+]",
}


def _carbon_adjacency(mol: Chem.Mol) -> Dict[int, List[int]]:
    adj: Dict[int, List[int]] = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "C":
            adj[a.GetIdx()] = [
                nb.GetIdx() for nb in a.GetNeighbors() if nb.GetSymbol() == "C"
            ]
    return adj


def _longest_carbon_path(
    adj: Dict[int, List[int]], start: int, exclude: Optional[int] = None
) -> Tuple[int, List[int]]:
    """Longest simple carbon path from *start*, never visiting *exclude*.

    Side chains are small (tens of heavy atoms), so exhaustive DFS is safe.
    """
    best: Tuple[int, List[int]] = (0, [])
    init_seen: Set[int] = {start} if exclude is None else {start, exclude}
    stack: List[Tuple[int, List[int], Set[int]]] = [(start, [start], init_seen)]
    while stack:
        node, path, seen = stack.pop()
        if len(path) > best[0]:
            best = (len(path), list(path))
        for nb in adj.get(node, []):
            if nb not in seen:
                stack.append((nb, path + [nb], seen | {nb}))
    return best


def _distances_from_root(mol: Chem.Mol, root: int) -> Dict[int, int]:
    """Bond distance from *root* (the ``*`` atom) to every heavy atom."""
    dist: Dict[int, int] = {}
    frontier = [root]
    d = 0
    while frontier:
        nxt: List[int] = []
        for node in frontier:
            if node in dist:
                continue
            dist[node] = d
            for nb in mol.GetAtomWithIdx(node).GetNeighbors():
                if nb.GetIdx() not in dist:
                    nxt.append(nb.GetIdx())
        frontier = nxt
        d += 1
    return dist


def _branch_info(
    mol: Chem.Mol, root: int
) -> Tuple[List[int], int, List[Tuple[int, int]]]:
    """Return (branch_positions, branching_degree, arms).

    A branch point is a carbon with >= 2 carbon neighbours pointing *away*
    from the attachment (i.e. with larger bond distance from ``*``).  Arm
    length is the longest carbon path leaving the branch point in each away
    direction.
    """
    adj = _carbon_adjacency(mol)
    dist = _distances_from_root(mol, root)
    branch_positions: List[int] = []
    arms: List[Tuple[int, int]] = []
    for c, nbrs in adj.items():
        dc = dist.get(c, 10**9)
        away = [nb for nb in nbrs if dist.get(nb, 10**9) > dc]
        if len(away) >= 2:
            branch_positions.append(dc)
            for nb in away:
                length, _ = _longest_carbon_path(adj, nb, exclude=c)
                arms.append((dc, length))
    return sorted(branch_positions), len(branch_positions), sorted(arms)


def _alkyl_spacer_length(mol: Chem.Mol, root: int) -> Optional[int]:
    """Number of consecutive carbons from the attachment before the first
    heteroatom along the main carbon chain.  ``None`` when no heteroatom is
    present (i.e. a pure alkyl chain)."""
    rn = [nb.GetIdx() for nb in mol.GetAtomWithIdx(root).GetNeighbors()]
    if not rn or mol.GetAtomWithIdx(rn[0]).GetSymbol() != "C":
        return None
    adj = _carbon_adjacency(mol)
    _, path = _longest_carbon_path(adj, rn[0])
    for pos, c in enumerate(path, start=1):
        for nb in mol.GetAtomWithIdx(c).GetNeighbors():
            sym = nb.GetSymbol()
            if sym not in ("C", "H") and nb.GetAtomicNum() != 0:
                return pos
    return None


@dataclass
class SideChainDescriptor:
    """Computed side-chain descriptors (see inline definitions)."""

    smiles: Optional[str] = None
    molecular_formula: str = ""
    total_atom_count: int = 0
    # --- carbon / branching ---
    total_carbon_count: int = 0
    longest_carbon_chain: int = 0             # longest C--C run from the attachment
    branching_positions_from_attachment: List[int] = field(default_factory=list)
    branching_degree: int = 0                 # number of C atoms with >=2 away arms
    branch_arms: List[Tuple[int, int]] = field(default_factory=list)  # (pos, length)
    # --- heteroatoms ---
    ether_oxygen_count: int = 0               # O bonded to exactly 2 sp3 carbons
    eg_repeat_count: int = 0                  # ether -O- linkages in the polyether chain
    alkyl_spacer_length: Optional[int] = None # carbons before first heteroatom
    heteroatom_composition: Dict[str, int] = field(default_factory=dict)
    # --- functionality ---
    fluorination: int = 0                     # number of F atoms
    ionic_functionality: List[str] = field(default_factory=list)
    net_formal_charge: int = 0
    terminal_group: str = "unknown"


def describe_side_chain(smiles: Optional[str]) -> Optional[SideChainDescriptor]:
    """Compute Layer D descriptors for a ``*...`` side-chain SMILES."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass

    d = SideChainDescriptor(smiles=smiles)
    d.molecular_formula = Chem.rdMolDescriptors.CalcMolFormula(mol)
    d.total_atom_count = mol.GetNumAtoms()

    root = -1
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            root = a.GetIdx()
            break

    d.total_carbon_count = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C")

    # --- carbon chain / branching ---
    rn = [nb.GetIdx() for nb in mol.GetAtomWithIdx(root).GetNeighbors()] if root >= 0 else []
    if rn and mol.GetAtomWithIdx(rn[0]).GetSymbol() == "C":
        adj = _carbon_adjacency(mol)
        length, _ = _longest_carbon_path(adj, rn[0])
        d.longest_carbon_chain = length
        positions, degree, arms = _branch_info(mol, root)
        d.branching_positions_from_attachment = positions
        d.branching_degree = degree
        d.branch_arms = sorted(arms)
    else:
        adj = _carbon_adjacency(mol)
        best = (0, [])
        for s in adj:
            l, _ = _longest_carbon_path(adj, s)
            if l > best[0]:
                best = (l, _)
        d.longest_carbon_chain = best[0]

    # --- heteroatoms ---
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        if s in ("C", "H") or a.GetAtomicNum() == 0:
            continue
        d.heteroatom_composition[s] = d.heteroatom_composition.get(s, 0) + 1
        if s == "O":
            c_nbrs = [nb for nb in a.GetNeighbors() if nb.GetSymbol() == "C"]
            if len(c_nbrs) == 2 and all(
                nb.GetHybridization().name == "SP3" for nb in c_nbrs
            ):
                d.ether_oxygen_count += 1
                d.eg_repeat_count += 1
        if s == "F":
            d.fluorination += 1

    # --- alkyl spacer ---
    if root >= 0:
        d.alkyl_spacer_length = _alkyl_spacer_length(mol, root)

    # --- ionic functionality ---
    d.net_formal_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    for name, sma in _IONIC_SMARTS.items():
        p = Chem.MolFromSmarts(sma)
        if p and mol.HasSubstructMatch(p):
            d.ionic_functionality.append(name)

    # --- terminal group ---
    d.terminal_group = _detect_terminal(mol)

    return d


def _detect_terminal(mol: Chem.Mol) -> str:
    for name, sma in _TERMINAL_SMARTS.items():
        p = Chem.MolFromSmarts(sma)
        if p and mol.HasSubstructMatch(p):
            return name
    if Chem.MolFromSmarts("[CH3]") is not None and mol.HasSubstructMatch(
        Chem.MolFromSmarts("[CH3]")
    ):
        return "methyl"
    return "alkyl"


def descriptors_to_dict(d: Optional[SideChainDescriptor]) -> Optional[Dict]:
    if d is None:
        return None
    return asdict(d)
