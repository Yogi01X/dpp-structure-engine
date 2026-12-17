"""Layer C -- chemically meaningful decomposition of DPP polymers.

A DPP structure is decomposed into:

* DPP core(s) -- the fused bicyclic lactam system (see :mod:`dpp_detect`),
* flanking units -- the conjugated ring system directly attached to each DPP
  3-/6-position,
* N-substituent A and B -- the side chains on each DPP core's two nitrogens,
* backbone -- the conjugated main chain with all acyclic pendant side chains
  replaced by ``*`` (so "same backbone, different side chains" becomes a
  string comparison),
* main-chain connectivity, polymer architecture, repeat-unit symmetry and
  composition.

The backbone is defined as: *all ring atoms* plus *atoms on the shortest path
between the two connection points*, with every acyclic pendant substituent
replaced by a ``*`` marker.  This definition deliberately reproduces the
upstream atlas convention for N-side chains while also stripping pendant
substituents on aryl units (e.g. a hexyl on thiophene), which the mission
requires for "same backbone with modified side chains".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from rdkit import Chem

from .dpp_detect import DPPCoreMatch, find_dpp_cores
from .repeat_unit import RepeatUnit


# ---------------------------------------------------------------------------
# Small graph utilities
# ---------------------------------------------------------------------------

def _ring_atoms(mol: Chem.Mol) -> Set[int]:
    atoms: Set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        atoms.update(ring)
    return atoms


def _rebuild_with_dummy(
    parent: Chem.Mol, frag_atoms: Set[int], attach_idx: int
) -> Optional[Chem.Mol]:
    """Return *frag_atoms* as a molecule with ``*`` bonded where the fragment
    attached to *attach_idx* (attach_idx itself is excluded).

    Built by copying *parent* (preserving aromaticity and bond orders) and
    deleting every atom outside the fragment, then replacing the attachment
    atom with ``*``.
    """
    em = Chem.RWMol(parent)
    keep = set(frag_atoms)
    to_remove = sorted(
        [a for a in range(em.GetNumAtoms()) if a != attach_idx and a not in keep],
        reverse=True,
    )
    for ai in to_remove:
        em.RemoveAtom(ai)
    shift = sum(1 for x in to_remove if x < attach_idx)
    new_attach = attach_idx - shift
    try:
        em.ReplaceAtom(new_attach, Chem.Atom(0))
    except Exception:
        return None
    out = em.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        pass
    return out


def _collect_fragment(
    mol: Chem.Mol, seeds: List[int], blocked: Set[int]
) -> Set[int]:
    """BFS from *seeds*, never entering *blocked*."""
    frag: Set[int] = set()
    stack = list(seeds)
    while stack:
        ai = stack.pop()
        if ai in frag or ai in blocked:
            continue
        frag.add(ai)
        for nb in mol.GetAtomWithIdx(ai).GetNeighbors():
            if nb.GetIdx() not in blocked:
                stack.append(nb.GetIdx())
    return frag


# ---------------------------------------------------------------------------
# Side-chain extraction (N-substituents)
# ---------------------------------------------------------------------------

def extract_n_side_chain(
    mol: Chem.Mol, core_atoms: Set[int], n_idx: int
) -> Optional[str]:
    """Extract one DPP N-substituent as a canonical ``*...`` SMILES.

    The ``*`` marks the nitrogen position.  Returns ``None`` when the nitrogen
    bears no substituent (e.g. N-H)."""
    n = mol.GetAtomWithIdx(n_idx)
    ext = [nb.GetIdx() for nb in n.GetNeighbors() if nb.GetIdx() not in core_atoms]
    if not ext:
        return None
    frag = _collect_fragment(mol, ext, blocked=core_atoms)
    if not frag:
        return None
    sub = _rebuild_with_dummy(mol, frag, attach_idx=n_idx)
    if sub is None:
        return None
    return Chem.MolToSmiles(sub, isomericSmiles=True, canonical=True)


# ---------------------------------------------------------------------------
# Flanking-unit extraction
# ---------------------------------------------------------------------------

def _ring_system_attached(mol: Chem.Mol, start_idx: int, blocked: Set[int]) -> Set[int]:
    """The ring system containing *start_idx*, excluding *blocked*."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if not (set(r) & blocked)]
    if not any(start_idx in r for r in rings):
        return set()
    system: Set[int] = set()
    for r in rings:
        if start_idx in r:
            system |= r
    changed = True
    while changed:
        changed = False
        for r in rings:
            # fused / spiro-connected rings sharing an atom with the system
            if (r & system) and not r <= system:
                system |= r
                changed = True
    return system


def extract_flanking(
    mol: Chem.Mol, core_atoms: Set[int], vinyl_idx: int
) -> Optional[str]:
    """Extract the flanking unit at one DPP 3-/6-position as ``*...`` SMILES.

    The flanking unit is the ring system *directly* attached to the vinyl
    carbon (fused rings sharing atoms are included; a ring bonded to that ring
    by a single bond is the comonomer and is excluded), plus an immediate
    conjugated (sp2/sp) linker between the vinyl carbon and that ring.  The
    ``*`` marks the vinyl-carbon attachment.
    """
    vinyl = mol.GetAtomWithIdx(vinyl_idx)
    ext = [nb.GetIdx() for nb in vinyl.GetNeighbors() if nb.GetIdx() not in core_atoms]
    if not ext:
        return None

    ring_sys: Set[int] = set()
    for seed in ext:
        ring_sys |= _ring_system_attached(mol, seed, blocked=core_atoms)

    frag: Set[int] = set(ring_sys)
    # include an immediate conjugated linker atom between vinyl and the ring
    for seed in ext:
        if seed in frag:
            continue
        a = mol.GetAtomWithIdx(seed)
        if a.GetHybridization().name in ("SP2", "SP"):
            frag.add(seed)

    if not frag:
        return None
    sub = _rebuild_with_dummy(mol, frag, attach_idx=vinyl_idx)
    if sub is None:
        return None
    return Chem.MolToSmiles(sub, isomericSmiles=True, canonical=True)


# ---------------------------------------------------------------------------
# Backbone (conjugated core) and side-chain stripping
# ---------------------------------------------------------------------------

def side_chain_atom_sets(ru: RepeatUnit) -> Set[int]:
    """Return the union of all side-chain atom indices (N-substituents and
    other saturated pendant chains)."""
    mol = ru.mol
    cores = find_dpp_cores(mol)
    sc_atoms: Set[int] = set()
    for core in cores:
        core_set = set(core.atom_indices)
        for n in core.n_atoms:
            ext = [
                nb.GetIdx()
                for nb in mol.GetAtomWithIdx(n).GetNeighbors()
                if nb.GetIdx() not in core_set
            ]
            if ext:
                sc_atoms |= _collect_fragment(mol, ext, blocked=core_set)

    # other saturated pendants attached to rings
    ring_atoms = _ring_atoms(mol)
    for ai in ring_atoms:
        for nb in mol.GetAtomWithIdx(ai).GetNeighbors():
            bi = nb.GetIdx()
            if bi in ring_atoms or bi in sc_atoms:
                continue
            if mol.GetAtomWithIdx(bi).GetHybridization().name != "SP3":
                continue
            sc_atoms |= _collect_fragment(mol, [bi], blocked=ring_atoms | sc_atoms)
    return sc_atoms


def backbone_mol(ru: RepeatUnit) -> Optional[Chem.Mol]:
    """Return the backbone mol: the structure with each DPP N-substituent
    replaced by a ``*`` marker.

    This reproduces the upstream atlas ``backbone_SMILES`` convention: the
    main chain, flanking units, comonomers, connectivity and regiochemistry
    are kept, while the solubility N-side chains are abstracted.  Pendant
    substituents on aryl units are *not* stripped here; they are reported
    separately as "other side chains" so that a hexyl on thiophene remains a
    distinguishable regiochemical/structural feature.
    """
    mol = ru.mol
    cores = find_dpp_cores(mol)
    to_remove: Set[int] = set()
    attachments: List[Tuple[int, Set[int]]] = []
    for core in cores:
        core_set = set(core.atom_indices)
        for n in core.n_atoms:
            ext = [
                nb.GetIdx()
                for nb in mol.GetAtomWithIdx(n).GetNeighbors()
                if nb.GetIdx() not in core_set
            ]
            if not ext:
                continue  # N-H, nothing to strip
            frag = _collect_fragment(mol, ext, blocked=core_set)
            if frag and frag & to_remove == set():
                to_remove |= frag
                attachments.append((n, frag))

    if not to_remove:
        return Chem.Mol(mol)

    em = Chem.RWMol(mol)
    remove_list = sorted(to_remove, reverse=True)
    for ai in remove_list:
        em.RemoveAtom(ai)
    for n_orig, _frag in attachments:
        shift = sum(1 for x in remove_list if x < n_orig)
        new_n = n_orig - shift
        d = em.AddAtom(Chem.Atom(0))
        em.AddBond(new_n, d, Chem.BondType.SINGLE)
    out = em.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        pass
    return out


def other_side_chains(ru: RepeatUnit) -> List[str]:
    """Detect saturated (sp3) pendant side chains attached to rings that are
    *not* DPP N-substituents (e.g. a hexyl on a thiophene comonomer).

    Returns canonical ``*...`` SMILES, one per pendant attachment site.
    """
    mol = ru.mol
    cores = find_dpp_cores(mol)
    n_substituent_atoms: Set[int] = set()
    for core in cores:
        core_set = set(core.atom_indices)
        for n in core.n_atoms:
            ext = [
                nb.GetIdx()
                for nb in mol.GetAtomWithIdx(n).GetNeighbors()
                if nb.GetIdx() not in core_set
            ]
            if ext:
                n_substituent_atoms |= _collect_fragment(mol, ext, blocked=core_set)

    ring_atoms = _ring_atoms(mol)
    result: List[str] = []
    seen: Set[int] = set()
    for ai in ring_atoms:
        atom = mol.GetAtomWithIdx(ai)
        for nb in atom.GetNeighbors():
            bi = nb.GetIdx()
            if bi in ring_atoms or bi in n_substituent_atoms or bi in seen:
                continue
            if mol.GetAtomWithIdx(bi).GetHybridization().name != "SP3":
                continue
            frag = _collect_fragment(mol, [bi], blocked=ring_atoms | n_substituent_atoms)
            seen |= frag
            sub = _rebuild_with_dummy(mol, frag, attach_idx=ai)
            if sub is not None:
                result.append(Chem.MolToSmiles(sub, isomericSmiles=True, canonical=True))
    return result


# ---------------------------------------------------------------------------
# Decomposition result
# ---------------------------------------------------------------------------

@dataclass
class DPPSideChains:
    """The two N-substituents of one DPP core."""

    dpp_index: int
    side_chain_A: Optional[str]  # canonical '*...' SMILES (None = N-H)
    side_chain_B: Optional[str]


@dataclass
class Decomposition:
    """Layer C/D decomposition of one DPP structure."""

    n_dpp_cores: int
    cores: List[DPPCoreMatch]
    n_side_chains: List[DPPSideChains]
    flanking_units: List[str]
    other_side_chains: List[str]
    backbone_smiles: Optional[str]
    canonical_smiles: str
    n_connection_points: int
    architecture: str
    repeat_symmetry: str
    regiochemistry: str = "unknown"
    errors: List[str] = field(default_factory=list)


def _classify_flanking(smiles: str) -> str:
    """Map a flanking-unit SMILES to a short human-readable class."""
    # match against common rings via canonical fragment comparison
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return "unknown"
    rings = m.GetRingInfo().AtomRings()
    n_rings = len(rings)
    # count S, Se, O, N heteroatoms in the fragment
    counts = {}
    for a in m.GetAtoms():
        s = a.GetSymbol()
        counts[s] = counts.get(s, 0) + 1
    nS = counts.get("S", 0)
    nSe = counts.get("Se", 0)
    nO = counts.get("O", 0)
    if nS == 2 and n_rings == 2:
        return "thienothiophene"
    if nS == 1 and n_rings == 1:
        return "thiophene"
    if nSe == 1 and n_rings == 1:
        return "selenophene"
    if nO == 1 and n_rings == 1:
        return "furan"
    if nS == 0 and nSe == 0 and n_rings == 1 and len([a for a in m.GetAtoms() if a.GetSymbol() == "C"]) >= 6:
        return "benzene"
    if n_rings == 0:
        return "acyclic"
    return "other_ring"


def decompose(ru: RepeatUnit) -> Decomposition:
    """Decompose a parsed repeat unit / molecule into Layer C/D fields."""
    mol = ru.mol
    errors: List[str] = []
    cores = find_dpp_cores(mol)

    n_side_chains: List[DPPSideChains] = []
    for i, core in enumerate(cores):
        core_set = set(core.atom_indices)
        a = extract_n_side_chain(mol, core_set, core.n_atoms[0])
        b = extract_n_side_chain(mol, core_set, core.n_atoms[1])
        n_side_chains.append(DPPSideChains(dpp_index=i, side_chain_A=a, side_chain_B=b))

    flanking: List[str] = []
    for core in cores:
        core_set = set(core.atom_indices)
        for v in core.vinyl_atoms:
            f = extract_flanking(mol, core_set, v)
            if f:
                flanking.append(f)

    bb_mol = backbone_mol(ru)
    backbone_smiles = (
        Chem.MolToSmiles(bb_mol, isomericSmiles=True, canonical=True)
        if bb_mol is not None
        else None
    )

    other_sc = other_side_chains(ru)

    # ---- architecture / symmetry inference --------------------------------
    n_cp = ru.n_connection_points
    if n_cp == 0:
        architecture = "small_molecule"
    elif n_cp == 2:
        architecture = "linear_polymer"
    else:
        architecture = "unresolved"
        errors.append(f"unexpected connection point count {n_cp}")

    # repeat-unit symmetry: compare the canonical SMILES of the two N side
    # chains within each core, and whether all cores are identical.
    all_sidechains = [s for sc in n_side_chains for s in (sc.side_chain_A, sc.side_chain_B)]
    symmetric_everywhere = all(s is not None for s in all_sidechains)
    per_core_symmetric = all(
        sc.side_chain_A == sc.side_chain_B for sc in n_side_chains
    )
    if symmetric_everywhere and per_core_symmetric and len({s for s in all_sidechains}) == 1:
        repeat_symmetry = "all DPP N-sites identical"
    elif per_core_symmetric and len(n_side_chains) > 1:
        repeat_symmetry = "each DPP core symmetric; cores may differ"
    elif len(n_side_chains) == 1 and per_core_symmetric:
        repeat_symmetry = "single DPP core with symmetric N-substitution"
    else:
        repeat_symmetry = "asymmetric"

    return Decomposition(
        n_dpp_cores=len(cores),
        cores=cores,
        n_side_chains=n_side_chains,
        flanking_units=flanking,
        other_side_chains=other_sc,
        backbone_smiles=backbone_smiles,
        canonical_smiles=ru.canonical,
        n_connection_points=n_cp,
        architecture=architecture,
        repeat_symmetry=repeat_symmetry,
        errors=errors,
    )
