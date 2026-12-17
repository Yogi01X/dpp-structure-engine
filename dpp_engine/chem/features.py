"""Unified computed features of one DPP structure.

``StructureFeatures`` is the currency exchanged between the decomposition,
identity, similarity, matched-pair and storage layers.  It is computed once
per structure and cached in the engine's SQLite store.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem import DataStructs
from rdkit.DataStructs import cDataStructs

from .repeat_unit import RepeatUnit, parse_repeat_unit
from .decompose import Decomposition, decompose

# Morgan fingerprint generators.  The backbone uses a larger radius because a
# radius-2 fingerprint of two backbones differing only in repeat-unit count
# (e.g. 2 vs 3 thiophenes) can hash to identical bits; radius-3 separates them.
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_BACKBONE = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)


@dataclass
class StructureFeatures:
    """Computed features of one DPP structure."""

    smiles: str
    canonical: str
    backbone: Optional[str]
    n_dpp_cores: int
    flanking: Tuple[str, ...]
    n_side_chains: List[Tuple[str, str]]      # per core: (A, B) canonical or (None, ...)
    other_side_chains: List[str]
    n_connection_points: int
    architecture: str
    repeat_symmetry: str
    morgan_bits: str = ""                     # full repeat-unit Morgan fingerprint (bitstring)
    backbone_morgan_bits: str = ""            # backbone Morgan fingerprint
    errors: List[str] = field(default_factory=list)

    # -- not serialised directly; kept for SVG / MCS work --------------------
    mol: Optional[Chem.Mol] = field(default=None, repr=False, compare=False)
    backbone_mol: Optional[Chem.Mol] = field(default=None, repr=False, compare=False)

    # -- source linkage (filled during ingestion) ----------------------------
    structure_id: Optional[str] = None
    material_id: Optional[str] = None
    canonical_name: Optional[str] = None
    doi: Optional[str] = None

    @property
    def all_side_chains(self) -> List[str]:
        out: List[str] = []
        for a, b in self.n_side_chains:
            if a:
                out.append(a)
            if b:
                out.append(b)
        return out


def _morgan_bits(mol: Optional[Chem.Mol]) -> str:
    if mol is None:
        return ""
    fp = _MORGAN.GetFingerprint(mol)
    return fp.ToBitString()


def _backbone_morgan_bits(mol: Optional[Chem.Mol]) -> str:
    if mol is None:
        return ""
    fp = _MORGAN_BACKBONE.GetFingerprint(mol)
    return fp.ToBitString()


def compute_features(
    smiles: str,
    *,
    structure_id: Optional[str] = None,
    material_id: Optional[str] = None,
    canonical_name: Optional[str] = None,
    doi: Optional[str] = None,
) -> Optional[StructureFeatures]:
    """Compute features from a SMILES string, or return ``None`` on parse failure."""
    ru: Optional[RepeatUnit] = parse_repeat_unit(smiles)
    if ru is None:
        return None
    dec: Decomposition = decompose(ru)

    backbone_mol = None
    if dec.backbone_smiles:
        backbone_mol = Chem.MolFromSmiles(dec.backbone_smiles)

    feats = StructureFeatures(
        smiles=smiles.strip(),
        canonical=dec.canonical_smiles,
        backbone=dec.backbone_smiles,
        n_dpp_cores=dec.n_dpp_cores,
        flanking=tuple(sorted(dec.flanking_units)),
        n_side_chains=[
            (sc.side_chain_A, sc.side_chain_B) for sc in dec.n_side_chains
        ],
        other_side_chains=sorted(dec.other_side_chains),
        n_connection_points=dec.n_connection_points,
        architecture=dec.architecture,
        repeat_symmetry=dec.repeat_symmetry,
        morgan_bits=_morgan_bits(ru.mol),
        backbone_morgan_bits=_backbone_morgan_bits(backbone_mol),
        errors=dec.errors,
        mol=ru.mol,
        backbone_mol=backbone_mol,
        structure_id=structure_id,
        material_id=material_id,
        canonical_name=canonical_name,
        doi=doi,
    )
    return feats


def bitstring_to_bv(bits: str) -> Optional[cDataStructs.ExplicitBitVect]:
    if not bits:
        return None
    bv = DataStructs.CreateFromBitString(bits)
    return bv


def tanimoto(bits_a: str, bits_b: str) -> Optional[float]:
    a = bitstring_to_bv(bits_a)
    b = bitstring_to_bv(bits_b)
    if a is None or b is None:
        return None
    return float(DataStructs.TanimotoSimilarity(a, b))


def features_to_dict(f: StructureFeatures) -> dict:
    d = asdict(f)
    # drop non-serialisable mols
    d.pop("mol", None)
    d.pop("backbone_mol", None)
    return d
