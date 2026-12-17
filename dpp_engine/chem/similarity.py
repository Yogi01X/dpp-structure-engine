"""Similarity measures.

Three families are implemented and compared in the validation report:

* **Morgan fingerprints + Tanimoto** (full repeat unit and backbone) -- a
  fast, holistic graph-hash similarity.
* **Maximum Common Substructure (MCS)** -- the largest shared subgraph,
  reported as ``2*|MCS| / (|A| + |B|)``.
* **Decomposition-based similarity** -- a weighted combination of
  interpretable components (backbone, side chain, flanking/comonomer,
  connectivity, functional groups).

The weighted composite is a configurable *retrieval* score, not a validated
physical distance; the documentation and UI label it as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import rdFMCS

from .features import StructureFeatures, tanimoto


DEFAULT_WEIGHTS = {
    "backbone": 0.35,
    "side_chain": 0.30,
    "flanking": 0.20,
    "connectivity": 0.10,
    "functional_group": 0.05,
}


def _multiset_jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    if not a and not b:
        return 1.0
    # multiset intersection via bag comparison
    from collections import Counter

    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return inter / union if union else 0.0


def flanking_similarity(q: StructureFeatures, t: StructureFeatures) -> float:
    return _multiset_jaccard(q.flanking, t.flanking)


def side_chain_similarity(q: StructureFeatures, t: StructureFeatures) -> float:
    return _multiset_jaccard(q.all_side_chains, t.all_side_chains)


def connectivity_similarity(q: StructureFeatures, t: StructureFeatures) -> float:
    score = 0.0
    if q.n_connection_points == t.n_connection_points:
        score += 0.5
    if q.architecture == t.architecture:
        score += 0.5
    return score


def functional_group_similarity(q: StructureFeatures, t: StructureFeatures) -> float:
    """Overlap of side-chain functional-group descriptors (ether/EG, F, ionic)."""
    def profile(f: StructureFeatures) -> Dict[str, int]:
        p: Dict[str, int] = {}
        for sc in f.all_side_chains:
            m = Chem.MolFromSmiles(sc) if sc else None
            if m is None:
                continue
            for a in m.GetAtoms():
                s = a.GetSymbol()
                if s in ("C", "H") or a.GetAtomicNum() == 0:
                    continue
                p[s] = p.get(s, 0) + 1
        return p

    pq, pt = profile(q), profile(t)
    keys = set(pq) | set(pt)
    if not keys:
        return 1.0
    inter = sum(min(pq.get(k, 0), pt.get(k, 0)) for k in keys)
    union = sum(max(pq.get(k, 0), pt.get(k, 0)) for k in keys)
    return inter / union if union else 0.0


def mcs_similarity(
    mol_a: Optional[Chem.Mol], mol_b: Optional[Chem.Mol]
) -> Optional[Tuple[float, int]]:
    """Return (similarity, num_MCS_atoms) or None if MCS cannot be computed."""
    if mol_a is None or mol_b is None:
        return None
    try:
        mcs = rdFMCS.FindMCS(
            [mol_a, mol_b],
            timeout=10,
            matchValences=False,
            ringMatchesRingOnly=False,
            completeRingsOnly=False,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
        )
    except Exception:
        return None
    if mcs.numAtoms == 0:
        return (0.0, 0)
    na, nb = mol_a.GetNumAtoms(), mol_b.GetNumAtoms()
    return (2.0 * mcs.numAtoms / (na + nb), mcs.numAtoms)


def morgan_similarity(q: StructureFeatures, t: StructureFeatures) -> Dict[str, Optional[float]]:
    return {
        "full": tanimoto(q.morgan_bits, t.morgan_bits),
        "backbone": tanimoto(q.backbone_morgan_bits, t.backbone_morgan_bits),
    }


@dataclass
class SimilarityResult:
    """A scored comparison between a query and one target."""

    target: StructureFeatures
    score: float
    components: Dict[str, float] = field(default_factory=dict)
    identity_level: str = "unresolved"
    reasons: List[str] = field(default_factory=list)
    mcs_atoms: Optional[int] = None


def weighted_similarity(
    q: StructureFeatures,
    t: StructureFeatures,
    weights: Optional[Dict[str, float]] = None,
    compute_mcs: bool = False,
) -> SimilarityResult:
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update({k: v for k, v in weights.items() if v is not None})

    backbone_t = tanimoto(q.backbone_morgan_bits, t.backbone_morgan_bits)
    backbone_t = backbone_t if backbone_t is not None else 0.0
    sc = side_chain_similarity(q, t)
    fl = flanking_similarity(q, t)
    conn = connectivity_similarity(q, t)
    fg = functional_group_similarity(q, t)

    total_w = sum(w.values()) or 1.0
    score = (
        w.get("backbone", 0) * backbone_t
        + w.get("side_chain", 0) * sc
        + w.get("flanking", 0) * fl
        + w.get("connectivity", 0) * conn
        + w.get("functional_group", 0) * fg
    ) / total_w

    from .identity import classify_identity

    ident = classify_identity(q, t)
    mcs = mcs_similarity(q.mol, t.mol) if compute_mcs else None

    return SimilarityResult(
        target=t,
        score=round(score, 4),
        components={
            "backbone_tanimoto": round(backbone_t, 4),
            "side_chain_jaccard": round(sc, 4),
            "flanking_jaccard": round(fl, 4),
            "connectivity": round(conn, 4),
            "functional_group": round(fg, 4),
            "mcs_similarity": round(mcs[0], 4) if mcs else None,
        },
        identity_level=ident.level,
        reasons=ident.reasons,
        mcs_atoms=mcs[1] if mcs else None,
    )


def search(
    query: StructureFeatures,
    database: Sequence[StructureFeatures],
    weights: Optional[Dict[str, float]] = None,
    top_k: int = 10,
) -> List[SimilarityResult]:
    """Rank *database* against *query* by weighted decomposition similarity.

    MCS is not computed during ranking (it is reserved for the explanation
    step on the returned top-k)."""
    results = [weighted_similarity(query, t, weights, compute_mcs=False) for t in database]
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]
