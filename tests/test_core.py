"""Automated tests for the DPP Structure Engine core."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from rdkit import Chem

from dpp_engine.chem.repeat_unit import parse_repeat_unit, connection_points
from dpp_engine.chem.dpp_detect import find_dpp_cores, has_dpp_core
from dpp_engine.chem.decompose import decompose
from dpp_engine.chem.sidechain import describe_side_chain
from dpp_engine.chem.features import compute_features
from dpp_engine.chem.identity import classify_identity
from dpp_engine.chem.similarity import search, weighted_similarity
from dpp_engine.chem.mmp import find_matched_pairs

PDPP3T = "*c1ccc(C2=C3C(=O)N(CC(CCCCCCCC)CCCCCC)C(c4ccc(-c5ccc(*)s5)s4)=C3C(=O)N2CC(CCCCCCCC)CCCCCC)s1"
PDPP3T_TEG = "*c1ccc(C2=C3C(=O)N(CCOCCOCCOC)C(c4ccc(-c5ccc(*)s5)s4)=C3C(=O)N2CCOCCOCCOC)s1"
NON_DPP = "c1ccccc1"


def test_parse_and_connection_points():
    ru = parse_repeat_unit(PDPP3T)
    assert ru is not None
    assert ru.n_connection_points == 2
    pts = connection_points(ru.mol)
    assert len(pts) == 2
    assert all(p.attachment_idx >= 0 for p in pts)


def test_canonicalization_invariant_to_atom_order():
    ru = parse_repeat_unit(PDPP3T)
    m = Chem.Mol(ru.mol)
    for _ in range(5):
        rand = Chem.MolToSmiles(m, canonical=False, doRandom=True)
        assert parse_repeat_unit(rand).canonical == ru.canonical


def test_dpp_detection():
    ru = parse_repeat_unit(PDPP3T)
    cores = find_dpp_cores(ru.mol)
    assert len(cores) == 1
    assert len(cores[0].n_atoms) == 2
    assert len(cores[0].vinyl_atoms) == 2
    assert not has_dpp_core(parse_repeat_unit(NON_DPP).mol)


def test_decomposition_backbone():
    dec = decompose(parse_repeat_unit(PDPP3T))
    assert dec.n_dpp_cores == 1
    assert dec.backbone_smiles == "*c1ccc(C2=C3C(=O)N(*)C(c4ccc(-c5ccc(*)s5)s4)=C3C(=O)N2*)s1"
    assert len(dec.n_side_chains) == 1
    assert dec.n_side_chains[0].side_chain_A == "*CC(CCCCCC)CCCCCCCC"


def test_side_chain_descriptors():
    od = describe_side_chain("*CC(CCCCCCCC)CCCCCCCCCC")
    assert od.total_carbon_count == 20
    assert od.longest_carbon_chain == 12
    assert od.branching_positions_from_attachment == [2]
    assert od.branching_degree == 1
    assert len(od.branch_arms) == 2

    teg = describe_side_chain("*CCOCCOCCOC")
    assert teg.ether_oxygen_count == 3
    assert teg.alkyl_spacer_length == 2


def test_identity_classification():
    q = compute_features(PDPP3T)
    t_exact = compute_features(PDPP3T)
    t_backbone = compute_features(PDPP3T_TEG)
    # valid DPP with a different flanking unit (phenyl instead of thiophene)
    t_diff_flanking = compute_features(
        "*c1ccc(C2=C3C(=O)N(CC(CC)CCCC)C(c4ccccc4)=C3C(=O)N2CC(CC)CCCC)s1"
    )

    assert classify_identity(q, t_exact).level == "exact_repeat_unit"
    assert classify_identity(q, t_backbone).level == "same_backbone_modified_side_chain"
    assert classify_identity(q, t_diff_flanking).level == "related_dpp_family"


def test_similarity_search_ranks_exact_first():
    q = compute_features(PDPP3T)
    db = [
        compute_features("*c1ccc(C2=C3C(=O)N(CCCCCC)C(c4ccc(-c5ccc(*)s5)s4)=C3C(=O)N2CCCCCC)s1"),
        compute_features(PDPP3T),
        compute_features(PDPP3T_TEG),
    ]
    res = search(q, db, top_k=3)
    assert res[0].identity_level == "exact_repeat_unit"


def test_matched_pairs_found():
    db = [compute_features(PDPP3T), compute_features(PDPP3T_TEG)]
    pairs = find_matched_pairs(db)
    assert any(p.pair_type == "side_chain_change" for p in pairs)
