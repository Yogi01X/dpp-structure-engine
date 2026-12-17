"""Chemistry sub-package: molecular-graph handling, DPP decomposition,
side-chain descriptors, identity and similarity."""

from .repeat_unit import (
    parse_repeat_unit,
    RepeatUnit,
    connection_points,
    canonical_smiles,
)
from .dpp_detect import DPP_CORE_SMARTS, find_dpp_cores, DPPCoreMatch
from .decompose import decompose, Decomposition, DPPSideChains
from .sidechain import describe_side_chain, SideChainDescriptor
from .features import compute_features, StructureFeatures, tanimoto
from .identity import classify_identity, IdentityResult
from .similarity import search, weighted_similarity, SimilarityResult, DEFAULT_WEIGHTS
from .mmp import find_matched_pairs, MatchedPair
from .explain import explain_difference, render_comparison_svg, DifferenceExplanation

__all__ = [
    "parse_repeat_unit",
    "RepeatUnit",
    "connection_points",
    "canonical_smiles",
    "DPP_CORE_SMARTS",
    "find_dpp_cores",
    "DPPCoreMatch",
    "decompose",
    "Decomposition",
    "DPPSideChains",
    "describe_side_chain",
    "SideChainDescriptor",
    "compute_features",
    "StructureFeatures",
    "tanimoto",
    "classify_identity",
    "IdentityResult",
    "search",
    "weighted_similarity",
    "SimilarityResult",
    "DEFAULT_WEIGHTS",
    "find_matched_pairs",
    "MatchedPair",
    "explain_difference",
    "render_comparison_svg",
    "DifferenceExplanation",
]
