---
name: dpp-compare
description: Compare two explicit DPP repeat-unit SMILES and identify side-chain substitutions. Do not assign image-only or ambiguous polymers.
---
Work from the skill directory with Python and RDKit. Read README.md for the test and limitations. Use pair.json for the reference run, or save two user-supplied SMILES as a JSON array of strings in a new file. Do not infer unspecified atoms. Run python run.py pair.json rerun with the selected input and a fresh output directory. Check both text logs and SVGs. Report identity level, backbone, side-chain counts, changes and uncertainty. Treat the first pair as a self-control. Do not claim periodic equivalence or infer experimental properties.
