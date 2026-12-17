# DPP Structure Engine

Compare diketopyrrolopyrrole polymer repeat units with RDKit. Inspect the backbone and each N-substituent separately before grouping materials for a transport study.

![Backbone and side-chain comparison](results/variant.svg)

## Reproduce the comparison

From a checkout with Python 3.10+ and a fresh output directory:

```sh
python -m pip install -r requirements.txt
python run.py pair.json rerun
python -m dpp_engine.cli --help
```

| Pair | Expected identity | Evidence |
| --- | --- | --- |
| A against itself | `exact_repeat_unit` | [Log](results/control.txt) · [Drawing](results/control.svg) |
| A against B | `same_backbone_modified_side_chain` | [Log](results/variant.txt) · [Drawing](results/variant.svg) |

In [the example](pair.json), A carries two C16 substituents. Shortening one arm by two carbons gives B, with C16 and C14 substituents. Both branch at position 2. B is a constructed control with no experimental properties assigned.

## Use your own structures

Supply a JSON array of two explicit repeat-unit SMILES with attachment points. Keep track of the monomer orientation and inspect ambiguous linkages manually. Matching the stripped backbone does not establish periodic equivalence or a shared experimental sample.

The [Skill](SKILL.md) runs without a database. The optional search and local workbench commands require a populated local Atlas. Source papers, privately curated records and image recognition are outside this example. Install optional dependencies with `python -m pip install -e ".[web,dev]"` and run `python -m pytest tests`.

## Acknowledgements

Development was supported by the Bohrium platform.
