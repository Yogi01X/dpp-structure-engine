"""Command-line interface for the DPP Structure Engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from . import DEFAULT_ATLAS_DIR, INPUT_SNAPSHOT_DIR
from .chem.features import compute_features
from .chem.similarity import search, DEFAULT_WEIGHTS
from .chem.explain import explain_difference, render_comparison_svg
from .chem.sidechain import describe_side_chain
from .pipeline import ingest, load_database_features, reconstruct_features, DEFAULT_DB_PATH
from .data.atlas_loader import AtlasDB
from .data.storage import EngineDB


def _cmd_snapshot(args):
    from .data.snapshot import snapshot

    m = snapshot(Path(args.atlas), INPUT_SNAPSHOT_DIR)
    print(json.dumps(m.get("summary", {}), indent=2))
    print(f"manifest: {INPUT_SNAPSHOT_DIR / 'manifest.json'}")


def _cmd_ingest(args):
    summary = ingest(Path(args.atlas), Path(args.db))
    print(json.dumps(summary, indent=2))


def _cmd_decompose(args):
    feats = compute_features(args.smiles)
    if feats is None:
        print("ERROR: could not parse SMILES", file=sys.stderr)
        return 1
    out = {
        "canonical": feats.canonical,
        "backbone": feats.backbone,
        "n_dpp_cores": feats.n_dpp_cores,
        "flanking_units": list(feats.flanking),
        "n_side_chains": [
            {"dpp": i, "A": a, "B": b} for i, (a, b) in enumerate(feats.n_side_chains)
        ],
        "other_side_chains": feats.other_side_chains,
        "architecture": feats.architecture,
        "repeat_symmetry": feats.repeat_symmetry,
        "n_connection_points": feats.n_connection_points,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _cmd_query(args):
    query = compute_features(args.smiles)
    if query is None:
        print("ERROR: could not parse query SMILES", file=sys.stderr)
        return 1

    weights = dict(DEFAULT_WEIGHTS)
    if args.weights:
        weights.update(json.loads(args.weights))

    db = load_database_features(Path(args.db))
    results = search(query, db, weights=weights, top_k=args.top_k)

    print(f"query: {query.canonical}")
    print(f"backbone: {query.backbone}")
    print(f"DPP cores: {query.n_dpp_cores}; connection points: {query.n_connection_points}")
    print("-" * 78)
    for i, r in enumerate(results, 1):
        t = r.target
        print(
            f"{i:2d}. {t.canonical_name or t.structure_id:32s} "
            f"score={r.score:.4f}  {r.identity_level}"
        )
        print(f"    components: {r.components}")
        if r.reasons:
            print(f"    reasons: {'; '.join(r.reasons[:3])}")
    return 0


def _cmd_compare(args):
    """Compare two SMILES with atom-level diff and optional SVG."""
    a = compute_features(args.smiles_a)
    b = compute_features(args.smiles_b)
    if a is None or b is None:
        print("ERROR: could not parse one of the SMILES", file=sys.stderr)
        return 1
    exp = explain_difference(a, b)
    print("identity:", exp.identity_level)
    print("shared_backbone:", exp.shared_backbone)
    print("side_chain_diffs:")
    for d in exp.side_chain_diffs:
        print("  -", d)
    print("reasons:")
    for r in exp.reasons:
        print("  -", r)
    if args.svg:
        svg = render_comparison_svg(a, b)
        out = Path(args.svg)
        out.write_text(svg, encoding="utf-8")
        print(f"SVG written to {out}")
    return 0


def _cmd_properties(args):
    """Query the snapshot atlas for a material's measurements by SMILES or id."""
    ident = args.material_or_smiles
    material_id = None
    if ident.startswith("mat_") or ":" in ident:
        material_id = ident
    else:
        feats = compute_features(ident)
        if feats:
            # find matching material by canonical name lookup in engine db
            with EngineDB(Path(args.db)) as db:
                rec = db.record_by_canonical(feats.canonical)
                if rec:
                    material_id = rec["material_id"]
        if not material_id:
            print("ERROR: could not resolve a material from the input", file=sys.stderr)
            return 1

    atlas_sqlite = Path(args.atlas_sqlite) if args.atlas_sqlite else (
        INPUT_SNAPSHOT_DIR / "data" / "atlas.sqlite"
    )
    if not atlas_sqlite.exists():
        atlas_sqlite = Path(args.atlas) / "data" / "atlas.sqlite"

    with AtlasDB(atlas_sqlite) as atlas:
        table = atlas.measurements_property_table(material_id)
        print(f"material: {material_id}")
        print(f"properties: {len(table)} types, {sum(len(v) for v in table.values())} measurements")
        for prop, rows in sorted(table.items()):
            vals = []
            for r in rows:
                v = r["value_numeric"]
                u = r.get("unit_normalized") or r.get("unit") or ""
                t = r.get("temperature_K")
                vals.append(f"{v} {u}" + (f" @{t}K" if t else ""))
            print(f"  {prop:28s}: " + "; ".join(vals[:6]))
    return 0


def _cmd_evidence(args):
    with EngineDB(Path(args.db)) as db:
        rec = db.record(args.structure_id)
    if not rec:
        print("ERROR: unknown structure_id", file=sys.stderr)
        return 1
    prov = json.loads(rec["provenance_json"]) if rec.get("provenance_json") else {}
    print(json.dumps(prov, indent=2, ensure_ascii=False))
    return 0


def _cmd_export(args):
    with EngineDB(Path(args.db)) as db:
        recs = db.all_records()
    if args.format == "jsonl":
        import io

        lines = []
        for r in recs:
            lines.append(json.dumps(r, ensure_ascii=False))
        out = args.out or "bohrium/export/structures.jsonl"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif args.format == "csv":
        import csv

        out = args.out or "bohrium/export/structures.csv"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        keys = [
            "structure_id", "material_id", "canonical_name", "doi", "smiles",
            "canonical", "backbone", "n_dpp_cores", "architecture",
            "repeat_symmetry", "n_connection_points",
        ]
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in recs:
                w.writerow(r)
    else:
        print("ERROR: unknown export format", file=sys.stderr)
        return 1
    print(f"exported {len(recs)} records to {out}")
    return 0


def _cmd_benchmark(args):
    from .benchmark import run_benchmark
    from .data.atlas_loader import load_structures

    structures_json = Path(args.atlas) / "curation" / "structures.json"
    if not structures_json.exists():
        structures_json = INPUT_SNAPSHOT_DIR / "curation" / "structures.json"
    structures = load_structures(structures_json)
    result = run_benchmark(structures, Path(args.db))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"metrics": result.metrics, "details": result.details}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(result.metrics, indent=2))
    print(f"full results: {out}")
    return 0


def _cmd_analysis(args):
    from .analysis import run_mmp_analysis

    atlas_sqlite = Path(args.atlas_sqlite)
    if not atlas_sqlite.exists():
        alt = INPUT_SNAPSHOT_DIR / "data" / "atlas.sqlite"
        if alt.exists():
            atlas_sqlite = alt
    result = run_mmp_analysis(Path(args.db), atlas_sqlite)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("matched pairs:", result["n_pairs"])
    # print a few side-chain-change pairs with property data
    for e in result["groups"]["side_chain_change"][:8]:
        print(f"  {e['A']} <-> {e['B']}")
        if e.get("A_properties") or e.get("B_properties"):
            print(f"    A props: {e.get('A_properties')}")
            print(f"    B props: {e.get('B_properties')}")
    print(f"full results: {out}")
    return 0


def _cmd_workbench(args):
    import sys as _sys
    from pathlib import Path as _P

    _sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
    from workbench.app import create_app

    app = create_app(Path(args.db), Path(args.atlas))
    print(f"workbench: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="dpp", description="DPP Structure Engine CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("snapshot", help="copy read-only inputs + checksum manifest")
    p.add_argument("--atlas", default=str(DEFAULT_ATLAS_DIR))
    p.set_defaults(func=_cmd_snapshot)

    p = sub.add_parser("ingest", help="compute features and build the engine DB")
    p.add_argument("--atlas", default=str(DEFAULT_ATLAS_DIR))
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("decompose", help="decompose a DPP SMILES")
    p.add_argument("smiles")
    p.set_defaults(func=_cmd_decompose)

    p = sub.add_parser("query", help="similarity search by SMILES")
    p.add_argument("smiles")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--weights", default=None, help="JSON dict overriding weights")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.set_defaults(func=_cmd_query)

    p = sub.add_parser("compare", help="compare two SMILES with atom-level diff")
    p.add_argument("smiles_a")
    p.add_argument("smiles_b")
    p.add_argument("--svg", default=None, help="write comparison SVG to this path")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("properties", help="property table for a material")
    p.add_argument("material_or_smiles")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.add_argument("--atlas", default=str(DEFAULT_ATLAS_DIR))
    p.add_argument("--atlas-sqlite", default=None)
    p.set_defaults(func=_cmd_properties)

    p = sub.add_parser("evidence", help="show source evidence for a structure")
    p.add_argument("structure_id")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.set_defaults(func=_cmd_evidence)

    p = sub.add_parser("export", help="export structures as JSONL/CSV")
    p.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    p.add_argument("--out", default=None)
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("benchmark", help="run the independent benchmark/audit")
    p.add_argument("--atlas", default=str(DEFAULT_ATLAS_DIR))
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.add_argument("--out", default=str(DEFAULT_DB_PATH.parent / "benchmark" / "benchmark_results.json"))
    p.set_defaults(func=_cmd_benchmark)

    p = sub.add_parser("analysis", help="matched-material-pair + property analysis")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.add_argument("--atlas-sqlite", default=str(INPUT_SNAPSHOT_DIR / "data" / "atlas.sqlite"))
    p.add_argument("--out", default=str(DEFAULT_DB_PATH.parent / "analysis" / "mmp_analysis.json"))
    p.set_defaults(func=_cmd_analysis)

    p = sub.add_parser("workbench", help="start the local web workbench")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p.add_argument("--atlas", default=str(DEFAULT_ATLAS_DIR))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.set_defaults(func=_cmd_workbench)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
