"""DPP Structure Engine -- local web workbench.

Run with ``python -m dpp_engine.cli workbench`` (or ``flask --app
workbench.app run``).  The workbench is read-only with respect to the source
atlas; all reviews are written to the engine's own SQLite store.
"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from dpp_engine import DEFAULT_ATLAS_DIR, INPUT_SNAPSHOT_DIR
from dpp_engine.chem.features import compute_features
from dpp_engine.chem.similarity import search, DEFAULT_WEIGHTS
from dpp_engine.chem.explain import explain_difference, render_comparison_svg
from dpp_engine.chem.sidechain import describe_side_chain, descriptors_to_dict
from dpp_engine.pipeline import load_database_features, DEFAULT_DB_PATH
from dpp_engine.data.atlas_loader import AtlasDB
from dpp_engine.data.storage import EngineDB


def create_app(db_path: Path = DEFAULT_DB_PATH, atlas_dir: Path = DEFAULT_ATLAS_DIR):
    app = Flask(__name__, template_folder="templates")

    # Engine database (read-write for reviews only).
    app.config["ENGINE_DB"] = EngineDB(db_path)

    # Pre-loaded searchable features.
    app.config["FEATURES"] = load_database_features(db_path)

    # Read-only atlas.
    atlas_sqlite = INPUT_SNAPSHOT_DIR / "data" / "atlas.sqlite"
    if not atlas_sqlite.exists():
        atlas_sqlite = atlas_dir / "data" / "atlas.sqlite"
    app.config["ATLAS"] = AtlasDB(atlas_sqlite) if atlas_sqlite.exists() else None

    @app.teardown_appcontext
    def _teardown(_exc):
        pass

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/decompose")
    def decompose():
        data = request.get_json(force=True)
        feats = compute_features(data.get("smiles", ""))
        if feats is None:
            return jsonify({"error": "could not parse SMILES"}), 400
        sc = []
        for i, (a, b) in enumerate(feats.n_side_chains):
            sc.append(
                {
                    "dpp_index": i,
                    "A": a,
                    "A_descriptors": descriptors_to_dict(describe_side_chain(a)) if a else None,
                    "B": b,
                    "B_descriptors": descriptors_to_dict(describe_side_chain(b)) if b else None,
                }
            )
        return jsonify(
            {
                "canonical": feats.canonical,
                "backbone": feats.backbone,
                "n_dpp_cores": feats.n_dpp_cores,
                "flanking_units": list(feats.flanking),
                "other_side_chains": feats.other_side_chains,
                "n_side_chains": sc,
                "architecture": feats.architecture,
                "repeat_symmetry": feats.repeat_symmetry,
                "n_connection_points": feats.n_connection_points,
            }
        )

    @app.post("/api/search")
    def search_api():
        data = request.get_json(force=True)
        feats = compute_features(data.get("smiles", ""))
        if feats is None:
            return jsonify({"error": "could not parse query SMILES"}), 400
        weights = dict(DEFAULT_WEIGHTS)
        weights.update(data.get("weights") or {})
        top_k = int(data.get("top_k", 10))
        results = search(feats, app.config["FEATURES"], weights=weights, top_k=top_k)
        return jsonify(
            {
                "query": {"canonical": feats.canonical, "backbone": feats.backbone},
                "weights": weights,
                "results": [
                    {
                        "structure_id": r.target.structure_id,
                        "material_id": r.target.material_id,
                        "name": r.target.canonical_name,
                        "doi": r.target.doi,
                        "canonical": r.target.canonical,
                        "backbone": r.target.backbone,
                        "score": r.score,
                        "identity_level": r.identity_level,
                        "components": r.components,
                        "reasons": r.reasons,
                    }
                    for r in results
                ],
            }
        )

    @app.post("/api/compare")
    def compare_api():
        data = request.get_json(force=True)
        a = compute_features(data.get("smiles_a", ""))
        b = compute_features(data.get("smiles_b", ""))
        if a is None or b is None:
            return jsonify({"error": "could not parse one of the SMILES"}), 400
        exp = explain_difference(a, b)
        svg = render_comparison_svg(a, b)
        return jsonify(
            {
                "identity_level": exp.identity_level,
                "shared_backbone": exp.shared_backbone,
                "side_chain_diffs": exp.side_chain_diffs,
                "reasons": exp.reasons,
                "svg": svg,
            }
        )

    @app.get("/api/properties/<material_id>")
    def properties(material_id):
        atlas: AtlasDB = app.config["ATLAS"]
        if atlas is None:
            return jsonify({"error": "atlas not available"}), 503
        table = atlas.measurements_property_table(material_id)
        out = {}
        for prop, rows in table.items():
            out[prop] = [
                {
                    "value": r["value_numeric"],
                    "unit": r.get("unit_normalized") or r.get("unit"),
                    "temperature_K": r.get("temperature_K"),
                    "method": r.get("measurement_method"),
                    "preparation": r.get("sample_preparation"),
                    "dopant": r.get("dopant_and_concentration"),
                    "quality": r.get("quality"),
                    "evidence_level": r.get("evidence_level"),
                }
                for r in rows
            ]
        return jsonify({"material_id": material_id, "properties": out})

    @app.get("/api/evidence/<structure_id>")
    def evidence(structure_id):
        db: EngineDB = app.config["ENGINE_DB"]
        rec = db.record(structure_id)
        if not rec:
            return jsonify({"error": "unknown structure"}), 404
        prov = json.loads(rec["provenance_json"]) if rec.get("provenance_json") else {}
        review = db.review(structure_id)
        return jsonify(
            {
                "structure_id": structure_id,
                "canonical_name": rec["canonical_name"],
                "material_id": rec["material_id"],
                "doi": rec["doi"],
                "smiles": rec["smiles"],
                "canonical": rec["canonical"],
                "backbone": rec["backbone"],
                "review": review,
                "provenance": prov,
            }
        )

    @app.get("/api/structures")
    def structures():
        db: EngineDB = app.config["ENGINE_DB"]
        recs = db.all_records()
        reviews = {r["structure_id"]: r for r in db.reviews()}
        return jsonify(
            [
                {
                    "structure_id": r["structure_id"],
                    "name": r["canonical_name"],
                    "material_id": r["material_id"],
                    "doi": r["doi"],
                    "backbone": r["backbone"],
                    "n_dpp_cores": r["n_dpp_cores"],
                    "review": reviews.get(r["structure_id"]),
                }
                for r in recs
            ]
        )

    @app.post("/api/review")
    def review():
        data = request.get_json(force=True)
        sid = data.get("structure_id")
        action = data.get("action")
        if not sid or action not in ("confirm", "correct", "reject"):
            return jsonify({"error": "invalid review"}), 400
        db: EngineDB = app.config["ENGINE_DB"]
        db.upsert_review(
            sid, action, data.get("note", ""), data.get("corrected_smiles", "")
        )
        return jsonify({"ok": True, "review": db.review(sid)})

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
