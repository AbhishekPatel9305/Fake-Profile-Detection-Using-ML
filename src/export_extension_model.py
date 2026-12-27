"""Export the trained universal 3-count Random Forest to JSON for the Chrome extension.

Produces ``extension/model.json`` so the Manifest V3 popup runs exact
scikit-learn predictions completely offline in pure JavaScript (zero server,
zero paid APIs, zero profile data leaving the user's browser).

Usage:
    python -m src.export_extension_model
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from src.features import FEATURE_LABELS, PUBLIC_MODEL_COLUMNS, PUBLIC_RAW_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MODEL_PATH = PROJECT_ROOT / "models" / "public_api_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
OUT_PATH = PROJECT_ROOT / "extension" / "model.json"


def _serialize_tree(tree_estimator, fake_class_index: int) -> dict:
    t = tree_estimator.tree_
    # Probability of class 0 (Fake) at each leaf/node
    values = t.value[:, 0, :]
    totals = np.maximum(values.sum(axis=1), 1e-12)
    fake_probs = values[:, fake_class_index] / totals

    return {
        "feature": [int(f) for f in t.feature],
        "threshold": [round(float(th), 6) for th in t.threshold],
        "left": [int(x) for x in t.children_left],
        "right": [int(x) for x in t.children_right],
        "prob": [round(float(p), 5) for p in fake_probs],
    }


def export_model() -> Path:
    pipeline = joblib.load(PUBLIC_MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    rf = pipeline.named_steps["model"]
    classes = list(rf.classes_)
    fake_idx = classes.index(0)

    ref_stats = metadata.get("feature_reference_stats", {})
    medians = {
        col: {
            "label": FEATURE_LABELS.get(col, col),
            "genuine_median": float(ref_stats.get(col, {}).get("genuine_median", 0.0)),
            "fake_median": float(ref_stats.get(col, {}).get("fake_median", 0.0)),
        }
        for col in PUBLIC_RAW_COLUMNS
    }

    payload = {
        "model_name": "Universal 3-count Random Forest",
        "features": list(PUBLIC_MODEL_COLUMNS),
        "raw_features": list(PUBLIC_RAW_COLUMNS),
        "n_trees": len(rf.estimators_),
        "metrics": metadata.get("public_api_model", {}),
        "medians": medians,
        "trees": [_serialize_tree(est, fake_idx) for est in rf.estimators_],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Compact separators keep model.json lightweight for instant extension popup load
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Exported {len(rf.estimators_)} trees to {OUT_PATH} ({size_kb:.1f} KB)")
    return OUT_PATH


if __name__ == "__main__":
    export_model()
