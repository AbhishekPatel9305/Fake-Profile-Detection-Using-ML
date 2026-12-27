"""Automated tests for feature engineering, inference, and Streamlit UI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    MODEL_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_feature_matrix,
    compute_account_age_days,
    validate_required_columns,
)
from src.predict import (
    load_model_bundle,
    predict_batch,
    predict_single,
    risk_band_from_probability,
)


def test_build_feature_matrix_handles_edge_cases() -> None:
    raw = pd.DataFrame(
        [
            {
                "statuses_count": -5,
                "followers_count": None,
                "friends_count": "not_a_number",
                "favourites_count": 0,
                "listed_count": 0,
            },
            {
                "statuses_count": 1000,
                "followers_count": 500,
                "friends_count": 200,
                "favourites_count": 300,
                "listed_count": 10,
            },
        ]
    )
    features = build_feature_matrix(raw)

    assert list(features.columns) == list(MODEL_FEATURE_COLUMNS)
    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy()).all()
    # Negative/missing raw counts clipped to 0 safely
    assert (features.iloc[0][list(RAW_FEATURE_COLUMNS)] == 0.0).all()
    # Ratios stay bounded and sensible
    assert -1.0 <= features.iloc[1]["network_balance"] <= 1.0
    assert features.iloc[1]["followers_to_friends_ratio"] == pytest.approx(500 / 201)


def test_validate_required_columns_reports_missing() -> None:
    df = pd.DataFrame({"statuses_count": [10], "followers_count": [5]})
    missing = validate_required_columns(df)
    assert missing == ["friends_count", "favourites_count", "listed_count"]


def test_build_feature_matrix_raises_on_missing_columns() -> None:
    df = pd.DataFrame({"statuses_count": [10]})
    with pytest.raises(ValueError, match="Missing required column"):
        build_feature_matrix(df)


def test_compute_account_age_days_supports_twitter_and_iso_formats() -> None:
    df = pd.DataFrame(
        {
            "created_at": [
                "Mon Apr 30 15:08:42 +0000 2012",
                "2024-01-01",
            ]
        }
    )
    ages = compute_account_age_days(df, reference_date=pd.Timestamp("2025-01-01", tz="UTC"))
    assert ages.iloc[0] > 4000
    assert ages.iloc[1] == pytest.approx(366.0, abs=1.0)


def test_risk_band_thresholds() -> None:
    assert risk_band_from_probability(0.05) == "Low risk"
    assert risk_band_from_probability(0.45) == "Moderate risk"
    assert risk_band_from_probability(0.85) == "High risk"


def test_predict_single_genuine_vs_fake_profiles() -> None:
    bundle = load_model_bundle()

    genuine_pred = predict_single(
        bundle,
        statuses_count=2500,
        followers_count=500,
        friends_count=280,
        favourites_count=650,
        listed_count=8,
        account_age_days=1500,
    )
    fake_pred = predict_single(
        bundle,
        statuses_count=30,
        followers_count=16,
        friends_count=420,
        favourites_count=0,
        listed_count=0,
        account_age_days=900,
    )

    assert genuine_pred.label == "Genuine"
    assert genuine_pred.risk_band == "Low risk"
    assert genuine_pred.fake_probability < 0.30
    assert genuine_pred.fake_probability + genuine_pred.genuine_probability == pytest.approx(1.0)
    assert len(genuine_pred.explanations) == len(RAW_FEATURE_COLUMNS)

    assert fake_pred.label == "Fake"
    assert fake_pred.risk_band == "High risk"
    assert fake_pred.fake_probability >= 0.65


def test_language_feature_excluded_from_production_model() -> None:
    bundle = load_model_bundle()
    assert "lang" not in bundle.metadata["features"]
    assert "lang_code" not in bundle.metadata["features"]


def test_predict_batch_preserves_metadata_and_adds_scores() -> None:
    bundle = load_model_bundle()
    batch = pd.DataFrame(
        [
            {"screen_name": "alice", "statuses_count": 2000, "followers_count": 400, "friends_count": 220, "favourites_count": 500, "listed_count": 5},
            {"screen_name": "bot99", "statuses_count": 25, "followers_count": 14, "friends_count": 480, "favourites_count": 0, "listed_count": 0},
        ]
    )
    scored = predict_batch(bundle, batch)

    assert len(scored) == 2
    assert list(scored["screen_name"]) == ["alice", "bot99"]
    assert set(["predicted_label", "fake_probability", "genuine_probability", "risk_band"]).issubset(scored.columns)
    assert scored["predicted_label"].iloc[0] == "Genuine"
    assert scored["predicted_label"].iloc[1] == "Fake"


def test_streamlit_app_renders_all_views_without_exception() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Fake profile detector" in title.value for title in at.title)

    # Switch to Bulk CSV scan
    at.segmented_control(key="active_view").set_value("Bulk CSV scan").run()
    assert not at.exception
    assert any("Bulk CSV profile scan" in sub.value for sub in at.subheader)

    # Switch to Model insights
    at.segmented_control(key="active_view").set_value("Model insights").run()
    assert not at.exception
    assert any("Model performance" in sub.value for sub in at.subheader)
