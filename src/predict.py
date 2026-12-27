"""Reusable inference and counterfactual explanation helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import (
    FEATURE_LABELS,
    PUBLIC_RAW_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_feature_matrix,
    build_public_feature_matrix,
    compute_account_age_days,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_PUBLIC_MODEL_PATH = PROJECT_ROOT / "models" / "public_api_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

RISK_LOW_THRESHOLD = 0.30
RISK_HIGH_THRESHOLD = 0.65


@dataclass(frozen=True)
class ModelBundle:
    """Loaded model pipeline alongside its evaluation and reference metadata."""

    pipeline: Any
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ProfilePrediction:
    """Prediction summary and human-readable explanation for one account."""

    label: str
    risk_band: str
    fake_probability: float
    genuine_probability: float
    confidence: float
    input_values: dict[str, float]
    derived_metrics: dict[str, float]
    explanations: list[dict[str, Any]]
    advisory_notes: list[str]


def risk_band_from_probability(fake_probability: float) -> str:
    """Map a fake-account probability to a human-friendly risk tier."""
    if fake_probability >= RISK_HIGH_THRESHOLD:
        return "High risk"
    if fake_probability >= RISK_LOW_THRESHOLD:
        return "Moderate risk"
    return "Low risk"


def load_model_bundle(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> ModelBundle:
    """Load the persisted scikit-learn pipeline and metadata JSON."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m src.train` first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {metadata_path}. Run `python -m src.train` first."
        )

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return ModelBundle(pipeline=pipeline, metadata=metadata)


def load_public_model_bundle(
    model_path: Path = DEFAULT_PUBLIC_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> ModelBundle:
    """Load the universal 3-count (Public API) pipeline and metadata JSON."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Public API model not found at {model_path}. Run `python -m src.train` first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {metadata_path}. Run `python -m src.train` first."
        )

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return ModelBundle(pipeline=pipeline, metadata=metadata)


def _predict_fake_proba(bundle: ModelBundle, feature_matrix: pd.DataFrame) -> np.ndarray:
    """Return P(Fake) = P(class == 0) from the trained classifier pipeline."""
    classes = list(bundle.pipeline.classes_)
    fake_idx = classes.index(0)
    return bundle.pipeline.predict_proba(feature_matrix)[:, fake_idx]


def explain_profile(
    bundle: ModelBundle,
    raw_input: dict[str, float],
    base_fake_prob: float,
) -> list[dict[str, Any]]:
    """Compute single-feature counterfactual impact relative to genuine medians.

    For each raw input field, we substitute the genuine-account median from the
    training set, re-compute derived ratios, and measure how much ``P(Fake)``
    changes. A positive ``delta_pp`` means this feature is currently *pushing*
    the fake probability **up** relative to a typical genuine profile.
    """
    ref_stats = bundle.metadata.get("feature_reference_stats", {})
    rows: list[dict[str, Any]] = []

    for col in RAW_FEATURE_COLUMNS:
        stats = ref_stats.get(col, {})
        genuine_median = float(stats.get("genuine_median", 0.0))
        fake_median = float(stats.get("fake_median", 0.0))
        current_value = float(raw_input[col])

        perturbed = dict(raw_input)
        perturbed[col] = genuine_median
        perturbed_df = build_feature_matrix(pd.DataFrame([perturbed]))
        perturbed_fake_prob = float(_predict_fake_proba(bundle, perturbed_df)[0])

        # Positive delta means the user's current value increases fake risk
        # compared to having a typical genuine value for that feature.
        risk_contribution = (base_fake_prob - perturbed_fake_prob) * 100.0

        if risk_contribution >= 1.5:
            direction = "Raises fake risk"
        elif risk_contribution <= -1.5:
            direction = "Supports genuine"
        else:
            direction = "Neutral"

        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": current_value,
                "genuine_median": genuine_median,
                "fake_median": fake_median,
                "impact_pp": round(risk_contribution, 2),
                "direction": direction,
            }
        )

    rows.sort(key=lambda item: abs(item["impact_pp"]), reverse=True)
    return rows


def _build_advisory_notes(
    raw_input: dict[str, float],
    derived: dict[str, float],
    account_age_days: float | None,
) -> list[str]:
    """Generate concise, factual profile-context notes (separate from ML score)."""
    notes: list[str] = []

    followers = raw_input["followers_count"]
    friends = raw_input["friends_count"]
    statuses = raw_input["statuses_count"]
    favourites = raw_input["favourites_count"]

    if friends > 100 and followers < friends * 0.15:
        notes.append(
            f"Following {int(friends):,} accounts with only {int(followers):,} followers "
            f"(ratio {derived['followers_to_friends_ratio']:.2f}) is common in follow-for-follow or bot accounts."
        )
    if statuses > 0 and favourites == 0:
        notes.append(
            "Zero likes/favourites despite posting activity often signals automated or low-engagement behavior."
        )
    if account_age_days is not None and account_age_days > 0:
        posts_per_day = statuses / account_age_days
        if posts_per_day > 50:
            notes.append(
                f"High posting rate (~{posts_per_day:.1f} posts/day over {int(account_age_days):,} days) — verify if automated."
            )
        elif account_age_days < 30 and statuses == 0 and friends > 100:
            notes.append(
                "Very new account with zero posts and high following count — monitor closely."
            )

    if not notes:
        notes.append("No extreme heuristic anomalies detected outside the ML score.")

    return notes


def predict_single(
    bundle: ModelBundle,
    *,
    statuses_count: float,
    followers_count: float,
    friends_count: float,
    favourites_count: float,
    listed_count: float = 0.0,
    account_age_days: float | None = None,
) -> ProfilePrediction:
    """Predict fake-profile probability and explain a single account."""
    raw_input = {
        "statuses_count": max(0.0, float(statuses_count)),
        "followers_count": max(0.0, float(followers_count)),
        "friends_count": max(0.0, float(friends_count)),
        "favourites_count": max(0.0, float(favourites_count)),
        "listed_count": max(0.0, float(listed_count)),
    }

    features_df = build_feature_matrix(pd.DataFrame([raw_input]))
    fake_prob = float(_predict_fake_proba(bundle, features_df)[0])
    genuine_prob = 1.0 - fake_prob
    label = "Fake" if fake_prob >= 0.5 else "Genuine"
    risk_band = risk_band_from_probability(fake_prob)
    confidence = max(fake_prob, genuine_prob)

    derived = {
        col: float(features_df.iloc[0][col])
        for col in features_df.columns
        if col not in RAW_FEATURE_COLUMNS
    }
    if account_age_days is not None and account_age_days > 0:
        derived["posts_per_day"] = raw_input["statuses_count"] / account_age_days
        derived["followers_per_day"] = raw_input["followers_count"] / account_age_days

    explanations = explain_profile(bundle, raw_input, fake_prob)
    advisory_notes = _build_advisory_notes(raw_input, derived, account_age_days)

    return ProfilePrediction(
        label=label,
        risk_band=risk_band,
        fake_probability=fake_prob,
        genuine_probability=genuine_prob,
        confidence=confidence,
        input_values=raw_input,
        derived_metrics=derived,
        explanations=explanations,
        advisory_notes=advisory_notes,
    )


def explain_public_profile(
    bundle: ModelBundle,
    raw_input: dict[str, float],
    base_fake_prob: float,
) -> list[dict[str, Any]]:
    """Counterfactual impact analysis for the universal 3-count Public API model."""
    ref_stats = bundle.metadata.get("feature_reference_stats", {})
    rows: list[dict[str, Any]] = []

    for col in PUBLIC_RAW_COLUMNS:
        stats = ref_stats.get(col, {})
        genuine_median = float(stats.get("genuine_median", 0.0))
        fake_median = float(stats.get("fake_median", 0.0))
        current_value = float(raw_input[col])

        perturbed = dict(raw_input)
        perturbed[col] = genuine_median
        perturbed_df = build_public_feature_matrix(pd.DataFrame([perturbed]))
        perturbed_fake_prob = float(_predict_fake_proba(bundle, perturbed_df)[0])
        risk_contribution = (base_fake_prob - perturbed_fake_prob) * 100.0

        if risk_contribution >= 1.5:
            direction = "Raises fake risk"
        elif risk_contribution <= -1.5:
            direction = "Supports genuine"
        else:
            direction = "Neutral"

        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": current_value,
                "genuine_median": genuine_median,
                "fake_median": fake_median,
                "impact_pp": round(risk_contribution, 2),
                "direction": direction,
            }
        )

    rows.sort(key=lambda item: abs(item["impact_pp"]), reverse=True)
    return rows


def predict_public_single(
    bundle: ModelBundle,
    *,
    statuses_count: float,
    followers_count: float,
    friends_count: float,
    account_age_days: float | None = None,
) -> ProfilePrediction:
    """Score a profile using only the 3 universal public counts (no likes/listed penalty)."""
    raw_input = {
        "statuses_count": max(0.0, float(statuses_count)),
        "followers_count": max(0.0, float(followers_count)),
        "friends_count": max(0.0, float(friends_count)),
    }

    features_df = build_public_feature_matrix(pd.DataFrame([raw_input]))
    fake_prob = float(_predict_fake_proba(bundle, features_df)[0])
    genuine_prob = 1.0 - fake_prob
    label = "Fake" if fake_prob >= 0.5 else "Genuine"
    risk_band = risk_band_from_probability(fake_prob)
    confidence = max(fake_prob, genuine_prob)

    derived = {
        col: float(features_df.iloc[0][col])
        for col in features_df.columns
        if col not in PUBLIC_RAW_COLUMNS
    }
    if account_age_days is not None and account_age_days > 0:
        derived["posts_per_day"] = raw_input["statuses_count"] / account_age_days
        derived["followers_per_day"] = raw_input["followers_count"] / account_age_days

    explanations = explain_public_profile(bundle, raw_input, fake_prob)
    advisory_notes = _build_advisory_notes(
        {**raw_input, "favourites_count": -1.0},  # skip zero-likes heuristic when unavailable
        derived,
        account_age_days,
    )

    return ProfilePrediction(
        label=label,
        risk_band=risk_band,
        fake_probability=fake_prob,
        genuine_probability=genuine_prob,
        confidence=confidence,
        input_values=raw_input,
        derived_metrics=derived,
        explanations=explanations,
        advisory_notes=advisory_notes,
    )


def predict_batch(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    """Score a dataframe of social media accounts in bulk.

    Preserves original columns (such as ``screen_name`` or ``name``) and appends
    prediction, fake/genuine probability, risk band, and key behavioral ratios.
    """
    features_df = build_feature_matrix(df)
    fake_probs = _predict_fake_proba(bundle, features_df)
    genuine_probs = 1.0 - fake_probs

    result = df.copy()
    result["predicted_label"] = np.where(fake_probs >= 0.5, "Fake", "Genuine")
    result["fake_probability"] = np.round(fake_probs, 4)
    result["genuine_probability"] = np.round(genuine_probs, 4)
    result["risk_band"] = [risk_band_from_probability(float(p)) for p in fake_probs]
    result["followers_to_friends_ratio"] = np.round(
        features_df["followers_to_friends_ratio"], 3
    )
    result["favourites_to_statuses_ratio"] = np.round(
        features_df["favourites_to_statuses_ratio"], 3
    )
    result["network_balance"] = np.round(features_df["network_balance"], 3)

    if "created_at" in df.columns:
        ages = compute_account_age_days(df)
        result["account_age_days"] = np.round(ages, 0)
        result["posts_per_day"] = np.round(
            features_df["statuses_count"] / ages.replace(0, np.nan), 2
        )

    return result
