"""Shared dataset loading, validation, and feature engineering utilities.

All features used by the production model are deliberately language-agnostic
and platform-portable so the model cannot rely on dataset collection shortcuts
(such as ``lang`` being predominantly Italian for genuine accounts and English
for fake accounts in the classic MIB Twitter dataset).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

RAW_FEATURE_COLUMNS: tuple[str, ...] = (
    "statuses_count",
    "followers_count",
    "friends_count",
    "favourites_count",
    "listed_count",
)

ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    "followers_to_friends_ratio",
    "favourites_to_statuses_ratio",
    "statuses_per_follower",
    "listed_to_followers_ratio",
    "network_balance",
)

MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    *RAW_FEATURE_COLUMNS,
    *ENGINEERED_FEATURE_COLUMNS,
)

# Universal 3-count subset available across almost all public social APIs
# (Bluesky, Mastodon, X basic counts, Instagram/TikTok headers) without
# penalizing platforms that do not expose likes-given or listed counts.
PUBLIC_RAW_COLUMNS: tuple[str, ...] = (
    "statuses_count",
    "followers_count",
    "friends_count",
)

PUBLIC_ENGINEERED_COLUMNS: tuple[str, ...] = (
    "followers_to_friends_ratio",
    "statuses_per_follower",
    "network_balance",
)

PUBLIC_MODEL_COLUMNS: tuple[str, ...] = (
    *PUBLIC_RAW_COLUMNS,
    *PUBLIC_ENGINEERED_COLUMNS,
)

FEATURE_LABELS: dict[str, str] = {
    "statuses_count": "Total posts / tweets",
    "followers_count": "Followers",
    "friends_count": "Following",
    "favourites_count": "Likes / favourites",
    "listed_count": "Listed count",
    "followers_to_friends_ratio": "Followers-to-following ratio",
    "favourites_to_statuses_ratio": "Likes-to-posts ratio",
    "statuses_per_follower": "Posts per follower",
    "listed_to_followers_ratio": "Listed-to-followers ratio",
    "network_balance": "Follower-following balance",
}

OPTIONAL_CONTEXT_COLUMNS: tuple[str, ...] = ("screen_name", "name", "lang", "created_at", "updated")


def load_labeled_dataset(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load genuine (``users.csv``) and fake (``fusers.csv``) profile CSV files.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        Combined raw profile dataframe and binary label series where
        ``1`` = Genuine and ``0`` = Fake.
    """
    genuine_path = data_dir / "users.csv"
    fake_path = data_dir / "fusers.csv"

    if not genuine_path.exists():
        raise FileNotFoundError(f"Genuine users dataset not found: {genuine_path}")
    if not fake_path.exists():
        raise FileNotFoundError(f"Fake users dataset not found: {fake_path}")

    genuine_df = pd.read_csv(genuine_path, encoding="utf-8-sig")
    fake_df = pd.read_csv(fake_path, encoding="utf-8-sig")

    combined = pd.concat([genuine_df, fake_df], ignore_index=True)
    # Explicitly align labels to concatenation order: [genuine..., fake...]
    labels = pd.Series(
        [1] * len(genuine_df) + [0] * len(fake_df),
        name="is_genuine",
        dtype=int,
    )
    return combined, labels


def validate_required_columns(df: pd.DataFrame, required: Iterable[str] = RAW_FEATURE_COLUMNS) -> list[str]:
    """Return any missing required feature column names."""
    return [col for col in required if col not in df.columns]


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw counts and compute language-agnostic behavioral features.

    Negative values are clipped to ``0`` and missing/non-numeric values default
    to ``0`` so inference remains robust on messy real-world CSV exports.
    """
    missing = validate_required_columns(df, RAW_FEATURE_COLUMNS)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    raw: dict[str, pd.Series] = {}
    for col in RAW_FEATURE_COLUMNS:
        numeric = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
        raw[col] = numeric.astype(float)

    statuses = raw["statuses_count"]
    followers = raw["followers_count"]
    friends = raw["friends_count"]
    favourites = raw["favourites_count"]
    listed = raw["listed_count"]

    features = pd.DataFrame(
        {
            "statuses_count": statuses,
            "followers_count": followers,
            "friends_count": friends,
            "favourites_count": favourites,
            "listed_count": listed,
            "followers_to_friends_ratio": followers / (friends + 1.0),
            "favourites_to_statuses_ratio": favourites / (statuses + 1.0),
            "statuses_per_follower": statuses / (followers + 1.0),
            "listed_to_followers_ratio": listed / (followers + 1.0),
            "network_balance": (followers - friends) / (followers + friends + 1.0),
        },
        index=df.index,
    )
    return features[list(MODEL_FEATURE_COLUMNS)].astype(float)


def build_public_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the universal 6-feature matrix from 3 core public counts.

    Used when scoring live profiles fetched from public APIs (Bluesky, Mastodon,
    X basic metrics) or quick manual checks for Instagram/TikTok where
    ``favourites_count`` and ``listed_count`` are not publicly exposed.
    """
    missing = validate_required_columns(df, PUBLIC_RAW_COLUMNS)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    raw: dict[str, pd.Series] = {}
    for col in PUBLIC_RAW_COLUMNS:
        numeric = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
        raw[col] = numeric.astype(float)

    statuses = raw["statuses_count"]
    followers = raw["followers_count"]
    friends = raw["friends_count"]

    features = pd.DataFrame(
        {
            "statuses_count": statuses,
            "followers_count": followers,
            "friends_count": friends,
            "followers_to_friends_ratio": followers / (friends + 1.0),
            "statuses_per_follower": statuses / (followers + 1.0),
            "network_balance": (followers - friends) / (followers + friends + 1.0),
        },
        index=df.index,
    )
    return features[list(PUBLIC_MODEL_COLUMNS)].astype(float)


def compute_account_age_days(df: pd.DataFrame, reference_date: pd.Timestamp | None = None) -> pd.Series:
    """Compute account age in days from ``created_at`` when available."""
    if "created_at" not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)

    created = pd.to_datetime(
        df["created_at"],
        errors="coerce",
        utc=True,
        format="%a %b %d %H:%M:%S %z %Y",
    )
    # Fallback flexible parsing for user-uploaded CSVs using ISO dates
    fallback_mask = created.isna() & df["created_at"].notna()
    if fallback_mask.any():
        created.loc[fallback_mask] = pd.to_datetime(
            df.loc[fallback_mask, "created_at"],
            errors="coerce",
            utc=True,
        )

    if reference_date is not None:
        ref = pd.Timestamp(reference_date)
        if ref.tzinfo is None:
            ref = ref.tz_localize("UTC")
        ref_series = pd.Series(ref, index=df.index)
    elif "updated" in df.columns:
        ref_series = pd.to_datetime(df["updated"], errors="coerce", utc=True)
        now = pd.Timestamp.now(tz="UTC")
        ref_series = ref_series.fillna(now)
    else:
        ref_series = pd.Series(pd.Timestamp.now(tz="UTC"), index=df.index)

    age_days = (ref_series - created).dt.total_seconds() / 86400.0
    return age_days.clip(lower=1.0)


def log1p_clip(values: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Safe non-negative log1p transform for linear ML pipelines."""
    arr = np.asarray(values, dtype=float)
    # network_balance can be in [-1, 1]; apply signed log1p so negatives stay finite.
    return np.sign(arr) * np.log1p(np.abs(arr))
