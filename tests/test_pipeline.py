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
from unittest.mock import MagicMock

from src.fetcher import (
    evaluate_github_trust_signals,
    fetch_profile_from_url,
    is_safe_public_host,
    parse_profile_url,
)
from src.predict import (
    load_model_bundle,
    load_public_model_bundle,
    predict_batch,
    predict_public_single,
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


def test_parse_profile_urls_all_platforms() -> None:
    bsky = parse_profile_url("https://bsky.app/profile/bsky.app")
    assert bsky.platform == "bluesky" and bsky.live_fetch_supported and bsky.handle == "bsky.app"

    bsky_short = parse_profile_url("alice.bsky.social")
    assert bsky_short.platform == "bluesky" and bsky_short.handle == "alice.bsky.social"

    masto = parse_profile_url("https://mastodon.social/@Gargron")
    assert masto.platform == "mastodon" and masto.live_fetch_supported and masto.host == "mastodon.social"

    masto_short = parse_profile_url("@Gargron@mastodon.social")
    assert masto_short.platform == "mastodon" and masto_short.handle == "@Gargron@mastodon.social"

    gh = parse_profile_url("https://github.com/torvalds")
    assert gh.platform == "github" and gh.live_fetch_supported and gh.handle == "torvalds"

    x = parse_profile_url("https://x.com/openai")
    assert x.platform == "x" and not x.live_fetch_supported and x.handle == "@openai"

    ig = parse_profile_url("https://www.instagram.com/instagram/")
    assert ig.platform == "instagram" and not ig.live_fetch_supported and ig.handle == "@instagram"

    li = parse_profile_url("https://www.linkedin.com/in/example-user/")
    assert li.platform == "linkedin" and not li.live_fetch_supported

    tt = parse_profile_url("https://www.tiktok.com/@creator")
    assert tt.platform == "tiktok" and not tt.live_fetch_supported

    unknown = parse_profile_url("not a url at all")
    assert unknown.platform == "unknown"


def test_ssrf_host_guard_blocks_private_and_loopback_hosts() -> None:
    assert not is_safe_public_host("localhost")
    assert not is_safe_public_host("127.0.0.1")
    assert not is_safe_public_host("169.254.169.254")
    assert not is_safe_public_host("10.0.0.5")
    assert not is_safe_public_host("internal.local")
    assert is_safe_public_host("mastodon.social")
    assert is_safe_public_host("fosstodon.org")


def test_fetch_profile_from_url_bluesky_and_mastodon_mocked() -> None:
    bsky_session = MagicMock()
    bsky_resp = MagicMock(status_code=200)
    bsky_resp.json.return_value = {
        "handle": "bsky.app",
        "displayName": "Bluesky",
        "description": "Official account",
        "postsCount": 600,
        "followersCount": 25000000,
        "followsCount": 12,
        "createdAt": "2023-04-12T00:00:00.000Z",
    }
    bsky_session.get.return_value = bsky_resp

    bsky_profile = fetch_profile_from_url("https://bsky.app/profile/bsky.app", session=bsky_session)
    assert bsky_profile.status == "ok"
    assert bsky_profile.statuses_count == 600
    assert bsky_profile.followers_count == 25000000
    assert bsky_profile.account_age_days is not None and bsky_profile.account_age_days > 100

    masto_session = MagicMock()
    masto_resp = MagicMock(status_code=200)
    masto_resp.json.return_value = {
        "acct": "Gargron",
        "display_name": "Eugen",
        "note": "<p>Founder of <b>Mastodon</b></p>",
        "statuses_count": 70000,
        "followers_count": 300000,
        "following_count": 400,
        "bot": False,
        "created_at": "2016-03-16T00:00:00.000Z",
    }
    masto_session.get.return_value = masto_resp
    masto_profile = fetch_profile_from_url("https://mastodon.social/@Gargron", session=masto_session)
    assert masto_profile.status == "ok"
    assert "Founder of" in masto_profile.bio and "<p>" not in masto_profile.bio

    ig_profile = fetch_profile_from_url("https://www.instagram.com/instagram/")
    assert ig_profile.status == "gated"
    assert ig_profile.parsed.platform == "instagram"
    assert ig_profile.handle == "@instagram"

    ig_reel = parse_profile_url("https://www.instagram.com/reel/ABC123/")
    assert ig_reel.platform == "unknown"


def test_github_trust_signals() -> None:
    gh_session = MagicMock()
    gh_resp = MagicMock(status_code=200)
    gh_resp.json.return_value = {
        "login": "octocat",
        "name": "The Octocat",
        "bio": "Mascot",
        "public_repos": 8,
        "followers": 1000,
        "following": 9,
        "company": "@github",
        "blog": "https://github.blog",
        "location": "San Francisco",
        "created_at": "2011-01-25T18:44:36Z",
    }
    gh_session.get.return_value = gh_resp
    profile = fetch_profile_from_url("https://github.com/octocat", session=gh_session)
    assert profile.status == "ok"
    signals = evaluate_github_trust_signals(profile)
    assert len(signals) == 4
    assert all(s["status"] == "Strong" for s in signals)


def test_predict_public_single_no_likes_penalty() -> None:
    public_bundle = load_public_model_bundle()
    human = predict_public_single(
        public_bundle,
        statuses_count=500,
        followers_count=1200,
        friends_count=300,
        account_age_days=1000,
    )
    bot = predict_public_single(
        public_bundle,
        statuses_count=32,
        followers_count=17,
        friends_count=410,
        account_age_days=950,
    )
    assert human.label == "Genuine" and human.risk_band == "Low risk"
    assert bot.label == "Fake" and bot.risk_band == "High risk"
    assert len(human.explanations) == 3


def test_streamlit_app_renders_all_views_without_exception() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Fake profile detector" in title.value for title in at.title)
    assert any("Analyze a profile from its link" in sub.value for sub in at.subheader)

    # Check manually (both Full 5-count and Quick 3-count modes)
    at.segmented_control(key="active_view").set_value("Check manually").run()
    assert not at.exception
    assert any("Check a profile manually" in sub.value for sub in at.subheader)
    at.segmented_control(key="manual_mode").set_value("Quick 3-count (Instagram / TikTok / Universal)").run()
    assert not at.exception

    # Bulk CSV scan
    at.segmented_control(key="active_view").set_value("Bulk CSV scan").run()
    assert not at.exception
    assert any("Bulk CSV profile scan" in sub.value for sub in at.subheader)

    # Model insights
    at.segmented_control(key="active_view").set_value("Model insights").run()
    assert not at.exception
    assert any("Model performance" in sub.value for sub in at.subheader)
