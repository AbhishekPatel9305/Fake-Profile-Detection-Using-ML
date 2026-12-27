"""Fake Profile Detection — Streamlit Web Application.

Provides three workflows:
1. Check profile  — interactive single-account risk scoring & explanation
2. Bulk CSV scan  — batch moderation scoring with filtering & CSV export
3. Model insights — benchmark comparison, ROC/importance charts & bias audit
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.features import RAW_FEATURE_COLUMNS, validate_required_columns
from src.predict import (
    ModelBundle,
    load_model_bundle,
    predict_batch,
    predict_single,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

SAMPLE_PROFILES: dict[str, dict[str, int]] = {
    "Genuine active user": {
        "statuses_count": 2450,
        "followers_count": 480,
        "friends_count": 310,
        "favourites_count": 620,
        "listed_count": 8,
        "account_age_days": 1400,
    },
    "Typical bot / fake": {
        "statuses_count": 32,
        "followers_count": 17,
        "friends_count": 410,
        "favourites_count": 0,
        "listed_count": 0,
        "account_age_days": 950,
    },
    "Follow-spam suspect": {
        "statuses_count": 5,
        "followers_count": 8,
        "friends_count": 1850,
        "favourites_count": 0,
        "listed_count": 0,
        "account_age_days": 45,
    },
    "Low-activity human": {
        "statuses_count": 140,
        "followers_count": 95,
        "friends_count": 130,
        "favourites_count": 210,
        "listed_count": 1,
        "account_age_days": 820,
    },
}

DEMO_BATCH_CSV = pd.DataFrame(
    [
        {"screen_name": "arjun_dev", "statuses_count": 3120, "followers_count": 890, "friends_count": 340, "favourites_count": 1450, "listed_count": 14},
        {"screen_name": "promo_bot_882", "statuses_count": 29, "followers_count": 15, "friends_count": 520, "favourites_count": 0, "listed_count": 0},
        {"screen_name": "priya_writes", "statuses_count": 1840, "followers_count": 610, "friends_count": 280, "favourites_count": 780, "listed_count": 6},
        {"screen_name": "dealz_free99", "statuses_count": 44, "followers_count": 20, "friends_count": 395, "favourites_count": 0, "listed_count": 0},
        {"screen_name": "rahul_photo", "statuses_count": 620, "followers_count": 245, "friends_count": 195, "favourites_count": 310, "listed_count": 3},
        {"screen_name": "followback_2026", "statuses_count": 12, "followers_count": 11, "friends_count": 1240, "favourites_count": 0, "listed_count": 0},
        {"screen_name": "neha_quiet", "statuses_count": 195, "followers_count": 88, "friends_count": 120, "favourites_count": 165, "listed_count": 1},
        {"screen_name": "fast_news_auto", "statuses_count": 38, "followers_count": 19, "friends_count": 640, "favourites_count": 0, "listed_count": 0},
        {"screen_name": "kabir_ml", "statuses_count": 4200, "followers_count": 1950, "friends_count": 410, "favourites_count": 2100, "listed_count": 32},
        {"screen_name": "click_win_x", "statuses_count": 22, "followers_count": 14, "friends_count": 310, "favourites_count": 0, "listed_count": 0},
    ]
)

RISK_BADGE_MAP: dict[str, tuple[str, str]] = {
    "Low risk": ("green", ":material/verified_user:"),
    "Moderate risk": ("orange", ":material/warning:"),
    "High risk": ("red", ":material/gpp_bad:"),
}


@st.cache_resource
def get_model_bundle() -> ModelBundle:
    """Load and cache the trained model pipeline and metadata."""
    return load_model_bundle()


def init_state() -> None:
    """Initialize session state keys once."""
    defaults = SAMPLE_PROFILES["Genuine active user"]
    for key, val in defaults.items():
        state_key = f"input_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val


def apply_sample_profile(profile_name: str) -> None:
    """Populate the single-profile form fields from a preset."""
    preset = SAMPLE_PROFILES[profile_name]
    for key, val in preset.items():
        st.session_state[f"input_{key}"] = val
    st.session_state["last_prediction_submitted"] = True


def render_risk_gauge(fake_prob_pct: float, risk_band: str) -> None:
    """Render an ECharts gauge chart for fake-account risk probability."""
    if risk_band == "High risk":
        accent = "#DC2626"
    elif risk_band == "Moderate risk":
        accent = "#D97706"
    else:
        accent = "#15803D"

    option = {
        "series": [
            {
                "type": "gauge",
                "startAngle": 200,
                "endAngle": -20,
                "min": 0,
                "max": 100,
                "progress": {"show": True, "width": 16, "itemStyle": {"color": accent}},
                "pointer": {"show": True, "length": "58%", "width": 4},
                "axisLine": {"lineStyle": {"width": 16}},
                "axisTick": {"show": False},
                "splitLine": {"length": 8, "lineStyle": {"width": 1.5}},
                "axisLabel": {"distance": 22, "fontSize": 11},
                "anchor": {"show": True, "showAbove": True, "size": 10},
                "title": {"offsetCenter": [0, "52%"], "fontSize": 13},
                "detail": {
                    "valueAnimation": True,
                    "fontSize": 26,
                    "fontWeight": 700,
                    "offsetCenter": [0, "24%"],
                    "formatter": "{value}%",
                },
                "data": [{"value": round(fake_prob_pct, 1), "name": "Fake risk score"}],
            }
        ]
    }
    st.echarts_chart(
        option,
        height=245,
        alt=f"Gauge showing {fake_prob_pct:.1f}% fake profile risk ({risk_band})",
    )


def render_single_checker(bundle: ModelBundle) -> None:
    """Single-account interactive check with counterfactual explanation."""
    st.subheader("Check a single profile")
    st.caption(
        "Enter public account counts from any social platform (X/Twitter, Instagram, etc.). "
        "No login, scraping, or personal data required."
    )

    with st.container(horizontal=True):
        st.caption("Quick presets:")
        for preset_name in SAMPLE_PROFILES:
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                on_click=apply_sample_profile,
                args=(preset_name,),
            )

    with st.form("single_profile_form", border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            statuses_count = st.number_input(
                "Total posts / tweets",
                min_value=0,
                max_value=50_000_000,
                step=10,
                key="input_statuses_count",
                help="Total number of public posts or tweets published by the account.",
            )
            favourites_count = st.number_input(
                "Likes / favourites given",
                min_value=0,
                max_value=50_000_000,
                step=10,
                key="input_favourites_count",
                help="Total posts the account has liked or favourited.",
            )
        with col2:
            followers_count = st.number_input(
                "Followers",
                min_value=0,
                max_value=500_000_000,
                step=10,
                key="input_followers_count",
                help="Number of accounts following this profile.",
            )
            listed_count = st.number_input(
                "Listed count",
                min_value=0,
                max_value=10_000_000,
                step=1,
                key="input_listed_count",
                help="Times added to public lists (leave 0 if unavailable on the platform).",
            )
        with col3:
            friends_count = st.number_input(
                "Following",
                min_value=0,
                max_value=50_000_000,
                step=10,
                key="input_friends_count",
                help="Number of accounts this profile follows.",
            )
            account_age_days = st.number_input(
                "Account age in days (optional)",
                min_value=0,
                max_value=10_000,
                step=30,
                key="input_account_age_days",
                help="Used only for advisory activity-rate context (posts/day); not fed into the ML model.",
            )

        submitted = st.form_submit_button(
            "Analyze profile",
            type="primary",
            icon=":material/search:",
            width="stretch",
        )

    if submitted:
        st.session_state["last_prediction_submitted"] = True

    prediction = predict_single(
        bundle,
        statuses_count=statuses_count,
        followers_count=followers_count,
        friends_count=friends_count,
        favourites_count=favourites_count,
        listed_count=listed_count,
        account_age_days=float(account_age_days) if account_age_days > 0 else None,
    )

    badge_color, badge_icon = RISK_BADGE_MAP[prediction.risk_band]
    fake_pct = prediction.fake_probability * 100.0
    genuine_pct = prediction.genuine_probability * 100.0

    with st.container(border=True):
        left, right = st.columns([1.05, 1.45], vertical_alignment="center")
        with left:
            render_risk_gauge(fake_pct, prediction.risk_band)
        with right:
            st.badge(
                f"{prediction.risk_band} · Predicted: {prediction.label}",
                icon=badge_icon,
                color=badge_color,
            )
            st.markdown(f"### Likelihood this profile is **{prediction.label.lower()}**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Fake risk", f"{fake_pct:.1f}%")
            m2.metric("Genuine likelihood", f"{genuine_pct:.1f}%")
            m3.metric("Model confidence", f"{prediction.confidence * 100:.1f}%")

            st.caption(
                f"Scored by **{bundle.metadata['best_model']}** using 10 language-agnostic "
                "behavioral signals (counts + engineered ratios)."
            )

    # Explanation chart & comparison table
    exp_df = pd.DataFrame(prediction.explanations)
    chart_df = exp_df[["label", "impact_pp"]].iloc[::-1].reset_index(drop=True)

    col_chart, col_notes = st.columns([1.35, 1.0], vertical_alignment="top")
    with col_chart:
        with st.container(border=True):
            st.markdown("#### Why the model produced this score")
            st.caption(
                "Counterfactual impact (percentage points): positive values push fake risk **up** "
                "compared to replacing that field with a typical genuine account median; negative values support **genuine**."
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 145, "right": 28, "top": 12, "bottom": 32},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "value", "name": "Δ Fake risk (pp)", "nameLocation": "middle", "nameGap": 22},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Impact (pp)",
                            "encode": {"x": "impact_pp", "y": "label"},
                            "label": {"show": True, "position": "right", "formatter": "{@impact_pp} pp"},
                        }
                    ],
                },
                height=250,
                alt="Horizontal bar chart of counterfactual feature impact on fake profile risk score",
            )

    with col_notes:
        with st.container(border=True):
            st.markdown("#### Derived behavioral ratios")
            r1, r2 = st.columns(2)
            r1.metric("Followers / Following", f"{prediction.derived_metrics['followers_to_friends_ratio']:.2f}")
            r2.metric("Likes / Posts", f"{prediction.derived_metrics['favourites_to_statuses_ratio']:.2f}")
            r3, r4 = st.columns(2)
            r3.metric("Network balance", f"{prediction.derived_metrics['network_balance']:+.2f}", help="Ranges from -1 (follows many, few followers) to +1 (many followers, few following).")
            if "posts_per_day" in prediction.derived_metrics:
                r4.metric("Posts / day (context)", f"{prediction.derived_metrics['posts_per_day']:.2f}")
            else:
                r4.metric("Posts / follower", f"{prediction.derived_metrics['statuses_per_follower']:.2f}")

            st.markdown("#### Context checks")
            for note in prediction.advisory_notes:
                st.markdown(f"- {note}")

    with st.expander("View detailed comparison against training medians"):
        display_exp = exp_df.rename(
            columns={
                "label": "Signal",
                "value": "Profile value",
                "genuine_median": "Genuine median",
                "fake_median": "Fake median",
                "impact_pp": "Impact (pp)",
                "direction": "Effect",
            }
        )[["Signal", "Profile value", "Genuine median", "Fake median", "Impact (pp)", "Effect"]]
        st.dataframe(
            display_exp,
            hide_index=True,
            width="stretch",
            alt="Comparison of the checked profile against genuine and fake training medians",
        )


def render_bulk_scanner(bundle: ModelBundle) -> None:
    """Batch CSV scanning for moderation, research, or account audits."""
    st.subheader("Bulk CSV profile scan")
    st.caption(
        "Upload a CSV file containing multiple profiles to score every row, filter high-risk accounts, "
        "and download the annotated report."
    )

    with st.container(border=True):
        top_left, top_right = st.columns([2.2, 1.0], vertical_alignment="bottom")
        with top_left:
            uploaded = st.file_uploader(
                "Upload profile CSV",
                type=["csv"],
                key="bulk_csv_upload",
                help=f"Required columns: {', '.join(RAW_FEATURE_COLUMNS)}. Optional: screen_name, name, created_at.",
            )
        with top_right:
            template_csv = DEMO_BATCH_CSV.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download sample CSV",
                data=template_csv,
                file_name="sample_profiles.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        use_demo = st.checkbox(
            "Preview with built-in demo batch (10 mixed sample accounts)",
            value=(uploaded is None),
            key="use_demo_batch",
        )

    source_df: pd.DataFrame | None = None
    if uploaded is not None:
        try:
            source_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV: {exc}", title="Invalid CSV file")
            return
    elif use_demo:
        source_df = DEMO_BATCH_CSV.copy()

    if source_df is None:
        st.info("Upload a CSV file or turn on the demo batch preview to scan profiles.", title="Waiting for input")
        return

    missing_cols = validate_required_columns(source_df, RAW_FEATURE_COLUMNS)
    if missing_cols:
        st.error(
            f"Missing required column(s): `{', '.join(missing_cols)}`. "
            f"Expected at minimum: `{', '.join(RAW_FEATURE_COLUMNS)}`.",
            title="CSV schema mismatch",
        )
        return

    if source_df.empty:
        st.warning("The uploaded CSV contains zero rows.", title="Empty dataset")
        return

    scored_df = predict_batch(bundle, source_df)

    total = len(scored_df)
    flagged_fake = int((scored_df["predicted_label"] == "Fake").sum())
    high_risk = int((scored_df["risk_band"] == "High risk").sum())
    avg_risk = float(scored_df["fake_probability"].mean() * 100.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accounts scanned", f"{total:,}")
    k2.metric("Predicted fake", f"{flagged_fake:,}", delta=f"{(flagged_fake / total) * 100:.1f}% of batch", delta_color="off")
    k3.metric("High risk (≥65%)", f"{high_risk:,}")
    k4.metric("Average fake risk", f"{avg_risk:.1f}%")

    # Risk band breakdown chart (ECharts)
    band_order = ["Low risk", "Moderate risk", "High risk"]
    band_counts = (
        scored_df["risk_band"]
        .value_counts()
        .reindex(band_order, fill_value=0)
        .reset_index()
    )
    band_counts.columns = ["risk_band", "count"]

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 50, "right": 24, "top": 24, "bottom": 36},
            "dataset": {"source": band_counts},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "minInterval": 1, "name": "Accounts"},
            "series": [
                {
                    "type": "bar",
                    "name": "Accounts",
                    "encode": {"x": "risk_band", "y": "count"},
                    "label": {"show": True, "position": "top"},
                }
            ],
        },
        height=230,
        alt="Bar chart showing number of scanned accounts in Low, Moderate, and High risk tiers",
    )

    risk_filter = st.segmented_control(
        "Filter by risk tier",
        options=["All", "High risk", "Moderate risk", "Low risk"],
        default="All",
        key="bulk_risk_filter",
    )

    filtered_df = (
        scored_df if not risk_filter or risk_filter == "All" else scored_df[scored_df["risk_band"] == risk_filter]
    )
    filtered_df = filtered_df.sort_values("fake_probability", ascending=False).reset_index(drop=True)

    preferred_cols = [
        col
        for col in [
            "screen_name",
            "name",
            "predicted_label",
            "risk_band",
            "fake_probability",
            "statuses_count",
            "followers_count",
            "friends_count",
            "favourites_count",
            "listed_count",
            "followers_to_friends_ratio",
            "network_balance",
        ]
        if col in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[preferred_cols],
        hide_index=True,
        width="stretch",
        column_config={
            "fake_probability": st.column_config.ProgressColumn(
                "Fake risk",
                format="%.1f%%",
                min_value=0.0,
                max_value=1.0,
            ),
            "predicted_label": "Prediction",
            "risk_band": "Risk tier",
            "statuses_count": st.column_config.NumberColumn("Posts", format="%d"),
            "followers_count": st.column_config.NumberColumn("Followers", format="%d"),
            "friends_count": st.column_config.NumberColumn("Following", format="%d"),
            "favourites_count": st.column_config.NumberColumn("Likes", format="%d"),
            "listed_count": st.column_config.NumberColumn("Listed", format="%d"),
            "followers_to_friends_ratio": st.column_config.NumberColumn("Followers/Following", format="%.2f"),
            "network_balance": st.column_config.NumberColumn("Network balance", format="%+.2f"),
        },
        alt="Scored profile batch table sorted by highest fake risk first",
    )

    scored_csv = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        f"Download full scored report ({len(scored_df):,} rows)",
        data=scored_csv,
        file_name="fake_profile_scan_results.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )


def render_model_insights(bundle: ModelBundle) -> None:
    """Benchmark comparison, ROC curves, feature importance, and lang bias audit."""
    meta = bundle.metadata
    best = meta["best_model"]
    bm = meta["best_model_metrics"]
    ds = meta["dataset"]
    audit = meta["language_bias_audit"]

    st.subheader("Model performance & fairness audit")
    st.caption(
        f"Trained on **{ds['total_samples']:,}** accounts ({ds['genuine_samples']:,} genuine, {ds['fake_samples']:,} fake) "
        f"using 5-fold stratified cross-validation with zero preprocessing leakage. Active model: **{best}**."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("CV macro F1", f"{bm['cv_f1_mean'] * 100:.2f}%", delta=f"±{bm['cv_f1_std'] * 100:.2f}% (5-fold)", delta_color="off")
    k2.metric("CV ROC-AUC", f"{bm['cv_roc_auc_mean']:.4f}", delta=f"±{bm['cv_roc_auc_std']:.4f}", delta_color="off")
    k3.metric("Test accuracy", f"{bm['accuracy'] * 100:.2f}%", delta=f"n = {ds['test_samples']} held-out", delta_color="off")
    k4.metric("English-only bal. acc", f"{bm['english_balanced_accuracy'] * 100:.2f}%", delta="No lang shortcut", delta_color="off")

    # Language bias audit card
    st.warning(
        f"In the raw dataset (`E13` + `INT`), **{audit['genuine_italian_share'] * 100:.1f}%** of genuine accounts "
        f"are Italian (`it`), while **{audit['fake_english_share'] * 100:.1f}%** of fake accounts are English (`en`). "
        f"A legacy model keeping `lang_code` assigned **{audit['legacy_lang_feature_importance'] * 100:.1f}%** of its "
        f"feature importance to language alone — learning a geographic shortcut instead of behavior. "
        f"Removing `lang_code` kept full benchmark accuracy while achieving **{bm['english_balanced_accuracy'] * 100:.2f}%** "
        f"balanced accuracy on the English-only test slice (vs **{audit['legacy_english_balanced_accuracy'] * 100:.2f}%** with `lang_code`).",
        title="Why language was removed from the production model",
        icon=":material/balance:",
    )

    # Model benchmark comparison
    comp_df = pd.DataFrame(meta["model_comparison"])
    chart_comp = comp_df[["model", "cv_f1_mean", "test_roc_auc", "english_balanced_accuracy"]].copy()
    chart_comp["cv_f1_pct"] = (chart_comp["cv_f1_mean"] * 100).round(2)
    chart_comp["en_bal_pct"] = (chart_comp["english_balanced_accuracy"] * 100).round(2)

    left, right = st.columns([1.2, 1.0])
    with left:
        with st.container(border=True):
            st.markdown("#### 5-model benchmark (language-agnostic)")
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 148, "right": 24, "top": 36, "bottom": 32},
                    "dataset": {"source": chart_comp[["model", "cv_f1_pct", "en_bal_pct"]]},
                    "xAxis": {"type": "value", "min": 94, "max": 100, "name": "%"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {"type": "bar", "name": "CV Macro F1 (%)", "encode": {"x": "cv_f1_pct", "y": "model"}},
                        {"type": "bar", "name": "English-only Bal Acc (%)", "encode": {"x": "en_bal_pct", "y": "model"}},
                    ],
                },
                height=280,
                alt="Grouped bar chart comparing CV Macro F1 and English-only balanced accuracy across five models",
            )

    with right:
        with st.container(border=True):
            st.markdown("#### Permutation feature importance")
            imp_df = pd.DataFrame(meta["permutation_importance"]).iloc[::-1].reset_index(drop=True)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 155, "right": 24, "top": 14, "bottom": 34},
                    "dataset": {"source": imp_df[["label", "importance_mean"]]},
                    "xAxis": {"type": "value", "name": "Mean Δ ROC-AUC", "nameLocation": "middle", "nameGap": 22},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Importance",
                            "encode": {"x": "importance_mean", "y": "label"},
                        }
                    ],
                },
                height=280,
                alt="Horizontal bar chart of permutation feature importance measured by ROC-AUC drop",
            )

    st.dataframe(
        comp_df[
            [
                "model",
                "cv_accuracy_mean",
                "cv_f1_mean",
                "cv_roc_auc_mean",
                "test_accuracy",
                "test_roc_auc",
                "test_brier_score",
                "english_balanced_accuracy",
            ]
        ].rename(
            columns={
                "model": "Model",
                "cv_accuracy_mean": "CV accuracy",
                "cv_f1_mean": "CV macro F1",
                "cv_roc_auc_mean": "CV ROC-AUC",
                "test_accuracy": "Test accuracy",
                "test_roc_auc": "Test ROC-AUC",
                "test_brier_score": "Brier score",
                "english_balanced_accuracy": "EN-only bal. acc",
            }
        ),
        hide_index=True,
        width="stretch",
        alt="Full benchmark metrics table for all five candidate models",
    )

    c_img1, c_img2 = st.columns(2)
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    lc_path = RESULTS_DIR / "learning_curve.png"
    if cm_path.exists():
        with c_img1:
            st.image(str(cm_path), caption=f"{best} confusion matrix (held-out test set)", alt="Raw and normalized confusion matrices for the best model on the held-out test set")
    if lc_path.exists():
        with c_img2:
            st.image(str(lc_path), caption=f"{best} learning curve (5-fold CV)", alt="Learning curve showing training and cross-validation macro F1 versus dataset size")

    with st.expander("Dataset notes & known limitations"):
        st.markdown(
            """
            - **Source:** Classic MIB Twitter dataset — `users.csv` (`E13`, 1,481 genuine accounts) and `fusers.csv` (`INT`, 1,337 fake accounts), snapshotted in February 2015.
            - **Bug fixed from original notebook:** An earlier Colab script concatenated `[genuine, fake]` but constructed labels as `[0]*len(fake) + [1]*len(genuine)`, mislabeling ~144 genuine profiles and reporting ~94.3% accuracy. Aligning labels explicitly (`1=Genuine, 0=Fake`) corrected the pipeline.
            - **Real-world caveat:** High benchmark scores (~99.5%+) reflect how distinct 2015-era `INT` bots are from `E13` human accounts. Modern coordinated bots imitate human posting ratios more closely, so treat this score as a **risk triage signal**, not definitive proof.
            """
        )


# ---- Main App Script ----
st.set_page_config(
    page_title="Fake Profile Detector",
    page_icon=":material/shield:",
    layout="wide",
)

init_state()

with st.sidebar:
    st.markdown("### :material/shield: Fake Profile Detector")
    st.caption("Language-agnostic behavioral ML scanner for social media account authenticity.")
    st.divider()
    try:
        _meta_preview = get_model_bundle().metadata
        st.markdown(f"**Active model:** `{_meta_preview['best_model']}`")
        st.markdown(f"**CV macro F1:** `{_meta_preview['best_model_metrics']['cv_f1_mean'] * 100:.2f}%`")
        st.markdown(f"**Training data:** `{_meta_preview['dataset']['total_samples']:,}` profiles")
    except FileNotFoundError:
        st.error("Model artifact missing. Run `python -m src.train`.")
    st.divider()
    st.markdown("**Real-world scope**")
    st.caption(
        "Scores are probabilistic risk estimates derived from public profile counts and behavioral ratios — "
        "no language, location, or private data is used."
    )

st.title("Fake profile detector")
st.caption(
    "Analyze social media accounts using behavioral ratios and machine learning — single checks, "
    "bulk CSV moderation, and a transparent fairness audit."
)

try:
    model_bundle = get_model_bundle()
except FileNotFoundError as err:
    st.error(str(err), title="Model not trained yet")
    st.stop()

selected_view = st.segmented_control(
    "Workspace view",
    options=["Check profile", "Bulk CSV scan", "Model insights"],
    default="Check profile",
    key="active_view",
    bind="query-params",
    label_visibility="collapsed",
)

if selected_view == "Bulk CSV scan":
    render_bulk_scanner(model_bundle)
elif selected_view == "Model insights":
    render_model_insights(model_bundle)
else:
    render_single_checker(model_bundle)
