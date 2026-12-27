"""Reproducible training, benchmarking, bias audit, and artifact generation.

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler

from src.features import (
    FEATURE_LABELS,
    MODEL_FEATURE_COLUMNS,
    PUBLIC_MODEL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_feature_matrix,
    build_public_feature_matrix,
    load_labeled_dataset,
    log1p_clip,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
PUBLIC_MODEL_PATH = MODELS_DIR / "public_api_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 5


def build_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct diverse, leak-free scikit-learn candidate pipelines."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("log1p", FunctionTransformer(log1p_clip, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "Extra Trees": Pipeline(
            steps=[
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=250,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        learning_rate=0.08,
                        max_depth=3,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.08,
                        max_depth=5,
                        random_state=random_state,
                    ),
                )
            ]
        ),
    }


def _evaluate_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_genuine: np.ndarray,
) -> dict[str, float]:
    """Compute core classification & probability quality metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_genuine": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_genuine": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_genuine": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob_genuine)),
        "brier_score": float(brier_score_loss(y_true, y_prob_genuine)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob_genuine, 1e-6, 1 - 1e-6))),
    }


def run_language_bias_audit(
    raw_df: pd.DataFrame,
    labels: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    """Quantify the shortcut bias created when ``lang`` is kept as a feature.

    Uses a leak-free ``OrdinalEncoder`` fit strictly on the training split.
    """
    lang_series = raw_df["lang"].fillna("unknown").astype(str)
    lang_counts_genuine = lang_series[labels == 1].value_counts().head(6).to_dict()
    lang_counts_fake = lang_series[labels == 0].value_counts().head(6).to_dict()

    en_mask_test = (lang_series.iloc[test_idx] == "en").to_numpy()
    y_train = labels.iloc[train_idx].to_numpy()
    y_test = labels.iloc[test_idx].to_numpy()

    # Legacy raw-5 + lang_code (leak-free encoder fit ONLY on train split)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_raw_train = raw_df.iloc[train_idx][list(RAW_FEATURE_COLUMNS)].fillna(0).clip(lower=0).astype(float).copy()
    X_raw_test = raw_df.iloc[test_idx][list(RAW_FEATURE_COLUMNS)].fillna(0).clip(lower=0).astype(float).copy()
    X_raw_train["lang_code"] = encoder.fit_transform(lang_series.iloc[train_idx].to_frame())
    X_raw_test["lang_code"] = encoder.transform(lang_series.iloc[test_idx].to_frame())

    legacy_rf = RandomForestClassifier(
        n_estimators=250, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
    )
    legacy_rf.fit(X_raw_train, y_train)
    legacy_pred = legacy_rf.predict(X_raw_test)
    legacy_prob = legacy_rf.predict_proba(X_raw_test)[:, 1]
    lang_importance = float(legacy_rf.feature_importances_[-1])

    legacy_en_bal_acc = float(
        balanced_accuracy_score(y_test[en_mask_test], legacy_pred[en_mask_test])
    )
    legacy_en_acc = float(accuracy_score(y_test[en_mask_test], legacy_pred[en_mask_test]))
    legacy_all_acc = float(accuracy_score(y_test, legacy_pred))
    legacy_all_auc = float(roc_auc_score(y_test, legacy_prob))

    return {
        "genuine_language_distribution": {k: int(v) for k, v in lang_counts_genuine.items()},
        "fake_language_distribution": {k: int(v) for k, v in lang_counts_fake.items()},
        "genuine_italian_share": round(
            float((lang_series[labels == 1] == "it").mean()), 4
        ),
        "fake_english_share": round(
            float((lang_series[labels == 0] == "en").mean()), 4
        ),
        "english_test_count": int(en_mask_test.sum()),
        "english_test_genuine_count": int((y_test[en_mask_test] == 1).sum()),
        "english_test_fake_count": int((y_test[en_mask_test] == 0).sum()),
        "legacy_lang_feature_importance": round(lang_importance, 4),
        "legacy_test_accuracy": round(legacy_all_acc, 4),
        "legacy_test_roc_auc": round(legacy_all_auc, 4),
        "legacy_english_accuracy": round(legacy_en_acc, 4),
        "legacy_english_balanced_accuracy": round(legacy_en_bal_acc, 4),
    }


def compute_reference_stats(X_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute genuine & fake distribution stats strictly from the training split."""
    stats: dict[str, dict[str, float]] = {}
    genuine_df = X_train[y_train == 1]
    fake_df = X_train[y_train == 0]

    for col in MODEL_FEATURE_COLUMNS:
        g_vals = genuine_df[col]
        f_vals = fake_df[col]
        stats[col] = {
            "label": FEATURE_LABELS[col],
            "genuine_p10": round(float(g_vals.quantile(0.10)), 3),
            "genuine_q25": round(float(g_vals.quantile(0.25)), 3),
            "genuine_median": round(float(g_vals.median()), 3),
            "genuine_q75": round(float(g_vals.quantile(0.75)), 3),
            "genuine_p90": round(float(g_vals.quantile(0.90)), 3),
            "fake_p10": round(float(f_vals.quantile(0.10)), 3),
            "fake_q25": round(float(f_vals.quantile(0.25)), 3),
            "fake_median": round(float(f_vals.median()), 3),
            "fake_q75": round(float(f_vals.quantile(0.75)), 3),
            "fake_p90": round(float(f_vals.quantile(0.90)), 3),
        }
    return stats


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#E2E8F0",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.alpha": 0.7,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def save_plots(
    *,
    best_name: str,
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    best_pred: np.ndarray,
    roc_curves: dict[str, dict[str, list[float] | float]],
    comparison_rows: list[dict[str, Any]],
    importance_rows: list[dict[str, Any]],
) -> None:
    """Save clean publication-quality evaluation figures to ``results/``."""
    _style_matplotlib()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison bar chart
    comp_df = pd.DataFrame(comparison_rows).sort_values("cv_f1_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y_pos = np.arange(len(comp_df))
    height = 0.36
    ax.barh(y_pos - height / 2, comp_df["cv_f1_mean"], height=height, color="#2563EB", label="CV Macro F1")
    ax.barh(y_pos + height / 2, comp_df["english_balanced_accuracy"], height=height, color="#0D9488", label="English-only Balanced Acc")
    ax.set_yticks(y_pos, comp_df["model"])
    ax.set_xlim(0.90, 1.005)
    ax.set_xlabel("Score")
    ax.set_title("Model benchmark (language-agnostic features)", pad=28)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Confusion matrices (raw + normalized side by side)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, best_pred, display_labels=["Fake", "Genuine"], cmap=plt.cm.Blues, ax=axes[0], colorbar=False
    )
    axes[0].set_title(f"{best_name} — Counts")
    axes[0].grid(False)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        best_pred,
        display_labels=["Fake", "Genuine"],
        normalize="true",
        cmap=plt.cm.Blues,
        values_format=".1%",
        ax=axes[1],
        colorbar=False,
    )
    axes[1].set_title(f"{best_name} — Normalized")
    axes[1].grid(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 3. ROC curve comparison
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    palette = ["#2563EB", "#0D9488", "#7C3AED", "#D97706", "#DC2626"]
    for idx, (model_name, curve) in enumerate(roc_curves.items()):
        lw = 2.4 if model_name == best_name else 1.3
        alpha = 1.0 if model_name == best_name else 0.72
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            label=f"{model_name} (AUC={curve['auc']:.4f})",
            color=palette[idx % len(palette)],
            linewidth=lw,
            alpha=alpha,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves on held-out test set")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_curve.png", dpi=160)
    plt.close(fig)

    # 4. Learning curve for best model
    train_sizes, train_scores, val_scores = learning_curve(
        best_pipeline,
        X_train,
        y_train,
        cv=CV_SPLITS,
        scoring="f1_macro",
        n_jobs=-1,
        train_sizes=np.linspace(0.15, 1.0, 6),
    )
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(train_sizes, train_mean, "o-", color="#2563EB", label="Training F1 (macro)")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#2563EB")
    ax.plot(train_sizes, val_mean, "o-", color="#0D9488", label="Cross-validation F1 (macro)")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#0D9488")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Macro F1 score")
    ax.set_ylim(0.95, 1.005)
    ax.set_title(f"Learning curve — {best_name}")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "learning_curve.png", dpi=160)
    plt.close(fig)

    # 5. Permutation feature importance
    imp_df = pd.DataFrame(importance_rows).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.barh(
        imp_df["label"],
        imp_df["importance_mean"],
        xerr=imp_df["importance_std"],
        color="#2563EB",
        ecolor="#475569",
        capsize=3,
    )
    ax.set_xlabel("Mean decrease in ROC-AUC when shuffled")
    ax.set_title(f"Permutation feature importance — {best_name}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)


def train_and_save() -> dict[str, Any]:
    """Run the full training, evaluation, bias-audit, and artifact-saving workflow."""
    raw_df, labels = load_labeled_dataset(DATA_DIR)
    feature_df = build_feature_matrix(raw_df)

    indices = np.arange(len(raw_df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    X_train = feature_df.iloc[train_idx].reset_index(drop=True)
    X_test = feature_df.iloc[test_idx].reset_index(drop=True)
    y_train = labels.iloc[train_idx].to_numpy()
    y_test = labels.iloc[test_idx].to_numpy()

    en_test_mask = (raw_df["lang"].fillna("unknown").iloc[test_idx] == "en").to_numpy()

    bias_audit = run_language_bias_audit(raw_df, labels, train_idx, test_idx)
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_models(RANDOM_STATE)

    comparison_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    roc_curves: dict[str, dict[str, list[float] | float]] = {}

    for name, pipeline in candidates.items():
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro", "roc_auc"],
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

        y_pred = pipeline.predict(X_test)
        y_prob_genuine = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = _evaluate_binary(y_test, y_pred, y_prob_genuine)

        en_acc = float(accuracy_score(y_test[en_test_mask], y_pred[en_test_mask]))
        en_bal_acc = float(balanced_accuracy_score(y_test[en_test_mask], y_pred[en_test_mask]))

        fpr, tpr, _ = roc_curve(y_test, y_prob_genuine)
        roc_curves[name] = {
            "fpr": [round(float(x), 5) for x in fpr],
            "tpr": [round(float(x), 5) for x in tpr],
            "auc": round(test_metrics["roc_auc"], 5),
        }

        comparison_rows.append(
            {
                "model": name,
                "cv_accuracy_mean": round(float(cv_out["test_accuracy"].mean()), 4),
                "cv_accuracy_std": round(float(cv_out["test_accuracy"].std()), 4),
                "cv_f1_mean": round(float(cv_out["test_f1_macro"].mean()), 4),
                "cv_f1_std": round(float(cv_out["test_f1_macro"].std()), 4),
                "cv_roc_auc_mean": round(float(cv_out["test_roc_auc"].mean()), 4),
                "cv_roc_auc_std": round(float(cv_out["test_roc_auc"].std()), 4),
                "test_accuracy": round(test_metrics["accuracy"], 4),
                "test_f1_macro": round(test_metrics["f1_macro"], 4),
                "test_roc_auc": round(test_metrics["roc_auc"], 4),
                "test_brier_score": round(test_metrics["brier_score"], 5),
                "english_accuracy": round(en_acc, 4),
                "english_balanced_accuracy": round(en_bal_acc, 4),
            }
        )

    # Select best model by CV Macro F1, then CV ROC-AUC, then English-only Balanced Acc
    best_row = max(
        comparison_rows,
        key=lambda r: (
            r["cv_f1_mean"],
            r["cv_roc_auc_mean"],
            r["english_balanced_accuracy"],
        ),
    )
    best_name = best_row["model"]
    best_pipeline = fitted_models[best_name]

    best_pred = best_pipeline.predict(X_test)
    best_prob_genuine = best_pipeline.predict_proba(X_test)[:, 1]
    best_test_metrics = _evaluate_binary(y_test, best_pred, best_prob_genuine)
    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])

    # Unbiased permutation feature importance on held-out test set
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_rows = [
        {
            "feature": col,
            "label": FEATURE_LABELS[col],
            "importance_mean": round(float(perm.importances_mean[i]), 5),
            "importance_std": round(float(perm.importances_std[i]), 5),
        }
        for i, col in enumerate(MODEL_FEATURE_COLUMNS)
    ]
    importance_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    # Reference distribution stats for real-time explanation cards
    ref_stats = compute_reference_stats(X_train, y_train)

    # Also train the universal 3-count Public API model (for Bluesky, Mastodon,
    # Instagram/TikTok headers, and X basic metrics without likes-given penalty).
    public_feature_df = build_public_feature_matrix(raw_df)
    Xp_train = public_feature_df.iloc[train_idx].reset_index(drop=True)
    Xp_test = public_feature_df.iloc[test_idx].reset_index(drop=True)
    public_pipeline = Pipeline(
        steps=[
            (
                "model",
                RandomForestClassifier(
                    n_estimators=250,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        ]
    )
    public_cv = cross_validate(
        public_pipeline,
        Xp_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "f1_macro", "roc_auc"],
        n_jobs=-1,
    )
    public_pipeline.fit(Xp_train, y_train)
    public_pred = public_pipeline.predict(Xp_test)
    public_prob_genuine = public_pipeline.predict_proba(Xp_test)[:, 1]
    public_test_metrics = _evaluate_binary(y_test, public_pred, public_prob_genuine)
    public_en_bal_acc = float(
        balanced_accuracy_score(y_test[en_test_mask], public_pred[en_test_mask])
    )

    # Persist artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    joblib.dump(public_pipeline, PUBLIC_MODEL_PATH)

    metadata: dict[str, Any] = {
        "project": "Fake Profile Detection Using ML",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "dataset": {
            "total_samples": int(len(raw_df)),
            "genuine_samples": int((labels == 1).sum()),
            "fake_samples": int((labels == 0).sum()),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "source_note": "Classic MIB Twitter dataset: users.csv (E13 genuine) and fusers.csv (INT fake), snapshot Feb 2015.",
        },
        "features": list(MODEL_FEATURE_COLUMNS),
        "raw_features": list(RAW_FEATURE_COLUMNS),
        "feature_labels": FEATURE_LABELS,
        "best_model": best_name,
        "best_model_metrics": {
            **{k: round(v, 5) for k, v in best_test_metrics.items()},
            "cv_accuracy_mean": best_row["cv_accuracy_mean"],
            "cv_accuracy_std": best_row["cv_accuracy_std"],
            "cv_f1_mean": best_row["cv_f1_mean"],
            "cv_f1_std": best_row["cv_f1_std"],
            "cv_roc_auc_mean": best_row["cv_roc_auc_mean"],
            "cv_roc_auc_std": best_row["cv_roc_auc_std"],
            "english_accuracy": best_row["english_accuracy"],
            "english_balanced_accuracy": best_row["english_balanced_accuracy"],
        },
        "confusion_matrix": {
            "labels": ["Fake", "Genuine"],
            "matrix": cm.tolist(),
        },
        "model_comparison": sorted(
            comparison_rows,
            key=lambda r: (r["cv_f1_mean"], r["cv_roc_auc_mean"]),
            reverse=True,
        ),
        "roc_curves": roc_curves,
        "permutation_importance": importance_rows,
        "language_bias_audit": bias_audit,
        "feature_reference_stats": ref_stats,
        "public_api_model": {
            "algorithm": "Random Forest",
            "features": list(PUBLIC_MODEL_COLUMNS),
            "cv_accuracy_mean": round(float(public_cv["test_accuracy"].mean()), 4),
            "cv_f1_mean": round(float(public_cv["test_f1_macro"].mean()), 4),
            "cv_roc_auc_mean": round(float(public_cv["test_roc_auc"].mean()), 4),
            "test_accuracy": round(public_test_metrics["accuracy"], 4),
            "test_roc_auc": round(public_test_metrics["roc_auc"], 4),
            "test_brier_score": round(public_test_metrics["brier_score"], 5),
            "english_balanced_accuracy": round(public_en_bal_acc, 4),
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    save_plots(
        best_name=best_name,
        best_pipeline=best_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        best_pred=best_pred,
        roc_curves=roc_curves,
        comparison_rows=comparison_rows,
        importance_rows=importance_rows,
    )

    print(f"Best model: {best_name}")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(
        f"5-fold CV  -> Acc: {best_row['cv_accuracy_mean']:.4f} (±{best_row['cv_accuracy_std']:.4f}) | "
        f"Macro F1: {best_row['cv_f1_mean']:.4f} | ROC-AUC: {best_row['cv_roc_auc_mean']:.4f}"
    )
    print(
        f"Test set   -> Acc: {best_test_metrics['accuracy']:.4f} | "
        f"Macro F1: {best_test_metrics['f1_macro']:.4f} | ROC-AUC: {best_test_metrics['roc_auc']:.4f} | "
        f"Brier: {best_test_metrics['brier_score']:.5f}"
    )
    print(
        f"EN-only    -> Without lang BalAcc: {best_row['english_balanced_accuracy']:.4f} "
        f"vs Legacy w/ lang BalAcc: {bias_audit['legacy_english_balanced_accuracy']:.4f} "
        f"(lang importance was {bias_audit['legacy_lang_feature_importance']*100:.1f}%)"
    )
    print("\nClassification report (test set):\n")
    print(classification_report(y_test, best_pred, target_names=["Fake", "Genuine"]))
    print(f"\nSaved model to:        {MODEL_PATH}")
    print(f"Saved public model to: {PUBLIC_MODEL_PATH}")
    print(
        f"Public-API 6-feature -> CV F1: {metadata['public_api_model']['cv_f1_mean']:.4f} | "
        f"Test Acc: {metadata['public_api_model']['test_accuracy']:.4f} | "
        f"EN-only BalAcc: {metadata['public_api_model']['english_balanced_accuracy']:.4f}"
    )
    print(f"Saved metadata to:     {METADATA_PATH}")
    print(f"Saved plots to:    {RESULTS_DIR}")
    return metadata


if __name__ == "__main__":
    train_and_save()
