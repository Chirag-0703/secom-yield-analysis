#!/usr/bin/env python3
"""
SECOM feature selection with nested CV and XGBoost (with RandomForest fallback).
Runs on the cleaned data in the outputs directory.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


try:
    from sklearn.ensemble import RandomForestClassifier
except ImportError:
    RandomForestClassifier = None  # type: ignore

try:
    from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel
except ImportError:
    SelectKBest = f_classif = SelectFromModel = None  # type: ignore

try:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
except ImportError as e:
    logging.error("sklearn required: %s", e)
    sys.exit(1)

try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
except ImportError as e:
    logging.error("imbalanced-learn required: %s", e)
    sys.exit(1)

USE_XGB = False
XGBClassifier = None
try:
    from xgboost import XGBClassifier as _XGB
    XGBClassifier = _XGB
    USE_XGB = True
except ImportError:
    pass

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _get_label_and_datetime_columns(df: pd.DataFrame) -> Tuple[str, List[str]]:
    """Identify label column and datetime-like columns."""
    LABEL_CANDIDATES = ["label", "Label", "Pass", "Fail", "Pass/Fail", "Pass-Fail", "Result"]
    label_col = None
    for c in df.columns:
        if c in LABEL_CANDIDATES or (isinstance(c, str) and c.strip() in LABEL_CANDIDATES):
            label_col = c
            break
    if label_col is None:
        label_col = df.columns[-1]
        logger.info("Using last column as label: %s", label_col)
    datetime_cols = [c for c in df.columns if "time" in str(c).lower() or "date" in str(c).lower()]
    return label_col, datetime_cols


def compute_selectkbest(X: pd.DataFrame, y: np.ndarray, k: int) -> Tuple[List[str], np.ndarray]:
    """Rank features by SelectKBest (f_classif). Returns (feature_names, scores)."""
    selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
    selector.fit(X, y)
    names = X.columns[selector.get_support()].tolist()
    scores = selector.scores_[selector.get_support()]
    order = np.argsort(-scores)
    names = [names[i] for i in order]
    scores = scores[order]
    return names, scores


def compute_l1_ranking(X: pd.DataFrame, y: np.ndarray, k: int, C: float = 0.1) -> Tuple[List[str], np.ndarray]:
    """Rank features by L1 logistic (saga) coefficients. Returns (feature_names, abs_coefs)."""
    lr = LogisticRegression(penalty="l1", solver="saga", class_weight="balanced", C=C, max_iter=1000, random_state=0)
    lr.fit(X, y)
    coefs = np.abs(lr.coef_.ravel())
    order = np.argsort(-coefs)[:k]
    names = [X.columns[i] for i in order]
    scores = coefs[order]
    return names, scores


def compute_rf_importances(X: pd.DataFrame, y: np.ndarray, k: int, n_estimators: int = 300) -> Tuple[List[str], np.ndarray]:
    """Rank features by RandomForest importances. Returns (feature_names, importances)."""
    rf = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced", random_state=0, n_jobs=-1)
    rf.fit(X, y)
    imp = rf.feature_importances_
    order = np.argsort(-imp)[:k]
    names = [X.columns[i] for i in order]
    scores = imp[order]
    return names, scores


def compute_xgb_importances(X: pd.DataFrame, y: np.ndarray, k: int, n_estimators: int = 300) -> Tuple[List[str], np.ndarray]:
    """Rank features by XGBoost importances. Returns (feature_names, importances)."""
    if XGBClassifier is None:
        return compute_rf_importances(X, y, k, n_estimators)
    xgb = XGBClassifier(n_estimators=n_estimators, use_label_encoder=False, eval_metric="logloss", random_state=0, n_jobs=-1)
    xgb.fit(X, y)
    imp = xgb.feature_importances_
    order = np.argsort(-imp)[:k]
    names = [X.columns[i] for i in order]
    scores = imp[order]
    return names, scores


def aggregate_rankings(list_of_rankings: List[List[str]]) -> Tuple[List[str], dict]:
    """
    Aggregate multiple ranked lists into one by frequency and consensus rank.
    Returns (ordered_feature_names, vote_counts_dict).
    """
    vote_counts: dict = collections.defaultdict(int)
    for rank_list in list_of_rankings:
        for i, name in enumerate(rank_list):
            vote_counts[name] += 1
    # Sort by votes descending, then by average rank
    rank_positions: dict = collections.defaultdict(list)
    for rank_list in list_of_rankings:
        for i, name in enumerate(rank_list):
            rank_positions[name].append(i + 1)
    avg_rank = {name: np.mean(positions) for name, positions in rank_positions.items()}
    sorted_names = sorted(vote_counts.keys(), key=lambda n: (-vote_counts[n], avg_rank[n]))
    return sorted_names, dict(vote_counts)


def _ensure_numeric_labels(y: np.ndarray) -> np.ndarray:
    """Convert label to 0/1 if needed (SECOM uses -1/1)."""
    y = np.asarray(y)
    if np.any(y == -1) or np.any(y == 1):
        y_bin = np.where(pd.to_numeric(y, errors="coerce") == -1, 0, 1)
        return np.asarray(y_bin, dtype=np.int64)
    return np.asarray(y, dtype=np.int64)


def main() -> None:
    from pathlib import Path
    import argparse
    import logging

    SCRIPT_PATH = Path(__file__).resolve()
    PROJECT_ROOT = SCRIPT_PATH.parent.parent  
    DEFAULT_OUTDIR = PROJECT_ROOT / "outputs"
    DEFAULT_INPUT = DEFAULT_OUTDIR / "cleaned_data.csv"

    parser = argparse.ArgumentParser(description="SECOM feature selection with nested CV and XGBoost/RF.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help=f"Path to cleaned CSV (default: {DEFAULT_INPUT})")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help=f"Output directory (default: {DEFAULT_OUTDIR})")
    parser.add_argument("--k", type=int, default=40, help="Top-k features to export for JMP")
    parser.add_argument("--random-state", type=int, default=0, help="Random state for reproducibility")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel jobs (-1 = all cores)")
    args = parser.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    try:
        logger  
    except NameError:
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)

    # Record Model Choice
    if USE_XGB:
        logger.info("Using XGBoost as primary model and for importance ranking.")
    else:
        logger.info("XGBoost not available; using RandomForest as fallback for model and ranking.")

    logger.info(f"cwd: {Path.cwd()}")
    logger.info(f"script file: {SCRIPT_PATH}")
    logger.info(f"project root: {PROJECT_ROOT}")
    logger.info(f"resolved input default: {DEFAULT_INPUT}")
    logger.info(f"using input (raw arg): {input_path}")
    logger.info(f"using outdir: {outdir}")

    # Fallback for Input Path
    if not input_path.exists():
        logger.warning(f"Input file not found at {input_path}. Trying fallback locations...")
        candidates = [
            DEFAULT_INPUT,
            PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv",
            PROJECT_ROOT / "data" / "cleaned_data.csv",
            PROJECT_ROOT / "notebooks" / "outputs" / "cleaned_data.csv",
            Path.cwd() / "outputs" / "cleaned_data.csv",
            Path.cwd() / "cleaned_data.csv",
            PROJECT_ROOT / "raw" / "uci-secom.csv",
        ]
        found = None
        for p in candidates:
            logger.info(f"Checking {p}")
            if p.exists():
                found = p
                break
        if found:
            logger.info(f"Found cleaned CSV at {found}; using that as input.")
            input_path = found
        else:
            logger.error("Could not find cleaned_data.csv in expected locations. "
                         "Please run the cleaning notebook or provide --input with the correct path.")
            logger.error("Tried: " + ", ".join(str(p) for p in candidates))
            raise SystemExit(1)

    # Load data
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        logger.error("Failed to load %s: %s", input_path, e)
        sys.exit(1)

    label_col, datetime_cols = _get_label_and_datetime_columns(df)
    feature_cols = [c for c in df.columns if c != label_col and c not in datetime_cols]
    X_df = df[feature_cols].copy()
    y_raw = df[label_col].values
    y = _ensure_numeric_labels(y_raw)

    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X_df), columns=X_df.columns, index=X_df.index)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imp), columns=X_imp.columns, index=X_imp.index)

    k_rank = min(args.k * 2, X_scaled.shape[1])
    r1, _ = compute_selectkbest(X_scaled, y, k_rank)
    r2, _ = compute_l1_ranking(X_scaled, y, k_rank, C=0.1)
    if USE_XGB:
        r3, _ = compute_xgb_importances(X_scaled, y, k_rank, n_estimators=300)
    else:
        r3, _ = compute_rf_importances(X_scaled, y, k_rank, n_estimators=300)

    top_k_aggregated, vote_counts = aggregate_rankings([r1, r2, r3])
    top_k_aggregated = top_k_aggregated[: args.k]

    rank_kbest = {name: i + 1 for i, name in enumerate(r1)}
    rank_l1 = {name: i + 1 for i, name in enumerate(r2)}
    rank_rf = {name: i + 1 for i, name in enumerate(r3)}
    rows = []
    for name in set(r1 + r2 + r3):
        rows.append({
            "feature_name": name,
            "rank_kbest": rank_kbest.get(name, 9999),
            "rank_l1": rank_l1.get(name, 9999),
            "rank_rf": rank_rf.get(name, 9999),
            "votes": vote_counts.get(name, 0),
        })
    raw_df = pd.DataFrame(rows).sort_values("votes", ascending=False)
    raw_df.to_csv(outdir / "top_features_raw.csv", index=False)
    logger.info("Saved top_features_raw.csv")

    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.random_state)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.random_state)

    base_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", "passthrough"),
        ("smote", SMOTE(random_state=args.random_state, k_neighbors=3)),
        ("model", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=args.random_state, n_jobs=-1)),
    ]
    if USE_XGB:
        base_steps[-1] = ("model", XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric="logloss", random_state=args.random_state, n_jobs=-1))

    param_grid = {
        "selector": [
            "passthrough",
            SelectKBest(f_classif, k=20),
            SelectKBest(f_classif, k=40),
            SelectKBest(f_classif, k=80),
            SelectFromModel(LogisticRegression(penalty="l1", solver="saga", class_weight="balanced", C=0.1, max_iter=500)),
        ],
        "model__n_estimators": [100, 200],
        "model__C": [0.1, 1.0],
    }
    if USE_XGB:
        param_grid["model"] = [
            XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric="logloss", random_state=args.random_state, n_jobs=-1),
            RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=args.random_state, n_jobs=-1),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=args.random_state),
        ]
    else:
        param_grid["model"] = [
            RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=args.random_state, n_jobs=-1),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=args.random_state),
        ]

    nested_results = []
    feature_selection_counts: dict = collections.defaultdict(int)
    X_arr = X_df.values
    fold = 0
    for train_idx, test_idx in outer_cv.split(X_arr, y):
        fold += 1
        X_tr, X_te = X_arr[train_idx], X_arr[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        try:
            grid = GridSearchCV(
                ImbPipeline(steps=base_steps),
                param_grid,
                cv=inner_cv,
                scoring="balanced_accuracy",
                n_jobs=args.n_jobs,
                refit=True,
            )
            grid.fit(X_tr, y_tr)
            best_pipe = grid.best_estimator_
            # Get selected feature names if selector was used (selector works on indices)
            sel = best_pipe.named_steps.get("selector")
            if hasattr(sel, "get_support"):
                mask = sel.get_support()
                selected_names = [feature_cols[i] for i in range(min(len(mask), len(feature_cols))) if mask[i]]
            else:
                selected_names = feature_cols
            for name in selected_names:
                feature_selection_counts[name] += 1
            y_pred = best_pipe.predict(X_te)
            y_score = best_pipe.predict_proba(X_te)[:, 1] if hasattr(best_pipe, "predict_proba") else y_pred.astype(float)
            ber = 1.0 - balanced_accuracy_score(y_te, y_pred)
            roc_auc = roc_auc_score(y_te, y_score) if len(np.unique(y_te)) > 1 else 0.0
            nested_results.append({
                "fold": fold,
                "BER": ber,
                "balanced_accuracy": 1.0 - ber,
                "ROC_AUC": roc_auc,
                "best_params": str(grid.best_params_),
                "n_selected": len(selected_names),
            })
        except Exception as e:
            logger.warning("Fold %s failed: %s", fold, e)
            nested_results.append({"fold": fold, "BER": np.nan, "balanced_accuracy": np.nan, "ROC_AUC": np.nan, "best_params": str(e), "n_selected": 0})

    res_df = pd.DataFrame(nested_results)
    res_df.to_csv(outdir / "nested_cv_results.csv", index=False)
    logger.info("Saved nested_cv_results.csv")

    freq_df = pd.DataFrame([{"feature": k, "frequency": v} for k, v in sorted(feature_selection_counts.items(), key=lambda x: -x[1])])
    freq_df.to_csv(outdir / "feature_frequency.csv", index=False)
    logger.info("Saved feature_frequency.csv")

    mean_ber = res_df["BER"].mean()
    std_ber = res_df["BER"].std()
    mean_auc = res_df["ROC_AUC"].mean()
    std_auc = res_df["ROC_AUC"].std()
    print(f"Nested CV — BER: {mean_ber:.4f} ± {std_ber:.4f}")
    print(f"Nested CV — ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")

    if len(freq_df) > 0:
        top_k_final = [f for f in freq_df["feature"].tolist() if f in feature_cols][: args.k]
    else:
        top_k_final = [c for c in top_k_aggregated if c in feature_cols][: args.k]
    if len(top_k_final) < args.k:
        top_k_final = ([c for c in top_k_aggregated if c in feature_cols])[: args.k]
    X_final = X_df[[c for c in top_k_final if c in X_df.columns]].copy()
    X_final = X_final.reindex(columns=top_k_final, fill_value=0)

    final_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=args.random_state, k_neighbors=3)),
        ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=args.random_state, n_jobs=-1)),
    ]
    if USE_XGB:
        final_steps[-1] = ("model", XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric="logloss", random_state=args.random_state, n_jobs=-1))

    final_pipe = ImbPipeline(steps=final_steps)
    final_pipe.fit(X_final.values, y)

    joblib.dump(final_pipe, outdir / "final_model.joblib")
    logger.info("Saved final_model.joblib")

    # Cross-val predictions with final pipeline
    cv_final = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.random_state)
    y_pred_cv = cross_val_predict(final_pipe, X_final.values, y, cv=cv_final, n_jobs=args.n_jobs, method="predict")
    try:
        y_score_cv = cross_val_predict(final_pipe, X_final.values, y, cv=cv_final, n_jobs=args.n_jobs, method="predict_proba")[:, 1]
    except Exception:
        # fallback if predict_proba not available
        y_score_cv = y_pred_cv.astype(float)
    final_ber = 1.0 - balanced_accuracy_score(y, y_pred_cv)
    final_auc = roc_auc_score(y, y_score_cv) if len(np.unique(y)) > 1 else 0.0
    pd.DataFrame({"y_true": y, "y_pred": y_pred_cv, "y_score": y_score_cv}).to_csv(outdir / "final_cv_predictions.csv", index=False)
    logger.info("Saved final_cv_predictions.csv")

    # JMP export: datetime cols, top-k features, label, y_pred, y_score
    jmp_cols = [c for c in datetime_cols + top_k_final + [label_col] if c in df.columns]
    jmp_df = df[jmp_cols].copy()
    jmp_df["y_pred"] = y_pred_cv
    jmp_df["y_score"] = y_score_cv
    jmp_path = outdir / f"secom_top{args.k}_for_jmp.csv"
    jmp_df.to_csv(jmp_path, index=False)
    logger.info("Saved %s", jmp_path)

    # Summary JSON
    summary: dict = {
        "BER": final_ber,
        "ROC_AUC": final_auc,
        "top_k_features": top_k_final,
        "k": args.k,
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version.split()[0],
        "use_xgboost": USE_XGB,
    }
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved summary.json")

    # Plots
    if not args.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns

            # Missingness from cleaned data
            missing = df[feature_cols].isnull().sum().sort_values(ascending=False).head(30)
            fig, ax = plt.subplots(figsize=(8, 10))
            missing.plot(kind="barh", ax=ax)
            ax.set_xlabel("Missing count")
            ax.set_title("Top 30 missing (cleaned data)")
            plt.tight_layout()
            plt.savefig(outdir / "fig_missing.png", dpi=100)
            plt.close()

            # Top-10 boxplots by label
            plot_cols = [c for c in top_k_final[:10] if c in df.columns or c in X_final.columns]
            if plot_cols:
                plot_df = df[plot_cols].copy() if all(c in df.columns for c in plot_cols) else X_final[plot_cols].copy()
                plot_df[label_col] = df[label_col].values
                fig, axes = plt.subplots(2, 5, figsize=(14, 6))
                axes = axes.ravel()
                for i, col in enumerate(plot_cols[:10]):
                    plot_df.boxplot(column=col, by=label_col, ax=axes[i])
                    axes[i].set_title(col[:14])
                plt.suptitle("Top 10 features by label")
                plt.tight_layout()
                plt.savefig(outdir / "fig_top10_boxplots.png", dpi=100)
                plt.close()

            # ROC curve
            fpr, tpr, _ = roc_curve(y, y_score_cv)
            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, label=f"ROC (AUC={final_auc:.3f})")
            plt.plot([0, 1], [0, 1], "k--")
            plt.xlabel("FPR")
            plt.ylabel("TPR")
            plt.legend()
            plt.title("ROC curve (final model, 10-fold CV)")
            plt.tight_layout()
            plt.savefig(outdir / "fig_roc.png", dpi=100)
            plt.close()

            # Final model feature importances (order matches X_final.columns)
            model = final_pipe.named_steps["model"]
            if hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
                names = list(X_final.columns)[: len(imp)]
                order = np.argsort(-imp)
                fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.15)))
                ax.barh(range(len(names)), imp[order])
                ax.set_yticks(range(len(names)))
                ax.set_yticklabels([names[i] for i in order], fontsize=8)
                ax.set_xlabel("Importance")
                ax.set_title("Final model feature importances")
                plt.tight_layout()
                plt.savefig(outdir / "fig_final_feature_importances.png", dpi=100)
                plt.close()
            logger.info("Saved plots")
        except Exception as e:
            logger.warning("Could not save some plots: %s", e)

    print("\nOutput files:")
    print("  ", outdir / f"secom_top{args.k}_for_jmp.csv")
    print("  ", outdir / "nested_cv_results.csv")
    print("  ", outdir / "feature_frequency.csv")
    print("  ", outdir / "summary.json")
    print("  ", outdir / "final_model.joblib")
    print("  ", outdir / "fig_top10_boxplots.png")
    print("  ", outdir / "fig_roc.png")


if __name__ == "__main__":
    main()
