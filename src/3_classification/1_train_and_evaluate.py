#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Classifier evaluation on a radiomics table.

Input:
- A CSV/TSV where the first column is 'Label' (0 = control, 1 = disease)
  and each remaining column is a radiomic feature (one subject per row).

What it does:
- Univariate feature screening (normality test → t-test or Mann–Whitney + ROC/AUC ranking)
  nested INSIDE each CV fold via UnivariateFeatureSelector (TransformerMixin).
  The ratio R is treated as a hyperparameter selected by inner GridSearchCV on
  training data only — no information from held-out folds leaks into feature selection.
- Stratified repeated k-fold CV (k=5, 10 repetitions, 50 total splits)
- Trains several classifiers (SVM, Logistic Regression, RF, NB, KNN, GB)
- Saves per-fold metrics, predictions, selected features, and ROC curves
- (Optional) runs model comparisons and fine-tuning helper scripts

Outputs:
- results CSV, predictions CSV, selected-features CSV, and ROC plots
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, shapiro, ttest_ind

from sklearn import metrics
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import VarianceThreshold

# Plotting (headless-safe)
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
import scienceplots  # noqa: F401, E402

plt.style.use(["science", "grid"])
mpl.rcParams["text.usetex"] = False
DPI = 300

# -----------------------------
# Logging
# -----------------------------
LOGGER = logging.getLogger("radiomics.eval")

def setup_logging(verbose: int = 0) -> None:
    level = logging.WARNING if verbose <= 0 else logging.INFO if verbose == 1 else logging.DEBUG
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    LOGGER.setLevel(level)
    LOGGER.handlers[:] = [handler]

def log_info(msg: str) -> None:
    LOGGER.info(f"✅ {msg}")

def log_warning(msg: str) -> None:
    LOGGER.warning(f"⚠️ {msg}")

def log_error(msg: str) -> None:
    LOGGER.error(f"❌ {msg}")

# -----------------------------
# Utilities
# -----------------------------

def default_ratios() -> list[float | int]:
    """Default sweep of ratios R for the inner hyperparameter search."""
    return (
        # [round(x, 2) for x in np.arange(0.01, 0.1, 0.01)]  # R<1: k>n_train → overfitting
        # + [round(x, 1) for x in np.arange(0.1, 1.0, 0.1)]  # R<1: k>n_train → overfitting
        list(range(1, 16))  # R∈[1,15]: k∈[n_train//15, n_train] → rango razonable
        # + [23, 25]
    )


def parse_alpha_from_ratio(ratio_str: str | None, default: float = 0.05) -> float:
    """
    Extract an alpha value in (0, 1) from strings like:
      'p-value', 'p05', 'p-value-05', 'p-0.1', 'p=0.001', 'alpha=5e-2'
    Accepts commas as decimals ('p-0,05').
    Falls back to `default` if not found/invalid.
    """
    if ratio_str is None:
        return float(default)

    s = str(ratio_str).strip().lower().replace("pvalue", "p-value").replace(",", ".")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?(?:e-?\d+)?)\s*$", s)
    if not m:
        return float(default)

    tok = m.group(1)
    try:
        if "." in tok or "e" in tok:
            val = float(tok)
            return val if 0.0 < val < 1.0 else float(default)
        # digits only → interpret "05"→0.05, "001"→0.001, "5"→0.5
        val = float(f"0.{tok}")
        return val if 0.0 < val < 1.0 else float(default)
    except Exception:
        return float(default)


# -----------------------------
# P-value cache (shared across all selector instances)
# -----------------------------
# Key: lightweight fingerprint of (X, y) → avoids recomputing p-values for
# the same inner-CV training partition across different ratio values.
# Reduces inner CV cost from O(50 × F × N) to O(1 × F × N) per split.
_PVALUE_CACHE: dict = {}


def _pvalue_fingerprint(Xarr: np.ndarray, y: np.ndarray) -> tuple:
    """Cheap O(1) fingerprint to identify a training partition."""
    return (
        Xarr.shape,
        float(Xarr.sum()),
        float(Xarr[0, 0]),
        float(Xarr[-1, -1]),
        y.tobytes(),
    )


# -----------------------------
# Feature Selector (TransformerMixin)
# -----------------------------

class UnivariateFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Univariate feature screening: Shapiro-Wilk normality test, then
    independent t-test or Mann-Whitney U, ranked by p-value.

    Designed to be nested inside a scikit-learn Pipeline so that .fit()
    operates exclusively on the training partition of each CV fold and
    .transform() applies the learned mask to the test partition without
    any re-computation.

    Parameters
    ----------
    ratio : int or str
        If int/float: select top max(1, n_samples // ratio) features
        ranked by ascending p-value. R>1 selects fewer features than subjects;
        R<1 selects more (e.g. R=0.2 → 5 features per subject).
        If str containing 'p': select features with p-value <= alpha parsed
        from the string (e.g. 'p-0.05').
    """

    def __init__(self, ratio: int | float | str = 1, always_keep: list | None = None):
        self.ratio = ratio
        self.always_keep = always_keep

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
            Xarr = X.values.astype(float)
        else:
            Xarr = np.asarray(X, dtype=float)
            feature_names = list(range(Xarr.shape[1]))

        y = np.asarray(y)
        n_features = Xarr.shape[1]
        n_samples = Xarr.shape[0]

        # Use cached p-values if this partition was already computed
        fp = _pvalue_fingerprint(Xarr, y)
        if fp in _PVALUE_CACHE:
            pvalues, sorted_idx = _PVALUE_CACHE[fp]
        else:
            pvalues = np.empty(n_features)
            for j in range(n_features):
                col = Xarr[:, j]
                _, p_norm = shapiro(col)
                a = col[y == 0]
                b = col[y == 1]
                if p_norm > 0.05:
                    _, pval = ttest_ind(a, b)
                else:
                    _, pval = mannwhitneyu(a, b, alternative="two-sided")
                pvalues[j] = float(pval)
            sorted_idx = np.argsort(pvalues)
            _PVALUE_CACHE[fp] = (pvalues, sorted_idx)

        ratio = self.ratio
        if isinstance(ratio, str) and "p" in ratio.lower():
            alpha = parse_alpha_from_ratio(ratio)
            selected = np.where(pvalues <= alpha)[0]
            if len(selected) == 0:
                selected = sorted_idx[:1]  # always keep at least 1 feature
        else:
            # k = n_samples // R (always integer division, works for float R too)
            k = max(1, int(n_samples // float(ratio)))
            selected = sorted_idx[:k]

        # Force-include features listed in always_keep (even if not top-k by p-value)
        if self.always_keep:
            forced_idx = [feature_names.index(n) for n in self.always_keep if n in feature_names]
            if forced_idx:
                selected = np.unique(np.concatenate([selected, np.asarray(forced_idx, dtype=int)]))

        self.selected_indices_ = selected
        self.feature_names_in_ = feature_names
        self.pvalues_ = pvalues
        self.n_features_in_ = n_features
        LOGGER.debug(
            "  [selector] R=%s → k=%d features selected (from %d)",
            self.ratio, len(selected), n_features,
        )
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.selected_indices_]
        return np.asarray(X)[:, self.selected_indices_]

    def get_selected_feature_names(self) -> List[str]:
        return [self.feature_names_in_[i] for i in self.selected_indices_]


# -----------------------------
# Models
# -----------------------------

def get_models(random_state: int = 42, always_keep: list | None = None) -> List[Tuple[str, object]]:
    """
    Define classifier pipelines:
        UnivariateFeatureSelector → StandardScaler → VarianceThreshold → model

    The UnivariateFeatureSelector's `ratio` hyperparameter is tuned via
    inner GridSearchCV on the training fold only.

    Parameters
    ----------
    always_keep : list[str] or None
        Feature names that must always survive the univariate selection
        (e.g. ["sex"] to force sex as covariate).
    """
    pipe_svc = make_pipeline(
        UnivariateFeatureSelector(always_keep=always_keep),
        StandardScaler(),
        VarianceThreshold(),
        SVC(random_state=random_state, class_weight="balanced", probability=True),
    )
    pipe_lr = make_pipeline(
        UnivariateFeatureSelector(always_keep=always_keep),
        StandardScaler(),
        VarianceThreshold(),
        LogisticRegression(
            l1_ratio=0.5,
            class_weight="balanced",
            random_state=random_state,
            solver="saga",
            max_iter=10_000,
        ),
    )
    pipe_rf = make_pipeline(
        UnivariateFeatureSelector(always_keep=always_keep),
        StandardScaler(),
        VarianceThreshold(),
        RandomForestClassifier(
            n_jobs=-1, class_weight="balanced_subsample", random_state=random_state
        ),
    )
    pipe_nb = make_pipeline(
        UnivariateFeatureSelector(always_keep=always_keep),
        StandardScaler(),
        VarianceThreshold(),
        GaussianNB(),
    )
    pipe_knn = make_pipeline(
        UnivariateFeatureSelector(always_keep=always_keep),
        StandardScaler(),
        VarianceThreshold(),
        KNeighborsClassifier(n_jobs=-1),
    )
    pipe_gb = make_pipeline(
        UnivariateFeatureSelector(always_keep=always_keep),
        StandardScaler(),
        VarianceThreshold(),
        GradientBoostingClassifier(random_state=random_state),
    )

    return [
        ("SVM", pipe_svc),
        ("Logistic Regression", pipe_lr),
        ("Random Forest", pipe_rf),
        ("Naive Bayes", pipe_nb),
        ("KNN", pipe_knn),
        ("Gradient Boosting", pipe_gb),
    ]


# -----------------------------
# Evaluation
# -----------------------------

def evaluate_model(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    ratios: list,
    n_splits: int = 5,
    n_repeats: int = 1,
    base_random_state: int = 42,
):
    """
    Repeated stratified k-fold CV (k=n_splits, n_repeats repetitions).

    Feature selection is strictly nested: for each outer fold, an inner
    3-fold GridSearchCV on the training partition selects the best ratio R
    (maximising mean ROC-AUC on held-in data). The resulting fitted pipeline
    is then evaluated on the outer test fold without any look-ahead.

    Parameters
    ----------
    model : sklearn Pipeline starting with UnivariateFeatureSelector
    X : full feature matrix (all subjects)
    y : labels
    ratios : list of ratio values to sweep in inner GridSearchCV
    n_splits : number of outer CV folds
    n_repeats : number of outer CV repetitions
    base_random_state : seed for the first repetition; each rep adds +1

    Returns
    -------
    fold_results : list of per-fold metric dicts (includes best_ratio, n_features_selected)
    pred_vals : dict with raw per-fold predictions and selected feature names
    """
    fold_results: List[Dict] = []
    folds_data: List[Dict] = []
    global_fold_index = 0

    param_grid = {"univariatefeatureselector__ratio": ratios}

    for rep in range(n_repeats):
        current_rs = base_random_state + rep
        outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=current_rs)

        for train_idx, val_idx in outer_cv.split(X, y):
            global_fold_index += 1
            total_folds = n_splits * n_repeats
            fold_start = datetime.now()
            log_info(
                f"[Fold {global_fold_index:2d}/{total_folds}] "
                f"rep={rep + 1}/{n_repeats}, fold={global_fold_index - rep * n_splits}/{n_splits} "
                f"| train={len(train_idx)}, val={len(val_idx)}"
            )
            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]
            y_train = y[train_idx]
            y_val = y[val_idx]

            # Inner CV: select best ratio R using only training data
            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=current_rs)
            search = GridSearchCV(
                model,
                param_grid,
                cv=inner_cv,
                scoring="roc_auc",
                refit=True,
                n_jobs=-1,
                verbose=1,
                error_score=np.nan,
            )
            search.fit(X_train, y_train)

            best_model = search.best_estimator_
            best_ratio = search.best_params_["univariatefeatureselector__ratio"]
            fold_elapsed = datetime.now() - fold_start
            log_info(
                f"[Fold {global_fold_index:2d}/{total_folds}] "
                f"best_ratio={best_ratio}, "
                f"inner_AUC={search.best_score_:.3f}, "
                f"elapsed={str(fold_elapsed).split('.')[0]}"
            )

            selector_step = best_model.named_steps["univariatefeatureselector"]
            selected_features = selector_step.get_selected_feature_names()
            n_features_selected = len(selector_step.selected_indices_)

            # Train metrics (on training fold, for overfitting diagnostics)
            y_train_pred = best_model.predict(X_train)
            if hasattr(best_model, "predict_proba"):
                y_train_prob = best_model.predict_proba(X_train)[:, 1]
            elif hasattr(best_model, "decision_function"):
                y_train_prob = best_model.decision_function(X_train)
            else:
                y_train_prob = None

            try:
                train_auc = roc_auc_score(y_train, y_train_prob) if y_train_prob is not None else np.nan
            except Exception:
                train_auc = np.nan
            train_f1 = f1_score(y_train, y_train_pred, average="binary")

            # Validation metrics (on held-out test fold)
            y_val_pred = best_model.predict(X_val)
            if hasattr(best_model, "predict_proba"):
                y_val_prob = best_model.predict_proba(X_val)[:, 1]
            elif hasattr(best_model, "decision_function"):
                y_val_prob = best_model.decision_function(X_val)
            else:
                y_val_prob = None

            try:
                val_auc = roc_auc_score(y_val, y_val_prob) if y_val_prob is not None else np.nan
            except Exception:
                val_auc = np.nan

            val_mcc = matthews_corrcoef(y_val, y_val_pred)
            val_kappa = cohen_kappa_score(y_val, y_val_pred)
            val_f1_binary = f1_score(y_val, y_val_pred, average="binary")
            val_f1_macro = f1_score(y_val, y_val_pred, average="macro")
            val_accuracy = accuracy_score(y_val, y_val_pred)
            val_balanced_accuracy = balanced_accuracy_score(y_val, y_val_pred)
            val_sensitivity = recall_score(y_val, y_val_pred, pos_label=1)
            val_specificity = recall_score(y_val, y_val_pred, pos_label=0)
            val_ppv = precision_score(y_val, y_val_pred, pos_label=1)

            cm = confusion_matrix(y_val, y_val_pred)
            val_npv = cm[0, 0] / (cm[0, 0] + cm[1, 0]) if (cm[0, 0] + cm[1, 0]) > 0 else np.nan

            per_class_precision = precision_score(y_val, y_val_pred, average=None)
            per_class_recall = recall_score(y_val, y_val_pred, average=None)
            per_class_f1 = f1_score(y_val, y_val_pred, average=None)

            per_class_accuracy: List[float] = []
            for i in range(len(cm)):
                row_sum = np.sum(cm[i, :])
                per_class_accuracy.append(cm[i, i] / row_sum if row_sum > 0 else np.nan)

            fold_metrics = {
                "Fold": global_fold_index,
                "Repeat": rep + 1,
                "best_ratio": best_ratio,
                "n_features_selected": n_features_selected,
                "train_auc": train_auc,
                "train_f1": train_f1,
                "val_auc": val_auc,
                "val_mcc": val_mcc,
                "val_kappa": val_kappa,
                "val_f1_binary": val_f1_binary,
                "val_f1_macro": val_f1_macro,
                "val_accuracy": val_accuracy,
                "val_sensitivity": val_sensitivity,
                "val_specificity": val_specificity,
                "val_ppv": val_ppv,
                "val_npv": val_npv,
                "val_balanced_accuracy": val_balanced_accuracy,
                "per_class_precision": per_class_precision.tolist(),
                "per_class_recall": per_class_recall.tolist(),
                "per_class_f1": per_class_f1.tolist(),
                "per_class_accuracy": per_class_accuracy,
            }
            fold_results.append(fold_metrics)

            folds_data.append(
                {
                    "fold_index": global_fold_index,
                    "Repeat": rep + 1,
                    "y_val": y_val,
                    "y_val_pred": y_val_pred,
                    "y_val_prob": y_val_prob,
                    "selected_features": selected_features,
                    "best_ratio": best_ratio,
                }
            )

    return fold_results, {"folds": folds_data}


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    """
    1) Parse CLI
    2) Load table (first column 'Label')
    3) EXPLORATORY: full-dataset feature ranking for visualisation only
       (NOT used to filter features entering the model)
    4) CV training/evaluation with feature selection strictly nested inside
       each fold via UnivariateFeatureSelector + inner GridSearchCV
    5) Save results, per-fold selected features, and ROC curves
    """
    parser = argparse.ArgumentParser(
        description="Model evaluation with stratified cross-validation (radiomics table)."
    )
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Path to the input table where the first column is 'Label' and the rest are features.",
    )
    parser.add_argument(
        "--results_base",
        type=Path,
        default="./results",
        help="Base directory where results will be stored.",
    )
    parser.add_argument("--n_splits", type=int, default=5, help="Number of folds for StratifiedKFold.")
    parser.add_argument("--n_repeats", type=int, default=10, help="Number of repeated CV runs.")
    parser.add_argument(
        "--feature_strategy",
        type=str,
        choices=["all", "most_discriminant"],
        default="most_discriminant",
        help="Feature selection strategy.",
    )
    parser.add_argument(
        "--calculate_differences",
        action="store_true",
        default=True,
        help="If enabled, run 2_model_differences.py after evaluation.",
    )
    parser.add_argument(
        "--fine_tune_best_model",
        action="store_true",
        default=True,
        help="If enabled, run 3_retrain_best_model_and_evaluate.py on the best model.",
    )
    parser.add_argument(
        "--force_features",
        nargs="+",
        default=None,
        help=(
            "Feature names to force into the model (bypass UnivariateFeatureSelector). "
            "E.g. --force_features sex → sex is always retained as covariate. "
            "Listed features will NOT be dropped from X."
        ),
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        default=None,
        help=(
            "Grid of ratio values R for the inner hyperparameter search. "
            "Accepts numbers (e.g. 0.04 5) and/or strings like 'p-0.05'. "
            "Default is a comprehensive sweep covering four orders of magnitude."
        ),
    )
    parser.add_argument("-v", "--verbose", action="count", default=0, help="Increase logging (-v=INFO, -vv=DEBUG)")
    args = parser.parse_args()

    setup_logging(args.verbose)

    # --- Load data ---
    df = pd.read_csv(args.csv, sep="\t", index_col="ID")
    if "Label" not in df.columns:
        raise ValueError("Input must contain a column named 'Label'.")

    # --- NaN cleanup (e.g. features dropped by ComBat restored as NaN) ---
    feature_cols_all = [c for c in df.columns if c != "Label"]
    n_nan_cols = df[feature_cols_all].isna().any().sum()
    if n_nan_cols > 0:
        log_info(f"NaN cleanup: {n_nan_cols} columns with NaN found.")
        # 1) Drop columns with >50% NaN
        thresh = int(len(df) * 0.5)
        label_col = df["Label"].copy()
        df = df.drop(columns=["Label"]).dropna(axis=1, thresh=thresh)
        # 2) Fill remaining NaN with column mean
        col_means = df.mean()
        df = df.fillna(col_means)
        # 3) Drop any column whose mean was also NaN (all-NaN survived thresh)
        df = df.dropna(axis=1)
        df = pd.concat([label_col, df], axis=1).copy()
        log_info(f"After cleanup: {df.shape[1] - 1} features, {df.isna().sum().sum()} NaN remaining.")

    y = df["Label"].values.astype(int)
    le = LabelEncoder()
    y = le.fit_transform(y)

    X = df.drop(columns=["Label"])

    # Normalize forced feature names to existing columns
    force_features: list = []
    if args.force_features:
        for name in args.force_features:
            match = next((c for c in X.columns if c.lower() == name.lower()), None)
            if match is not None:
                force_features.append(match)
            else:
                log_warn(f"Forced feature '{name}' not found in CSV columns — ignoring.")
        if force_features:
            log_info(f"Forced features (always kept by selector): {force_features}")

    # Drop 'sex' if present AND not in force_features — reserved for post-hoc stratified metrics
    forced_lower = {f.lower() for f in force_features}
    sex_cols_drop = [c for c in X.columns if c.lower() == "sex" and c.lower() not in forced_lower]
    if sex_cols_drop:
        X = X.drop(columns=sex_cols_drop)
        log_info(f"Dropped sex column(s) from features (reserved for stratified post-hoc analysis): {sex_cols_drop}")

    # Ratio grid for inner hyperparameter search
    ratios = args.ratios if args.ratios is not None else (default_ratios())

    # Results directory
    experiment_dir = args.results_base / args.feature_strategy / "radiomics_experiment"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    log_info(f"Results will be saved in: {experiment_dir}")

    # ---------------------------------------------------------------
    # EXPLORATORY: full-dataset univariate ranking for visualisation
    # This block ranks features on the COMPLETE dataset for plotting
    # purposes only. It is NOT used to filter X before model training.
    # ---------------------------------------------------------------
    if args.feature_strategy == "most_discriminant":
        log_info(">> Exploratory feature ranking on full dataset (visualisation only, not used for model selection)...")
        fs_dir = experiment_dir / "feature_selection_exploratory"
        images_dir = fs_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        feature_names_list: List[str] = []
        sensitivity_list: List[float] = []
        specificity_list: List[float] = []
        auc_list: List[float] = []
        threshold_list: List[float] = []
        test_type_list: List[str] = []
        pvalue_list: List[float] = []
        pos_vs_neg_list: List[str] = []

        for column in X.columns:
            _, p_norm = shapiro(X[column])
            a_dist = X[column][y == 0]
            b_dist = X[column][y == 1]

            feature_names_list.append(column)
            if p_norm > 0.05:
                test_type_list.append("t-test")
                _, pval = ttest_ind(a_dist, b_dist)
            else:
                test_type_list.append("mann-whitney U-test")
                _, pval = mannwhitneyu(a_dist, b_dist, alternative="two-sided")
            pvalue_list.append(float(pval))

            fpr, tpr, thresholds = metrics.roc_curve(y, X[column], pos_label=1)
            auc_val = metrics.auc(fpr, tpr)
            pos_vs_neg = ">"
            if auc_val < 0.5:
                fpr, tpr, thresholds = metrics.roc_curve(y, X[column], pos_label=0)
                auc_val = metrics.auc(fpr, tpr)
                pos_vs_neg = "<"
            auc_list.append(float(auc_val))
            pos_vs_neg_list.append(pos_vs_neg)

            roc_df = pd.DataFrame(
                {"fpr": fpr, "tpr": tpr, "1-fpr": 1 - fpr, "tf": tpr - (1 - fpr), "thresholds": thresholds}
            )
            cutoff_df = roc_df.iloc[(roc_df.tf - 0).abs().argsort()[:1]]
            sensitivity_list.append(float(cutoff_df["tpr"].values[0]))
            specificity_list.append(float(cutoff_df["1-fpr"].values[0]))
            threshold_list.append(float(cutoff_df["thresholds"].values[0]))

        exploratory_df = pd.DataFrame(
            list(zip(auc_list, pos_vs_neg_list, threshold_list, sensitivity_list,
                     specificity_list, test_type_list, pvalue_list)),
            index=feature_names_list,
            columns=["AUC", "Pos.vs.Neg.", "Cutoff-Threshold", "Sensitivity",
                     "Specificity", "Test", "p-value"],
        ).sort_values(by="p-value", ascending=True)

        exploratory_csv = fs_dir / "exploratory_feature_ranking.csv"
        exploratory_df.to_csv(exploratory_csv)
        log_info(f"  --> Exploratory ranking saved: {exploratory_csv}")

        # Violin and ROC plots for top-20 features (exploratory only)
        top_20 = exploratory_df.index[:20]
        for rank, feature_name in enumerate(top_20, start=1):
            safe_feat_name = feature_name.replace("/", "_")
            feat_folder = images_dir / f"{rank}_{safe_feat_name}"
            feat_folder.mkdir(parents=True, exist_ok=True)

            plt.figure(figsize=(9, 9))
            sns.violinplot(x=y, y=df[feature_name], color="grey")
            plt.title(f"Distribution of {feature_name}", fontsize=14)
            plt.xlabel("Classes")
            plt.xticks([0, 1], ["control", "disease"], fontsize=12)
            plt.savefig(feat_folder / f"{safe_feat_name}_violinplot.png", dpi=DPI)
            plt.close()

            fpr, tpr, _ = metrics.roc_curve(y, df[feature_name], pos_label=1)
            auc_val = metrics.auc(fpr, tpr)
            plt.figure(figsize=(6, 6))
            plt.plot(fpr, tpr, marker=".", label=f"{feature_name} (AUC={auc_val:.3f})")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend()
            plt.title(f"ROC: {feature_name}")
            plt.savefig(feat_folder / f"{safe_feat_name}_ROC.png", dpi=DPI)
            plt.close()

    # ---------------------------------------------------------------
    # CV training & evaluation
    # Feature selection is nested inside each fold via GridSearchCV.
    # ---------------------------------------------------------------
    log_info(
        f">> Starting CV: k={args.n_splits} folds, {args.n_repeats} repetitions "
        f"({args.n_splits * args.n_repeats} total splits). "
        f"Inner ratio grid: {len(ratios)} values."
    )

    models = get_models(random_state=42, always_keep=force_features or None)
    all_results: List[Dict] = []
    preds_data: List[Dict] = []

    csv_basename = Path(args.csv).stem
    feat_str = args.feature_strategy
    checkpoint_dir = experiment_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for model_name, model in models:
        ckpt_results = checkpoint_dir / f"results_{model_name.replace(' ', '_')}.pkl"
        ckpt_preds = checkpoint_dir / f"preds_{model_name.replace(' ', '_')}.pkl"

        if ckpt_results.exists() and ckpt_preds.exists():
            import pickle
            log_info(f"[checkpoint] Skipping {model_name} — loading from {ckpt_results}")
            with open(ckpt_results, "rb") as f:
                fold_metrics_list = pickle.load(f)
            with open(ckpt_preds, "rb") as f:
                pred_vals = pickle.load(f)
        else:
            log_info(f"Evaluating {model_name}...")
            fold_metrics_list, pred_vals = evaluate_model(
                model,
                X,
                y,
                ratios=ratios,
                n_splits=args.n_splits,
                n_repeats=args.n_repeats,
                base_random_state=42,
            )
            import pickle
            with open(ckpt_results, "wb") as f:
                pickle.dump(fold_metrics_list, f)
            with open(ckpt_preds, "wb") as f:
                pickle.dump(pred_vals, f)
            log_info(f"[checkpoint] Saved {model_name} to {checkpoint_dir}")

        for fold_metrics in fold_metrics_list:
            fold_metrics["Classifier"] = model_name
            all_results.append(fold_metrics)
        preds_data.append({"Classifier": model_name, "folds": pred_vals["folds"]})

    df_results = pd.DataFrame(all_results)
    fixed_cols = ["Classifier", "Fold", "Repeat", "best_ratio", "n_features_selected"]
    other_cols = [c for c in df_results.columns if c not in fixed_cols]
    df_results = df_results[fixed_cols + other_cols].sort_values(by=["Classifier", "Fold"])

    results_filename = f"results_{csv_basename}_{feat_str}.csv"
    results_filepath = experiment_dir / results_filename
    df_results.to_csv(results_filepath, index=False)
    log_info(f"Results saved to '{results_filepath}'")

    # Save raw per-fold predictions
    records_for_csv: List[Dict] = []
    for item in preds_data:
        clf_name = item["Classifier"]
        for fold_info in item["folds"]:
            records_for_csv.append(
                {
                    "Classifier": clf_name,
                    "Fold": fold_info["fold_index"],
                    "Repeat": fold_info["Repeat"],
                    "best_ratio": fold_info["best_ratio"],
                    "n_features_selected": len(fold_info["selected_features"]),
                    "y_val": fold_info["y_val"].tolist(),
                    "y_pred": fold_info["y_val_pred"].tolist(),
                    "y_prob": [] if fold_info["y_val_prob"] is None else fold_info["y_val_prob"].tolist(),
                }
            )
    df_preds = pd.DataFrame(records_for_csv)
    preds_filename = f"preds_{csv_basename}_{feat_str}.csv"
    preds_filepath = experiment_dir / preds_filename
    df_preds.to_csv(preds_filepath, index=False)
    log_info(f"Predictions saved to '{preds_filepath}'")

    # Save per-fold selected features (one row per fold per classifier)
    feat_records: List[Dict] = []
    for item in preds_data:
        clf_name = item["Classifier"]
        for fold_info in item["folds"]:
            feat_records.append(
                {
                    "Classifier": clf_name,
                    "Fold": fold_info["fold_index"],
                    "Repeat": fold_info["Repeat"],
                    "best_ratio": fold_info["best_ratio"],
                    "selected_features": "|".join(str(f) for f in fold_info["selected_features"]),
                }
            )
    df_feats = pd.DataFrame(feat_records)
    feats_filepath = experiment_dir / f"selected_features_{csv_basename}_{feat_str}.csv"
    df_feats.to_csv(feats_filepath, index=False)
    log_info(f"Per-fold selected features saved to '{feats_filepath}'")

    # --- Tabla resumen: mejor R, k por fórmula, features al 50% por clasificador ---
    from collections import Counter as _Counter
    n_train_approx = int(len(y) * (args.n_splits - 1) / args.n_splits)
    summary_rows = []
    for clf_name in df_feats["Classifier"].unique():
        df_clf = df_feats[df_feats["Classifier"] == clf_name]
        n_folds_clf = len(df_clf)
        best_r = df_clf["best_ratio"].mode()[0]
        k_formula = int(n_train_approx // best_r)
        all_feats_clf = []
        for row in df_clf["selected_features"]:
            all_feats_clf.extend(str(row).split("|"))
        c = _Counter(all_feats_clf)
        k_50pct = sum(1 for v in c.values() if v >= n_folds_clf * 0.5)
        summary_rows.append({
            "Classifier": clf_name,
            "best_R_mode": best_r,
            "k_formula (n_train//R)": k_formula,
            "features_50pct_threshold": k_50pct,
        })
    df_summary = pd.DataFrame(summary_rows).sort_values("best_R_mode")
    summary_filepath = experiment_dir / f"feature_selection_summary_{csv_basename}_{feat_str}.csv"
    df_summary.to_csv(summary_filepath, index=False)
    log_info(f"Feature selection summary saved to '{summary_filepath}'")
    log_info(f"\n{df_summary.to_string(index=False)}")

    # --- Mean ROC curves with ±1 SD band (Revisor 4 C4) ---
    log_info("\nGenerating mean ROC curves across all folds and repetitions...")

    roc_dir = experiment_dir / "ROC_curves"
    roc_dir.mkdir(parents=True, exist_ok=True)

    my_colors = ["#0072B2", "#009E73", "#D55E00", "#CC78BC", "#DE8F05", "#56B4E9"]
    my_palette = sns.color_palette(my_colors)
    fixed_classifiers = ["SVM", "Logistic Regression", "Random Forest", "Naive Bayes", "KNN", "Gradient Boosting"]
    color_mapping: Dict[str, tuple] = {clf: my_palette[i] for i, clf in enumerate(fixed_classifiers)}

    mean_auc_per_clf: Dict[str, float] = {}
    individual_curves: List[Dict] = []  # for supplementary figure

    # Common FPR grid for interpolation
    mean_fpr = np.linspace(0, 1, 200)

    fig_mean, ax_mean = plt.subplots(figsize=(8, 6))

    for clf_name in fixed_classifiers:
        clf_folds = [f for item in preds_data if item["Classifier"] == clf_name for f in item["folds"]]
        if not clf_folds:
            continue

        tprs_interp = []
        aucs = []
        for fold_info in clf_folds:
            y_true = fold_info["y_val"]
            y_prob = fold_info["y_val_prob"]
            if y_prob is None:
                continue
            try:
                fpr_f, tpr_f, _ = metrics.roc_curve(y_true, y_prob, pos_label=1)
                auc_f = metrics.auc(fpr_f, tpr_f)
                tprs_interp.append(np.interp(mean_fpr, fpr_f, tpr_f))
                tprs_interp[-1][0] = 0.0
                aucs.append(auc_f)
                individual_curves.append(
                    {"classifier": clf_name, "fold": fold_info["fold_index"],
                     "fpr": fpr_f, "tpr": tpr_f, "auc": auc_f}
                )
            except Exception:
                continue

        if not tprs_interp:
            continue

        mean_tpr = np.mean(tprs_interp, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs_interp, axis=0)
        mean_auc = float(np.mean(aucs))
        mean_auc_per_clf[clf_name] = mean_auc

        color = color_mapping.get(clf_name, "black")
        ax_mean.plot(mean_fpr, mean_tpr, color=color,
                     label=f"{clf_name} (mean AUC={mean_auc:.3f})", lw=2)
        ax_mean.fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr,
                              color=color, alpha=0.15)

    ax_mean.plot([0, 1], [0, 1], linestyle="--", color="gray", label="_nolegend_")
    ax_mean.set_xlabel("False Positive Rate", fontsize=12, labelpad=10)
    ax_mean.set_ylabel("True Positive Rate", fontsize=12, labelpad=10)
    ax_mean.set_title(
        f"Mean ROC curves ± 1 SD\n(k={args.n_splits} folds × {args.n_repeats} repetitions)", fontsize=13
    )
    ax_mean.legend(fontsize=10)
    fig_mean.tight_layout()
    mean_roc_path = roc_dir / "roc_mean_all_folds.png"
    plt.savefig(mean_roc_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig_mean)
    log_info(f"Mean ROC curve saved to: {mean_roc_path}")

    # Supplementary: individual fold ROC curves
    fig_ind, ax_ind = plt.subplots(figsize=(10, 7))
    for info in individual_curves:
        clf_name = info["classifier"]
        ax_ind.plot(info["fpr"], info["tpr"],
                    color=color_mapping.get(clf_name, "black"), alpha=0.2, lw=0.8)
    ax_ind.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax_ind.set_xlabel("False Positive Rate", fontsize=12)
    ax_ind.set_ylabel("True Positive Rate", fontsize=12)
    ax_ind.set_title("Individual fold ROC curves (supplementary)", fontsize=13)
    fig_ind.tight_layout()
    supp_roc_path = roc_dir / "roc_individual_folds_supplementary.png"
    plt.savefig(supp_roc_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig_ind)
    log_info(f"Individual fold ROC curves (supplementary) saved to: {supp_roc_path}")

    # Best classifier by mean AUC (for fine-tuning step)
    best_model_name = max(mean_auc_per_clf, key=mean_auc_per_clf.get) if mean_auc_per_clf else None

    # --- Optional: model comparisons & fine-tuning ---
    if args.calculate_differences:
        log_info("\nRunning model comparisons (2_model_differences.py)...")
        model_diff_dir = experiment_dir / "model_differences"
        model_diff_dir.mkdir(parents=True, exist_ok=True)
        script_dir = Path(__file__).parent
        postprocess_cmd = [
            "python3", str(script_dir / "2_model_differences.py"),
            "--csv_preds", preds_filepath,
            "--csv_results", results_filepath,
            "--metric", "val_auc",
            "--alpha", "0.05",
            "--outdir", model_diff_dir,
            "-v",
        ]
        subprocess.call(postprocess_cmd)
    else:
        log_info("\nSkipping model comparisons.")

    if args.fine_tune_best_model and best_model_name is not None:
        model_mapping = {
            "SVM": "SVM",
            "Logistic Regression": "LogisticRegression",
            "Random Forest": "RandomForest",
            "Naive Bayes": "NaiveBayes",
            "KNN": "KNN",
            "Gradient Boosting": "GradientBoosting",
        }
        best_model_finetune = model_mapping.get(best_model_name, best_model_name)
        log_info(f"Fine-tuning best model: {best_model_finetune}")

        # Generate variables file: most frequent features selected across folds for best model
        from collections import Counter
        df_feats_loaded = pd.read_csv(feats_filepath)
        df_best = df_feats_loaded[df_feats_loaded["Classifier"] == best_model_name]
        all_feats: list = []
        for row in df_best["selected_features"]:
            all_feats.extend(str(row).split("|"))
        n_folds_best = len(df_best)
        min_count = int(n_folds_best * 0.5)
        top_feats = [f for f, count in Counter(all_feats).most_common() if count >= min_count]
        log_info(f"Features retained (≥50% of folds, min_count={min_count}): {len(top_feats)} of {len(Counter(all_feats))} unique")
        variables_filepath = experiment_dir / f"best_model_variables_{best_model_finetune}.txt"
        variables_filepath.write_text("\n".join(top_feats), encoding="utf-8")
        log_info(f"Variables file saved to: {variables_filepath}")

        fine_tune_cmd = [
            "python3", str(Path(__file__).parent / "3_retrain_best_model_and_evaluate.py"),
            "--csv", str(args.csv),
            "--model", best_model_finetune,
            "--variables", str(variables_filepath),
            "-v",
        ]
        if force_features:
            fine_tune_cmd.extend(["--force_features", *force_features])
        subprocess.call(fine_tune_cmd)
    else:
        log_warning("Skipping best-model fine-tuning.")


if __name__ == "__main__":
    main()
