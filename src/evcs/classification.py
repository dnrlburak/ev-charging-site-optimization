"""Stage 6 — auxiliary classification (plan stage 6; report sections 2 and 5).

Target: has_public_charger (tract has >= 1 open public station). Features: demand
features only (leakage rule), "all" (14) and "selected" (5) sets from feature_sets.json,
taken from tract_transformed.parquet (log1p applied, not scaled; scaling happens inside
each fold).

Models: Decision Tree, Random Forest, kNN, Gaussian Naive Bayes, each a
StandardScaler -> classifier pipeline. Evaluation is nested cross-validation:
  outer: stratified 10-fold (random_state 42) -> the reported scores
  inner: stratified 5-fold GridSearchCV on the training part of each outer fold
         (balanced accuracy) -> model selection without touching the outer test fold
Metrics per outer fold: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC.

Out-of-fold probabilities are kept; tracts with a high predicted probability of having a
charger but no station are the model-flagged service gaps used in stage 7.
"""

from __future__ import annotations

import json
import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from evcs import viz
from evcs.config import RANDOM_STATE, ROOT, load_config, path
from evcs.features import DEMAND_FEATURES, TARGET

log = logging.getLogger(__name__)

MODEL_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "kNN",
    "naive_bayes": "Naive Bayes",
}
FEATURE_SETS = {"all": "classification_all", "selected": "classification_selected"}
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]


def _cfg() -> dict:
    return load_config()["classification"]


def _table(df: pd.DataFrame, name: str) -> None:
    out = path("tables") / name
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows)", out.relative_to(ROOT), len(df))


def make_estimator(name: str):
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=_cfg()["rf_trees"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    if name == "knn":
        return KNeighborsClassifier()  # no class_weight option in sklearn
    if name == "naive_bayes":
        return GaussianNB()  # no class_weight option; priors estimated from data
    raise ValueError(name)


def make_search(name: str) -> GridSearchCV:
    c = _cfg()
    pipe = Pipeline([("scale", StandardScaler()), ("clf", make_estimator(name))])
    grid = {f"clf__{k}": v for k, v in c["grids"][name].items()}
    inner = StratifiedKFold(n_splits=c["inner_folds"], shuffle=True, random_state=RANDOM_STATE)
    return GridSearchCV(pipe, grid, cv=inner, scoring=c["selection_metric"], n_jobs=-1)


def fold_metrics(y_true, y_pred, proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def nested_cv(X: pd.DataFrame, y: pd.Series, name: str):
    """Outer stratified k-fold with inner GridSearchCV.

    Returns fold metrics, out-of-fold P(class 1), out-of-fold predictions, best params.
    """
    outer = StratifiedKFold(n_splits=_cfg()["cv_folds"], shuffle=True, random_state=RANDOM_STATE)
    proba = np.full(len(y), np.nan)
    pred = np.full(len(y), -1, dtype=int)
    rows, params = [], []
    for fold, (tr, te) in enumerate(outer.split(X, y), start=1):
        search = make_search(name).fit(X.iloc[tr], y.iloc[tr])
        p = search.predict_proba(X.iloc[te])[:, 1]
        yhat = search.predict(X.iloc[te])
        proba[te], pred[te] = p, yhat
        rows.append({"fold": fold, **fold_metrics(y.iloc[te], yhat, p)})
        params.append({k.removeprefix("clf__"): v for k, v in search.best_params_.items()})
    return pd.DataFrame(rows), proba, pred, params


def run(force: bool = False) -> pd.DataFrame:
    c = _cfg()
    df = pd.read_parquet(path("processed") / "tract_transformed.parquet")
    sets = json.loads((path("processed") / "feature_sets.json").read_text(encoding="utf-8"))
    y = df[TARGET].astype(int)

    dist = y.value_counts().sort_index()
    _table(
        pd.DataFrame(
            {
                TARGET: dist.index,
                "label": ["no public charger", "has public charger"],
                "tracts": dist.values,
                "pct": (100 * dist / dist.sum()).round(1).values,
            }
        ),
        "class_distribution.csv",
    )

    comparison, folds_all, param_rows, cms = [], [], [], {}
    oof = pd.DataFrame({"GEOID": df["GEOID"], TARGET: y})
    for set_label, set_key in FEATURE_SETS.items():
        feats = sets[set_key]
        leak = set(feats) - set(DEMAND_FEATURES)
        if leak:
            raise RuntimeError(f"leakage: non-demand features in classification set: {leak}")
        X = df[feats]
        for name, title in MODEL_NAMES.items():
            folds, proba, pred, params = nested_cv(X, y, name)
            oof[f"proba_{name}_{set_label}"] = proba
            oof[f"pred_{name}_{set_label}"] = pred
            cms[(title, set_label)] = confusion_matrix(y, pred, labels=[0, 1])

            summary = {"model": title, "feature_set": set_label, "n_features": len(feats)}
            for m in METRICS:
                summary[f"{m}_mean"] = folds[m].mean()
                summary[f"{m}_std"] = folds[m].std(ddof=1)
            comparison.append(summary)
            folds_all.append(folds.assign(model=title, feature_set=set_label))
            for p, n in Counter(json.dumps(p, sort_keys=True) for p in params).most_common():
                param_rows.append(
                    {"model": title, "feature_set": set_label, "params": p, "outer_folds": n}
                )
            log.info(
                "%-13s %-8s acc=%.3f±%.3f bal=%.3f F1=%.3f AUC=%.3f",
                title,
                set_label,
                summary["accuracy_mean"],
                summary["accuracy_std"],
                summary["balanced_accuracy_mean"],
                summary["f1_mean"],
                summary["roc_auc_mean"],
            )

    comp = pd.DataFrame(comparison)
    _table(comp.round(4), "classification_comparison.csv")
    folds_df = pd.concat(folds_all, ignore_index=True)
    _table(folds_df.round(4), "classification_folds.csv")
    _table(pd.DataFrame(param_rows), "classification_best_params.csv")

    # Best configuration by the selection metric -> model-flagged service gaps
    metric = c["selection_metric"]
    best = comp.loc[comp[f"{metric}_mean"].idxmax()]
    best_key = next(k for k, v in MODEL_NAMES.items() if v == best["model"])
    best_col = f"proba_{best_key}_{best['feature_set']}"
    oof["best_proba"] = oof[best_col]
    oof["model_flagged_gap"] = (oof[TARGET] == 0) & (oof["best_proba"] >= c["gap_probability"])
    oof.to_parquet(path("processed") / "classification_oof.parquet", index=False)
    meta = {
        "best_model": best["model"],
        "best_feature_set": best["feature_set"],
        "selection_metric": metric,
        "best_score": round(float(best[f"{metric}_mean"]), 4),
        "gap_probability": c["gap_probability"],
        "n_flagged": int(oof["model_flagged_gap"].sum()),
    }
    (path("processed") / "classification_meta.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "best: %s (%s features), %s %.3f; model-flagged gaps: %d tracts",
        best["model"],
        best["feature_set"],
        metric,
        best[f"{metric}_mean"],
        meta["n_flagged"],
    )

    viz.classification_comparison(comp)
    viz.confusion_matrices(cms, list(MODEL_NAMES.values()))
    return comp
