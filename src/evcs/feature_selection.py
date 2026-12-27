"""Stage 4 — feature selection (plan stage 4; report section 4).

Clustering (demand + supply features, from tract_transformed.parquet):
  1. VarianceThreshold on min-max scaled features (near-constant features out)
  2. correlation filter: for every pair with |r| > corr_threshold, drop the member with
     the higher mean |r| to all other remaining features (caret's findCorrelation rule);
     every drop is logged with its partner and reason.

Classification (demand features only — leakage rule):
  1. mutual_info_classif ranking (Python counterpart of Orange's Rank / Information Gain)
  2. RFE ranking with a RandomForest
  3. for each ranking, top-k for k = 1..n scored by stratified 10-fold CV with the same
     RandomForest; k is the smallest whose mean is within one standard error of the best
     (one-SE rule); the ranking with the higher score at its chosen k wins.

Output: data/processed/feature_sets.json with clustering_all / clustering_selected /
classification_all / classification_selected, plus tables in outputs/tables.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, VarianceThreshold, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler

from evcs.config import RANDOM_STATE, ROOT, load_config, path
from evcs.features import DEMAND_FEATURES, SUPPLY_FEATURES, TARGET
from evcs.preprocessing import BINARY_FEATURES

log = logging.getLogger(__name__)

CLUSTERING_ALL = DEMAND_FEATURES + SUPPLY_FEATURES
CLASSIFICATION_ALL = list(DEMAND_FEATURES)


def _table(df: pd.DataFrame, name: str) -> None:
    out = path("tables") / name
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows)", out.relative_to(ROOT), len(df))


def _rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=load_config()["feature_selection"]["rf_trees"],
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _cv() -> StratifiedKFold:
    folds = load_config()["classification"]["cv_folds"]
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)


# --------------------------------------------------------------------------- clustering


def variance_filter(X: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    thr = load_config()["feature_selection"]["variance_threshold"]
    Xm = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns)
    vt = VarianceThreshold(threshold=thr).fit(Xm)
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "variance_minmax": vt.variances_.round(5),
            "threshold": thr,
            "kept": vt.get_support(),
        }
    )
    return list(X.columns[vt.get_support()]), table


def correlation_filter(X: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    thr = load_config()["feature_selection"]["corr_threshold"]
    corr = X.corr().abs()
    keep = list(X.columns)
    drops = []
    pairs = (
        corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        .stack()
        .dropna()
        .sort_values(ascending=False)
    )
    for (a, b), r in pairs.items():
        if r <= thr:
            break
        if a not in keep or b not in keep:
            continue
        others = [c for c in keep if c not in (a, b)]
        mean_a = corr.loc[a, others].mean()
        mean_b = corr.loc[b, others].mean()
        drop, stay = (a, b) if mean_a >= mean_b else (b, a)
        keep.remove(drop)
        drops.append(
            {
                "dropped": drop,
                "kept_partner": stay,
                "abs_r": round(float(r), 3),
                "mean_abs_r_dropped": round(float(max(mean_a, mean_b)), 3),
                "mean_abs_r_kept": round(float(min(mean_a, mean_b)), 3),
                "reason": f"|r| = {r:.3f} > {thr}; higher mean |r| with remaining features",
            }
        )
        log.info("corr filter: drop %s (keeps %s, |r|=%.3f)", drop, stay, r)
    return keep, pd.DataFrame(drops)


# --------------------------------------------------------------------------- classification


def mi_ranking(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    discrete = np.array([c in BINARY_FEATURES for c in X.columns])
    mi = mutual_info_classif(X, y, discrete_features=discrete, random_state=RANDOM_STATE)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False)


def rfe_ranking(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    rfe = RFE(_rf(), n_features_to_select=1, step=1).fit(X, y)
    return pd.Series(rfe.ranking_, index=X.columns).sort_values()


def topk_scores(X: pd.DataFrame, y: pd.Series, order: list[str], method: str) -> pd.DataFrame:
    metric = load_config()["feature_selection"]["topk_metric"]
    rows = []
    for k in range(1, len(order) + 1):
        s = cross_val_score(_rf(), X[order[:k]], y, cv=_cv(), scoring=metric)
        rows.append(
            {
                "method": method,
                "k": k,
                "features": ", ".join(order[:k]),
                f"{metric}_mean": s.mean(),
                f"{metric}_std": s.std(ddof=1),
                f"{metric}_se": s.std(ddof=1) / np.sqrt(len(s)),
            }
        )
    return pd.DataFrame(rows)


def choose_k(scores: pd.DataFrame) -> tuple[int, float]:
    metric = load_config()["feature_selection"]["topk_metric"]
    mean, se = scores[f"{metric}_mean"], scores[f"{metric}_se"]
    best = int(mean.idxmax())
    ok = scores[mean >= mean[best] - se[best]]
    row = ok.loc[ok["k"].idxmin()]
    return int(row["k"]), float(row[f"{metric}_mean"])


# --------------------------------------------------------------------------- stage


def run(force: bool = False) -> dict:
    cfg = load_config()["feature_selection"]
    df = pd.read_parquet(path("processed") / "tract_transformed.parquet")
    log.info("input tract_transformed: %d rows x %d cols", *df.shape)

    # ---- clustering
    after_var, var_table = variance_filter(df[CLUSTERING_ALL])
    _table(var_table, "fs_clustering_variance.csv")
    clustering_selected, corr_table = correlation_filter(df[after_var])
    _table(corr_table, "fs_clustering_correlation_drops.csv")

    # ---- classification
    X, y = df[CLASSIFICATION_ALL], df[TARGET]
    mi = mi_ranking(X, y)
    rfe = rfe_ranking(X, y)
    rank_table = pd.DataFrame(
        {
            "feature": CLASSIFICATION_ALL,
            "mutual_info": [round(float(mi[c]), 4) for c in CLASSIFICATION_ALL],
            "mi_rank": [int(mi.index.get_loc(c)) + 1 for c in CLASSIFICATION_ALL],
            "rfe_rank": [int(rfe[c]) for c in CLASSIFICATION_ALL],
        }
    ).sort_values("mi_rank")
    _table(rank_table, "fs_classification_ranking.csv")

    curves = []
    choice = {}
    for method, order in [("mutual_info", list(mi.index)), ("rfe_rf", list(rfe.index))]:
        sc = topk_scores(X, y, order, method)
        k, score = choose_k(sc)
        choice[method] = {"k": k, "score": score, "features": order[:k]}
        curves.append(sc)
        log.info("%s: chosen k=%d (%s %.4f)", method, k, cfg["topk_metric"], score)
    _table(pd.concat(curves, ignore_index=True).round(4), "fs_classification_topk_cv.csv")

    winner = max(choice, key=lambda m: (choice[m]["score"], -choice[m]["k"]))
    classification_selected = choice[winner]["features"]

    leak = set(classification_selected) - set(DEMAND_FEATURES)
    if leak:
        raise RuntimeError(f"leakage: classification features outside demand set: {leak}")

    sets = {
        "clustering_all": CLUSTERING_ALL,
        "clustering_selected": clustering_selected,
        "classification_all": CLASSIFICATION_ALL,
        "classification_selected": classification_selected,
        "classification_selection": {
            "winner": winner,
            "metric": cfg["topk_metric"],
            "rule": cfg["topk_rule"],
            **{m: {"k": v["k"], "score": round(v["score"], 4)} for m, v in choice.items()},
        },
        "clustering_variance_removed": [f for f in CLUSTERING_ALL if f not in after_var],
        "clustering_correlation_removed": corr_table["dropped"].tolist() if len(corr_table) else [],
    }
    out = path("processed") / "feature_sets.json"
    out.write_text(json.dumps(sets, indent=2), encoding="utf-8")
    log.info(
        "clustering: %d -> %d features; classification: %d -> %d features (%s)",
        len(CLUSTERING_ALL),
        len(clustering_selected),
        len(CLASSIFICATION_ALL),
        len(classification_selected),
        winner,
    )
    log.info("wrote %s", out.relative_to(ROOT))
    return sets
