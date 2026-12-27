"""Stage 5 — clustering (plan stage 5; report sections 2 and 5).

Three algorithms on the standardized tract features (tract_scaled.parquet), each on the
"all" (20) and "selected" (15) clustering feature sets:
  * K-Means, k = 2..10 scanned (inertia/elbow, silhouette, Davies-Bouldin, Calinski-Harabasz)
  * Agglomerative clustering with Ward linkage, same k range
  * DBSCAN, eps from the k-distance curve x min_samples grid; noise share reported
The final comparison uses the common k (config clustering.final_k) for K-Means and Ward and
the DBSCAN setting chosen by rule (>=2 clusters, noise <= max_noise, best silhouette).
Stability: ARI between full-data labels and labels from refits on 20 bootstrap samples.

Clustering has no accuracy; internal validity indices (silhouette, DB, CH) and ARI
stability play that role. DBSCAN indices are computed on non-noise points only.

Outputs:
  outputs/tables/cluster_k_scan.csv, dbscan_scan.csv, clustering_comparison.csv,
  cluster_profiles.csv
  data/processed/cluster_labels.parquet (labels of every final configuration + primary)
  figures: elbow/silhouette, k-distance, dendrogram
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from evcs import viz
from evcs.config import RANDOM_STATE, ROOT, load_config, path

log = logging.getLogger(__name__)

FEATURE_SETS = ("clustering_all", "clustering_selected")
SET_LABEL = {"clustering_all": "all", "clustering_selected": "selected"}


def _cfg() -> dict:
    return load_config()["clustering"]


def _table(df: pd.DataFrame, name: str) -> None:
    out = path("tables") / name
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows)", out.relative_to(ROOT), len(df))


# --------------------------------------------------------------------------- models


def make_model(algorithm: str, params: dict):
    if algorithm == "kmeans":
        return KMeans(
            n_clusters=params["k"], n_init=_cfg()["kmeans_n_init"], random_state=RANDOM_STATE
        )
    if algorithm == "ward":
        return AgglomerativeClustering(n_clusters=params["k"], linkage="ward")
    if algorithm == "dbscan":
        return DBSCAN(eps=params["eps"], min_samples=params["min_samples"])
    raise ValueError(algorithm)


def internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    """Silhouette / DB / CH on non-noise points; NaN if fewer than 2 clusters."""
    mask = labels >= 0
    n_clusters = len(set(labels[mask]))
    out = {
        "n_clusters": n_clusters,
        "noise_pct": round(100 * float((~mask).mean()), 2),
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }
    if n_clusters >= 2:
        Xm, lm = X[mask], labels[mask]
        out.update(
            silhouette=silhouette_score(Xm, lm),
            davies_bouldin=davies_bouldin_score(Xm, lm),
            calinski_harabasz=calinski_harabasz_score(Xm, lm),
        )
    return out


# --------------------------------------------------------------------------- scans


def k_scan(X: np.ndarray, set_name: str) -> pd.DataFrame:
    c = _cfg()
    rows = []
    for k in range(c["k_min"], c["k_max"] + 1):
        for alg in ("kmeans", "ward"):
            model = make_model(alg, {"k": k}).fit(X)
            m = internal_metrics(X, model.labels_)
            rows.append(
                {
                    "algorithm": alg,
                    "feature_set": SET_LABEL[set_name],
                    "k": k,
                    "inertia": getattr(model, "inertia_", np.nan),
                    **m,
                    "min_cluster_size": int(np.bincount(model.labels_).min()),
                }
            )
    return pd.DataFrame(rows)


def _min_samples_grid(n_features: int) -> list[int]:
    out = []
    for v in _cfg()["dbscan_min_samples"]:
        out.append(2 * n_features if v == "2d" else int(v))
    return sorted(set(out))


def k_distance(X: np.ndarray, min_samples: int) -> np.ndarray:
    """Sorted distance of each point to its min_samples-th neighbour (itself included)."""
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    return np.sort(nn.kneighbors(X)[0][:, -1])


def dbscan_scan(X: np.ndarray, set_name: str) -> tuple[pd.DataFrame, dict | None]:
    c = _cfg()
    q_lo, q_hi = c["dbscan_eps_quantiles"]
    rows = []
    for ms in _min_samples_grid(X.shape[1]):
        kd = k_distance(X, ms)
        for eps in np.linspace(np.quantile(kd, q_lo), np.quantile(kd, q_hi), c["dbscan_eps_steps"]):
            labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            rows.append(
                {
                    "feature_set": SET_LABEL[set_name],
                    "min_samples": ms,
                    "eps": round(float(eps), 4),
                    **internal_metrics(X, labels),
                    "largest_cluster_pct": round(
                        100 * np.bincount(labels[labels >= 0]).max() / len(labels), 2
                    )
                    if (labels >= 0).any()
                    else 0.0,
                }
            )
    scan = pd.DataFrame(rows)
    ok = scan[(scan["n_clusters"] >= 2) & (scan["noise_pct"] <= 100 * c["dbscan_max_noise"])]
    if ok.empty:
        log.warning("DBSCAN (%s): no setting with >=2 clusters and acceptable noise", set_name)
        return scan, None
    best = ok.loc[ok["silhouette"].idxmax()]
    return scan, {"eps": float(best["eps"]), "min_samples": int(best["min_samples"])}


# --------------------------------------------------------------------------- stability


def bootstrap_ari(X: np.ndarray, algorithm: str, params: dict, full_labels: np.ndarray) -> list:
    """ARI between full-data labels and labels from a refit on a bootstrap sample.

    Each bootstrap sample draws n rows with replacement; the model is refit on it and the
    ARI is computed over the distinct tracts that were drawn (duplicates share a label).
    """
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(X)
    scores = []
    for _ in range(_cfg()["bootstrap_runs"]):
        idx = rng.integers(0, n, size=n)
        labels = make_model(algorithm, params).fit_predict(X[idx])
        uniq, first = np.unique(idx, return_index=True)
        scores.append(adjusted_rand_score(full_labels[uniq], labels[first]))
    return scores


# --------------------------------------------------------------------------- profiles


def profile(scaled: pd.DataFrame, clean: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Per-cluster means (original scale) + demand/supply z composites and a name."""
    c = _cfg()
    z = scaled.assign(cluster=labels).groupby("cluster")
    demand_z = z[c["demand_profile"]].mean().mean(axis=1)
    supply_z = (
        z[c["supply_profile_pos"]].mean().sum(axis=1)
        - z[c["supply_profile_neg"]].mean().sum(axis=1)
    ) / (len(c["supply_profile_pos"]) + len(c["supply_profile_neg"]))

    g = clean.assign(cluster=labels).groupby("cluster")
    prof = g.agg(
        n_tracts=("GEOID", "size"),
        ev_total=("ev_count", "sum"),
        population=("population", "sum"),
        stations_total=("n_stations", "sum"),
    )
    prof["ev_share_pct"] = (100 * prof["ev_total"] / prof["ev_total"].sum()).round(1)
    feats = load_config_feature_list()
    means = g[feats].mean().add_prefix("mean_")
    medians = g[["n_stations", "dist_nearest_charger_km"]].median().add_prefix("median_")
    prof = prof.join(medians).join(means)
    prof.insert(0, "demand_z", demand_z.round(3))
    prof.insert(1, "supply_z", supply_z.round(3))
    prof.insert(2, "gap_z", (demand_z - supply_z).round(3))
    prof.insert(
        0,
        "profile",
        [
            f"{_level(d)} demand / {_level(s)} supply"
            for d, s in zip(demand_z, supply_z, strict=True)
        ],
    )
    cand = prof[(prof["demand_z"] > 0) & (prof["supply_z"] < 0)]
    hdls = int(cand["gap_z"].idxmax()) if len(cand) else int(prof["gap_z"].idxmax())
    prof.insert(1, "is_high_demand_low_supply", prof.index == hdls)
    return prof.reset_index()


def _level(z: float, tol: float = 0.25) -> str:
    """'high' / 'average' / 'low' for a mean z-score (|z| < tol counts as average)."""
    return "high" if z >= tol else "low" if z <= -tol else "average"


def load_config_feature_list() -> list[str]:
    sets = json.loads((path("processed") / "feature_sets.json").read_text(encoding="utf-8"))
    return sets["clustering_all"]


# --------------------------------------------------------------------------- stage


def run(force: bool = False) -> pd.DataFrame:
    c = _cfg()
    scaled = pd.read_parquet(path("processed") / "tract_scaled.parquet")
    clean = pd.read_parquet(path("processed") / "tract_clean.parquet")
    if not (scaled["GEOID"].values == clean["GEOID"].values).all():
        raise RuntimeError("tract_scaled and tract_clean are not row-aligned")
    sets = json.loads((path("processed") / "feature_sets.json").read_text(encoding="utf-8"))

    k_scans, db_scans, kdist = [], [], {}
    comparison, labels_out = [], pd.DataFrame({"GEOID": scaled["GEOID"]})
    for set_name in FEATURE_SETS:
        feats = sets[set_name]
        X = scaled[feats].to_numpy()
        log.info("%s: %d tracts x %d features", set_name, *X.shape)

        k_scans.append(k_scan(X, set_name))
        scan, db_params = dbscan_scan(X, set_name)
        db_scans.append(scan)
        ms_plot = db_params["min_samples"] if db_params else _min_samples_grid(X.shape[1])[0]
        kdist[SET_LABEL[set_name]] = (k_distance(X, ms_plot), ms_plot, db_params)

        configs = [("kmeans", {"k": c["final_k"]}), ("ward", {"k": c["final_k"]})]
        if db_params:
            configs.append(("dbscan", db_params))
        for alg, params in configs:
            labels = make_model(alg, params).fit_predict(X)
            ari = bootstrap_ari(X, alg, params, labels)
            m = internal_metrics(X, labels)
            comparison.append(
                {
                    "algorithm": alg,
                    "feature_set": SET_LABEL[set_name],
                    "n_features": len(feats),
                    "params": ", ".join(f"{k}={v}" for k, v in params.items()),
                    **m,
                    "ari_mean": float(np.mean(ari)),
                    "ari_std": float(np.std(ari, ddof=1)),
                    "cluster_sizes": "/".join(
                        str(v) for v in sorted(np.bincount(labels[labels >= 0]), reverse=True)
                    ),
                }
            )
            labels_out[f"{alg}_{SET_LABEL[set_name]}"] = labels
            log.info(
                "%-6s %-8s %s: sil=%.3f DB=%.3f CH=%.1f noise=%.1f%% ARI=%.3f±%.3f",
                alg,
                SET_LABEL[set_name],
                params,
                m["silhouette"],
                m["davies_bouldin"],
                m["calinski_harabasz"],
                m["noise_pct"],
                np.mean(ari),
                np.std(ari, ddof=1),
            )

    k_scan_df = pd.concat(k_scans, ignore_index=True)
    _table(k_scan_df.round(4), "cluster_k_scan.csv")
    _table(pd.concat(db_scans, ignore_index=True).round(4), "dbscan_scan.csv")
    comp = pd.DataFrame(comparison)
    _table(comp.round(4), "clustering_comparison.csv")

    # Primary clustering for profiles and siting: best silhouette among the k = final_k
    # K-Means / Ward configurations (DBSCAN excluded: its silhouette ignores noise points).
    km_ward = comp[comp["algorithm"].isin(["kmeans", "ward"])]
    primary = km_ward.loc[km_ward["silhouette"].idxmax()]
    primary_col = f"{primary['algorithm']}_{primary['feature_set']}"
    log.info("primary clustering: %s (silhouette %.3f)", primary_col, primary["silhouette"])

    prof = profile(scaled, clean, labels_out[primary_col].to_numpy())
    prof.insert(0, "clustering", primary_col)
    _table(prof.round(3), "cluster_profiles.csv")
    hdls = int(prof.loc[prof["is_high_demand_low_supply"], "cluster"].iloc[0])
    labels_out["primary_cluster"] = labels_out[primary_col]
    labels_out["primary_profile"] = labels_out["primary_cluster"].map(
        prof.set_index("cluster")["profile"]
    )
    labels_out["is_high_demand_low_supply"] = labels_out["primary_cluster"] == hdls
    labels_out.to_parquet(path("processed") / "cluster_labels.parquet", index=False)
    meta = {"primary": primary_col, "hdls_cluster": hdls, "final_k": c["final_k"]}
    (path("processed") / "clustering_meta.json").write_text(json.dumps(meta, indent=2))
    row = prof.loc[prof["cluster"] == hdls].iloc[0]
    log.info(
        "high-demand/low-supply cluster %d: %d tracts, %.1f%% of EVs, median stations %.1f",
        hdls,
        row["n_tracts"],
        row["ev_share_pct"],
        row["median_n_stations"],
    )

    # ---- figures
    viz.elbow_silhouette(k_scan_df, c["final_k"])
    viz.k_distance_plot(kdist)
    X_all = scaled[sets["clustering_all"]].to_numpy()
    viz.ward_dendrogram(X_all, c["final_k"])
    return comp
