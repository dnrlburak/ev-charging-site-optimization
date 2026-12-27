"""Stage 3 — preprocessing and EDA (plan stage 3; report section 4).

Steps, each written to outputs/tables for the report:
  1. missing-value report per column (count / %)            -> missing_values.csv
  2. drop tracts with population < min_population (water etc.) -> removed_tracts.csv
     and median-impute any NaN left after that
  3. duplicate checks: EV DOL Vehicle ID, station ID, tract GEOID, OSM element -> duplicates.csv
  4. outliers: IQR (1.5x) and z-score (|z| > 3) counts, skewness; log1p on skewed
     non-negative features; outliers are kept (transformed, not deleted) -> outliers.csv
  5. StandardScaler on all modelling features (for clustering / EDA; classification
     re-fits its scaler inside each CV fold)
  6. descriptive statistics + correlation matrix figure

Data outputs (data/processed):
  tract_clean.parquet        rows kept, imputed, original scale
  tract_transformed.parquet  + log1p on the skewed features
  tract_scaled.parquet       + standardized (z) features
  preprocessing_meta.json    which columns were transformed, scaler mean/scale
"""

from __future__ import annotations

import json
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

from evcs import acquire
from evcs.config import ROOT, load_config, path
from evcs.features import DEMAND_FEATURES, ID_COLUMNS, SUPPLY_FEATURES, TARGET

log = logging.getLogger(__name__)

BINARY_FEATURES = ["has_university"]
MODEL_FEATURES = DEMAND_FEATURES + SUPPLY_FEATURES
CONTINUOUS_FEATURES = [c for c in MODEL_FEATURES if c not in BINARY_FEATURES]


def _table(df: pd.DataFrame, name: str) -> None:
    out = path("tables") / name
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows)", out.relative_to(ROOT), len(df))


# --------------------------------------------------------------------------- 1-2 missing


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    cols = ID_COLUMNS + [c for c in df.columns if c not in ID_COLUMNS]
    n = df[cols].isna().sum()
    return pd.DataFrame(
        {
            "column": cols,
            "missing_count": n.values,
            "missing_pct": (100 * n / len(df)).round(2).values,
        }
    )


def drop_and_impute(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    min_pop = load_config()["preprocessing"]["min_population"]
    low = df["population"] < min_pop
    removed = df.loc[low, ["GEOID", "tract_name", "population", "aland_km2", "ev_count"]].copy()
    removed["reason"] = np.where(
        removed["aland_km2"] == 0,
        f"population < {min_pop}; land area 0 (water-only tract)",
        f"population < {min_pop}",
    )
    kept = df.loc[~low].reset_index(drop=True)

    imputed = {}
    for c in MODEL_FEATURES:
        n = int(kept[c].isna().sum())
        if n:
            med = float(kept[c].median())
            kept[c] = kept[c].fillna(med)
            imputed[c] = {"n": n, "median": med}
    log.info("dropped %d tract(s); median-imputed: %s", int(low.sum()), imputed or "nothing")
    return kept, removed, imputed


# --------------------------------------------------------------------------- 3 duplicates


def duplicate_report(features: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()
    rows = []

    ev = pd.read_csv(
        path("raw") / cfg["sources"]["ev_population"]["file"], dtype=str, low_memory=False
    )
    geoid = acquire.normalize_geoid(ev[acquire.ev_tract_column(ev)])
    king = (ev["State"] == "WA") & geoid.str.startswith(cfg["study_area"]["geoid_prefix"], na=False)
    for scope, sub in [("all WA file", ev), ("King County", ev[king])]:
        rows.append(
            {
                "dataset": f"D1 EV population ({scope})",
                "key": "DOL Vehicle ID",
                "rows": len(sub),
                "duplicate_rows": int(sub["DOL Vehicle ID"].duplicated().sum()),
                "fully_identical_rows": int(sub.duplicated().sum()),
            }
        )

    st = pd.read_csv(path("raw") / cfg["sources"]["stations"]["file"], low_memory=False)
    rows.append(
        {
            "dataset": "D2 stations (WA)",
            "key": "ID",
            "rows": len(st),
            "duplicate_rows": int(st["ID"].duplicated().sum()),
            "fully_identical_rows": int(st.duplicated().sum()),
        }
    )
    st_xy = st[["Latitude", "Longitude"]].round(5)
    rows.append(
        {
            "dataset": "D2 stations (WA)",
            "key": "same coordinates (5 d.p.) — not an error: several records per site",
            "rows": len(st),
            "duplicate_rows": int(st_xy.duplicated().sum()),
            "fully_identical_rows": np.nan,
        }
    )

    poi = gpd.read_parquet(path("interim") / "osm_poi_king_tracts.parquet")
    rows.append(
        {
            "dataset": "D5 OSM POIs (King)",
            "key": "osm_type + osm_id",
            "rows": len(poi),
            "duplicate_rows": int(poi[["osm_type", "osm_id"]].duplicated().sum()),
            "fully_identical_rows": np.nan,
        }
    )
    rows.append(
        {
            "dataset": "Tract feature table",
            "key": "GEOID",
            "rows": len(features),
            "duplicate_rows": int(features["GEOID"].duplicated().sum()),
            "fully_identical_rows": int(features.duplicated().sum()),
        }
    )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 4 outliers


def _outlier_counts(x: pd.Series) -> tuple[int, int]:
    p = load_config()["preprocessing"]
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    n_iqr = int(((x < q1 - p["iqr_k"] * iqr) | (x > q3 + p["iqr_k"] * iqr)).sum())
    sd = x.std(ddof=0)
    n_z = int((((x - x.mean()) / sd).abs() > p["z_threshold"]).sum()) if sd > 0 else 0
    return n_iqr, n_z


def outliers_and_transform(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    min_skew = load_config()["preprocessing"]["log1p_min_skew"]
    out = df.copy()
    rows, transformed = [], []
    for c in CONTINUOUS_FEATURES:
        x = df[c].astype(float)
        n_iqr, n_z = _outlier_counts(x)
        skew = float(stats.skew(x))
        do_log = bool(x.min() >= 0 and skew > min_skew)
        row = {
            "feature": c,
            "min": x.min(),
            "median": x.median(),
            "max": x.max(),
            "skew_before": round(skew, 2),
            "iqr_outliers_before": n_iqr,
            "z_outliers_before": n_z,
            "log1p_applied": do_log,
        }
        if do_log:
            out[c] = np.log1p(x)
            transformed.append(c)
        y = out[c].astype(float)
        n_iqr2, n_z2 = _outlier_counts(y)
        row.update(
            skew_after=round(float(stats.skew(y)), 2),
            iqr_outliers_after=n_iqr2,
            z_outliers_after=n_z2,
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    log.info("log1p applied to %d features: %s", len(transformed), transformed)
    return out, table, transformed


# --------------------------------------------------------------------------- 6 figure


def _label_ink(rgba, dark_ink: str) -> str:
    """White text on dark cells, dark ink on light cells (WCAG relative luminance)."""

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(v) for v in rgba[:3])
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#ffffff" if lum < 0.3 else dark_ink


def correlation_figure(df: pd.DataFrame, transformed: list[str]) -> pd.DataFrame:
    """Lower-triangle Pearson correlation heatmap of the modelling features (300 dpi PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    corr = df[MODEL_FEATURES].corr(method="pearson")
    n = len(MODEL_FEATURES)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    shown = corr.where(~mask)

    # Diverging: blue (negative) <-> gray midpoint <-> red (positive), equal arms.
    cmap = LinearSegmentedColormap.from_list(
        "blue_gray_red",
        ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f6b3b3", "#ec4647", "#9b1c1d"],
    )
    ink, ink2, surface = "#191919", "#666666", "#ffffff"
    labels = [f"{c}*" if c in transformed else c for c in MODEL_FEATURES]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, ax = plt.subplots(figsize=(8.6, 7.6), facecolor=surface)
    im = ax.imshow(shown.values, cmap=cmap, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            r = corr.iat[i, j]
            if i != j and abs(r) >= 0.7:
                ax.text(
                    j,
                    i,
                    f"{r:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=_label_ink(cmap((r + 1) / 2), ink),
                )
    ax.set_xticks(range(n), labels, rotation=90, color=ink2)
    ax.set_yticks(range(n), labels, color=ink2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # 2px-ish surface gaps between cells
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=surface, linewidth=1.5)
    ax.tick_params(which="minor", length=0)

    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=ink2, length=0)
    cb.set_label("Pearson r", color=ink2)
    ax.set_title(
        f"Pearson correlation of tract features (n = {len(df)} tracts)",
        loc="left",
        color=ink,
        fontsize=11,
        pad=10,
    )
    fig.text(
        0.01,
        0.005,
        "* log1p-transformed. Values shown only where |r| >= 0.7.",
        color=ink2,
        fontsize=7.5,
    )
    fig.tight_layout()
    out = path("figures") / "correlation_matrix.png"
    fig.savefig(out, dpi=300, facecolor=surface)
    plt.close(fig)
    log.info("wrote %s", out.relative_to(ROOT))
    return corr


# --------------------------------------------------------------------------- stage


def run(force: bool = False) -> pd.DataFrame:
    features = pd.read_parquet(path("processed") / "tract_features.parquet")
    log.info("input tract_features: %d rows x %d cols", *features.shape)

    _table(missing_report(features), "missing_values.csv")
    clean, removed, imputed = drop_and_impute(features)
    _table(removed, "removed_tracts.csv")
    _table(duplicate_report(features), "duplicates.csv")

    desc = clean[MODEL_FEATURES].describe().T.reset_index().rename(columns={"index": "feature"})
    desc["skew"] = [round(float(stats.skew(clean[c])), 2) for c in MODEL_FEATURES]
    _table(desc.round(3), "descriptive_stats.csv")

    transformed_df, outlier_table, transformed = outliers_and_transform(clean)
    _table(outlier_table, "outliers.csv")

    scaler = StandardScaler().fit(transformed_df[MODEL_FEATURES])
    scaled = transformed_df.copy()
    scaled[MODEL_FEATURES] = scaler.transform(transformed_df[MODEL_FEATURES])

    corr = correlation_figure(transformed_df, transformed)
    pairs = (
        corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        .stack()
        .dropna()
        .rename("r")
        .reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
    )
    pairs["abs_r"] = pairs["r"].abs()
    _table(pairs.sort_values("abs_r", ascending=False).round(3), "correlation_pairs.csv")

    proc = path("processed")
    clean.to_parquet(proc / "tract_clean.parquet", index=False)
    transformed_df.to_parquet(proc / "tract_transformed.parquet", index=False)
    scaled.to_parquet(proc / "tract_scaled.parquet", index=False)
    meta = {
        "rows": len(clean),
        "removed_geoids": removed["GEOID"].tolist(),
        "imputed": imputed,
        "log1p_columns": transformed,
        "model_features": MODEL_FEATURES,
        "binary_features": BINARY_FEATURES,
        "target": TARGET,
        "scaler_mean": dict(zip(MODEL_FEATURES, scaler.mean_.round(6).tolist(), strict=True)),
        "scaler_scale": dict(zip(MODEL_FEATURES, scaler.scale_.round(6).tolist(), strict=True)),
    }
    (proc / "preprocessing_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    nan_left = int(scaled[MODEL_FEATURES].isna().sum().sum())
    if nan_left:
        raise RuntimeError(f"{nan_left} NaN left in model features after preprocessing")
    log.info(
        "prepared %d tracts x %d model features; class balance %s",
        len(scaled),
        len(MODEL_FEATURES),
        scaled[TARGET].value_counts().to_dict(),
    )
    return scaled
