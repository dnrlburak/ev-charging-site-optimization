"""Report figures (300 dpi PNG) with one shared style.

Colours follow a fixed categorical order (blue, orange, aqua, yellow, magenta, green,
violet, red), never cycled; text uses ink colours, not series colours; grids recede.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evcs.config import ROOT, path  # noqa: E402

log = logging.getLogger(__name__)

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SET_COLOR = {"all": SERIES[0], "selected": SERIES[1]}
DPI = 300


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 9,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.labelcolor": INK2,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
        }
    )


def _save(fig, name: str) -> None:
    out = path("figures") / name
    fig.savefig(out, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out.relative_to(ROOT))


def _caption(fig, text: str) -> None:
    fig.text(0.0, -0.02, text, color=INK2, fontsize=7, ha="left", va="top")


# --------------------------------------------------------------------------- clustering


def elbow_silhouette(k_scan: pd.DataFrame, final_k: int) -> None:
    """Two panels: K-Means inertia (elbow) and silhouette for K-Means / Ward, by feature set."""
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    km = k_scan[k_scan["algorithm"] == "kmeans"]
    for fs, color in SET_COLOR.items():
        d = km[km["feature_set"] == fs]
        a1.plot(d["k"], d["inertia"], marker="o", color=color, label=f"{fs} features")
    a1.set_title("K-Means within-cluster sum of squares")
    a1.set_xlabel("number of clusters k")
    a1.set_ylabel("inertia")

    styles = {"kmeans": ("-", "o", "K-Means"), "ward": ("--", "s", "Ward")}
    for alg, (ls, mk, name) in styles.items():
        for fs, color in SET_COLOR.items():
            d = k_scan[(k_scan["algorithm"] == alg) & (k_scan["feature_set"] == fs)]
            a2.plot(d["k"], d["silhouette"], ls=ls, marker=mk, color=color, label=f"{name}, {fs}")
    a2.set_title("Silhouette score")
    a2.set_xlabel("number of clusters k")
    a2.set_ylabel("silhouette")
    for ax in (a1, a2):
        ax.axvline(final_k, color=INK2, lw=0.8, ls=":")
        ax.set_xticks(sorted(k_scan["k"].unique()))
    a1.text(final_k + 0.15, a1.get_ylim()[1], f"k = {final_k} chosen", color=INK2, va="top")
    a1.legend(loc="upper right")
    a2.legend(loc="upper right", ncol=1)
    fig.tight_layout()
    _caption(fig, "k = 2 has the highest silhouette but only separates urban core from the rest.")
    _save(fig, "clustering_elbow_silhouette.png")


def k_distance_plot(kdist: dict) -> None:
    """Sorted k-distance curves per feature set, with the chosen DBSCAN eps marked."""
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    eps_sorted = sorted(p["eps"] for _, _, p in kdist.values() if p)
    for fs, (kd, ms, params) in kdist.items():
        color = SET_COLOR[fs]
        ax.plot(np.arange(len(kd)), kd, color=color, label=f"{fs} features (k = {ms})")
        if params:
            ax.axhline(params["eps"], color=color, lw=0.9, ls="--")
            lowest = params["eps"] == eps_sorted[0] and len(eps_sorted) > 1
            ax.text(
                2,
                params["eps"],
                f"eps = {params['eps']:.2f} ({fs})",
                color=INK2,
                va="top" if lowest else "bottom",
                fontsize=7,
            )
    ax.set_title("Sorted k-distance for DBSCAN (k = min_samples)")
    ax.set_xlabel("tracts sorted by distance to k-th neighbour")
    ax.set_ylabel("distance (standardized units)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, "dbscan_k_distance.png")


def ward_dendrogram(X: np.ndarray, k: int) -> None:
    """Truncated Ward dendrogram with the cut that yields k clusters."""
    from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette

    _style()
    Z = linkage(X, method="ward")
    cut = (Z[-k, 2] + Z[-(k - 1), 2]) / 2
    set_link_color_palette(SERIES[:k])
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=40,
        color_threshold=cut,
        above_threshold_color=INK2,
        no_labels=True,
        ax=ax,
    )
    set_link_color_palette(None)
    ax.axhline(cut, color=INK2, lw=0.8, ls=":")
    ax.text(ax.get_xlim()[1], cut, f"cut -> {k} clusters  ", color=INK2, ha="right", va="bottom")
    ax.set_title(f"Ward dendrogram, all features (last 40 merges of {len(X)} tracts)")
    ax.set_ylabel("Ward linkage distance")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, "ward_dendrogram.png")


# --------------------------------------------------------------------------- classification


def classification_comparison(comp: pd.DataFrame) -> None:
    """Dot plot (mean ± 1 SD over the 10 outer folds): models x feature sets, three metrics."""
    _style()
    metrics = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("roc_auc", "ROC-AUC"),
    ]
    models = list(dict.fromkeys(comp["model"]))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    offset = {"all": -0.14, "selected": 0.14}
    for ax, (m, title) in zip(axes, metrics, strict=True):
        for fs, color in SET_COLOR.items():
            d = comp[comp["feature_set"] == fs].set_index("model").loc[models]
            ypos = np.arange(len(models)) + offset[fs]
            ax.errorbar(
                d[f"{m}_mean"],
                ypos,
                xerr=d[f"{m}_std"],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1,
                capsize=0,
                markersize=5,
                label=f"{fs} features",
            )
        ax.set_title(title)
        ax.set_xlim(0.45, 1.0)
        ax.axvline(0.5, color=AXIS, lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(models)), models)
    axes[0].invert_yaxis()
    handles, leg_labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper right", ncol=2, fontsize=7, bbox_to_anchor=(1, 1))
    fig.suptitle(
        "Classifier scores, nested stratified 10-fold CV (dot = mean, bar = ±1 SD)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=9,
    )
    fig.tight_layout()
    _caption(fig, "Target: tract has >= 1 open public charger. Line at 0.5 = chance level.")
    _save(fig, "classification_comparison.png")


def confusion_matrices(cms: dict, models: list[str]) -> None:
    """Out-of-fold confusion matrices: rows = feature set, columns = model."""
    from matplotlib.colors import LinearSegmentedColormap

    _style()
    cmap = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#0e3d7e"])
    sets = ["all", "selected"]
    fig, axes = plt.subplots(len(sets), len(models), figsize=(7.4, 3.9))
    vmax = max(cm.max() for cm in cms.values())
    labels = ["no charger", "charger"]
    for i, fs in enumerate(sets):
        for j, model in enumerate(models):
            ax = axes[i, j]
            cm = cms[(model, fs)]
            ax.imshow(cm, cmap=cmap, vmin=0, vmax=vmax)
            for r in range(2):
                for c in range(2):
                    v = cm[r, c]
                    ax.text(
                        c,
                        r,
                        str(v),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#ffffff" if v > 0.55 * vmax else INK,
                    )
            ax.set_xticks([0, 1], labels if i == len(sets) - 1 else ["", ""])
            ax.set_yticks([0, 1], labels if j == 0 else ["", ""])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(model, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{fs} features\ntrue", fontsize=7.5)
            if i == len(sets) - 1:
                ax.set_xlabel("predicted", fontsize=7.5)
    fig.suptitle(
        "Out-of-fold confusion matrices (494 tracts)", x=0.01, ha="left", color=INK, fontsize=9
    )
    fig.tight_layout()
    _save(fig, "confusion_matrices.png")


# --------------------------------------------------------------------------- maps

WEB_MERCATOR = "EPSG:3857"
GAP_RAMP = ["#fde3d3", "#f9b48c", "#f47230", "#c4521a", "#7f3210"]  # one-hue orange
EV_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # one-hue blue
NEUTRAL = "#d9d9d9"
PROFILE_COLOR = {
    "high demand / low supply": SERIES[1],
    "average demand / high supply": SERIES[0],
    "low demand / average supply": SERIES[2],
    "low demand / low supply": "#a3a3a3",  # de-emphasized rural background
}


def _map_data():
    """Tract polygons (Web Mercator) joined with every per-tract result, plus points."""
    import geopandas as gpd

    tracts = gpd.read_parquet(path("interim") / "tracts_king.parquet")
    clean = pd.read_parquet(path("processed") / "tract_clean.parquet")
    labels = pd.read_parquet(path("processed") / "cluster_labels.parquet")
    gaps = pd.read_csv(path("tables") / "demand_gap_scores.csv", dtype={"GEOID": str})
    dist = pd.read_parquet(path("processed") / "tract_distances_after.parquet")
    t = tracts[["GEOID", "geometry"]].merge(clean[["GEOID", "ev_density", "ev_count"]], on="GEOID")
    t = t.merge(labels[["GEOID", "primary_profile", "is_high_demand_low_supply"]], on="GEOID")
    t = t.merge(gaps[["GEOID", "demand_gap_score", "candidate_source"]], on="GEOID")
    t = t.merge(dist[["GEOID", "dist_before_km", "dist_after_km", "improved"]], on="GEOID")
    water = tracts[~tracts["GEOID"].isin(t["GEOID"])]

    st = gpd.read_parquet(path("interim") / "stations_wa.parquet")
    st = st[st["in_king"]]
    sites = gpd.read_file(path("processed") / "proposed_sites.geojson")
    cands = gpd.read_parquet(path("processed") / "siting_candidates.parquet")
    to = WEB_MERCATOR
    return t.to_crs(to), water.to_crs(to), st.to_crs(to), sites.to_crs(to), cands.to_crs(to)


def _basemap(ax) -> None:
    """Muted Esri World Gray Canvas basemap (no API key); skipped with a log line on error."""
    try:
        import contextily as cx

        cx.set_cache_dir(str(ROOT / "cache" / "tiles"))
        cx.add_basemap(
            ax,
            source=cx.providers.Esri.WorldGrayCanvas,
            crs=WEB_MERCATOR,
            attribution="Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors",
            attribution_size=5,
            zorder=0,
        )
    except Exception as e:  # network or tile errors must not break the pipeline
        log.warning("basemap skipped: %s", e)


def _map_axes(figsize=(7.4, 5.6)):
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    return fig, ax


def _legend_handles(items):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    out = []
    for kind, label, kw in items:
        if kind == "patch":
            out.append(Patch(label=label, **kw))
        else:
            out.append(Line2D([], [], lw=0, label=label, **kw))
    return out


def map_ev_density() -> None:
    """(1) EV density choropleth (log colour scale) with existing public stations."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    t, water, st, _, _ = _map_data()
    fig, ax = _map_axes()
    cmap = LinearSegmentedColormap.from_list("ev", EV_RAMP)
    norm = LogNorm(vmin=max(t["ev_density"].min(), 1), vmax=t["ev_density"].max())
    t.plot(
        ax=ax,
        column="ev_density",
        cmap=cmap,
        norm=norm,
        edgecolor=SURFACE,
        linewidth=0.15,
        alpha=0.9,
        zorder=2,
    )
    st.plot(ax=ax, color=SERIES[1], markersize=3, edgecolor=SURFACE, linewidth=0.2, zorder=3)
    _basemap(ax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0)
    cb.set_label("registered EVs per km² of land (log scale)", color=INK2)
    ax.legend(
        handles=_legend_handles(
            [
                (
                    "pt",
                    f"open public station (n = {len(st)})",
                    {"marker": "o", "color": SERIES[1], "markersize": 4},
                )
            ]
        ),
        loc="upper right",
    )
    ax.set_title(
        f"EV density by census tract and existing public chargers, King County "
        f"({int(t['ev_count'].sum()):,} EVs)"
    )
    _save(fig, "map_ev_density_stations.png")


def map_clusters() -> None:
    """(2) Primary K-Means clusters (k = 4) coloured by profile."""
    t, water, st, _, _ = _map_data()
    fig, ax = _map_axes()
    for prof, color in PROFILE_COLOR.items():
        sub = t[t["primary_profile"] == prof]
        if len(sub):
            sub.plot(ax=ax, color=color, edgecolor=SURFACE, linewidth=0.2, alpha=0.9, zorder=2)
    _basemap(ax)
    counts = t["primary_profile"].value_counts()
    ax.legend(
        handles=_legend_handles(
            [
                ("patch", f"{p} ({counts.get(p, 0)} tracts)", {"color": c})
                for p, c in PROFILE_COLOR.items()
            ]
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        frameon=False,
        title="K-Means cluster profile",
        title_fontsize=7.5,
    )
    ax.set_title("Tract clusters (K-Means, k = 4, all features)")
    _save(fig, "map_clusters.png")


def map_demand_gap() -> None:
    """(3) Demand-gap score with candidate tracts outlined by source."""
    from matplotlib.colors import LinearSegmentedColormap

    t, water, st, _, _ = _map_data()
    fig, ax = _map_axes()
    cmap = LinearSegmentedColormap.from_list("gap", GAP_RAMP)
    t.plot(
        ax=ax,
        column="demand_gap_score",
        cmap=cmap,
        edgecolor=SURFACE,
        linewidth=0.15,
        alpha=0.9,
        zorder=2,
    )
    cand = t[t["candidate_source"].fillna("") != ""]
    cand.boundary.plot(ax=ax, color=INK, linewidth=0.45, zorder=3)
    both = t[t["candidate_source"] == "both"]
    both.boundary.plot(ax=ax, color=INK, linewidth=1.3, zorder=4)
    _basemap(ax)
    sm = plt.cm.ScalarMappable(
        norm=plt.Normalize(t["demand_gap_score"].min(), t["demand_gap_score"].max()), cmap=cmap
    )
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0)
    cb.set_label("demand-gap score (demand × distance to charger)", color=INK2)
    ax.legend(
        handles=_legend_handles(
            [
                (
                    "patch",
                    f"candidate tract ({len(cand)})",
                    {"facecolor": "none", "edgecolor": INK, "linewidth": 0.6},
                ),
                (
                    "patch",
                    f"cluster and classifier agree ({len(both)})",
                    {"facecolor": "none", "edgecolor": INK, "linewidth": 1.6},
                ),
            ]
        ),
        loc="upper right",
    )
    ax.set_title("Demand-gap score and candidate tracts")
    _save(fig, "map_demand_gap.png")


def map_proposed_sites() -> None:
    """(4) Proposed sites over the developed west of the county, with improved tracts."""
    t, water, st, sites, cands = _map_data()
    fig, ax = _map_axes(figsize=(7.4, 6.2))
    t.plot(ax=ax, color="none", edgecolor=AXIS, linewidth=0.2, zorder=2)
    imp = t[t["improved"]]
    imp.plot(ax=ax, color=SERIES[0], alpha=0.35, edgecolor=SERIES[0], linewidth=0.4, zorder=2)
    cands.plot(ax=ax, color=INK2, markersize=0.4, alpha=0.45, zorder=3)
    st.plot(ax=ax, color=SERIES[1], markersize=2.5, edgecolor=SURFACE, linewidth=0.2, zorder=4)
    sites.plot(
        ax=ax, color=INK, markersize=60, marker="*", edgecolor=SURFACE, linewidth=0.8, zorder=5
    )
    for _, r in sites.iterrows():
        ax.annotate(
            str(int(r["rank"])),
            (r.geometry.x, r.geometry.y),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=9,
            color=INK,
            fontweight="bold",
            zorder=6,
        )
    xmin, ymin, xmax, ymax = sites.total_bounds
    pad = 9000
    west = t.total_bounds
    ax.set_xlim(max(west[0], xmin - 3 * pad), min(west[2], xmax + pad))
    ax.set_ylim(max(west[1], ymin - pad), min(west[3], ymax + pad))
    _basemap(ax)
    ax.legend(
        handles=_legend_handles(
            [
                ("pt", "proposed site (rank)", {"marker": "*", "color": INK, "markersize": 9}),
                (
                    "pt",
                    "existing public station",
                    {"marker": "o", "color": SERIES[1], "markersize": 3.5},
                ),
                (
                    "pt",
                    f"candidate parking lot ({len(cands)})",
                    {"marker": "o", "color": INK2, "markersize": 2},
                ),
                (
                    "patch",
                    f"tract that gets closer to a charger ({len(imp)})",
                    {"color": SERIES[0], "alpha": 0.35},
                ),
            ]
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        frameon=False,
    )
    ax.set_title("Five proposed charging sites (greedy, EV-weighted distance, >= 2 km apart)")
    _save(fig, "map_proposed_sites.png")


def before_after() -> None:
    """(5) Before / after bars, one panel per metric (different units -> small multiples)."""
    ev = pd.read_csv(path("tables") / "evaluation.csv").set_index("metric")
    _style()
    panels = [
        (
            "ev_weighted_mean_distance_km",
            "EV-weighted mean distance\nto nearest charger",
            "km",
            "{:.3f} km",
        ),
        ("ev_within_1mi_pct", "EVs within 1 mile\nof a charger", "% of EVs", "{:.1f}%"),
        ("ev_within_2mi_pct", "EVs within 2 miles\nof a charger", "% of EVs", "{:.1f}%"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    colors = [AXIS, SERIES[0]]
    for ax, (m, title, unit, fmt) in zip(axes, panels, strict=True):
        vals = [ev.loc[m, "before"], ev.loc[m, "after"]]
        ax.bar([0, 1], vals, color=colors, width=0.6, edgecolor=SURFACE, linewidth=2)
        for x, v in enumerate(vals):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=8)
        ax.set_xticks([0, 1], ["before", "after 5 sites"])
        ax.set_ylim(0, min(max(vals) * 1.32, 118) if unit != "km" else max(vals) * 1.32)
        ax.set_axisbelow(True)
        ax.set_ylabel(unit)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", visible=False)
        chg = ev.loc[m, "change"]
        sign = "+" if chg > 0 else ""
        unit_txt = " km" if unit == "km" else " pts"
        ax.text(
            0.5,
            0.97,
            f"{sign}{chg:.3f}{unit_txt}" if unit == "km" else f"{sign}{chg:.1f}{unit_txt}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            color=INK2,
            fontsize=7.5,
        )
    fig.suptitle(
        "Access to public charging before and after the proposed sites (145,585 EVs)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=9,
    )
    fig.tight_layout()
    _caption(fig, "Straight-line distance from tract representative points; EV-weighted.")
    _save(fig, "before_after.png")


def run(force: bool = False) -> None:
    """Stage 'figures': maps (1-4) and the before/after chart (5).

    Figures 6-8 are written by their own stages (cluster, classify, prep).
    """
    map_ev_density()
    map_clusters()
    map_demand_gap()
    map_proposed_sites()
    before_after()
