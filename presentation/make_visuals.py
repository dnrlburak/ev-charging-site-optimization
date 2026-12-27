"""Slide visuals for the presentation (run after the pipeline).

    python -m uv run python presentation/make_visuals.py

Writes presentation/assets/*.png:
  bg.png              shared slide background (faint King County tract outlines)
  map_ev_density.png  EV density + existing stations      (no title: the slide carries it)
  map_clusters.png    K-Means clusters
  map_demand_gap.png  demand-gap score + candidate tracts
  map_sites.png       proposed sites, numbered
Maps reuse the pipeline data and palette (evcs.viz) with larger slide-friendly text.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from evcs import viz  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, SURFACE = viz.INK, viz.INK2, viz.SURFACE
DPI = 220


def _style() -> None:
    viz._style()
    plt.rcParams.update({"font.size": 11, "legend.fontsize": 11})


def _save(fig, name: str, transparent: bool = False) -> None:
    fig.savefig(
        OUT / name,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="none" if transparent else SURFACE,
        transparent=transparent,
    )
    plt.close(fig)
    print("wrote", OUT / name)


def background() -> None:
    """13.333 x 7.5 in canvas: off-white with the county's tract mesh fading in bottom-right."""
    t, *_ = viz._map_data()
    fig = plt.figure(figsize=(13.333, 7.5), dpi=150)
    fig.patch.set_facecolor("#F5F7FA")
    # axes placed so the county sits right/bottom and bleeds off the right edge
    ax = fig.add_axes([0.50, -0.10, 0.62, 1.0])
    ax.set_axis_off()
    t.plot(ax=ax, facecolor="none", edgecolor="#E6EBF1", linewidth=0.45)
    t.dissolve().boundary.plot(ax=ax, color="#D8E0E8", linewidth=1.1)
    ax.set_aspect("equal")
    fig.savefig(OUT / "bg.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", OUT / "bg.png")


def _legend(ax, items, **kw):
    handles = []
    for kind, label, style in items:
        if kind == "patch":
            handles.append(Patch(label=label, **style))
        else:
            handles.append(Line2D([], [], lw=0, label=label, **style))
    ax.legend(handles=handles, frameon=False, **kw)


def map_ev_density() -> None:
    t, _, st, _, _ = viz._map_data()
    _style()
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.set_axis_off()
    cmap = LinearSegmentedColormap.from_list("ev", viz.EV_RAMP)
    norm = LogNorm(vmin=max(t["ev_density"].min(), 1), vmax=t["ev_density"].max())
    t.plot(
        ax=ax,
        column="ev_density",
        cmap=cmap,
        norm=norm,
        edgecolor=SURFACE,
        linewidth=0.15,
        alpha=0.92,
        zorder=2,
    )
    st.plot(ax=ax, color=viz.SERIES[1], markersize=4, edgecolor=SURFACE, linewidth=0.25, zorder=3)
    viz._basemap(ax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0, labelsize=10)
    cb.set_label("EVs per km² (log scale)", color=INK2, fontsize=11)
    _legend(
        ax,
        [
            (
                "pt",
                "public charging station",
                {"marker": "o", "color": viz.SERIES[1], "markersize": 6},
            )
        ],
        loc="upper right",
    )
    _save(fig, "map_ev_density.png")


def map_clusters() -> None:
    t, *_ = viz._map_data()
    _style()
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.set_axis_off()
    for prof, color in viz.PROFILE_COLOR.items():
        sub = t[t["primary_profile"] == prof]
        sub.plot(ax=ax, color=color, edgecolor=SURFACE, linewidth=0.2, alpha=0.92, zorder=2)
    viz._basemap(ax)
    counts = t["primary_profile"].value_counts()
    short = {
        "high demand / low supply": "High demand · low supply",
        "average demand / high supply": "Average demand · high supply",
        "low demand / average supply": "Low demand · average supply",
        "low demand / low supply": "Low demand · low supply (rural)",
    }
    _legend(
        ax,
        [
            ("patch", f"{short[p]}  ({counts.get(p, 0)})", {"color": c})
            for p, c in viz.PROFILE_COLOR.items()
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
    )
    _save(fig, "map_clusters.png")


def map_demand_gap() -> None:
    t, *_ = viz._map_data()
    _style()
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.set_axis_off()
    cmap = LinearSegmentedColormap.from_list("gap", viz.GAP_RAMP)
    t.plot(
        ax=ax,
        column="demand_gap_score",
        cmap=cmap,
        edgecolor=SURFACE,
        linewidth=0.15,
        alpha=0.92,
        zorder=2,
    )
    cand = t[t["candidate_source"].fillna("") != ""]
    cand.boundary.plot(ax=ax, color=INK, linewidth=0.45, zorder=3)
    viz._basemap(ax)
    _legend(
        ax,
        [
            (
                "patch",
                f"candidate area ({len(cand)} tracts)",
                {"facecolor": "none", "edgecolor": INK, "linewidth": 0.8},
            )
        ],
        loc="upper right",
    )
    sm = plt.cm.ScalarMappable(
        norm=plt.Normalize(t["demand_gap_score"].min(), t["demand_gap_score"].max()), cmap=cmap
    )
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0, labelsize=10)
    cb.set_label("demand gap (high = more need)", color=INK2, fontsize=11)
    _save(fig, "map_demand_gap.png")


def map_sites() -> None:
    t, _, st, sites, cands = viz._map_data()
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.set_axis_off()
    t.plot(ax=ax, color="none", edgecolor=viz.AXIS, linewidth=0.25, zorder=2)
    imp = t[t["improved"]]
    imp.plot(
        ax=ax, color=viz.SERIES[0], alpha=0.35, edgecolor=viz.SERIES[0], linewidth=0.5, zorder=2
    )
    st.plot(ax=ax, color=viz.SERIES[1], markersize=3, edgecolor=SURFACE, linewidth=0.2, zorder=4)
    sites.plot(
        ax=ax, color=INK, markersize=300, marker="*", edgecolor=SURFACE, linewidth=1.0, zorder=5
    )
    for _, r in sites.iterrows():
        ax.annotate(
            str(int(r["rank"])),
            (r.geometry.x, r.geometry.y),
            xytext=(8, 5),
            textcoords="offset points",
            fontsize=17,
            color=INK,
            fontweight="bold",
            zorder=6,
        )
    xmin, ymin, xmax, ymax = sites.total_bounds
    pad = 9000
    west = t.total_bounds
    ax.set_xlim(max(west[0], xmin - 3 * pad), min(west[2], xmax + pad))
    ax.set_ylim(max(west[1], ymin - pad), min(west[3], ymax + pad))
    viz._basemap(ax)
    _legend(
        ax,
        [
            ("pt", "proposed site", {"marker": "*", "color": INK, "markersize": 13}),
            ("pt", "existing station", {"marker": "o", "color": viz.SERIES[1], "markersize": 6}),
            (
                "patch",
                "area that gets closer to a charger",
                {"color": viz.SERIES[0], "alpha": 0.35},
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
    )
    _save(fig, "map_sites.png")


PRETTY = {
    "multiunit_share": "Apartment share",
    "poi_parking_density": "Parking density",
    "renter_share": "Renter share",
    "poi_retail_density": "Shop density",
    "poi_office_density": "Office density",
    "pop_density": "Population density",
    "housing_density": "Housing density",
    "median_income": "Median income",
    "has_university": "University",
    "ev_per_1000_pop": "EVs per 1,000 people",
    "bev_count": "Battery EVs",
    "phev_count": "Plug-in hybrids",
    "ev_count": "EV count",
    "ev_density": "EV density",
    "l2_ports": "Level-2 ports",
    "dcfc_ports": "Fast-charge ports",
    "ports_per_100ev": "Ports per 100 EVs",
    "dist_nearest_charger_km": "Distance to charger",
}


def deck_data() -> None:
    """Every number shown on a slide, read from the pipeline outputs."""
    import json

    from evcs.config import path

    def t(name):
        return pd.read_csv(path("tables") / name, dtype={"GEOID": str})

    def j(name):
        return json.loads((path("processed") / name).read_text(encoding="utf-8"))

    clean = pd.read_parquet(path("processed") / "tract_clean.parquet")
    inv = t("data_inventory.csv").set_index("source")
    out = t("outliers.csv").set_index("feature")
    skew_feats = [
        "ports_per_100ev",
        "l2_ports",
        "ev_density",
        "pop_density",
        "poi_parking_density",
        "ev_count",
    ]
    rank = t("fs_classification_ranking.csv").sort_values("mutual_info")
    fs = j("feature_sets.json")
    cc = t("clustering_comparison.csv")
    km = cc[(cc.algorithm == "kmeans") & (cc.feature_set == "all")].iloc[0]
    prof = t("cluster_profiles.csv")
    h = prof[prof.is_high_demand_low_supply].iloc[0]
    cm = t("classification_comparison.csv")
    models = ["Decision Tree", "Random Forest", "kNN", "Naive Bayes"]

    def score(m, s, col):
        return round(float(cm[(cm.model == m) & (cm.feature_set == s)][col].iloc[0]), 3)

    sm = j("siting_meta.json")
    sites = t("proposed_sites.csv")
    ev = t("evaluation.csv").set_index("metric")
    steps = t("evaluation_by_step.csv")
    data = {
        "ev_total": int(clean["ev_count"].sum()),
        "n_tracts": len(clean),
        "population": int(clean["population"].sum()),
        "n_stations": int(inv.loc["D2", "filtered_rows"]),
        "n_poi": int(inv.loc["D5", "filtered_rows"]),
        "skew": [
            {
                "name": PRETTY[f],
                "before": float(out.loc[f, "skew_before"]),
                "after": float(out.loc[f, "skew_after"]),
            }
            for f in skew_feats
        ],
        "mi": [
            {
                "name": PRETTY[r.feature],
                "value": round(float(r.mutual_info), 3),
                "selected": r.feature in fs["classification_selected"],
            }
            for r in rank.itertuples()
        ],
        "n_clu_all": 20,
        "n_clu_sel": len(fs["clustering_selected"]),
        "n_cls_all": 14,
        "n_cls_sel": len(fs["classification_selected"]),
        "km_silhouette": round(float(km.silhouette), 2),
        "km_ari": round(float(km.ari_mean), 2),
        "hdls_tracts": int(h.n_tracts),
        "hdls_ev_share": round(float(h.ev_share_pct)),
        "models": models,
        "acc_all": [score(m, "all", "accuracy_mean") for m in models],
        "acc_sel": [score(m, "selected", "accuracy_mean") for m in models],
        "best_acc": score("Random Forest", "selected", "accuracy_mean"),
        "n_flagged": j("classification_meta.json")["n_flagged"],
        "cand_tracts": sm["tracts_candidate_union"],
        "cand_lots": sm["candidate_sites"],
        "sites": [
            {
                "rank": int(r["rank"]),
                "tract": r.tract_name.replace("Census Tract ", ""),
                "area": int(round(r.area_m2)),
                "access": "" if pd.isna(r.access) else r.access,
            }
            for _, r in sites.iterrows()
        ],
        "dist_before": round(float(ev.loc["ev_weighted_mean_distance_km", "before"]), 2),
        "dist_after": round(float(ev.loc["ev_weighted_mean_distance_km", "after"]), 2),
        "mi1_before": round(float(ev.loc["ev_within_1mi_pct", "before"]), 1),
        "mi1_after": round(float(ev.loc["ev_within_1mi_pct", "after"]), 1),
        "mi1_gain": int(ev.loc["ev_within_1mi_count", "change"]),
        "steps_mi1": [round(float(v), 2) for v in steps["ev_within_1mi_pct"]],
    }
    (OUT / "deck_data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("wrote", OUT / "deck_data.json")


if __name__ == "__main__":
    background()
    map_ev_density()
    map_clusters()
    map_demand_gap()
    map_sites()
    deck_data()
