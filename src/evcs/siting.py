"""Stage 7 — site recommendation (plan stage 7).

1. Demand-gap score per tract = demand x norm(dist_nearest_charger_km), where
   demand = mean(norm(ev_density), norm(multiunit_share), norm(POI)) and
   POI = mean of the normalized parking / retail / office densities. norm = min-max on
   tract_transformed values (log1p where stage 3 applied it).
2. Candidate tracts = high-demand/low-supply cluster (stage 5) ∪ model-flagged gaps
   (stage 6); the intersection is reported separately.
3. Candidate sites = centroids of OSM parking lots in candidate tracts that pass the
   access / type / area filters (config siting.*).
4. Greedy selection: at each step add the candidate that most lowers the EV-weighted mean
   distance from tract representative points to the nearest charger (existing open public
   WA stations + sites chosen so far), keeping >= min_site_spacing_km between chosen sites.

Outputs: outputs/tables/proposed_sites.csv, demand_gap_scores.csv, siting_summary.csv,
data/processed/proposed_sites.geojson, data/processed/siting_candidates.parquet
"""

from __future__ import annotations

import json
import logging

import geopandas as gpd
import numpy as np
import pandas as pd

from evcs.config import ROOT, load_config, path
from evcs.geo import haversine_km

log = logging.getLogger(__name__)


def _cfg() -> dict:
    return load_config()["siting"]


def _table(df: pd.DataFrame, name: str) -> None:
    out = path("tables") / name
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows)", out.relative_to(ROOT), len(df))


def minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


def ev_weighted_mean(weights: np.ndarray, dist: np.ndarray) -> float:
    """Σ w_t d_t / Σ w_t."""
    return float(np.dot(weights, dist) / weights.sum())


# --------------------------------------------------------------------------- tracts


def tract_table() -> pd.DataFrame:
    c = _cfg()
    tr = pd.read_parquet(path("processed") / "tract_transformed.parquet")
    clean = pd.read_parquet(path("processed") / "tract_clean.parquet")
    labels = pd.read_parquet(path("processed") / "cluster_labels.parquet")
    oof = pd.read_parquet(path("processed") / "classification_oof.parquet")

    poi = pd.concat([minmax(tr[p]) for p in c["poi_components"]], axis=1).mean(axis=1)
    parts = {
        "ev_density": minmax(tr["ev_density"]),
        "multiunit_share": minmax(tr["multiunit_share"]),
    }
    parts["poi"] = minmax(poi)
    demand = pd.concat([parts[k] for k in c["demand_components"]], axis=1).mean(axis=1)
    dist_n = minmax(tr["dist_nearest_charger_km"])

    t = clean[
        [
            "GEOID",
            "tract_name",
            "rep_lat",
            "rep_lon",
            "ev_count",
            "n_stations",
            "dist_nearest_charger_km",
        ]
    ].copy()
    t["demand_score"] = demand.values
    t["distance_score"] = dist_n.values
    t["demand_gap_score"] = (demand * dist_n).values
    t = t.merge(labels[["GEOID", "primary_profile", "is_high_demand_low_supply"]], on="GEOID")
    t = t.merge(oof[["GEOID", "best_proba", "model_flagged_gap"]], on="GEOID")
    t["candidate_source"] = np.select(
        [
            t["is_high_demand_low_supply"] & t["model_flagged_gap"],
            t["is_high_demand_low_supply"],
            t["model_flagged_gap"],
        ],
        ["both", "cluster", "classifier"],
        default="",
    )
    t["is_candidate_tract"] = t["candidate_source"] != ""
    t["gap_rank"] = t["demand_gap_score"].rank(ascending=False, method="min").astype(int)
    return t.sort_values("demand_gap_score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- candidates


def candidate_sites(tracts: pd.DataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    c = _cfg()
    cand_geoids = set(tracts.loc[tracts["is_candidate_tract"], "GEOID"])
    poi = gpd.read_parquet(path("interim") / "osm_poi_king_tracts.parquet")
    pk = poi[(poi["amenity"] == "parking") & poi["GEOID"].isin(cand_geoids)].copy()
    n_all = len(pk)

    utm = pk.to_crs(load_config()["crs"]["measure"])
    pk["area_m2"] = utm.area.values
    access_ok = ~pk["access"].isin(c["exclude_access"])
    type_ok = ~pk["parking"].isin(c["exclude_parking_types"])
    area_ok = pk["area_m2"] >= c["min_lot_area_m2"]
    keep = access_ok & type_ok & area_ok

    centroids = utm.loc[keep].centroid.to_crs(load_config()["crs"]["storage"])
    out = gpd.GeoDataFrame(
        pk.loc[keep, ["osm_type", "osm_id", "name", "access", "parking", "area_m2", "GEOID"]],
        geometry=centroids.values,
        crs=load_config()["crs"]["storage"],
    ).reset_index(drop=True)
    out["lat"], out["lon"] = out.geometry.y, out.geometry.x
    stats = {
        "parking_in_candidate_tracts": n_all,
        "excluded_access": int((~access_ok).sum()),
        "excluded_type": int((access_ok & ~type_ok).sum()),
        "excluded_area": int((access_ok & type_ok & ~area_ok).sum()),
        "candidate_sites": len(out),
        "tracts_with_candidates": int(out["GEOID"].nunique()),
    }
    return out, stats


# --------------------------------------------------------------------------- greedy


def greedy_select(
    tracts: pd.DataFrame, cands: gpd.GeoDataFrame, base_dist: np.ndarray
) -> pd.DataFrame:
    c = _cfg()
    w = tracts["ev_count"].to_numpy(dtype=float)
    D = haversine_km(
        tracts["rep_lat"].to_numpy()[:, None],
        tracts["rep_lon"].to_numpy()[:, None],
        cands["lat"].to_numpy()[None, :],
        cands["lon"].to_numpy()[None, :],
    )  # tracts x candidates
    current = base_dist.copy()
    obj = ev_weighted_mean(w, current)
    tie = cands["GEOID"].map(tracts.set_index("GEOID")["demand_gap_score"]).to_numpy()
    chosen, rows = [], []
    for step in range(1, c["n_sites"] + 1):
        allowed = np.ones(len(cands), dtype=bool)
        if chosen:
            sep = haversine_km(
                cands["lat"].to_numpy()[:, None],
                cands["lon"].to_numpy()[:, None],
                cands.loc[chosen, "lat"].to_numpy()[None, :],
                cands.loc[chosen, "lon"].to_numpy()[None, :],
            )
            allowed &= (sep >= c["min_site_spacing_km"]).all(axis=1)
        new_obj = (w @ np.minimum(current[:, None], D)) / w.sum()
        new_obj[~allowed] = np.inf
        # best objective; ties broken by the higher demand-gap score of the host tract
        order = np.lexsort((-tie, new_obj))
        best = int(order[0])
        current = np.minimum(current, D[:, best])
        rows.append(
            {
                "rank": step,
                "candidate_index": best,
                "ev_weighted_mean_km_before": obj,
                "ev_weighted_mean_km_after": float(new_obj[best]),
                "reduction_km": obj - float(new_obj[best]),
                "tracts_now_nearest": int((D[:, best] <= current + 1e-12).sum()),
            }
        )
        log.info(
            "step %d: candidate %d (%s), EV-weighted mean %.4f -> %.4f km",
            step,
            best,
            cands.loc[best, "name"],
            obj,
            new_obj[best],
        )
        obj = float(new_obj[best])
        chosen.append(best)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- stage


def run(force: bool = False) -> pd.DataFrame:
    tracts = tract_table()
    _table(tracts.round(4), "demand_gap_scores.csv")

    cands, cstats = candidate_sites(tracts)
    if len(cands) < _cfg()["n_sites"]:
        raise RuntimeError(f"only {len(cands)} candidate sites; need {_cfg()['n_sites']}")
    cands.to_parquet(path("processed") / "siting_candidates.parquet", index=False)

    picks = greedy_select(tracts, cands, tracts["dist_nearest_charger_km"].to_numpy())
    site = cands.loc[picks["candidate_index"]].reset_index(drop=True)
    host = tracts.set_index("GEOID")
    sites = pd.concat(
        [picks.drop(columns="candidate_index"), site.drop(columns="geometry")], axis=1
    )
    sites["tract_profile"] = sites["GEOID"].map(host["primary_profile"])
    sites["tract_candidate_source"] = sites["GEOID"].map(host["candidate_source"])
    sites["tract_demand_gap_score"] = sites["GEOID"].map(host["demand_gap_score"])
    sites["tract_gap_rank"] = sites["GEOID"].map(host["gap_rank"])
    sites["tract_ev_count"] = sites["GEOID"].map(host["ev_count"])
    sites["tract_dist_nearest_charger_km_before"] = sites["GEOID"].map(
        host["dist_nearest_charger_km"]
    )
    sites["tract_name"] = sites["GEOID"].map(host["tract_name"])
    sites[["nearby_named_poi", "nearby_named_poi_km"]] = nearest_named_poi(sites)
    _table(sites.round(5), "proposed_sites.csv")
    gpd.GeoDataFrame(
        sites, geometry=gpd.points_from_xy(sites["lon"], sites["lat"]), crs="EPSG:4326"
    ).to_file(path("processed") / "proposed_sites.geojson", driver="GeoJSON")

    src = tracts["candidate_source"].value_counts()
    summary = {
        "tracts_total": len(tracts),
        "tracts_high_demand_low_supply": int(tracts["is_high_demand_low_supply"].sum()),
        "tracts_model_flagged": int(tracts["model_flagged_gap"].sum()),
        "tracts_candidate_union": int(tracts["is_candidate_tract"].sum()),
        "tracts_candidate_intersection": int(src.get("both", 0)),
        **cstats,
        "sites_selected": len(sites),
        "min_pairwise_spacing_km": round(_min_spacing(sites), 3),
    }
    _table(
        pd.DataFrame([summary]).T.reset_index().set_axis(["item", "value"], axis=1),
        "siting_summary.csv",
    )
    (path("processed") / "siting_meta.json").write_text(json.dumps(summary, indent=2))
    log.info("summary: %s", summary)
    return sites


def nearest_named_poi(sites: pd.DataFrame, max_km: float = 0.5) -> pd.DataFrame:
    """Closest named OSM POI (shop/office/parking/university) to each site, for readability."""
    poi = gpd.read_parquet(path("interim") / "osm_poi_king_tracts.parquet")
    poi = poi[poi["name"].notna()]
    rp = poi.geometry.representative_point()
    rows = []
    for lat, lon in zip(sites["lat"], sites["lon"], strict=True):
        d = haversine_km(lat, lon, rp.y.to_numpy(), rp.x.to_numpy())
        i = int(np.argmin(d))
        rows.append(
            (poi["name"].iloc[i], round(float(d[i]), 3)) if d[i] <= max_km else ("", np.nan)
        )
    return pd.DataFrame(rows, columns=["nearby_named_poi", "nearby_named_poi_km"])


def _min_spacing(sites: pd.DataFrame) -> float:
    lat, lon = sites["lat"].to_numpy(), sites["lon"].to_numpy()
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    d[np.eye(len(d), dtype=bool)] = np.inf
    return float(d.min())
