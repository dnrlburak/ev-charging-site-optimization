"""Stage 2 — integration and tract-level features (plan section 3).

One row per 2020 King County census tract. Inputs are the raw files from stage 1 and
data/interim/osm_poi_king.parquet. Outputs:
  data/processed/tract_features.parquet and .csv  — the modelling table (no geometry)
  data/interim/tracts_king.parquet                — tract polygons (GeoParquet)
  data/interim/stations_wa.parquet                — open public WA stations, in_king, GEOID
  data/interim/osm_poi_king_tracts.parquet        — King POIs with their tract GEOID

Missing values are left as NaN here (e.g. densities of the water-only tract, the ACS
income sentinel); stage 3 reports and handles them.
"""

from __future__ import annotations

import logging

import geopandas as gpd
import pandas as pd
import shapely

from evcs import acquire
from evcs.config import ROOT, load_config, path
from evcs.geo import assign_tract, load_king_tracts, nearest_haversine_km

log = logging.getLogger(__name__)

# Feature groups. The classification task may only use DEMAND_FEATURES (leakage rule:
# nothing derived from stations).
DEMAND_FEATURES = [
    "ev_count",
    "bev_count",
    "phev_count",
    "ev_density",
    "ev_per_1000_pop",
    "pop_density",
    "housing_density",
    "multiunit_share",
    "renter_share",
    "median_income",
    "poi_parking_density",
    "poi_retail_density",
    "poi_office_density",
    "has_university",
]
SUPPLY_FEATURES = [
    "n_stations",
    "l2_ports",
    "dcfc_ports",
    "ports_per_100ev",
    "dist_nearest_charger_km",
    "dist_nearest_dcfc_km",
]
TARGET = "has_public_charger"
ID_COLUMNS = ["GEOID", "tract_name", "aland_km2", "awater_km2", "rep_lat", "rep_lon"]
CONTEXT_COLUMNS = [
    "population",
    "housing_units",
    "n_poi_parking",
    "n_poi_retail",
    "n_poi_office",
    "n_university",
]

MULTIUNIT_PARTS = [f"B25024_{i:03d}E" for i in range(4, 10)]  # 2 units ... 50+ units


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den with NaN where den is 0 or missing."""
    den = den.astype(float)
    return num.astype(float) / den.where(den > 0)


# --------------------------------------------------------------------------- sources


def ev_counts(king_geoids: set[str]) -> tuple[pd.DataFrame, int]:
    """EV / BEV / PHEV counts per tract and the number of filtered King EV rows."""
    cfg = load_config()
    ev = pd.read_csv(
        path("raw") / cfg["sources"]["ev_population"]["file"], dtype=str, low_memory=False
    )
    geoid = acquire.normalize_geoid(ev[acquire.ev_tract_column(ev)])
    keep = (ev["State"] == "WA") & geoid.str.startswith(cfg["study_area"]["geoid_prefix"], na=False)
    ev = ev[keep].assign(GEOID=geoid[keep])
    unknown = ~ev["GEOID"].isin(king_geoids)
    if unknown.any():
        log.warning("%d King EV rows have a GEOID not among TIGER tracts", int(unknown.sum()))

    vtype = ev["Electric Vehicle Type"].fillna("")
    ev = ev.assign(
        is_bev=vtype.str.contains("BEV").astype(int),
        is_phev=vtype.str.contains("PHEV").astype(int),
    )
    counts = ev.groupby("GEOID").agg(
        ev_count=("GEOID", "size"), bev_count=("is_bev", "sum"), phev_count=("is_phev", "sum")
    )
    return counts, len(ev)


def acs_table() -> pd.DataFrame:
    """ACS variables per tract; negative sentinel values (e.g. -666666666) become NaN."""
    src = load_config()["sources"]["acs"]
    acs = pd.read_csv(path("raw") / src["file"], dtype=str)
    acs["GEOID"] = acs["state"] + acs["county"] + acs["tract"]
    vals = acs[src["variables"]].apply(pd.to_numeric, errors="coerce")
    n_sentinel = int((vals < 0).sum().sum())
    vals = vals.mask(vals < 0)
    log.info("ACS: %d negative sentinel cell(s) set to NaN", n_sentinel)

    out = pd.DataFrame({"GEOID": acs["GEOID"]})
    out["population"] = vals["B01003_001E"]
    out["housing_units"] = vals["B25001_001E"]
    out["multiunit_share"] = _safe_div(vals[MULTIUNIT_PARTS].sum(axis=1), vals["B25024_001E"])
    out["renter_share"] = _safe_div(vals["B25003_003E"], vals["B25003_001E"])
    out["median_income"] = vals["B19013_001E"]
    return out.set_index("GEOID")


def stations(tracts: gpd.GeoDataFrame, county) -> gpd.GeoDataFrame:
    """Open, public WA stations with in_king flag and the King tract they fall in."""
    src = load_config()["sources"]["stations"]
    st = pd.read_csv(path("raw") / src["file"], low_memory=False)
    st = st[(st["Status Code"] == "E") & (st["Access Code"] == "public")]
    st = st.dropna(subset=["Latitude", "Longitude"])
    gdf = gpd.GeoDataFrame(
        {
            "station_id": st["ID"].values,
            "name": st["Station Name"].values,
            "city": st["City"].values,
            "l2_ports": st["EV Level2 EVSE Num"].fillna(0).astype(int).values,
            "dcfc_ports": st["EV DC Fast Count"].fillna(0).astype(int).values,
            "latitude": st["Latitude"].values,
            "longitude": st["Longitude"].values,
        },
        geometry=gpd.points_from_xy(st["Longitude"], st["Latitude"]),
        crs="EPSG:4326",
    )
    gdf["in_king"] = shapely.contains_xy(county, gdf["longitude"], gdf["latitude"])
    gdf["GEOID"] = pd.Series(pd.NA, index=gdf.index, dtype="string")
    king = gdf["in_king"]
    gdf.loc[king, "GEOID"] = assign_tract(gdf.loc[king, "geometry"], tracts)
    return gdf


def poi_counts(tracts: gpd.GeoDataFrame) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """POI counts per tract (parking, retail=shop, office, university/college)."""
    src = load_config()["sources"]["osm_poi"]
    poi = gpd.read_parquet(path("interim") / src["extract_file"])
    poi = poi[poi["in_king"]].copy()
    rep = poi.geometry.representative_point()
    poi["GEOID"] = assign_tract(rep, tracts)
    poi["is_parking"] = (poi["amenity"] == "parking").astype(int)
    poi["is_retail"] = poi["shop"].notna().astype(int)
    poi["is_office"] = poi["office"].notna().astype(int)
    poi["is_university"] = poi["amenity"].isin(["university", "college"]).astype(int)
    counts = poi.groupby("GEOID").agg(
        n_poi_parking=("is_parking", "sum"),
        n_poi_retail=("is_retail", "sum"),
        n_poi_office=("is_office", "sum"),
        n_university=("is_university", "sum"),
    )
    return counts, poi


# --------------------------------------------------------------------------- stage


def build() -> tuple[pd.DataFrame, dict]:
    tracts = load_king_tracts()
    county = shapely.union_all(tracts.geometry.values)
    shapely.prepare(county)
    geoids = set(tracts["GEOID"])

    evc, n_ev_rows = ev_counts(geoids)
    acs = acs_table()
    st = stations(tracts, county)
    poic, poi = poi_counts(tracts)

    df = pd.DataFrame(tracts.drop(columns="geometry")).set_index("GEOID")
    df = df.join(acs).join(evc).join(poic)
    count_cols = ["ev_count", "bev_count", "phev_count", *CONTEXT_COLUMNS[2:]]
    df[count_cols] = df[count_cols].fillna(0).astype(int)

    # ---- demand
    df["ev_density"] = _safe_div(df["ev_count"], df["aland_km2"])
    df["ev_per_1000_pop"] = 1000 * _safe_div(df["ev_count"], df["population"])
    df["pop_density"] = _safe_div(df["population"], df["aland_km2"])
    df["housing_density"] = _safe_div(df["housing_units"], df["aland_km2"])
    df["poi_parking_density"] = _safe_div(df["n_poi_parking"], df["aland_km2"])
    df["poi_retail_density"] = _safe_div(df["n_poi_retail"], df["aland_km2"])
    df["poi_office_density"] = _safe_div(df["n_poi_office"], df["aland_km2"])
    df["has_university"] = (df["n_university"] > 0).astype(int)

    # ---- supply (counts: King stations inside the tract)
    king_st = st[st["in_king"]]
    sup = king_st.groupby("GEOID").agg(
        n_stations=("station_id", "size"),
        l2_ports=("l2_ports", "sum"),
        dcfc_ports=("dcfc_ports", "sum"),
    )
    df = df.join(sup)
    df[["n_stations", "l2_ports", "dcfc_ports"]] = (
        df[["n_stations", "l2_ports", "dcfc_ports"]].fillna(0).astype(int)
    )
    df["ports_per_100ev"] = 100 * _safe_div(df["l2_ports"] + df["dcfc_ports"], df["ev_count"])

    # ---- supply (distances: all open public WA stations, to avoid a county-border effect)
    df["dist_nearest_charger_km"], _ = nearest_haversine_km(
        df["rep_lat"].values, df["rep_lon"].values, st["latitude"].values, st["longitude"].values
    )
    dc = st[st["dcfc_ports"] > 0]
    df["dist_nearest_dcfc_km"], _ = nearest_haversine_km(
        df["rep_lat"].values, df["rep_lon"].values, dc["latitude"].values, dc["longitude"].values
    )

    # ---- target
    df[TARGET] = (df["n_stations"] >= 1).astype(int)

    df = df.reset_index()[
        [*ID_COLUMNS, *CONTEXT_COLUMNS, *DEMAND_FEATURES, *SUPPLY_FEATURES, TARGET]
    ]

    checks = {
        "tracts": (len(df), len(tracts)),
        "ev_total": (int(df["ev_count"].sum()), n_ev_rows),
        "stations_in_king": (int(df["n_stations"].sum()), int(king_st["GEOID"].notna().sum())),
        "stations_king_polygon": (int(king_st["GEOID"].notna().sum()), int(st["in_king"].sum())),
        "bev_plus_phev": (int(df["bev_count"].sum() + df["phev_count"].sum()), n_ev_rows),
    }
    extras = {
        "tracts_gdf": tracts,
        "stations": st,
        "poi": poi,
        "n_wa_stations": len(st),
        "n_wa_dcfc_stations": len(dc),
    }
    return df, {"checks": checks, **extras}


def run(force: bool = False) -> pd.DataFrame:
    out_parquet = path("processed") / "tract_features.parquet"
    out_csv = path("processed") / "tract_features.csv"

    df, info = build()

    failed = []
    for name, (got, expected) in info["checks"].items():
        ok = got == expected
        log.info(
            "check %-22s %s (got %d, expected %d)", name, "OK" if ok else "FAIL", got, expected
        )
        if not ok:
            failed.append(name)
    leak = set(DEMAND_FEATURES) & (set(SUPPLY_FEATURES) | {TARGET})
    if leak:
        failed.append(f"leakage: {sorted(leak)}")
    if failed:
        raise RuntimeError(f"stage 2 checks failed: {failed}")

    df.to_parquet(out_parquet, index=False)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    info["tracts_gdf"].to_parquet(path("interim") / "tracts_king.parquet", index=False)
    info["stations"].to_parquet(path("interim") / "stations_wa.parquet", index=False)
    info["poi"].to_parquet(path("interim") / "osm_poi_king_tracts.parquet", index=False)

    log.info(
        "tract_features: %d rows x %d cols; distances use %d WA stations (%d with DC fast)",
        *df.shape,
        info["n_wa_stations"],
        info["n_wa_dcfc_stations"],
    )
    nan = df.isna().sum()
    nan = nan[nan > 0]
    log.info("NaN per column: %s", nan.to_dict() if len(nan) else "none")
    log.info("class balance %s: %s", TARGET, df[TARGET].value_counts().to_dict())
    log.info("wrote %s and %s", out_parquet.relative_to(ROOT), out_csv.relative_to(ROOT))
    return df
