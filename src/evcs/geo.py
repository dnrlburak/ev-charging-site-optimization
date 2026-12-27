"""Spatial helpers: King County tracts, point-in-polygon joins, haversine nearest neighbour."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from evcs.config import load_config, path


def earth_radius_km() -> float:
    return float(load_config()["distance"]["earth_radius_km"])


def load_king_tracts() -> gpd.GeoDataFrame:
    """2020 King County tracts (EPSG:4326) with land/water area and a representative point.

    The representative point is computed in UTM 10N (EPSG:32610) so it is guaranteed to lie
    inside the tract polygon, then converted back to lat/lon for haversine distances.
    """
    cfg = load_config()
    src = cfg["sources"]["tracts"]
    wa = gpd.read_file(path("raw") / src["file"])
    king = wa[wa["COUNTYFP"] == cfg["study_area"]["county_fips"]].copy()
    king = king.to_crs(cfg["crs"]["storage"])

    rep = king.to_crs(cfg["crs"]["measure"]).representative_point().to_crs(cfg["crs"]["storage"])
    out = gpd.GeoDataFrame(
        {
            "GEOID": king["GEOID"].astype(str).values,
            "tract_name": king["NAMELSAD"].values,
            "aland_km2": king["ALAND"].astype(float).values / 1e6,
            "awater_km2": king["AWATER"].astype(float).values / 1e6,
            "rep_lat": rep.y.values,
            "rep_lon": rep.x.values,
        },
        geometry=king.geometry.values,
        crs=king.crs,
    )
    return out.sort_values("GEOID").reset_index(drop=True)


def assign_tract(points: gpd.GeoSeries, tracts: gpd.GeoDataFrame) -> pd.Series:
    """GEOID of the tract containing each point (NaN if none).

    `intersects` keeps points that sit exactly on a shared boundary; such a point matches
    two tracts and is given to the first one so it is counted once.
    """
    pts = gpd.GeoDataFrame(geometry=points.to_crs(tracts.crs))
    joined = gpd.sjoin(pts, tracts[["GEOID", "geometry"]], how="left", predicate="intersects")
    joined = joined[~joined.index.duplicated(keep="first")]
    return joined["GEOID"].reindex(points.index)


def nearest_haversine_km(
    query_lat: np.ndarray,
    query_lon: np.ndarray,
    ref_lat: np.ndarray,
    ref_lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Great-circle distance (km) from each query point to its nearest reference point.

    Returns (distance_km, index into the reference arrays). Uses sklearn BallTree with the
    haversine metric, which expects [lat, lon] in radians.
    """
    tree = BallTree(np.radians(np.c_[ref_lat, ref_lon]), metric="haversine")
    dist, idx = tree.query(np.radians(np.c_[query_lat, query_lon]), k=1)
    return dist[:, 0] * earth_radius_km(), idx[:, 0]


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Element-wise great-circle distance in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * earth_radius_km() * np.arcsin(np.sqrt(a))
