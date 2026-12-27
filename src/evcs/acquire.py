"""Stage 1 — data acquisition.

Downloads D1–D5 (plan section 2) into data/raw/. A file that already exists is not
downloaded again unless --force is given. Every download is recorded with its UTC
timestamp in data/raw/_downloads.json, and outputs/tables/data_inventory.csv lists, per
source, the download date, raw row count and row count after the study-area filter.

Raw files are never modified; the filters here only count rows for the inventory.
The one derived file is data/interim/osm_poi_king.parquet: the tagged POIs pulled out of
the 367 MB Washington .osm.pbf, cached because reading the PBF takes minutes.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
import shapely
from shapely.geometry.base import BaseGeometry

from evcs.config import ROOT, census_api_key, load_config, nrel_api_key, path

log = logging.getLogger(__name__)

TIMEOUT_S = 600
MANIFEST_NAME = "_downloads.json"
OSM_CONF = Path(__file__).with_name("osmconf_poi.ini")
OSM_KEEP_COLS = [
    "osm_type",
    "osm_id",
    "osm_layer",
    "amenity",
    "shop",
    "office",
    "name",
    "parking",
    "access",
]


# --------------------------------------------------------------------------- helpers


def _manifest() -> dict:
    f = path("raw") / MANIFEST_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _record_download(file: Path, source_url: str, **extra: str) -> None:
    m = _manifest()
    m[file.name] = {
        "url": source_url,
        "downloaded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "bytes": file.stat().st_size,
        **extra,
    }
    (path("raw") / MANIFEST_NAME).write_text(json.dumps(m, indent=2), encoding="utf-8")


def _download(url: str, dest: Path, *, params=None, force: bool, public_url: str) -> None:
    """Stream url to dest (via a .part file). public_url is what gets logged (no API key)."""
    if dest.exists() and not force:
        log.info("cached, skipping download: %s", dest.name)
        return
    log.info("downloading %s -> %s", public_url, dest.name)
    tmp = dest.with_name(dest.name + ".part")
    extra: dict[str, str] = {}
    try:
        with requests.get(url, params=params, stream=True, timeout=TIMEOUT_S) as r:
            r.raise_for_status()
            if params is None and r.url != url:
                extra["resolved_url"] = r.url  # e.g. Geofabrik's dated file name
            if r.headers.get("Last-Modified"):
                extra["last_modified"] = r.headers["Last-Modified"]
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    except requests.HTTPError as e:
        # Do not let the API key end up in the traceback.
        tmp.unlink(missing_ok=True)
        status = e.response.status_code if e.response is not None else "?"
        raise RuntimeError(f"HTTP {status} while downloading {public_url}") from None
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    _record_download(dest, public_url, **extra)
    log.info("saved %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)


def normalize_geoid(s: pd.Series) -> pd.Series:
    """Tract GEOID as an 11-character string (handles '5.3033e10', '53033005302.0', ints)."""
    num = pd.to_numeric(s, errors="coerce")
    out = num.astype("Int64").astype("string").str.zfill(11)
    return out.where(num.notna())


# --------------------------------------------------------------------------- D3 tracts


def get_tracts(force: bool) -> tuple[Path, dict, gpd.GeoDataFrame]:
    cfg = load_config()
    src = cfg["sources"]["tracts"]
    dest = path("raw") / src["file"]
    _download(src["url"], dest, force=force, public_url=src["url"])

    wa = gpd.read_file(dest)
    king = wa[wa["COUNTYFP"] == cfg["study_area"]["county_fips"]].to_crs(cfg["crs"]["storage"])
    water_only = int((king["ALAND"] == 0).sum())
    stats = {
        "raw_rows": len(wa),
        "filter": "COUNTYFP == '033'",
        "filtered_rows": len(king),
        "notes": f"{water_only} King tract(s) with ALAND == 0 (water only); CRS {wa.crs.srs}",
    }
    return dest, stats, king


def king_polygon(king_tracts: gpd.GeoDataFrame) -> BaseGeometry:
    poly = shapely.union_all(king_tracts.geometry.values)
    shapely.prepare(poly)
    return poly


# --------------------------------------------------------------------------- D1 EVs

# The tract column was "2020 Census Tract"; the published file now calls it "2020 GEOID"
# (seen 2026-12-10). Both hold the 11-digit 2020 tract GEOID.
EV_TRACT_COLUMNS = ("2020 GEOID", "2020 Census Tract")


def ev_tract_column(ev: pd.DataFrame) -> str:
    for c in EV_TRACT_COLUMNS:
        if c in ev.columns:
            return c
    raise KeyError(f"no tract column among {EV_TRACT_COLUMNS}; columns: {list(ev.columns)}")


def get_ev_population(force: bool) -> tuple[Path, dict]:
    cfg = load_config()
    src = cfg["sources"]["ev_population"]
    dest = path("raw") / src["file"]
    _download(src["url"], dest, force=force, public_url=src["url"])

    ev = pd.read_csv(dest, dtype=str, low_memory=False)
    tract_col = ev_tract_column(ev)
    geoid = normalize_geoid(ev[tract_col])
    in_wa = ev["State"] == "WA"
    in_king = in_wa & geoid.str.startswith(cfg["study_area"]["geoid_prefix"], na=False)
    vtype = ev.loc[in_king, "Electric Vehicle Type"].fillna("")
    n_bev = int(vtype.str.contains("BEV").sum())
    n_phev = int(vtype.str.contains("PHEV").sum())
    county_king = int((in_wa & (ev["County"] == "King")).sum())
    stats = {
        "raw_rows": len(ev),
        "filter": f"State == 'WA' and tract GEOID ('{tract_col}') starts with 53033",
        "filtered_rows": int(in_king.sum()),
        "notes": (
            f"BEV {n_bev}, PHEV {n_phev}; {int(in_wa.sum())} WA rows; "
            f"{int(geoid.isna().sum())} rows without tract; "
            f"County == 'King' gives {county_king}; "
            f"{geoid[in_king].nunique()} distinct King tracts"
        ),
    }
    return dest, stats


# --------------------------------------------------------------------------- D2 stations


def get_stations(force: bool, county: BaseGeometry) -> tuple[Path, dict]:
    src = load_config()["sources"]["stations"]
    dest = path("raw") / src["file"]
    params = dict(src["params"])
    public_url = src["url"] + "?" + "&".join(f"{k}={v}" for k, v in params.items())
    params["api_key"] = nrel_api_key()
    _download(src["url"], dest, params=params, force=force, public_url=public_url)

    st = pd.read_csv(dest, low_memory=False)
    ok = (st["Status Code"] == "E") & (st["Access Code"] == "public")
    no_xy = st["Latitude"].isna() | st["Longitude"].isna()
    inside = pd.Series(shapely.contains_xy(county, st["Longitude"], st["Latitude"]), index=st.index)
    sel = st[ok & inside]
    l2 = int(sel["EV Level2 EVSE Num"].fillna(0).sum())
    dc = int(sel["EV DC Fast Count"].fillna(0).sum())
    stats = {
        "raw_rows": len(st),
        "filter": "Status Code == 'E', Access Code == 'public', point inside King County polygon",
        "filtered_rows": len(sel),
        "notes": (
            f"WA rows not E/public: {int((~ok).sum())}; "
            f"missing coordinates: {int(no_xy.sum())}; "
            f"King: {l2} Level 2 ports, {dc} DC fast ports; "
            f"key: {'own' if nrel_api_key() != 'DEMO_KEY' else 'DEMO_KEY'}"
        ),
    }
    return dest, stats


# --------------------------------------------------------------------------- D4 ACS


def get_acs(force: bool, king_geoids: set[str]) -> tuple[Path, dict]:
    cfg = load_config()
    src = cfg["sources"]["acs"]
    area = cfg["study_area"]
    dest = path("raw") / src["file"]
    params = [
        ("get", ",".join(["NAME", *src["variables"]])),
        ("for", "tract:*"),
        ("in", f"state:{area['state_fips']}"),
        ("in", f"county:{area['county_fips']}"),
    ]
    public_url = src["url"] + "?" + "&".join(f"{k}={v}" for k, v in params)
    if not dest.exists() or force:
        log.info("downloading %s", public_url)
        key = census_api_key()
        if key:
            params.append(("key", key))
        r = requests.get(src["url"], params=params, timeout=TIMEOUT_S, allow_redirects=False)
        if r.is_redirect or r.headers.get("X-DataWebAPI-KeyError"):
            raise RuntimeError(
                "Census API refused the request (missing or invalid key; redirect to "
                f"{r.headers.get('Location', '?')}). Put CENSUS_API_KEY=... in .env "
                "(free: https://api.census.gov/data/key_signup.html)."
            )
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code} from Census API for {public_url}")
        rows = r.json()
        pd.DataFrame(rows[1:], columns=rows[0]).to_csv(dest, index=False)
        _record_download(dest, public_url)
    else:
        log.info("cached, skipping download: %s", dest.name)

    acs = pd.read_csv(dest, dtype=str)
    geoid = acs["state"] + acs["county"] + acs["tract"]
    matched = geoid.isin(king_geoids)
    values = acs[src["variables"]].apply(pd.to_numeric, errors="coerce")
    n_sentinel = int((values < 0).sum().sum())
    zero_pop = int((values["B01003_001E"] == 0).sum())
    stats = {
        "raw_rows": len(acs),
        "filter": "GEOID (state+county+tract) present in TIGER 2020 King tracts",
        "filtered_rows": int(matched.sum()),
        "notes": (
            f"{len(src['variables'])} variables; {n_sentinel} negative sentinel cell(s) "
            f"(-> NaN in later stages); {zero_pop} tract(s) with population 0; "
            f"{len(king_geoids - set(geoid))} TIGER tract(s) missing from ACS"
        ),
    }
    return dest, stats


# --------------------------------------------------------------------------- D5 OSM POIs


def _poi_where(tags: dict) -> str:
    """OGR SQL filter equivalent to the config tags ({key: [values]} or {key: True})."""
    parts = []
    for key, val in tags.items():
        if val is True:
            parts.append(f"{key} IS NOT NULL")
        else:
            vals = ", ".join(f"'{v}'" for v in val)
            parts.append(f"{key} IN ({vals})")
    return " OR ".join(parts)


def extract_osm_poi(pbf: Path, county: BaseGeometry, tags: dict) -> gpd.GeoDataFrame:
    """Tagged POIs from the .osm.pbf inside the county bounding box.

    Nodes come from the 'points' layer; closed ways and multipolygon relations (most
    parking lots) from the 'multipolygons' layer. `in_king` marks features whose
    representative point falls inside the King County polygon.
    """
    import pyogrio

    pyogrio.set_gdal_config_options(
        {"OSM_CONFIG_FILE": str(OSM_CONF), "OSM_MAX_TMPFILE_SIZE": "1024"}
    )
    where = _poi_where(tags)
    frames = []
    for layer in ("points", "multipolygons"):
        log.info("reading OSM layer '%s' (%s) — can take a few minutes", layer, where)
        gdf = pyogrio.read_dataframe(pbf, layer=layer, where=where, bbox=county.bounds)
        if layer == "multipolygons":
            # osm_id is set for relations, osm_way_id for closed ways
            gdf["osm_type"] = gdf["osm_id"].notna().map({True: "relation", False: "way"})
            gdf["osm_id"] = gdf["osm_id"].fillna(gdf["osm_way_id"])
        else:
            gdf["osm_type"] = "node"
        gdf["osm_layer"] = layer
        frames.append(gdf[[*OSM_KEEP_COLS, "geometry"]])
        log.info("  %s: %d features in county bbox", layer, len(gdf))
    poi = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    rep = poi.geometry.representative_point()
    poi["in_king"] = shapely.contains_xy(county, rep.x.values, rep.y.values)
    return poi


def get_osm_poi(force: bool, county: BaseGeometry) -> tuple[Path, dict]:
    src = load_config()["sources"]["osm_poi"]
    pbf = path("raw") / src["file"]
    _download(src["url"], pbf, force=force, public_url=src["url"])

    out = path("interim") / src["extract_file"]
    if not out.exists() or force:
        poi = extract_osm_poi(pbf, county, src["tags"])
        poi.to_parquet(out, index=False)
        log.info("wrote %s (%d features)", out.relative_to(ROOT), len(poi))
    else:
        log.info("cached extract: %s", out.relative_to(ROOT))

    poi = gpd.read_parquet(out)
    king = poi[poi["in_king"]]
    amenity = king["amenity"]
    stats = {
        "raw_rows": len(poi),
        "filter": "tags as config.yaml (OR), in county bbox; representative point in King polygon",
        "filtered_rows": len(king),
        "notes": (
            f"parking {int((amenity == 'parking').sum())}, "
            f"shop {int(king['shop'].notna().sum())}, "
            f"office {int(king['office'].notna().sum())}, "
            f"university/college {int(amenity.isin(['university', 'college']).sum())}; "
            f"OSM types {king['osm_type'].value_counts().to_dict()}; "
            f"extract: data/interim/{out.name}"
        ),
    }
    return pbf, stats


# --------------------------------------------------------------------------- stage


def run(force: bool = False) -> pd.DataFrame:
    cfg = load_config()
    results: list[tuple[str, str, Path, dict]] = []

    tracts_file, tract_stats, king_tracts = get_tracts(force)
    county = king_polygon(king_tracts)
    king_geoids = set(king_tracts["GEOID"])

    results.append(("D1", "WA Electric Vehicle Population", *get_ev_population(force)))
    results.append(("D2", "NREL/AFDC charging stations (WA, ELEC)", *get_stations(force, county)))
    results.append(("D3", "TIGER/Line 2020 census tracts (WA)", tracts_file, tract_stats))
    results.append(("D4", "ACS 5-year 2023, King tracts", *get_acs(force, king_geoids)))
    results.append(
        ("D5", "OpenStreetMap POIs (parking/shop/office/univ.)", *get_osm_poi(force, county))
    )

    manifest = _manifest()
    rows = []
    for sid, name, file, stats in results:
        entry = manifest.get(file.name, {})
        rows.append(
            {
                "source": sid,
                "dataset": name,
                "url": entry.get("url", ""),
                "file": f"data/raw/{file.name}",
                "downloaded_at_utc": entry.get("downloaded_at_utc", ""),
                "size_mb": round(file.stat().st_size / 1e6, 2),
                "raw_rows": stats["raw_rows"],
                "filter": stats["filter"],
                "filtered_rows": stats["filtered_rows"],
                "notes": stats["notes"],
            }
        )
        log.info(
            "%s %s: raw %d -> filtered %d | %s",
            sid,
            name,
            stats["raw_rows"],
            stats["filtered_rows"],
            stats["notes"],
        )

    inv = pd.DataFrame(rows)
    out = ROOT / cfg["inventory_table"]
    out.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s", out.relative_to(ROOT))
    return inv
