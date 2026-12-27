"""Stage 8 — before / after evaluation of the proposed sites (plan stage 8).

For every tract t (494 after preprocessing), d_t = haversine distance from the tract's
representative point to the nearest open public charger.
  before: existing WA stations (stage 2's dist_nearest_charger_km)
  after:  min(before, distance to the nearest proposed site)
Metrics:
  EV-weighted mean distance = Σ ev_count_t · d_t / Σ ev_count_t
  share of EVs within 1 mile (1.609 km) and 2 miles (3.219 km) of a charger
plus unweighted / tract-count companions. Rule: "after" may never be worse than "before".

Outputs: outputs/tables/evaluation.csv (before/after), evaluation_by_step.csv (k = 0..5
sites added in greedy order), data/processed/tract_distances_after.parquet
"""

from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pandas as pd

from evcs.config import ROOT, load_config, path
from evcs.geo import haversine_km
from evcs.siting import ev_weighted_mean

log = logging.getLogger(__name__)


def _table(df: pd.DataFrame, name: str) -> None:
    out = path("tables") / name
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows)", out.relative_to(ROOT), len(df))


def metrics(ev: np.ndarray, dist: np.ndarray) -> dict:
    th = load_config()["distance"]["coverage_thresholds_km"]
    out = {
        "ev_weighted_mean_distance_km": ev_weighted_mean(ev, dist),
        "mean_tract_distance_km": float(dist.mean()),
        "max_tract_distance_km": float(dist.max()),
    }
    for label, km in (("1mi", th["one_mile"]), ("2mi", th["two_mile"])):
        inside = dist <= km
        out[f"ev_within_{label}_pct"] = float(100 * ev[inside].sum() / ev.sum())
        out[f"ev_within_{label}_count"] = int(ev[inside].sum())
        out[f"tracts_within_{label}"] = int(inside.sum())
    return out


# Direction of improvement for each metric: -1 lower is better, +1 higher is better
BETTER = {
    "ev_weighted_mean_distance_km": -1,
    "mean_tract_distance_km": -1,
    "max_tract_distance_km": -1,
    "ev_within_1mi_pct": 1,
    "ev_within_1mi_count": 1,
    "tracts_within_1mi": 1,
    "ev_within_2mi_pct": 1,
    "ev_within_2mi_count": 1,
    "tracts_within_2mi": 1,
}


def run(force: bool = False) -> pd.DataFrame:
    tracts = pd.read_parquet(path("processed") / "tract_clean.parquet")
    # full-precision source (the CSV in outputs/tables is rounded for reading)
    sites = gpd.read_file(path("processed") / "proposed_sites.geojson").sort_values("rank")
    ev = tracts["ev_count"].to_numpy(dtype=float)
    before = tracts["dist_nearest_charger_km"].to_numpy(dtype=float)

    D = haversine_km(
        tracts["rep_lat"].to_numpy()[:, None],
        tracts["rep_lon"].to_numpy()[:, None],
        sites["lat"].to_numpy()[None, :],
        sites["lon"].to_numpy()[None, :],
    )

    steps, current = [], before.copy()
    steps.append({"sites_added": 0, **metrics(ev, current)})
    for k in range(len(sites)):
        current = np.minimum(current, D[:, k])
        steps.append({"sites_added": k + 1, **metrics(ev, current)})
    by_step = pd.DataFrame(steps)
    after = current

    m_before, m_after = metrics(ev, before), metrics(ev, after)
    rows = []
    for name, sign in BETTER.items():
        b, a = m_before[name], m_after[name]
        rows.append(
            {
                "metric": name,
                "before": b,
                "after": a,
                "change": a - b,
                "change_pct": 100 * (a - b) / b if b else np.nan,
                "not_worse": bool((a - b) * sign >= -1e-12),
            }
        )
    ev_table = pd.DataFrame(rows)

    # Consistency checks (plan section 7)
    if not ev_table["not_worse"].all():
        raise RuntimeError(f"'after' worse than 'before': {ev_table[~ev_table['not_worse']]}")
    if (after > before + 1e-12).any():
        raise RuntimeError("a tract got farther from a charger after adding sites")
    greedy_last = float(sites["ev_weighted_mean_km_after"].iloc[-1])
    if abs(greedy_last - m_after["ev_weighted_mean_distance_km"]) > 1e-6:
        raise RuntimeError("evaluation disagrees with the greedy objective from stage 7")

    _table(ev_table.round(4), "evaluation.csv")
    _table(by_step.round(4), "evaluation_by_step.csv")
    out = tracts[["GEOID", "ev_count"]].assign(
        dist_before_km=before,
        dist_after_km=after,
        improved=after < before - 1e-12,
        nearest_new_site_rank=D.argmin(axis=1) + 1,
    )
    out.to_parquet(path("processed") / "tract_distances_after.parquet", index=False)

    improved = out[out["improved"]]
    log.info(
        "EV-weighted mean %.3f -> %.3f km; within 1 mi %.2f%% -> %.2f%%; within 2 mi "
        "%.2f%% -> %.2f%%; %d tracts (%d EVs) got closer",
        m_before["ev_weighted_mean_distance_km"],
        m_after["ev_weighted_mean_distance_km"],
        m_before["ev_within_1mi_pct"],
        m_after["ev_within_1mi_pct"],
        m_before["ev_within_2mi_pct"],
        m_after["ev_within_2mi_pct"],
        len(improved),
        int(improved["ev_count"].sum()),
    )
    return ev_table
