"""Stage 'orange' — Orange 3 .tab files for the live demo (plan stage 9).

Orange 3 header format (tab-separated, three header rows):
  row 1 attribute names
  row 2 types: continuous | discrete | string
  row 3 flags: class | meta | (empty)

classification_{all,selected}.tab: tract_transformed values (log1p applied, NOT scaled —
  as in Python, scaling belongs inside the CV folds: Preprocess → Normalize → Test & Score);
  class = has_public_charger (yes/no); GEOID and tract_name are meta.
clustering_{all,selected}.tab: tract_scaled values (z-scores, identical to the Python
  clustering input); the Python primary K-Means label and profile are meta, for comparison.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from evcs.config import ROOT, path

log = logging.getLogger(__name__)

DISCRETE = {"has_university"}  # discrete only while still 0/1 (not z-scored)
STRING_METAS = {"GEOID", "tract_name"}


def write_tab(
    df: pd.DataFrame, features: list[str], cls: str | None, metas: list[str], name: str
) -> None:
    cols = features + ([cls] if cls else []) + metas
    types, flags = [], []
    for c in cols:
        if c in metas:
            types.append("string" if c in STRING_METAS else "discrete")
            flags.append("meta")
        elif c == cls:
            types.append("discrete")
            flags.append("class")
        else:
            is_binary = c in DISCRETE and set(df[c].dropna().unique()) <= {0, 1}
            types.append("discrete" if is_binary else "continuous")
            flags.append("")
    body = df[cols].copy()
    for c in cols:
        if types[cols.index(c)] == "continuous":
            body[c] = body[c].map(lambda v: f"{v:.6g}")
        else:
            body[c] = body[c].astype(str)
    out = path("orange") / name
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(cols) + "\n")
        f.write("\t".join(types) + "\n")
        f.write("\t".join(flags) + "\n")
        body.to_csv(f, sep="\t", header=False, index=False, lineterminator="\n")
    log.info("wrote %s (%d rows x %d columns)", out.relative_to(ROOT), len(body), len(cols))


def run(force: bool = False) -> None:
    sets = json.loads((path("processed") / "feature_sets.json").read_text())
    tr = pd.read_parquet(path("processed") / "tract_transformed.parquet")
    sc = pd.read_parquet(path("processed") / "tract_scaled.parquet")
    labels = pd.read_parquet(path("processed") / "cluster_labels.parquet")

    cl = tr.copy()
    cl["has_public_charger"] = cl["has_public_charger"].map({1: "yes", 0: "no"})
    for s in ("all", "selected"):
        write_tab(
            cl,
            sets[f"classification_{s}"],
            "has_public_charger",
            ["GEOID", "tract_name"],
            f"classification_{s}.tab",
        )

    km = sc.merge(labels[["GEOID", "primary_cluster", "primary_profile"]], on="GEOID")
    km["python_kmeans_cluster"] = "C" + km["primary_cluster"].astype(str)
    km["python_profile"] = km["primary_profile"]
    for s in ("all", "selected"):
        write_tab(
            km,
            sets[f"clustering_{s}"],
            None,
            ["GEOID", "tract_name", "python_kmeans_cluster", "python_profile"],
            f"clustering_{s}.tab",
        )
