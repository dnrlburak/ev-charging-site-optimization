# Optimizing EV Charging Station Locations — King County, WA

COM4569 / CMP4569 Data Mining term project (Ankara University, Computer Engineering).

This pipeline recommends **five additional public EV charging sites** across 494 populated 2020 Census Tracts in King County, WA (`145,585` registered EVs). Demand signals combine Washington DOL EV registrations, U.S. Census ACS demographics/housing, and OpenStreetMap POIs; supply comes from NREL/AFDC charging stations. Unsupervised clustering (**K-Means**, **Agglomerative-Ward**, **DBSCAN**) and an auxiliary supervised model (**Decision Tree**, **Random Forest**, **kNN**, **Naive Bayes** predicting `has_public_charger`) identify high-demand / low-supply tracts and rank 1,498 candidate parking lots.

![Proposed EV Charging Sites](outputs/figures/map_proposed_sites.png)

## Key Results (`outputs/tables/evaluation.csv`)

Adding 5 spatially separated charging stations (`min_pairwise_spacing = 7.28 km`) yields measurable county-wide coverage improvements:

| Metric | Before | After | Change |
|---|---:|---:|---:|
| EV-weighted mean distance to nearest charger | 1.5192 km | **1.4455 km** | **−4.85%** (−0.0736 km) |
| Mean census tract distance to nearest charger | 1.4299 km | **1.3838 km** | **−3.23%** (−0.0461 km) |
| EVs within 1 mile of a public charger | 66.66% (97,040) | **69.28% (100,858)** | **+2.62 pp (+3,818 EVs)** |
| Census tracts within 1 mile of a charger | 348 / 494 | **356 / 494** | +8 tracts |

Auxiliary `has_public_charger` classification (nested CV, `outputs/tables/classification_comparison.csv`): **Random Forest** achieves `74.51%` accuracy and `0.8260` ROC-AUC across all 14 features.

<details>
<summary>View Before/After Impact & Clustering Map</summary>

![Before and After Impact](outputs/figures/before_after.png)
![Cluster Map](outputs/figures/map_clusters.png)

</details>

## Contributors & My Contributions

Developed collaboratively for COM4569 Data Mining at Ankara University:

| Contributor | Role |
|---|---|
| **Burak Dinarlı** | Data collection and multi-source dataset integration (WA DOL, ACS, NREL/AFDC, OSM) |
| **Enes Demirçin** | Data preprocessing, feature engineering, and feature selection |
| **Bilal Emre Durmuş** | Unsupervised clustering, supervised classification, and evaluation |
| **İsmail Talha Ilıca** | Candidate siting, geospatial visualization, and report editing |

## Setup & Running

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
python -m uv sync
cp .env.example .env   # add CENSUS_API_KEY (required) and optional NREL_API_KEY
```

- `CENSUS_API_KEY` (required for ACS): free signup at https://api.census.gov/data/key_signup.html
- `NREL_API_KEY` (optional; falls back to rate-limited `DEMO_KEY`): https://developer.nlr.gov/signup/
- OSM POIs are read locally from Geofabrik's Washington `.osm.pbf` (~370 MB) via GDAL's OSM driver.

```bash
python -m uv run python scripts/run_pipeline.py --stage all
```

Available stages: `acquire | features | prep | fs | cluster | classify | site | evaluate | figures | orange | report | all`.

## Repository Layout

| Path | Contents |
|---|---|
| `src/evcs/` | Modular pipeline (`acquire`, `features`, `preprocessing`, `feature_selection`, `clustering`, `classification`, `siting`, `evaluate`, `viz`, `orange_export`, `report`) |
| `scripts/run_pipeline.py` | CLI pipeline orchestrator |
| `config.yaml` | CRS, thresholds, clustering parameters, data source URLs, ACS variables |
| `data/processed/` | Processed tract features, cluster labels, and proposed GeoJSON sites |
| `outputs/figures`, `outputs/tables` | 300 DPI geospatial figures and metric CSV tables |
| `orange/` | `.tab` exports for Orange 3 interactive workflow demo |
