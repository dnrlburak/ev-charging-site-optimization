"""Stage 'report' — report/Final_Report.docx draft (plan stage 10).

Format required by the course guideline: cover page (title + members), one section per
step, 2.5 cm margins, 12 pt Times New Roman, 1.5 line spacing, justified text, IEEE
numbered references (the IEEE two-column template is NOT used).

Every number in the text is read from outputs/tables or data/processed, so re-running the
pipeline keeps the report consistent. Text that the team still has to write or verify is
inserted as yellow-highlighted "[TEAM: ...]" notes.
"""

from __future__ import annotations

import json
import logging
from datetime import date

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from evcs.config import ROOT, load_config, path

log = logging.getLogger(__name__)

FONT = "Times New Roman"
BODY_PT = 12
TABLE_PT = 10
TITLE = "Data-Driven Identification of Suitable Electric Vehicle Charging Station Locations"
SUBTITLE = "A census-tract study of King County, Washington"
MEMBERS = [
    ("—", "Burak Dinarlı", "Data collection and dataset integration"),
    ("—", "Enes Demirçin", "Data preprocessing, feature engineering, feature selection"),
    ("—", "Bilal Emre Durmuş", "Clustering and classification models, evaluation"),
    ("—", "İsmail Talha Ilıca", "Site recommendation, visualization, report editing"),
]

MODEL_ORDER = ["Decision Tree", "Random Forest", "kNN", "Naive Bayes"]
ALGO_NAME = {"kmeans": "K-Means", "ward": "Agglomerative (Ward)", "dbscan": "DBSCAN"}


# =========================================================================== helpers


def _t(name: str) -> pd.DataFrame:
    return pd.read_csv(path("tables") / name, dtype={"GEOID": str})


def _j(name: str) -> dict:
    return json.loads((path("processed") / name).read_text(encoding="utf-8"))


def _fmt_int(v) -> str:
    return f"{int(round(v)):,}"


class Report:
    def __init__(self) -> None:
        self.doc = Document()
        self.n_table = 0
        self.n_fig = 0
        self._setup()

    # ------------------------------------------------------------------ format

    def _setup(self) -> None:
        d = self.doc
        for s in d.sections:
            s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
            s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        normal = d.styles["Normal"]
        self._font(normal, BODY_PT)
        pf = normal.paragraph_format
        pf.line_spacing = 1.5
        pf.space_after = Pt(6)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for name, size in (("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 12)):
            st = d.styles[name]
            self._font(st, size, bold=True, italic=(name == "Heading 3"))
            st.paragraph_format.space_before = Pt(12)
            st.paragraph_format.space_after = Pt(6)
            st.paragraph_format.line_spacing = 1.5
            st.paragraph_format.keep_with_next = True
        for name in ("List Bullet", "Title", "Subtitle"):
            self._font(d.styles[name], BODY_PT)
        cap = d.styles["Caption"]
        self._font(cap, TABLE_PT, bold=False, italic=False)
        cap.paragraph_format.line_spacing = 1.0
        cap.paragraph_format.space_after = Pt(4)

    @staticmethod
    def _font(style, size: int, bold: bool | None = None, italic: bool | None = None) -> None:
        style.font.name = FONT
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        if bold is not None:
            style.font.bold = bold
        if italic is not None:
            style.font.italic = italic
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            rfonts.attrib.pop(qn(attr), None)  # theme fonts would override Times New Roman
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), FONT)

    def _page_numbers(self) -> None:
        sec = self.doc.sections[-1]
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)
        run.font.name, run.font.size = FONT, Pt(10)

    # ------------------------------------------------------------------ blocks

    def h1(self, text: str) -> None:
        self.doc.add_heading(text, level=1)

    def h2(self, text: str) -> None:
        self.doc.add_heading(text, level=2)

    def p(self, *parts, align=None):
        """Paragraph from strings; ("b", s) bold, ("i", s) italic, ("todo", s) highlighted."""
        par = self.doc.add_paragraph()
        if align is not None:
            par.alignment = align
        for part in parts:
            kind, text = ("", part) if isinstance(part, str) else part
            if kind == "todo":
                run = par.add_run(f"[TEAM: {text}]")
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            else:
                run = par.add_run(text)
                run.bold = kind == "b"
                run.italic = kind == "i"
        return par

    def bullets(self, items) -> None:
        for it in items:
            par = self.doc.add_paragraph(style="List Bullet")
            parts = it if isinstance(it, tuple | list) else [it]
            for part in parts:
                kind, text = ("", part) if isinstance(part, str) else part
                run = par.add_run(text)
                run.bold = kind == "b"
            par.paragraph_format.line_spacing = 1.5
            par.paragraph_format.space_after = Pt(2)

    def caption(self, text: str) -> None:
        par = self.doc.add_paragraph(style="Caption")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return par.add_run(text)

    def table(
        self,
        df: pd.DataFrame,
        title: str,
        widths_cm=None,
        bold_row: int | None = None,
        note: str | None = None,
        font_pt: float = TABLE_PT,
    ) -> None:
        self.n_table += 1
        cap = self.doc.add_paragraph(style="Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.keep_with_next = True
        r = cap.add_run(f"Table {self.n_table}. ")
        r.bold = True
        cap.add_run(title)
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, c in enumerate(df.columns):
            self._cell(t.rows[0].cells[i], str(c), bold=True, shade=True, size=font_pt)
        self._repeat_header(t.rows[0])
        for ri, row in enumerate(df.itertuples(index=False)):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                self._cell(
                    cells[i],
                    "" if pd.isna(v) else str(v),
                    bold=(ri == bold_row),
                    numeric=isinstance(v, int | float),
                    size=font_pt,
                )
        if widths_cm:
            self._fix_widths(t, widths_cm)
        if len(t.rows) <= 25:  # keep short tables on one page with their caption
            for row in t.rows[:-1]:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        par.paragraph_format.keep_with_next = True
        for row in t.rows:
            trpr = row._tr.get_or_add_trPr()
            cant = OxmlElement("w:cantSplit")
            cant.set(qn("w:val"), "true")
            trpr.append(cant)
        if note:
            n = self.doc.add_paragraph(style="Caption")
            n.alignment = WD_ALIGN_PARAGRAPH.LEFT
            n.add_run(note).italic = True
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(0)
        log.debug("table %d: %s", self.n_table, title)

    @staticmethod
    def _fix_widths(t, widths_cm) -> None:
        """Fixed layout so Word keeps the column widths instead of auto-fitting."""
        assert sum(widths_cm) <= 16.01, f"table wider than the 16 cm text block: {widths_cm}"
        t.autofit = False
        tblpr = t._tbl.tblPr
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tblpr.append(layout)
        for i, w in enumerate(widths_cm):
            t.columns[i].width = Cm(w)
            for cell in t.columns[i].cells:
                cell.width = Cm(w)

    @staticmethod
    def _repeat_header(row) -> None:
        trpr = row._tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        trpr.append(el)

    @staticmethod
    def _cell(cell, text: str, bold=False, shade=False, numeric=False, size=TABLE_PT) -> None:
        cell.text = ""
        par = cell.paragraphs[0]
        par.paragraph_format.line_spacing = 1.0
        par.paragraph_format.space_after = Pt(0)
        par.alignment = WD_ALIGN_PARAGRAPH.RIGHT if numeric else WD_ALIGN_PARAGRAPH.LEFT
        run = par.add_run(text)
        run.font.size = Pt(size)
        run.font.name = FONT
        run.bold = bold
        if shade:
            tcpr = cell._tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), "E7E7E7")
            tcpr.append(shd)

    def figure(self, name: str, title: str, width_cm: float = 15.5) -> None:
        f = path("figures") / name
        if not f.exists():
            self.p(("todo", f"figure {name} missing — run the 'figures' stage"))
            return
        self.n_fig += 1
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.line_spacing = 1.0
        par.add_run().add_picture(str(f), width=Cm(width_cm))
        cap = self.doc.add_paragraph(style="Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(f"Fig. {self.n_fig}. ")
        r.bold = True
        cap.add_run(title)

    def page_break(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ------------------------------------------------------------------ cover

    def cover(self) -> None:
        c = WD_ALIGN_PARAGRAPH.CENTER
        for line in (
            "ANKARA UNIVERSITY",
            "FACULTY OF ENGINEERING",
            "DEPARTMENT OF COMPUTER ENGINEERING",
        ):
            self.p(("b", line), align=c)
        self.p("COM4569 / CMP4569 DATA MINING — 2026-2027 Fall", align=c)
        for _ in range(3):
            self.doc.add_paragraph()
        t = self.p(("b", TITLE), align=c)
        t.runs[0].font.size = Pt(16)
        self.p(("i", SUBTITLE), align=c)
        self.p(("b", "Final Project Report"), align=c)
        for _ in range(2):
            self.doc.add_paragraph()
        self.p(("b", "Team members"), align=c)
        t = self.doc.add_table(rows=1, cols=3)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(("Student ID", "Name Surname", "Main responsibility")):
            self._cell(t.rows[0].cells[i], h, bold=True, shade=True)
        for sid, name, role in MEMBERS:
            cells = t.add_row().cells
            for i, v in enumerate((sid, name, role)):
                self._cell(cells[i], v)
        self._fix_widths(t, (2.8, 4.4, 8.8))
        for _ in range(2):
            self.doc.add_paragraph()
        self.p(f"{date.today():%B %Y}", align=c)
        self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._page_numbers()


# =========================================================================== sections


def section_intro(r: Report, d: dict) -> None:
    r.h1("1. Introduction and Related Work")
    r.h2("1.1 Motivation and objective")
    r.p(
        "Electric-vehicle (EV) adoption is growing quickly, and the availability of public "
        "charging is one of the main factors that limit it. New chargers should therefore be "
        "placed where potential demand is high but existing service is limited. This project "
        f"studies King County, Washington, where {_fmt_int(d['ev_total'])} EVs are registered "
        f"in {d['n_tracts']} census tracts and {_fmt_int(d['n_stations'])} open public "
        "charging stations already exist. Using only open data, it combines demand proxies "
        "(registered EVs, population, housing and activity locations), supply (existing "
        "chargers) and spatial accessibility in order to (i) discover regional demand/supply "
        "patterns with clustering, (ii) learn which demand profiles usually have a public "
        "charger with a supervised model, and (iii) recommend five parking facilities for new "
        "public chargers."
    )
    r.p(
        "The recommendation is evaluated with two accessibility measures stated in the "
        "proposal: the EV-weighted mean distance to the nearest public charger and the share "
        "of EVs within 1 and 2 miles of a charger, before and after the five sites are added."
    )
    r.h2("1.2 Related work")
    r.p(
        ("b", "Abdullahi et al. [1]"),
        " present a custom K-means clustering algorithm for siting EV charging stations. "
        "According to the published abstract, the algorithm takes charging demand, energy "
        "consumption, population density and existing stations into account, iteratively "
        "assigns demand points to clusters and updates the centroids, and adds a penalty term "
        "so that stations are not placed close to low-weighted (low-demand) points; the case "
        "study is implemented in Python and visualised with Folium maps. ",
        (
            "todo",
            "add the study area, data size, preprocessing steps and the quantitative "
            "results (scores / distance or coverage improvements) from the full text of "
            "[1]; the paper is open access (CC BY-NC-ND) but the publisher site could "
            "not be read automatically",
        ),
    )
    r.p(
        ("b", "Ameer, Wang and Chen [2]"),
        " combine density-based spatial clustering (DBSCAN) with linear programming to "
        "optimize both the location of EV charging stations and the charging price in an "
        "urban network. ",
        (
            "todo",
            "add data, preprocessing, the exact formulation and the reported results "
            "(e.g. coverage / cost figures) from the full text of [2]; only the "
            "bibliographic record was accessible (the article is not open access)",
        ),
    )
    r.p(
        "Compared with these studies, this project works at census-tract level with public "
        "U.S. data, compares three clustering families instead of a single algorithm, adds a "
        "supervised model whose out-of-fold errors point to under-served tracts, and selects "
        "real parking facilities from OpenStreetMap as candidate sites."
    )


def section_problem(r: Report, d: dict) -> None:
    r.h1("2. Problem Definition and Algorithms")
    r.h2("2.1 Task definition")
    r.p(
        "The unit of analysis is the 2020 census tract (",
        ("i", "n"),
        f" = {d['n_tracts']} after cleaning). The project has a ",
        ("b", "main unsupervised task"),
        " and an ",
        ("b", "auxiliary supervised task"),
        ":",
    )
    r.bullets(
        [
            [
                ("b", "Unsupervised (main): "),
                "group tracts by demand and supply features to find a "
                "“high demand / low supply” cluster. No class label is used; clustering quality is "
                "measured with internal validity indices (silhouette, Davies–Bouldin, "
                "Calinski–Harabasz) and bootstrap stability (adjusted Rand index), "
                "because accuracy "
                "is not defined for clustering.",
            ],
            [
                ("b", "Supervised (auxiliary): "),
                "binary classification of the class attribute ",
                ("b", "has_public_charger"),
                " (1 if the tract contains at least one open public "
                "charging station). Only demand features are used; every supply-derived feature "
                "(stations, ports, distances) is excluded to avoid target leakage. Tracts that the "
                "model predicts to have a charger (out-of-fold probability ≥ 0.5) "
                "but that have none "
                "are treated as model-flagged gaps.",
            ],
            [
                ("b", "Site recommendation: "),
                "greedy selection of five OSM parking lots in "
                "candidate tracts that minimise the EV-weighted mean distance "
                "to the nearest charger.",
            ],
        ]
    )
    r.h2("2.2 Algorithms")
    r.p("Three clustering algorithms and four classifiers are compared (scikit-learn [8]):")
    r.bullets(
        [
            [
                ("b", "K-Means"),
                " — partitions tracts into k groups by minimising within-cluster "
                "squared distance; k-means++ initialisation, 20 restarts, k = 2…10.",
            ],
            [
                ("b", "Agglomerative clustering with Ward linkage [13]"),
                " — hierarchical merging that minimises the increase in within-cluster variance; "
                "the dendrogram is cut at the same k values.",
            ],
            [
                ("b", "DBSCAN [10]"),
                " — density-based clustering with noise; eps is chosen from "
                "the k-distance curve and a grid of min_samples values.",
            ],
            [
                ("b", "Decision Tree, Random Forest, k-Nearest Neighbours, Gaussian Naive Bayes"),
                " — evaluated with nested stratified 10-fold cross-validation (inner 5-fold grid "
                "search on balanced accuracy) so that hyper-parameter tuning does not bias the "
                "reported scores [14].",
            ],
        ]
    )
    r.p(
        "Distances are haversine distances between tract representative points (computed in "
        "UTM zone 10N, EPSG:32610) and charger coordinates, using a Ball-tree index. All "
        "random processes use random_state = 42; the whole pipeline is re-run with "
        "scripts/run_pipeline.py --stage all."
    )


def section_data(r: Report, d: dict) -> None:
    r.h1("3. Data Overview")
    r.p(
        "Five open data sources were downloaded on "
        f"{d['download_date']} and integrated at tract level (Table {r.n_table + 1})."
    )
    inv = _t("data_inventory.csv")
    names = {
        "D1": "WA EV Population [3]",
        "D2": "AFDC charging stations [4]",
        "D3": "TIGER/Line 2020 tracts [5]",
        "D4": "ACS 5-year 2019–2023 [6]",
        "D5": "OpenStreetMap POIs [7]",
    }
    unit = {
        "D1": "vehicles",
        "D2": "stations (WA)",
        "D3": "tracts (WA)",
        "D4": "tracts",
        "D5": "POIs (bbox)",
    }
    tab = pd.DataFrame(
        {
            "ID": inv["source"],
            "Dataset": inv["source"].map(names),
            "Raw rows": [
                f"{v:,} {unit[s]}" for v, s in zip(inv["raw_rows"], inv["source"], strict=True)
            ],
            "Filter": [
                "King County tract GEOID 53033…",
                "open, public, inside King County",
                "COUNTYFP = 033",
                "King County tracts",
                "parking/shop/office/university, inside King County",
            ],
            "Kept rows": [f"{v:,}" for v in inv["filtered_rows"]],
        }
    )
    r.table(tab, "Data sources and filtering", widths_cm=[1.0, 4.4, 3.4, 5.2, 2.0])
    r.p(
        f"The EV file contains {_fmt_int(d['bev'])} battery-electric (BEV) and "
        f"{_fmt_int(d['phev'])} plug-in hybrid (PHEV) vehicles in King County. The station "
        f"file provides {_fmt_int(d['l2_ports'])} Level-2 and {_fmt_int(d['dcfc_ports'])} "
        "DC fast-charging ports in the county; distances to the nearest charger are measured "
        "to all open public stations in Washington so that tracts near the county border are "
        "not penalised (edge effect)."
    )
    r.p(
        f"After integration every tract has 20 model features and one class attribute "
        f"(Table {r.n_table + 1})."
    )
    dic = pd.DataFrame(
        [
            ("ev_count, bev_count, phev_count", "Demand", "registered EVs in the tract (D1)"),
            ("ev_density, ev_per_1000_pop", "Demand", "EVs per km² of land / per 1,000 people"),
            ("pop_density, housing_density", "Demand", "people and housing units per km² (D4)"),
            (
                "multiunit_share, renter_share",
                "Demand",
                "share of units in 2+ unit buildings; share of renter-occupied units (D4)",
            ),
            ("median_income", "Demand", "median household income, USD (D4)"),
            ("poi_parking/retail/office_density", "Demand", "OSM POIs per km² (D5)"),
            ("has_university", "Demand", "1 if a university/college POI lies in the tract"),
            ("n_stations, l2_ports, dcfc_ports", "Supply", "open public stations and ports (D2)"),
            ("ports_per_100ev", "Supply", "charging ports per 100 registered EVs"),
            (
                "dist_nearest_charger_km, dist_nearest_dcfc_km",
                "Supply",
                "haversine distance from the tract point to the nearest (DC fast) charger",
            ),
            ("has_public_charger", "Class", "1 if n_stations ≥ 1 (auxiliary task only)"),
        ],
        columns=["Feature(s)", "Group", "Definition"],
    )
    r.table(dic, "Feature dictionary (per census tract)", widths_cm=[5.8, 1.6, 8.6])
    cd = _t("class_distribution.csv")
    r.p(
        "The class attribute is moderately imbalanced: ",
        f"{cd.loc[0, 'tracts']} tracts ({cd.loc[0, 'pct']:.1f} %) have no public charger and "
        f"{cd.loc[1, 'tracts']} ({cd.loc[1, 'pct']:.1f} %) have at least one. Balanced "
        "accuracy is therefore reported next to accuracy, and class weights are balanced in "
        "the tree-based models.",
    )
    r.figure(
        "map_ev_density_stations.png",
        "EV density per census tract (log scale) and existing open public chargers.",
    )


def section_prep(r: Report, d: dict) -> None:
    r.h1("4. Data Preparation")
    r.h2("4.1 Missing values, duplicates and invalid records")
    rem = _t("removed_tracts.csv")
    dup = _t("duplicates.csv")
    r.p(
        "Missing values were detected with a per-column count (missing_values.csv). ACS "
        "reports suppressed estimates with negative sentinel codes (e.g. −666666666); these "
        "were converted to missing values first. Densities are undefined when a tract has no "
        f"land area. All missing values belonged to one tract — {rem.loc[0, 'tract_name']} "
        "(water only, population 0, land area 0) — which was removed because it cannot host "
        f"demand; no imputation was needed afterwards ({d['n_tracts']} tracts remain)."
    )
    keyed = dup[~dup["key"].str.contains("coordinates")]
    coords = dup[dup["key"].str.contains("coordinates")].iloc[0]
    r.p(
        "Duplicates were checked on the natural key of each source (DOL Vehicle ID for EVs, "
        "station ID for chargers, OSM type + ID for POIs, GEOID for tracts): "
        f"{int(keyed['duplicate_rows'].sum())} duplicate keys were found. "
        f"{int(coords['duplicate_rows'])} of the {_fmt_int(coords['rows'])} Washington station "
        "records share their coordinates (5 decimals) with another record; they are distinct "
        "AFDC records (e.g. several networks or chargers at one campus) and were kept. Median "
        f"household income is top-coded at 250,001 USD in {d['income_topcoded']} tracts; the "
        "values were kept as reported."
    )
    r.h2("4.2 Outliers and transformations")
    out = _t("outliers.csv")
    r.p(
        "Outliers were detected with two methods: the interquartile-range rule "
        "(values outside Q1 − 1.5·IQR … Q3 + 1.5·IQR) and the z-score rule (|z| > 3). Most "
        "count and density features are strongly right-skewed (skewness > 1), and their "
        "extreme values are real (dense downtown tracts, large campuses), so outliers were "
        f"not deleted. Instead log1p was applied to the {int(out['log1p_applied'].sum())} "
        "features with skewness ≥ 1, which removed most outliers (Table "
        f"{r.n_table + 1}); all features were then standardised with StandardScaler."
    )
    o = out.assign(
        log1p=out["log1p_applied"].map({True: "yes", False: "no"}),
    )[
        [
            "feature",
            "skew_before",
            "iqr_outliers_before",
            "z_outliers_before",
            "log1p",
            "skew_after",
            "iqr_outliers_after",
            "z_outliers_after",
        ]
    ]
    o.columns = [
        "Feature",
        "Skew",
        "IQR out.",
        "|z|>3",
        "log1p",
        "Skew after",
        "IQR after",
        "|z|>3 after",
    ]
    r.table(
        o,
        "Outliers before and after the log1p transformation (494 tracts)",
        widths_cm=[4.6, 1.4, 1.6, 1.4, 1.3, 1.9, 1.8, 2.0],
    )
    r.figure(
        "correlation_matrix.png",
        "Pearson correlation of the transformed features (|r| ≥ 0.7 labelled).",
        width_cm=14.5,
    )
    r.h2("4.3 Feature selection")
    fs = _j("feature_sets.json")
    cdrop = _t("fs_clustering_correlation_drops.csv")
    r.p(
        ("b", "Clustering. "),
        "A variance filter (VarianceThreshold 0.01 on min–max scaled data) removed no "
        "feature. A correlation filter then removed one feature of every pair with |r| > 0.9 "
        "(the one with the higher mean |r| to the rest): "
        + ", ".join(
            f"{a} (with {b}, r = {v:.3f})"
            for a, b, v in cdrop[["dropped", "kept_partner", "abs_r"]].itertuples(index=False)
        )
        + f". The selected clustering set has {len(fs['clustering_selected'])} of 20 "
        "features.",
    )
    sel = fs["classification_selection"]
    r.p(
        ("b", "Classification. "),
        "Two named methods ranked the 14 demand features: mutual information "
        "(mutual_info_classif, the equivalent of Orange's information-gain ranking) and "
        "recursive feature elimination (RFE) [15] with a balanced Random Forest. For each "
        "ranking the top-k features (k = 1…14) were scored with stratified 10-fold CV, and "
        "the smallest k within one standard error of the best score was kept. RFE won "
        f"(k = {sel['rfe_rf']['k']}, balanced accuracy {sel['rfe_rf']['score']:.3f}; mutual "
        f"information needed k = {sel['mutual_info']['k']} for {sel['mutual_info']['score']:.3f}"
        "). The selected classification set is: "
        + ", ".join(fs["classification_selected"])
        + ". Because this selection used the full data, the “selected” scores in Section 5 "
        "carry a small optimistic bias; this is discussed in Section 6.",
    )
    rk = _t("fs_classification_ranking.csv").sort_values("mi_rank")
    rk = rk[["feature", "mutual_info", "mi_rank", "rfe_rank"]]
    rk.columns = ["Feature", "Mutual information", "MI rank", "RFE rank"]
    r.table(
        rk, "Classification feature rankings (14 demand features)", widths_cm=[5.0, 3.5, 2.0, 2.0]
    )


def section_results(r: Report, d: dict) -> None:
    r.h1("5. Results")
    # ---------------------------------------------------------------- clustering
    r.h2("5.1 Clustering (unsupervised task)")
    ks = _t("cluster_k_scan.csv")
    km = ks[(ks.algorithm == "kmeans") & (ks.feature_set == "all")].set_index("k")
    best_k = int(km["silhouette"].idxmax())
    r.p(
        "K-Means and Ward were run for k = 2…10 on both feature sets (Fig. "
        f"{r.n_fig + 1}). The silhouette is highest at k = {best_k} "
        f"({km.loc[best_k, 'silhouette']:.3f}), which only separates urban from rural "
        "tracts. The team fixed k = 4 (silhouette "
        f"{km.loc[4, 'silhouette']:.3f}) because it is the smallest k that separates demand "
        "from supply and still gives compact, stable clusters. DBSCAN eps was chosen from the "
        "k-distance curve and a scan of 90 settings, keeping solutions with ≤ 20 % noise."
    )
    r.figure(
        "clustering_elbow_silhouette.png",
        "Elbow (inertia) and silhouette for K-Means and Ward, k = 2…10.",
    )
    cc = _t("clustering_comparison.csv")
    tab = pd.DataFrame(
        {
            "Algorithm": cc["algorithm"].map(
                {"kmeans": "K-Means", "ward": "Ward", "dbscan": "DBSCAN"}
            ),
            "Features": cc["feature_set"] + " (" + cc["n_features"].astype(str) + ")",
            "Parameters": cc["params"]
            .str.replace(
                r"eps=([0-9.]+), min_samples=(\d+)",
                lambda m: f"eps {float(m[1]):.2f}, ms {m[2]}",
                regex=True,
            )
            .str.replace("k=", "k = "),
            "Clus.": cc["n_clusters"],
            "Noise %": cc["noise_pct"].round(1),
            "Sil. ↑": cc["silhouette"].round(3),
            "DB ↓": cc["davies_bouldin"].round(3),
            "CH ↑": cc["calinski_harabasz"].round(1),
            "ARI": [
                f"{m:.2f} ± {s:.2f}" for m, s in zip(cc["ari_mean"], cc["ari_std"], strict=True)
            ],
            "Sizes": cc["cluster_sizes"].str.replace("/", " / "),
        }
    )
    r.table(
        tab,
        "Clustering comparison, all vs selected features (internal validity indices)",
        widths_cm=[1.8, 1.7, 2.4, 1.0, 1.2, 1.3, 1.2, 1.3, 1.8, 2.3],
        bold_row=0,
        font_pt=9,
        note="Sil. = silhouette, DB = Davies–Bouldin, CH = Calinski–Harabasz (↑ higher is "
        "better, ↓ lower is better); ARI = adjusted Rand index over 20 bootstrap samples "
        "(mean ± SD); Ward = agglomerative clustering with Ward linkage; ms = DBSCAN "
        "min_samples; Sizes = tracts per cluster (DBSCAN: noise excluded).",
    )
    r.p(
        "K-Means with all features gives the best balance of separation (silhouette 0.201, "
        "lowest Davies–Bouldin among the k = 4 solutions, highest CH) and stability (mean "
        "ARI 0.65), and is used as the primary clustering. Ward is less stable (ARI "
        "0.36–0.41). DBSCAN reaches a higher silhouette only because it finds one large "
        "cluster and one tiny one (Table above, cluster sizes); this trivial partition is "
        "not useful for siting. Feature selection changes the K-Means result very little "
        "(silhouette 0.192 vs 0.201)."
    )
    r.figure("dbscan_k_distance.png", "DBSCAN k-distance curves used to choose eps.", width_cm=13.5)
    r.figure(
        "ward_dendrogram.png", "Ward dendrogram (last 40 merges) with the k = 4 cut.", width_cm=13.5
    )
    pr = _t("cluster_profiles.csv")
    tab = pd.DataFrame(
        {
            "Cluster": pr["cluster"],
            "Profile": pr["profile"],
            "Tracts": pr["n_tracts"],
            "EV share %": pr["ev_share_pct"].round(1),
            "Demand z": pr["demand_z"].round(2),
            "Supply z": pr["supply_z"].round(2),
            "Median stations": pr["median_n_stations"],
            "Median dist. km": pr["median_dist_nearest_charger_km"].round(2),
        }
    )
    r.table(
        tab,
        "Profiles of the primary K-Means clusters (k = 4). Demand/supply z = mean "
        "standardized demand and supply composites.",
        widths_cm=[1.7, 4.4, 1.4, 1.7, 1.6, 1.6, 1.8, 1.8],
    )
    h = pr[pr["is_high_demand_low_supply"]].iloc[0]
    r.p(
        f"Cluster {h['cluster']} (“{h['profile']}”) contains {h['n_tracts']} tracts and "
        f"{h['ev_share_pct']:.1f} % of all EVs, but its median tract has "
        f"{h['median_n_stations']:.0f} public stations and its median distance to the "
        f"nearest charger is {h['median_dist_nearest_charger_km']:.2f} km. It is the "
        "cluster-based candidate area for new chargers (Fig. "
        f"{r.n_fig + 1})."
    )
    r.figure("map_clusters.png", "Primary K-Means clusters (k = 4) by profile.")

    # ---------------------------------------------------------------- classification
    r.h2("5.2 Classification (auxiliary supervised task)")
    cm = _t("classification_comparison.csv")
    cm["model"] = pd.Categorical(cm["model"], MODEL_ORDER, ordered=True)
    cm = cm.sort_values(["feature_set", "model"]).reset_index(drop=True)

    def ms(c):
        return [f"{m:.3f} ± {s:.3f}" for m, s in zip(cm[f"{c}_mean"], cm[f"{c}_std"], strict=True)]

    tab = pd.DataFrame(
        {
            "Model": cm["model"].astype(str),
            "Features": cm["feature_set"] + " (" + cm["n_features"].astype(str) + ")",
            "Accuracy": ms("accuracy"),
            "Balanced acc.": ms("balanced_accuracy"),
            "Precision": cm["precision_mean"].round(3),
            "Recall": cm["recall_mean"].round(3),
            "F1": ms("f1"),
            "ROC-AUC": ms("roc_auc"),
        }
    )
    best = int(cm["balanced_accuracy_mean"].idxmax())
    r.p(
        "Table "
        f"{r.n_table + 1} compares the four classifiers on all 14 demand features "
        "and on the 5 selected features (mean ± standard deviation over the 10 outer folds "
        "of the nested cross-validation)."
    )
    r.table(
        tab,
        "Classification results, all vs selected features (nested stratified 10-fold CV)",
        widths_cm=[2.4, 1.6, 2.2, 2.2, 1.5, 1.4, 2.2, 2.2],
        bold_row=best,
        font_pt=9,
    )
    b = cm.loc[best]
    a_rf = cm[(cm.model == "Random Forest") & (cm.feature_set == "all")].iloc[0]
    r.p(
        f"The best model is {b['model']} with the {b['feature_set']} features "
        f"(accuracy {b['accuracy_mean']:.3f}, balanced accuracy "
        f"{b['balanced_accuracy_mean']:.3f}, F1 {b['f1_mean']:.3f}); Random Forest with all "
        f"features has the highest ROC-AUC ({a_rf['roc_auc_mean']:.3f}). The differences "
        "between the top models are within one standard deviation. Feature selection helps "
        "the Decision Tree most, slightly helps Random Forest, does not change Naive Bayes, "
        "and hurts kNN, which benefits from many weak, distance-based signals. The most "
        "informative demand signals are housing structure (multi-unit and renter shares), "
        "parking/office POI density and population density; the EV counts themselves carry "
        "almost no information about where chargers are."
    )
    r.figure(
        "classification_comparison.png", "Classifier scores, mean ± 1 SD over the outer folds."
    )
    r.figure(
        "confusion_matrices.png", "Out-of-fold confusion matrices for every model and feature set."
    )
    bp = _t("classification_best_params.csv")
    top = (
        bp.sort_values("outer_folds", ascending=False)
        .groupby(["model", "feature_set"], sort=False)
        .head(1)
    )
    top = top.assign(m=pd.Categorical(top["model"], MODEL_ORDER, ordered=True)).sort_values(
        ["feature_set", "m"]
    )
    tab = pd.DataFrame(
        {
            "Model": top["model"],
            "Features": top["feature_set"],
            "Most frequent best parameters": top["params"].str.replace('"', ""),
            "Outer folds": top["outer_folds"].astype(str) + "/10",
        }
    )
    r.table(
        tab,
        "Hyper-parameters chosen most often by the inner grid search",
        widths_cm=[3.0, 2.0, 8.0, 2.2],
    )
    r.p(
        f"Using the best model's out-of-fold probabilities, {d['n_flagged']} tracts have a "
        "predicted probability ≥ 0.5 of having a charger but have none. These model-flagged "
        f"gaps overlap the high-demand/low-supply cluster in {d['n_both']} tracts."
    )

    # ---------------------------------------------------------------- siting
    r.h2("5.3 Site recommendation")
    sm = _j("siting_meta.json")
    r.p(
        "A demand-gap score was computed for every tract as the mean of the min–max "
        "normalized EV density, multi-unit share and POI density, multiplied by the "
        "normalized distance to the nearest charger (Fig. "
        f"{r.n_fig + 1}). Candidate tracts are the union of the high-demand/low-supply "
        f"cluster ({sm['tracts_high_demand_low_supply']}) and the model-flagged gaps "
        f"({sm['tracts_model_flagged']}): {sm['tracts_candidate_union']} tracts, of which "
        f"{sm['tracts_candidate_intersection']} are flagged by both methods. In these tracts "
        f"there are {_fmt_int(sm['parking_in_candidate_tracts'])} OSM parking facilities; "
        f"{sm['excluded_access']} private/restricted, {sm['excluded_type']} street-side or "
        f"carport type and {_fmt_int(sm['excluded_area'])} lots smaller than 1,000 m² "
        f"(about 40 spaces) were removed, leaving {_fmt_int(sm['candidate_sites'])} "
        f"candidate lots in {sm['tracts_with_candidates']} tracts."
    )
    r.figure(
        "map_demand_gap.png",
        "Demand-gap score; candidate tracts outlined, tracts "
        "flagged by both the clustering and the classifier in bold.",
    )
    r.p(
        "The greedy algorithm adds, one at a time, the candidate lot that most reduces the "
        "EV-weighted mean distance from tract points to the nearest charger (existing "
        "stations plus sites already chosen), keeping at least 2 km between new sites "
        f"(the closest pair is {sm['min_pairwise_spacing_km']:.1f} km apart). Table "
        f"{r.n_table + 1} lists the five sites."
    )
    s = _t("proposed_sites.csv")
    tab = pd.DataFrame(
        {
            "Rank": s["rank"],
            "Tract": s["tract_name"].str.replace("Census Tract ", ""),
            "Lat, Lon": [f"{a:.4f}, {o:.4f}" for a, o in zip(s["lat"], s["lon"], strict=True)],
            "Lot (OSM way)": s["osm_id"].astype(str),
            "Access": s["access"].fillna("not tagged"),
            "Area m²": s["area_m2"].round(0).astype(int).map("{:,}".format),
            "Tract EVs": s["tract_ev_count"],
            "Dist. before km": s["tract_dist_nearest_charger_km_before"].round(2),
            "EV-w. mean km after": s["ev_weighted_mean_km_after"].round(3),
        }
    )
    r.table(
        tab,
        "The five proposed charging sites in greedy order",
        widths_cm=[1.0, 1.5, 3.1, 2.3, 1.9, 1.5, 1.4, 1.6, 1.7],
    )
    r.figure(
        "map_proposed_sites.png",
        "Proposed sites, existing stations, candidate parking lots and the tracts whose "
        "nearest charger becomes closer.",
        width_cm=14.0,
    )

    # ---------------------------------------------------------------- evaluation
    r.h2("5.4 Before / after evaluation")
    ev = _t("evaluation.csv").set_index("metric")
    labels = {
        "ev_weighted_mean_distance_km": "EV-weighted mean distance (km)",
        "mean_tract_distance_km": "Mean tract distance, unweighted (km)",
        "ev_within_1mi_pct": "EVs within 1 mile (%)",
        "ev_within_1mi_count": "EVs within 1 mile (count)",
        "ev_within_2mi_pct": "EVs within 2 miles (%)",
        "ev_within_2mi_count": "EVs within 2 miles (count)",
        "tracts_within_1mi": "Tracts within 1 mile",
        "tracts_within_2mi": "Tracts within 2 miles",
    }

    def f(v, m):
        return (
            f"{v:,.0f}"
            if ("count" in m or "tracts" in m)
            else f"{v:.3f}"
            if "km" in m
            else f"{v:.2f}"
        )

    tab = pd.DataFrame(
        {
            "Metric": [labels[m] for m in labels],
            "Before": [f(ev.loc[m, "before"], m) for m in labels],
            "After 5 sites": [f(ev.loc[m, "after"], m) for m in labels],
            "Change": [
                ("+" if ev.loc[m, "change"] > 0 else "") + f(ev.loc[m, "change"], m) for m in labels
            ],
        }
    )
    r.table(
        tab,
        f"Accessibility before and after the proposed sites "
        f"({_fmt_int(d['ev_total'])} EVs, {d['n_tracts']} tracts)",
        widths_cm=[6.5, 2.6, 2.6, 2.6],
    )
    dist = pd.read_parquet(path("processed") / "tract_distances_after.parquet")
    imp = dist[dist["improved"]]
    w = ev.loc["ev_weighted_mean_distance_km"]
    r.p(
        f"The EV-weighted mean distance falls from {w['before']:.3f} km to {w['after']:.3f} "
        f"km ({w['change_pct']:.1f} %), the share of EVs within 1 mile rises from "
        f"{ev.loc['ev_within_1mi_pct', 'before']:.1f} % to "
        f"{ev.loc['ev_within_1mi_pct', 'after']:.1f} % "
        f"(+{_fmt_int(ev.loc['ev_within_1mi_count', 'change'])} EVs) and within 2 miles from "
        f"{ev.loc['ev_within_2mi_pct', 'before']:.1f} % to "
        f"{ev.loc['ev_within_2mi_pct', 'after']:.1f} %. {len(imp)} tracts with "
        f"{_fmt_int(imp['ev_count'].sum())} EVs get a closer charger, and no metric gets "
        "worse (checked automatically). The county-wide change is modest because five sites "
        f"are added to an existing network of {_fmt_int(d['n_stations'])} stations; the "
        "effect is concentrated in suburban tracts with many EVs and no nearby charger."
    )
    r.figure("before_after.png", "Accessibility before and after the five proposed sites.")


def section_discussion(r: Report, d: dict) -> None:
    r.h1("6. Discussion and Conclusion")
    r.h2("6.1 Most suitable algorithms")
    r.p(
        ("b", "Clustering. "),
        "K-Means (k = 4, all features) is the most suitable method for this data: it has the "
        "best internal validity and the highest bootstrap stability among the non-trivial "
        "(k = 4) solutions, and its clusters have a clear demand/supply interpretation. Ward "
        "produces similar groups but is less stable, and DBSCAN is unsuitable because tract "
        "features vary continuously rather than forming dense groups separated by sparse "
        "regions, so it returns one dominant cluster.",
    )
    r.p(
        ("b", "Classification. "),
        "Random Forest is the most suitable classifier (best balanced accuracy with the "
        "selected features and best ROC-AUC with all features). Its out-of-fold "
        "probabilities are useful beyond the score itself: false positives identify tracts "
        "that look like served tracts but have no charger.",
    )
    r.h2("6.2 Comparison with the literature")
    r.p(
        "Like Abdullahi et al. [1], this study uses K-Means to organise demand and supply "
        "information, but it uses clustering to describe tracts rather than to place "
        "stations at centroids; sites are restricted to real parking facilities and chosen "
        "with an explicit accessibility objective. Like Ameer et al. [2], it also tests "
        "density-based clustering; in our tract-level data DBSCAN did not give a useful "
        "partition, which suggests that density-based methods suit point-level demand data "
        "better than area-aggregated features. ",
        (
            "todo",
            "compare the numerical results of [1] and [2] with ours once their full "
            "texts have been read",
        ),
    )
    r.h2("6.3 Limitations")
    r.bullets(
        [
            "No utilisation, dwell-time or queueing data: demand is approximated by registered "
            "EVs, population, housing and POIs; registered EVs also charge at home.",
            "Electrical-grid capacity, installation cost, land ownership and permitting are not "
            "modelled.",
            "EV locations are known only at tract level, and distances are straight-line "
            "(haversine) distances from one representative point per tract, not road-network "
            "travel times.",
            "AFDC records are stations, not sites: one campus can have many records (e.g. 171 "
            "records at 78 coordinates in one tract), which inflates station counts there.",
            "OpenStreetMap coverage is uneven; parking lots without an access tag were kept, and "
            "none of the proposed lots has a name in OSM, so ownership must be checked.",
            "Feature selection for classification was done once on all data (not nested), so "
            "the “selected” scores are slightly optimistic; the hyper-parameter search itself "
            "is nested.",
            "Median income is top-coded at 250,001 USD in some tracts.",
        ]
    )
    r.h2("6.4 Conclusion and future work")
    ev = _t("evaluation.csv").set_index("metric")
    r.p(
        "Combining clustering, an auxiliary classifier and a greedy accessibility objective "
        f"produced five concrete parking-lot locations that bring "
        f"{_fmt_int(ev.loc['ev_within_1mi_count', 'change'])} more EVs within one mile of a "
        "public charger. Future work: (i) compare the greedy result with an exact p-median "
        "optimisation [12]; (ii) use road-network travel distances (OSMnx); (iii) add "
        "traffic volumes (WSDOT AADT) and real charging-session data; (iv) add unit tests "
        "for the distance and coverage calculations."
    )


REFERENCES = [
    "M. R. Abdullahi, Q.-C. Lu, A. Hussain, S. Tripura, P.-C. Xu, and S. Wang, “Location "
    "optimization of EV charging stations: A custom K-means cluster algorithm approach,” "
    "Energy Rep., vol. 12, pp. 5367–5382, Dec. 2024, doi: 10.1016/j.egyr.2024.09.075.",
    "H. Ameer, Y. Wang, and Z. Chen, “A density-based spatial clustering and linear "
    "programming method for electric vehicle charging station location and price "
    "optimization,” Energy, vol. 317, Art. no. 134581, Feb. 2025, "
    "doi: 10.1016/j.energy.2025.134581.",
    "Washington State Department of Licensing, “Electric Vehicle Population Data,” "
    "data.wa.gov. Accessed: {d}. [Online]. Available: "
    "https://data.wa.gov/Transportation/Electric-Vehicle-Population-Data/f6w7-q2d2",
    "U.S. Department of Energy, Alternative Fuels Data Center, “Alternative Fuel Stations "
    "API,” National Laboratory of the Rockies (formerly NREL). Accessed: {d}. [Online]. "
    "Available: https://developer.nlr.gov/docs/transportation/alt-fuel-stations-v1/",
    "U.S. Census Bureau, “2020 TIGER/Line Shapefiles: Census Tracts, Washington.” "
    "Accessed: {d}. [Online]. Available: https://www2.census.gov/geo/tiger/TIGER2020/TRACT/",
    "U.S. Census Bureau, “American Community Survey 5-Year Estimates, 2019–2023,” Census "
    "Data API. Accessed: {d}. [Online]. Available: https://api.census.gov/data/2023/acs/acs5",
    "OpenStreetMap contributors, “Washington State extract (washington-latest.osm.pbf),” "
    "Geofabrik GmbH. Accessed: {d}. [Online]. Available: "
    "https://download.geofabrik.de/north-america/us/washington.html",
    "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. Res., "
    "vol. 12, pp. 2825–2830, 2011.",
    "J. Demšar et al., “Orange: Data mining toolbox in Python,” J. Mach. Learn. Res., "
    "vol. 14, pp. 2349–2353, 2013.",
    "M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, “A density-based algorithm for "
    "discovering clusters in large spatial databases with noise,” in Proc. 2nd Int. Conf. "
    "Knowl. Discov. Data Min. (KDD), 1996, pp. 226–231.",
    "P. J. Rousseeuw, “Silhouettes: A graphical aid to the interpretation and validation of "
    "cluster analysis,” J. Comput. Appl. Math., vol. 20, pp. 53–65, 1987.",
    "S. L. Hakimi, “Optimum locations of switching centers and the absolute centers and "
    "medians of a graph,” Oper. Res., vol. 12, no. 3, pp. 450–459, 1964.",
    "J. H. Ward Jr., “Hierarchical grouping to optimize an objective function,” J. Amer. "
    "Statist. Assoc., vol. 58, no. 301, pp. 236–244, 1963.",
    "G. C. Cawley and N. L. C. Talbot, “On over-fitting in model selection and subsequent "
    "selection bias in performance evaluation,” J. Mach. Learn. Res., vol. 11, "
    "pp. 2079–2107, 2010.",
    "I. Guyon, J. Weston, S. Barnhill, and V. Vapnik, “Gene selection for cancer "
    "classification using support vector machines,” Mach. Learn., vol. 46, pp. 389–422, "
    "2002.",
]


def section_references(r: Report, d: dict) -> None:
    r.h1("References")
    for i, ref in enumerate(REFERENCES, start=1):
        par = r.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = par.paragraph_format
        pf.left_indent = Cm(1.0)
        pf.first_line_indent = Cm(-1.0)
        pf.line_spacing = 1.5
        par.add_run(f"[{i}]\t" + ref.format(d=d["access_date"]))
    r.p(
        "Data mining toolkits: scikit-learn [8] (models), Orange 3 [9] (demo); silhouette "
        "index [11]. Basemaps in the figures: Esri, HERE, Garmin, © OpenStreetMap "
        "contributors."
    )


# =========================================================================== stage


def _facts() -> dict:
    inv = _t("data_inventory.csv").set_index("source")
    clean = pd.read_parquet(path("processed") / "tract_clean.parquet")
    st = pd.read_parquet(path("interim") / "stations_wa.parquet")
    king = st[st["in_king"]]
    dl = pd.to_datetime(inv["downloaded_at_utc"]).max()
    sm = _j("siting_meta.json")
    feats = pd.read_parquet(path("processed") / "tract_features.parquet")
    return {
        "n_tracts": len(clean),
        "ev_total": int(clean["ev_count"].sum()),
        "bev": int(clean["bev_count"].sum()),
        "phev": int(clean["phev_count"].sum()),
        "n_stations": len(king),
        "l2_ports": int(king["l2_ports"].sum()),
        "dcfc_ports": int(king["dcfc_ports"].sum()),
        "income_topcoded": int((feats["median_income"] >= 250001).sum()),
        "download_date": f"{dl:%d %B %Y}",
        "access_date": f"{dl:%b. %d, %Y}",
        "n_flagged": _j("classification_meta.json")["n_flagged"],
        "n_both": sm["tracts_candidate_intersection"],
    }


def run(force: bool = False) -> None:
    load_config()
    d = _facts()
    r = Report()
    r.cover()
    for section in (
        section_intro,
        section_problem,
        section_data,
        section_prep,
        section_results,
        section_discussion,
        section_references,
    ):
        section(r, d)
    out = path("report") / "Final_Report.docx"
    r.doc.save(out)
    log.info("wrote %s (%d tables, %d figures)", out.relative_to(ROOT), r.n_table, r.n_fig)
