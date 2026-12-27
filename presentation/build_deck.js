// Build the 15-minute project presentation (16:9, 15 slides).
//
//   1. python -m uv run python presentation/make_visuals.py     (maps, background, deck_data.json)
//   2. NODE_PATH=<folder with pptxgenjs, react-icons, react, react-dom, sharp>/node_modules \
//      node presentation/build_deck.js [path/to/apply_theme.js]
//
// Writes presentation/EV_Charging_Presentation.pptx. Every number on a slide comes from
// presentation/assets/deck_data.json, which is read from the pipeline outputs.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");

const HERE = __dirname;
const ASSETS = path.join(HERE, "assets");
const OUT = process.env.DECK_OUT || path.join(HERE, "EV_Charging_Presentation.pptx");
const D = JSON.parse(fs.readFileSync(path.join(ASSETS, "deck_data.json"), "utf8"));

// Speaker notes: the paragraph(s) under "### Slide N" in Speech_Script.md, with the speaker's name.
const SCRIPT = fs.readFileSync(path.join(HERE, "Speech_Script.md"), "utf8");
const NOTES = {};
let speaker = "";
for (const part of SCRIPT.split(/^## /m).slice(1)) {
  speaker = part.split("\n")[0].split("·")[1]?.trim() || speaker;
  for (const sl of part.split(/^### Slide /m).slice(1)) {
    const n = parseInt(sl, 10);
    NOTES[n] = `${speaker}: ${sl.split("\n").slice(1).join("\n").replace(/\n---\s*$/, "").trim()}`;
  }
}
function note(slide, n) {
  if (!NOTES[n]) throw new Error(`Speech_Script.md has no text for slide ${n}`);
  slide.addNotes(NOTES[n]);
}

// ---------- theme ----------
const HEX = {
  ink: "14283C", // navy text
  muted: "5B6B7B",
  white: "FFFFFF",
  surface: "F5F7FA",
  accent: "00A884", // aqua: "charging"
  blue: "257DE0",
  orange: "F47230",
  yellow: "F2A600",
  gray: "A3A3A3",
  deep: "0F6E5A",
  grid: "E3E8ED",
  before: "B8C4CF",
};
const THEME = {
  name: "EV Siting",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.muted, lt2: HEX.surface,
    accent1: HEX.accent, accent2: HEX.blue, accent3: HEX.orange, accent4: HEX.yellow,
    accent5: HEX.gray, accent6: HEX.deep, hlink: HEX.blue, folHlink: HEX.muted,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Optimizing EV Charging Station Locations in King County";
pres.subject = "COM4569 Data Mining project presentation";
pres.author = "Burak Dinarli, Enes Demircin, Bilal Emre Durmus, Ismail Talha Ilica";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333;
const M = 0.6; // side margin
const BG = { path: path.join(ASSETS, "bg.png") };

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: BG,
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.05, w: 7.4, h: 1.9,
      fontSize: 44, bold: true, color: C.text1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: M, y: 4.05, w: 7.0, h: 0.6,
      fontSize: 20, color: C.text2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: BG,
  objects: [
    { placeholder: { options: { name: "tag", type: "body", x: M, y: 0.32, w: 8, h: 0.32,
      fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, valign: "middle", margin: 0 },
      text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.66, w: W - 2 * M, h: 0.8,
      fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: HEX.muted,
    align: "right" },
});

// ---------- helpers ----------
const iconCache = {};
async function icon(name, color = "#FFFFFF", size = 256) {
  const key = `${name}${color}`;
  if (iconCache[key]) return iconCache[key];
  const Comp = fa[name];
  if (!Comp) throw new Error(`unknown icon ${name}`);
  const svg = ReactDOMServer.renderToStaticMarkup(
    React.createElement(Comp, { color, size: String(size) }),
  );
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  iconCache[key] = "image/png;base64," + buf.toString("base64");
  return iconCache[key];
}

// The deck's one motif: a white icon in a filled circle.
async function iconCircle(slide, name, x, y, d, fill = HEX.accent) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: `icon-circle-${name}` });
  const pad = d * 0.27;
  slide.addImage({ data: await icon(name), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad,
    objectName: `icon-${name}` });
}

function shadow() {
  return { type: "outer", color: "1B3550", opacity: 0.12, blur: 8, offset: 2, angle: 90 };
}

function card(slide, x, y, w, h, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color: HEX.white }, line: { color: HEX.white, width: 0 }, shadow: shadow(),
    objectName: name });
}

function imageCard(slide, file, x, y, h, aspect, name) {
  const pad = 0.15;
  const w = (h - 2 * pad) * aspect + 2 * pad;
  card(slide, x, y, w, h, `${name}-card`);
  slide.addImage({ path: path.join(ASSETS, file), x: x + pad, y: y + pad, w: w - 2 * pad,
    h: h - 2 * pad, objectName: name, altText: name });
  return w;
}

function text(slide, t, opts) {
  slide.addText(t, { isTextBox: true, margin: 0, fontFace: "Calibri", color: HEX.ink, ...opts });
}

// Big number with a short label below.
function stat(slide, value, label, x, y, w, opts = {}) {
  text(slide, value, { x, y, w, h: opts.vh || 0.85, fontSize: opts.size || 44, bold: true,
    color: opts.color || HEX.accent, valign: "bottom", objectName: `stat-${label}` });
  text(slide, label, { x, y: y + (opts.vh || 0.85) + 0.05, w, h: opts.lh || 0.62,
    fontSize: opts.lsize || 16, color: HEX.muted, valign: "top" });
}

function content(section, tag, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(tag, { placeholder: "tag" });
  s.addText(title, { placeholder: "title" });
  return s;
}

const fmt = (n) => n.toLocaleString("en-US");
const CHART_TEXT = { fontFace: "+mn-lt", color: HEX.muted };

function baseChart(extra) {
  return {
    catAxisLabelFontFace: CHART_TEXT.fontFace, valAxisLabelFontFace: CHART_TEXT.fontFace,
    catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.muted, catAxisLabelFontSize: 13,
    valAxisLabelFontSize: 11, dataLabelFontFace: CHART_TEXT.fontFace, dataLabelFontSize: 12,
    dataLabelColor: HEX.ink, legendFontFace: CHART_TEXT.fontFace, legendFontSize: 13,
    legendColor: HEX.ink, titleFontFace: CHART_TEXT.fontFace, titleFontSize: 14,
    titleColor: HEX.muted, valGridLine: { color: HEX.grid, size: 0.75 },
    catGridLine: { style: "none" }, catAxisLineShow: true,
    catAxisLineColor: "C2CBD3", valAxisLineShow: false, ...extra,
  };
}

const P1 = "Part 1 · Problem & data";
const P2 = "Part 2 · Data preparation";
const P3 = "Part 3 · Models";
const P4 = "Part 4 · Sites & impact";

async function build() {
  // ---- 1. Title ----
  pres.addSection({ title: P1 });
  let s = pres.addSlide({ masterName: "TITLE", sectionTitle: P1 });
  await iconCircle(s, "FaChargingStation", M, 1.0, 0.85);
  s.addText("Where should King County add new EV chargers?", { placeholder: "title" });
  s.addText("Data mining for charging station siting", { placeholder: "subtitle" });
  text(s, [
    { text: "Burak Dinarlı  ·  Enes Demirçin  ·  Bilal Emre Durmuş  ·  İsmail Talha Ilıca",
      options: { breakLine: true } },
    { text: "COM4569 Data Mining  ·  December 2026", options: { color: HEX.muted } },
  ], { x: M, y: 5.35, w: 8.5, h: 0.8, fontSize: 16, paraSpaceAfter: 4, valign: "top" });
  note(s, 1);

  // ---- 2. Problem ----
  s = content(P1, P1.toUpperCase(), "Many EVs, but are chargers in the right places?");
  const mw = imageCard(s, "map_ev_density.png", M, 1.75, 4.95, 1496 / 941, "map-ev-density");
  const rx = M + mw + 0.5;
  const rw = W - M - rx;
  stat(s, fmt(D.ev_total), "electric cars in King County", rx, 2.0, rw);
  stat(s, fmt(D.n_stations), "public charging stations", rx, 3.65, rw, { color: HEX.orange });
  text(s, "Blue = EVs per km²   ·   Orange dots = stations", { x: rx, y: 5.5, w: rw, h: 0.7,
    fontSize: 13, color: HEX.muted, valign: "top" });
  note(s, 2);

  // ---- 3. Data ----
  s = content(P1, P1.toUpperCase(), "Five open data sources, one table");
  const srcs = [
    ["FaCarSide", fmt(D.ev_total), "electric cars", "WA vehicle registrations"],
    ["FaChargingStation", fmt(D.n_stations), "public stations", "AFDC (U.S. DOE)"],
    ["FaMapLocationDot", fmt(D.n_tracts), "census tracts", "Census TIGER maps"],
    ["FaPeopleGroup", `${(D.population / 1e6).toFixed(1)} M`, "residents", "Census ACS survey"],
    ["FaSquareParking", fmt(D.n_poi), "parking, shops, offices", "OpenStreetMap"],
  ];
  const cw = 2.2;
  const gap = (W - 2 * M - 5 * cw) / 4;
  for (let i = 0; i < srcs.length; i++) {
    const [ic, num, lab, src] = srcs[i];
    const x = M + i * (cw + gap);
    card(s, x, 1.95, cw, 3.35, `source-card-${i}`);
    await iconCircle(s, ic, x + (cw - 0.8) / 2, 2.25, 0.8, i === 1 ? HEX.orange : HEX.accent);
    text(s, num, { x: x + 0.1, y: 3.2, w: cw - 0.2, h: 0.6, fontSize: 30, bold: true,
      align: "center", valign: "middle" });
    text(s, lab, { x: x + 0.1, y: 3.85, w: cw - 0.2, h: 0.65, fontSize: 15, align: "center",
      valign: "top" });
    text(s, src, { x: x + 0.1, y: 4.6, w: cw - 0.2, h: 0.5, fontSize: 12, color: HEX.muted,
      align: "center", valign: "top" });
  }
  // the join: every source lands on the census tract
  await iconCircle(s, "FaTableCells", M, 6.0, 0.55, HEX.ink);
  text(s, `All joined on ${D.n_tracts} census tracts  →  ${D.n_clu_all} features per tract`, {
    x: M + 0.75, y: 6.0, w: 9, h: 0.55, fontSize: 18, bold: true, valign: "middle" });
  note(s, 3);

  // ---- 4. Pipeline ----
  pres.addSection({ title: P2 });
  s = content(P2, P2.toUpperCase(), "Our pipeline: from raw data to new sites");
  const steps = [
    ["FaDatabase", "Collect", "5 sources"],
    ["FaBroom", "Clean", "missing values, skew"],
    ["FaFilter", "Select", "best features"],
    ["FaLayerGroup", "Model", "cluster + classify"],
    ["FaLocationDot", "Recommend", "5 new sites"],
  ];
  const sd = 1.25;
  const sgap = (W - 2 * M - 5 * 2.0) / 4;
  for (let i = 0; i < steps.length; i++) {
    const [ic, head, sub] = steps[i];
    const x = M + i * (2.0 + sgap);
    await iconCircle(s, ic, x + (2.0 - sd) / 2, 2.55, sd, i === 4 ? HEX.ink : HEX.accent);
    text(s, head, { x, y: 4.0, w: 2.0, h: 0.5, fontSize: 22, bold: true, align: "center" });
    text(s, sub, { x, y: 4.5, w: 2.0, h: 0.5, fontSize: 15, color: HEX.muted, align: "center" });
    if (i < steps.length - 1) {
      s.addShape(pres.shapes.LINE, { x: x + (2.0 + sd) / 2 + 0.15, y: 2.55 + sd / 2,
        w: sgap + 2.0 - sd - 0.3, h: 0, line: { color: "C2CBD3", width: 2,
          endArrowType: "triangle" }, objectName: `arrow-${i}` });
    }
  }
  text(s, "Python (scikit-learn, GeoPandas)  +  Orange for the demo", { x: M, y: 5.85,
    w: W - 2 * M, h: 0.5, fontSize: 15, color: HEX.muted, align: "center" });
  note(s, 4);

  // ---- 5. Preprocessing ----
  s = content(P2, P2.toUpperCase(), "Cleaning: fix gaps, skew and scale");
  const prep = [
    ["FaFillDrip", "Missing values", "filled with the median"],
    ["FaWaveSquare", "Skewed features", "log transform"],
    ["FaScaleBalanced", "Different units", "z-score scaling"],
  ];
  for (let i = 0; i < prep.length; i++) {
    const [ic, head, sub] = prep[i];
    const y = 1.95 + i * 1.55;
    await iconCircle(s, ic, M, y, 0.9);
    text(s, head, { x: M + 1.15, y: y + 0.02, w: 3.6, h: 0.45, fontSize: 20, bold: true });
    text(s, sub, { x: M + 1.15, y: y + 0.47, w: 3.6, h: 0.4, fontSize: 16, color: HEX.muted });
  }
  card(s, 5.45, 1.75, W - M - 5.45, 5.0, "skew-chart-card");
  const sk = [...D.skew].reverse();
  s.addChart(pres.charts.BAR, [
    { name: "After log transform", labels: sk.map((r) => r.name), values: sk.map((r) => r.after) },
    { name: "Before", labels: sk.map((r) => r.name), values: sk.map((r) => r.before) },
  ], baseChart({
    x: 5.6, y: 1.85, w: W - M - 5.75, h: 4.8, barDir: "bar", chartColors: [HEX.accent, HEX.before],
    showTitle: true, title: "Skewness (0 = symmetric)", showLegend: true, legendPos: "t",
    catAxisLabelPos: "low", valAxisLabelFormatCode: "0", valAxisMajorUnit: 5,
    barGapWidthPct: 55, objectName: "skew-chart",
  }));
  note(s, 5);

  // ---- 6. Feature selection ----
  s = content(P2, P2.toUpperCase(), "Feature selection: keep what matters");
  card(s, M, 1.75, 7.3, 5.0, "mi-chart-card");
  const mi = D.mi; // ascending -> largest at the top of a bar chart
  s.addChart(pres.charts.BAR, [
    { name: "Kept", labels: mi.map((r) => r.name), values: mi.map((r) => (r.selected ? r.value : 0)) },
    { name: "Dropped", labels: mi.map((r) => r.name),
      values: mi.map((r) => (r.selected ? 0 : r.value)) },
  ], baseChart({
    x: M + 0.15, y: 1.85, w: 7.0, h: 4.8, barDir: "bar", barGrouping: "stacked",
    chartColors: [HEX.accent, HEX.before], showTitle: true,
    title: "How much each feature tells about 'has a charger'", showLegend: true,
    legendPos: "t", catAxisLabelFontSize: 12, valAxisHidden: true, valGridLine: { style: "none" },
    barGapWidthPct: 35, objectName: "mi-chart",
  }));
  const fx = M + 7.3 + 0.6;
  const fw = W - M - fx;
  stat(s, `${D.n_cls_all} → ${D.n_cls_sel}`, "features for classification", fx, 1.95, fw);
  stat(s, `${D.n_clu_all} → ${D.n_clu_sel}`, "features for clustering", fx, 3.55, fw,
    { color: HEX.blue });
  await iconCircle(s, "FaShieldHalved", fx, 5.45, 0.6, HEX.ink);
  text(s, "No charger data used to predict chargers", { x: fx + 0.8, y: 5.4, w: fw - 0.8, h: 0.7,
    fontSize: 15, color: HEX.ink, valign: "middle" });
  note(s, 6);

  // ---- 7. Methods ----
  pres.addSection({ title: P3 });
  s = content(P3, P3.toUpperCase(), "Three tasks, nine algorithms");
  const meth = [
    ["FaLayerGroup", "Clustering", "Group similar tracts",
      ["K-Means (k = 4)", "Ward hierarchical", "DBSCAN"], HEX.blue, "silhouette · stability"],
    ["FaSitemap", "Classification", "Has a charger: yes / no",
      ["Decision Tree", "Random Forest", "k-Nearest Neighbors", "Naive Bayes"], HEX.accent,
      "10-fold cross-validation"],
    ["FaLocationDot", "Siting", "Pick 5 parking lots",
      ["Demand-gap score", "Greedy selection", "Sites ≥ 2 km apart"], HEX.ink,
      "EV distance to a charger"],
  ];
  const mcw = (W - 2 * M - 2 * 0.5) / 3;
  for (let i = 0; i < meth.length; i++) {
    const [ic, head, sub, items, col, check] = meth[i];
    const x = M + i * (mcw + 0.5);
    card(s, x, 1.85, mcw, 4.85, `method-card-${i}`);
    await iconCircle(s, ic, x + 0.4, 2.2, 0.9, col);
    text(s, head, { x: x + 1.5, y: 2.2, w: mcw - 1.7, h: 0.5, fontSize: 22, bold: true });
    text(s, sub, { x: x + 1.5, y: 2.68, w: mcw - 1.7, h: 0.4, fontSize: 14, color: HEX.muted });
    text(s, items.map((t, k) => ({ text: t, options: { bullet: { indent: 18 },
      breakLine: k < items.length - 1 } })), { x: x + 0.45, y: 3.5, w: mcw - 0.8, h: 2.9,
      fontSize: 18, paraSpaceAfter: 12, valign: "top" });
    await iconCircle(s, "FaCheck", x + 0.45, 5.95, 0.42, HEX.gray);
    text(s, check, { x: x + 1.05, y: 5.95, w: mcw - 1.3, h: 0.42, fontSize: 14,
      color: HEX.muted, valign: "middle" });
  }
  note(s, 7);

  // ---- 8. Clusters ----
  s = content(P3, P3.toUpperCase(), "Four types of neighbourhoods");
  const cwid = imageCard(s, "map_clusters.png", M, 1.75, 5.0, 1585 / 1099, "map-clusters");
  const kx = M + cwid + 0.5;
  const kw = W - M - kx;
  stat(s, `${D.hdls_tracts} tracts`, "high demand, low supply", kx, 1.95, kw,
    { color: HEX.orange });
  stat(s, `${D.hdls_ev_share}%`, "of all EVs live there", kx, 3.5, kw, { color: HEX.orange });
  text(s, [
    { text: `K-Means, k = 4`, options: { bold: true, breakLine: true } },
    { text: `silhouette ${D.km_silhouette.toFixed(2)}  ·  stability ${D.km_ari.toFixed(2)}`,
      options: { color: HEX.muted } },
  ], { x: kx, y: 5.35, w: kw, h: 0.8, fontSize: 15, valign: "top", paraSpaceAfter: 2 });
  note(s, 8);

  // ---- 9. Classification ----
  s = content(P3, P3.toUpperCase(), `Random Forest predicts chargers best: ${Math.round(D.best_acc * 100)}%`);
  card(s, M, 1.75, 7.5, 5.0, "accuracy-chart-card");
  s.addChart(pres.charts.BAR, [
    { name: `All ${D.n_cls_all} features`, labels: D.models, values: D.acc_all },
    { name: `Selected ${D.n_cls_sel} features`, labels: D.models, values: D.acc_sel },
  ], baseChart({
    x: M + 0.15, y: 1.85, w: 7.2, h: 4.8, barDir: "col", chartColors: [HEX.before, HEX.accent],
    showTitle: true, title: "Accuracy, 10-fold cross-validation", showLegend: true,
    legendPos: "t", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25,
    valAxisLabelFormatCode: "0%", showValue: true, dataLabelFormatCode: "0%",
    dataLabelPosition: "outEnd", barGapWidthPct: 60, objectName: "accuracy-chart",
  }));
  const ax = M + 7.5 + 0.6;
  const aw = W - M - ax;
  stat(s, `${Math.round(D.best_acc * 100)}%`, "accuracy, Random Forest with 5 features", ax, 1.95,
    aw);
  stat(s, `${D.n_flagged}`, "tracts look ready but have no charger", ax, 3.6, aw,
    { color: HEX.orange });
  note(s, 9);

  // ---- 10. Demo ----
  s = content(P3, P3.toUpperCase(), "Live demo in Orange");
  const box = (t, x, y, w, h, fill, name, color = HEX.white) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill },
      line: { color: fill, width: 0 }, shadow: shadow(), objectName: name });
    text(s, t, { x, y, w, h, fontSize: 17, bold: true, color, align: "center", valign: "middle" });
  };
  const arrow = (x, y, w, h, name, flipV = false) => s.addShape(pres.shapes.LINE, { x, y, w, h,
    flipV, line: { color: "8A99A8", width: 2, endArrowType: "triangle" }, objectName: name });
  box("File\n5 selected features", 0.9, 2.35, 2.6, 1.1, HEX.white, "demo-file", HEX.ink);
  box("Preprocess\nstandardize", 0.9, 4.55, 2.6, 1.1, HEX.white, "demo-prep", HEX.ink);
  box("Test & Score\n10-fold CV", 5.35, 3.45, 2.6, 1.1, HEX.accent, "demo-test");
  box("Tree · Random Forest\nkNN · Naive Bayes", 5.0, 5.55, 3.3, 1.1, HEX.white, "demo-learners",
    HEX.ink);
  box("Confusion Matrix", 9.8, 3.45, 2.6, 1.1, HEX.ink, "demo-cm");
  arrow(3.5, 2.9, 1.85, 0.75, "a-file");
  arrow(3.5, 4.35, 1.85, 0.75, "a-prep", true);
  arrow(6.65, 4.55, 0, 1.0, "a-learners", true);
  arrow(7.95, 4.0, 1.85, 0, "a-cm");
  await iconCircle(s, "FaPlay", 10.6, 1.95, 1.0, HEX.orange);
  note(s, 10);

  // ---- 11. Candidates ----
  pres.addSection({ title: P4 });
  s = content(P4, P4.toUpperCase(), "From demand gaps to real parking lots");
  const gw = imageCard(s, "map_demand_gap.png", M, 1.75, 4.95, 1512 / 941, "map-demand-gap");
  const gx = M + gw + 0.5;
  const gww = W - M - gx;
  stat(s, `${D.cand_tracts}`, "candidate tracts", gx, 1.95, gww);
  stat(s, fmt(D.cand_lots), "public parking lots ≥ 1,000 m²", gx, 3.55, gww, { color: HEX.ink });
  text(s, "Candidates = cluster + model results", { x: gx, y: 5.4, w: gww, h: 0.7, fontSize: 15,
    color: HEX.muted, valign: "top" });
  note(s, 11);

  // ---- 12. Sites ----
  s = content(P4, P4.toUpperCase(), "Five proposed charging sites");
  const sw = imageCard(s, "map_sites.png", M, 1.75, 5.1, 1140 / 1269, "map-sites");
  const names = ["NE Seattle", "Redmond (north-east)", "Woodinville", "Maple Valley",
    "Mercer Island (QFC)"];
  const kind = { customers: "customer parking", yes: "public parking", "": "parking lot" };
  const places = D.sites.map((r, i) => [names[i], `${fmt(Math.round(r.area / 100) * 100)} m² ${
    kind[r.access] ?? "parking lot"}`]);
  const px = M + sw + 0.7;
  for (let i = 0; i < places.length; i++) {
    const y = 1.9 + i * 0.9;
    s.addShape(pres.shapes.OVAL, { x: px, y, w: 0.62, h: 0.62, fill: { color: HEX.ink },
      line: { color: HEX.ink, width: 0 }, objectName: `site-dot-${i + 1}` });
    text(s, String(i + 1), { x: px, y, w: 0.62, h: 0.62, fontSize: 20, bold: true,
      color: HEX.white, align: "center", valign: "middle" });
    text(s, places[i][0], { x: px + 0.85, y: y - 0.02, w: 5.2, h: 0.38, fontSize: 20, bold: true });
    text(s, places[i][1], { x: px + 0.85, y: y + 0.34, w: 5.2, h: 0.3, fontSize: 14,
      color: HEX.muted });
  }
  text(s, "Greedy: each new site cuts the most EV distance; sites ≥ 2 km apart", { x: px,
    y: 6.4, w: W - M - px, h: 0.4, fontSize: 14, color: HEX.muted });
  note(s, 12);

  // ---- 13. Impact ----
  s = content(P4, P4.toUpperCase(), "Five sites, measurable gain");
  const tiles = [
    [`+${fmt(D.mi1_gain)}`, "EVs now within 1 mile of a charger", HEX.accent],
    [`${D.mi1_before} → ${D.mi1_after}%`, "EVs within 1 mile", HEX.ink],
    [`${D.dist_before} → ${D.dist_after} km`, "average distance to a charger", HEX.ink],
  ];
  const tw = (W - 2 * M - 2 * 0.4) / 3;
  for (let i = 0; i < tiles.length; i++) {
    const x = M + i * (tw + 0.4);
    card(s, x, 1.75, tw, 1.75, `impact-tile-${i}`);
    text(s, tiles[i][0], { x: x + 0.3, y: 1.9, w: tw - 0.6, h: 0.85, fontSize: 34, bold: true,
      color: tiles[i][2], valign: "middle" });
    text(s, tiles[i][1], { x: x + 0.3, y: 2.78, w: tw - 0.6, h: 0.5, fontSize: 15,
      color: HEX.muted, valign: "top" });
  }
  card(s, M, 3.8, W - 2 * M, 2.95, "steps-chart-card");
  s.addChart(pres.charts.LINE, [
    { name: "EVs within 1 mile (%)", labels: ["Today", "+ site 1", "+ site 2", "+ site 3",
      "+ site 4", "+ site 5"], values: D.steps_mi1 },
  ], baseChart({
    x: M + 0.2, y: 3.9, w: W - 2 * M - 0.4, h: 2.75, chartColors: [HEX.accent], lineSize: 3,
    lineDataSymbol: "circle", lineDataSymbolSize: 9, showLegend: false, showTitle: true,
    title: "EVs within 1 mile of a charger, as sites are added (%)", valAxisMinVal: 66, valAxisMaxVal: 70,
    valAxisMajorUnit: 1, valAxisLabelFormatCode: "0", objectName: "steps-chart",
  }));
  note(s, 13);

  // ---- 14. Future work ----
  s = content(P4, P4.toUpperCase(), "What we can add next");
  const fut = [
    ["FaCalculator", "Exact optimization", "p-median model"],
    ["FaRoute", "Road distance", "real driving routes"],
    ["FaCarRear", "Traffic data", "daily traffic counts"],
    ["FaClock", "Usage data", "busy chargers, wait times"],
  ];
  const fcw = (W - 2 * M - 3 * 0.4) / 4;
  for (let i = 0; i < fut.length; i++) {
    const [ic, head, sub] = fut[i];
    const x = M + i * (fcw + 0.4);
    card(s, x, 2.45, fcw, 3.3, `future-card-${i}`);
    await iconCircle(s, ic, x + (fcw - 1.0) / 2, 2.85, 1.0);
    text(s, head, { x: x + 0.15, y: 4.15, w: fcw - 0.3, h: 0.5, fontSize: 20, bold: true,
      align: "center" });
    text(s, sub, { x: x + 0.15, y: 4.7, w: fcw - 0.3, h: 0.8, fontSize: 15, color: HEX.muted,
      align: "center", valign: "top" });
  }
  note(s, 14);

  // ---- 15. Takeaways ----
  s = content(P4, P4.toUpperCase(), "Key takeaways");
  const take = [
    [`${D.hdls_ev_share}% of EVs live in high-demand, low-supply areas`, HEX.orange],
    ["Apartments, renters and parking predict chargers", HEX.accent],
    [`5 new sites bring ${fmt(D.mi1_gain)} more EVs within 1 mile`, HEX.ink],
  ];
  for (let i = 0; i < take.length; i++) {
    const y = 1.95 + i * 1.2;
    s.addShape(pres.shapes.OVAL, { x: M, y, w: 0.8, h: 0.8, fill: { color: take[i][1] },
      line: { color: take[i][1], width: 0 }, objectName: `takeaway-dot-${i + 1}` });
    text(s, String(i + 1), { x: M, y, w: 0.8, h: 0.8, fontSize: 26, bold: true, color: HEX.white,
      align: "center", valign: "middle" });
    text(s, take[i][0], { x: M + 1.1, y, w: 7.2, h: 0.8, fontSize: 22, bold: true,
      valign: "middle" });
  }
  text(s, "Thank you!  Questions?", { x: M, y: 5.75, w: 8, h: 0.75, fontSize: 30, bold: true,
    color: HEX.accent, valign: "middle" });
  note(s, 15);

  await pres.writeFile({ fileName: OUT });
  const themeScript = process.argv[2];
  if (themeScript) {
    const { applyTheme } = require(path.resolve(themeScript));
    await applyTheme(OUT, THEME);
    console.log("theme applied");
  }
  console.log("wrote", OUT);
}

build().catch((e) => {
  console.error(e);
  process.exit(1);
});
