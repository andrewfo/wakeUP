"""Self-contained HTML dashboard for the benchmark (Phase 6).

One command renders the whole story into a single file that opens from
``file://`` with **zero network access and zero dependencies** — the same
offline-reproducibility contract as the rest of the pipeline. All data is
embedded as JSON; all rendering is inline SVG built by vanilla JS.

Two panels:

* **Tracks** — every vessel's clean resampled track with the injected spoof
  segments overlaid in attack-family colours; click a vessel to focus it.
* **Detectors** — held-out score distributions per detector, coloured by
  attack family, next to the per-attack PR-AUC table.

The module is torch-free: it consumes prepared frames, so the dashboard builds
on the core install. ``scripts/run_dashboard.py`` orchestrates data generation,
held-out scoring, and rendering.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wakeUp.eval.metrics import dominant_attack_type, per_attack_metrics
from wakeUp.eval.splits import window_labels

ATTACK_COLORS = {
    "position_jump": "#ff6b6b",
    "kinematic_impossible": "#ffb020",
    "identity_swap": "#c084fc",
    "replay": "#4dd0e1",
    "gradual_drift": "#8bd450",
    "none": "#8b9bb4",
}

DETECTOR_COLORS = {
    "KinematicRule": "#8b9bb4",
    "IForest": "#5ba3e0",
    "IsolationForest": "#5ba3e0",
    "Logistic": "#8bd450",
    "ReconTransformer": "#ffb020",
    "Transformer": "#ff6b8a",
    "Hybrid": "#4dd0e1",
}


def _track_payload(clean_windows: pd.DataFrame, attacked: pd.DataFrame) -> list[dict]:
    """Per-vessel clean polyline + attacked spoof segments.

    The clean track is the pre-attack windows frame deduped on timestamp
    (overlapping windows repeat points, but they agree before injection).
    Spoof segments come from the attacked frame per corrupted window, so a
    segment shows exactly where the injected positions diverge from the clean
    underlay.
    """
    tracks = []
    clean_pts = (
        clean_windows.drop_duplicates(["mmsi", "timestamp"])
        .sort_values(["mmsi", "timestamp"])
    )
    seg_src = attacked[attacked["window_label"] == 1]
    for mmsi, g in clean_pts.groupby("mmsi", sort=True):
        segments = []
        vg = seg_src[seg_src["mmsi"] == mmsi]
        for _, w in vg.groupby("window_id", sort=True):
            atk = w[w["is_attack"] == 1].sort_values("point_idx")
            if len(atk) < 2:
                continue
            segments.append(
                {
                    "type": atk["attack_type"].iloc[0],
                    "pts": atk[["lat", "lon"]].round(5).to_numpy().tolist(),
                }
            )
        tracks.append(
            {
                "mmsi": int(mmsi),
                "clean": g[["lat", "lon"]].round(5).to_numpy().tolist(),
                "segments": segments,
            }
        )
    return tracks


def _score_payload(
    scores_by_detector: dict[str, np.ndarray],
    labels: np.ndarray,
    dom_types: np.ndarray,
    recall_target: float = 0.90,
) -> tuple[list[dict], list[dict]]:
    """Min-max-normalised score strips + the per-attack PR-AUC table."""
    strips, table = [], []
    for name, scores in scores_by_detector.items():
        s = np.asarray(scores, dtype=float)
        lo, hi = float(np.nanmin(s)), float(np.nanmax(s))
        norm = (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)
        strips.append(
            {
                "detector": name,
                "rows": [
                    [round(float(v), 4), int(y), t]
                    for v, y, t in zip(norm, labels, dom_types)
                ],
            }
        )
        per = per_attack_metrics(s, labels, dom_types, recall_target)
        for rec in per.to_dict(orient="records"):
            table.append(
                {
                    "detector": name,
                    "attack_type": rec["attack_type"],
                    "pr_auc": None if pd.isna(rec["pr_auc"]) else round(rec["pr_auc"], 3),
                }
            )
    return strips, table


def build_payload(
    clean_windows: pd.DataFrame,
    attacked: pd.DataFrame,
    score_frame: pd.DataFrame,
    scores_by_detector: dict[str, np.ndarray],
    meta: dict | None = None,
) -> dict:
    """Assemble the embedded-JSON payload for the dashboard.

    ``score_frame`` is the (held-out) windows frame the detectors were scored
    on; labels and dominant attack types are derived here so callers cannot
    misalign them.
    """
    labels = window_labels(score_frame)
    dom = (
        dominant_attack_type(score_frame)
        .reindex(list(score_frame.groupby("window_id", sort=True).groups))
        .to_numpy()
    )
    strips, table = _score_payload(scores_by_detector, labels, dom)
    return {
        "meta": {
            "n_vessels": int(attacked["mmsi"].nunique()),
            "n_windows": int(attacked["window_id"].nunique()),
            "n_attacked": int(
                attacked.groupby("window_id")["window_label"].first().sum()
            ),
            "n_scored": int(len(labels)),
            **(meta or {}),
        },
        "attack_colors": ATTACK_COLORS,
        "detector_colors": DETECTOR_COLORS,
        "tracks": _track_payload(clean_windows, attacked),
        "strips": strips,
        "prtable": table,
    }


def render_dashboard(payload: dict) -> str:
    """Render the payload into a single self-contained HTML document."""
    return _TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, allow_nan=False))


def write_dashboard(payload: dict, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_dashboard(payload), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------------- #
# template — inline CSS/JS only; no network access, ever
# --------------------------------------------------------------------------- #
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>wakeUp — AIS spoofing-detection benchmark</title>
<style>
  :root {
    --bg: #0b1220; --panel: #121b2e; --panel2: #0e1626; --line: #22304a;
    --ink: #dce6f5; --dim: #8b9bb4; --accent: #5ba3e0; --mono: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; }
  body { background: var(--bg); color: var(--ink); font: 15px/1.55 -apple-system, "Segoe UI", Inter, sans-serif; }
  header { padding: 28px 32px 20px; border-bottom: 1px solid var(--line);
           background: linear-gradient(180deg, #101a30, var(--bg)); }
  header h1 { font-size: 22px; letter-spacing: .3px; }
  header h1 span { color: var(--accent); }
  header p { color: var(--dim); margin-top: 4px; max-width: 72ch; }
  .chips { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
  .chip { background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
          padding: 6px 12px; font-family: var(--mono); font-size: 12.5px; color: var(--dim); }
  .chip b { color: var(--ink); font-weight: 600; }
  nav { position: sticky; top: 0; z-index: 5; display: flex; gap: 4px; padding: 10px 28px;
        background: rgba(11,18,32,.92); backdrop-filter: blur(6px); border-bottom: 1px solid var(--line); }
  nav a { color: var(--dim); text-decoration: none; padding: 6px 14px; border-radius: 8px; font-size: 14px; }
  nav a:hover { color: var(--ink); background: var(--panel); }
  main { padding: 26px 32px 60px; display: grid; gap: 26px; max-width: 1240px; margin: 0 auto; }
  section { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 22px 24px; }
  section > h2 { font-size: 16px; margin-bottom: 4px; }
  section > p.sub { color: var(--dim); font-size: 13.5px; margin-bottom: 16px; max-width: 90ch; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; margin: 8px 0 14px; font-size: 12.5px; color: var(--dim); }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
  .tracks-grid { display: grid; grid-template-columns: 190px 1fr; gap: 18px; }
  #vessel-list { max-height: 520px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; }
  #vessel-list button { text-align: left; background: var(--panel2); color: var(--dim); border: 1px solid var(--line);
        border-radius: 8px; padding: 6px 10px; font-family: var(--mono); font-size: 12px; cursor: pointer; }
  #vessel-list button:hover { color: var(--ink); border-color: var(--accent); }
  #vessel-list button.active { color: var(--ink); border-color: var(--accent); background: #16233c; }
  #vessel-list button .n { float: right; color: var(--accent); }
  svg { display: block; }
  .plot-bg { fill: var(--panel2); }
  .axis line, .axis path { stroke: var(--line); }
  .axis text { fill: var(--dim); font: 11px var(--mono); }
  .grid line { stroke: #1a2740; }
  table { border-collapse: collapse; font-family: var(--mono); font-size: 12.5px; width: 100%; }
  th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--line); }
  th { color: var(--dim); font-weight: 500; }
  td:first-child, th:first-child { text-align: left; color: var(--dim); }
  td.hi { color: #8bd450; font-weight: 600; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }
  .cols3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  .muted { color: var(--dim); font-size: 13px; padding: 18px 0; }
  #tooltip { position: fixed; pointer-events: none; background: #0a1120; border: 1px solid var(--accent);
             border-radius: 8px; padding: 6px 10px; font: 12px var(--mono); color: var(--ink);
             opacity: 0; transition: opacity .12s; z-index: 10; }
  footer { text-align: center; color: var(--dim); font-size: 12.5px; padding: 24px; }
  @media (max-width: 900px) { .cols, .cols3, .tracks-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>wake<span>Up</span> — AIS spoofing-detection benchmark</h1>
  <p>Synthetic fleet · five labeled attack families · detectors from physics rules to
     Transformers · held-out-by-vessel protocol. Fully offline: every number and pixel
     on this page is embedded in this file.</p>
  <div class="chips" id="chips"></div>
</header>
<nav>
  <a href="#tracks">Tracks</a><a href="#detectors">Detectors</a>
</nav>
<main>
  <section id="tracks">
    <h2>Vessel tracks &amp; injected attacks</h2>
    <p class="sub">Grey polylines are the clean resampled tracks; coloured strokes are the
       injected spoof segments — where the reported positions diverge from truth.
       Click a vessel to focus it; click again to show the whole fleet.</p>
    <div class="legend" id="attack-legend"></div>
    <div class="tracks-grid">
      <div id="vessel-list"></div>
      <div id="map-holder"></div>
    </div>
  </section>
  <section id="detectors">
    <h2>Detector scores on held-out vessels</h2>
    <p class="sub">Each strip is one detector's normalised anomaly scores on windows from
       vessels it never trained on — clean windows grey, attacked windows coloured by
       family. Right: PR-AUC per attack family, each scored against clean windows only.</p>
    <div class="cols">
      <div id="strips"></div>
      <div id="pr-table"></div>
    </div>
  </section>
</main>
<div id="tooltip"></div>
<footer>generated by <code>scripts/run_dashboard.py</code> · seeded &amp; reproducible · MIT</footer>
<script>
const D = __PAYLOAD__;
const NS = "http://www.w3.org/2000/svg";
const $ = (s) => document.querySelector(s);
const el = (t, a = {}) => { const e = document.createElementNS(NS, t);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); return e; };
const tip = $("#tooltip");
const showTip = (ev, html) => { tip.innerHTML = html; tip.style.opacity = 1;
  tip.style.left = (ev.clientX + 14) + "px"; tip.style.top = (ev.clientY - 10) + "px"; };
const hideTip = () => tip.style.opacity = 0;
const fmtAtk = (t) => t.replace(/_/g, " ");

/* ---------- header chips ---------- */
{
  const m = D.meta;
  const chips = [
    ["vessels", m.n_vessels], ["windows", m.n_windows],
    ["attacked windows", m.n_attacked], ["held-out scored", m.n_scored],
  ];
  if (m.seed !== undefined) chips.push(["seed", m.seed]);
  $("#chips").innerHTML = chips.map(([k, v]) => `<div class="chip">${k} <b>${v}</b></div>`).join("");
}

/* ---------- legends ---------- */
const legend = (holder, entries) => holder.innerHTML = entries
  .map(([name, c]) => `<span><i style="background:${c}"></i>${name}</span>`).join("");
legend($("#attack-legend"), Object.entries(D.attack_colors)
  .filter(([k]) => k !== "none").map(([k, c]) => [fmtAtk(k), c]));

/* ---------- tracks map ---------- */
const MAP_W = 900, MAP_H = 520;
let focused = null;
function drawMap() {
  const holder = $("#map-holder"); holder.innerHTML = "";
  const tracks = focused === null ? D.tracks : D.tracks.filter(t => t.mmsi === focused);
  // Fit the viewport to the *clean* tracks (plus segments when focused): a
  // gross spoof excursion may leave the frame, which is itself the point.
  const pts = tracks.flatMap(t => focused === null
    ? t.clean : t.clean.concat(t.segments.flatMap(s => s.pts)));
  const lats = pts.map(p => p[0]), lons = pts.map(p => p[1]);
  const la0 = Math.min(...lats), la1 = Math.max(...lats);
  const lo0 = Math.min(...lons), lo1 = Math.max(...lons);
  const cos = Math.cos(((la0 + la1) / 2) * Math.PI / 180);
  const spanX = Math.max((lo1 - lo0) * cos, 1e-6), spanY = Math.max(la1 - la0, 1e-6);
  const pad = 24;
  const sc = Math.min((MAP_W - 2 * pad) / spanX, (MAP_H - 2 * pad) / spanY);
  const X = (lon) => pad + ((lon - lo0) * cos) * sc + (MAP_W - 2 * pad - spanX * sc) / 2;
  const Y = (lat) => MAP_H - pad - (lat - la0) * sc - (MAP_H - 2 * pad - spanY * sc) / 2;
  const path = (ps) => ps.map((p, i) => (i ? "L" : "M") + X(p[1]).toFixed(1) + " " + Y(p[0]).toFixed(1)).join("");
  const svg = el("svg", { viewBox: `0 0 ${MAP_W} ${MAP_H}`, width: "100%" });
  svg.appendChild(el("rect", { width: MAP_W, height: MAP_H, rx: 10, class: "plot-bg" }));
  const clip = el("clipPath", { id: "map-clip" });
  clip.appendChild(el("rect", { width: MAP_W, height: MAP_H, rx: 10 }));
  svg.appendChild(clip);
  const layer = el("g", { "clip-path": "url(#map-clip)" });
  svg.appendChild(layer);
  for (const t of tracks) {
    const p = el("path", { d: path(t.clean), fill: "none", stroke: "#3a4a68",
      "stroke-width": focused === null ? 0.9 : 1.8,
      "stroke-opacity": focused === null ? .55 : .9 });
    p.addEventListener("mousemove", ev => showTip(ev, `MMSI ${t.mmsi} · clean track`));
    p.addEventListener("mouseleave", hideTip);
    layer.appendChild(p);
  }
  for (const t of tracks) for (const s of t.segments) {
    const p = el("path", { d: path(s.pts), fill: "none", stroke: D.attack_colors[s.type] || "#fff",
      "stroke-width": focused === null ? 1.5 : 3, "stroke-opacity": focused === null ? .8 : 1,
      "stroke-linecap": "round" });
    p.addEventListener("mousemove", ev => showTip(ev,
      `MMSI ${t.mmsi}<br><span style="color:${D.attack_colors[s.type]}">${fmtAtk(s.type)}</span> · ${s.pts.length} pts`));
    p.addEventListener("mouseleave", hideTip);
    svg.appendChild(p);
  }
  holder.appendChild(svg);
}
function drawVesselList() {
  const list = $("#vessel-list"); list.innerHTML = "";
  for (const t of D.tracks) {
    const b = document.createElement("button");
    b.innerHTML = `${t.mmsi} <span class="n">${t.segments.length ? t.segments.length + "⚠" : ""}</span>`;
    b.className = focused === t.mmsi ? "active" : "";
    b.onclick = () => { focused = focused === t.mmsi ? null : t.mmsi; drawVesselList(); drawMap(); };
    list.appendChild(b);
  }
}
drawVesselList(); drawMap();

/* ---------- score strips ---------- */
{
  const holder = $("#strips");
  const W = 560, ROW = 64;
  for (const strip of D.strips) {
    const svg = el("svg", { viewBox: `0 0 ${W} ${ROW}`, width: "100%" });
    svg.appendChild(el("rect", { y: 14, width: W, height: ROW - 22, rx: 8, class: "plot-bg" }));
    const label = el("text", { x: 2, y: 10, fill: "#dce6f5", "font-size": "12",
      "font-family": "var(--mono)" });
    label.textContent = strip.detector;
    svg.appendChild(label);
    // clean first so attacked dots draw on top; jitter is deterministic
    const rows = [...strip.rows].sort((a, b) => a[1] - b[1]);
    rows.forEach(([v, y, t], i) => {
      const jitter = ((i * 2654435761) % 1000) / 1000;
      const c = el("circle", { cx: 8 + v * (W - 16), cy: 14 + 4 + jitter * (ROW - 30),
        r: y ? 3 : 2, fill: y ? (D.attack_colors[t] || "#fff") : "#33415e",
        "fill-opacity": y ? .9 : .55 });
      c.addEventListener("mousemove", ev => showTip(ev,
        `${strip.detector}<br>score ${v.toFixed(3)} · ${y ? fmtAtk(t) : "clean"}`));
      c.addEventListener("mouseleave", hideTip);
      svg.appendChild(c);
    });
    holder.appendChild(svg);
  }
}

/* ---------- PR-AUC table ---------- */
{
  const dets = [...new Set(D.prtable.map(r => r.detector))];
  const atks = [...new Set(D.prtable.map(r => r.attack_type))]
    .filter(a => a !== "ALL").concat(["ALL"]);
  const get = (a, d) => { const r = D.prtable.find(r => r.detector === d && r.attack_type === a);
    return r && r.pr_auc !== null ? r.pr_auc : NaN; };
  let html = "<table><tr><th>PR-AUC</th>" + dets.map(d => `<th>${d}</th>`).join("") + "</tr>";
  for (const a of atks) {
    const vals = dets.map(d => get(a, d));
    const best = Math.max(...vals.filter(v => !isNaN(v)));
    html += `<tr><td>${fmtAtk(a)}</td>` + vals.map(v =>
      `<td class="${v === best ? "hi" : ""}">${isNaN(v) ? "—" : v.toFixed(2)}</td>`).join("") + "</tr>";
  }
  $("#pr-table").innerHTML = html + "</table>";
}
</script>
</body>
</html>
"""
