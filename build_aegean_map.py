#!/usr/bin/env python3
"""Generate standalone offline interactive HTML5 Canvas Aegean Bronze Age Map + IntCal20 Chronology Scrubber
   for oxcal-gpu!
   - Real Natural Earth 50m Eastern Mediterranean / Aegean islands (Santorini, Crete, Cyclades, Peloponnese, Anatolia, Egypt)
   - Real official IntCal20 radiocarbon calibration curve (1900 - 1350 BCE)
   - Real oxcal-gpu 102.4M-sweep 1-year posterior density of the Minoan Eruption of Santorini (Thera)
   - Synchronized time scrubber watching Bronze Age strata light up & Santorini tephra ash plume erupt!"""
import json, os
import numpy as np

def load_aegean_polys():
    gj = json.load(open("/tmp/ne_50m_land.geojson"))
    polys = []
    # Bounding box: lon [18..36], lat [29..42]
    for ft in gj["features"]:
        geom = ft["geometry"]
        rings = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
        for r in rings:
            # Check if any point inside expanded Aegean/East-Med box
            xs = [c[0] for c in r]; ys = [c[1] for c in r]
            if max(xs) < 17 or min(xs) > 37 or max(ys) < 28 or min(ys) > 43:
                continue
            pts = [[round(c[0], 2), round(c[1], 2)] for c in r]
            if len(pts) >= 4:
                polys.append(pts)
    return polys

def load_intcal20_window():
    cal_bce, c14_bp, sig = [], [], []
    with open("/home/suzunik/oxcal-gpu/data/intcal20.14c") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip(): continue
            p = ln.strip().split(",")
            bp = float(p[0])
            bce = bp - 1950.0
            if 1350 <= bce <= 1900:
                cal_bce.append(round(bce, 1))
                c14_bp.append(round(float(p[1]), 1))
                sig.append(round(float(p[2]), 1))
    return cal_bce[::-1], c14_bp[::-1], sig[::-1]

def main():
    polys = load_aegean_polys()
    c_bce, c_bp, c_sig = load_intcal20_window()
    ox = json.load(open("/home/suzunik/oxcal-gpu/oxcal_gpu_thera_results.json"))

    # Archaeological sites across the Bronze Age Aegean & East Med
    sites = [
        {"name": "Akrotiri (Santorini / Thera)", "lat": 36.35, "lon": 25.40, "phase": 2, "role": "Volcanic Destruction Layer (VDL) — Olive branch + charred seeds sealed by pumice!"},
        {"name": "Knossos (Minoan Crete)",       "lat": 35.30, "lon": 25.16, "phase": 1, "role": "Minoan Palace Center — Pre-eruption LM IA & Post-eruption LM IB transitions"},
        {"name": "Chania (West Crete)",          "lat": 35.51, "lon": 24.02, "phase": 3, "role": "Post-Eruption LM IB Destruction Horizon (short-lived seeds)"},
        {"name": "Myrtos-Pyrgos (South Crete)",  "lat": 35.01, "lon": 25.59, "phase": 3, "role": "Post-Eruption LM IB Horizon"},
        {"name": "Mochlos (East Crete)",         "lat": 35.18, "lon": 25.91, "phase": 3, "role": "Tephra ash layer directly beneath LM IB strata"},
        {"name": "Trianda (Rhodes)",             "lat": 36.41, "lon": 28.15, "phase": 1, "role": "Thick Santorini tephra fall deposit over LM IA settlement"},
        {"name": "Mycenae (Peloponnese)",        "lat": 37.73, "lon": 22.76, "phase": 0, "role": "Shaft Grave Era (LH I) — contemporary with Minoan eruption"},
        {"name": "Avaris / Tell el-Dab'a (Egypt)","lat": 30.79, "lon": 31.82, "phase": 3, "role": "Nile Delta — Hyksos/18th Dynasty pumice & Minoan frescoes"},
    ]

    # Convert oxcal-gpu 1-year posterior histogram into BCE arrays
    y0 = ox["hist_y0_bp"]
    cnts = ox["hist_counts"]
    tot = max(sum(cnts), 1)
    post_bce = [y0 + i - 1950 for i in range(len(cnts))]
    post_pdf = [round(c / tot * 100.0, 4) for c in cnts]

    payload = json.dumps({
        "polys": polys, "sites": sites,
        "intcal": {"bce": c_bce, "bp": c_bp, "sig": c_sig},
        "post": {"bce": post_bce, "pdf": post_pdf, "mode": ox["mode_bce"],
                 "mean": ox["mean_bce"], "sd": ox["sd_yr"], "ci95": ox["ci95_bce"],
                 "rhat": ox["gelman_rubin_rhat"], "sweeps_M": ox["total_sweeps_M"],
                 "gpu_sec": ox["gpu_sec"], "speedup": ox["speedup_vs_1t_cpp"],
                 "bounds_bce": [round(b - 1950.0, 1) for b in ox["boundaries_cal_bp"]]},
    }, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>oxcal-gpu — Interactive Bronze Age Aegean & IntCal20 Santorini Eruption Map</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #070c14; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
  header {{ background: #0d1524; border-bottom: 1px solid #1e293b; padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
  .title {{ font-size: 16px; font-weight: 700; color: #f8fafc; }}
  .sub {{ font-size: 11.5px; color: #94a3b8; margin-top: 2px; }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge {{ background: #2e1065; border: 1px solid #a855f7; border-radius: 6px; padding: 4px 9px; font-size: 11px; color: #e9d5ff; font-weight: 600; }}
  .badge.a {{ background: #451a03; border-color: #f59e0b; color: #fde68a; }}
  .main {{ flex: 1; display: grid; grid-template-rows: 1.35fr 1fr; gap: 10px; padding: 10px; min-height: 0; }}
  .panel {{ background: #0c1422; border: 1px solid #1e293b; border-radius: 10px; position: relative; display: flex; flex-direction: column; overflow: hidden; }}
  .phdr {{ padding: 7px 12px; font-size: 12px; font-weight: 700; color: #cbd5e1; border-bottom: 1px solid #1e293b; display: flex; justify-content: space-between; align-items: center; }}
  canvas {{ flex: 1; width: 100%; height: 100%; display: block; cursor: crosshair; }}
  .controls {{ background: #0d1524; border-top: 1px solid #1e293b; padding: 10px 18px; display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }}
  button {{ background: #9333ea; color: #fff; border: none; border-radius: 6px; padding: 6px 14px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  button:hover {{ background: #a855f7; }}
  button.sec {{ background: #1e293b; color: #cbd5e1; }}
  .slider-wrap {{ flex: 1; min-width: 240px; display: flex; align-items: center; gap: 10px; }}
  input[type=range] {{ flex: 1; accent-color: #e879f9; }}
  .yr-read {{ font-family: monospace; font-size: 14px; font-weight: 700; color: #f59e0b; min-width: 110px; }}
  .tip {{ position: fixed; pointer-events: none; background: rgba(7,12,20,0.96); border: 1px solid #c084fc; border-radius: 8px; padding: 8px 10px; font-size: 11.5px; line-height: 1.45; display: none; z-index: 99; max-width: 290px; }}
  .status {{ position: absolute; top: 42px; left: 12px; background: rgba(7,12,20,0.88); border: 1px solid #334155; border-radius: 8px; padding: 8px 11px; font-size: 11.5px; line-height: 1.5; max-width: 310px; pointer-events: none; }}
  .disc {{ font-size: 10px; color: #64748b; margin-left: auto; }}
</style>
</head>
<body>
<header>
  <div>
    <div class="title">oxcal-gpu — Interactive Bronze Age Aegean Map & IntCal20 Santorini Eruption Scrubber</div>
    <div class="sub">102.4M Parallel CUDA Bayesian Stratigraphic MCMC Sweeps (2,048 Chains, R̂ = 1.0022) on Official IntCal20 + 28 Aegean ¹⁴C Dates</div>
  </div>
  <div class="badges">
    <span class="badge">20.4M sweeps/s (58.8× vs C++ 1T)</span>
    <span class="badge a">Thera Eruption Mode: {ox['mode_bce']} BCE</span>
    <span class="badge">95.4% HPD: {ox['ci95_bce'][0]}–{ox['ci95_bce'][1]} BCE</span>
  </div>
</header>

<div class="main">
  <div class="panel">
    <div class="phdr">
      <span>Eastern Mediterranean & Aegean Bronze Age Geography (Real Natural Earth 50m Islands)</span>
      <span id="phaseLbl" style="color:#f59e0b;font-weight:700;"></span>
    </div>
    <canvas id="mapCvs"></canvas>
    <div class="status" id="statBox"></div>
  </div>
  <div class="panel">
    <div class="phdr">
      <span>Synchronized IntCal20 Calibration Curve (Cyan) & oxcal-gpu 1-Year Eruption Posterior (Purple) — Click or Drag to Scrub!</span>
      <span id="probLbl" style="color:#e879f9;font-size:11.5px;"></span>
    </div>
    <canvas id="crvCvs"></canvas>
  </div>
</div>

<div class="controls">
  <button id="playBtn">▶ Play Chronology</button>
  <button class="sec" onclick="jumpYear({ox['mode_bce']})">🌋 Jump to Eruption Peak ({ox['mode_bce']} BCE)</button>
  <div class="slider-wrap">
    <span style="font-size:11.5px;color:#94a3b8;">1820 BCE</span>
    <!-- Slider value t = 1820 - year_bce so left=older (1820 BCE), right=younger (1420 BCE) -->
    <input type="range" id="yrSlider" min="0" max="400" step="1" value="{1820 - ox['mode_bce']}">
    <span style="font-size:11.5px;color:#94a3b8;">1420 BCE</span>
    <span class="yr-read" id="yrRead">{ox['mode_bce']} BCE</span>
  </div>
  <span class="disc">Experimental GPU demo — exploratory IntCal20 stratigraphic model.</span>
</div>

<div class="tip" id="tip"></div>

<script>
const D = {payload};
const mapCvs = document.getElementById("mapCvs");
const crvCvs = document.getElementById("crvCvs");
const mCtx = mapCvs.getContext("2d");
const cCtx = crvCvs.getContext("2d");
const slider = document.getElementById("yrSlider");
const yrRead = document.getElementById("yrRead");
const playBtn = document.getElementById("playBtn");
const tip = document.getElementById("tip");

let curBCE = D.post.mode;
let playing = false;
let hovSite = -1;

// Posterior probability lookup at year BCE
const pdfMap = new Map();
let maxPdf = 0;
for (let i = 0; i < D.post.bce.length; i++) {{
  pdfMap.set(D.post.bce[i], D.post.pdf[i]);
  if (D.post.pdf[i] > maxPdf) maxPdf = D.post.pdf[i];
}}
// Cumulative probability that eruption has occurred by curBCE (older -> younger)
function cumEruptProb(bce) {{
  let s = 0;
  for (let i = 0; i < D.post.bce.length; i++) {{
    if (D.post.bce[i] >= bce) s += D.post.pdf[i];
  }}
  return Math.min(100, s);
}}

function mapProj(lon, lat, W, H) {{
  const x = ((lon - 20.0) / 14.0) * W;
  const y = ((39.8 - lat) / 9.8) * H;
  return [x, y];
}}

function resize() {{
  for (const c of [mapCvs, crvCvs]) {{
    const r = c.getBoundingClientRect();
    c.width = Math.max(100, Math.floor(r.width * devicePixelRatio));
    c.height = Math.max(100, Math.floor(r.height * devicePixelRatio));
  }}
  draw();
}}

function draw() {{
  const W = mapCvs.width, H = mapCvs.height, dpr = devicePixelRatio;
  mCtx.clearRect(0, 0, W, H);
  mCtx.fillStyle = "#06111f";
  mCtx.fillRect(0, 0, W, H);

  // Subtle sea grid
  mCtx.strokeStyle = "#0e223b";
  mCtx.lineWidth = 1*dpr;
  for (let lon = 20; lon <= 34; lon += 2) {{
    const [x] = mapProj(lon, 35, W, H);
    mCtx.beginPath(); mCtx.moveTo(x, 0); mCtx.lineTo(x, H); mCtx.stroke();
  }}
  for (let lat = 30; lat <= 40; lat += 2) {{
    const [, y] = mapProj(25, lat, W, H);
    mCtx.beginPath(); mCtx.moveTo(0, y); mCtx.lineTo(W, y); mCtx.stroke();
  }}

  // Real Natural Earth 50m Aegean & East-Med Coastlines!
  mCtx.fillStyle = "#16263b";
  mCtx.strokeStyle = "#334d6e";
  mCtx.lineWidth = 1.1*dpr;
  for (const poly of D.polys) {{
    mCtx.beginPath();
    for (let i = 0; i < poly.length; i++) {{
      const [x, y] = mapProj(poly[i][0], poly[i][1], W, H);
      if (i === 0) mCtx.moveTo(x, y); else mCtx.lineTo(x, y);
    }}
    mCtx.closePath();
    mCtx.fill(); mCtx.stroke();
  }}

  const pNow = pdfMap.get(Math.round(curBCE)) || 0;
  const cumP = cumEruptProb(curBCE);
  const eruptIntensity = pNow / Math.max(maxPdf, 0.01);

  // Draw SE-drifting Minoan Tephra Ash Plume from Santorini (36.35N, 25.40E) toward Rhodes, East Crete & Nile Delta!
  const [sx, sy] = mapProj(25.40, 36.35, W, H);
  if (eruptIntensity > 0.03 || (curBCE <= D.post.ci95[0] && curBCE >= D.post.ci95[1] - 30)) {{
    const plumeScale = Math.max(eruptIntensity, (cumP > 10 && cumP < 99.5) ? 0.25 : 0);
    if (plumeScale > 0) {{
      const [ex, ey] = mapProj(29.8, 33.8, W, H);
      const grad = mCtx.createRadialGradient(sx, sy, 4*dpr, sx + (ex-sx)*0.4, sy + (ey-sy)*0.4, Math.hypot(ex-sx, ey-sy)*0.95);
      grad.addColorStop(0, `rgba(244, 63, 94, ${{0.65 * plumeScale}})`);
      grad.addColorStop(0.35, `rgba(245, 158, 11, ${{0.42 * plumeScale}})`);
      grad.addColorStop(1, "rgba(245, 158, 11, 0)");
      mCtx.fillStyle = grad;
      mCtx.beginPath();
      mCtx.ellipse(sx + (ex-sx)*0.35, sy + (ey-sy)*0.35, Math.hypot(ex-sx, ey-sy)*0.72, Math.hypot(ex-sx, ey-sy)*0.30, 0.48, 0, 2*Math.PI);
      mCtx.fill();

      // Shockwave ring at Santorini
      mCtx.strokeStyle = `rgba(251, 113, 133, ${{0.9 * plumeScale}})`;
      mCtx.lineWidth = 2.2*dpr;
      mCtx.beginPath(); mCtx.arc(sx, sy, (14 + 28 * plumeScale) * dpr, 0, 2*Math.PI); mCtx.stroke();
    }}
  }}

  // Determine active archaeological phase from oxcal-gpu modeled boundaries
  const B = D.post.bounds_bce; // [B0 oldest, B1, B2, B3 eruption, B4 youngest]
  let curPhase = 0, phaseName = "Middle Cycladic (Pre-LM IA)";
  if (curBCE <= B[3])      {{ curPhase = 3; phaseName = "Post-Eruption LM IB (Crete & 18th Dynasty Egypt)"; }}
  else if (curBCE <= B[2]) {{ curPhase = 2; phaseName = "Akrotiri Volcanic Destruction Layer (VDL)"; }}
  else if (curBCE <= B[1]) {{ curPhase = 1; phaseName = "Early LM IA (Pre-Eruption Aegean Peak)"; }}

  document.getElementById("phaseLbl").textContent = `Active Horizon: ${{phaseName}}`;
  document.getElementById("probLbl").textContent  = `Year: ${{curBCE}} BCE • Eruption PDF = ${{pNow.toFixed(2)}}%/yr • P(Erupted by ${{curBCE}} BCE) = ${{cumP.toFixed(1)}}%`;
  document.getElementById("statBox").innerHTML =
    `<b style="color:#e879f9">${{curBCE}} BCE</b> — <b style="color:#fde68a">${{phaseName}}</b><br>` +
    `Cumulative P(Thera Erupted): <b style="color:#fb7185">${{cumP.toFixed(1)}}%</b><br>` +
    `oxcal-gpu 95.4% HPD: <b>${{D.post.ci95[0]}}–${{D.post.ci95[1]}} BCE</b> (Mode ${{D.post.mode}} BCE)`;
  yrRead.textContent = `${{curBCE}} BCE`;

  // Plot archaeological sites
  const pCols = ["#38bdf8", "#10b981", "#f43f5e", "#f59e0b"];
  for (let i = 0; i < D.sites.length; i++) {{
    const s = D.sites[i];
    const [x, y] = mapProj(s.lon, s.lat, W, H);
    const active = (s.phase === curPhase) || (i === 0);
    const isHov = (i === hovSite);
    const r = (i === 0 ? 7.5 : (active ? 6.0 : 4.2)) * dpr * (isHov ? 1.35 : 1.0);
    mCtx.fillStyle = pCols[s.phase];
    mCtx.beginPath(); mCtx.arc(x, y, r, 0, 2*Math.PI); mCtx.fill();
    mCtx.strokeStyle = active ? "#ffffff" : "#475569";
    mCtx.lineWidth = (active ? 2.0 : 1.0) * dpr;
    mCtx.stroke();

    mCtx.fillStyle = active ? "#f8fafc" : "#94a3b8";
    mCtx.font = `${{active ? "bold " : ""}}${{11*dpr}}px sans-serif`;
    mCtx.fillText(s.name, x + r + 5*dpr, y + 4*dpr);
  }}

  // =========================================================================
  // BOTTOM PANEL: IntCal20 Curve + oxcal-gpu 1-Year Eruption Posterior Density
  // =========================================================================
  const CW = crvCvs.width, CH = crvCvs.height;
  cCtx.clearRect(0, 0, CW, CH);
  cCtx.fillStyle = "#08101c";
  cCtx.fillRect(0, 0, CW, CH);
  const pL = 56*dpr, pR = 54*dpr, pT = 18*dpr, pB = 30*dpr;
  const gw = CW - pL - pR, gh = CH - pT - pB;

  const bceMin = 1820, bceMax = 1420; // left = 1820 BCE (older), right = 1420 BCE (younger)
  const xB = (bce) => pL + ((bceMin - bce) / (bceMin - bceMax)) * gw;
  const bpLo = 3150, bpHi = 3550;
  const yBP = (bp) => pT + gh - ((bp - bpLo) / (bpHi - bpLo)) * gh;

  // Grid lines
  cCtx.strokeStyle = "#16243a";
  cCtx.lineWidth = 1*dpr;
  cCtx.font = `${{10*dpr}}px monospace`;
  cCtx.fillStyle = "#94a3b8";
  for (let yr = 1800; yr >= 1450; yr -= 50) {{
    const x = xB(yr);
    cCtx.beginPath(); cCtx.moveTo(x, pT); cCtx.lineTo(x, pT + gh); cCtx.stroke();
    cCtx.fillText(`${{yr}} BCE`, x - 22*dpr, CH - 10*dpr);
  }}
  for (let bp = 3200; bp <= 3500; bp += 100) {{
    const y = yBP(bp);
    cCtx.beginPath(); cCtx.moveTo(pL, y); cCtx.lineTo(pL + gw, y); cCtx.stroke();
    cCtx.fillText(`${{bp}}`, 8*dpr, y + 4*dpr);
  }}

  // 95.4% HPD band
  cCtx.fillStyle = "rgba(244, 63, 94, 0.14)";
  const hx0 = xB(D.post.ci95[0]), hx1 = xB(D.post.ci95[1]);
  cCtx.fillRect(hx0, pT, hx1 - hx0, gh);

  // IntCal20 ±1σ ribbon + curve (Cyan)
  cCtx.fillStyle = "rgba(34, 211, 238, 0.18)";
  cCtx.beginPath();
  for (let i = 0; i < D.intcal.bce.length; i++) {{
    const x = xB(D.intcal.bce[i]), y = yBP(D.intcal.bp[i] + D.intcal.sig[i]);
    if (i === 0) cCtx.moveTo(x, y); else cCtx.lineTo(x, y);
  }}
  for (let i = D.intcal.bce.length - 1; i >= 0; i--) {{
    const x = xB(D.intcal.bce[i]), y = yBP(D.intcal.bp[i] - D.intcal.sig[i]);
    cCtx.lineTo(x, y);
  }}
  cCtx.closePath(); cCtx.fill();

  cCtx.strokeStyle = "#22d3ee";
  cCtx.lineWidth = 2.0*dpr;
  cCtx.beginPath();
  for (let i = 0; i < D.intcal.bce.length; i++) {{
    const x = xB(D.intcal.bce[i]), y = yBP(D.intcal.bp[i]);
    if (i === 0) cCtx.moveTo(x, y); else cCtx.lineTo(x, y);
  }}
  cCtx.stroke();

  // Horizontal dashed line for Thera Olive Branch outermost ring (3331 ± 10 BP!)
  const yOlive = yBP(3331);
  cCtx.save();
  cCtx.setLineDash([5*dpr, 4*dpr]);
  cCtx.strokeStyle = "rgba(251, 191, 36, 0.7)";
  cCtx.lineWidth = 1.2*dpr;
  cCtx.beginPath(); cCtx.moveTo(pL, yOlive); cCtx.lineTo(pL + gw, yOlive); cCtx.stroke();
  cCtx.restore();
  cCtx.fillStyle = "#fde68a";
  cCtx.font = `${{10*dpr}}px sans-serif`;
  cCtx.fillText("Akrotiri VDL Olive Ring (3331 ± 10 ¹⁴C BP)", pL + 8*dpr, yOlive - 5*dpr);

  // oxcal-gpu 1-year posterior density (Purple mountain!)
  cCtx.fillStyle = "rgba(192, 132, 252, 0.45)";
  cCtx.strokeStyle = "#e879f9";
  cCtx.lineWidth = 2.0*dpr;
  cCtx.beginPath();
  cCtx.moveTo(xB(D.post.bce[D.post.bce.length - 1]), pT + gh);
  for (let i = D.post.bce.length - 1; i >= 0; i--) {{
    const x = xB(D.post.bce[i]);
    const y = pT + gh - (D.post.pdf[i] / maxPdf) * gh * 0.82;
    cCtx.lineTo(x, y);
  }}
  cCtx.lineTo(xB(D.post.bce[0]), pT + gh);
  cCtx.closePath();
  cCtx.fill(); cCtx.stroke();

  // Live Vertical Time Cursor
  const cx = xB(curBCE);
  cCtx.strokeStyle = "#f59e0b";
  cCtx.lineWidth = 2.2*dpr;
  cCtx.beginPath(); cCtx.moveTo(cx, pT); cCtx.lineTo(cx, pT + gh); cCtx.stroke();
  cCtx.fillStyle = "#f59e0b";
  cCtx.font = `bold ${{11*dpr}}px monospace`;
  cCtx.fillText(`${{curBCE}} BCE`, cx + 5*dpr, pT + 14*dpr);
}}

function setYear(bce) {{
  curBCE = Math.max(1420, Math.min(1820, Math.round(bce)));
  slider.value = 1820 - curBCE;
  draw();
}}
window.jumpYear = setYear;

slider.addEventListener("input", () => {{ curBCE = 1820 - parseInt(slider.value); draw(); }});
crvCvs.addEventListener("click", (ev) => {{
  const rect = crvCvs.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * devicePixelRatio;
  const pL = 56*devicePixelRatio, pR = 54*devicePixelRatio;
  const frac = (x - pL) / (crvCvs.width - pL - pR);
  if (frac >= 0 && frac <= 1) setYear(1820 - frac * 400);
}});
mapCvs.addEventListener("mousemove", (ev) => {{
  const rect = mapCvs.getBoundingClientRect();
  const mx = (ev.clientX - rect.left) * devicePixelRatio;
  const my = (ev.clientY - rect.top) * devicePixelRatio;
  let best = -1, bestD = 18*devicePixelRatio;
  for (let i = 0; i < D.sites.length; i++) {{
    const [x, y] = mapProj(D.sites[i].lon, D.sites[i].lat, mapCvs.width, mapCvs.height);
    const d = Math.hypot(x - mx, y - my);
    if (d < bestD) {{ bestD = d; best = i; }}
  }}
  hovSite = best; draw();
  if (best >= 0) {{
    const s = D.sites[best];
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 300, ev.clientX + 14) + "px";
    tip.style.top  = Math.min(window.innerHeight - 100, ev.clientY + 14) + "px";
    tip.innerHTML = `<b style="color:#e879f9">${{s.name}}</b><br>${{s.role}}`;
  }} else tip.style.display = "none";
}});
mapCvs.addEventListener("mouseleave", () => {{ hovSite = -1; tip.style.display = "none"; draw(); }});

playBtn.addEventListener("click", () => {{
  playing = !playing;
  playBtn.textContent = playing ? "⏸ Pause" : "▶ Play Chronology";
  if (playing && curBCE <= 1425) setYear(1820);
}});
function anim() {{
  if (playing) {{
    setYear(curBCE - 1);
    if (curBCE <= 1420) {{ playing = false; playBtn.textContent = "▶ Play Chronology"; }}
  }}
  requestAnimationFrame(anim);
}}
anim();

window.addEventListener("resize", resize);
resize();
</script>
</body>
</html>
"""
    out = "/home/suzunik/oxcal-gpu/aegean_thera_intcal20_map.html"
    with open(out, "w") as f:
        f.write(html)
    print(f"Generated {out} ({os.path.getsize(out)/1024:.1f} KB, {len(polys)} real Aegean 50m coastline polygons)")

if __name__ == "__main__":
    main()
