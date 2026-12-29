"""Interactive 'Click Any Spot on the Moon' Web App for LunarSFS (`lunarsfs app`).

Zero-dependency stdlib HTTP server wrapping `reconstruct_coordinates` and our 3D WebGL2
viewer. Users click any coordinate on an interactive Moon map (or pick a verified NASA
site), probe live NASA PDS/ODE coverage, launch a live PyTorch 3D reconstruction job with
real-time log streaming, and explore the resulting 3D terrain + A* rover planner inline.
"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
import urllib.parse
import uuid
from contextlib import redirect_stdout
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from lunarsfs.api import reconstruct_coordinates, resolve_reconstruction_mode
from lunarsfs.data.nasa import LUNAR_SITE_CATALOG, find_nearest_nac_pho_sites


PRESET_PINS: list[dict[str, Any]] = [
    {"key": "shackleton_psr", "name": "Shackleton Crater PSR", "lat": -89.67, "lon": 129.78, "mode": "shadowcam", "tag": "100% PSR"},
    {"key": "faustini_psr", "name": "Faustini Crater PSR", "lat": -87.18, "lon": 84.31, "mode": "shadowcam", "tag": "100% PSR"},
    {"key": "shoemaker_psr", "name": "Shoemaker Crater PSR", "lat": -88.14, "lon": 45.91, "mode": "shadowcam", "tag": "100% PSR"},
    {"key": "artemis3_connecting_ridge", "name": "Artemis III Connecting Ridge", "lat": -89.45, "lon": 222.70, "mode": "auto", "tag": "Artemis III"},
    *[
        {
            "key": spec.key,
            "name": spec.title,
            "lat": spec.lat_deg,
            "lon": spec.lon_deg,
            "mode": "nac",
            "tag": spec.dtm_res_label if spec.dtm_rel_path else "NAC_PHO",
        }
        for spec in LUNAR_SITE_CATALOG.values()
    ],
]


class _LogCapture(io.TextIOBase):
    def __init__(self, lines: list[str], lock: threading.Lock) -> None:
        self._lines = lines
        self._lock = lock
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                with self._lock:
                    self._lines.append(line)
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            with self._lock:
                self._lines.append(self._buf.strip())
            self._buf = ""


class _JobStore:
    def __init__(self, work_root: Path) -> None:
        self.work_root = work_root
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()

    def list_existing_outputs(self) -> list[dict[str, Any]]:
        out_root = self.work_root / "outputs"
        if not out_root.exists():
            return []
        items: list[dict[str, Any]] = []
        for sub in sorted(out_root.iterdir()):
            if not sub.is_dir():
                continue
            viewers = sorted(sub.glob("*viewer.html"))
            if not viewers:
                continue
            rep_file = sub / "report.json"
            rep = json.loads(rep_file.read_text()) if rep_file.exists() else {}
            items.append(
                {
                    "id": sub.name,
                    "title": rep.get("site_name", sub.name.replace("_", " ").title()),
                    "viewer_url": f"/outputs/{sub.name}/{viewers[0].name}",
                    "lat": rep.get("center_lat"),
                    "lon": rep.get("center_lon"),
                    "pixel_scale_m": rep.get("pixel_scale_m"),
                }
            )
        return items

    def start_job(self, params: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex[:10]
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "params": params,
            "logs": [f"Queued LunarSFS reconstruction job {job_id}..."],
            "started_at": time.time(),
            "result": None,
            "error": None,
        }
        with self.lock:
            self.jobs[job_id] = job

        def _worker() -> None:
            cap = _LogCapture(job["logs"], self.lock)
            try:
                lat = float(params["lat"])
                lon = float(params["lon"])
                mode = str(params.get("mode", "auto"))
                size = int(params.get("size", 128))
                steps = int(params.get("steps", 160))
                ens = int(params.get("ensemble_size", 2))
                snap = bool(params.get("snap_nearest", True))
                fast_nn = bool(params.get("fast_neural", False))
                name = params.get("name") or None
                job_out = self.work_root / "outputs" / f"web_{job_id}"
                job_data = self.work_root / "data" / f"web_{job_id}"

                # Reuse cached data dir if coordinates match a known built-in cached site
                for p in PRESET_PINS:
                    if abs(p["lat"] - lat) < 0.02 and abs((p["lon"] % 360) - (lon % 360)) < 0.05:
                        cand_dir = self.work_root / "data" / p["key"]
                        if (cand_dir / "manifest.json").exists():
                            job_data = cand_dir
                            break

                with redirect_stdout(cap):
                    bundle = reconstruct_coordinates(
                        lat=lat,
                        lon=lon,
                        mode=mode,
                        name=name,
                        size=size,
                        steps=steps,
                        ensemble_size=ens,
                        snap_nearest=snap,
                        fast_neural=fast_nn,
                        data_dir=job_data,
                        output_dir=job_out,
                        verbose=True,
                    )
                cap.flush()
                rel_out = job_out.name
                with self.lock:
                    job["status"] = "done"
                    job["result"] = {
                        "mode": bundle.mode,
                        "site_name": bundle.site_name,
                        "center_lat": bundle.center_lat,
                        "center_lon": bundle.center_lon,
                        "pixel_scale_m": bundle.pixel_scale_m,
                        "viewer_url": f"/outputs/{rel_out}/{bundle.viewer_html.name}",
                        "glb_url": f"/outputs/{rel_out}/{bundle.glb_mesh.name}",
                        "dem_url": f"/outputs/{rel_out}/{bundle.dem_tif.name}",
                        "unc_url": f"/outputs/{rel_out}/{bundle.uncertainty_tif.name}",
                        "metrics": bundle.metrics,
                        "hazard_summary": bundle.hazard_summary,
                    }
            except Exception as exc:
                cap.flush()
                with self.lock:
                    job["status"] = "failed"
                    job["error"] = str(exc)
                    job["logs"].append(f"ERROR: {exc}")

        threading.Thread(target=_worker, daemon=True).start()
        return job_id


def _build_app_html() -> str:
    pins_json = json.dumps(PRESET_PINS)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LunarSFS Studio — Click Any Spot on the Moon</title>
<style>
  :root {{
    --bg: #070a10; --panel: #101622; --panel2: #0b1019; --border: #222e44;
    --text: #e9eff8; --muted: #8b9cb6; --accent: #58a6ff; --gold: #f6c453;
    --green: #3fb950; --cyan: #38bdf8; --coral: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 20% 0%, #141f36 0%, var(--bg) 56%);
    color: var(--text); min-height: 100vh;
  }}
  header {{
    border-bottom: 1px solid var(--border); background: rgba(16, 22, 34, 0.9);
    backdrop-filter: blur(12px); padding: 13px 22px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 19px; }}
  header p {{ margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }}
  .badge {{ font-size: 11.5px; padding: 4px 10px; border-radius: 99px; background: #151f31; border: 1px solid var(--border); color: var(--cyan); }}
  .wrap {{ max-width: 1380px; margin: 0 auto; padding: 18px 22px 42px; display: flex; flex-direction: column; gap: 18px; }}
  .top-grid {{ display: grid; grid-template-columns: minmax(360px, 1.35fr) minmax(320px, 0.9fr); gap: 18px; align-items: start; }}
  @media (max-width: 960px) {{ .top-grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 15px; }}
  .card h2 {{ margin: 0 0 8px; font-size: 15px; color: #dbeafe; display: flex; justify-content: space-between; align-items: center; }}
  canvas#moonMap {{
    width: 100%; aspect-ratio: 2 / 1; display: block; border-radius: 10px;
    border: 1px solid var(--border); cursor: crosshair; background: #090d14;
  }}
  .pin-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
  .chip {{
    background: #162033; color: var(--text); border: 1px solid var(--border);
    border-radius: 99px; padding: 5px 10px; font-size: 11.5px; cursor: pointer; transition: 0.15s;
  }}
  .chip:hover {{ border-color: var(--gold); color: #fff; }}
  .chip .tag {{ color: var(--gold); margin-left: 4px; font-size: 10.5px; }}
  .form-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 8px; }}
  label.fld {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }}
  input[type="number"], input[type="text"], select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 13px; width: 100%;
  }}
  .check-row {{ display: flex; align-items: center; gap: 8px; font-size: 12.2px; color: var(--muted); margin: 10px 0; }}
  .btn-row {{ display: grid; grid-template-columns: 1fr 1.3fr; gap: 8px; margin-top: 10px; }}
  button.btn {{
    background: #1a2436; color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 10px 12px; font-size: 12.8px; font-weight: 600; cursor: pointer; transition: 0.15s;
  }}
  button.btn:hover {{ border-color: var(--accent); }}
  button.btn.primary {{ background: var(--accent); color: #06101f; border-color: var(--accent); }}
  button.btn.primary:disabled {{ opacity: 0.55; cursor: wait; }}
  .log-box {{
    margin-top: 12px; background: var(--panel2); border: 1px solid var(--border); border-radius: 9px;
    padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.4px;
    line-height: 1.5; max-height: 190px; overflow-y: auto; color: #b8cae3; white-space: pre-wrap;
  }}
  .dl-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }}
  a.dl-btn {{
    font-size: 11.8px; color: #9ecbff; text-decoration: none; border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 7px; background: #141e30;
  }}
  a.dl-btn:hover {{ border-color: var(--cyan); color: #fff; }}
  .gallery-row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .gal-btn {{
    background: #141d2e; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; font-size: 12px; cursor: pointer;
  }}
  .gal-btn:hover, .gal-btn.active {{ border-color: var(--cyan); background: #1c2a42; }}
  iframe#viewerFrame {{
    width: 100%; height: 760px; border: 1px solid var(--border); border-radius: 12px; background: #05070c;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>LunarSFS Studio — Click Any Spot on the Moon</h1>
    <p>Stream real NASA LROC NAC &amp; KPLO ShadowCam orbital data · Reconstruct 3D + Epistemic UQ · Plan Artemis Rover Traverses</p>
  </div>
  <span class="badge" id="statusBadge">Ready · Local PyTorch Engine</span>
</header>

<div class="wrap">
  <div class="top-grid">
    <div class="card">
      <h2>
        <span>1. Click Any Lunar Coordinate (Selenographic Map)</span>
        <span style="font-size:11.5px; color:#8b9cb6; font-weight:400;" id="coordReadout">20.19°N, 30.77°E</span>
      </h2>
      <canvas id="moonMap" width="900" height="450"></canvas>
      <div class="pin-chips" id="pinChips"></div>
    </div>

    <div class="card">
      <h2><span>2. Configure &amp; Reconstruct 3D</span></h2>
      <div class="form-grid">
        <label class="fld">Latitude (°N, −90..+90)<input id="latInput" type="number" step="0.001" min="-90" max="90" value="20.1908" /></label>
        <label class="fld">Longitude (°E, 0..360)<input id="lonInput" type="number" step="0.001" min="-180" max="360" value="30.7717" /></label>
        <label class="fld">Physics Mode
          <select id="modeSelect">
            <option value="auto" selected>Auto (ShadowCam ≤−80°, NAC else)</option>
            <option value="nac">LROC NAC Photometric Stereo</option>
            <option value="shadowcam">ShadowCam Polar PSR Radiosity</option>
          </select>
        </label>
        <label class="fld">Patch Size (px)
          <select id="sizeSelect">
            <option value="96">96 × 96 (Fast)</option>
            <option value="128" selected>128 × 128 (Balanced)</option>
            <option value="160">160 × 160 (High-Res)</option>
          </select>
        </label>
        <label class="fld">Optimization Steps<input id="stepsInput" type="number" min="40" max="400" step="20" value="140" /></label>
        <label class="fld">Epistemic UQ Members<input id="ensInput" type="number" min="1" max="6" step="1" value="2" /></label>
      </div>
      <label class="check-row">
        <input id="snapCheck" type="checkbox" checked />
        <span>Auto-snap to nearest NASA NAC_PHO stack if exact coordinates have no overlap</span>
      </label>
      <label class="check-row">
        <input id="fastNeuralCheck" type="checkbox" checked />
        <span>⚡ Fast Neural Prior (SolarConditionedUNet + 35-step hybrid refinement, ~5× faster)</span>
      </label>
      <div class="btn-row">
        <button class="btn" id="probeBtn">Check NASA Coverage</button>
        <button class="btn primary" id="runBtn">▶ Stream NASA &amp; Reconstruct 3D</button>
      </div>
      <div class="log-box" id="logBox">Click any spot on the Moon map (or a gold pin), then click "Stream NASA &amp; Reconstruct 3D" — or open an already-reconstructed site below.</div>
      <div class="dl-row" id="dlRow"></div>
    </div>
  </div>

  <div class="card">
    <h2>
      <span>3. Interactive 3D WebGL2 Viewport &amp; Instant Reconstructed Gallery</span>
      <span style="font-size:11.5px; color:#8b9cb6; font-weight:400;" id="activeViewerLabel">Select a site or run a reconstruction</span>
    </h2>
    <div class="gallery-row" id="galleryRow" style="margin-bottom:12px;"></div>
    <iframe id="viewerFrame" title="LunarSFS 3D Interactive Viewer"></iframe>
  </div>
</div>

<script>
const PINS = {pins_json};
const mapCanvas = document.getElementById("moonMap");
const ctx = mapCanvas.getContext("2d");
const latIn = document.getElementById("latInput");
const lonIn = document.getElementById("lonInput");
const logBox = document.getElementById("logBox");
const dlRow = document.getElementById("dlRow");
const viewerFrame = document.getElementById("viewerFrame");

// Procedural realistic selenographic lunar albedo backdrop (major maria + South Pole PSR belt)
const MARIA = [
  [18, 305, 34, 24, -0.34], [33, 342, 26, 18, -0.32], [26, 18, 17, 13, -0.30],
  [8, 31, 18, 13, -0.28], [16, 59, 11, 9, -0.26], [-8, 338, 16, 12, -0.25],
  [-18, 344, 15, 11, -0.24], [48, 330, 32, 9, -0.22], [-53, 185, 42, 22, -0.18],
];
function drawMoonMap() {{
  const W = mapCanvas.width, H = mapCanvas.height;
  const img = ctx.createImageData(W, H);
  for (let y = 0; y < H; y++) {{
    const lat = 90.0 - (y / (H - 1)) * 180.0;
    for (let x = 0; x < W; x++) {{
      const lon = (x / (W - 1)) * 360.0;
      let val = 0.44 + 0.05 * Math.sin(lon * 0.09) * Math.cos(lat * 0.08) + 0.03 * Math.cos((lon + lat) * 0.21);
      for (const [mlat, mlon, rx, ry, depth] of MARIA) {{
        let dl = Math.abs(lon - mlon);
        if (dl > 180) dl = 360 - dl;
        const d2 = (dl / rx) ** 2 + ((lat - mlat) / ry) ** 2;
        if (d2 < 2.2) val += depth * Math.exp(-d2 * 1.45);
      }}
      // Highlight South Pole PSR band (<= -80 deg) with subtle icy blue tint
      const sp = lat <= -80.0 ? 1.0 : 0.0;
      const g = Math.max(24, Math.min(220, Math.round(val * 255)));
      const idx = (y * W + x) * 4;
      img.data[idx] = sp ? Math.round(g * 0.72) : g;
      img.data[idx + 1] = sp ? Math.round(g * 0.88) : Math.round(g * 1.01);
      img.data[idx + 2] = sp ? Math.min(255, Math.round(g * 1.25)) : Math.round(g * 1.05);
      img.data[idx + 3] = 255;
    }}
  }}
  ctx.putImageData(img, 0, 0);

  // Graticule
  ctx.strokeStyle = "rgba(148, 175, 215, 0.22)";
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "rgba(210, 226, 248, 0.65)";
  for (let lat = -60; lat <= 60; lat += 30) {{
    const y = ((90 - lat) / 180) * H;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    ctx.fillText(`${{lat >= 0 ? "+" : ""}}${{lat}}°`, 6, y - 3);
  }}
  for (let lon = 60; lon < 360; lon += 60) {{
    const x = (lon / 360) * W;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    ctx.fillText(`${{lon}}°E`, x + 4, 14);
  }}
  // South Pole PSR dashed boundary (-80 deg)
  const y80 = ((90 + 80) / 180) * H;
  ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = "#38bdf8";
  ctx.beginPath(); ctx.moveTo(0, y80); ctx.lineTo(W, y80); ctx.stroke(); ctx.restore();
  ctx.fillStyle = "#7dd3fc"; ctx.fillText("South Pole ShadowCam PSR Zone (≤ −80°S)", 10, y80 - 5);

  // Verified NASA preset pins
  for (const p of PINS) {{
    const px = ((p.lon % 360 + 360) % 360) / 360 * W;
    const py = ((90 - p.lat) / 180) * H;
    ctx.fillStyle = p.lat <= -80 ? "#38bdf8" : "#f6c453";
    ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#08101c"; ctx.lineWidth = 1.4; ctx.stroke();
  }}

  // Active target crosshair
  const lat = parseFloat(latIn.value) || 0;
  const lon = ((parseFloat(lonIn.value) || 0) % 360 + 360) % 360;
  const cx = (lon / 360) * W, cy = ((90 - lat) / 180) * H;
  ctx.strokeStyle = "#3fb950"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, 11, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx - 17, cy); ctx.lineTo(cx + 17, cy); ctx.moveTo(cx, cy - 17); ctx.lineTo(cx, cy + 17); ctx.stroke();
  document.getElementById("coordReadout").textContent =
    `${{Math.abs(lat).toFixed(3)}}°${{lat >= 0 ? "N" : "S"}}, ${{lon.toFixed(3)}}°E (${{lat <= -80 ? "ShadowCam PSR" : "LROC NAC"}})`;
}}

mapCanvas.addEventListener("click", e => {{
  const rect = mapCanvas.getBoundingClientRect();
  const u = (e.clientX - rect.left) / rect.width;
  const v = (e.clientY - rect.top) / rect.height;
  latIn.value = (90.0 - v * 180.0).toFixed(3);
  lonIn.value = (u * 360.0).toFixed(3);
  drawMoonMap();
}});
latIn.addEventListener("input", drawMoonMap);
lonIn.addEventListener("input", drawMoonMap);

// Build preset chips
const pinChips = document.getElementById("pinChips");
PINS.forEach(p => {{
  const btn = document.createElement("button");
  btn.className = "chip";
  btn.innerHTML = `${{p.name.split("—")[0].trim()}}<span class="tag">${{p.tag}}</span>`;
  btn.addEventListener("click", () => {{
    latIn.value = p.lat.toFixed(4);
    lonIn.value = p.lon.toFixed(4);
    drawMoonMap();
  }});
  pinChips.appendChild(btn);
}});

async function loadGallery() {{
  const res = await fetch("/api/outputs");
  const items = await res.json();
  const row = document.getElementById("galleryRow");
  row.innerHTML = "";
  items.forEach((it, idx) => {{
    const btn = document.createElement("button");
    btn.className = "gal-btn" + (idx === 0 ? " active" : "");
    btn.textContent = it.title;
    btn.addEventListener("click", () => {{
      row.querySelectorAll(".gal-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      viewerFrame.src = it.viewer_url;
      document.getElementById("activeViewerLabel").textContent = it.title;
    }});
    row.appendChild(btn);
    if (idx === 0 && !viewerFrame.src) {{
      viewerFrame.src = it.viewer_url;
      document.getElementById("activeViewerLabel").textContent = it.title;
    }}
  }});
}}

document.getElementById("probeBtn").addEventListener("click", async () => {{
  const lat = parseFloat(latIn.value), lon = parseFloat(lonIn.value);
  logBox.textContent = `Probing NASA PDS ODE coverage near (${{lat.toFixed(3)}}°, ${{lon.toFixed(3)}}°E)...`;
  try {{
    const res = await fetch(`/api/probe?lat=${{lat}}&lon=${{lon}}`);
    const d = await res.json();
    logBox.textContent = d.summary;
  }} catch (err) {{
    logBox.textContent = "Probe failed: " + err;
  }}
}});

const runBtn = document.getElementById("runBtn");
runBtn.addEventListener("click", async () => {{
  runBtn.disabled = true;
  dlRow.innerHTML = "";
  document.getElementById("statusBadge").textContent = "Running PyTorch 3D Reconstruction...";
  const payload = {{
    lat: parseFloat(latIn.value),
    lon: parseFloat(lonIn.value),
    mode: document.getElementById("modeSelect").value,
    size: parseInt(document.getElementById("sizeSelect").value, 10),
    steps: parseInt(document.getElementById("stepsInput").value, 10),
    ensemble_size: parseInt(document.getElementById("ensInput").value, 10),
    snap_nearest: document.getElementById("snapCheck").checked,
    fast_neural: document.getElementById("fastNeuralCheck").checked,
  }};
  const res = await fetch("/api/reconstruct", {{
    method: "POST",
    headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify(payload),
  }});
  const {{ job_id }} = await res.json();

  const poll = setInterval(async () => {{
    const jr = await fetch(`/api/jobs/${{job_id}}`);
    const job = await jr.json();
    logBox.textContent = job.logs.join("\\n");
    logBox.scrollTop = logBox.scrollHeight;
    if (job.status === "done") {{
      clearInterval(poll);
      runBtn.disabled = false;
      document.getElementById("statusBadge").textContent = "Completed · 3D Viewer Ready";
      const r = job.result;
      viewerFrame.src = r.viewer_url;
      document.getElementById("activeViewerLabel").textContent = `${{r.site_name}} (${{r.pixel_scale_m.toFixed(2)}} m/px)`;
      dlRow.innerHTML =
        `<a class="dl-btn" href="${{r.dem_url}}" download>⬇ DEM GeoTIFF</a>` +
        `<a class="dl-btn" href="${{r.unc_url}}" download>⬇ Uncertainty σ_z</a>` +
        `<a class="dl-btn" href="${{r.glb_url}}" download>⬇ 3D Mesh (.glb)</a>` +
        `<a class="dl-btn" href="${{r.viewer_url}}" target="_blank">↗ Open Fullscreen 3D</a>`;
      loadGallery();
    }} else if (job.status === "failed") {{
      clearInterval(poll);
      runBtn.disabled = false;
      document.getElementById("statusBadge").textContent = "Job Failed (see log)";
    }}
  }}, 1200);
}});

drawMoonMap();
loadGallery();
</script>
</body>
</html>
"""


def create_server(host: str = "127.0.0.1", port: int = 8765, work_dir: str | Path = ".") -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP server for LunarSFS Studio."""
    work_root = Path(work_dir).resolve()
    store = _JobStore(work_root)
    index_bytes = _build_app_html().encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_bytes)))
                self.end_headers()
                self.wfile.write(index_bytes)
                return

            if path == "/api/outputs":
                self._send_json(store.list_existing_outputs())
                return

            if path == "/api/probe":
                qs = urllib.parse.parse_qs(parsed.query)
                lat = float(qs.get("lat", ["20.1908"])[0])
                lon = float(qs.get("lon", ["30.7717"])[0]) % 360.0
                mode = resolve_reconstruction_mode(lat, "auto")
                if mode == "shadowcam":
                    summary = (
                        f"Coordinate ({lat:+.3f}°, {lon:.3f}°E) is in the South Pole PSR Zone (≤ −80°S).\n"
                        f"Auto-mode: KPLO ShadowCam 1+2-Bounce Macro-Wall Radiosity + NASA PGDA LOLA.\n"
                        f"Click 'Stream NASA & Reconstruct 3D' to fetch live ShadowCam COGs!"
                    )
                    self._send_json({"mode": mode, "summary": summary})
                    return
                try:
                    nearby = find_nearest_nac_pho_sites(lat, lon, max_results=4)
                    if nearby:
                        lines = [f"Auto-mode: NASA LRO LROC NAC_PHO Photometric Stereo near ({lat:+.3f}°, {lon:.3f}°E):"]
                        for s in nearby:
                            lines.append(
                                f"  • {s['pho_folder']}: ({s['lat_deg']:+.3f}°, {s['lon_deg']:.3f}°E) — "
                                f"{s['dist_km']:.1f} km away ({s['count']} overlapping views)"
                            )
                        summary = "\n".join(lines)
                    else:
                        summary = f"No LROC NAC_PHO stack within 8° of ({lat:+.3f}°, {lon:.3f}°E). Try clicking a gold preset pin!"
                except Exception as exc:
                    summary = f"Offline or NASA ODE unreachable ({exc}). You can still explore local cached sites below!"
                self._send_json({"mode": mode, "summary": summary})
                return

            if path.startswith("/api/jobs/"):
                jid = path.split("/")[-1]
                with store.lock:
                    job = store.jobs.get(jid)
                if job is None:
                    self._send_json({"error": "Job not found"}, status=404)
                else:
                    self._send_json(job)
                return

            if path.startswith("/outputs/"):
                rel = path[len("/outputs/") :]
                target = (work_root / "outputs" / rel).resolve()
                out_base = (work_root / "outputs").resolve()
                if not str(target).startswith(str(out_base)) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype = (
                    "text/html; charset=utf-8"
                    if target.suffix == ".html"
                    else "model/gltf-binary"
                    if target.suffix == ".glb"
                    else "image/tiff"
                    if target.suffix == ".tif"
                    else "application/octet-stream"
                )
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/reconstruct":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                jid = store.start_job(body)
                self._send_json({"job_id": jid})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def run_webapp(host: str = "127.0.0.1", port: int = 8765, work_dir: str | Path = ".") -> None:
    """Start LunarSFS Studio web application."""
    srv = create_server(host=host, port=port, work_dir=work_dir)
    print(f"LunarSFS Studio running at http://{host}:{port}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down LunarSFS Studio.")
    finally:
        srv.server_close()
