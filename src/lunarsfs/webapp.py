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
    {"key": "tycho_global", "name": "Tycho Crater Central Peak", "lat": -43.31, "lon": 348.64, "mode": "global", "tag": "Whole-Moon"},
    {"key": "copernicus_global", "name": "Copernicus Crater", "lat": 9.62, "lon": 339.92, "mode": "global", "tag": "Whole-Moon"},
    {"key": "tsiolkovskiy_global", "name": "Tsiolkovskiy (Farside)", "lat": -20.40, "lon": 129.10, "mode": "global", "tag": "Farside"},
    {"key": "orientale_global", "name": "Mare Orientale Basin", "lat": -19.40, "lon": 267.20, "mode": "global", "tag": "West Limb"},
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
                planet = str(params.get("planet", "moon")).strip().lower()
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
                if planet == "moon":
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
                        planet=planet,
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
    width: 100%; aspect-ratio: 16 / 10; display: block; border-radius: 10px;
    border: 1px solid var(--border); cursor: grab; background: radial-gradient(circle at 50% 45%, #111829 0%, #03050a 78%);
    touch-action: none;
  }}
  canvas#moonMap:active {{ cursor: grabbing; }}
  .globe-bar {{ display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }}
  .mini-btn {{
    background: #141d2e; color: #cbd5e1; border: 1px solid var(--border);
    border-radius: 7px; padding: 4px 9px; font-size: 11px; cursor: pointer; transition: 0.15s;
  }}
  .mini-btn:hover, .mini-btn.active {{ border-color: var(--cyan); color: #fff; background: #1a2942; }}
  .globe-wrap {{ position: relative; width: 100%; }}
  canvas#globeOverlay {{
    position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; border-radius: 10px;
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
        <span id="globeHeading">1. Spin Any of 18 Solar System Worlds &amp; Click Literally Anywhere</span>
        <span style="font-size:11.5px; color:#8b9cb6; font-weight:400;" id="coordReadout">20.19°N, 30.77°E</span>
      </h2>
      <div class="globe-bar">
        <button class="mini-btn active" id="btnPlanetMoon">🌕 Moon</button>
        <button class="mini-btn" id="btnPlanetMercury">☿ Mercury</button>
        <button class="mini-btn" id="btnPlanetMars">🔴 Mars</button>
        <select class="mini-btn" id="studioPlanetSelect" style="padding:4px 8px;cursor:pointer;">
          <optgroup label="Inner Worlds &amp; Mars Moon">
            <option value="moon">🌕 Moon</option>
            <option value="mercury">☿ Mercury</option>
            <option value="mars">🔴 Mars</option>
            <option value="phobos">🪨 Phobos</option>
          </optgroup>
          <optgroup label="Dwarf &amp; Protoplanets">
            <option value="ceres">☄️ 1 Ceres</option>
            <option value="vesta">🪨 4 Vesta</option>
            <option value="pluto">❄️ Pluto</option>
            <option value="charon">🌑 Charon</option>
          </optgroup>
          <optgroup label="Jupiter's Moons">
            <option value="europa">🧊 Europa</option>
            <option value="ganymede">🪐 Ganymede</option>
            <option value="callisto">🌑 Callisto</option>
            <option value="io">🌋 Io</option>
          </optgroup>
          <optgroup label="Saturn's Moons">
            <option value="enceladus">⛲ Enceladus</option>
            <option value="mimas">🛰️ Mimas</option>
            <option value="iapetus">☯️ Iapetus</option>
            <option value="rhea">⚪ Rhea</option>
            <option value="dione">❄️ Dione</option>
            <option value="tethys">🧊 Tethys</option>
          </optgroup>
        </select>
        <button class="mini-btn active" id="btnGlobe3d">🌐 3D Globe</button>
        <button class="mini-btn" id="btnMap2d">🗺 2D Flat Map</button>
        <button class="mini-btn" id="btnNearside">0°E</button>
        <button class="mini-btn" id="btnFarside">180°E</button>
        <button class="mini-btn" id="btnSouthPole">❄ Poles</button>
      </div>
      <div class="globe-wrap">
        <canvas id="moonMap" width="880" height="550"></canvas>
        <canvas id="globeOverlay" width="880" height="550"></canvas>
      </div>
      <div class="pin-chips" id="pinChips"></div>
    </div>

    <div class="card">
      <h2><span>2. Configure &amp; Reconstruct 3D</span></h2>
      <div class="form-grid">
        <label class="fld">Latitude (°N, −90..+90)<input id="latInput" type="number" step="0.001" min="-90" max="90" value="20.1908" /></label>
        <label class="fld">Longitude (°E, 0..360)<input id="lonInput" type="number" step="0.001" min="-180" max="360" value="30.7717" /></label>
        <label class="fld">Physics Mode
          <select id="modeSelect">
            <option value="auto" selected>Auto (Whole-Moon · ShadowCam / NAC / Global)</option>
            <option value="global">Virtual Whole-Moon (Kaguya TC + LOLA, ~2s anywhere!)</option>
            <option value="nac">LROC NAC Photometric Stereo (0.4–1.5 m/px)</option>
            <option value="shadowcam">ShadowCam Polar PSR Radiosity (2 m/px)</option>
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
const ovCanvas = document.getElementById("globeOverlay");
const ovCtx = ovCanvas.getContext("2d");
const latIn = document.getElementById("latInput");
const lonIn = document.getElementById("lonInput");
const logBox = document.getElementById("logBox");
const dlRow = document.getElementById("dlRow");
const viewerFrame = document.getElementById("viewerFrame");

// Real NASA/ESA/USGS global planetary textures across all 18 Solar System worlds
const PLANET_ASSETS = {{
  moon: {{
    name: "Moon",
    tex: "/assets/moon_wac_1024.jpg",
    pins: PINS,
    poleLat: -88, poleLon: 130,
  }},
  mercury: {{
    name: "Mercury",
    tex: "/assets/mercury_mdis_1024.jpg",
    pins: [
      {{ key: "caloris", name: "Caloris Basin Rim", lat: 30.5, lon: 189.8, tag: "MESSENGER" }},
      {{ key: "prokofiev", name: "Prokofiev Polar Ice", lat: 85.77, lon: 62.9, tag: "Polar Ice" }},
      {{ key: "rachmaninoff", name: "Rachmaninoff Basin", lat: 27.6, lon: 57.6, tag: "MESSENGER" }},
      {{ key: "rembrandt", name: "Rembrandt Basin", lat: -32.9, lon: 87.9, tag: "MESSENGER" }},
    ],
    poleLat: 84, poleLon: 63,
  }},
  mars: {{
    name: "Mars",
    tex: "/assets/mars_mdim_1024.jpg",
    pins: [
      {{ key: "jezero", name: "Jezero Crater (Perseverance)", lat: 18.44, lon: 77.45, tag: "THEMIS+MOLA" }},
      {{ key: "gale", name: "Gale Crater (Curiosity)", lat: -5.40, lon: 137.80, tag: "THEMIS+MOLA" }},
      {{ key: "olympus", name: "Olympus Mons Caldera", lat: 18.65, lon: 226.20, tag: "THEMIS+MOLA" }},
      {{ key: "valles", name: "Valles Marineris", lat: -13.40, lon: 299.20, tag: "THEMIS+MOLA" }},
      {{ key: "korolev", name: "Korolev Water-Ice Crater", lat: 72.80, lon: 164.50, tag: "Ice Crater" }},
    ],
    poleLat: 73, poleLon: 164,
  }},
  phobos: {{
    name: "Phobos",
    tex: "/assets/phobos_1024.jpg",
    pins: [
      {{ key: "stickney", name: "Stickney Crater", lat: 1.0, lon: 311.0, tag: "HRSC DEM" }},
      {{ key: "kepler", name: "Kepler Dorsum", lat: -45.0, lon: 355.0, tag: "HRSC DEM" }},
    ],
    poleLat: -45, poleLon: 355,
  }},
  ceres: {{
    name: "1 Ceres",
    tex: "/assets/ceres_1024.jpg",
    pins: [
      {{ key: "occator", name: "Occator (Cerealia Facula)", lat: 19.82, lon: 239.33, tag: "Dawn DTM" }},
      {{ key: "ahuna", name: "Ahuna Mons Cryovolcano", lat: -10.48, lon: 316.20, tag: "Dawn DTM" }},
    ],
    poleLat: 20, poleLon: 239,
  }},
  vesta: {{
    name: "4 Vesta",
    tex: "/assets/vesta_1024.jpg",
    pins: [
      {{ key: "rheasilvia", name: "Rheasilvia 22 km Peak", lat: -71.90, lon: 86.30, tag: "Dawn DTM" }},
      {{ key: "marcia", name: "Marcia Crater", lat: 8.98, lon: 339.55, tag: "Dawn DTM" }},
    ],
    poleLat: -72, poleLon: 86,
  }},
  pluto: {{
    name: "Pluto",
    tex: "/assets/pluto_1024.jpg",
    pins: [
      {{ key: "sputnik", name: "Sputnik Planitia Heart", lat: 25.0, lon: 175.0, tag: "New Horizons" }},
      {{ key: "wright", name: "Wright Mons Cryovolcano", lat: -21.4, lon: 172.8, tag: "New Horizons" }},
    ],
    poleLat: 25, poleLon: 175,
  }},
  charon: {{
    name: "Charon",
    tex: "/assets/charon_1024.jpg",
    pins: [
      {{ key: "serenity", name: "Serenity Chasma", lat: 12.0, lon: 12.0, tag: "New Horizons" }},
      {{ key: "mordor", name: "Mordor Macula", lat: 65.0, lon: 18.0, tag: "New Horizons" }},
    ],
    poleLat: 65, poleLon: 18,
  }},
  europa: {{
    name: "Europa",
    tex: "/assets/europa_1024.jpg",
    pins: [
      {{ key: "conamara", name: "Conamara Chaos", lat: 9.7, lon: 87.3, tag: "Galileo SFS" }},
      {{ key: "pwyll", name: "Pwyll Ray Crater", lat: -25.2, lon: 88.6, tag: "Galileo SFS" }},
    ],
    poleLat: 10, poleLon: 87,
  }},
  ganymede: {{
    name: "Ganymede",
    tex: "/assets/ganymede_1024.jpg",
    pins: [
      {{ key: "galileo", name: "Galileo Regio", lat: 47.0, lon: 230.0, tag: "Galileo SFS" }},
      {{ key: "uruk", name: "Uruk Sulcus", lat: 0.8, lon: 199.7, tag: "Galileo SFS" }},
    ],
    poleLat: 47, poleLon: 230,
  }},
  callisto: {{
    name: "Callisto",
    tex: "/assets/callisto_1024.jpg",
    pins: [
      {{ key: "valhalla", name: "Valhalla Basin", lat: 14.7, lon: 304.0, tag: "Galileo SFS" }},
      {{ key: "asgard", name: "Asgard Basin", lat: 32.2, lon: 220.1, tag: "Galileo SFS" }},
    ],
    poleLat: 15, poleLon: 304,
  }},
  io: {{
    name: "Io",
    tex: "/assets/io_1024.jpg",
    pins: [
      {{ key: "loki", name: "Loki Patera Lava Lake", lat: 13.0, lon: 51.2, tag: "Volcanic SFS" }},
      {{ key: "tvashtar", name: "Tvashtar Paterae", lat: 62.8, lon: 236.5, tag: "Volcanic SFS" }},
    ],
    poleLat: 63, poleLon: 236,
  }},
  enceladus: {{
    name: "Enceladus",
    tex: "/assets/enceladus_1024.jpg",
    pins: [
      {{ key: "damascus", name: "Damascus Sulcus Tiger Stripe", lat: -80.5, lon: 74.0, tag: "Cassini DEM" }},
      {{ key: "baghdad", name: "Baghdad Sulcus Plume Rift", lat: -84.5, lon: 330.0, tag: "Cassini DEM" }},
    ],
    poleLat: -82, poleLon: 74,
  }},
  mimas: {{
    name: "Mimas",
    tex: "/assets/mimas_1024.jpg",
    pins: [
      {{ key: "herschel", name: "Herschel (Death Star)", lat: -1.4, lon: 248.2, tag: "Cassini SFS" }},
    ],
    poleLat: -1, poleLon: 248,
  }},
  iapetus: {{
    name: "Iapetus",
    tex: "/assets/iapetus_1024.jpg",
    pins: [
      {{ key: "ridge", name: "Equatorial Mountain Ridge", lat: 0.0, lon: 180.0, tag: "Cassini SFS" }},
    ],
    poleLat: 0, poleLon: 180,
  }},
  rhea: {{
    name: "Rhea",
    tex: "/assets/rhea_1024.jpg",
    pins: [
      {{ key: "tirawa", name: "Tirawa Basin", lat: 34.2, lon: 208.3, tag: "Cassini SFS" }},
    ],
    poleLat: 34, poleLon: 208,
  }},
  dione: {{
    name: "Dione",
    tex: "/assets/dione_1024.jpg",
    pins: [
      {{ key: "aeneas", name: "Aeneas Crater", lat: 25.9, lon: 313.7, tag: "Cassini SFS" }},
    ],
    poleLat: 26, poleLon: 314,
  }},
  tethys: {{
    name: "Tethys",
    tex: "/assets/tethys_1024.jpg",
    pins: [
      {{ key: "odysseus", name: "Odysseus 450 km Basin", lat: 32.8, lon: 231.1, tag: "Cassini SFS" }},
    ],
    poleLat: 33, poleLon: 231,
  }},
}};
let activePlanet = "moon";
let activePins = PINS;
const moonTexImg = new Image();
let texReady = false;
let globeMode = true;
// Globe orientation: viewLon (deg East facing camera), viewLat (deg North facing camera)
let viewLon = 25.0, viewLat = 12.0;

// WebGL2 3D Moon Globe renderer
const gl = mapCanvas.getContext("webgl2", {{ antialias: true }});
let globeProg = null, globeVao = null, globeIdxCount = 0, globeTex = null;

if (gl) {{
  const vs = `#version 300 es
  precision highp float;
  in vec3 a_pos;
  in vec2 a_uv;
  uniform mat3 u_rot;
  uniform float u_aspect;
  out vec2 v_uv;
  out vec3 v_nrm;
  void main() {{
    vec3 p = u_rot * a_pos;
    v_nrm = p;
    v_uv = a_uv;
    float r = 0.86;
    gl_Position = vec4((p.x * r) / u_aspect, p.y * r, -p.z * 0.5, 1.0);
  }}`;
  const fs = `#version 300 es
  precision highp float;
  uniform sampler2D u_tex;
  uniform int u_hasTex;
  in vec2 v_uv;
  in vec3 v_nrm;
  out vec4 outColor;
  void main() {{
    vec3 n = normalize(v_nrm);
    vec3 light = normalize(vec3(0.45, 0.25, 0.85));
    float diff = 0.28 + 0.78 * max(dot(n, light), 0.0);
    vec3 alb = u_hasTex == 1 ? texture(u_tex, v_uv).rgb : vec3(0.55);
    // Subtle icy cyan tint for South Pole PSR cap (v_uv.y > 0.944 -> lat < -80 deg)
    if (v_uv.y > 0.944) alb = mix(alb, vec3(0.32, 0.78, 0.98), 0.32);
    float rim = pow(1.0 - max(n.z, 0.0), 3.0) * 0.16;
    outColor = vec4(alb * diff + vec3(0.18, 0.35, 0.65) * rim, 1.0);
  }}`;
  const comp = (t, src) => {{
    const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); return s;
  }};
  globeProg = gl.createProgram();
  gl.attachShader(globeProg, comp(gl.VERTEX_SHADER, vs));
  gl.attachShader(globeProg, comp(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(globeProg);

  const nLat = 48, nLon = 72;
  const vData = [], iData = [];
  for (let i = 0; i <= nLat; i++) {{
    const v = i / nLat;
    const lat = (0.5 - v) * Math.PI;
    const cl = Math.cos(lat), sl = Math.sin(lat);
    for (let j = 0; j <= nLon; j++) {{
      const u = j / nLon;
      // USGS LROC_WAC BBOX=-180..+180: u=0 is -180E, u=0.5 is 0E (Nearside), u=1 is +180E
      const lon = (u - 0.5) * 2.0 * Math.PI;
      const x = cl * Math.sin(lon);
      const y = sl;
      const z = cl * Math.cos(lon);
      vData.push(x, y, z, u, v);
    }}
  }}
  for (let i = 0; i < nLat; i++) {{
    for (let j = 0; j < nLon; j++) {{
      const a = i * (nLon + 1) + j, b = a + 1, c = a + (nLon + 1), d = c + 1;
      iData.push(a, c, b, b, c, d);
    }}
  }}
  globeIdxCount = iData.length;
  globeVao = gl.createVertexArray();
  gl.bindVertexArray(globeVao);
  const vb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vData), gl.STATIC_DRAW);
  const lp = gl.getAttribLocation(globeProg, "a_pos"), lu = gl.getAttribLocation(globeProg, "a_uv");
  gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 20, 0);
  gl.enableVertexAttribArray(lu); gl.vertexAttribPointer(lu, 2, gl.FLOAT, false, 20, 12);
  const ib = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(iData), gl.STATIC_DRAW);

  globeTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, globeTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}}

function globeRotMat() {{
  // Rotate Moon so (viewLat, viewLon) faces +Z camera
  const yaw = -viewLon * Math.PI / 180.0;
  const pitch = viewLat * Math.PI / 180.0;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  // R_x(pitch) * R_y(yaw), column-major for WebGL
  return [
    cy,         sp * sy,   -cp * sy,
    0,          cp,        sp,
    sy,         -sp * cy,  cp * cy,
  ];
}}
function latLonToVec3(latDeg, lonDeg) {{
  const la = latDeg * Math.PI / 180.0, lo = lonDeg * Math.PI / 180.0;
  const cl = Math.cos(la);
  return [cl * Math.sin(lo), Math.sin(la), cl * Math.cos(lo)];
}}
function mulMat3Vec(m, v) {{
  return [
    m[0]*v[0] + m[3]*v[1] + m[6]*v[2],
    m[1]*v[0] + m[4]*v[1] + m[7]*v[2],
    m[2]*v[0] + m[5]*v[1] + m[8]*v[2],
  ];
}}
function mulMat3TVec(m, v) {{
  return [
    m[0]*v[0] + m[1]*v[1] + m[2]*v[2],
    m[3]*v[0] + m[4]*v[1] + m[5]*v[2],
    m[6]*v[0] + m[7]*v[1] + m[8]*v[2],
  ];
}}

function drawMoonMap() {{
  const W = ovCanvas.width, H = ovCanvas.height;
  ovCtx.clearRect(0, 0, W, H);
  const lat = parseFloat(latIn.value) || 0;
  const lon = ((parseFloat(lonIn.value) || 0) % 360 + 360) % 360;
  const hemi = (lon <= 90 || lon >= 270) ? "Nearside" : "Farside";
  const zTag = lat <= -80 ? "ShadowCam PSR" : `${{hemi}} · Whole-Moon`;
  document.getElementById("coordReadout").textContent =
    `${{Math.abs(lat).toFixed(3)}}°${{lat >= 0 ? "N" : "S"}}, ${{lon.toFixed(3)}}°E (${{zTag}})`;

  if (globeMode && gl && globeProg) {{
    gl.viewport(0, 0, mapCanvas.width, mapCanvas.height);
    gl.clearColor(0.02, 0.03, 0.06, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(globeProg);
    const rot = globeRotMat();
    const aspect = mapCanvas.width / mapCanvas.height;
    gl.uniformMatrix3fv(gl.getUniformLocation(globeProg, "u_rot"), false, new Float32Array(rot));
    gl.uniform1f(gl.getUniformLocation(globeProg, "u_aspect"), aspect);
    gl.uniform1i(gl.getUniformLocation(globeProg, "u_hasTex"), texReady ? 1 : 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, globeTex);
    gl.uniform1i(gl.getUniformLocation(globeProg, "u_tex"), 0);
    gl.bindVertexArray(globeVao);
    gl.drawElements(gl.TRIANGLES, globeIdxCount, gl.UNSIGNED_INT, 0);

    // Project 3D pins & target reticle onto overlay canvas
    const rNdc = 0.86;
    function projSphere(la, lo) {{
      const p = mulMat3Vec(rot, latLonToVec3(la, lo));
      if (p[2] < 0.04) return null;
      const sx = ((p[0] * rNdc / aspect) * 0.5 + 0.5) * W;
      const sy = (0.5 - (p[1] * rNdc) * 0.5) * H;
      return [sx, sy, p[2]];
    }}

    ovCtx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (const p of activePins) {{
      const sc = projSphere(p.lat, p.lon);
      if (!sc) continue;
      ovCtx.fillStyle = p.lat <= -80 ? "#38bdf8" : (p.mode === "global" ? "#a78bfa" : "#f6c453");
      ovCtx.beginPath(); ovCtx.arc(sc[0], sc[1], 4.8, 0, Math.PI * 2); ovCtx.fill();
      ovCtx.strokeStyle = "#060b14"; ovCtx.lineWidth = 1.5; ovCtx.stroke();
      if (sc[2] > 0.55) {{
        ovCtx.fillStyle = "rgba(233, 239, 248, 0.82)";
        ovCtx.fillText(p.name.split("—")[0].split("(")[0].trim(), sc[0] + 7, sc[1] + 4);
      }}
    }}

    const tc = projSphere(lat, lon);
    if (tc) {{
      ovCtx.strokeStyle = "#3fb950"; ovCtx.lineWidth = 2.2;
      ovCtx.beginPath(); ovCtx.arc(tc[0], tc[1], 12, 0, Math.PI * 2); ovCtx.stroke();
      ovCtx.beginPath();
      ovCtx.moveTo(tc[0] - 18, tc[1]); ovCtx.lineTo(tc[0] + 18, tc[1]);
      ovCtx.moveTo(tc[0], tc[1] - 18); ovCtx.lineTo(tc[0], tc[1] + 18);
      ovCtx.stroke();
    }}
    ovCtx.fillStyle = "rgba(158, 203, 255, 0.78)";
    ovCtx.fillText("Drag to spin 3D Moon · Click anywhere on surface to target", 12, H - 12);
    return;
  }}

  // 2D Equirectangular Flat Map fallback / toggle (real NASA LROC WAC image!)
  if (gl) {{ gl.clearColor(0.03, 0.05, 0.09, 1.0); gl.clear(gl.COLOR_BUFFER_BIT); }}
  if (texReady) {{
    ovCtx.drawImage(moonTexImg, 0, 0, W, H);
  }} else {{
    ovCtx.fillStyle = "#0d1320"; ovCtx.fillRect(0, 0, W, H);
  }}
  ovCtx.strokeStyle = "rgba(148, 175, 215, 0.25)"; ovCtx.lineWidth = 1;
  ovCtx.font = "11px ui-monospace, monospace"; ovCtx.fillStyle = "rgba(215, 232, 255, 0.8)";
  for (let la = -60; la <= 60; la += 30) {{
    const y = ((90 - la) / 180) * H;
    ovCtx.beginPath(); ovCtx.moveTo(0, y); ovCtx.lineTo(W, y); ovCtx.stroke();
    ovCtx.fillText(`${{la >= 0 ? "+" : ""}}${{la}}°`, 6, y - 3);
  }}
  const y80 = ((90 + 80) / 180) * H;
  ovCtx.save(); ovCtx.setLineDash([5, 4]); ovCtx.strokeStyle = "#38bdf8";
  ovCtx.beginPath(); ovCtx.moveTo(0, y80); ovCtx.lineTo(W, y80); ovCtx.stroke(); ovCtx.restore();
  function lonToX2d(lo) {{
    const l180 = ((lo % 360) + 540) % 360 - 180;
    return ((l180 + 180) / 360) * W;
  }}
  for (const p of activePins) {{
    const px = lonToX2d(p.lon), py = ((90 - p.lat) / 180) * H;
    ovCtx.fillStyle = p.lat <= -80 ? "#38bdf8" : (p.mode === "global" ? "#a78bfa" : "#f6c453");
    ovCtx.beginPath(); ovCtx.arc(px, py, 4.5, 0, Math.PI * 2); ovCtx.fill();
  }}
  const cx = lonToX2d(lon), cy = ((90 - lat) / 180) * H;
  ovCtx.strokeStyle = "#3fb950"; ovCtx.lineWidth = 2.2;
  ovCtx.beginPath(); ovCtx.arc(cx, cy, 11, 0, Math.PI * 2); ovCtx.stroke();
  ovCtx.beginPath(); ovCtx.moveTo(cx - 17, cy); ovCtx.lineTo(cx + 17, cy); ovCtx.moveTo(cx, cy - 17); ovCtx.lineTo(cx, cy + 17); ovCtx.stroke();
}}

moonTexImg.onload = () => {{
  texReady = true;
  if (gl && globeTex) {{
    gl.bindTexture(gl.TEXTURE_2D, globeTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, moonTexImg);
  }}
  drawMoonMap();
}};
moonTexImg.src = "/assets/moon_wac_1024.jpg";

// Drag to spin 3D Moon Globe; short click picks exact (lat, lon) via ray-sphere intersection!
let gDrag = false, gDownX = 0, gDownY = 0, gLastX = 0, gLastY = 0;
mapCanvas.addEventListener("pointerdown", e => {{
  gDownX = gLastX = e.clientX; gDownY = gLastY = e.clientY;
  if (globeMode) {{ gDrag = true; mapCanvas.setPointerCapture(e.pointerId); }}
}});
mapCanvas.addEventListener("pointermove", e => {{
  if (!gDrag || !globeMode) return;
  const dx = e.clientX - gLastX, dy = e.clientY - gLastY;
  gLastX = e.clientX; gLastY = e.clientY;
  viewLon = (viewLon - dx * 0.35 + 360) % 360;
  viewLat = Math.max(-89.5, Math.min(89.5, viewLat + dy * 0.35));
  drawMoonMap();
}});
mapCanvas.addEventListener("pointerup", e => {{
  const moved = Math.hypot(e.clientX - gDownX, e.clientY - gDownY);
  gDrag = false;
  if (moved >= 6) return;
  const rect = mapCanvas.getBoundingClientRect();
  if (!globeMode) {{
    const u = (e.clientX - rect.left) / rect.width;
    const v = (e.clientY - rect.top) / rect.height;
    latIn.value = (90.0 - v * 180.0).toFixed(3);
    lonIn.value = (((u * 360.0 - 180.0) + 360.0) % 360.0).toFixed(3);
    drawMoonMap();
    return;
  }}
  // Exact ray-sphere intersection on the 3D Moon Globe
  const ndcX = ((e.clientX - rect.left) / rect.width) * 2.0 - 1.0;
  const ndcY = 1.0 - ((e.clientY - rect.top) / rect.height) * 2.0;
  const aspect = rect.width / rect.height;
  const sx = (ndcX * aspect) / 0.86;
  const sy = ndcY / 0.86;
  const r2 = sx * sx + sy * sy;
  if (r2 <= 1.0) {{
    const sz = Math.sqrt(1.0 - r2);
    const localP = mulMat3TVec(globeRotMat(), [sx, sy, sz]);
    const hitLat = Math.asin(Math.max(-1, Math.min(1, localP[1]))) * 180.0 / Math.PI;
    const hitLon = (Math.atan2(localP[0], localP[2]) * 180.0 / Math.PI + 360.0) % 360.0;
    latIn.value = hitLat.toFixed(3);
    lonIn.value = hitLon.toFixed(3);
    drawMoonMap();
  }}
}});

document.getElementById("btnGlobe3d").addEventListener("click", () => {{
  globeMode = true;
  document.getElementById("btnGlobe3d").classList.add("active");
  document.getElementById("btnMap2d").classList.remove("active");
  drawMoonMap();
}});
document.getElementById("btnMap2d").addEventListener("click", () => {{
  globeMode = false;
  document.getElementById("btnMap2d").classList.add("active");
  document.getElementById("btnGlobe3d").classList.remove("active");
  drawMoonMap();
}});
document.getElementById("btnNearside").addEventListener("click", () => {{ globeMode = true; viewLon = 0; viewLat = 0; drawMoonMap(); }});
document.getElementById("btnFarside").addEventListener("click", () => {{ globeMode = true; viewLon = 180; viewLat = 0; drawMoonMap(); }});
document.getElementById("btnSouthPole").addEventListener("click", () => {{
  globeMode = true;
  const pa = PLANET_ASSETS[activePlanet] || PLANET_ASSETS.moon;
  viewLon = pa.poleLon; viewLat = pa.poleLat; drawMoonMap();
}});

function rebuildPinChips() {{
  const pinChips = document.getElementById("pinChips");
  pinChips.innerHTML = "";
  activePins.forEach(p => {{
    const btn = document.createElement("button");
    btn.className = "chip";
    btn.innerHTML = `${{p.name.split("—")[0].trim()}}<span class="tag">${{p.tag}}</span>`;
    btn.addEventListener("click", () => {{
      latIn.value = p.lat.toFixed(4);
      lonIn.value = p.lon.toFixed(4);
      viewLon = ((p.lon % 360) + 360) % 360;
      viewLat = Math.max(-88, Math.min(88, p.lat));
      drawMoonMap();
    }});
    pinChips.appendChild(btn);
  }});
}}

function selectStudioPlanet(pkey) {{
  if (!PLANET_ASSETS[pkey]) return;
  activePlanet = pkey;
  const pa = PLANET_ASSETS[pkey];
  activePins = pa.pins;
  document.getElementById("btnPlanetMoon").classList.toggle("active", pkey === "moon");
  document.getElementById("btnPlanetMercury").classList.toggle("active", pkey === "mercury");
  document.getElementById("btnPlanetMars").classList.toggle("active", pkey === "mars");
  const stSel = document.getElementById("studioPlanetSelect");
  if (stSel && stSel.value !== pkey) stSel.value = pkey;
  texReady = false;
  moonTexImg.src = pa.tex;
  if (activePins.length > 0) {{
    latIn.value = activePins[0].lat.toFixed(4);
    lonIn.value = activePins[0].lon.toFixed(4);
    viewLon = ((activePins[0].lon % 360) + 360) % 360;
    viewLat = Math.max(-85, Math.min(85, activePins[0].lat));
  }}
  rebuildPinChips();
  drawMoonMap();
}}
document.getElementById("btnPlanetMoon").addEventListener("click", () => selectStudioPlanet("moon"));
document.getElementById("btnPlanetMercury").addEventListener("click", () => selectStudioPlanet("mercury"));
document.getElementById("btnPlanetMars").addEventListener("click", () => selectStudioPlanet("mars"));
const studioPlanetSelect = document.getElementById("studioPlanetSelect");
if (studioPlanetSelect) studioPlanetSelect.addEventListener("change", (e) => selectStudioPlanet(e.target.value));

latIn.addEventListener("input", drawMoonMap);
lonIn.addEventListener("input", drawMoonMap);
rebuildPinChips();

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
    const res = await fetch(`/api/probe?planet=${{activePlanet}}&lat=${{lat}}&lon=${{lon}}`);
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
    planet: activePlanet,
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

            if path.startswith("/assets/") and path.endswith(".jpg") and "/" not in path[8:]:
                fname = path[8:]
                tex_path = Path(__file__).resolve().parent / "assets" / fname
                if tex_path.is_file():
                    raw = tex_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if path == "/api/outputs":
                self._send_json(store.list_existing_outputs())
                return

            if path == "/api/ode":
                qs = urllib.parse.parse_qs(parsed.query)
                lat = float(qs.get("lat", ["-43.31"])[0])
                lon = float(qs.get("lon", ["348.64"])[0]) % 360.0
                from lunarsfs.data.ode import query_ode_lunar_coverage

                cov = query_ode_lunar_coverage(lat, lon, radius_deg=0.05, max_nac=12, timeout=8)
                self._send_json(cov.to_dict())
                return

            if path == "/api/probe":
                qs = urllib.parse.parse_qs(parsed.query)
                planet = qs.get("planet", ["moon"])[0].strip().lower()
                lat = float(qs.get("lat", ["20.1908"])[0])
                lon = float(qs.get("lon", ["30.7717"])[0]) % 360.0
                if planet != "moon":
                    from lunarsfs.data.global_planet import PLANET_GLOBAL_SPECS

                    spec_p = PLANET_GLOBAL_SPECS.get(planet, {})
                    ode_line = ""
                    ode_p = None
                    if planet in ("mercury", "mars"):
                        from lunarsfs.data.ode import query_ode_planetary_coverage

                        ode_p = query_ode_planetary_coverage(planet, lat, lon, radius_deg=0.12, timeout=8)
                        ode_line = f"\nNASA ODE Archive: {ode_p.get('summary')}"
                    summary = (
                        f"100% Covered via Virtual Whole-{planet.title()} Engine at ({lat:+.3f}°, {lon:.3f}°E)!\n"
                        f"Elevation Prior: {spec_p.get('dem_label', 'Global SFS')} · Imagery: {spec_p.get('primary_layer', ('', 'USGS'))[1]}{ode_line}\n"
                        f"Click 'Stream NASA & Reconstruct 3D' to reconstruct on demand (~1.5 s)!"
                    )
                    self._send_json({"mode": "global", "planet": planet, "summary": summary, "ode": ode_p})
                    return
                mode = resolve_reconstruction_mode(lat, "auto")
                from lunarsfs.data.ode import query_ode_lunar_coverage

                ode_cov = query_ode_lunar_coverage(lat, lon, radius_deg=0.05, max_nac=12, timeout=8)
                ode_line = f"NASA ODE Sub-Meter Archive: {ode_cov.summary_line()}"
                if mode == "shadowcam":
                    summary = (
                        f"Coordinate ({lat:+.3f}°, {lon:.3f}°E) is in the South Pole PSR Zone (≤ −80°S).\n"
                        f"Auto-mode: KPLO ShadowCam 1+2-Bounce Macro-Wall Radiosity + NASA PGDA LOLA.\n"
                        f"{ode_line}\n"
                        f"Click 'Stream NASA & Reconstruct 3D' to fetch live ShadowCam COGs!"
                    )
                    self._send_json({"mode": mode, "summary": summary, "ode": ode_cov.to_dict()})
                    return
                try:
                    nearby = find_nearest_nac_pho_sites(lat, lon, max_results=4)
                    if nearby:
                        lines = [
                            f"Auto-mode: NASA LRO LROC NAC_PHO Photometric Stereo near ({lat:+.3f}°, {lon:.3f}°E):",
                            ode_line,
                        ]
                        for s in nearby:
                            lines.append(
                                f"  • {s['pho_folder']}: ({s['lat_deg']:+.3f}°, {s['lon_deg']:.3f}°E) — "
                                f"{s['dist_km']:.1f} km away ({s['count']} overlapping views)"
                            )
                        summary = "\n".join(lines)
                    else:
                        summary = (
                            f"100% Covered via Multi-View Virtual Whole-Moon Engine at ({lat:+.3f}°, {lon:.3f}°E)!\n"
                            f"Streams JAXA Kaguya TC Ortho + NASA LROC WAC + Lunar Orbiter + Clementine 750nm Albedo + LOLA (~2–3 s).\n"
                            f"{ode_line}"
                        )
                except Exception as exc:
                    summary = (
                        f"Multi-View Virtual Whole-Moon ready at ({lat:+.3f}°, {lon:.3f}°E).\n"
                        f"{ode_line}\n(Nearby NAC_PHO catalog lookup note: {exc})"
                    )
                self._send_json({"mode": mode, "summary": summary, "ode": ode_cov.to_dict()})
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
