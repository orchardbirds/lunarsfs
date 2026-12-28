"""Standalone interactive HTML/WebGL2 3D Lunar Relighting, Rover Planner & Solar Viewer.

Generates a single zero-dependency .html file that runs a GPU McEwen Lunar-Lambert +
ray-marched cast-shadow fragment shader on a 3D displaced lunar terrain mesh (with 2D
top-down toggle) in any browser. Features:
  - True 3D interactive orbit/tilt/pan/zoom + cutaway lunar pedestal
  - Real-time GPU Sun relighting, elevation, albedo, uncertainty σ_z, Artemis slope hazard,
    and Lunar Day Solar Illumination % ("Peaks of Eternal Light") layers
  - Uncertainty-aware Artemis Rover A* Path Planner (click Start -> Goal on the 3D mesh,
    animated 3D rover traversal, and interactive Elevation/Slope/Solar profile chart)
  - 3D-projected clickable landmark pins with callout cards
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch


def _encode_uint16_field(arr: np.ndarray) -> tuple[str, float, float]:
    """Quantize a 2D float array to uint16 base64 for compact, lossless-grade browser transfer."""
    arr = np.asarray(arr, dtype=np.float32)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    span = max(vmax - vmin, 1e-6)
    norm = np.clip((arr - vmin) / span, 0.0, 1.0)
    q = np.round(norm * 65535.0).astype("<u2")
    return base64.b64encode(q.tobytes()).decode("ascii"), vmin, vmax


def export_interactive_viewer(
    height: torch.Tensor | np.ndarray,
    albedo: torch.Tensor | np.ndarray,
    out_path: str | Path,
    pixel_scale: float = 0.5,
    uncertainty: torch.Tensor | np.ndarray | None = None,
    hazard_score: torch.Tensor | np.ndarray | None = None,
    title: str = "LunarSFS Interactive 3D Lunar Viewer",
    subtitle: str = "Real-time GPU McEwen Lunar-Lambert BRDF · 3D Orbit · Artemis Rover Path Planner",
    landmarks: list[dict[str, object]] | None = None,
    rover_mission: dict[str, object] | None = None,
) -> Path:
    """Write a standalone single-site 3D interactive WebGL2 relighting & rover-planning HTML file."""
    h_np = (
        height.detach().cpu().numpy().astype(np.float32)
        if isinstance(height, torch.Tensor)
        else np.asarray(height, dtype=np.float32)
    )
    H, W = h_np.shape
    span_w = W * float(pixel_scale)
    span_h = H * float(pixel_scale)
    metrics_line = (
        f"{W}×{H} px · {float(pixel_scale):.2f} m/px · "
        f"{span_w:.0f} m × {span_h:.0f} m"
    )
    site = {
        "key": "single_site",
        "title": title,
        "badge": f"{float(pixel_scale):.2f} m/px",
        "description": subtitle,
        "metrics_line": metrics_line,
        "height": height,
        "albedo": albedo,
        "uncertainty": uncertainty,
        "hazard_score": hazard_score,
        "pixel_scale": float(pixel_scale),
        "default_az": 135.0,
        "default_el": 20.0,
        "default_exag": 1.6,
        "landmarks": landmarks or [],
        "rover_mission": rover_mission
        or {
            "start": [round(span_w * 0.18, 1), round(span_h * 0.22, 1)],
            "goal": [round(span_w * 0.82, 1), round(span_h * 0.78, 1)],
        },
    }
    return export_multisite_demo(
        [site],
        out_path=out_path,
        page_title=title,
        page_subtitle=subtitle,
        show_showcase_footer=False,
    )


def export_multisite_demo(
    sites: list[dict[str, object]],
    out_path: str | Path,
    page_title: str = "LunarSFS — Turning Moon Shadows into 3D",
    page_subtitle: str = "Real NASA ShadowCam & LROC NAC Photometric Stereo · Live 3D WebGL2 & Rover Mission Planner",
    show_showcase_footer: bool = True,
) -> Path:
    """Export a single- or multi-site interactive 3D + 2D WebGL2 lunar mission showcase.

    Each entry in `sites` should contain:
      - key, title, badge, description, metrics_line
      - height (2D ndarray/Tensor), albedo (2D), pixel_scale (float)
      - optional: uncertainty (2D), hazard_score (2D), default_az (float), default_el (float),
        default_exag (float), landmarks (list of {name, detail, east_m, south_m}),
        rover_mission ({start: [east_m, south_m], goal: [east_m, south_m], max_slope_deg?: float})
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoded_sites: list[dict[str, object]] = []
    for s in sites:
        h_raw = s["height"]
        a_raw = s["albedo"]
        scale = float(s["pixel_scale"])
        h_np = (
            h_raw.detach().cpu().numpy().astype(np.float32)
            if isinstance(h_raw, torch.Tensor)
            else np.asarray(h_raw, dtype=np.float32)
        )
        a_np = (
            a_raw.detach().cpu().numpy().astype(np.float32)
            if isinstance(a_raw, torch.Tensor)
            else np.asarray(a_raw, dtype=np.float32)
        )
        H, W = h_np.shape

        u_raw = s.get("uncertainty")
        if u_raw is not None:
            u_np = (
                u_raw.detach().cpu().numpy().astype(np.float32)
                if isinstance(u_raw, torch.Tensor)
                else np.asarray(u_raw, dtype=np.float32)
            )
        else:
            u_np = np.zeros_like(h_np)

        hz_raw = s.get("hazard_score")
        if hz_raw is not None:
            hz_np = (
                hz_raw.detach().cpu().numpy().astype(np.float32)
                if isinstance(hz_raw, torch.Tensor)
                else np.asarray(hz_raw, dtype=np.float32)
            )
        else:
            gy, gx = np.gradient(h_np, scale)
            hz_np = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)

        h_b64, h_min, h_max = _encode_uint16_field(h_np)
        a_b64, a_min, a_max = _encode_uint16_field(a_np)
        u_b64, u_min, u_max = _encode_uint16_field(u_np)
        hz_b64, hz_min, hz_max = _encode_uint16_field(hz_np)

        span_w = W * scale
        span_h = H * scale
        default_mission = s.get("rover_mission") or {
            "start": [round(span_w * 0.16, 1), round(span_h * 0.20, 1)],
            "goal": [round(span_w * 0.84, 1), round(span_h * 0.80, 1)],
            "max_slope_deg": 15.0,
        }

        encoded_sites.append(
            {
                "key": str(s["key"]),
                "title": str(s["title"]),
                "badge": str(s.get("badge", "NASA LROC NAC")),
                "description": str(s.get("description", "")),
                "metricsLine": str(s.get("metrics_line", "")),
                "defaultAz": float(s.get("default_az", 255.0)),
                "defaultEl": float(s.get("default_el", 18.0)),
                "defaultExag": float(s.get("default_exag", 1.8)),
                "landmarks": list(s.get("landmarks", [])),
                "roverMission": default_mission,
                "H": int(H),
                "W": int(W),
                "pixelScale": scale,
                "h": {"b64": h_b64, "min": h_min, "max": h_max},
                "a": {"b64": a_b64, "min": a_min, "max": a_max},
                "u": {"b64": u_b64, "min": u_min, "max": u_max},
                "hz": {"b64": hz_b64, "min": hz_min, "max": hz_max},
            }
        )

    site_pills_block = ""
    if len(encoded_sites) > 1:
        site_buttons_html = "\n".join(
            f'<button class="site-pill{" active" if i == 0 else ""}" data-idx="{i}">{s["title"]}</button>'
            for i, s in enumerate(encoded_sites)
        )
        site_pills_block = f'<div class="pills" id="sitePills">\n      {site_buttons_html}\n    </div>'

    footer_html = ""
    if show_showcase_footer:
        footer_html = """
  <div class="cards">
    <div class="card">
      <h3>Real NASA ShadowCam PSR</h3>
      <p>Two-scale 28 km Shackleton Crater wall 1-bounce radiosity recovers 2 m/px craters inside 100% permanent shadow (HF r: 0.59 → 0.72 on unseen ShadowCam passes).</p>
    </div>
    <div class="card">
      <h3>Artemis Rover Path Planner</h3>
      <p>Uncertainty-aware A* routes across 3D lunar terrain using conservative +2σ slope margins, live cross-section profiles, and Lunar Day solar visibility tracking.</p>
    </div>
    <div class="card">
      <h3>Any-Coordinate NASA CLI</h3>
      <p>Run <code>lunarsfs reconstruct --lat ... --lon ...</code> for any Moon coordinate—auto-selecting LROC NAC photometric stereo or South Pole ShadowCam PSR radiosity.</p>
    </div>
    <div class="card">
      <h3>Bayesian Bootstrap UQ</h3>
      <p>Dirichlet-weighted ensembles quantify per-pixel elevation error bars σ_z and export GeoTIFFs, binary 3D <code>.glb</code> meshes, and interactive WebGL2 viewers.</p>
    </div>
  </div>

  <pre><code>pip install -e ".[dev,geospatial]"
lunarsfs reconstruct --lat 20.1908 --lon 30.7717   # Any lunar coordinate (auto LROC NAC or ShadowCam!)
lunarsfs shadowcam                                 # Real NASA ShadowCam Shackleton Crater PSR (2 m/px)
lunarsfs site apollo11                             # Real NASA LROC NAC Tranquility Base (0.40 m/px)</code></pre>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{page_title}</title>
<style>
  :root {{
    --bg: #070a10; --panel: #101622; --panel2: #0b1019; --border: #222e44;
    --text: #e9eff8; --muted: #8b9cb6; --accent: #58a6ff; --gold: #f6c453;
    --green: #3fb950; --cyan: #38bdf8; --coral: #f87171; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 22% 0%, #141f36 0%, var(--bg) 56%);
    color: var(--text); min-height: 100vh;
  }}
  header {{
    border-bottom: 1px solid var(--border); background: rgba(16, 22, 34, 0.88);
    backdrop-filter: blur(12px); position: sticky; top: 0; z-index: 20;
  }}
  .header-inner {{
    max-width: 1340px; margin: 0 auto; padding: 13px 22px;
    display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
  }}
  .brand {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }}
  .brand h1 {{ margin: 0; font-size: 19px; letter-spacing: 0.3px; }}
  .brand p {{ margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }}
  .gh-link {{
    font-size: 12px; color: #9ecbff; text-decoration: none; border: 1px solid var(--border);
    padding: 5px 11px; border-radius: 99px; background: #151e2e; transition: 0.15s;
  }}
  .gh-link:hover {{ border-color: var(--accent); color: #fff; }}
  .pills {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .site-pill {{
    background: #172030; color: var(--text); border: 1px solid var(--border);
    border-radius: 99px; padding: 7px 14px; font-size: 12.5px; cursor: pointer; transition: 0.15s;
  }}
  .site-pill:hover {{ border-color: var(--accent); }}
  .site-pill.active {{ background: var(--accent); color: #07101d; border-color: var(--accent); font-weight: 600; }}
  .wrap {{ max-width: 1340px; margin: 0 auto; padding: 18px 22px 44px; }}
  .site-banner {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    margin-bottom: 14px;
  }}
  .site-banner h2 {{ margin: 0; font-size: 17px; }}
  .site-banner .sub {{ margin: 3px 0 0; font-size: 13px; color: var(--muted); max-width: 780px; }}
  .metrics-chip {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    background: #141d2c; border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; color: #9ecbff;
  }}
  .grid {{ display: grid; grid-template-columns: minmax(340px, 1fr) 340px; gap: 18px; align-items: start; }}
  @media (max-width: 920px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .left-col {{ display: flex; flex-direction: column; gap: 14px; }}
  .canvas-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 12px; position: relative; overflow: hidden;
  }}
  .viewport-wrap {{
    position: relative; width: 100%; aspect-ratio: 4 / 3; min-height: 440px;
    border-radius: 10px; overflow: hidden; background: radial-gradient(circle at 50% 42%, #131b2c 0%, #05070c 80%);
  }}
  canvas#glcanvas {{
    width: 100%; height: 100%; display: block; cursor: grab; user-select: none; touch-action: none;
  }}
  canvas#glcanvas:active {{ cursor: grabbing; }}
  canvas#glcanvas.mode-2d, canvas#glcanvas.route-pick {{ cursor: crosshair; }}
  .pin-layer {{
    position: absolute; inset: 0; pointer-events: none; overflow: hidden;
  }}
  .pin {{
    position: absolute; transform: translate(-50%, -100%); pointer-events: auto;
    display: flex; flex-direction: column; align-items: center; cursor: pointer;
    transition: opacity 0.15s;
  }}
  .pin-tag {{
    background: rgba(11, 16, 26, 0.88); color: #eef5ff; border: 1px solid rgba(246, 196, 83, 0.85);
    border-radius: 6px; padding: 3px 8px; font-size: 11px; font-weight: 600; white-space: nowrap;
    box-shadow: 0 3px 12px rgba(0,0,0,0.55); backdrop-filter: blur(4px);
  }}
  .pin.selected .pin-tag {{ background: var(--gold); color: #090d14; border-color: #fff; }}
  .pin-stem {{ width: 1.5px; height: 12px; background: var(--gold); }}
  .pin-dot {{
    width: 7px; height: 7px; border-radius: 50%; background: var(--gold);
    box-shadow: 0 0 8px rgba(246, 196, 83, 0.9);
  }}
  .pin.rover-start {{ pointer-events: none; }}
  .pin.rover-start .pin-tag {{ background: rgba(16, 48, 28, 0.92); border-color: var(--green); color: #bbf7d0; }}
  .pin.rover-start .pin-stem, .pin.rover-start .pin-dot {{ background: var(--green); box-shadow: 0 0 8px var(--green); }}
  .pin.rover-goal {{ pointer-events: none; }}
  .pin.rover-goal .pin-tag {{ background: rgba(58, 18, 22, 0.92); border-color: var(--coral); color: #fecaca; }}
  .pin.rover-goal .pin-stem, .pin.rover-goal .pin-dot {{ background: var(--coral); box-shadow: 0 0 8px var(--coral); }}
  .hud-hint {{
    position: absolute; left: 12px; bottom: 10px; font-size: 11.5px; color: rgba(215, 228, 248, 0.82);
    background: rgba(8, 11, 18, 0.76); border: 1px solid rgba(55, 75, 110, 0.55);
    padding: 5px 10px; border-radius: 7px; pointer-events: none; backdrop-filter: blur(4px);
  }}
  .landmark-callout {{
    position: absolute; right: 12px; bottom: 10px; max-width: 310px;
    background: rgba(11, 16, 26, 0.92); border: 1px solid rgba(246, 196, 83, 0.75);
    border-radius: 9px; padding: 10px 12px; font-size: 12px; display: none;
    box-shadow: 0 6px 20px rgba(0,0,0,0.6); backdrop-filter: blur(6px);
  }}
  .landmark-callout h4 {{ margin: 0 0 4px; font-size: 12.5px; color: var(--gold); }}
  .landmark-callout p {{ margin: 0; color: #d5e2f5; line-height: 1.45; }}

  /* Live Rover Elevation & Slope Profile Card */
  .profile-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 13px 15px; display: none;
  }}
  .profile-card.visible {{ display: block; }}
  .profile-head {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-bottom: 10px;
  }}
  .profile-title {{ font-size: 13.5px; font-weight: 600; color: #dbeafe; display: flex; align-items: center; gap: 8px; }}
  .verdict-pill {{
    font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 99px; letter-spacing: 0.3px;
  }}
  .verdict-safe {{ background: rgba(63, 185, 80, 0.18); color: #4ade80; border: 1px solid rgba(63, 185, 80, 0.55); }}
  .verdict-warn {{ background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.55); }}
  .verdict-bad {{ background: rgba(248, 113, 113, 0.18); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.55); }}
  .profile-stats {{
    display: flex; gap: 10px; flex-wrap: wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: var(--muted);
  }}
  .profile-stats strong {{ color: var(--text); }}
  canvas#profileCanvas {{
    width: 100%; height: 155px; display: block; border-radius: 8px;
    background: var(--panel2); border: 1px solid var(--border); cursor: ew-resize;
  }}
  .profile-legend {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-top: 7px; font-size: 11px; color: var(--muted);
  }}
  .leg-dots {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .leg-dots span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

  .controls {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 15px; display: flex; flex-direction: column; gap: 12px;
  }}
  .section-box {{
    background: #0c121d; border: 1px solid var(--border); border-radius: 10px; padding: 11px;
    display: flex; flex-direction: column; gap: 9px;
  }}
  .section-title {{
    font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--cyan); display: flex; justify-content: space-between; align-items: center;
  }}
  .ctrl-group label {{
    display: flex; justify-content: space-between; font-size: 12.2px; color: var(--muted); margin-bottom: 4px;
  }}
  .ctrl-group label strong {{ color: var(--text); font-weight: 600; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .mode-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .row-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button.ctrl-btn {{
    background: #1a2436; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7.5px 9px; font-size: 11.8px; cursor: pointer; transition: 0.15s;
  }}
  button.ctrl-btn:hover {{ border-color: var(--accent); }}
  button.ctrl-btn.active {{ background: var(--accent); color: #07101d; border-color: var(--accent); font-weight: 600; }}
  button.ctrl-btn.rover-active {{ background: var(--cyan); color: #05131f; border-color: var(--cyan); font-weight: 700; }}
  button.ctrl-btn.solar-active {{ background: var(--gold); color: #161004; border-color: var(--gold); font-weight: 700; }}
  .landmark-list {{ display: flex; flex-direction: column; gap: 5px; }}
  .lm-item {{
    background: #141c2b; border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px;
    font-size: 11.6px; cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    transition: 0.15s;
  }}
  .lm-item:hover, .lm-item.active {{ border-color: var(--gold); background: #1c2436; }}
  .lm-item span.coord {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; color: var(--muted); }}
  .telemetry {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.6px; line-height: 1.62;
  }}
  .telemetry .k {{ color: var(--muted); }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-top: 22px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 15px; }}
  .card h3 {{ margin: 0 0 6px; font-size: 14px; color: #9ecbff; }}
  .card p {{ margin: 0; font-size: 12.8px; color: var(--muted); line-height: 1.5; }}
  pre {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px;
    padding: 13px 16px; overflow-x: auto; font-size: 12.5px; color: #c9d7ee; margin-top: 16px;
  }}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <div>
        <h1>{page_title}</h1>
        <p>{page_subtitle}</p>
      </div>
      <a class="gh-link" href="https://github.com/orchardbirds/lunarsfs" target="_blank" rel="noopener">GitHub Repo ↗</a>
    </div>
    {site_pills_block}
  </div>
</header>

<div class="wrap">
  <div class="site-banner">
    <div>
      <h2 id="siteTitle"></h2>
      <div class="sub" id="siteDesc"></div>
    </div>
    <div class="metrics-chip" id="siteMetrics"></div>
  </div>

  <div class="grid">
    <div class="left-col">
      <div class="canvas-card">
        <div class="viewport-wrap" id="vpWrap">
          <canvas id="glcanvas"></canvas>
          <div class="pin-layer" id="pinLayer"></div>
          <div class="hud-hint" id="hudHint">Drag to orbit 3D · Scroll to zoom · Shift+drag to pan · Click pins to inspect</div>
          <div class="landmark-callout" id="lmCallout">
            <h4 id="lmTitle"></h4>
            <p id="lmDetail"></p>
          </div>
        </div>
      </div>

      <div class="profile-card" id="profileCard">
        <div class="profile-head">
          <div class="profile-title">
            <span>Artemis Rover Traverse Profile</span>
            <span class="verdict-pill verdict-safe" id="routeVerdict">TRAVERSABLE</span>
          </div>
          <div class="profile-stats" id="routeStats"></div>
        </div>
        <canvas id="profileCanvas"></canvas>
        <div class="profile-legend">
          <div class="leg-dots">
            <span><i class="dot" style="background:#3fb950"></i>Safe (&lt;10°)</span>
            <span><i class="dot" style="background:#f59e0b"></i>Caution (10°–limit)</span>
            <span><i class="dot" style="background:#f87171"></i>Hazard (&gt;limit)</span>
            <span><i class="dot" style="background:#f6c453"></i>Solar Day Vis %</span>
          </div>
          <span id="roverReadout">Scrub chart or click Drive Rover</span>
        </div>
      </div>
    </div>

    <aside class="controls">
      <div class="row-2">
        <button class="ctrl-btn active" id="view3dBtn">3D Orbit View</button>
        <button class="ctrl-btn" id="view2dBtn">2D Top-Down</button>
      </div>

      <div class="ctrl-group">
        <label><span>Sun Azimuth (0°=N, 90°=E)</span><strong id="azVal">136°</strong></label>
        <input id="azSlider" type="range" min="0" max="360" step="0.5" value="136" />
      </div>
      <div class="ctrl-group">
        <label><span>Sun Elevation (Above Horizon)</span><strong id="elVal">20°</strong></label>
        <input id="elSlider" type="range" min="2" max="75" step="0.5" value="20" />
      </div>
      <div class="ctrl-group">
        <label><span>Vertical Exaggeration</span><strong id="exagVal">1.8×</strong></label>
        <input id="exagSlider" type="range" min="0.5" max="4.0" step="0.1" value="1.8" />
      </div>

      <div class="ctrl-group">
        <label><span>Display Layer</span></label>
        <div class="mode-grid">
          <button class="ctrl-btn mode-btn active" data-mode="0">Lunar Relight</button>
          <button class="ctrl-btn mode-btn" data-mode="1">Elevation</button>
          <button class="ctrl-btn mode-btn" data-mode="2">Albedo</button>
          <button class="ctrl-btn mode-btn" data-mode="3">Uncertainty σ_z</button>
          <button class="ctrl-btn mode-btn" data-mode="4">Artemis Hazards</button>
          <button class="ctrl-btn mode-btn" data-mode="5">☀ Lunar Day Vis %</button>
        </div>
      </div>

      <div class="section-box">
        <div class="section-title">
          <span>Artemis Rover Planner (A*)</span>
          <span id="routeStepHint" style="font-size:10.5px; color:#94a3b8; text-transform:none;">Ready</span>
        </div>
        <div class="row-2">
          <button class="ctrl-btn" id="routePickBtn">Plot Start → Goal</button>
          <button class="ctrl-btn" id="driveRoverBtn">▶ Drive Rover</button>
        </div>
        <div class="row-2">
          <button class="ctrl-btn" id="presetRouteBtn">Demo Traverse</button>
          <button class="ctrl-btn" id="clearRouteBtn">Clear Route</button>
        </div>
        <div class="ctrl-group">
          <label><span>Max Rover Slope Limit</span><strong id="maxSlopeVal">15.0°</strong></label>
          <input id="maxSlopeSlider" type="range" min="8" max="25" step="0.5" value="15" />
        </div>
      </div>

      <div class="row-2">
        <button class="ctrl-btn" id="animSunBtn">▶ Orbit Sun</button>
        <button class="ctrl-btn" id="animCamBtn">↻ Spin 3D</button>
      </div>
      <div class="row-2">
        <button class="ctrl-btn active" id="pinsBtn">Pins: On</button>
        <button class="ctrl-btn" id="resetCamBtn">Reset Camera</button>
      </div>

      <div class="ctrl-group" id="lmGroup">
        <label><span>Landmarks (click to focus)</span></label>
        <div class="landmark-list" id="lmList"></div>
      </div>

      <div class="telemetry" id="telemetry">
        <div><span class="k">Cursor:</span> hover terrain to inspect</div>
        <div><span class="k">Elevation:</span> —</div>
        <div><span class="k">Slope (+2σ):</span> —</div>
        <div><span class="k">Solar Day Vis:</span> —</div>
      </div>
    </aside>
  </div>
  {footer_html}
</div>

<script>
const SITES = {json.dumps(encoded_sites)};

function decodeU16(obj) {{
  const bin = atob(obj.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const u16 = new Uint16Array(bytes.buffer);
  const out = new Float32Array(u16.length);
  const span = obj.max - obj.min;
  for (let i = 0; i < u16.length; i++) out[i] = obj.min + (u16[i] / 65535.0) * span;
  return out;
}}

const DECODED = SITES.map(s => {{
  const hArr = decodeU16(s.h);
  let sum = 0;
  for (let i = 0; i < hArr.length; i++) sum += hArr[i];
  return {{
    ...s,
    hArr,
    hMean: sum / hArr.length,
    aArr: decodeU16(s.a),
    uArr: decodeU16(s.u),
    hzArr: decodeU16(s.hz),
    solarArr: null,
    solarElDeg: -1,
  }};
}});

// --- Lunar Day Solar Illumination % map (16-azimuth horizon ray-marching) ---
function computeSolarMap(s, elDeg) {{
  const W = s.W, H = s.H, h = s.hArr, scale = s.pixelScale;
  const out = new Float32Array(W * H);
  const nAz = 16;
  const stepPx = Math.max(1, Math.round(Math.max(W, H) / 48));
  const maxSteps = 26;
  const tanEl = Math.tan(elDeg * Math.PI / 180.0);
  const cosEl = Math.cos(elDeg * Math.PI / 180.0);
  const sinEl = Math.sin(elDeg * Math.PI / 180.0);

  const dirs = [];
  for (let a = 0; a < nAz; a++) {{
    const ang = (a / nAz) * Math.PI * 2.0;
    dirs.push([Math.sin(ang), -Math.cos(ang), cosEl * Math.sin(ang), cosEl * Math.cos(ang)]);
  }}

  for (let r = 0; r < H; r++) {{
    const r0 = Math.max(0, r - 1), r1 = Math.min(H - 1, r + 1);
    for (let c = 0; c < W; c++) {{
      const c0 = Math.max(0, c - 1), c1 = Math.min(W - 1, c + 1);
      const h0 = h[r * W + c];
      const dz_de = (h[r * W + c1] - h[r * W + c0]) / ((c1 - c0 || 1) * scale);
      const dz_dn = -(h[r1 * W + c] - h[r0 * W + c]) / ((r1 - r0 || 1) * scale);
      const invLen = 1.0 / Math.hypot(-dz_de, -dz_dn, 1.0);
      const nx = -dz_de * invLen, ny = -dz_dn * invLen, nz = invLen;

      let lit = 0;
      for (let a = 0; a < nAz; a++) {{
        const [dc, dr, sx, sy] = dirs[a];
        if (nx * sx + ny * sy + nz * sinEl <= 0.0) continue;
        let blocked = false;
        for (let k = 1; k <= maxSteps; k++) {{
          const sc = Math.round(c + dc * k * stepPx);
          const sr = Math.round(r + dr * k * stepPx);
          if (sc < 0 || sc >= W || sr < 0 || sr >= H) break;
          const distM = k * stepPx * scale;
          if ((h[sr * W + sc] - h0) / distM > tanEl) {{
            blocked = true;
            break;
          }}
        }}
        if (!blocked) lit++;
      }}
      out[r * W + c] = lit / nAz;
    }}
  }}
  s.solarArr = out;
  s.solarElDeg = elDeg;
  return out;
}}

// --- Uncertainty-Aware Artemis Rover A* Path Planner ---
class MinHeap {{
  constructor() {{ this.data = []; }}
  push(node, prio) {{
    const d = this.data;
    d.push([prio, node]);
    let i = d.length - 1;
    while (i > 0) {{
      const p = (i - 1) >> 1;
      if (d[p][0] <= d[i][0]) break;
      const tmp = d[p]; d[p] = d[i]; d[i] = tmp;
      i = p;
    }}
  }}
  pop() {{
    const d = this.data;
    const top = d[0];
    const last = d.pop();
    if (d.length > 0) {{
      d[0] = last;
      let i = 0, n = d.length;
      while (true) {{
        let l = (i << 1) + 1, r = l + 1, best = i;
        if (l < n && d[l][0] < d[best][0]) best = l;
        if (r < n && d[r][0] < d[best][0]) best = r;
        if (best === i) break;
        const tmp = d[i]; d[i] = d[best]; d[best] = tmp;
        i = best;
      }}
    }}
    return top;
  }}
  get size() {{ return this.data.length; }}
}}

function planRoverRoute(s, startUV, goalUV, maxSlopeDeg) {{
  const W = s.W, H = s.H, N = W * H, scale = s.pixelScale;
  const sc = Math.max(0, Math.min(W - 1, Math.round(startUV[0] * (W - 1))));
  const sr = Math.max(0, Math.min(H - 1, Math.round(startUV[1] * (H - 1))));
  const gc = Math.max(0, Math.min(W - 1, Math.round(goalUV[0] * (W - 1))));
  const gr = Math.max(0, Math.min(H - 1, Math.round(goalUV[1] * (H - 1))));
  const startIdx = sr * W + sc;
  const goalIdx = gr * W + gc;
  if (startIdx === goalIdx) return null;

  const gScore = new Float32Array(N);
  gScore.fill(1e30);
  const cameFrom = new Int32Array(N);
  cameFrom.fill(-1);
  const closed = new Uint8Array(N);

  const uSpan = Math.max(s.u.max - s.u.min, 0.05);
  const heap = new MinHeap();
  gScore[startIdx] = 0;
  heap.push(startIdx, Math.hypot(gc - sc, gr - sr) * scale);

  const nbrs = [
    [-1, 0, 1], [1, 0, 1], [0, -1, 1], [0, 1, 1],
    [-1, -1, 1.41421356], [1, -1, 1.41421356], [-1, 1, 1.41421356], [1, 1, 1.41421356],
  ];

  while (heap.size > 0) {{
    const [, cur] = heap.pop();
    if (closed[cur]) continue;
    closed[cur] = 1;
    if (cur === goalIdx) break;

    const cr = (cur / W) | 0;
    const cc = cur - cr * W;
    const hCur = s.hArr[cur];
    const gCur = gScore[cur];

    for (let k = 0; k < 8; k++) {{
      const nc = cc + nbrs[k][0], nr = cr + nbrs[k][1];
      if (nc < 0 || nc >= W || nr < 0 || nr >= H) continue;
      const nxt = nr * W + nc;
      if (closed[nxt]) continue;
      const ds = nbrs[k][2] * scale;
      const stepSlope = Math.atan(Math.abs(s.hArr[nxt] - hCur) / ds) * 180.0 / Math.PI;
      const effSlope = Math.max(s.hzArr[nxt], stepSlope);
      const uncNorm = (s.uArr[nxt] - s.u.min) / uSpan;

      let mult = 1.0 + 0.55 * Math.pow(effSlope / Math.max(maxSlopeDeg, 1.0), 2) + 0.35 * uncNorm;
      if (effSlope > maxSlopeDeg) {{
        const excess = effSlope - maxSlopeDeg;
        mult += 45.0 + 18.0 * excess * excess;
      }}
      const tentG = gCur + ds * mult;
      if (tentG < gScore[nxt]) {{
        gScore[nxt] = tentG;
        cameFrom[nxt] = cur;
        const hCost = Math.hypot(gc - nc, gr - nr) * scale;
        heap.push(nxt, tentG + hCost);
      }}
    }}
  }}

  if (cameFrom[goalIdx] === -1) return null;
  const rawPts = [];
  let p = goalIdx;
  while (p !== -1) {{
    const r = (p / W) | 0, c = p - r * W;
    rawPts.push([c / (W - 1), r / (H - 1)]);
    p = cameFrom[p];
  }}
  rawPts.reverse();

  // Gentle 2-pass smoothing keeping Start & Goal pinned
  let pts = rawPts;
  for (let pass = 0; pass < 2; pass++) {{
    const next = [pts[0]];
    for (let i = 1; i < pts.length - 1; i++) {{
      next.push([
        0.25 * pts[i - 1][0] + 0.5 * pts[i][0] + 0.25 * pts[i + 1][0],
        0.25 * pts[i - 1][1] + 0.5 * pts[i][1] + 0.25 * pts[i + 1][1],
      ]);
    }}
    next.push(pts[pts.length - 1]);
    pts = next;
  }}

  const samples = [];
  let totalDist = 0, climb = 0, maxSlope = 0, sumSolar = 0, sumUnc = 0;
  for (let i = 0; i < pts.length; i++) {{
    const [u, v] = pts[i];
    const c = Math.max(0, Math.min(W - 1, Math.round(u * (W - 1))));
    const r = Math.max(0, Math.min(H - 1, Math.round(v * (H - 1))));
    const idx = r * W + c;
    const elev = s.hArr[idx];
    const slope = s.hzArr[idx];
    const unc = s.uArr[idx];
    const solar = s.solarArr ? s.solarArr[idx] * 100.0 : 50.0;

    if (i > 0) {{
      const du = (u - pts[i - 1][0]) * (W - 1) * scale;
      const dv = (v - pts[i - 1][1]) * (H - 1) * scale;
      const ds = Math.hypot(du, dv);
      totalDist += ds;
      const dh = elev - samples[i - 1].elev;
      if (dh > 0) climb += dh;
    }}
    if (slope > maxSlope) maxSlope = slope;
    sumSolar += solar;
    sumUnc += unc;
    samples.push({{ u, v, dist: totalDist, elev, slope, unc, solar }});
  }}

  return {{
    samples,
    totalDist,
    climb,
    maxSlope,
    avgSolar: sumSolar / samples.length,
    meanUnc: sumUnc / samples.length,
    startUV: pts[0],
    goalUV: pts[pts.length - 1],
  }};
}}

// --- WebGL2 Initialization ---
const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl2", {{ antialias: true }});
const hasFloatLinear = !!gl.getExtension("OES_texture_float_linear");

function mat4Persp(fovy, aspect, near, far) {{
  const f = 1.0 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}}
function mat4LookAt(eye, target, up) {{
  let zx = eye[0]-target[0], zy = eye[1]-target[1], zz = eye[2]-target[2];
  let zl = Math.hypot(zx, zy, zz); zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz); xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
    -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
    -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
    1,
  ]);
}}
function mat4Mul(a, b) {{
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {{
    for (let r = 0; r < 4; r++) {{
      out[c*4 + r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    }}
  }}
  return out;
}}
function project3D(mvp, p, width, height) {{
  const x = mvp[0]*p[0] + mvp[4]*p[1] + mvp[8]*p[2] + mvp[12];
  const y = mvp[1]*p[0] + mvp[5]*p[1] + mvp[9]*p[2] + mvp[13];
  const z = mvp[2]*p[0] + mvp[6]*p[1] + mvp[10]*p[2] + mvp[14];
  const w = mvp[3]*p[0] + mvp[7]*p[1] + mvp[11]*p[2] + mvp[15];
  if (w <= 0.01) return null;
  const ndcX = x / w, ndcY = y / w, ndcZ = z / w;
  if (ndcZ < -1 || ndcZ > 1) return null;
  return [(ndcX * 0.5 + 0.5) * width, (0.5 - ndcY * 0.5) * height];
}}

const commonFS = `
precision highp float;
uniform sampler2D u_tex;
uniform sampler2D u_solarTex;
uniform vec2 u_res;
uniform float u_scale;
uniform vec2 u_hRange;
uniform vec2 u_aRange;
uniform vec2 u_uRange;
uniform float u_azRad;
uniform float u_elRad;
uniform float u_exag;
uniform int u_mode;

vec3 viridis(float t) {{
  t = clamp(t, 0.0, 1.0);
  const vec3 c0 = vec3(0.267, 0.005, 0.329);
  const vec3 c1 = vec3(0.229, 0.322, 0.545);
  const vec3 c2 = vec3(0.128, 0.567, 0.551);
  const vec3 c3 = vec3(0.993, 0.906, 0.144);
  if (t < 0.33) return mix(c0, c1, t / 0.33);
  if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
  return mix(c2, c3, (t - 0.66) / 0.34);
}}
vec3 magma(float t) {{
  t = clamp(t, 0.0, 1.0);
  const vec3 c0 = vec3(0.02, 0.02, 0.08);
  const vec3 c1 = vec3(0.45, 0.12, 0.51);
  const vec3 c2 = vec3(0.95, 0.42, 0.25);
  const vec3 c3 = vec3(0.99, 0.97, 0.72);
  if (t < 0.33) return mix(c0, c1, t / 0.33);
  if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
  return mix(c2, c3, (t - 0.66) / 0.34);
}}
vec3 solarMap(float t) {{
  t = clamp(t, 0.0, 1.0);
  const vec3 c0 = vec3(0.04, 0.05, 0.14);
  const vec3 c1 = vec3(0.10, 0.28, 0.56);
  const vec3 c2 = vec3(0.14, 0.66, 0.68);
  const vec3 c3 = vec3(0.96, 0.68, 0.18);
  const vec3 c4 = vec3(1.00, 0.96, 0.68);
  if (t < 0.25) return mix(c0, c1, t / 0.25);
  if (t < 0.55) return mix(c1, c2, (t - 0.25) / 0.30);
  if (t < 0.82) return mix(c2, c3, (t - 0.55) / 0.27);
  return mix(c3, c4, (t - 0.82) / 0.18);
}}
float sampleH(vec2 uv) {{ return texture(u_tex, clamp(uv, 0.0, 1.0)).r * u_exag; }}

vec3 shadeLunar(vec2 uv) {{
  vec4 d = texture(u_tex, uv);
  float h0 = d.r * u_exag, alb = d.g, unc = d.b, haz = d.a;
  vec2 px = 1.0 / u_res;
  float dz_de = (sampleH(uv + vec2(px.x, 0.0)) - sampleH(uv - vec2(px.x, 0.0))) / (2.0 * u_scale);
  float dz_dn = -(sampleH(uv + vec2(0.0, px.y)) - sampleH(uv - vec2(0.0, px.y))) / (2.0 * u_scale);
  vec3 n = normalize(vec3(-dz_de, -dz_dn, 1.0));

  vec3 s = vec3(cos(u_elRad) * sin(u_azRad), cos(u_elRad) * cos(u_azRad), sin(u_elRad));
  vec3 v = vec3(0.0, 0.0, 1.0);
  float horiz = max(length(s.xy), 1e-5);
  float tanEl = s.z / horiz;
  vec2 stepUv = vec2(s.x / horiz * px.x, -s.y / horiz * px.y);
  float maxSlope = -1e5;
  for (int k = 1; k <= 64; k++) {{
    vec2 suv = uv + stepUv * float(k);
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
    float sh = sampleH(suv);
    maxSlope = max(maxSlope, (sh - h0) / (float(k) * u_scale));
  }}
  float vis = 1.0 / (1.0 + exp(-110.0 * (tanEl - maxSlope)));

  float mu0 = max(dot(n, s), 0.0);
  float mu = max(dot(n, v), 1e-4);
  float phaseDeg = degrees(acos(clamp(dot(s, v), -1.0, 1.0)));
  float L = clamp(1.0 - 0.019 * phaseDeg + 2.42e-4 * phaseDeg * phaseDeg - 1.46e-6 * phaseDeg * phaseDeg * phaseDeg, 0.0, 1.0);
  float brdf = (1.0 - L) * mu0 + L * (2.0 * mu0 / (mu0 + mu + 1e-5));
  float rad = alb * brdf * vis + 0.012 * alb * (1.0 - vis);
  float shade = clamp(rad / max(u_aRange.y * 0.92, 0.04), 0.0, 1.0);
  float shadeGamma = pow(shade, 1.0 / 1.38);

  if (u_mode == 0) return vec3(shadeGamma);
  if (u_mode == 1) {{
    float t = (d.r - u_hRange.x) / max(u_hRange.y - u_hRange.x, 1e-5);
    return viridis(t) * (0.45 + 0.65 * shadeGamma);
  }}
  if (u_mode == 2) {{
    float t = (alb - u_aRange.x) / max(u_aRange.y - u_aRange.x, 1e-5);
    return vec3(clamp(t, 0.0, 1.0));
  }}
  if (u_mode == 3) {{
    float t = (unc - u_uRange.x) / max(u_uRange.y - u_uRange.x, 1e-5);
    return magma(t) * (0.55 + 0.55 * shadeGamma);
  }}
  if (u_mode == 5) {{
    float sol = texture(u_solarTex, uv).r;
    return solarMap(sol) * (0.55 + 0.52 * shadeGamma);
  }}
  vec3 safeCol = vec3(0.12, 0.72, 0.38), warnCol = vec3(0.96, 0.68, 0.14), badCol = vec3(0.90, 0.18, 0.22);
  vec3 c = haz < 10.0 ? mix(safeCol, warnCol, clamp((haz - 5.0)/5.0, 0.0, 1.0))
                      : mix(warnCol, badCol, clamp((haz - 10.0)/6.0, 0.0, 1.0));
  return c * (0.42 + 0.68 * shadeGamma);
}}
`;

const vs3d = `#version 300 es
in vec2 a_uv;
in float a_skirt;
uniform sampler2D u_tex;
uniform mat4 u_mvp;
uniform float u_hMean;
uniform float u_worldSpan;
uniform float u_exag;
uniform float u_skirtY;
out vec2 v_uv;
out float v_skirt;
void main() {{
  v_uv = a_uv;
  v_skirt = a_skirt;
  float h = texture(u_tex, a_uv).r;
  float x = (a_uv.x - 0.5) * 2.0;
  float z = (a_uv.y - 0.5) * 2.0;
  float y = a_skirt > 0.5 ? u_skirtY : ((h - u_hMean) * u_exag) / (0.5 * u_worldSpan);
  gl_Position = u_mvp * vec4(x, y, z, 1.0);
}}`;

const fs3d = `#version 300 es
${{commonFS}}
in vec2 v_uv;
in float v_skirt;
out vec4 outColor;
void main() {{
  if (v_skirt > 0.5) {{
    outColor = vec4(0.08, 0.10, 0.15, 1.0);
    return;
  }}
  outColor = vec4(shadeLunar(v_uv), 1.0);
}}`;

const vs2d = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {{
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}}`;
const fs2d = `#version 300 es
${{commonFS}}
in vec2 v_uv;
out vec4 outColor;
void main() {{
  outColor = vec4(shadeLunar(v_uv), 1.0);
}}`;

// Program 3: 3D/2D Rover Route Ribbon + Animated Rover Marker Overlay
const vsOv = `#version 300 es
in vec3 a_pos;
in vec4 a_col;
uniform mat4 u_mvp;
out vec4 v_col;
void main() {{
  v_col = a_col;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}}`;
const fsOv = `#version 300 es
precision highp float;
in vec4 v_col;
out vec4 outColor;
void main() {{
  outColor = v_col;
}}`;

function makeProg(vs, fs) {{
  const compile = (type, src) => {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }};
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  return p;
}}

const prog3d = makeProg(vs3d, fs3d);
const prog2d = makeProg(vs2d, fs2d);
const progOv = makeProg(vsOv, fsOv);

// 2D quad VAO
const vao2d = gl.createVertexArray();
gl.bindVertexArray(vao2d);
const qBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, qBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const loc2d = gl.getAttribLocation(prog2d, "a_pos");
gl.enableVertexAttribArray(loc2d);
gl.vertexAttribPointer(loc2d, 2, gl.FLOAT, false, 0, 0);

// 3D terrain + cutaway skirt VAO
const G = 144;
const verts = [];
const idxs = [];
for (let r = 0; r < G; r++) {{
  for (let c = 0; c < G; c++) verts.push(c / (G - 1), r / (G - 1), 0.0);
}}
for (let r = 0; r < G - 1; r++) {{
  for (let c = 0; c < G - 1; c++) {{
    const v00 = r * G + c, v01 = v00 + 1, v10 = v00 + G, v11 = v10 + 1;
    idxs.push(v00, v10, v01, v01, v10, v11);
  }}
}}
function addSkirt(edgeIndices) {{
  const baseStart = verts.length / 3;
  for (const vi of edgeIndices) verts.push(verts[vi * 3], verts[vi * 3 + 1], 1.0);
  for (let i = 0; i < edgeIndices.length - 1; i++) {{
    const t0 = edgeIndices[i], t1 = edgeIndices[i + 1];
    const b0 = baseStart + i, b1 = baseStart + i + 1;
    idxs.push(t0, b0, t1, t1, b0, b1);
  }}
}}
addSkirt(Array.from({{length: G}}, (_, c) => c));
addSkirt(Array.from({{length: G}}, (_, c) => (G - 1) * G + (G - 1 - c)));
addSkirt(Array.from({{length: G}}, (_, r) => (G - 1 - r) * G));
addSkirt(Array.from({{length: G}}, (_, r) => r * G + (G - 1)));

const vao3d = gl.createVertexArray();
gl.bindVertexArray(vao3d);
const vBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, vBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
const locUv = gl.getAttribLocation(prog3d, "a_uv");
const locSkirt = gl.getAttribLocation(prog3d, "a_skirt");
gl.enableVertexAttribArray(locUv);
gl.vertexAttribPointer(locUv, 2, gl.FLOAT, false, 12, 0);
gl.enableVertexAttribArray(locSkirt);
gl.vertexAttribPointer(locSkirt, 1, gl.FLOAT, false, 12, 8);
const iBuf = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iBuf);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idxs), gl.STATIC_DRAW);
const indexCount = idxs.length;

// Overlay dynamic VAO for rover ribbon & rover marker
const vaoOv = gl.createVertexArray();
gl.bindVertexArray(vaoOv);
const ovBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, ovBuf);
const locOvPos = gl.getAttribLocation(progOv, "a_pos");
const locOvCol = gl.getAttribLocation(progOv, "a_col");
gl.enableVertexAttribArray(locOvPos);
gl.vertexAttribPointer(locOvPos, 3, gl.FLOAT, false, 28, 0);
gl.enableVertexAttribArray(locOvCol);
gl.vertexAttribPointer(locOvCol, 4, gl.FLOAT, false, 28, 12);

// Textures
const texFilter = hasFloatLinear ? gl.LINEAR : gl.NEAREST;
const tex = gl.createTexture();
gl.activeTexture(gl.TEXTURE0);
gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

const solarTex = gl.createTexture();
gl.activeTexture(gl.TEXTURE1);
gl.bindTexture(gl.TEXTURE_2D, solarTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

// State
let activeIdx = 0, mode = 0, is3D = true, showPins = true;
let animSun = false, animCam = false, drivingRover = false, selectedLm = -1;
let camYaw = 0.58, camPitch = 0.72, camDist = 2.75, panX = 0.0, panZ = 0.0;
let lastMVP = null;

// Rover Planner state
let routePickMode = false;
let pickStartUV = null, pickGoalUV = null;
let currentRoute = null;
let roverProgress = 0.0; // [0, 1]

const azSlider = document.getElementById("azSlider");
const elSlider = document.getElementById("elSlider");
const exagSlider = document.getElementById("exagSlider");
const maxSlopeSlider = document.getElementById("maxSlopeSlider");
const pinLayer = document.getElementById("pinLayer");
const lmList = document.getElementById("lmList");
const lmCallout = document.getElementById("lmCallout");
const lmTitle = document.getElementById("lmTitle");
const lmDetail = document.getElementById("lmDetail");
const profileCard = document.getElementById("profileCard");
const profileCanvas = document.getElementById("profileCanvas");
const routeStepHint = document.getElementById("routeStepHint");

function resizeCanvas() {{
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {{
    canvas.width = w;
    canvas.height = h;
  }}
}}
window.addEventListener("resize", () => {{ resizeCanvas(); render(); drawProfileChart(); }});

function sampleTerrainHeight(s, u, v) {{
  const fc = Math.max(0, Math.min(s.W - 1, u * (s.W - 1)));
  const fr = Math.max(0, Math.min(s.H - 1, v * (s.H - 1)));
  const c0 = Math.floor(fc), c1 = Math.min(s.W - 1, c0 + 1);
  const r0 = Math.floor(fr), r1 = Math.min(s.H - 1, r0 + 1);
  const tc = fc - c0, tr = fr - r0;
  const h00 = s.hArr[r0 * s.W + c0], h01 = s.hArr[r0 * s.W + c1];
  const h10 = s.hArr[r1 * s.W + c0], h11 = s.hArr[r1 * s.W + c1];
  return (h00 * (1 - tc) + h01 * tc) * (1 - tr) + (h10 * (1 - tc) + h11 * tc) * tr;
}}
function terrainWorldY(s, u, v, exag) {{
  const worldSpan = Math.max(s.W, s.H) * s.pixelScale;
  return ((sampleTerrainHeight(s, u, v) - s.hMean) * exag) / (0.5 * worldSpan);
}}

function uploadSolarTexture(s, elDeg) {{
  const sol = computeSolarMap(s, elDeg);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, solarTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, s.W, s.H, 0, gl.RED, gl.FLOAT, sol);
  gl.activeTexture(gl.TEXTURE0);
}}

function updateRouteMetricsUI() {{
  if (!currentRoute) {{
    profileCard.classList.remove("visible");
    return;
  }}
  profileCard.classList.add("visible");
  const maxLim = parseFloat(maxSlopeSlider.value);
  const vEl = document.getElementById("routeVerdict");
  if (currentRoute.maxSlope <= 10.0) {{
    vEl.textContent = "SAFE TRAVERSE";
    vEl.className = "verdict-pill verdict-safe";
  }} else if (currentRoute.maxSlope <= maxLim) {{
    vEl.textContent = "TRAVERSABLE (CAUTION)";
    vEl.className = "verdict-pill verdict-warn";
  }} else {{
    vEl.textContent = "STEEP HAZARD (>LIMIT)";
    vEl.className = "verdict-pill verdict-bad";
  }}
  document.getElementById("routeStats").innerHTML =
    `<span>Dist <strong>${{currentRoute.totalDist.toFixed(1)}} m</strong></span>` +
    `<span>Climb <strong>+${{currentRoute.climb.toFixed(1)}} m</strong></span>` +
    `<span>Max Slope <strong>${{currentRoute.maxSlope.toFixed(1)}}°</strong></span>` +
    `<span>Avg Solar <strong>${{currentRoute.avgSolar.toFixed(0)}}%</strong></span>`;
  drawProfileChart();
}}

function getRoverSampleAt(t) {{
  if (!currentRoute || currentRoute.samples.length === 0) return null;
  const smps = currentRoute.samples;
  const f = Math.max(0, Math.min(1, t)) * (smps.length - 1);
  const i0 = Math.floor(f), i1 = Math.min(smps.length - 1, i0 + 1);
  const a = f - i0;
  const p0 = smps[i0], p1 = smps[i1];
  return {{
    u: p0.u + (p1.u - p0.u) * a,
    v: p0.v + (p1.v - p0.v) * a,
    dist: p0.dist + (p1.dist - p0.dist) * a,
    elev: p0.elev + (p1.elev - p0.elev) * a,
    slope: p0.slope + (p1.slope - p0.slope) * a,
    solar: p0.solar + (p1.solar - p0.solar) * a,
    du: p1.u - p0.u,
    dv: p1.v - p0.v,
  }};
}}

function drawProfileChart() {{
  if (!currentRoute) return;
  const rect = profileCanvas.getBoundingClientRect();
  if (rect.width < 10) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  profileCanvas.width = Math.round(rect.width * dpr);
  profileCanvas.height = Math.round(rect.height * dpr);
  const ctx = profileCanvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  const padL = 44, padR = 36, padT = 14, padB = 22;
  const pw = W - padL - padR, ph = H - padT - padB;

  ctx.clearRect(0, 0, W, H);
  const smps = currentRoute.samples;
  let eMin = 1e9, eMax = -1e9;
  for (const p of smps) {{
    if (p.elev < eMin) eMin = p.elev;
    if (p.elev > eMax) eMax = p.elev;
  }}
  const ePad = Math.max(0.5, (eMax - eMin) * 0.14);
  eMin -= ePad; eMax += ePad;
  const eSpan = Math.max(eMax - eMin, 1e-3);
  const dTotal = Math.max(currentRoute.totalDist, 1e-3);
  const maxLim = parseFloat(maxSlopeSlider.value);

  // Subtle horizontal grid
  ctx.strokeStyle = "rgba(139, 156, 182, 0.14)";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#8b9cb6";
  for (let g = 0; g <= 3; g++) {{
    const y = padT + (g / 3) * ph;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
    const val = eMax - (g / 3) * eSpan;
    ctx.fillText(val.toFixed(1) + "m", 4, y + 3);
  }}
  // X-axis distance ticks
  for (let g = 0; g <= 4; g++) {{
    const x = padL + (g / 4) * pw;
    const dv = (g / 4) * dTotal;
    ctx.fillText(dv.toFixed(0) + "m", x - 10, H - 6);
  }}

  // Shaded elevation area
  const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
  grad.addColorStop(0, "rgba(56, 189, 248, 0.28)");
  grad.addColorStop(1, "rgba(56, 189, 248, 0.02)");
  ctx.beginPath();
  smps.forEach((p, idx) => {{
    const x = padL + (p.dist / dTotal) * pw;
    const y = padT + (1 - (p.elev - eMin) / eSpan) * ph;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.lineTo(padL + pw, padT + ph);
  ctx.lineTo(padL, padT + ph);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Solar illumination % dashed curve (right axis 0..100%)
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = "rgba(246, 196, 83, 0.72)";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  smps.forEach((p, idx) => {{
    const x = padL + (p.dist / dTotal) * pw;
    const y = padT + (1 - p.solar / 100.0) * ph;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = "rgba(246, 196, 83, 0.85)";
  ctx.fillText("100%", padL + pw + 4, padT + 6);
  ctx.fillText("0%", padL + pw + 4, padT + ph);

  // Slope-colored elevation curve
  ctx.lineWidth = 2.6;
  for (let i = 1; i < smps.length; i++) {{
    const p0 = smps[i - 1], p1 = smps[i];
    const x0 = padL + (p0.dist / dTotal) * pw;
    const y0 = padT + (1 - (p0.elev - eMin) / eSpan) * ph;
    const x1 = padL + (p1.dist / dTotal) * pw;
    const y1 = padT + (1 - (p1.elev - eMin) / eSpan) * ph;
    const sl = 0.5 * (p0.slope + p1.slope);
    ctx.strokeStyle = sl < 10.0 ? "#3fb950" : (sl <= maxLim ? "#f59e0b" : "#f87171");
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }}

  // Live Rover playhead
  const rv = getRoverSampleAt(roverProgress);
  if (rv) {{
    const rx = padL + (rv.dist / dTotal) * pw;
    const ry = padT + (1 - (rv.elev - eMin) / eSpan) * ph;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(rx, padT); ctx.lineTo(rx, padT + ph); ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(rx, ry, 4.2, 0, Math.PI * 2); ctx.fill();
    document.getElementById("roverReadout").textContent =
      `Rover @ ${{rv.dist.toFixed(1)}}m · Elev ${{rv.elev.toFixed(2)}}m · Slope ${{rv.slope.toFixed(1)}}° · Solar ${{rv.solar.toFixed(0)}}%`;
  }}
}}

function recomputeRouteIfReady() {{
  const s = DECODED[activeIdx];
  if (pickStartUV && pickGoalUV) {{
    const maxLim = parseFloat(maxSlopeSlider.value);
    currentRoute = planRoverRoute(s, pickStartUV, pickGoalUV, maxLim);
    roverProgress = 0.0;
    routeStepHint.textContent = currentRoute ? `${{currentRoute.totalDist.toFixed(0)}} m planned` : "No path";
    updateRouteMetricsUI();
    render();
  }}
}}

function loadDemoRoute() {{
  const s = DECODED[activeIdx];
  const m = s.roverMission;
  if (!m) return;
  const spanW = s.W * s.pixelScale, spanH = s.H * s.pixelScale;
  pickStartUV = [Math.max(0.02, Math.min(0.98, m.start[0] / spanW)), Math.max(0.02, Math.min(0.98, m.start[1] / spanH))];
  pickGoalUV = [Math.max(0.02, Math.min(0.98, m.goal[0] / spanW)), Math.max(0.02, Math.min(0.98, m.goal[1] / spanH))];
  if (m.max_slope_deg) {{
    maxSlopeSlider.value = m.max_slope_deg;
    document.getElementById("maxSlopeVal").textContent = parseFloat(m.max_slope_deg).toFixed(1) + "°";
  }}
  recomputeRouteIfReady();
}}

function selectLandmark(i) {{
  const s = DECODED[activeIdx];
  selectedLm = (selectedLm === i) ? -1 : i;
  document.querySelectorAll(".lm-item").forEach((el, idx) => el.classList.toggle("active", idx === selectedLm));
  if (selectedLm >= 0 && s.landmarks[selectedLm]) {{
    const lm = s.landmarks[selectedLm];
    lmTitle.textContent = lm.name;
    lmDetail.textContent = lm.detail;
    lmCallout.style.display = "block";
    const u = lm.east_m / (s.W * s.pixelScale);
    const v = lm.south_m / (s.H * s.pixelScale);
    if (is3D) {{
      panX = (u - 0.5) * 1.3;
      panZ = (v - 0.5) * 1.3;
      camDist = Math.min(camDist, 2.05);
    }}
  }} else {{
    lmCallout.style.display = "none";
  }}
  render();
}}

function buildLandmarksUI() {{
  const s = DECODED[activeIdx];
  pinLayer.innerHTML = "";
  lmList.innerHTML = "";
  selectedLm = -1;
  lmCallout.style.display = "none";
  document.getElementById("lmGroup").style.display = s.landmarks.length ? "block" : "none";

  s.landmarks.forEach((lm, idx) => {{
    const item = document.createElement("div");
    item.className = "lm-item";
    item.innerHTML = `<span>${{lm.name}}</span><span class="coord">E${{lm.east_m.toFixed(0)}} S${{lm.south_m.toFixed(0)}}</span>`;
    item.addEventListener("click", () => selectLandmark(idx));
    lmList.appendChild(item);

    const pin = document.createElement("div");
    pin.className = "pin lm-pin";
    pin.dataset.idx = idx;
    pin.innerHTML = `<div class="pin-tag">${{lm.name}}</div><div class="pin-stem"></div><div class="pin-dot"></div>`;
    pin.addEventListener("click", (e) => {{ e.stopPropagation(); selectLandmark(idx); }});
    pinLayer.appendChild(pin);
  }});

  // Add Start (A) and Goal (B) dynamic rover waypoint pins
  const pinA = document.createElement("div");
  pinA.className = "pin rover-start";
  pinA.id = "roverPinA";
  pinA.innerHTML = `<div class="pin-tag">A · Start</div><div class="pin-stem"></div><div class="pin-dot"></div>`;
  pinA.style.display = "none";
  pinLayer.appendChild(pinA);

  const pinB = document.createElement("div");
  pinB.className = "pin rover-goal";
  pinB.id = "roverPinB";
  pinB.innerHTML = `<div class="pin-tag">B · Goal</div><div class="pin-stem"></div><div class="pin-dot"></div>`;
  pinB.style.display = "none";
  pinLayer.appendChild(pinB);
}}

function projectUVToScreen(s, u, v, exag, rect) {{
  if (is3D && lastMVP) {{
    const x = (u - 0.5) * 2.0;
    const z = (v - 0.5) * 2.0;
    const y = terrainWorldY(s, u, v, exag);
    return project3D(lastMVP, [x, y, z], rect.width, rect.height);
  }}
  const side = Math.min(rect.width, rect.height);
  return [(rect.width - side) * 0.5 + u * side, (rect.height - side) * 0.5 + v * side];
}}

function updatePins() {{
  const s = DECODED[activeIdx];
  const rect = canvas.getBoundingClientRect();
  const exag = parseFloat(exagSlider.value);

  pinLayer.querySelectorAll(".lm-pin").forEach(pin => {{
    if (!showPins) {{ pin.style.display = "none"; return; }}
    pin.style.display = "flex";
    const idx = parseInt(pin.dataset.idx, 10);
    const lm = s.landmarks[idx];
    const u = Math.max(0, Math.min(1, lm.east_m / (s.W * s.pixelScale)));
    const v = Math.max(0, Math.min(1, lm.south_m / (s.H * s.pixelScale)));
    pin.classList.toggle("selected", idx === selectedLm);
    const proj = projectUVToScreen(s, u, v, exag, rect);
    if (!proj) {{ pin.style.opacity = "0"; return; }}
    pin.style.opacity = "1";
    pin.style.left = `${{proj[0]}}px`;
    pin.style.top = `${{proj[1]}}px`;
  }});

  const pinA = document.getElementById("roverPinA");
  const pinB = document.getElementById("roverPinB");
  if (pinA) {{
    if (pickStartUV) {{
      const p = projectUVToScreen(s, pickStartUV[0], pickStartUV[1], exag, rect);
      pinA.style.display = p ? "flex" : "none";
      if (p) {{ pinA.style.left = `${{p[0]}}px`; pinA.style.top = `${{p[1]}}px`; }}
    }} else {{ pinA.style.display = "none"; }}
  }}
  if (pinB) {{
    if (pickGoalUV) {{
      const p = projectUVToScreen(s, pickGoalUV[0], pickGoalUV[1], exag, rect);
      pinB.style.display = p ? "flex" : "none";
      if (p) {{ pinB.style.left = `${{p[0]}}px`; pinB.style.top = `${{p[1]}}px`; }}
    }} else {{ pinB.style.display = "none"; }}
  }}
}}

function drawRoverOverlay(s, exag, mvp) {{
  if (!currentRoute || currentRoute.samples.length < 2) return;
  const smps = currentRoute.samples;
  const maxLim = parseFloat(maxSlopeSlider.value);
  const data = [];
  const halfW = is3D ? 0.017 : 0.015;
  const liftY = is3D ? 0.018 : 0.0;

  // 1. Build 3D slope-colored route ribbon (triangle strip expanded to triangles)
  const leftPts = [], rightPts = [], cols = [];
  for (let i = 0; i < smps.length; i++) {{
    const p = smps[i];
    const x = (p.u - 0.5) * 2.0;
    const z = (p.v - 0.5) * 2.0;
    const y = is3D ? (terrainWorldY(s, p.u, p.v, exag) + liftY) : 0.0;

    const pPrev = smps[Math.max(0, i - 1)];
    const pNext = smps[Math.min(smps.length - 1, i + 1)];
    let tx = (pNext.u - pPrev.u) * 2.0;
    let tz = (pNext.v - pPrev.v) * 2.0;
    const tl = Math.hypot(tx, tz) || 1.0;
    tx /= tl; tz /= tl;
    const nx = -tz * halfW, nz = tx * halfW;

    leftPts.push([x + nx, y, z + nz]);
    rightPts.push([x - nx, y, z - nz]);

    if (p.slope < 10.0) cols.push([0.24, 0.85, 0.45, 0.96]);
    else if (p.slope <= maxLim) cols.push([0.98, 0.68, 0.14, 0.96]);
    else cols.push([0.98, 0.34, 0.34, 0.96]);
  }}

  function pushVert(pt, col) {{
    if (is3D) data.push(pt[0], pt[1], pt[2], col[0], col[1], col[2], col[3]);
    else data.push(pt[0], -pt[2], 0.0, col[0], col[1], col[2], col[3]);
  }}

  for (let i = 0; i < smps.length - 1; i++) {{
    pushVert(leftPts[i], cols[i]);
    pushVert(rightPts[i], cols[i]);
    pushVert(leftPts[i + 1], cols[i + 1]);
    pushVert(rightPts[i], cols[i]);
    pushVert(rightPts[i + 1], cols[i + 1]);
    pushVert(leftPts[i + 1], cols[i + 1]);
  }}

  // 2. Build animated 3D Artemis Lunar Rover directional chevron marker
  const rv = getRoverSampleAt(roverProgress);
  if (rv) {{
    const rx = (rv.u - 0.5) * 2.0;
    const rz = (rv.v - 0.5) * 2.0;
    const ry = is3D ? (terrainWorldY(s, rv.u, rv.v, exag) + liftY + 0.025) : 0.0;
    let hx = rv.du, hz = rv.dv;
    const hl = Math.hypot(hx, hz) || 1.0;
    hx /= hl; hz /= hl;
    const px = -hz, pz = hx;
    const sz = is3D ? 0.055 : 0.045;
    const nose = [rx + hx * sz * 1.2, ry, rz + hz * sz * 1.2];
    const rearL = [rx - hx * sz * 0.7 + px * sz * 0.75, ry, rz - hz * sz * 0.7 + pz * sz * 0.75];
    const rearR = [rx - hx * sz * 0.7 - px * sz * 0.75, ry, rz - hz * sz * 0.7 - pz * sz * 0.75];
    const topPeak = [rx, ry + (is3D ? 0.045 : 0.0), rz];
    const cBright = [1.0, 0.98, 0.85, 1.0];
    const cGold = [0.22, 0.82, 1.0, 1.0];
    pushVert(nose, cBright); pushVert(rearL, cGold); pushVert(rearR, cGold);
    if (is3D) {{
      pushVert(nose, cBright); pushVert(rearL, cGold); pushVert(topPeak, cBright);
      pushVert(nose, cBright); pushVert(topPeak, cBright); pushVert(rearR, cGold);
      pushVert(rearL, cGold); pushVert(rearR, cGold); pushVert(topPeak, cBright);
    }}
  }}

  gl.useProgram(progOv);
  gl.uniformMatrix4fv(gl.getUniformLocation(progOv, "u_mvp"), false, mvp);
  gl.bindVertexArray(vaoOv);
  gl.bindBuffer(gl.ARRAY_BUFFER, ovBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.drawArrays(gl.TRIANGLES, 0, data.length / 7);
  gl.disable(gl.BLEND);
}}

function loadSite(idx) {{
  activeIdx = idx;
  const s = DECODED[idx];
  document.getElementById("siteTitle").textContent = s.title;
  document.getElementById("siteDesc").textContent = s.description;
  document.getElementById("siteMetrics").textContent = s.metricsLine;
  azSlider.value = s.defaultAz;
  elSlider.value = s.defaultEl;
  exagSlider.value = s.defaultExag;
  panX = 0.0; panZ = 0.0; camDist = 2.75;
  pickStartUV = null; pickGoalUV = null; currentRoute = null; drivingRover = false;
  document.getElementById("driveRoverBtn").classList.remove("rover-active");
  document.getElementById("driveRoverBtn").textContent = "▶ Drive Rover";
  routeStepHint.textContent = "Ready";
  profileCard.classList.remove("visible");

  const packed = new Float32Array(s.H * s.W * 4);
  for (let i = 0; i < s.H * s.W; i++) {{
    packed[4*i] = s.hArr[i];
    packed[4*i+1] = s.aArr[i];
    packed[4*i+2] = s.uArr[i];
    packed[4*i+3] = s.hzArr[i];
  }}
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, s.W, s.H, 0, gl.RGBA, gl.FLOAT, packed);

  uploadSolarTexture(s, Math.min(12.0, s.defaultEl));
  buildLandmarksUI();
  render();
}}

function bindCommonUniforms(prog, s, az, el, exag) {{
  gl.uniform1i(gl.getUniformLocation(prog, "u_tex"), 0);
  gl.uniform1i(gl.getUniformLocation(prog, "u_solarTex"), 1);
  gl.uniform2f(gl.getUniformLocation(prog, "u_res"), s.W, s.H);
  gl.uniform1f(gl.getUniformLocation(prog, "u_scale"), s.pixelScale);
  gl.uniform2f(gl.getUniformLocation(prog, "u_hRange"), s.h.min, s.h.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_aRange"), s.a.min, s.a.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_uRange"), s.u.min, s.u.max);
  gl.uniform1f(gl.getUniformLocation(prog, "u_azRad"), az * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_elRad"), el * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_exag"), exag);
  gl.uniform1i(gl.getUniformLocation(prog, "u_mode"), mode);
}}

const IDENTITY_MAT4 = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

function render() {{
  resizeCanvas();
  const s = DECODED[activeIdx];
  const az = parseFloat(azSlider.value), el = parseFloat(elSlider.value), exag = parseFloat(exagSlider.value);
  document.getElementById("azVal").textContent = az.toFixed(1) + "°";
  document.getElementById("elVal").textContent = el.toFixed(1) + "°";
  document.getElementById("exagVal").textContent = exag.toFixed(1) + "×";

  gl.clearColor(0.02, 0.03, 0.055, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, solarTex);

  if (is3D) {{
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(prog3d);
    bindCommonUniforms(prog3d, s, az, el, exag);

    const worldSpan = Math.max(s.W, s.H) * s.pixelScale;
    const minY = ((s.h.min - s.hMean) * exag) / (0.5 * worldSpan) - 0.08;
    const eye = [
      panX + camDist * Math.cos(camPitch) * Math.sin(camYaw),
      camDist * Math.sin(camPitch),
      panZ + camDist * Math.cos(camPitch) * Math.cos(camYaw),
    ];
    const proj = mat4Persp(42 * Math.PI / 180, canvas.width / canvas.height, 0.05, 30.0);
    const view = mat4LookAt(eye, [panX, 0.0, panZ], [0, 1, 0]);
    const mvp = mat4Mul(proj, view);
    lastMVP = mvp;

    gl.uniformMatrix4fv(gl.getUniformLocation(prog3d, "u_mvp"), false, mvp);
    gl.uniform1f(gl.getUniformLocation(prog3d, "u_hMean"), s.hMean);
    gl.uniform1f(gl.getUniformLocation(prog3d, "u_worldSpan"), worldSpan);
    gl.uniform1f(gl.getUniformLocation(prog3d, "u_skirtY"), minY);

    gl.bindVertexArray(vao3d);
    gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_INT, 0);
    drawRoverOverlay(s, exag, mvp);
  }} else {{
    gl.disable(gl.DEPTH_TEST);
    const side = Math.min(canvas.width, canvas.height);
    const ox = Math.floor((canvas.width - side) * 0.5);
    const oy = Math.floor((canvas.height - side) * 0.5);
    gl.viewport(ox, oy, side, side);
    gl.useProgram(prog2d);
    bindCommonUniforms(prog2d, s, az, el, exag);
    gl.bindVertexArray(vao2d);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    drawRoverOverlay(s, exag, IDENTITY_MAT4);
  }}
  updatePins();
}}

// --- Exact 3D displaced terrain raycaster (used for hover telemetry AND Start/Goal clicking!) ---
function raycastTerrain(clientX, clientY) {{
  const s = DECODED[activeIdx];
  const rect = canvas.getBoundingClientRect();
  if (!is3D) {{
    const side = Math.min(rect.width, rect.height);
    const u = (clientX - rect.left - (rect.width - side) * 0.5) / side;
    const v = (clientY - rect.top - (rect.height - side) * 0.5) / side;
    return (u >= 0 && u <= 1 && v >= 0 && v <= 1) ? [u, v] : null;
  }}
  const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
  const aspect = rect.width / rect.height;
  const tFov = Math.tan(21 * Math.PI / 180);
  const eye = [
    panX + camDist * Math.cos(camPitch) * Math.sin(camYaw),
    camDist * Math.sin(camPitch),
    panZ + camDist * Math.cos(camPitch) * Math.cos(camYaw),
  ];
  let fx = panX - eye[0], fy = -eye[1], fz = panZ - eye[2];
  const fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
  let rx = -fz, ry = 0, rz = fx;
  const rl = Math.hypot(rx, rz); rx /= rl; rz /= rl;
  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  let dx = fx + nx * aspect * tFov * rx + ny * tFov * ux;
  let dy = fy + ny * tFov * uy;
  let dz = fz + nx * aspect * tFov * rz + ny * tFov * uz;
  const dl = Math.hypot(dx, dy, dz); dx /= dl; dy /= dl; dz /= dl;

  const exag = parseFloat(exagSlider.value);
  const tMax = camDist + 3.5;
  const steps = 130;
  let prevT = 0.05;
  for (let i = 1; i <= steps; i++) {{
    const t = 0.05 + (i / steps) * tMax;
    const px = eye[0] + t * dx, py = eye[1] + t * dy, pz = eye[2] + t * dz;
    const u = px * 0.5 + 0.5, v = pz * 0.5 + 0.5;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1) {{
      const ty = terrainWorldY(s, u, v, exag);
      if (py <= ty) {{
        // Binary search refine exact surface hit
        let lo = prevT, hi = t;
        for (let b = 0; b < 7; b++) {{
          const mid = 0.5 * (lo + hi);
          const mx = eye[0] + mid * dx, my = eye[1] + mid * dy, mz = eye[2] + mid * dz;
          const mu = Math.max(0, Math.min(1, mx * 0.5 + 0.5));
          const mv = Math.max(0, Math.min(1, mz * 0.5 + 0.5));
          if (my <= terrainWorldY(s, mu, mv, exag)) hi = mid; else lo = mid;
        }}
        const hx = eye[0] + hi * dx, hz = eye[2] + hi * dz;
        return [Math.max(0, Math.min(1, hx * 0.5 + 0.5)), Math.max(0, Math.min(1, hz * 0.5 + 0.5))];
      }}
    }}
    prevT = t;
  }}
  return null;
}}

// --- Pointer orbit/pan/zoom + Rover Start/Goal click + Hover Telemetry ---
let dragging = false, downX = 0, downY = 0, lastX = 0, lastY = 0;
canvas.addEventListener("pointerdown", e => {{
  downX = lastX = e.clientX;
  downY = lastY = e.clientY;
  if (is3D) {{
    dragging = true;
    canvas.setPointerCapture(e.pointerId);
  }}
}});
canvas.addEventListener("pointerup", e => {{
  const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
  dragging = false;
  if (routePickMode && moved < 6) {{
    const hit = raycastTerrain(e.clientX, e.clientY);
    if (hit) {{
      if (!pickStartUV || (pickStartUV && pickGoalUV)) {{
        pickStartUV = hit;
        pickGoalUV = null;
        currentRoute = null;
        profileCard.classList.remove("visible");
        routeStepHint.textContent = "Click Goal (B) on terrain";
        render();
      }} else {{
        pickGoalUV = hit;
        recomputeRouteIfReady();
      }}
    }}
  }}
}});
canvas.addEventListener("pointermove", e => {{
  if (dragging && is3D) {{
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (e.shiftKey || e.buttons === 2) {{
      const k = camDist * 0.0018;
      panX -= (Math.cos(camYaw) * dx + Math.sin(camYaw) * dy) * k;
      panZ -= (-Math.sin(camYaw) * dx + Math.cos(camYaw) * dy) * k;
      panX = Math.max(-1.0, Math.min(1.0, panX));
      panZ = Math.max(-1.0, Math.min(1.0, panZ));
    }} else {{
      camYaw -= dx * 0.008;
      camPitch = Math.max(0.16, Math.min(1.52, camPitch + dy * 0.007));
    }}
    render();
    return;
  }}
  const s = DECODED[activeIdx];
  const hit = raycastTerrain(e.clientX, e.clientY);
  if (hit) {{
    const [u, v] = hit;
    const col = Math.max(0, Math.min(s.W - 1, Math.floor(u * s.W)));
    const row = Math.max(0, Math.min(s.H - 1, Math.floor(v * s.H)));
    const idx = row * s.W + col;
    const slope = s.hzArr[idx];
    const sol = s.solarArr ? (s.solarArr[idx] * 100.0).toFixed(0) + "%" : "—";
    const status = slope < 10.0 ? "SAFE (<10°)" : (slope < 15.0 ? "CAUTION (10–15°)" : "HAZARD (>15°)");
    document.getElementById("telemetry").innerHTML =
      `<div><span class="k">Coords:</span> E ${{(col*s.pixelScale).toFixed(1)}}m, S ${{(row*s.pixelScale).toFixed(1)}}m</div>` +
      `<div><span class="k">Elevation:</span> ${{s.hArr[idx].toFixed(2)}} m (±${{s.uArr[idx].toFixed(2)}}m)</div>` +
      `<div><span class="k">Slope (+2σ):</span> ${{slope.toFixed(1)}}° (${{status}})</div>` +
      `<div><span class="k">Solar Day Vis:</span> ${{sol}} (at ${{s.solarElDeg.toFixed(0)}}° el)</div>`;
  }}
}});
canvas.addEventListener("wheel", e => {{
  if (!is3D) return;
  e.preventDefault();
  camDist = Math.max(1.25, Math.min(5.2, camDist * (1 + e.deltaY * 0.0012)));
  render();
}}, {{ passive: false }});
canvas.addEventListener("contextmenu", e => e.preventDefault());

// Scrubbing on the Elevation Profile canvas moves the 3D rover live!
let scrubbingProfile = false;
function scrubProfileAt(clientX) {{
  if (!currentRoute) return;
  const rect = profileCanvas.getBoundingClientRect();
  const padL = 44, padR = 36;
  const frac = (clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR);
  roverProgress = Math.max(0, Math.min(1, frac));
  drawProfileChart();
  render();
}}
profileCanvas.addEventListener("pointerdown", e => {{ scrubbingProfile = true; scrubProfileAt(e.clientX); }});
window.addEventListener("pointermove", e => {{ if (scrubbingProfile) scrubProfileAt(e.clientX); }});
window.addEventListener("pointerup", () => {{ scrubbingProfile = false; }});

// --- Controls Wiring ---
document.querySelectorAll(".site-pill").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".site-pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    loadSite(parseInt(btn.dataset.idx, 10));
  }});
}});
azSlider.addEventListener("input", render);
exagSlider.addEventListener("input", render);

let solarDebounce = null;
elSlider.addEventListener("input", () => {{
  render();
  if (mode === 5) {{
    clearTimeout(solarDebounce);
    solarDebounce = setTimeout(() => {{
      const s = DECODED[activeIdx];
      uploadSolarTexture(s, parseFloat(elSlider.value));
      recomputeRouteIfReady();
      render();
    }}, 90);
  }}
}});

maxSlopeSlider.addEventListener("input", () => {{
  document.getElementById("maxSlopeVal").textContent = parseFloat(maxSlopeSlider.value).toFixed(1) + "°";
  recomputeRouteIfReady();
}});

document.querySelectorAll(".mode-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active", "solar-active"));
    mode = parseInt(btn.dataset.mode, 10);
    btn.classList.add(mode === 5 ? "solar-active" : "active");
    if (mode === 5) {{
      const s = DECODED[activeIdx];
      const targetEl = Math.min(parseFloat(elSlider.value), 25.0);
      if (Math.abs(s.solarElDeg - targetEl) > 0.5) {{
        uploadSolarTexture(s, targetEl);
      }}
    }}
    render();
  }});
}});

const routePickBtn = document.getElementById("routePickBtn");
routePickBtn.addEventListener("click", () => {{
  routePickMode = !routePickMode;
  routePickBtn.classList.toggle("rover-active", routePickMode);
  canvas.classList.toggle("route-pick", routePickMode);
  routePickBtn.textContent = routePickMode ? "✓ Click 2 Points" : "Plot Start → Goal";
  routeStepHint.textContent = routePickMode ? "Click Start (A) on terrain" : "Ready";
  document.getElementById("hudHint").textContent = routePickMode
    ? "Rover Route Mode: Click Start (A) then Goal (B) on the terrain · Drag still orbits 3D!"
    : (is3D ? "Drag to orbit 3D · Scroll to zoom · Shift+drag to pan · Click pins to inspect"
            : "Top-down orthographic map · Hover for exact telemetry · Click pins to inspect");
}});

document.getElementById("presetRouteBtn").addEventListener("click", loadDemoRoute);
document.getElementById("clearRouteBtn").addEventListener("click", () => {{
  pickStartUV = null; pickGoalUV = null; currentRoute = null; drivingRover = false;
  document.getElementById("driveRoverBtn").classList.remove("rover-active");
  document.getElementById("driveRoverBtn").textContent = "▶ Drive Rover";
  routeStepHint.textContent = "Cleared";
  profileCard.classList.remove("visible");
  render();
}});

const v3Btn = document.getElementById("view3dBtn"), v2Btn = document.getElementById("view2dBtn");
v3Btn.addEventListener("click", () => {{
  is3D = true; v3Btn.classList.add("active"); v2Btn.classList.remove("active");
  canvas.classList.remove("mode-2d");
  if (!routePickMode) document.getElementById("hudHint").textContent = "Drag to orbit 3D · Scroll to zoom · Shift+drag to pan · Click pins to inspect";
  render();
}});
v2Btn.addEventListener("click", () => {{
  is3D = false; v2Btn.classList.add("active"); v3Btn.classList.remove("active");
  canvas.classList.add("mode-2d");
  if (!routePickMode) document.getElementById("hudHint").textContent = "Top-down orthographic map · Hover for exact telemetry · Click pins to inspect";
  render();
}});

const pinsBtn = document.getElementById("pinsBtn");
pinsBtn.addEventListener("click", () => {{
  showPins = !showPins;
  pinsBtn.textContent = showPins ? "Pins: On" : "Pins: Off";
  pinsBtn.classList.toggle("active", showPins);
  updatePins();
}});
document.getElementById("resetCamBtn").addEventListener("click", () => {{
  camYaw = 0.58; camPitch = 0.72; camDist = 2.75; panX = 0.0; panZ = 0.0;
  selectedLm = -1; lmCallout.style.display = "none";
  document.querySelectorAll(".lm-item").forEach(el => el.classList.remove("active"));
  render();
}});

const animSunBtn = document.getElementById("animSunBtn");
const animCamBtn = document.getElementById("animCamBtn");
const driveRoverBtn = document.getElementById("driveRoverBtn");

function anyAnim() {{ return animSun || animCam || drivingRover; }}
function loop() {{
  if (!anyAnim()) return;
  if (animSun) azSlider.value = ((parseFloat(azSlider.value) + 0.7) % 360.0).toFixed(1);
  if (animCam && is3D) camYaw += 0.008;
  if (drivingRover && currentRoute) {{
    roverProgress += 0.0045;
    if (roverProgress >= 1.0) roverProgress = 0.0;
    drawProfileChart();
  }}
  render();
  requestAnimationFrame(loop);
}}

animSunBtn.addEventListener("click", () => {{
  const was = anyAnim();
  animSun = !animSun;
  animSunBtn.classList.toggle("active", animSun);
  animSunBtn.textContent = animSun ? "⏸ Pause Sun" : "▶ Orbit Sun";
  if (!was && anyAnim()) requestAnimationFrame(loop);
}});
animCamBtn.addEventListener("click", () => {{
  const was = anyAnim();
  animCam = !animCam;
  animCamBtn.classList.toggle("active", animCam);
  animCamBtn.textContent = animCam ? "⏸ Stop Spin" : "↻ Spin 3D";
  if (!was && anyAnim()) requestAnimationFrame(loop);
}});
driveRoverBtn.addEventListener("click", () => {{
  if (!currentRoute) loadDemoRoute();
  if (!currentRoute) return;
  const was = anyAnim();
  drivingRover = !drivingRover;
  driveRoverBtn.classList.toggle("rover-active", drivingRover);
  driveRoverBtn.textContent = drivingRover ? "⏸ Pause Rover" : "▶ Drive Rover";
  if (!was && anyAnim()) requestAnimationFrame(loop);
}});

loadSite(0);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
