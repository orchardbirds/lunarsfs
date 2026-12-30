"""Standalone interactive HTML/WebGL2 3D Lunar Relighting, Split-Wipe, Cold-Trap & Rover Mission Viewer.

Generates a single zero-dependency .html file that runs a GPU McEwen Lunar-Lambert +
ray-marched cast-shadow fragment shader on a 3D displaced lunar terrain mesh (with 2D
top-down toggle) in any browser. Features:
  - True 3D interactive orbit/tilt/pan/zoom + cutaway lunar pedestal
  - Live 3D & 2D Before/After Split-Screen Wipe (coarse NASA LOLA Prior | LunarSFS 3D)
  - Real-time GPU Sun relighting, Elevation, Albedo, Uncertainty σ_z, Artemis Hazards,
    Lunar Day Solar Vis %, Water-Ice Cold-Traps (T_max K), and Direct-to-Earth (DTE %) layers
  - Uncertainty-aware Artemis Rover A* Mission Simulator (Power/Battery SoC, Thermal
    Cold-Soak, Earth DTE Comms, animated 3D rover chevron, and scrubbable profile chart)
  - 3D-projected clickable landmark pins with callout cards
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _encode_uint16_field(arr: np.ndarray) -> tuple[str, float, float]:
    """Quantize a 2D float array to uint16 base64 for compact, lossless-grade browser transfer."""
    arr = np.asarray(arr, dtype=np.float32)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    span = max(vmax - vmin, 1e-6)
    norm = np.clip((arr - vmin) / span, 0.0, 1.0)
    q = np.round(norm * 65535.0).astype("<u2")
    return base64.b64encode(q.tobytes()).decode("ascii"), vmin, vmax


def _to_np32(arr: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float32)
    return np.asarray(arr, dtype=np.float32)


def _fallback_prior_height(h_np: np.ndarray, pixel_scale: float) -> np.ndarray:
    """Create a smooth LOLA-scale low-pass height field when no external prior DEM is supplied."""
    sigma = float(np.clip(8.0 / max(pixel_scale, 0.25), 3.0, 9.0))
    radius = max(2, int(round(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    t = torch.from_numpy(h_np)[None, None]
    t = F.pad(t, (radius, radius, radius, radius), mode="reflect")
    t = F.conv2d(t, k1.view(1, 1, 1, -1))
    t = F.conv2d(t, k1.view(1, 1, -1, 1))
    return t[0, 0].numpy().astype(np.float32)


def export_interactive_viewer(
    height: torch.Tensor | np.ndarray,
    albedo: torch.Tensor | np.ndarray,
    out_path: str | Path,
    pixel_scale: float = 0.5,
    uncertainty: torch.Tensor | np.ndarray | None = None,
    hazard_score: torch.Tensor | np.ndarray | None = None,
    prior_height: torch.Tensor | np.ndarray | None = None,
    temp_max_k: torch.Tensor | np.ndarray | None = None,
    dte_vis: torch.Tensor | np.ndarray | None = None,
    is_psr: bool = False,
    title: str = "LunarSFS Interactive 3D Lunar Viewer",
    subtitle: str = "Real-time GPU McEwen Lunar-Lambert BRDF · 3D Split Wipe · Artemis Rover Mission Simulator",
    landmarks: list[dict[str, object]] | None = None,
    rover_mission: dict[str, object] | None = None,
) -> Path:
    """Write a standalone single-site 3D interactive WebGL2 relighting & rover-planning HTML file."""
    h_np = _to_np32(height)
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
        "prior_height": prior_height,
        "temp_max_k": temp_max_k,
        "dte_vis": dte_vis,
        "is_psr": is_psr,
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


def encode_site_payload(s: dict[str, object]) -> dict[str, object]:
    """Encode a site dictionary into compact uint16 base64 WebGL2 viewer JSON payload."""
    scale = float(s["pixel_scale"])
    h_np = _to_np32(s["height"])
    a_np = _to_np32(s["albedo"])
    H, W = h_np.shape

    u_raw = s.get("uncertainty")
    u_np = _to_np32(u_raw) if u_raw is not None else np.zeros_like(h_np)

    hz_raw = s.get("hazard_score")
    if hz_raw is not None:
        hz_np = _to_np32(hz_raw)
    else:
        gy, gx = np.gradient(h_np, scale)
        hz_np = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)

    p_raw = s.get("prior_height")
    if p_raw is not None:
        p_np = _to_np32(p_raw)
        if p_np.shape != (H, W):
            p_np = (
                F.interpolate(
                    torch.from_numpy(p_np)[None, None],
                    size=(H, W),
                    mode="bilinear",
                    align_corners=True,
                )[0, 0]
                .numpy()
                .astype(np.float32)
            )
        # Align datum offset cleanly so the 3D split-wipe compares shape without a step cliff
        p_np = p_np + float(np.mean(h_np) - np.mean(p_np))
    else:
        p_np = _fallback_prior_height(h_np, scale)

    is_psr = bool(s.get("is_psr", False))
    t_raw = s.get("temp_max_k")
    if t_raw is not None:
        t_np = _to_np32(t_raw)
        if t_np.shape != (H, W):
            t_np = (
                F.interpolate(
                    torch.from_numpy(t_np)[None, None],
                    size=(H, W),
                    mode="bilinear",
                    align_corners=True,
                )[0, 0]
                .numpy()
                .astype(np.float32)
            )
    else:
        t_np = np.full((H, W), 85.0 if is_psr else 365.0, dtype=np.float32)

    d_raw = s.get("dte_vis")
    if d_raw is not None:
        d_np = np.clip(_to_np32(d_raw), 0.0, 1.0)
        if d_np.shape != (H, W):
            d_np = (
                F.interpolate(
                    torch.from_numpy(d_np)[None, None],
                    size=(H, W),
                    mode="bilinear",
                    align_corners=True,
                )[0, 0]
                .numpy()
                .astype(np.float32)
            )
    else:
        d_np = np.full((H, W), 0.0 if is_psr else 1.0, dtype=np.float32)

    h_b64, h_min, h_max = _encode_uint16_field(h_np)
    a_b64, a_min, a_max = _encode_uint16_field(a_np)
    u_b64, u_min, u_max = _encode_uint16_field(u_np)
    hz_b64, hz_min, hz_max = _encode_uint16_field(hz_np)
    p_b64, p_min, p_max = _encode_uint16_field(p_np)
    t_b64, t_min, t_max = _encode_uint16_field(t_np)
    d_b64, d_min, d_max = _encode_uint16_field(d_np)

    span_w = W * scale
    span_h = H * scale
    default_mission = s.get("rover_mission") or {
        "start": [round(span_w * 0.16, 1), round(span_h * 0.20, 1)],
        "goal": [round(span_w * 0.84, 1), round(span_h * 0.80, 1)],
        "max_slope_deg": 15.0,
    }

    return {
        "key": str(s["key"]),
        "title": str(s["title"]),
        "badge": str(s.get("badge", "NASA LROC NAC")),
        "body": str(s.get("body", "moon")),
        "category": str(s.get("category", "nasa_hd")),
        "description": str(s.get("description", "")),
        "metricsLine": str(s.get("metrics_line", "")),
        "priorLabel": str(s.get("prior_label", "NASA LOLA Prior")),
        "isPsr": is_psr,
        "latDeg": float(s.get("lat_deg", -89.67 if is_psr else 20.19)),
        "lonDeg": float(s.get("lon_deg", 129.78 if is_psr else 30.77)),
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
        "p": {"b64": p_b64, "min": p_min, "max": p_max},
        "t": {"b64": t_b64, "min": t_min, "max": t_max},
        "d": {"b64": d_b64, "min": d_min, "max": d_max},
    }


def export_multisite_demo(
    sites: list[dict[str, object]],
    out_path: str | Path,
    page_title: str = "LunarSFS — Turning Moon Shadows into 3D",
    page_subtitle: str = "Real NASA ShadowCam & LROC NAC Photometric Stereo · 3D Spin-the-Planet Globe · Live In-Browser ML · Artemis Rover Simulator",
    show_showcase_footer: bool = True,
    enable_globe: bool = False,
    globe_texture_url: str = "assets/moon_wac_1024.jpg",
    atlas_manifest_url: str = "atlas/atlas_manifest.json",
    enable_ml_lab: bool = False,
    onnx_model_url: str = "models/solar_unet_v1.onnx",
    ort_js_url: str = "vendor/ort/ort.wasm.min.js",
    ort_wasm_prefix: str = "vendor/ort/",
) -> Path:
    """Export a single- or multi-site interactive 3D + 2D WebGL2 lunar mission showcase."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoded_sites: list[dict[str, object]] = [encode_site_payload(s) for s in sites]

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
  <details class="more-drawer">
    <summary>▸ Quick Start (<code>pip install lunarsfs</code>) · Scientific Highlights · NeurIPS Preprint</summary>
    <div class="cards" style="margin-top:14px;">
      <div class="card">
        <h3>Real NASA ShadowCam PSR</h3>
        <p>Full-diameter 1+2-bounce macro-wall radiosity recovers 2 m/px craters across 1 km² of Shackleton Crater's 100% permanently shadowed floor (HF r: 0.38 → 0.73, +92%).</p>
      </div>
      <div class="card">
        <h3>Sub-Meter Ice Cold-Traps</h3>
        <p>Coupled shortwave + warm-wall thermal IR equilibrium maps peak temperatures T_max(x,y), Hertz–Knudsen H₂O sublimation rates, and &lt;110 K surface water-ice cold traps.</p>
      </div>
      <div class="card">
        <h3>Artemis Rover Mission Sim</h3>
        <p>Uncertainty-aware A* routes with +2σ slope margins, VIPER/LTV battery &amp; thermal cold-soak budgets, and Direct-to-Earth (DTE) radio line-of-sight across lunar libration.</p>
      </div>
      <div class="card">
        <h3>Multi-World Foundation ML</h3>
        <p>1.03M-param self-supervised SolarConditionedUNet trained across 7 Solar System worlds (zero ground-truth DEMs) runs live in browser WASM (&lt;1 µm parity vs PyTorch).</p>
      </div>
    </div>
    <pre><code>pip install lunarsfs
lunarsfs app                                       # Launch local LunarSFS Studio ("Click Any Spot on 18 Worlds")
lunarsfs reconstruct --lat -89.45 --lon 222.70     # Any lunar coordinate (auto LROC NAC or ShadowCam!)
lunarsfs shadowcam                                 # Real NASA ShadowCam Shackleton Crater PSR (2 m/px)</code></pre>
  </details>"""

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
    --ice: #67e8f9; --dte: #34d399;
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
    max-width: 1380px; margin: 0 auto; padding: 10px 22px;
    display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand h1 {{ margin: 0; font-size: 17.5px; letter-spacing: 0.25px; background: linear-gradient(90deg, #f8fafc, #9ecbff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  .brand p {{ margin: 1px 0 0; font-size: 11.4px; color: var(--muted); }}
  .main-tabs {{
    display: inline-flex; gap: 4px; padding: 4px; border-radius: 12px;
    background: #090e18; border: 1px solid var(--border);
  }}
  .main-tab {{
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 8px; padding: 6.5px 14px; font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: 0.15s ease; display: inline-flex; align-items: center; gap: 6px;
  }}
  .main-tab:hover {{ color: #fff; background: rgba(255,255,255,0.04); }}
  .main-tab.active {{
    background: rgba(88, 166, 255, 0.18); border-color: rgba(88, 166, 255, 0.65); color: #e0f2fe;
    box-shadow: 0 2px 10px rgba(56, 189, 248, 0.18);
  }}
  .main-tab.ml-tab.active {{
    background: rgba(168, 85, 247, 0.22); border-color: rgba(192, 132, 252, 0.72); color: #f3e8ff;
    box-shadow: 0 2px 12px rgba(168, 85, 247, 0.25);
  }}
  .header-links {{ display: flex; align-items: center; gap: 7px; }}
  .gh-link {{
    font-size: 11.6px; color: #9ecbff; text-decoration: none; border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 99px; background: #131b2b; transition: 0.15s;
  }}
  .gh-link:hover {{ border-color: var(--accent); color: #fff; }}
  .tab-hidden {{ display: none !important; }}
  .site-bar {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    margin-bottom: 12px; padding: 8px 12px; border-radius: 12px;
    background: rgba(16, 22, 34, 0.78); border: 1px solid var(--border);
  }}
  .site-bar-left {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .site-select {{
    background: #0b111e; color: #f1f5f9; border: 1px solid rgba(88, 166, 255, 0.45);
    border-radius: 8px; padding: 6px 10px; font-size: 12.6px; font-weight: 600; cursor: pointer; max-width: 340px;
  }}
  .feat-chip {{
    background: #141d2e; color: #cbd5e1; border: 1px solid var(--border);
    border-radius: 99px; padding: 4.5px 10px; font-size: 11.4px; font-weight: 600; cursor: pointer; transition: 0.15s;
  }}
  .feat-chip:hover {{ border-color: var(--accent); color: #fff; }}
  .feat-chip.active {{ background: rgba(88, 166, 255, 0.2); border-color: var(--accent); color: #9ecbff; }}
  .insp-tabs {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; padding: 3px;
    background: #090e18; border: 1px solid var(--border); border-radius: 10px;
  }}
  .insp-tab {{
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 7px; padding: 6px 6px; font-size: 11.5px; font-weight: 600; cursor: pointer; transition: 0.15s;
  }}
  .insp-tab:hover {{ color: #e2e8f0; }}
  .insp-tab.active {{ background: #182336; border-color: rgba(88, 166, 255, 0.55); color: #e0f2fe; }}
  .insp-pane {{ display: none; flex-direction: column; gap: 10px; }}
  .insp-pane.active {{ display: flex; }}
  .more-drawer {{
    margin-top: 22px; background: rgba(16, 22, 34, 0.72); border: 1px solid var(--border);
    border-radius: 12px; padding: 12px 16px;
  }}
  .more-drawer summary {{
    cursor: pointer; font-size: 12.6px; font-weight: 600; color: #9ecbff; list-style: none;
    user-select: none;
  }}
  .more-drawer summary::-webkit-details-marker {{ display: none; }}
  .pills {{ display: flex; flex-direction: column; gap: 5px; max-height: 290px; overflow-y: auto; padding-right: 2px; }}
  .site-pill {{
    background: #141c2b; color: var(--text); border: 1px solid var(--border); text-align: left;
    border-radius: 8px; padding: 6.5px 10px; font-size: 11.8px; cursor: pointer; transition: 0.15s;
  }}
  .site-pill:hover {{ border-color: var(--accent); }}
  .site-pill.active {{ background: var(--accent); color: #07101d; border-color: var(--accent); font-weight: 600; }}
  .wrap {{ max-width: 1380px; margin: 0 auto; padding: 16px 22px 36px; }}
  .site-banner {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    margin-bottom: 14px;
  }}
  .site-banner h2 {{ margin: 0; font-size: 17px; }}
  .site-banner .sub {{ margin: 3px 0 0; font-size: 13px; color: var(--muted); max-width: 800px; }}
  .metrics-chip {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.8px;
    background: #141d2c; border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; color: #9ecbff;
  }}
  .grid {{ display: grid; grid-template-columns: minmax(340px, 1fr) 352px; gap: 18px; align-items: start; }}
  @media (max-width: 940px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .left-col {{ display: flex; flex-direction: column; gap: 14px; }}
  .canvas-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 12px; position: relative; overflow: hidden;
  }}
  .viewport-wrap {{
    position: relative; width: 100%; aspect-ratio: 4 / 3; min-height: 450px;
    border-radius: 10px; overflow: hidden; background: radial-gradient(circle at 50% 42%, #131b2c 0%, #05070c 80%);
  }}
  canvas#glcanvas {{
    width: 100%; height: 100%; display: block; cursor: grab; user-select: none; touch-action: none;
  }}
  canvas#glcanvas:active {{ cursor: grabbing; }}
  canvas#glcanvas.mode-2d, canvas#glcanvas.route-pick {{ cursor: crosshair; }}

  /* Live 3D Split-Screen Wipe Divider Overlay */
  .split-overlay {{
    position: absolute; inset: 0; pointer-events: none; display: none; z-index: 8;
  }}
  .split-overlay.visible {{ display: block; }}
  .split-line {{
    position: absolute; top: 0; bottom: 0; width: 2px; left: 50%;
    background: linear-gradient(180deg, rgba(56,189,248,0.2), #38bdf8 20%, #67e8f9 50%, #38bdf8 80%, rgba(56,189,248,0.2));
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.85);
    transform: translateX(-1px);
  }}
  .split-handle {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    width: 34px; height: 34px; border-radius: 50%;
    background: rgba(9, 15, 26, 0.92); border: 2px solid #38bdf8; color: #e0f2fe;
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 700; cursor: ew-resize; pointer-events: auto;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.65); user-select: none; touch-action: none;
  }}
  .split-handle:hover {{ background: #38bdf8; color: #05111d; }}
  .split-tag {{
    position: absolute; top: 12px; font-size: 11px; font-weight: 700; letter-spacing: 0.3px;
    padding: 4px 9px; border-radius: 6px; backdrop-filter: blur(5px);
  }}
  .split-tag.left {{
    left: 12px; background: rgba(30, 41, 59, 0.86); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.5);
  }}
  .split-tag.right {{
    right: 12px; background: rgba(8, 47, 73, 0.88); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.65);
  }}

  /* Layer Colorbar Legend Pill */
  .layer-legend {{
    position: absolute; left: 12px; top: 12px; z-index: 6; display: none;
    background: rgba(8, 12, 20, 0.84); border: 1px solid rgba(56, 78, 112, 0.6);
    border-radius: 8px; padding: 6px 10px; font-size: 10.8px; color: #dbeafe;
    backdrop-filter: blur(5px); pointer-events: none; min-width: 195px;
  }}
  .layer-legend.visible {{ display: block; }}
  .legend-bar {{ height: 7px; border-radius: 99px; margin: 4px 0 3px; }}
  .legend-ticks {{ display: flex; justify-content: space-between; font-family: ui-monospace, monospace; font-size: 10px; color: #94a3b8; }}

  .pin-layer {{
    position: absolute; inset: 0; pointer-events: none; overflow: hidden; z-index: 5;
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
    position: absolute; left: 12px; bottom: 10px; font-size: 11.3px; color: rgba(215, 228, 248, 0.84);
    background: rgba(8, 11, 18, 0.78); border: 1px solid rgba(55, 75, 110, 0.55);
    padding: 5px 10px; border-radius: 7px; pointer-events: none; backdrop-filter: blur(4px); z-index: 6;
  }}
  .landmark-callout {{
    position: absolute; right: 12px; bottom: 10px; max-width: 310px; z-index: 7;
    background: rgba(11, 16, 26, 0.92); border: 1px solid rgba(246, 196, 83, 0.75);
    border-radius: 9px; padding: 10px 12px; font-size: 12px; display: none;
    box-shadow: 0 6px 20px rgba(0,0,0,0.6); backdrop-filter: blur(6px);
  }}
  .landmark-callout h4 {{ margin: 0 0 4px; font-size: 12.5px; color: var(--gold); }}
  .landmark-callout p {{ margin: 0; color: #d5e2f5; line-height: 1.45; }}

  /* Live Rover Mission Telemetry & Profile Card */
  .profile-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 13px 15px; display: none;
  }}
  .profile-card.visible {{ display: block; }}
  .profile-head {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-bottom: 9px;
  }}
  .profile-title {{ font-size: 13.5px; font-weight: 600; color: #dbeafe; display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }}
  .verdict-pill {{
    font-size: 10.6px; font-weight: 700; padding: 3px 8px; border-radius: 99px; letter-spacing: 0.3px;
  }}
  .verdict-safe {{ background: rgba(63, 185, 80, 0.18); color: #4ade80; border: 1px solid rgba(63, 185, 80, 0.55); }}
  .verdict-warn {{ background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.55); }}
  .verdict-bad {{ background: rgba(248, 113, 113, 0.18); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.55); }}
  .verdict-ice {{ background: rgba(56, 189, 248, 0.18); color: #67e8f9; border: 1px solid rgba(56, 189, 248, 0.55); }}
  .mission-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(112px, 1fr)); gap: 7px;
    margin-bottom: 10px;
  }}
  .m-kpi {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 9px;
  }}
  .m-kpi .mk {{ font-size: 10px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.4px; }}
  .m-kpi .mv {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.6px; font-weight: 700; color: var(--text); margin-top: 2px; }}
  canvas#profileCanvas {{
    width: 100%; height: 162px; display: block; border-radius: 8px;
    background: var(--panel2); border: 1px solid var(--border); cursor: ew-resize;
  }}
  .profile-legend {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-top: 7px; font-size: 11px; color: var(--muted);
  }}
  .leg-dots {{ display: flex; gap: 11px; flex-wrap: wrap; }}
  .leg-dots span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

  .controls {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 15px; display: flex; flex-direction: column; gap: 11px;
  }}
  .section-box {{
    background: #0c121d; border: 1px solid var(--border); border-radius: 10px; padding: 11px;
    display: flex; flex-direction: column; gap: 8px;
  }}
  .section-title {{
    font-size: 11.2px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--cyan); display: flex; justify-content: space-between; align-items: center;
  }}
  .ctrl-group label {{
    display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 4px;
  }}
  .ctrl-group label strong {{ color: var(--text); font-weight: 600; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .mode-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .row-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button.ctrl-btn {{
    background: #1a2436; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 8px; font-size: 11.6px; cursor: pointer; transition: 0.15s;
  }}
  button.ctrl-btn:hover {{ border-color: var(--accent); }}
  button.ctrl-btn.active {{ background: var(--accent); color: #07101d; border-color: var(--accent); font-weight: 600; }}
  button.ctrl-btn.rover-active {{ background: var(--cyan); color: #05131f; border-color: var(--cyan); font-weight: 700; }}
  button.ctrl-btn.solar-active {{ background: var(--gold); color: #161004; border-color: var(--gold); font-weight: 700; }}
  button.ctrl-btn.ice-active {{ background: var(--ice); color: #051822; border-color: var(--ice); font-weight: 700; }}
  button.ctrl-btn.dte-active {{ background: var(--dte); color: #041c13; border-color: var(--dte); font-weight: 700; }}
  .landmark-list {{ display: flex; flex-direction: column; gap: 5px; }}
  .lm-item {{
    background: #141c2b; border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px;
    font-size: 11.5px; cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    transition: 0.15s;
  }}
  .lm-item:hover, .lm-item.active {{ border-color: var(--gold); background: #1c2436; }}
  .lm-item span.coord {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.4px; color: var(--muted); }}
  .telemetry {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.3px; line-height: 1.58;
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
  .globe-showcase {{
    background: linear-gradient(180deg, rgba(16,22,35,0.96), rgba(10,14,22,0.98));
    border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; margin-bottom: 16px;
  }}
  .globe-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    margin-bottom: 10px;
  }}
  .globe-head h2 {{ margin: 0; font-size: 15px; display: flex; align-items: center; gap: 8px; }}
  .globe-controls {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .g-btn {{
    background: var(--panel2); border: 1px solid var(--border); color: var(--text);
    padding: 5px 10px; border-radius: 7px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    transition: 0.15s ease;
  }}
  .g-btn:hover {{ border-color: var(--accent); color: #fff; }}
  .g-btn.active {{ background: rgba(88,166,255,0.18); border-color: var(--accent); color: #9ecbff; }}
  .globe-body {{
    display: grid; grid-template-columns: minmax(280px, 1.45fr) minmax(260px, 1fr); gap: 14px; align-items: stretch;
  }}
  @media (max-width: 860px) {{ .globe-body {{ grid-template-columns: 1fr; }} }}
  .globe-stage {{
    position: relative; width: 100%; height: 470px; border-radius: 11px; overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #11192a 0%, #05080f 75%);
    border: 1px solid var(--border); cursor: grab;
  }}
  .globe-stage:active {{ cursor: grabbing; }}
  #globeCanvas {{ width: 100%; height: 100%; display: block; }}
  .globe-pins {{ position: absolute; inset: 0; pointer-events: none; overflow: hidden; }}
  .g-pin {{
    position: absolute; transform: translate(-50%, -50%); pointer-events: auto; cursor: pointer;
    display: flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 999px;
    font-size: 10.6px; font-weight: 700; white-space: nowrap;
    background: rgba(11,16,28,0.88); border: 1px solid rgba(88,166,255,0.75); color: #dbeafe;
    box-shadow: 0 3px 10px rgba(0,0,0,0.55); transition: transform 0.12s ease, border-color 0.12s ease;
  }}
  .g-pin:hover {{ transform: translate(-50%, -50%) scale(1.07); border-color: #fff; color: #fff; z-index: 9; }}
  .g-pin.active {{ background: rgba(88,166,255,0.92); color: #06101f; border-color: #fff; z-index: 10; }}
  .g-pin .g-dot {{ width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; background: #38bdf8; }}
  .g-pin.cat-global_mv {{ border-color: rgba(246,196,83,0.8); }}
  .g-pin.cat-global_mv .g-dot {{ background: #f6c453; }}
  .g-pin.cat-atlas {{ border-color: rgba(52,211,153,0.85); }}
  .g-pin.cat-atlas .g-dot {{ background: #34d399; }}
  .g-pin.cat-solar_atlas {{ border-color: rgba(192,132,252,0.85); }}
  .g-pin.cat-solar_atlas .g-dot {{ background: #c084fc; }}
  .g-pin.cat-user_pin {{ border-color: rgba(251,113,133,0.95); background: rgba(45,14,24,0.92); color: #ffe4e6; }}
  .g-pin.cat-user_pin .g-dot {{ background: #fb7185; box-shadow: 0 0 8px #fb7185; }}
  .g-pin.active .g-dot {{ background: #06101f; }}
  .globe-stage.pin-mode {{ cursor: crosshair !important; border-color: rgba(251,113,133,0.75); box-shadow: inset 0 0 24px rgba(251,113,133,0.14); }}
  .g-btn.pin-active {{ background: rgba(251,113,133,0.22); border-color: #fb7185; color: #ffe4e6; }}
  .globe-sidebar {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 11px; padding: 12px 14px;
    display: flex; flex-direction: column; justify-content: space-between; gap: 10px;
  }}
  .globe-legend {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: var(--muted); }}
  .globe-legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .globe-legend i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  .globe-cmd {{
    background: #070b12; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.2px; color: #7dd3fc;
    word-break: normal; overflow-wrap: break-word;
  }}
  .mw-row {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .globe-showcase.collapsed .globe-body {{ display: none; }}
  .globe-showcase.collapsed .globe-head {{ margin-bottom: 0; }}
  .ml-lab {{
    margin-top: 20px; background: linear-gradient(180deg, rgba(16,22,38,0.97), rgba(10,14,24,0.99));
    border: 1px solid rgba(168,85,247,0.42); border-radius: 14px; padding: 16px 18px;
    box-shadow: 0 10px 32px rgba(0,0,0,0.45);
  }}
  .ml-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    margin-bottom: 10px;
  }}
  .ml-head h2 {{ margin: 0; font-size: 16px; display: flex; align-items: center; gap: 8px; color: #f3e8ff; }}
  .ml-badge {{
    font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
    background: rgba(168,85,247,0.20); border: 1px solid rgba(192,132,252,0.55); color: #e9d5ff;
  }}
  .ml-flow {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 12px;
    font-size: 11.8px; color: var(--muted); line-height: 1.45;
  }}
  .ml-step {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px;
    color: #d8e4f8; font-weight: 600;
  }}
  .ml-toolbar {{
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
    margin-bottom: 14px;
  }}
  .ml-ctrl {{ display: flex; align-items: center; gap: 8px; font-size: 12px; color: #cbd5e1; }}
  .ml-ctrl input[type=range] {{ width: 92px; accent-color: #c084fc; }}
  .ml-btn {{
    background: linear-gradient(135deg, #9333ea, #6366f1); border: 1px solid rgba(216,180,254,0.65);
    color: #fff; padding: 7px 14px; border-radius: 8px; font-size: 12.2px; font-weight: 700; cursor: pointer;
    transition: transform 0.12s ease, opacity 0.12s ease;
  }}
  .ml-btn:hover {{ transform: translateY(-1px); }}
  .ml-btn:disabled {{ opacity: 0.55; cursor: wait; }}
  .ml-btn-sec {{
    background: rgba(56,189,248,0.16); border: 1px solid rgba(56,189,248,0.55); color: #bae6fd;
    padding: 7px 12px; border-radius: 8px; font-size: 12px; font-weight: 700; cursor: pointer;
  }}
  .ml-btn-sec:disabled {{ opacity: 0.4; cursor: not-allowed; }}
  .ml-upload-lbl {{
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border-radius: 8px;
    background: #141d2e; border: 1px solid var(--border); color: #cbd5e1; font-size: 11.8px; font-weight: 600; cursor: pointer;
  }}
  .ml-upload-lbl:hover {{ border-color: #c084fc; color: #fff; }}
  .ml-grid {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;
  }}
  @media (max-width: 900px) {{ .ml-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .ml-card {{
    background: #080c15; border: 1px solid var(--border); border-radius: 10px; padding: 10px;
    display: flex; flex-direction: column; gap: 6px;
  }}
  .ml-card-title {{ font-size: 11.5px; font-weight: 700; color: #e2e8f0; display: flex; justify-content: space-between; }}
  .ml-card canvas {{
    width: 100%; aspect-ratio: 1 / 1; border-radius: 7px; background: #04070d;
    image-rendering: pixelated; border: 1px solid rgba(255,255,255,0.06);
  }}
  .ml-card-sub {{ font-family: ui-monospace, monospace; font-size: 10.6px; color: var(--muted); }}
  .ml-kpis {{
    display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; font-family: ui-monospace, monospace;
    font-size: 11.5px; color: #cbd5e1;
  }}
  .ml-kpi {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px;
  }}
  .ml-kpi strong {{ color: #e9d5ff; }}
</style>
{"" if not enable_ml_lab else f'<script src="{ort_js_url}"></script>'}
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <div>
        <h1>LunarSFS</h1>
        <p>Turn Planetary Shadows into 3D</p>
      </div>
    </div>
    <nav class="main-tabs" id="mainTabs" aria-label="Workspace Switcher">
      <button class="main-tab active" data-ws="terrain" id="tabBtnTerrain">🏔 3D Terrain</button>
      {"" if not enable_globe else '<button class="main-tab" data-ws="globe" id="tabBtnGlobe">🌐 18-World Globe</button>'}
      {"" if not enable_ml_lab else '<button class="main-tab ml-tab" data-ws="ml" id="tabBtnMl">🧠 Live ML Lab</button>'}
    </nav>
    <div class="header-links">
      <button class="gh-link" id="shareViewBtn" style="cursor:pointer;border-color:rgba(56,189,248,0.5);color:#bae6fd;" title="Copy a direct link to this exact planet, coordinate, lighting, and layer">🔗 Share</button>
      <a class="gh-link" href="https://github.com/orchardbirds/lunarsfs/blob/main/paper/neurips_lunarsfs_bench.pdf" target="_blank" rel="noopener">Paper ↗</a>
      <a class="gh-link" href="https://github.com/orchardbirds/lunarsfs" target="_blank" rel="noopener">GitHub ↗</a>
      <a class="gh-link" href="https://pypi.org/project/lunarsfs/" target="_blank" rel="noopener">v0.8.1 ↗</a>
    </div>
  </div>
</header>

<div class="wrap">
  {"" if not enable_globe else f'''
  <section class="globe-showcase tab-hidden" id="globeShowcase">
    <div class="globe-head">
      <h2>🌐 18-World 3D Solar System Globe <span style="font-size:11.5px;font-weight:500;color:var(--muted);">Drag 360° · Click any pin to open its 3D terrain</span></h2>
      <div class="globe-controls">
        <button class="g-btn active" id="gPlanetMoon">🌕 Moon</button>
        <button class="g-btn" id="gPlanetMercury">☿ Mercury</button>
        <button class="g-btn" id="gPlanetMars">🔴 Mars</button>
        <select class="g-btn" id="gPlanetSelect" title="Switch to any of 18 Solar System worlds" style="padding:4px 8px;cursor:pointer;">
          <optgroup label="Inner Worlds &amp; Mars Moon">
            <option value="moon">🌕 Moon (Earth I)</option>
            <option value="mercury">☿ Mercury</option>
            <option value="mars">🔴 Mars</option>
            <option value="phobos">🪨 Phobos (Mars I)</option>
          </optgroup>
          <optgroup label="Dwarf &amp; Protoplanets">
            <option value="ceres">☄️ 1 Ceres (Dawn)</option>
            <option value="vesta">🪨 4 Vesta (Dawn)</option>
            <option value="pluto">❄️ Pluto (New Horizons)</option>
            <option value="charon">🌑 Charon (Pluto I)</option>
          </optgroup>
          <optgroup label="Jupiter's Galilean Moons">
            <option value="europa">🧊 Europa (Galileo)</option>
            <option value="ganymede">🪐 Ganymede</option>
            <option value="callisto">🌑 Callisto</option>
            <option value="io">🌋 Io (Volcanic)</option>
          </optgroup>
          <optgroup label="Saturn's Icy Moons">
            <option value="enceladus">⛲ Enceladus (Cassini)</option>
            <option value="mimas">🛰️ Mimas (Death Star)</option>
            <option value="iapetus">☯️ Iapetus</option>
            <option value="rhea">⚪ Rhea</option>
            <option value="dione">❄️ Dione</option>
            <option value="tethys">🧊 Tethys</option>
          </optgroup>
        </select>
        <span style="width:1px;height:18px;background:var(--border);margin:0 2px;"></span>
        <button class="g-btn" id="gBtnNearside">0°E</button>
        <button class="g-btn" id="gBtnFarside">180°E</button>
        <button class="g-btn" id="gBtnSouthPole">Poles</button>
        <span style="width:1px;height:18px;background:var(--border);margin:0 2px;"></span>
        <button class="g-btn" id="gPinModeBtn" title="Toggle Pin Mode, click anywhere on the planet to stick a pin, then click the pin to load its 3D slab!">📍 Stick a Pin</button>
        <button class="g-btn" id="gClearPinsBtn" style="display:none;">Clear Pins</button>
        <button class="g-btn" id="toggleGlobeBtn" style="display:none;">Hide Globe ▲</button>
      </div>
    </div>
    <div class="globe-body">
      <div class="globe-stage" id="globeStage">
        <canvas id="globeCanvas"></canvas>
        <div class="globe-pins" id="globePins"></div>
      </div>
      <div class="globe-sidebar">
        <div>
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:var(--muted);margin-bottom:4px;">Selected Target / Stick-a-Pin</div>
          <div id="globeReadout" style="font-family:ui-monospace,monospace;font-size:12.5px;font-weight:700;color:#e6edf3;">-89.670°S, 129.780°E (South Pole PSR)</div>
          <div id="globeSubReadout" style="font-size:11.5px;color:var(--muted);margin-top:4px;line-height:1.45;">Click any glowing pin to open its 3D terrain — or toggle <strong>📍 Stick a Pin</strong> to drop a pin anywhere on any of the 18 worlds!</div>
          <button class="ml-btn" id="gOpenPinSlabBtn" style="display:none;margin-top:9px;width:100%;padding:7px 12px;font-size:12px;">🏔 Load 3D Slab at Selected Pin</button>
        </div>
        <div>
          <div style="font-size:10.8px;color:var(--muted);margin-bottom:4px;">Reconstruct this exact coordinate locally in ~2 s:</div>
          <div class="globe-cmd" id="globeCliCmd">lunarsfs reconstruct --lat -89.670 --lon 129.780 --mode auto</div>
        </div>
        <div id="multiWorldBar" style="display:none;">
          <div style="font-size:10.8px;color:var(--muted);margin-bottom:5px;">🪐 Featured Planetary Terrains:</div>
          <div class="mw-row" id="multiWorldBtns"></div>
        </div>
        <div>
          <div class="globe-legend">
            <span><i style="background:#38bdf8"></i>NASA HD / ShadowCam</span>
            <span><i style="background:#f6c453"></i>Multi-View Global</span>
            <span><i style="background:#34d399"></i>Artemis Atlas (<span id="atlasCount">0</span>)</span>
            <span><i style="background:#c084fc"></i>18-World Sweep (<span id="solarCount">0</span>)</span>
            <span><i style="background:#fb7185"></i>Your Pins (<span id="userPinCount">0</span>)</span>
          </div>
        </div>
      </div>
    </div>
  </section>
  '''}
  <section id="wsTerrain">
  <div class="site-bar">
    <div class="site-bar-left">
      <select class="site-select" id="siteQuickSelect" aria-label="Choose Planetary Site"></select>
      <div id="featuredChips" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
    </div>
    <div class="metrics-chip" id="siteMetrics"></div>
  </div>
  <div class="site-banner" style="margin-bottom:10px;">
    <div>
      <h2 id="siteTitle" style="font-size:15.5px;"></h2>
      <div class="sub" id="siteDesc" style="font-size:12.4px;"></div>
    </div>
  </div>

  <div class="grid">
    <div class="left-col">
      <div class="canvas-card">
        <div class="viewport-wrap" id="vpWrap">
          <canvas id="glcanvas"></canvas>
          <div class="layer-legend" id="layerLegend">
            <div id="legendTitle" style="font-weight:700;"></div>
            <div class="legend-bar" id="legendBar"></div>
            <div class="legend-ticks" id="legendTicks"></div>
          </div>
          <div class="split-overlay" id="splitOverlay">
            <div class="split-tag left" id="splitTagLeft">NASA LOLA Prior</div>
            <div class="split-tag right">LunarSFS 3D</div>
            <div class="split-line" id="splitLine"></div>
            <div class="split-handle" id="splitHandle" title="Drag to compare LOLA Prior vs LunarSFS 3D">⇄</div>
          </div>
          <div class="pin-layer" id="pinLayer"></div>
          <div class="hud-hint" id="hudHint">Drag to orbit 3D · Scroll to zoom · Shift+drag to pan · Try Split Wipe ⇄</div>
          <div class="landmark-callout" id="lmCallout">
            <h4 id="lmTitle"></h4>
            <p id="lmDetail"></p>
          </div>
        </div>
      </div>

      <div class="profile-card" id="profileCard">
        <div class="profile-head">
          <div class="profile-title">
            <span>Artemis Rover Mission Simulator</span>
            <span class="verdict-pill verdict-safe" id="routeVerdict">TRAVERSABLE</span>
            <span class="verdict-pill verdict-ice" id="iceVerdict" style="display:none;">❄ COLD-TRAP ICE</span>
          </div>
          <span id="roverReadout" style="font-family: ui-monospace, monospace; font-size: 11.2px; color: #9ecbff;">Scrub chart or click Drive Rover</span>
        </div>
        <div class="mission-grid" id="missionKpis"></div>
        <canvas id="profileCanvas"></canvas>
        <div class="profile-legend">
          <div class="leg-dots">
            <span><i class="dot" style="background:#3fb950"></i>Safe (&lt;10°)</span>
            <span><i class="dot" style="background:#f59e0b"></i>Caution</span>
            <span><i class="dot" style="background:#f87171"></i>Hazard</span>
            <span><i class="dot" style="background:#38bdf8"></i>Battery SoC %</span>
            <span><i class="dot" style="background:#f6c453"></i>Solar Vis %</span>
          </div>
          <span id="commStatus" style="font-family: ui-monospace, monospace;"></span>
        </div>
      </div>
    </div>

    <aside class="controls">
      <div class="insp-tabs" id="inspTabs">
        <button class="insp-tab active" data-pane="explore">☀ Explore</button>
        <button class="insp-tab" data-pane="rover">🚗 Rover</button>
        <button class="insp-tab" data-pane="sites">📍 Sites</button>
      </div>

      <div class="insp-pane active" id="pane-explore">
        <div class="row-2">
          <button class="ctrl-btn active" id="view3dBtn">3D Orbit View</button>
          <button class="ctrl-btn" id="view2dBtn">2D Top-Down</button>
        </div>
        <button class="ctrl-btn" id="splitWipeBtn" style="border-color:rgba(56,189,248,0.55);color:#bae6fd;">⇄ Split Wipe: LOLA | LunarSFS 3D</button>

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
            <button class="ctrl-btn mode-btn" data-mode="6">❄ Ice Cold-Traps</button>
            <button class="ctrl-btn mode-btn" data-mode="7">📡 Earth Comms DTE</button>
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

        <div class="telemetry" id="telemetry">
          <div><span class="k">Cursor:</span> hover terrain to inspect</div>
          <div><span class="k">Elevation:</span> —</div>
          <div><span class="k">Slope (+2σ):</span> —</div>
          <div><span class="k">Peak Temp:</span> —</div>
          <div><span class="k">Earth DTE / Solar:</span> —</div>
        </div>
      </div>

      <div class="insp-pane" id="pane-rover">
        <div class="section-box">
          <div class="section-title">
            <span>Artemis Rover Simulator (A*)</span>
            <span id="routeStepHint" style="font-size:10.5px; color:#94a3b8; text-transform:none;">Ready</span>
          </div>
          <div class="row-2">
            <button class="ctrl-btn" id="routePickBtn">Plot Start → Goal</button>
            <button class="ctrl-btn" id="driveRoverBtn">▶ Drive Rover</button>
          </div>
          <div class="row-2">
            <button class="ctrl-btn" id="presetRouteBtn">Demo Traverse</button>
            <button class="ctrl-btn" id="loopRouteBtn">↺ Sample Loop</button>
          </div>
          <div class="row-2">
            <button class="ctrl-btn" id="clearRouteBtn">Clear Route</button>
            <button class="ctrl-btn" id="artemisWindowBtn">Artemis III Date</button>
          </div>
          <div class="ctrl-group">
            <label><span>Max Rover Slope Limit</span><strong id="maxSlopeVal">15.0°</strong></label>
            <input id="maxSlopeSlider" type="range" min="8" max="25" step="0.5" value="15" />
          </div>
          <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:2px;">
            <button class="ctrl-btn" id="exportGeojsonBtn" title="Download RFC 7946 GeoJSON traverse + waypoints for QGIS">⬇ GeoJSON</button>
            <button class="ctrl-btn" id="exportGpxBtn" title="Download GPX 1.1 mission track + telemetry">⬇ GPX</button>
            <button class="ctrl-btn" id="exportCsvBtn" title="Download waypoint telemetry CSV table">⬇ CSV</button>
          </div>
        </div>

        <div class="section-box">
          <div class="section-title">
            <span>Artemis Mission Ops Clock (UTC)</span>
            <span id="evaEarthBadge" style="font-size:10px; font-weight:700; color:#4ade80;">READY</span>
          </div>
          <div class="row-2" style="align-items:center;">
            <input id="evaDateInput" type="date" value="2027-09-15" style="background:#141c2b; color:#e9eff8; border:1px solid #222e44; border-radius:7px; padding:5px 7px; font-size:11.3px; width:100%;" />
            <button class="ctrl-btn" id="playEvaBtn">▶ Play 7-Day EVA</button>
          </div>
          <div class="ctrl-group">
            <label><span id="evaClockUtc">2027-09-15 00:00 UTC</span><strong id="evaHourVal">T+0h</strong></label>
            <input id="evaHourSlider" type="range" min="0" max="168" step="1" value="0" />
          </div>
          <div id="evaEphemLine" style="font-family: ui-monospace, monospace; font-size:10.6px; color:#9ecbff; line-height:1.45;">
            Pick date or scrub 7-day EVA clock for real Sun &amp; Earth ephemeris
          </div>
        </div>
      </div>

      <div class="insp-pane" id="pane-sites">
        <div class="ctrl-group">
          <label><span>All Loaded Sites</span></label>
          {site_pills_block}
        </div>
        <div class="ctrl-group" id="lmGroup">
          <label><span>Landmarks (click to focus)</span></label>
          <div class="landmark-list" id="lmList"></div>
        </div>
      </div>
    </aside>
  </div>
  </section>
  {"" if not enable_ml_lab else '''
  <section class="ml-lab tab-hidden" id="mlLabSection">
    <div class="ml-head">
      <h2>🧠 ML Lab — Live In-Browser Neural SFS <span class="ml-badge">Multi-World Foundation v2 · 7-World 0-GT · 1.03M Params · ONNX WASM</span></h2>
      <span id="mlStatus" style="font-family:ui-monospace,monospace;font-size:11.8px;color:#c4b5fd;">Ready · Runs 100% inside your browser (zero server!)</span>
    </div>
    <div class="ml-flow">
      <span class="ml-step">1. 2D Shaded Photo(s) + Sun Vectors + Blurry LOLA Prior</span>
      <span>→</span>
      <span class="ml-step" style="border-color:rgba(192,132,252,0.55);color:#f3e8ff;">2. Self-Supervised Sun-Attention U-Net (Zero Ground-Truth Training)</span>
      <span>→</span>
      <span class="ml-step">3. Instant 3D Height Δh + Albedo + Uncertainty σ_z</span>
    </div>
    <div class="ml-toolbar">
      <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
        <select class="g-btn" id="mlPresetSelect" title="Pick a planetary site or run on the active 3D world" style="padding:5px 8px;cursor:pointer;">
          <option value="active">🌍 Active 3D Site</option>
          <option value="apollo11">🌕 Moon · Apollo 11 (0.4 m/px)</option>
          <option value="shackleton">🌑 Moon · Shackleton PSR</option>
          <option value="mars_jezero">🔴 Mars · Jezero Crater</option>
          <option value="mercury_caloris">☿ Mercury · Caloris Rim</option>
          <option value="ceres_occator">☄️ 1 Ceres · Occator Crater</option>
          <option value="enceladus_damascus">⛲ Enceladus · Tiger Stripe</option>
          <option value="pluto_sputnik">❄️ Pluto · Sputnik Planitia</option>
        </select>
        <label class="ml-ctrl">
          <span>Sun Views K: <strong id="mlKVal" style="color:#e9d5ff;">1</strong></span>
          <input id="mlKSlider" type="range" min="1" max="4" step="1" value="1" />
        </label>
        <label class="ml-ctrl">
          <span>Sun Az: <strong id="mlAzVal" style="color:#e9d5ff;">255°</strong></span>
          <input id="mlAzSlider" type="range" min="0" max="355" step="5" value="255" />
        </label>
        <label class="ml-ctrl">
          <span>El: <strong id="mlElVal" style="color:#e9d5ff;">24°</strong></span>
          <input id="mlElSlider" type="range" min="10" max="45" step="2" value="24" />
        </label>
        <label class="ml-ctrl" id="mlCustomScaleWrap" style="display:none;">
          <span>Photo Scale: <strong id="mlScaleVal" style="color:#e9d5ff;">2.0 m/px</strong></span>
          <input id="mlScaleSlider" type="range" min="0.2" max="250" step="0.2" value="2.0" />
        </label>
        <label class="ml-upload-lbl" title="Upload or drag-and-drop your own Moon / Mars / telescope 2D crater photo!">
          📁 Drop / Upload 2D Photo
          <input id="mlPhotoUpload" type="file" accept="image/*" style="display:none;" />
        </label>
        <button class="g-btn" id="mlClearUploadBtn" style="display:none;">Use Active Site</button>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="ml-btn" id="mlRunBtn">▶ Run Neural Network In Browser</button>
        <button class="ml-btn-sec" id="mlPush3dBtn" disabled>✨ Orbit Live ML Output in 3D</button>
        <button class="ml-btn-sec" id="mlExportAscBtn" disabled title="Download browser-predicted 3D heightmap as Esri ASCII Grid (.asc) for QGIS / Blender">⬇ ML DEM (.asc)</button>
      </div>
    </div>
    <div class="ml-grid">
      <div class="ml-card">
        <div class="ml-card-title"><span>1. Input 2D Photo(s)</span><span id="mlInTag" style="color:#9ecbff;">K=1</span></div>
        <canvas id="mlCanInput" width="96" height="96"></canvas>
        <div class="ml-card-sub" id="mlInSub">Simulated/real shaded input fed to U-Net</div>
      </div>
      <div class="ml-card">
        <div class="ml-card-title"><span>2. ML 3D Relief (Δh)</span><span id="mlDhTag" style="color:#67e8f9;">—</span></div>
        <canvas id="mlCanHeight" width="96" height="96"></canvas>
        <div class="ml-card-sub" id="mlDhSub">Predicted sub-LOLA craters &amp; peaks (m)</div>
      </div>
      <div class="ml-card">
        <div class="ml-card-title"><span>3. ML Disentangled Albedo</span><span id="mlAlbTag" style="color:#fde68a;">—</span></div>
        <canvas id="mlCanAlbedo" width="96" height="96"></canvas>
        <div class="ml-card-sub" id="mlAlbSub">Surface reflectance separated from slopes</div>
      </div>
      <div class="ml-card">
        <div class="ml-card-title"><span>4. ML Uncertainty (σ_z)</span><span id="mlSigTag" style="color:#fca5a5;">—</span></div>
        <canvas id="mlCanSigma" width="96" height="96"></canvas>
        <div class="ml-card-sub" id="mlSigSub">Try K=1 → K=4 to watch uncertainty shrink!</div>
      </div>
    </div>
    <div class="ml-kpis" id="mlKpis">
      <div class="ml-kpi">Model: <strong>solar_unet_v1.onnx (Multi-World v2 · 3.96 MB)</strong></div>
      <div class="ml-kpi">Latency: <strong id="mlKpiMs">—</strong></div>
      <div class="ml-kpi">Sub-LOLA Relief RMS: <strong id="mlKpiRms">—</strong></div>
      <div class="ml-kpi">Mean Uncertainty σ_z: <strong id="mlKpiSig">—</strong></div>
      <div class="ml-kpi">vs. Reference Site: <strong id="mlKpiAcc">—</strong></div>
    </div>
  </section>
  '''}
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

function decodeSiteObj(s) {{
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
    pArr: decodeU16(s.p),
    tArr: decodeU16(s.t),
    dArr: decodeU16(s.d),
    solarArr: null,
    solarElDeg: -1,
  }};
}}

const DECODED = SITES.map(decodeSiteObj);
const GLOBE_ENABLED = {"true" if enable_globe else "false"};
const GLOBE_TEXTURE_URL = {json.dumps(globe_texture_url)};
const ATLAS_MANIFEST_URL = {json.dumps(atlas_manifest_url)};
const SOLAR_MANIFEST_URL = "atlas/solar_manifest.json";
const ML_LAB_ENABLED = {"true" if enable_ml_lab else "false"};
const ONNX_MODEL_URL = {json.dumps(onnx_model_url)};
const ORT_WASM_PREFIX = {json.dumps(ort_wasm_prefix)};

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

// --- Uncertainty-Aware Artemis Rover A* Path Planner + VIPER/LTV Power & Thermal Sim ---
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

  // VIPER / Artemis LTV Rover Power, Thermal & DTE Comms Simulation
  const MASS_KG = 450.0, G_MOON = 1.625, C_RR = 0.08, DRIVE_EFF = 0.65;
  const V_CRUISE = 0.22;        // m/s (realistic lunar teleop / autonomous rover speed)
  const BATT_WH = 1800.0;       // 1.8 kWh lithium-ion pack
  const P_AVIONICS = 115.0;     // W baseline compute + comms + cameras
  const P_HEATER = 125.0;       // W survival heaters inside <120 K cold traps
  const P_SOLAR_MAX = 360.0;    // W vertical polar solar array at 100% sunlight

  const samples = [];
  let totalDist = 0, climb = 0, maxSlope = 0, sumSolar = 0, sumUnc = 0, sumDte = 0;
  let battWh = BATT_WH, minBattSoc = 100.0, coldSoakSec = 0.0, totalTimeSec = 0.0;
  let minTempK = 1e9, coldTrapSteps = 0;

  for (let i = 0; i < pts.length; i++) {{
    const [u, v] = pts[i];
    const c = Math.max(0, Math.min(W - 1, Math.round(u * (W - 1))));
    const r = Math.max(0, Math.min(H - 1, Math.round(v * (H - 1))));
    const idx = r * W + c;
    const elev = s.hArr[idx];
    const slope = s.hzArr[idx];
    const unc = s.uArr[idx];
    const tempK = s.tArr[idx];
    const dte = s.dArr[idx] * 100.0;
    const solar = s.isPsr ? 0.0 : (s.solarArr ? s.solarArr[idx] * 100.0 : 50.0);

    if (i > 0) {{
      const du = (u - pts[i - 1][0]) * (W - 1) * scale;
      const dv = (v - pts[i - 1][1]) * (H - 1) * scale;
      const ds = Math.hypot(du, dv);
      totalDist += ds;
      const dh = elev - samples[i - 1].elev;
      if (dh > 0) climb += dh;

      // Speed slows gently on steep slopes
      const vStep = V_CRUISE * Math.max(0.45, 1.0 - slope / 35.0);
      const dtSec = ds / vStep;
      totalTimeSec += dtSec;

      const sinTh = Math.max(0.0, dh / Math.max(ds, 1e-4));
      const pDrive = ((C_RR * MASS_KG * G_MOON + MASS_KG * G_MOON * sinTh) * vStep) / DRIVE_EFF;
      const pHeat = tempK < 120.0 ? P_HEATER : (tempK < 180.0 ? 40.0 : 0.0);
      const pLoad = P_AVIONICS + pDrive + pHeat;
      const pGen = P_SOLAR_MAX * (solar / 100.0);
      battWh = Math.max(0.0, Math.min(BATT_WH, battWh + ((pGen - pLoad) * dtSec) / 3600.0));
      if (tempK < 110.0) coldSoakSec += dtSec;
    }}

    const battSoc = (battWh / BATT_WH) * 100.0;
    if (battSoc < minBattSoc) minBattSoc = battSoc;
    if (slope > maxSlope) maxSlope = slope;
    if (tempK < minTempK) minTempK = tempK;
    if (tempK < 110.0) coldTrapSteps++;
    sumSolar += solar;
    sumUnc += unc;
    sumDte += dte;
    samples.push({{ u, v, dist: totalDist, elev, slope, unc, solar, tempK, dte, battSoc }});
  }}

  return {{
    samples,
    totalDist,
    climb,
    maxSlope,
    avgSolar: sumSolar / samples.length,
    avgDte: sumDte / samples.length,
    meanUnc: sumUnc / samples.length,
    durationMin: totalTimeSec / 60.0,
    coldSoakMin: coldSoakSec / 60.0,
    endBattSoc: samples[samples.length - 1].battSoc,
    minBattSoc,
    minTempK,
    coldTrapPct: (coldTrapSteps / samples.length) * 100.0,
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
precision highp int;
uniform sampler2D u_tex;     // R=h_sfs, G=albedo, B=unc, A=hazard_slope
uniform sampler2D u_auxTex;  // R=h_prior, G=temp_max_k, B=dte_vis, A=solar_vis
uniform vec2 u_res;
uniform float u_scale;
uniform vec2 u_hRange;
uniform vec2 u_aRange;
uniform vec2 u_uRange;
uniform vec2 u_tRange;
uniform float u_azRad;
uniform float u_elRad;
uniform float u_exag;
uniform int u_mode;
uniform int u_splitEnabled;
uniform float u_splitX;
uniform float u_canvasW;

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
vec3 thermalIceMap(float tempK) {{
  // Physically anchored lunar cryogenic-to-daytime colormap:
  // <110 K: Deep indigo -> icy cyan (Surface H2O Cold Trap!)
  // 110-145 K: Frost violet -> muted amber (Subsurface Ice)
  // >145 K: Warm orange -> glowing solar red (Ice-free)
  if (tempK < 110.0) {{
    float t = clamp((tempK - 45.0) / 65.0, 0.0, 1.0);
    vec3 c0 = vec3(0.05, 0.09, 0.30);
    vec3 c1 = vec3(0.06, 0.45, 0.82);
    vec3 c2 = vec3(0.45, 0.92, 0.99);
    return t < 0.55 ? mix(c0, c1, t / 0.55) : mix(c1, c2, (t - 0.55) / 0.45);
  }}
  if (tempK < 145.0) {{
    float t = (tempK - 110.0) / 35.0;
    return mix(vec3(0.32, 0.44, 0.72), vec3(0.78, 0.50, 0.24), t);
  }}
  float t = clamp((tempK - 145.0) / 245.0, 0.0, 1.0);
  vec3 c3 = vec3(0.84, 0.42, 0.16);
  vec3 c4 = vec3(0.96, 0.22, 0.14);
  vec3 c5 = vec3(1.00, 0.92, 0.58);
  return t < 0.55 ? mix(c3, c4, t / 0.55) : mix(c4, c5, (t - 0.55) / 0.45);
}}
vec3 dteCommsMap(float vis) {{
  vis = clamp(vis, 0.0, 1.0);
  vec3 c0 = vec3(0.18, 0.05, 0.08);   // 0% Relay Required
  vec3 c1 = vec3(0.85, 0.48, 0.10);   // 25% Intermittent
  vec3 c2 = vec3(0.14, 0.72, 0.62);   // 55% Good DTE
  vec3 c3 = vec3(0.28, 0.92, 0.48);   // 100% Continuous Direct Earth
  if (vis < 0.02) return c0;
  if (vis < 0.30) return mix(c0, c1, vis / 0.30);
  if (vis < 0.65) return mix(c1, c2, (vis - 0.30) / 0.35);
  return mix(c2, c3, (vis - 0.65) / 0.35);
}}

float sampleH(vec2 uv, bool usePrior) {{
  vec2 c = clamp(uv, 0.0, 1.0);
  return (usePrior ? texture(u_auxTex, c).r : texture(u_tex, c).r) * u_exag;
}}

vec3 shadeLunar(vec2 uv) {{
  float scrX = gl_FragCoord.x / max(u_canvasW, 1.0);
  bool usePrior = (u_splitEnabled == 1) && (scrX < u_splitX);

  vec4 d = texture(u_tex, uv);
  vec4 aux = texture(u_auxTex, uv);
  float rawH = usePrior ? aux.r : d.r;
  float h0 = rawH * u_exag;
  float alb = usePrior ? (0.5 * (u_aRange.x + u_aRange.y)) : d.g;
  float unc = d.b, haz = d.a;

  vec2 px = 1.0 / u_res;
  float dz_de = (sampleH(uv + vec2(px.x, 0.0), usePrior) - sampleH(uv - vec2(px.x, 0.0), usePrior)) / (2.0 * u_scale);
  float dz_dn = -(sampleH(uv + vec2(0.0, px.y), usePrior) - sampleH(uv - vec2(0.0, px.y), usePrior)) / (2.0 * u_scale);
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
    float sh = sampleH(suv, usePrior);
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

  vec3 col;
  if (u_mode == 0) {{
    col = vec3(shadeGamma);
    if (usePrior) col *= vec3(0.92, 0.95, 1.02); // subtle cool tint on LOLA Prior side
  }} else if (u_mode == 1) {{
    float t = (rawH - u_hRange.x) / max(u_hRange.y - u_hRange.x, 1e-5);
    col = viridis(t) * (0.45 + 0.65 * shadeGamma);
  }} else if (u_mode == 2) {{
    float t = (alb - u_aRange.x) / max(u_aRange.y - u_aRange.x, 1e-5);
    col = vec3(clamp(t, 0.0, 1.0));
  }} else if (u_mode == 3) {{
    float t = (unc - u_uRange.x) / max(u_uRange.y - u_uRange.x, 1e-5);
    col = magma(t) * (0.55 + 0.55 * shadeGamma);
  }} else if (u_mode == 5) {{
    float sol = aux.a;
    col = solarMap(sol) * (0.55 + 0.52 * shadeGamma);
  }} else if (u_mode == 6) {{
    float tempK = aux.g;
    // Highlight crisp 110 K surface water-ice stability boundary when site spans 110 K
    vec3 tc = thermalIceMap(tempK);
    if (abs(tempK - 110.0) < 2.2) tc = mix(tc, vec3(0.88, 0.99, 1.0), 0.65);
    col = tc * (0.56 + 0.54 * shadeGamma);
  }} else if (u_mode == 7) {{
    float dte = aux.b;
    col = dteCommsMap(dte) * (0.55 + 0.52 * shadeGamma);
  }} else {{
    float slopeUse = usePrior ? degrees(atan(length(vec2(dz_de, dz_dn)) / max(u_exag, 0.01))) : haz;
    vec3 safeCol = vec3(0.12, 0.72, 0.38), warnCol = vec3(0.96, 0.68, 0.14), badCol = vec3(0.90, 0.18, 0.22);
    vec3 c = slopeUse < 10.0 ? mix(safeCol, warnCol, clamp((slopeUse - 5.0)/5.0, 0.0, 1.0))
                             : mix(warnCol, badCol, clamp((slopeUse - 10.0)/6.0, 0.0, 1.0));
    col = c * (0.42 + 0.68 * shadeGamma);
  }}
  return col;
}}
`;

const vs3d = `#version 300 es
precision highp float;
precision highp int;
in vec2 a_uv;
in float a_skirt;
uniform sampler2D u_tex;
uniform sampler2D u_auxTex;
uniform mat4 u_mvp;
uniform float u_hMean;
uniform float u_worldSpan;
uniform float u_exag;
uniform float u_skirtY;
uniform int u_splitEnabled;
uniform float u_splitX;
out vec2 v_uv;
out float v_skirt;
void main() {{
  v_uv = a_uv;
  v_skirt = a_skirt;
  float hSfs = texture(u_tex, a_uv).r;
  float hPrior = texture(u_auxTex, a_uv).r;
  float x = (a_uv.x - 0.5) * 2.0;
  float z = (a_uv.y - 0.5) * 2.0;
  float ySfs = a_skirt > 0.5 ? u_skirtY : ((hSfs - u_hMean) * u_exag) / (0.5 * u_worldSpan);
  vec4 clipSfs = u_mvp * vec4(x, ySfs, z, 1.0);
  if (u_splitEnabled == 1 && a_skirt < 0.5) {{
    float scrX = (clipSfs.x / max(clipSfs.w, 1e-4)) * 0.5 + 0.5;
    float wSfs = smoothstep(u_splitX - 0.012, u_splitX + 0.012, scrX);
    float hBlend = mix(hPrior, hSfs, wSfs);
    float yBlend = ((hBlend - u_hMean) * u_exag) / (0.5 * u_worldSpan);
    gl_Position = u_mvp * vec4(x, yBlend, z, 1.0);
  }} else {{
    gl_Position = clipSfs;
  }}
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
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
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

const auxTex = gl.createTexture();
gl.activeTexture(gl.TEXTURE1);
gl.bindTexture(gl.TEXTURE_2D, auxTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

// State
let activeIdx = 0, mode = 0, is3D = true, showPins = true;
let splitEnabled = false, splitX = 0.50;
let animSun = false, animCam = false, drivingRover = false, selectedLm = -1;
let camYaw = 0.58, camPitch = 0.72, camDist = 2.75, panX = 0.0, panZ = 0.0;
let lastMVP = null;

// Rover Planner state
let routePickMode = false;
let pickStartUV = null, pickGoalUV = null;
let currentRoute = null;
let roverProgress = 0.0;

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
const splitOverlay = document.getElementById("splitOverlay");
const splitLine = document.getElementById("splitLine");
const splitHandle = document.getElementById("splitHandle");
const splitTagLeft = document.getElementById("splitTagLeft");
const splitWipeBtn = document.getElementById("splitWipeBtn");
const vpWrap = document.getElementById("vpWrap");
const layerLegend = document.getElementById("layerLegend");

function updateSplitVisuals() {{
  splitOverlay.classList.toggle("visible", splitEnabled);
  splitWipeBtn.classList.toggle("rover-active", splitEnabled);
  splitWipeBtn.textContent = splitEnabled ? "⇄ Split Wipe: ON (Drag Divider)" : "⇄ Split Wipe: LOLA | LunarSFS 3D";
  const pct = (splitX * 100).toFixed(2) + "%";
  splitLine.style.left = pct;
  splitHandle.style.left = pct;
  // Move legend out of the way when split tag is shown
  layerLegend.style.top = splitEnabled ? "44px" : "12px";
}}

function updateLayerLegend() {{
  const s = DECODED[activeIdx];
  const titleEl = document.getElementById("legendTitle");
  const barEl = document.getElementById("legendBar");
  const ticksEl = document.getElementById("legendTicks");
  if (mode === 6) {{
    layerLegend.classList.add("visible");
    titleEl.textContent = "❄ Peak Temp T_max (110 K = Ice Cold Trap)";
    barEl.style.background = "linear-gradient(90deg, #0d174d 0%, #0f73d1 24%, #73ebfc 38%, #c7803d 55%, #f53824 80%, #ffeb94 100%)";
    ticksEl.innerHTML = `<span>${{Math.min(45, s.t.min).toFixed(0)}}K</span><span style="color:#67e8f9">110K Ice</span><span>145K</span><span>${{Math.max(160, s.t.max).toFixed(0)}}K</span>`;
  }} else if (mode === 7) {{
    layerLegend.classList.add("visible");
    titleEl.textContent = "📡 Direct-to-Earth (DTE) Radio Visibility";
    barEl.style.background = "linear-gradient(90deg, #2e0d14 0%, #d97a1a 30%, #24b89e 65%, #47eb7a 100%)";
    ticksEl.innerHTML = `<span>0% Relay</span><span>30%</span><span>65%</span><span>100% Direct</span>`;
  }} else if (mode === 5) {{
    layerLegend.classList.add("visible");
    titleEl.textContent = `☀ Lunar Day Solar Vis % (at ${{s.solarElDeg.toFixed(0)}}° el)`;
    barEl.style.background = "linear-gradient(90deg, #0a0d24 0%, #1a478f 28%, #24a8ad 55%, #f5ad2e 82%, #fff5ad 100%)";
    ticksEl.innerHTML = `<span>0% PSR</span><span>33%</span><span>66%</span><span>100% Peak</span>`;
  }} else if (mode === 4) {{
    layerLegend.classList.add("visible");
    titleEl.textContent = "Artemis +2σ Conservative Slope";
    barEl.style.background = "linear-gradient(90deg, #1fb861 0%, #f5ad24 55%, #e62e38 100%)";
    ticksEl.innerHTML = `<span>0° Safe</span><span>10° Limit</span><span>16°+ Hazard</span>`;
  }} else {{
    layerLegend.classList.remove("visible");
  }}
}}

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

function uploadAuxTexture(s, elDeg) {{
  const sol = computeSolarMap(s, elDeg);
  const packed = new Float32Array(s.H * s.W * 4);
  for (let i = 0; i < s.H * s.W; i++) {{
    packed[4*i] = s.pArr[i];
    packed[4*i+1] = s.tArr[i];
    packed[4*i+2] = s.dArr[i];
    packed[4*i+3] = sol[i];
  }}
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, auxTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, s.W, s.H, 0, gl.RGBA, gl.FLOAT, packed);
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

  const iceBadge = document.getElementById("iceVerdict");
  if (currentRoute.minTempK < 110.0) {{
    iceBadge.style.display = "inline-block";
    iceBadge.textContent = `❄ ICE COLD-TRAP (${{currentRoute.minTempK.toFixed(0)}} K)`;
  }} else {{
    iceBadge.style.display = "none";
  }}

  const battCol = currentRoute.minBattSoc > 60 ? "#4ade80" : (currentRoute.minBattSoc > 25 ? "#fbbf24" : "#f87171");
  const dteLabel = currentRoute.avgDte < 2.0 ? "0% (Relay Req.)" : `${{currentRoute.avgDte.toFixed(0)}}% Direct`;
  const dteCol = currentRoute.avgDte < 2.0 ? "#f87171" : (currentRoute.avgDte < 35.0 ? "#fbbf24" : "#34d399");

  document.getElementById("missionKpis").innerHTML =
    `<div class="m-kpi"><div class="mk">Distance / Time</div><div class="mv">${{currentRoute.totalDist.toFixed(0)}} m · ${{currentRoute.durationMin.toFixed(0)}} min</div></div>` +
    `<div class="m-kpi"><div class="mk">Climb / Max Slope</div><div class="mv">+${{currentRoute.climb.toFixed(1)}} m · ${{currentRoute.maxSlope.toFixed(1)}}°</div></div>` +
    `<div class="m-kpi"><div class="mk">Battery SoC (End)</div><div class="mv" style="color:${{battCol}}">${{currentRoute.endBattSoc.toFixed(0)}}% (min ${{currentRoute.minBattSoc.toFixed(0)}}%)</div></div>` +
    `<div class="m-kpi"><div class="mk">Earth Comms (DTE)</div><div class="mv" style="color:${{dteCol}}">${{dteLabel}}</div></div>` +
    `<div class="m-kpi"><div class="mk">Thermal Cold-Soak</div><div class="mv" style="color:#67e8f9">${{currentRoute.coldSoakMin.toFixed(0)}} min · ${{currentRoute.minTempK.toFixed(0)}} K</div></div>`;

  document.getElementById("commStatus").textContent =
    currentRoute.avgDte < 2.0
      ? "📡 Lunar Relay Orbiter Required"
      : `📡 Direct-to-Earth Link (${{currentRoute.avgDte.toFixed(0)}}% lunar month)`;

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
    tempK: p0.tempK + (p1.tempK - p0.tempK) * a,
    dte: p0.dte + (p1.dte - p0.dte) * a,
    battSoc: p0.battSoc + (p1.battSoc - p0.battSoc) * a,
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
  const padL = 44, padR = 38, padT = 14, padB = 22;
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
  for (let g = 0; g <= 4; g++) {{
    const x = padL + (g / 4) * pw;
    const dv = (g / 4) * dTotal;
    ctx.fillText(dv.toFixed(0) + "m", x - 10, H - 6);
  }}

  // Shaded elevation area
  const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
  grad.addColorStop(0, "rgba(56, 189, 248, 0.24)");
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
  ctx.strokeStyle = "rgba(246, 196, 83, 0.68)";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  smps.forEach((p, idx) => {{
    const x = padL + (p.dist / dTotal) * pw;
    const y = padT + (1 - p.solar / 100.0) * ph;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.stroke();

  // Battery SoC % curve (right axis 0..100%)
  ctx.setLineDash([]);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.90)";
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  smps.forEach((p, idx) => {{
    const x = padL + (p.dist / dTotal) * pw;
    const y = padT + (1 - p.battSoc / 100.0) * ph;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = "rgba(56, 189, 248, 0.9)";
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
      `@${{rv.dist.toFixed(0)}}m · ${{rv.slope.toFixed(1)}}° · Batt ${{rv.battSoc.toFixed(0)}}% · ${{rv.tempK.toFixed(0)}}K · DTE ${{rv.dte.toFixed(0)}}%`;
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

function planMultiWaypointRoute(s, waypointsUV, maxSlopeDeg) {{
  if (!waypointsUV || waypointsUV.length < 2) return null;
  const allPts = [];
  for (let w = 0; w < waypointsUV.length - 1; w++) {{
    const dUV = Math.hypot(waypointsUV[w + 1][0] - waypointsUV[w][0], waypointsUV[w + 1][1] - waypointsUV[w][1]);
    if (dUV < 0.02) continue;
    const leg = planRoverRoute(s, waypointsUV[w], waypointsUV[w + 1], maxSlopeDeg);
    if (!leg) return null;
    for (let i = (allPts.length === 0 ? 0 : 1); i < leg.samples.length; i++) {{
      allPts.push([leg.samples[i].u, leg.samples[i].v]);
    }}
  }}
  if (allPts.length < 2) return null;
  // Re-evaluate cumulative VIPER/LTV power, thermal & DTE budget continuously along full loop
  const W = s.W, H = s.H, scale = s.pixelScale;
  const MASS_KG = 450.0, G_MOON = 1.625, C_RR = 0.08, DRIVE_EFF = 0.65;
  const V_CRUISE = 0.22, BATT_WH = 1800.0, P_AVIONICS = 115.0, P_HEATER = 125.0, P_SOLAR_MAX = 360.0;
  const samples = [];
  let totalDist = 0, climb = 0, maxSlope = 0, sumSolar = 0, sumUnc = 0, sumDte = 0;
  let battWh = BATT_WH, minBattSoc = 100.0, coldSoakSec = 0.0, totalTimeSec = 0.0;
  let minTempK = 1e9, coldTrapSteps = 0;
  for (let i = 0; i < allPts.length; i++) {{
    const [u, v] = allPts[i];
    const c = Math.max(0, Math.min(W - 1, Math.round(u * (W - 1))));
    const r = Math.max(0, Math.min(H - 1, Math.round(v * (H - 1))));
    const idx = r * W + c;
    const elev = s.hArr[idx], slope = s.hzArr[idx], unc = s.uArr[idx], tempK = s.tArr[idx];
    const dte = s.dArr[idx] * 100.0;
    const solar = s.isPsr ? 0.0 : (s.solarArr ? s.solarArr[idx] * 100.0 : 50.0);
    if (i > 0) {{
      const ds = Math.hypot((u - allPts[i - 1][0]) * (W - 1) * scale, (v - allPts[i - 1][1]) * (H - 1) * scale);
      totalDist += ds;
      const dh = elev - samples[i - 1].elev;
      if (dh > 0) climb += dh;
      const vStep = V_CRUISE * Math.max(0.45, 1.0 - slope / 35.0);
      const dtSec = ds / vStep;
      totalTimeSec += dtSec;
      const sinTh = Math.max(0.0, dh / Math.max(ds, 1e-4));
      const pDrive = ((C_RR * MASS_KG * G_MOON + MASS_KG * G_MOON * sinTh) * vStep) / DRIVE_EFF;
      const pHeat = tempK < 120.0 ? P_HEATER : (tempK < 180.0 ? 40.0 : 0.0);
      battWh = Math.max(0.0, Math.min(BATT_WH, battWh + ((P_SOLAR_MAX * (solar / 100.0) - (P_AVIONICS + pDrive + pHeat)) * dtSec) / 3600.0));
      if (tempK < 110.0) coldSoakSec += dtSec;
    }}
    const battSoc = (battWh / BATT_WH) * 100.0;
    if (battSoc < minBattSoc) minBattSoc = battSoc;
    if (slope > maxSlope) maxSlope = slope;
    if (tempK < minTempK) minTempK = tempK;
    if (tempK < 110.0) coldTrapSteps++;
    sumSolar += solar; sumUnc += unc; sumDte += dte;
    samples.push({{ u, v, dist: totalDist, elev, slope, unc, solar, tempK, dte, battSoc }});
  }}
  return {{
    samples, totalDist, climb, maxSlope,
    avgSolar: sumSolar / samples.length, avgDte: sumDte / samples.length,
    meanUnc: sumUnc / samples.length, durationMin: totalTimeSec / 60.0,
    coldSoakMin: coldSoakSec / 60.0, endBattSoc: samples[samples.length - 1].battSoc,
    minBattSoc, minTempK, coldTrapPct: (coldTrapSteps / samples.length) * 100.0,
    startUV: allPts[0], goalUV: allPts[allPts.length - 1],
  }};
}}

// --- Pure-JS Meeus / Cassini Lunar Sun & Earth Optical Libration Ephemeris ---
function computeLunarEphemeris(utcMs, latDeg, lonDeg) {{
  const jd = utcMs / 86400000.0 + 2440587.5;
  const T = (jd - 2451545.0) / 36525.0;
  const d2r = Math.PI / 180.0, r2d = 180.0 / Math.PI;
  const L0 = (280.46646 + 36000.76983 * T) % 360.0;
  const M = (357.52911 + 35999.05029 * T) % 360.0;
  const C = 1.914602 * Math.sin(M * d2r) + 0.019993 * Math.sin(2 * M * d2r);
  const sunLon = (L0 + C) % 360.0;
  const Lp = (218.31645 + 481267.88123 * T) % 360.0;
  const D = (297.85019 + 445267.11140 * T) % 360.0;
  const Mp = (134.96340 + 477198.86751 * T) % 360.0;
  const F = (93.27210 + 483202.01752 * T) % 360.0;
  const Om = (125.04452 - 1934.13626 * T) % 360.0;

  // Sub-solar selenographic lat/lon
  const subSunLat = 1.54242 * Math.sin((sunLon - Om) * d2r);
  const subSunLon = ((sunLon - Lp - 180.0 + 540.0) % 360.0) - 180.0;

  // Optical Earth libration (sub-Earth selenographic lat/lon)
  const libLon = -6.2888 * Math.sin(Mp * d2r) - 1.2740 * Math.sin((2 * D - Mp) * d2r) - 0.6583 * Math.sin(2 * D * d2r);
  const libLat = -6.68 * Math.sin(F * d2r);

  function toAzEl(tLatDeg, tLonDeg) {{
    const p = latDeg * d2r, l = lonDeg * d2r, ps = tLatDeg * d2r, ls = tLonDeg * d2r;
    const dl = ls - l;
    const e = Math.cos(ps) * Math.sin(dl);
    const n = Math.cos(p) * Math.sin(ps) - Math.sin(p) * Math.cos(ps) * Math.cos(dl);
    const u = Math.sin(p) * Math.sin(ps) + Math.cos(p) * Math.cos(ps) * Math.cos(dl);
    return {{
      az: ((Math.atan2(e, n) * r2d) + 360.0) % 360.0,
      el: Math.asin(Math.max(-1.0, Math.min(1.0, u))) * r2d,
    }};
  }}
  return {{ sun: toAzEl(subSunLat, subSunLon), earth: toAzEl(libLat, libLon) }};
}}

function applyMissionClock() {{
  const s = DECODED[activeIdx];
  const dateStr = document.getElementById("evaDateInput").value || "2027-09-15";
  const hrs = parseFloat(document.getElementById("evaHourSlider").value);
  const baseMs = Date.parse(dateStr + "T00:00:00Z");
  const curMs = baseMs + hrs * 3600000.0;
  const iso = new Date(curMs).toISOString().slice(0, 16).replace("T", " ") + " UTC";
  document.getElementById("evaClockUtc").textContent = iso;
  document.getElementById("evaHourVal").textContent = `T+${{hrs.toFixed(0)}}h`;

  const ep = computeLunarEphemeris(curMs, s.latDeg, s.lonDeg);
  azSlider.value = ep.sun.az.toFixed(1);
  // Clamp GPU shading elevation to >= 2.0 deg when Sun is grazing/below horizon so terrain stays inspectable
  elSlider.value = Math.max(2.0, Math.min(75.0, ep.sun.el)).toFixed(1);

  const dteMax = s.d.max;
  const earthUp = ep.earth.el > 0.2 && !s.isPsr && dteMax > 0.05;
  const badge = document.getElementById("evaEarthBadge");
  if (earthUp) {{
    badge.textContent = "🟢 DIRECT EARTH";
    badge.style.color = "#4ade80";
  }} else {{
    badge.textContent = "🔴 RELAY REQ.";
    badge.style.color = "#f87171";
  }}
  const sunNote = s.isPsr ? "PSR (wall bounce)" : (ep.sun.el > 0 ? `+${{ep.sun.el.toFixed(1)}}°` : `${{ep.sun.el.toFixed(1)}}° (night)`);
  document.getElementById("evaEphemLine").textContent =
    `Sun az ${{ep.sun.az.toFixed(0)}}° / el ${{sunNote}} · Earth az ${{ep.earth.az.toFixed(0)}}° / el ${{ep.earth.el >= 0 ? "+" : ""}}${{ep.earth.el.toFixed(1)}}°`;
  render();
}}

function loadSampleReturnLoop() {{
  const s = DECODED[activeIdx];
  const spanW = s.W * s.pixelScale, spanH = s.H * s.pixelScale;
  const m = s.roverMission;
  const aUV = m ? [Math.max(0.05, Math.min(0.95, m.start[0] / spanW)), Math.max(0.05, Math.min(0.95, m.start[1] / spanH))] : [0.18, 0.78];
  const bUV = m ? [Math.max(0.05, Math.min(0.95, m.goal[0] / spanW)), Math.max(0.05, Math.min(0.95, m.goal[1] / spanH))] : [0.78, 0.24];
  // Pick a distinct intermediate science waypoint C (at least 0.16 UV away from both A and B!)
  const midU = 0.5 * (aUV[0] + bUV[0]), midV = 0.5 * (aUV[1] + bUV[1]);
  const dx = bUV[0] - aUV[0], dy = bUV[1] - aUV[1];
  const dl = Math.hypot(dx, dy) || 1.0;
  let cUV = [
    Math.max(0.10, Math.min(0.90, midU - (dy / dl) * 0.24)),
    Math.max(0.10, Math.min(0.90, midV + (dx / dl) * 0.24)),
  ];
  if (s.landmarks && s.landmarks.length > 0) {{
    for (const lm of s.landmarks) {{
      const lu = Math.max(0.06, Math.min(0.94, lm.east_m / spanW));
      const lv = Math.max(0.06, Math.min(0.94, lm.south_m / spanH));
      if (Math.hypot(lu - aUV[0], lv - aUV[1]) > 0.16 && Math.hypot(lu - bUV[0], lv - bUV[1]) > 0.16) {{
        cUV = [lu, lv];
        break;
      }}
    }}
  }}
  pickStartUV = aUV;
  pickGoalUV = bUV;
  const maxLim = parseFloat(maxSlopeSlider.value);
  currentRoute = planMultiWaypointRoute(s, [aUV, bUV, cUV, aUV], maxLim);
  roverProgress = 0.0;
  routeStepHint.textContent = currentRoute ? `Loop ${{currentRoute.totalDist.toFixed(0)}} m (A→B→C→A)` : "No loop";
  updateRouteMetricsUI();
  render();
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
  splitTagLeft.textContent = s.priorLabel || "NASA LOLA Prior";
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

  uploadAuxTexture(s, Math.min(12.0, s.defaultEl));
  buildLandmarksUI();
  updateLayerLegend();
  if (typeof window._syncSiteSelectors === "function") window._syncSiteSelectors(idx);
  if (typeof window._syncGlobeToSite === "function") window._syncGlobeToSite(idx);
  render();
}}

function bindCommonUniforms(prog, s, az, el, exag) {{
  gl.uniform1i(gl.getUniformLocation(prog, "u_tex"), 0);
  gl.uniform1i(gl.getUniformLocation(prog, "u_auxTex"), 1);
  gl.uniform2f(gl.getUniformLocation(prog, "u_res"), s.W, s.H);
  gl.uniform1f(gl.getUniformLocation(prog, "u_scale"), s.pixelScale);
  gl.uniform2f(gl.getUniformLocation(prog, "u_hRange"), s.h.min, s.h.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_aRange"), s.a.min, s.a.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_uRange"), s.u.min, s.u.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_tRange"), s.t.min, s.t.max);
  gl.uniform1f(gl.getUniformLocation(prog, "u_azRad"), az * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_elRad"), el * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_exag"), exag);
  gl.uniform1i(gl.getUniformLocation(prog, "u_mode"), mode);
  gl.uniform1i(gl.getUniformLocation(prog, "u_splitEnabled"), splitEnabled ? 1 : 0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_splitX"), splitX);
  gl.uniform1f(gl.getUniformLocation(prog, "u_canvasW"), canvas.width);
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
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, auxTex);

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

// --- Exact 3D displaced terrain raycaster ---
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

// --- Draggable 3D Split-Screen Wipe Handle ---
let draggingSplit = false;
splitHandle.addEventListener("pointerdown", e => {{
  e.stopPropagation();
  draggingSplit = true;
  splitHandle.setPointerCapture(e.pointerId);
}});
window.addEventListener("pointermove", e => {{
  if (!draggingSplit) return;
  const rect = vpWrap.getBoundingClientRect();
  splitX = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / Math.max(rect.width, 1)));
  updateSplitVisuals();
  render();
}});
window.addEventListener("pointerup", () => {{ draggingSplit = false; }});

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
  if (draggingSplit) return;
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
    const tempK = s.tArr[idx];
    const dtePct = (s.dArr[idx] * 100.0).toFixed(0) + "%";
    const sol = s.isPsr ? "0% (PSR)" : (s.solarArr ? (s.solarArr[idx] * 100.0).toFixed(0) + "%" : "—");
    const status = slope < 10.0 ? "SAFE" : (slope < 15.0 ? "CAUTION" : "HAZARD");
    const iceTag = tempK < 110.0 ? "❄ Surface H₂O Ice" : (tempK < 145.0 ? "Subsurface Ice" : "Ice-Free");
    document.getElementById("telemetry").innerHTML =
      `<div><span class="k">Coords:</span> E ${{(col*s.pixelScale).toFixed(1)}}m, S ${{(row*s.pixelScale).toFixed(1)}}m</div>` +
      `<div><span class="k">Elevation:</span> ${{s.hArr[idx].toFixed(2)}} m (±${{s.uArr[idx].toFixed(2)}}m)</div>` +
      `<div><span class="k">Slope (+2σ):</span> ${{slope.toFixed(1)}}° (${{status}})</div>` +
      `<div><span class="k">Peak Temp:</span> ${{tempK.toFixed(1)}} K (${{iceTag}})</div>` +
      `<div><span class="k">Earth DTE / Solar:</span> ${{dtePct}} · ${{sol}}</div>`;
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
  const padL = 44, padR = 38;
  const frac = (clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR);
  roverProgress = Math.max(0, Math.min(1, frac));
  drawProfileChart();
  render();
}}
profileCanvas.addEventListener("pointerdown", e => {{ scrubbingProfile = true; scrubProfileAt(e.clientX); }});
window.addEventListener("pointermove", e => {{ if (scrubbingProfile) scrubProfileAt(e.clientX); }});
window.addEventListener("pointerup", () => {{ scrubbingProfile = false; }});

// --- Controls Wiring ---
const siteQuickSelect = document.getElementById("siteQuickSelect");
const featuredChipsEl = document.getElementById("featuredChips");
const FEATURED_KEYS = [
  ["shackleton_psr", "🌑 Shackleton PSR"],
  ["apollo11", "🌕 Apollo 11"],
  ["mars_jezero", "🔴 Mars Jezero"],
  ["mercury_caloris", "☿ Mercury Caloris"],
  ["reiner_gamma", "✨ Reiner Gamma"],
];
function syncSiteSelectors(idx) {{
  if (siteQuickSelect) {{
    if (siteQuickSelect.options.length !== DECODED.length) {{
      siteQuickSelect.innerHTML = "";
      DECODED.forEach((s, i) => {{
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = s.title;
        siteQuickSelect.appendChild(opt);
      }});
    }}
    siteQuickSelect.value = String(idx);
  }}
  if (featuredChipsEl) {{
    if (featuredChipsEl.children.length === 0) {{
      FEATURED_KEYS.forEach(([k, lbl]) => {{
        const matchIdx = DECODED.findIndex(x => (x.key || "").includes(k) || (x.title || "").toLowerCase().includes(k.replace("_", " ")));
        if (matchIdx >= 0) {{
          const b = document.createElement("button");
          b.className = "feat-chip";
          b.dataset.idx = String(matchIdx);
          b.textContent = lbl;
          b.addEventListener("click", () => {{
            document.querySelectorAll(".site-pill").forEach((el, j) => el.classList.toggle("active", j === matchIdx));
            loadSite(matchIdx);
          }});
          featuredChipsEl.appendChild(b);
        }}
      }});
    }}
    featuredChipsEl.querySelectorAll(".feat-chip").forEach(ch => {{
      ch.classList.toggle("active", parseInt(ch.dataset.idx, 10) === idx);
    }});
  }}
  document.querySelectorAll(".site-pill").forEach((el, j) => el.classList.toggle("active", j === idx));
}}
window._syncSiteSelectors = syncSiteSelectors;
if (siteQuickSelect) {{
  siteQuickSelect.addEventListener("change", (e) => {{
    const idx = parseInt(e.target.value, 10);
    if (!Number.isNaN(idx)) loadSite(idx);
  }});
}}

// Top-level Workspace Tabs (3D Terrain | 18-World Globe | Live ML Lab)
window.setMainWorkspace = function(ws) {{
  const wsTerrain = document.getElementById("wsTerrain");
  const wsGlobe = document.getElementById("globeShowcase");
  const wsMl = document.getElementById("mlLabSection");
  if (wsTerrain) wsTerrain.classList.toggle("tab-hidden", ws !== "terrain");
  if (wsGlobe) wsGlobe.classList.toggle("tab-hidden", ws !== "globe");
  if (wsMl) wsMl.classList.toggle("tab-hidden", ws !== "ml");
  document.querySelectorAll(".main-tab").forEach(btn => {{
    btn.classList.toggle("active", btn.dataset.ws === ws);
  }});
  requestAnimationFrame(() => {{
    if (ws === "terrain") {{ render(); }}
    if (ws === "globe" && typeof window._renderGlobe === "function") {{ window._renderGlobe(); }}
  }});
}};
document.querySelectorAll(".main-tab").forEach(btn => {{
  btn.addEventListener("click", () => window.setMainWorkspace(btn.dataset.ws));
}});

// Right Inspector Sub-Tabs (Explore | Rover | Sites)
document.querySelectorAll(".insp-tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const p = btn.dataset.pane;
    document.querySelectorAll(".insp-tab").forEach(b => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".insp-pane").forEach(el => el.classList.toggle("active", el.id === `pane-${{p}}`));
  }});
}});

document.querySelectorAll(".site-pill").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".site-pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    loadSite(parseInt(btn.dataset.idx, 10));
  }});
}});
azSlider.addEventListener("input", render);
exagSlider.addEventListener("input", render);

splitWipeBtn.addEventListener("click", () => {{
  splitEnabled = !splitEnabled;
  updateSplitVisuals();
  render();
}});

let solarDebounce = null;
elSlider.addEventListener("input", () => {{
  render();
  if (mode === 5) {{
    clearTimeout(solarDebounce);
    solarDebounce = setTimeout(() => {{
      const s = DECODED[activeIdx];
      uploadAuxTexture(s, parseFloat(elSlider.value));
      updateLayerLegend();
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
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active", "solar-active", "ice-active", "dte-active"));
    mode = parseInt(btn.dataset.mode, 10);
    if (mode === 5) btn.classList.add("solar-active");
    else if (mode === 6) btn.classList.add("ice-active");
    else if (mode === 7) btn.classList.add("dte-active");
    else btn.classList.add("active");
    if (mode === 5) {{
      const s = DECODED[activeIdx];
      const targetEl = Math.min(parseFloat(elSlider.value), 25.0);
      if (Math.abs(s.solarElDeg - targetEl) > 0.5) {{
        uploadAuxTexture(s, targetEl);
      }}
    }}
    updateLayerLegend();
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
    : (is3D ? "Drag to orbit 3D · Scroll to zoom · Shift+drag to pan · Toggle Split Wipe to compare LOLA vs 3D"
            : "Top-down orthographic map · Hover for exact telemetry · Toggle Split Wipe to compare LOLA vs 3D");
}});

document.getElementById("presetRouteBtn").addEventListener("click", loadDemoRoute);

// --- Exportable Rover Mission Plans (GeoJSON / GPX / CSV) across all 18 Solar System worlds ---
const PLANET_RADIUS_KM = {{
  moon: 1737.4, mercury: 2439.7, mars: 3389.5, phobos: 11.27,
  ceres: 469.7, vesta: 262.7, pluto: 1188.3, charon: 606.0,
  europa: 1560.8, ganymede: 2634.1, callisto: 2410.3, io: 1821.6,
  enceladus: 252.1, mimas: 198.2, iapetus: 734.5, rhea: 763.8, dione: 561.4, tethys: 531.1,
}};

function uvToPlanetLatLon(s, u, v) {{
  const body = s.body || "moon";
  const rM = (PLANET_RADIUS_KM[body] || 1737.4) * 1000.0;
  const eastM = (u - 0.5) * (s.W - 1) * s.pixelScale;
  const northM = (0.5 - v) * (s.H - 1) * s.pixelScale;
  const latDeg = Math.max(-89.99, Math.min(89.99, s.latDeg + (northM / rM) * (180.0 / Math.PI)));
  const cosLat = Math.max(0.04, Math.cos(s.latDeg * Math.PI / 180.0));
  const lon360 = (((s.lonDeg + (eastM / (rM * cosLat)) * (180.0 / Math.PI)) % 360.0) + 360.0) % 360.0;
  const lon180 = ((lon360 + 180.0) % 360.0) - 180.0;
  return {{ latDeg, lon360, lon180, eastM: u * (s.W - 1) * s.pixelScale, southM: v * (s.H - 1) * s.pixelScale }};
}}

function buildMissionGeoJSON(s, route) {{
  const body = s.body || "moon";
  const coords = [];
  let coldestIdx = 0, steepestIdx = 0;
  route.samples.forEach((p, idx) => {{
    const geo = uvToPlanetLatLon(s, p.u, p.v);
    coords.push([Number(geo.lon180.toFixed(6)), Number(geo.latDeg.toFixed(6)), Number(p.elev.toFixed(2))]);
    if (p.tempK < route.samples[coldestIdx].tempK) coldestIdx = idx;
    if (p.slope > route.samples[steepestIdx].slope) steepestIdx = idx;
  }});
  const keyIndices = Array.from(new Set([0, coldestIdx, steepestIdx, route.samples.length - 1])).sort((a, b) => a - b);
  const features = [
    {{
      type: "Feature",
      geometry: {{ type: "LineString", coordinates: coords }},
      properties: {{
        name: `${{s.title}} Rover Traverse`,
        planet: body,
        site_key: s.key,
        pixel_scale_m: Number(s.pixelScale.toFixed(2)),
        total_distance_m: Number(route.totalDist.toFixed(1)),
        elevation_gain_m: Number(route.climb.toFixed(1)),
        max_slope_deg: Number(route.maxSlope.toFixed(2)),
        min_temp_k: Number(route.minTempK.toFixed(1)),
        min_battery_soc_pct: Number(route.minBattSoc.toFixed(1)),
        end_battery_soc_pct: Number(route.endBattSoc.toFixed(1)),
        avg_dte_pct: Number(route.avgDte.toFixed(1)),
        avg_solar_pct: Number(route.avgSolar.toFixed(1)),
        duration_min: Number(route.durationMin.toFixed(1)),
        cold_soak_min: Number(route.coldSoakMin.toFixed(1)),
        waypoints: route.samples.length,
        generated_utc: new Date().toISOString(),
        generator: "LunarSFS Planetary Rover Planner",
      }},
    }},
  ];
  keyIndices.forEach((idx) => {{
    const p = route.samples[idx];
    const geo = uvToPlanetLatLon(s, p.u, p.v);
    const role = idx === 0 ? "Start Pad" : (idx === route.samples.length - 1 ? "Goal Target" : (idx === coldestIdx ? "Coldest Thermal Point" : "Steepest Hazard Point"));
    features.push({{
      type: "Feature",
      geometry: {{ type: "Point", coordinates: [Number(geo.lon180.toFixed(6)), Number(geo.latDeg.toFixed(6)), Number(p.elev.toFixed(2))] }},
      properties: {{
        role, planet: body, dist_m: Number(p.dist.toFixed(1)),
        east_m: Number(geo.eastM.toFixed(1)), south_m: Number(geo.southM.toFixed(1)),
        elev_m: Number(p.elev.toFixed(2)), slope_deg: Number(p.slope.toFixed(2)),
        temp_max_k: Number(p.tempK.toFixed(1)), battery_soc_pct: Number(p.battSoc.toFixed(1)),
        dte_pct: Number(p.dte.toFixed(1)),
      }},
    }});
  }});
  return JSON.stringify({{ type: "FeatureCollection", name: `${{s.key}}_rover_mission`, features }}, null, 2);
}}

function buildMissionGPX(s, route) {{
  const esc = (str) => String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const body = s.body || "moon";
  const nowIso = new Date().toISOString();
  const s0 = route.samples[0], sN = route.samples[route.samples.length - 1];
  const g0 = uvToPlanetLatLon(s, s0.u, s0.v), gN = uvToPlanetLatLon(s, sN.u, sN.v);
  const trkpts = route.samples.map((p, i) => {{
    const g = uvToPlanetLatLon(s, p.u, p.v);
    return `      <trkpt lat="${{g.latDeg.toFixed(6)}}" lon="${{g.lon180.toFixed(6)}}"><ele>${{p.elev.toFixed(2)}}</ele><desc>wp=${{i}} dist=${{p.dist.toFixed(1)}}m slope=${{p.slope.toFixed(1)}}deg T=${{p.tempK.toFixed(1)}}K SoC=${{p.battSoc.toFixed(0)}}% DTE=${{p.dte.toFixed(0)}}%</desc></trkpt>`;
  }}).join("\\n");
  return [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<gpx version="1.1" creator="LunarSFS" xmlns="http://www.topografix.com/GPX/1/1">`,
    `  <metadata><name>${{esc(s.title)}} (${{esc(body)}})</name><desc>Distance ${{route.totalDist.toFixed(0)}} m · Max Slope ${{route.maxSlope.toFixed(1)}}° · Min Temp ${{route.minTempK.toFixed(0)}} K · Min Batt ${{route.minBattSoc.toFixed(0)}}%</desc><time>${{nowIso}}</time></metadata>`,
    `  <wpt lat="${{g0.latDeg.toFixed(6)}}" lon="${{g0.lon180.toFixed(6)}}"><ele>${{s0.elev.toFixed(2)}}</ele><name>Start Pad</name></wpt>`,
    `  <wpt lat="${{gN.latDeg.toFixed(6)}}" lon="${{gN.lon180.toFixed(6)}}"><ele>${{sN.elev.toFixed(2)}}</ele><name>Goal Target</name></wpt>`,
    `  <trk><name>${{esc(s.title)}} A* Traverse</name><trkseg>`,
    trkpts,
    `    </trkseg></trk>`,
    `</gpx>`,
  ].join("\\n");
}}

function buildMissionCSV(s, route) {{
  const body = s.body || "moon";
  const safeTitle = String(s.title).replace(/,/g, " ");
  const header = "wp_idx,planet,site,east_m,south_m,lat_deg,lon_deg,elev_m,uncertainty_m,slope_deg,temp_max_k,dte_pct,solar_pct,dist_m,battery_soc_pct";
  const rows = route.samples.map((p, i) => {{
    const g = uvToPlanetLatLon(s, p.u, p.v);
    return `${{i}},${{body}},${{safeTitle}},${{g.eastM.toFixed(2)}},${{g.southM.toFixed(2)}},${{g.latDeg.toFixed(6)}},${{g.lon360.toFixed(6)}},${{p.elev.toFixed(2)}},${{p.unc.toFixed(2)}},${{p.slope.toFixed(2)}},${{p.tempK.toFixed(1)}},${{p.dte.toFixed(1)}},${{p.solar.toFixed(1)}},${{p.dist.toFixed(1)}},${{p.battSoc.toFixed(1)}}`;
  }});
  return [header, ...rows].join("\\n") + "\\n";
}}

function triggerTextDownload(filename, content, mimeType) {{
  const blob = new Blob([content], {{ type: mimeType }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}}

function exportActiveMission(fmt) {{
  if (!currentRoute) loadDemoRoute();
  if (!currentRoute) {{ routeStepHint.textContent = "Plot a route first"; return; }}
  const s = DECODED[activeIdx];
  const slug = (s.key || "site").replace(/[^a-z0-9_-]/gi, "_");
  if (fmt === "geojson") {{
    triggerTextDownload(`lunarsfs_${{slug}}_mission.geojson`, buildMissionGeoJSON(s, currentRoute), "application/geo+json");
  }} else if (fmt === "gpx") {{
    triggerTextDownload(`lunarsfs_${{slug}}_mission.gpx`, buildMissionGPX(s, currentRoute), "application/gpx+xml");
  }} else {{
    triggerTextDownload(`lunarsfs_${{slug}}_mission.csv`, buildMissionCSV(s, currentRoute), "text/csv");
  }}
  routeStepHint.textContent = `✓ Exported ${{fmt.toUpperCase()}} (${{currentRoute.samples.length}} wpts)`;
}}
window._buildRoverExports = () => {{
  if (!currentRoute) loadDemoRoute();
  if (!currentRoute) return null;
  const s = DECODED[activeIdx];
  return {{
    geojson: buildMissionGeoJSON(s, currentRoute),
    gpx: buildMissionGPX(s, currentRoute),
    csv: buildMissionCSV(s, currentRoute),
  }};
}};
document.getElementById("exportGeojsonBtn").addEventListener("click", () => exportActiveMission("geojson"));
document.getElementById("exportGpxBtn").addEventListener("click", () => exportActiveMission("gpx"));
document.getElementById("exportCsvBtn").addEventListener("click", () => exportActiveMission("csv"));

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
  if (!routePickMode) document.getElementById("hudHint").textContent = "Drag to orbit 3D · Scroll to zoom · Shift+drag to pan · Toggle Split Wipe to compare LOLA vs 3D";
  render();
}});
v2Btn.addEventListener("click", () => {{
  is3D = false; v2Btn.classList.add("active"); v3Btn.classList.remove("active");
  canvas.classList.add("mode-2d");
  if (!routePickMode) document.getElementById("hudHint").textContent = "Top-down orthographic map · Hover for exact telemetry · Toggle Split Wipe to compare LOLA vs 3D";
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
const playEvaBtn = document.getElementById("playEvaBtn");
let playingEva = false;

document.getElementById("loopRouteBtn").addEventListener("click", loadSampleReturnLoop);
document.getElementById("artemisWindowBtn").addEventListener("click", () => {{
  document.getElementById("evaDateInput").value = "2027-09-15";
  document.getElementById("evaHourSlider").value = "12";
  applyMissionClock();
}});
document.getElementById("evaDateInput").addEventListener("change", applyMissionClock);
document.getElementById("evaHourSlider").addEventListener("input", applyMissionClock);

function anyAnim() {{ return animSun || animCam || drivingRover || playingEva; }}
function loop() {{
  if (!anyAnim()) return;
  if (animSun) azSlider.value = ((parseFloat(azSlider.value) + 0.7) % 360.0).toFixed(1);
  if (animCam && is3D) camYaw += 0.008;
  if (drivingRover && currentRoute) {{
    roverProgress += 0.0045;
    if (roverProgress >= 1.0) roverProgress = 0.0;
    drawProfileChart();
  }}
  if (playingEva) {{
    const hs = document.getElementById("evaHourSlider");
    hs.value = ((parseFloat(hs.value) + 0.35) % 168.0).toFixed(2);
    applyMissionClock();
    requestAnimationFrame(loop);
    return;
  }}
  render();
  requestAnimationFrame(loop);
}}

playEvaBtn.addEventListener("click", () => {{
  const was = anyAnim();
  playingEva = !playingEva;
  playEvaBtn.classList.toggle("solar-active", playingEva);
  playEvaBtn.textContent = playingEva ? "⏸ Pause EVA" : "▶ Play 7-Day EVA";
  if (!was && anyAnim()) requestAnimationFrame(loop);
}});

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

updateSplitVisuals();
loadSite(0);

// --- Interactive 3D Spin-the-Moon Globe + Dynamic Phase-B Atlas Manifest Loader ---
if (GLOBE_ENABLED) {{
  (function initMoonGlobe() {{
    const gCanvas = document.getElementById("globeCanvas");
    const gStage = document.getElementById("globeStage");
    const gPins = document.getElementById("globePins");
    const gReadout = document.getElementById("globeReadout");
    const gSubReadout = document.getElementById("globeSubReadout");
    const gCliCmd = document.getElementById("globeCliCmd");
    const gShowcase = document.getElementById("globeShowcase");
    const gToggle = document.getElementById("toggleGlobeBtn");
    const ggl = gCanvas ? gCanvas.getContext("webgl2", {{ antialias: true, alpha: true }}) : null;
    if (!ggl) return;

    const gVs = `#version 300 es
precision highp float;
precision highp int;
in vec3 a_pos;
in vec2 a_uv;
uniform mat4 u_mvp;
out vec3 v_norm;
out vec2 v_uv;
void main() {{
  v_norm = a_pos;
  v_uv = a_uv;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}}`;
    const gFs = `#version 300 es
precision highp float;
precision highp int;
in vec3 v_norm;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform int u_hasTex;
uniform vec3 u_sunDir;
uniform vec3 u_eyeDir;
uniform vec3 u_rimCol;
out vec4 fragColor;
void main() {{
  vec3 N = normalize(v_norm);
  vec3 L = normalize(u_sunDir);
  vec3 V = normalize(u_eyeDir);
  float ndl = max(dot(N, L), 0.0);
  float ndv = max(dot(N, V), 0.05);
  float ls = (2.0 * ndl) / (ndl + ndv + 0.05);
  float shade = 0.18 + 0.82 * (0.45 * ndl + 0.55 * ls);
  vec3 alb = u_hasTex == 1 ? texture(u_tex, v_uv).rgb : vec3(0.55 + 0.12 * sin(v_uv.x * 24.0) * cos(v_uv.y * 18.0));
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.8);
  vec3 col = alb * shade + u_rimCol * rim * 0.58;
  fragColor = vec4(col, 1.0);
}}`;

    function mkGProg(vs, fs) {{
      const s1 = ggl.createShader(ggl.VERTEX_SHADER); ggl.shaderSource(s1, vs); ggl.compileShader(s1);
      if (!ggl.getShaderParameter(s1, ggl.COMPILE_STATUS)) throw new Error(ggl.getShaderInfoLog(s1));
      const s2 = ggl.createShader(ggl.FRAGMENT_SHADER); ggl.shaderSource(s2, fs); ggl.compileShader(s2);
      if (!ggl.getShaderParameter(s2, ggl.COMPILE_STATUS)) throw new Error(ggl.getShaderInfoLog(s2));
      const p = ggl.createProgram(); ggl.attachShader(p, s1); ggl.attachShader(p, s2); ggl.linkProgram(p);
      if (!ggl.getProgramParameter(p, ggl.LINK_STATUS)) throw new Error(ggl.getProgramInfoLog(p));
      return p;
    }}
    const gProg = mkGProg(gVs, gFs);

    // Build UV sphere: lon180 in [-180, 180] -> u = (lon180 + 180) / 360, lat in [+90, -90] -> v = (90 - lat) / 180
    // Convention: x = cos(lat)*sin(lon), y = sin(lat), z = cos(lat)*cos(lon) so Nearside (0E) faces +Z!
    const LAT_S = 48, LON_S = 72;
    const gVerts = [], gIdxs = [];
    for (let i = 0; i <= LAT_S; i++) {{
      const v = i / LAT_S;
      const lat = (0.5 - v) * Math.PI;
      const cl = Math.cos(lat), sl = Math.sin(lat);
      for (let j = 0; j <= LON_S; j++) {{
        const u = j / LON_S;
        const lon = (u * 2.0 - 1.0) * Math.PI;
        gVerts.push(cl * Math.sin(lon), sl, cl * Math.cos(lon), u, v);
      }}
    }}
    for (let i = 0; i < LAT_S; i++) {{
      for (let j = 0; j < LON_S; j++) {{
        const a = i * (LON_S + 1) + j, b = a + LON_S + 1;
        gIdxs.push(a, b, a + 1, a + 1, b, b + 1);
      }}
    }}
    const gVao = ggl.createVertexArray(); ggl.bindVertexArray(gVao);
    const gVb = ggl.createBuffer(); ggl.bindBuffer(ggl.ARRAY_BUFFER, gVb);
    ggl.bufferData(ggl.ARRAY_BUFFER, new Float32Array(gVerts), ggl.STATIC_DRAW);
    const locP = ggl.getAttribLocation(gProg, "a_pos"), locU = ggl.getAttribLocation(gProg, "a_uv");
    ggl.enableVertexAttribArray(locP); ggl.vertexAttribPointer(locP, 3, ggl.FLOAT, false, 20, 0);
    ggl.enableVertexAttribArray(locU); ggl.vertexAttribPointer(locU, 2, ggl.FLOAT, false, 20, 12);
    const gIb = ggl.createBuffer(); ggl.bindBuffer(ggl.ELEMENT_ARRAY_BUFFER, gIb);
    ggl.bufferData(ggl.ELEMENT_ARRAY_BUFFER, new Uint16Array(gIdxs), ggl.STATIC_DRAW);

    const PLANET_CFG = {{
      moon:      {{ label: "Moon",      texUrl: GLOBE_TEXTURE_URL,                rim: [0.10, 0.24, 0.45], poleLat: -86, poleLon: 130 }},
      mercury:   {{ label: "Mercury",   texUrl: "assets/mercury_mdis_1024.jpg",   rim: [0.58, 0.44, 0.20], poleLat:  84, poleLon:  63 }},
      mars:      {{ label: "Mars",      texUrl: "assets/mars_mdim_1024.jpg",      rim: [0.82, 0.34, 0.16], poleLat:  73, poleLon: 164 }},
      phobos:    {{ label: "Phobos",    texUrl: "assets/phobos_1024.jpg",         rim: [0.46, 0.38, 0.32], poleLat: -45, poleLon: 355 }},
      ceres:     {{ label: "1 Ceres",   texUrl: "assets/ceres_1024.jpg",          rim: [0.36, 0.48, 0.62], poleLat:  20, poleLon: 239 }},
      vesta:     {{ label: "4 Vesta",   texUrl: "assets/vesta_1024.jpg",          rim: [0.52, 0.48, 0.38], poleLat: -72, poleLon:  86 }},
      pluto:     {{ label: "Pluto",     texUrl: "assets/pluto_1024.jpg",          rim: [0.68, 0.46, 0.36], poleLat:  25, poleLon: 175 }},
      charon:    {{ label: "Charon",    texUrl: "assets/charon_1024.jpg",         rim: [0.48, 0.40, 0.46], poleLat:  65, poleLon:  18 }},
      europa:    {{ label: "Europa",    texUrl: "assets/europa_1024.jpg",         rim: [0.45, 0.68, 0.88], poleLat:  10, poleLon:  87 }},
      ganymede:  {{ label: "Ganymede",  texUrl: "assets/ganymede_1024.jpg",       rim: [0.46, 0.50, 0.56], poleLat:  47, poleLon: 230 }},
      callisto:  {{ label: "Callisto",  texUrl: "assets/callisto_1024.jpg",       rim: [0.44, 0.38, 0.34], poleLat:  15, poleLon: 304 }},
      io:        {{ label: "Io",        texUrl: "assets/io_1024.jpg",             rim: [0.88, 0.68, 0.18], poleLat:  63, poleLon: 236 }},
      enceladus: {{ label: "Enceladus", texUrl: "assets/enceladus_1024.jpg",      rim: [0.42, 0.82, 0.98], poleLat: -82, poleLon:  74 }},
      mimas:     {{ label: "Mimas",     texUrl: "assets/mimas_1024.jpg",          rim: [0.45, 0.55, 0.72], poleLat:  -1, poleLon: 248 }},
      iapetus:   {{ label: "Iapetus",   texUrl: "assets/iapetus_1024.jpg",        rim: [0.54, 0.46, 0.38], poleLat:   0, poleLon: 180 }},
      rhea:      {{ label: "Rhea",      texUrl: "assets/rhea_1024.jpg",           rim: [0.46, 0.54, 0.64], poleLat:  34, poleLon: 208 }},
      dione:     {{ label: "Dione",     texUrl: "assets/dione_1024.jpg",          rim: [0.42, 0.56, 0.70], poleLat:  26, poleLon: 314 }},
      tethys:    {{ label: "Tethys",    texUrl: "assets/tethys_1024.jpg",         rim: [0.40, 0.60, 0.78], poleLat:  33, poleLon: 231 }},
    }};
    let activePlanet = "moon";
    const gTexMap = {{}};
    const gImgMap = {{}};
    const gTexReady = {{}};
    const gTexLoading = {{}};
    const PLANET_RADIUS_KM = {{
      moon: 1737.4, mercury: 2439.7, mars: 3389.5, phobos: 11.27,
      ceres: 469.7, vesta: 262.7, pluto: 1188.3, charon: 606.0,
      europa: 1560.8, ganymede: 2634.1, callisto: 2410.3, io: 1821.6,
      enceladus: 252.1, mimas: 198.2, iapetus: 734.5, rhea: 763.8, dione: 561.4, tethys: 531.1,
    }};
    // Future Hugging Face Dataset Cache / Space endpoints (leave empty for 100% serverless browser ONNX)
    const HF_CACHE_BASE = "";
    const HF_SPACE_API = "";
    const userPins = [];
    let pinMode = false;
    let selectedPinTarget = null;
    const gPinModeBtn = document.getElementById("gPinModeBtn");
    const gClearPinsBtn = document.getElementById("gClearPinsBtn");
    const gOpenPinSlabBtn = document.getElementById("gOpenPinSlabBtn");

    function ensurePlanetTexture(pkey) {{
      const pcfg = PLANET_CFG[pkey];
      if (!pcfg || gTexReady[pkey] || gTexLoading[pkey]) return;
      gTexLoading[pkey] = true;
      const tx = gTexMap[pkey] || ggl.createTexture();
      gTexMap[pkey] = tx;
      const im = new Image();
      im.crossOrigin = "anonymous";
      im.onload = () => {{
        gImgMap[pkey] = im;
        ggl.bindTexture(ggl.TEXTURE_2D, tx);
        ggl.texImage2D(ggl.TEXTURE_2D, 0, ggl.RGBA, ggl.RGBA, ggl.UNSIGNED_BYTE, im);
        ggl.texParameteri(ggl.TEXTURE_2D, ggl.TEXTURE_MIN_FILTER, ggl.LINEAR);
        ggl.texParameteri(ggl.TEXTURE_2D, ggl.TEXTURE_MAG_FILTER, ggl.LINEAR);
        ggl.texParameteri(ggl.TEXTURE_2D, ggl.TEXTURE_WRAP_S, ggl.REPEAT);
        ggl.texParameteri(ggl.TEXTURE_2D, ggl.TEXTURE_WRAP_T, ggl.CLAMP_TO_EDGE);
        gTexReady[pkey] = 1;
        if (activePlanet === pkey) renderGlobe();
      }};
      im.src = pcfg.texUrl;
    }}
    ensurePlanetTexture("moon");

    function angDistDeg(lat1, lon1, lat2, lon2) {{
      const dLat = lat1 - lat2;
      let dLon = Math.abs((((lon1 - lon2) % 360) + 540) % 360 - 180);
      const c = Math.cos(((lat1 + lat2) * 0.5) * Math.PI / 180.0);
      return Math.hypot(dLat, dLon * Math.max(0.15, Math.abs(c)));
    }}

    function cropPlanetPatch96(pkey, latDeg, lonDeg) {{
      const im = gImgMap[pkey];
      if (!im || !im.naturalWidth) return null;
      const N = 96;
      const off = document.createElement("canvas");
      off.width = im.naturalWidth;
      off.height = im.naturalHeight;
      const octx = off.getContext("2d");
      octx.drawImage(im, 0, 0);
      const full = octx.getImageData(0, 0, off.width, off.height).data;
      const W = off.width, H = off.height;

      // Smooth bilinear sub-pixel crop (~22 deg window, cos(lat) aspect preservation -> zero pixel stair-stepping!)
      const latSpanDeg = 22.0;
      const cosLat = Math.max(0.22, Math.cos(latDeg * Math.PI / 180.0));
      const lonSpanDeg = Math.min(84.0, latSpanDeg / cosLat);
      const luma = (pxi, pyi) => {{
        const wx = ((pxi % W) + W) % W;
        const wy = Math.max(0, Math.min(H - 1, pyi));
        const offIdx = (wy * W + wx) * 4;
        return (0.299 * full[offIdx] + 0.587 * full[offIdx + 1] + 0.114 * full[offIdx + 2]) / 255.0;
      }};
      const out = new Float32Array(N * N);
      for (let r = 0; r < N; r++) {{
        const fy = (r / (N - 1) - 0.5) * latSpanDeg;
        const latR = Math.max(-89.2, Math.min(89.2, latDeg - fy));
        const yf = ((90.0 - latR) / 180.0) * (H - 1);
        const y0 = Math.floor(yf), y1 = Math.min(H - 1, y0 + 1), wy = yf - y0;
        for (let c = 0; c < N; c++) {{
          const fx = (c / (N - 1) - 0.5) * lonSpanDeg;
          const lonC = (((lonDeg + fx) % 360.0) + 360.0) % 360.0;
          const lon180 = lonC > 180.0 ? lonC - 360.0 : lonC;
          const xf = ((lon180 + 180.0) / 360.0) * W;
          const x0 = Math.floor(xf), x1 = x0 + 1, wx = xf - x0;
          const v00 = luma(x0, y0), v01 = luma(x1, y0);
          const v10 = luma(x0, y1), v11 = luma(x1, y1);
          out[r * N + c] = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
        }}
      }}
      const rKm = PLANET_RADIUS_KM[pkey] || 1737.4;
      const windowM = (latSpanDeg * Math.PI / 180.0) * rKm * 1000.0;
      const scaleM = windowM / N;
      return {{ imgGray96: out, scaleM }};
    }}

    async function openPinnedCoordinate(pkey, latDeg, lonDeg, label) {{
      const pName = (PLANET_CFG[pkey] || PLANET_CFG.moon).label;
      const ns = latDeg >= 0 ? `${{latDeg.toFixed(2)}}°N` : `${{Math.abs(latDeg).toFixed(2)}}°S`;
      const ew = `${{lonDeg.toFixed(2)}}°E`;
      // Tier 1: Check nearby pre-computed high-res NASA / Atlas / 18-World tiles (< 1.5 deg)
      let bestDecIdx = -1, bestDecDist = 1.5;
      DECODED.forEach((s, idx) => {{
        if ((s.body || "moon") !== pkey) return;
        if ((s.key || "").startsWith("pin_")) return;
        const d = angDistDeg(latDeg, lonDeg, s.latDeg, s.lonDeg);
        if (d < bestDecDist) {{ bestDecDist = d; bestDecIdx = idx; }}
      }});
      if (bestDecIdx >= 0) {{
        loadSite(bestDecIdx);
        if (typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
        return;
      }}
      const remotePool = pkey === "moon" ? atlasEntries.concat(solarEntries.filter(x => x.planet === "moon")) : solarEntries.filter(x => x.planet === pkey);
      let bestRem = null, bestRemDist = 1.5;
      for (const re of remotePool) {{
        const d = angDistDeg(latDeg, lonDeg, re.lat_deg, re.lon_deg);
        if (d < bestRemDist) {{ bestRemDist = d; bestRem = re; }}
      }}
      if (bestRem) {{
        await loadRemoteAtlasEntry(bestRem, pName);
        return;
      }}
      // Tier 2: Future Hugging Face Dataset Cache / Space API hook (instant meter-scale when configured!)
      const pinKey = `pin_${{pkey}}_${{latDeg.toFixed(2)}}_${{lonDeg.toFixed(2)}}`;
      if (HF_CACHE_BASE) {{
        try {{
          const r = await fetch(`${{HF_CACHE_BASE}}/${{pkey}}/${{pinKey}}.json`);
          if (r.ok) {{
            const raw = await r.json();
            const dec = decodeSiteObj(raw);
            let idx = DECODED.findIndex(x => x.key === dec.key);
            if (idx >= 0) DECODED[idx] = dec; else {{ DECODED.push(dec); idx = DECODED.length - 1; }}
            loadSite(idx);
            if (typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
            return;
          }}
        }} catch (_) {{}}
      }}
      // Tier 3: Instant In-Browser Multi-World Foundation v2 Neural SFS on real NASA global texture (~100 ms!)
      if (typeof window._buildNeuralSlabFromGrayscale !== "function") {{
        gSubReadout.textContent = "In-browser ML engine unavailable on this page.";
        return;
      }}
      const patch = cropPlanetPatch96(pkey, latDeg, lonDeg);
      if (!patch) {{
        gSubReadout.textContent = `Waiting for ${{pName}} texture to finish loading — try clicking the pin again in 1 s.`;
        return;
      }}
      gSubReadout.textContent = `🧠 Running Multi-World Foundation v2 Neural SFS on ${{pName}} (${{ns}}, ${{ew}})...`;
      if (gOpenPinSlabBtn) gOpenPinSlabBtn.disabled = true;
      try {{
        await window._buildNeuralSlabFromGrayscale({{
          imgGray96: patch.imgGray96,
          planet: pkey,
          latDeg,
          lonDeg,
          scaleM: patch.scaleM,
          title: `📍 ${{pName}} · ${{label || (ns + ", " + ew)}}`,
          key: pinKey,
          sunAz: 255.0,
          sunEl: 24.0,
        }});
        gSubReadout.textContent = `✓ Loaded live Neural 3D Slab at ${{pName}} (${{ns}}, ${{ew}})!`;
      }} catch (err) {{
        gSubReadout.textContent = `Neural SFS error: ${{err.message || err}}`;
      }} finally {{
        if (gOpenPinSlabBtn) gOpenPinSlabBtn.disabled = false;
      }}
    }}

    let solarEntries = [];
    async function loadRemoteAtlasEntry(ae, labelPrefix, switchToTerrain = true) {{
      let existing = DECODED.findIndex(x => x.key === ae.tile_id);
      if (existing >= 0) {{
        document.querySelectorAll(".site-pill").forEach((el, k) => el.classList.toggle("active", k === existing));
        loadSite(existing);
        if (switchToTerrain && typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
        return;
      }}
      try {{
        gSubReadout.textContent = `Loading ${{labelPrefix}} ${{ae.title || ae.tile_id}}...`;
        const resp = await fetch(ae.payload_url);
        if (!resp.ok) throw new Error(`HTTP ${{resp.status}}`);
        const raw = await resp.json();
        const dec = decodeSiteObj(raw);
        DECODED.push(dec);
        const newIdx = DECODED.length - 1;
        const pillsEl = document.getElementById("sitePills");
        if (pillsEl) {{
          const b = document.createElement("button");
          b.className = "site-pill";
          b.dataset.idx = String(newIdx);
          b.textContent = dec.title;
          b.addEventListener("click", () => {{
            document.querySelectorAll(".site-pill").forEach(el => el.classList.remove("active"));
            b.classList.add("active");
            loadSite(newIdx);
          }});
          pillsEl.appendChild(b);
        }}
        document.querySelectorAll(".site-pill").forEach((el, k) => el.classList.toggle("active", k === newIdx));
        loadSite(newIdx);
        if (switchToTerrain && typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
      }} catch (e) {{
        gSubReadout.textContent = `Failed to load tile: ${{e}}`;
      }}
    }}

    function setGlobePlanet(pkey, autoSelectFirst) {{
      if (!PLANET_CFG[pkey]) return;
      activePlanet = pkey;
      ensurePlanetTexture(pkey);
      document.getElementById("gPlanetMoon").classList.toggle("active", pkey === "moon");
      document.getElementById("gPlanetMercury").classList.toggle("active", pkey === "mercury");
      document.getElementById("gPlanetMars").classList.toggle("active", pkey === "mars");
      const selEl = document.getElementById("gPlanetSelect");
      if (selEl && selEl.value !== pkey) selEl.value = pkey;
      if (autoSelectFirst) {{
        const firstIdx = DECODED.findIndex(x => (x.body || "moon") === pkey);
        if (firstIdx >= 0) {{
          document.querySelectorAll(".site-pill").forEach((el, k) => el.classList.toggle("active", k === firstIdx));
          loadSite(firstIdx);
          return;
        }}
        const firstSolar = solarEntries.find(x => x.planet === pkey);
        if (firstSolar) {{
          focusGlobe(firstSolar.lat_deg, firstSolar.lon_deg);
          loadRemoteAtlasEntry(firstSolar, PLANET_CFG[pkey].label, false);
          return;
        }}
        const pc = PLANET_CFG[pkey];
        focusGlobe(pc.poleLat, pc.poleLon);
        updateGlobeReadout(pc.poleLat, pc.poleLon, pc.label, `Click any pin or surface spot on ${{pc.label}} to reconstruct in 3D!`, "global", pkey);
      }}
      renderGlobe();
    }}

    let gYaw = 0.25, gPitch = -0.35; // Start showing Nearside + South Pole nicely
    let gDist = 3.25;
    let gLastMVP = null, gEye = [0, 0, 2.75];
    let gDrag = false, gMoved = false, gLx = 0, gLy = 0;
    let atlasEntries = [];

    function dot3(a, b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }}
    function norm3(v) {{ const l = Math.hypot(v[0], v[1], v[2]) || 1.0; return [v[0]/l, v[1]/l, v[2]/l]; }}
    function cross3(a, b) {{ return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }}
    function mulMat4Vec4(m, v) {{
      return [
        m[0]*v[0] + m[4]*v[1] + m[8]*v[2] + m[12]*v[3],
        m[1]*v[0] + m[5]*v[1] + m[9]*v[2] + m[13]*v[3],
        m[2]*v[0] + m[6]*v[1] + m[10]*v[2] + m[14]*v[3],
        m[3]*v[0] + m[7]*v[1] + m[11]*v[2] + m[15]*v[3],
      ];
    }}
    function latLonToXYZ(latDeg, lonDeg) {{
      const la = latDeg * Math.PI / 180.0, lo = lonDeg * Math.PI / 180.0;
      return [Math.cos(la) * Math.sin(lo), Math.sin(la), Math.cos(la) * Math.cos(lo)];
    }}

    function updateGlobeReadout(latDeg, lonDeg, title, desc, modeHint, planetName) {{
      const p = planetName || activePlanet || "moon";
      const lon360 = ((lonDeg % 360) + 360) % 360;
      const ns = latDeg >= 0 ? `${{latDeg.toFixed(3)}}°N` : `${{Math.abs(latDeg).toFixed(3)}}°S`;
      const hemi = p === "moon"
        ? (latDeg <= -80 ? "South Pole PSR" : ((lon360 <= 90 || lon360 >= 270) ? "Nearside" : "Farside"))
        : (PLANET_CFG[p] ? PLANET_CFG[p].label : p.toUpperCase());
      gReadout.textContent = title ? `${{title}} · ${{ns}}, ${{lon360.toFixed(3)}}°E (${{hemi}})` : `${{ns}}, ${{lon360.toFixed(3)}}°E (${{hemi}})`;
      if (desc) gSubReadout.textContent = desc;
      const mFlag = modeHint || (p === "moon" && latDeg <= -80 ? "auto" : "global");
      const pFlag = p === "moon" ? "" : ` --planet ${{p}}`;
      gCliCmd.textContent = `lunarsfs reconstruct${{pFlag}} --lat ${{latDeg.toFixed(3)}} --lon ${{lon360.toFixed(3)}} --mode ${{mFlag}}`;
    }}

    function focusGlobe(latDeg, lonDeg) {{
      const lon360 = ((lonDeg % 360) + 360) % 360;
      const lon180 = ((lon360 + 180) % 360) - 180;
      gYaw = lon180 * Math.PI / 180.0;
      gPitch = Math.max(-1.42, Math.min(1.42, latDeg * Math.PI / 180.0));
      renderGlobe();
    }}

    // Build Multi-World jump buttons (Mercury, Mars, Ceres)
    const mwBar = document.getElementById("multiWorldBar");
    const mwBtns = document.getElementById("multiWorldBtns");
    DECODED.forEach((s, i) => {{
      if (s.body && s.body !== "moon") {{
        mwBar.style.display = "block";
        const b = document.createElement("button");
        b.className = "g-btn";
        b.textContent = s.title;
        b.addEventListener("click", () => {{
          document.querySelectorAll(".site-pill").forEach((el, k) => el.classList.toggle("active", k === i));
          loadSite(i);
          if (typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
        }});
        mwBtns.appendChild(b);
      }}
    }});

    function syncGlobeToSite(idx) {{
      const s = DECODED[idx];
      if (!s) return;
      const body = s.body || "moon";
      if (PLANET_CFG[body] && activePlanet !== body) {{
        setGlobePlanet(body, false);
      }}
      focusGlobe(s.latDeg, s.lonDeg);
      updateGlobeReadout(
        s.latDeg, s.lonDeg, s.title, s.metricsLine,
        body === "moon" ? (s.isPsr ? "shadowcam" : (s.category === "global_mv" ? "global" : "auto")) : "global",
        body
      );
    }}
    window._syncGlobeToSite = syncGlobeToSite;

    function renderGlobePins() {{
      if (!gLastMVP) return;
      const rect = gStage.getBoundingClientRect();
      gPins.innerHTML = "";

      const allPins = [];
      DECODED.forEach((s, idx) => {{
        const body = s.body || "moon";
        if (body !== activePlanet) return;
        // Avoid duplicating Shackleton 1km / synthetic PSR directly on top of Shackleton PSR
        if (s.key === "psr" || s.key === "shackleton_1km") return;
        allPins.push({{
          label: body === "moon" ? s.title.split(" · ")[0] : (s.title.split(" · ")[1] || s.title).split(" (")[0],
          lat: s.latDeg,
          lon: s.lonDeg,
          cat: s.category || "nasa_hd",
          active: idx === activeIdx,
          onClick: () => {{
            document.querySelectorAll(".site-pill").forEach((el, k) => el.classList.toggle("active", k === idx));
            loadSite(idx);
            if (typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
          }},
        }});
      }});

      if (activePlanet === "moon") atlasEntries.forEach((ae) => {{
        allPins.push({{
          label: ae.title || ae.tile_id,
          lat: ae.lat_deg,
          lon: ae.lon_deg,
          cat: "atlas",
          active: DECODED[activeIdx] && DECODED[activeIdx].key === ae.tile_id,
          onClick: () => loadRemoteAtlasEntry(ae, "Artemis Atlas"),
        }});
      }});

      const existingKeys = new Set(DECODED.map(x => x.key));
      solarEntries.forEach((se) => {{
        if (se.planet !== activePlanet) return;
        if (existingKeys.has(se.tile_id)) return;
        allPins.push({{
          label: se.title || se.tile_id,
          lat: se.lat_deg,
          lon: se.lon_deg,
          cat: "solar_atlas",
          active: DECODED[activeIdx] && DECODED[activeIdx].key === se.tile_id,
          onClick: () => loadRemoteAtlasEntry(se, (PLANET_CFG[se.planet] || {{ label: se.planet }}).label),
        }});
      }});

      userPins.forEach((up) => {{
        if (up.planet !== activePlanet) return;
        allPins.push({{
          label: up.label,
          lat: up.lat,
          lon: up.lon,
          cat: "user_pin",
          active: DECODED[activeIdx] && DECODED[activeIdx].key === up.key,
          onClick: () => openPinnedCoordinate(up.planet, up.lat, up.lon, up.shortCoord),
        }});
      }});

      const eyeNorm = norm3(gEye);
      for (const pin of allPins) {{
        const p = latLonToXYZ(pin.lat, pin.lon);
        // Backface cull pins on the hidden hemisphere
        if (dot3(p, eyeNorm) < 0.08) continue;
        const c = mulMat4Vec4(gLastMVP, [p[0] * 1.01, p[1] * 1.01, p[2] * 1.01, 1.0]);
        if (c[3] <= 0.01) continue;
        const sx = (c[0] / c[3] * 0.5 + 0.5) * rect.width;
        const sy = (0.5 - c[1] / c[3] * 0.5) * rect.height;
        if (sx < 8 || sx > rect.width - 8 || sy < 8 || sy > rect.height - 8) continue;
        const el = document.createElement("div");
        el.className = `g-pin cat-${{pin.cat}}${{pin.active ? " active" : ""}}`;
        el.style.left = `${{sx.toFixed(1)}}px`;
        el.style.top = `${{sy.toFixed(1)}}px`;
        el.innerHTML = `<span class="g-dot"></span><span>${{pin.label}}</span>`;
        el.addEventListener("click", (ev) => {{ ev.stopPropagation(); pin.onClick(); }});
        gPins.appendChild(el);
      }}
    }}

    function renderGlobe() {{
      if (gShowcase.classList.contains("collapsed") || gShowcase.classList.contains("tab-hidden")) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(gStage.clientWidth * dpr));
      const h = Math.max(1, Math.floor(gStage.clientHeight * dpr));
      if (gCanvas.width !== w || gCanvas.height !== h) {{ gCanvas.width = w; gCanvas.height = h; }}
      ggl.viewport(0, 0, w, h);
      ggl.clearColor(0.0, 0.0, 0.0, 0.0);
      ggl.clear(ggl.COLOR_BUFFER_BIT | ggl.DEPTH_BUFFER_BIT);
      ggl.enable(ggl.DEPTH_TEST);

      gEye = [
        gDist * Math.cos(gPitch) * Math.sin(gYaw),
        gDist * Math.sin(gPitch),
        gDist * Math.cos(gPitch) * Math.cos(gYaw),
      ];
      const up = Math.abs(gPitch) > 1.48 ? [-Math.sin(gYaw), 0, -Math.cos(gYaw)] : [0, 1, 0];
      const proj = mat4Persp(40 * Math.PI / 180, w / h, 0.1, 20.0);
      const view = mat4LookAt(gEye, [0, 0, 0], up);
      gLastMVP = mat4Mul(proj, view);

      // Sun slightly offset from viewer so relief pops cleanly on every hemisphere
      const sunYaw = gYaw + 0.55, sunPitch = gPitch + 0.25;
      const sunDir = [
        Math.cos(sunPitch) * Math.sin(sunYaw),
        Math.sin(sunPitch),
        Math.cos(sunPitch) * Math.cos(sunYaw),
      ];

      const pcfg = PLANET_CFG[activePlanet] || PLANET_CFG.moon;
      ggl.useProgram(gProg);
      ggl.uniformMatrix4fv(ggl.getUniformLocation(gProg, "u_mvp"), false, gLastMVP);
      ggl.uniform1i(ggl.getUniformLocation(gProg, "u_tex"), 0);
      ggl.uniform1i(ggl.getUniformLocation(gProg, "u_hasTex"), gTexReady[activePlanet] || 0);
      ggl.uniform3fv(ggl.getUniformLocation(gProg, "u_sunDir"), sunDir);
      ggl.uniform3fv(ggl.getUniformLocation(gProg, "u_eyeDir"), norm3(gEye));
      ggl.uniform3fv(ggl.getUniformLocation(gProg, "u_rimCol"), pcfg.rim);
      ggl.activeTexture(ggl.TEXTURE0);
      ggl.bindTexture(ggl.TEXTURE_2D, gTexMap[activePlanet] || gTexMap.moon);
      ggl.bindVertexArray(gVao);
      ggl.drawElements(ggl.TRIANGLES, gIdxs.length, ggl.UNSIGNED_SHORT, 0);
      renderGlobePins();
    }}

    // Ray-sphere intersection for clicking any spot on the 3D Moon
    function pickGlobePoint(clientX, clientY) {{
      const rect = gStage.getBoundingClientRect();
      const ndcX = ((clientX - rect.left) / rect.width) * 2.0 - 1.0;
      const ndcY = 1.0 - ((clientY - rect.top) / rect.height) * 2.0;
      const aspect = rect.width / Math.max(rect.height, 1);
      const tanHalf = Math.tan(20 * Math.PI / 180);
      const f = norm3([-gEye[0], -gEye[1], -gEye[2]]);
      const upRef = Math.abs(gPitch) > 1.48 ? [-Math.sin(gYaw), 0, -Math.cos(gYaw)] : [0, 1, 0];
      const r = norm3(cross3(f, upRef));
      const u = cross3(r, f);
      const rd = norm3([
        f[0] + r[0] * ndcX * aspect * tanHalf + u[0] * ndcY * tanHalf,
        f[1] + r[1] * ndcX * aspect * tanHalf + u[1] * ndcY * tanHalf,
        f[2] + r[2] * ndcX * aspect * tanHalf + u[2] * ndcY * tanHalf,
      ]);
      const b = dot3(gEye, rd);
      const c = dot3(gEye, gEye) - 1.0;
      const disc = b * b - c;
      if (disc < 0) return null;
      const t = -b - Math.sqrt(disc);
      if (t <= 0) return null;
      const hit = [gEye[0] + rd[0] * t, gEye[1] + rd[1] * t, gEye[2] + rd[2] * t];
      const lat = Math.asin(Math.max(-1, Math.min(1, hit[1]))) * 180.0 / Math.PI;
      const lon = ((Math.atan2(hit[0], hit[2]) * 180.0 / Math.PI) + 360.0) % 360.0;
      return {{ lat, lon }};
    }}

    gStage.addEventListener("pointerdown", (e) => {{
      gDrag = true; gMoved = false; gLx = e.clientX; gLy = e.clientY;
    }});
    window.addEventListener("pointermove", (e) => {{
      if (!gDrag) return;
      const dx = e.clientX - gLx, dy = e.clientY - gLy;
      if (Math.hypot(dx, dy) > 3) gMoved = true;
      gLx = e.clientX; gLy = e.clientY;
      gYaw -= dx * 0.009;
      gPitch = Math.max(-1.45, Math.min(1.45, gPitch + dy * 0.009));
      renderGlobe();
    }});
    window.addEventListener("pointerup", (e) => {{
      if (!gDrag) return;
      gDrag = false;
      if (!gMoved && e.target === gCanvas) {{
        const hit = pickGlobePoint(e.clientX, e.clientY);
        if (hit) {{
          const pName = (PLANET_CFG[activePlanet] || PLANET_CFG.moon).label;
          const ns = hit.lat >= 0 ? `${{hit.lat.toFixed(1)}}°N` : `${{Math.abs(hit.lat).toFixed(1)}}°S`;
          const ew = `${{hit.lon.toFixed(1)}}°E`;
          const shortCoord = `${{ns}}, ${{ew}}`;
          selectedPinTarget = {{ planet: activePlanet, lat: hit.lat, lon: hit.lon, shortCoord }};
          if (gOpenPinSlabBtn) {{
            gOpenPinSlabBtn.style.display = "block";
            gOpenPinSlabBtn.textContent = `🏔 Load 3D Slab at ${{pName}} (${{shortCoord}})`;
          }}
          if (pinMode) {{
            const pinKey = `pin_${{activePlanet}}_${{hit.lat.toFixed(2)}}_${{hit.lon.toFixed(2)}}`;
            userPins.push({{
              key: pinKey,
              planet: activePlanet,
              lat: hit.lat,
              lon: hit.lon,
              shortCoord,
              label: `📍 ${{shortCoord}}`,
            }});
            const cntEl = document.getElementById("userPinCount");
            if (cntEl) cntEl.textContent = String(userPins.length);
            if (gClearPinsBtn) gClearPinsBtn.style.display = "inline-block";
            updateGlobeReadout(
              hit.lat, hit.lon, `Pinned: ${{pName}} (${{shortCoord}})`,
              `Pin stuck! Click your new pink pin on the globe (or click "Load 3D Slab" below) to generate its live 3D terrain slab.`,
              activePlanet === "moon" && hit.lat <= -80 ? "auto" : "global",
              activePlanet
            );
            renderGlobe();
          }} else {{
            updateGlobeReadout(
              hit.lat, hit.lon, null,
              `Click "Load 3D Slab" below for instant in-browser Neural SFS, or toggle 📍 Stick a Pin to drop custom pins on ${{pName}}.`,
              activePlanet === "moon" && hit.lat <= -80 ? "auto" : "global",
              activePlanet
            );
          }}
        }}
      }}
    }});

    if (gPinModeBtn) {{
      gPinModeBtn.addEventListener("click", () => {{
        pinMode = !pinMode;
        gPinModeBtn.classList.toggle("pin-active", pinMode);
        gPinModeBtn.textContent = pinMode ? "📍 Pin Mode: ON" : "📍 Stick a Pin";
        gStage.classList.toggle("pin-mode", pinMode);
        gSubReadout.textContent = pinMode
          ? "Pin Mode ON — click anywhere on the planet to stick a pin, then click the pin to load its 3D slab!"
          : "Click any glowing pin to open its 3D terrain — or toggle 📍 Stick a Pin to drop custom pins.";
      }});
    }}
    if (gClearPinsBtn) {{
      gClearPinsBtn.addEventListener("click", () => {{
        userPins.length = 0;
        const cntEl = document.getElementById("userPinCount");
        if (cntEl) cntEl.textContent = "0";
        gClearPinsBtn.style.display = "none";
        renderGlobe();
      }});
    }}
    if (gOpenPinSlabBtn) {{
      gOpenPinSlabBtn.addEventListener("click", () => {{
        if (!selectedPinTarget) return;
        openPinnedCoordinate(selectedPinTarget.planet, selectedPinTarget.lat, selectedPinTarget.lon, selectedPinTarget.shortCoord);
      }});
    }}

    document.getElementById("gPlanetMoon").addEventListener("click", () => setGlobePlanet("moon", true));
    document.getElementById("gPlanetMercury").addEventListener("click", () => setGlobePlanet("mercury", true));
    document.getElementById("gPlanetMars").addEventListener("click", () => setGlobePlanet("mars", true));
    const gPlanetSelect = document.getElementById("gPlanetSelect");
    if (gPlanetSelect) gPlanetSelect.addEventListener("change", (e) => setGlobePlanet(e.target.value, true));
    document.getElementById("gBtnNearside").addEventListener("click", () => {{ focusGlobe(5, 0); }});
    document.getElementById("gBtnFarside").addEventListener("click", () => {{ focusGlobe(-10, 180); }});
    document.getElementById("gBtnSouthPole").addEventListener("click", () => {{
      const pc = PLANET_CFG[activePlanet] || PLANET_CFG.moon;
      focusGlobe(pc.poleLat, pc.poleLon);
    }});
    gToggle.addEventListener("click", () => {{
      const coll = gShowcase.classList.toggle("collapsed");
      gToggle.textContent = coll ? "Show 3D Globe ▼" : "Hide Globe ▲";
      if (!coll) renderGlobe();
    }});
    window.addEventListener("resize", renderGlobe);

    // Dynamically load Phase-B Artemis III Atlas tiles if present in docs/atlas/atlas_manifest.json
    fetch(ATLAS_MANIFEST_URL)
      .then(r => r.ok ? r.json() : null)
      .then(man => {{
        if (!man || !Array.isArray(man.tiles)) return;
        atlasEntries = man.tiles.filter(t => t.status === "done" && t.payload_url);
        const cntEl = document.getElementById("atlasCount");
        if (cntEl) cntEl.textContent = String(atlasEntries.length);
        renderGlobe();
      }})
      .catch(() => {{}});

    // Dynamically load 18-World Solar System Sweep tiles if present in docs/atlas/solar_manifest.json
    fetch(SOLAR_MANIFEST_URL)
      .then(r => r.ok ? r.json() : null)
      .then(man => {{
        if (!man || !Array.isArray(man.tiles)) return;
        solarEntries = man.tiles.filter(t => t.status === "done" && t.payload_url);
        const sCnt = document.getElementById("solarCount");
        if (sCnt) sCnt.textContent = String(solarEntries.length);
        renderGlobe();
      }})
      .catch(() => {{}});

    window._renderGlobe = renderGlobe;
    window._openPinnedFromUrl = async function(pkey, latDeg, lonDeg) {{
      const p = PLANET_CFG[pkey] ? pkey : "moon";
      setGlobePlanet(p, false);
      ensurePlanetTexture(p);
      // Wait up to 3.5s for planet texture to finish loading before cropping
      for (let t = 0; t < 35 && !gImgMap[p]; t++) await new Promise(r => setTimeout(r, 100));
      const ns = latDeg >= 0 ? `${{latDeg.toFixed(1)}}°N` : `${{Math.abs(latDeg).toFixed(1)}}°S`;
      const ew = `${{lonDeg.toFixed(1)}}°E`;
      const shortCoord = `${{ns}}, ${{ew}}`;
      const pinKey = `pin_${{p}}_${{latDeg.toFixed(2)}}_${{lonDeg.toFixed(2)}}`;
      if (!userPins.some(x => x.key === pinKey)) {{
        userPins.push({{ key: pinKey, planet: p, lat: latDeg, lon: lonDeg, shortCoord, label: `📍 ${{shortCoord}}` }});
        const cntEl = document.getElementById("userPinCount");
        if (cntEl) cntEl.textContent = String(userPins.length);
        if (gClearPinsBtn) gClearPinsBtn.style.display = "inline-block";
      }}
      await openPinnedCoordinate(p, latDeg, lonDeg, shortCoord);
    }};
    syncGlobeToSite(0);
    renderGlobe();
  }})();
}}

// --- Live In-Browser ML Lab (ONNX Runtime Web · SolarConditionedUNet 1.03M params) ---
if (ML_LAB_ENABLED) {{
  (function initMlLab() {{
    const M = 96;
    const mlStatus = document.getElementById("mlStatus");
    const mlRunBtn = document.getElementById("mlRunBtn");
    const mlPush3dBtn = document.getElementById("mlPush3dBtn");
    const mlExportAscBtn = document.getElementById("mlExportAscBtn");
    const mlPresetSelect = document.getElementById("mlPresetSelect");
    const mlKSlider = document.getElementById("mlKSlider");
    const mlAzSlider = document.getElementById("mlAzSlider");
    const mlElSlider = document.getElementById("mlElSlider");
    const mlScaleSlider = document.getElementById("mlScaleSlider");
    const mlCustomScaleWrap = document.getElementById("mlCustomScaleWrap");
    const mlUpload = document.getElementById("mlPhotoUpload");
    const mlClearUploadBtn = document.getElementById("mlClearUploadBtn");
    const mlSection = document.getElementById("mlLabSection");
    const canIn = document.getElementById("mlCanInput");
    const canH = document.getElementById("mlCanHeight");
    const canA = document.getElementById("mlCanAlbedo");
    const canS = document.getElementById("mlCanSigma");

    const PLANET_BOND_ALB = {{
      moon: 0.12, mercury: 0.088, mars: 0.25, phobos: 0.071,
      ceres: 0.034, vesta: 0.20, pluto: 0.58, charon: 0.35,
      europa: 0.67, ganymede: 0.43, callisto: 0.22, io: 0.63,
      enceladus: 0.81, mimas: 0.60, iapetus: 0.30, rhea: 0.65, dione: 0.63, tethys: 0.67,
    }};

    let ortSession = null;
    let customPhotoArr = null;
    let customPhotoName = "";
    let lastMlResult = null;

    function resampleBilinear(src, sH, sW, dH, dW) {{
      const out = new Float32Array(dH * dW);
      for (let r = 0; r < dH; r++) {{
        const fy = (r / (dH - 1)) * (sH - 1);
        const y0 = Math.floor(fy), y1 = Math.min(sH - 1, y0 + 1), wy = fy - y0;
        for (let c = 0; c < dW; c++) {{
          const fx = (c / (dW - 1)) * (sW - 1);
          const x0 = Math.floor(fx), x1 = Math.min(sW - 1, x0 + 1), wx = fx - x0;
          const v00 = src[y0 * sW + x0], v01 = src[y0 * sW + x1];
          const v10 = src[y1 * sW + x0], v11 = src[y1 * sW + x1];
          out[r * dW + c] = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
        }}
      }}
      return out;
    }}

    function sunVecFromAzEl(azDeg, elDeg) {{
      const az = azDeg * Math.PI / 180.0, el = elDeg * Math.PI / 180.0;
      return [Math.cos(el) * Math.sin(az), Math.cos(el) * Math.cos(az), Math.sin(el)];
    }}

    // Matches lunarsfs.physics.normals.height_to_normals + lunar_lambert_reflectance exactly
    function computeNormalsAndSlope(h, N, scale) {{
      const nx = new Float32Array(N * N), ny = new Float32Array(N * N), nz = new Float32Array(N * N);
      const slope = new Float32Array(N * N);
      for (let r = 0; r < N; r++) {{
        const r0 = Math.max(0, r - 1), r1 = Math.min(N - 1, r + 1);
        const dyDist = (r1 - r0) * scale;
        for (let c = 0; c < N; c++) {{
          const c0 = Math.max(0, c - 1), c1 = Math.min(N - 1, c + 1);
          const dxDist = (c1 - c0) * scale;
          const dzdx = (h[r * N + c1] - h[r * N + c0]) / dxDist;
          // North is -row (row 0 = North), so dz/dNorth = -(h[r1] - h[r0]) / dyDist
          const dzdn = -(h[r1 * N + c] - h[r0 * N + c]) / dyDist;
          const idx = r * N + c;
          const inv = 1.0 / Math.sqrt(dzdx * dzdx + dzdn * dzdn + 1.0);
          nx[idx] = -dzdx * inv;
          ny[idx] = -dzdn * inv;
          nz[idx] = inv;
          slope[idx] = Math.min(1.5, Math.sqrt(dzdx * dzdx + dzdn * dzdn + 1e-8));
        }}
      }}
      return {{ nx, ny, nz, slope }};
    }}

    function renderLunarLambertJS(nrm, alb, sv, N) {{
      const out = new Float32Array(N * N);
      const cosPh = Math.max(-1, Math.min(1, sv[2]));
      const phDeg = Math.acos(cosPh) * 180.0 / Math.PI;
      const L = Math.max(0, Math.min(1, 1.0 - 0.019 * phDeg + 2.42e-4 * phDeg * phDeg - 1.46e-6 * phDeg * phDeg * phDeg));
      for (let i = 0; i < N * N; i++) {{
        const mu0 = nrm.nx[i] * sv[0] + nrm.ny[i] * sv[1] + nrm.nz[i] * sv[2];
        if (mu0 <= 0) {{ out[i] = 0.002; continue; }}
        const mu = Math.max(1e-4, nrm.nz[i]);
        const ls = (2.0 * mu0) / (mu0 + mu + 1e-6);
        const brdf = (1.0 - L) * mu0 + L * ls;
        out[i] = Math.max(0.002, alb[i] * brdf);
      }}
      return out;
    }}

    function medianOf(arr) {{
      const tmp = Float32Array.from(arr);
      tmp.sort();
      return tmp[Math.floor(tmp.length / 2)];
    }}

    function drawHeatmap(canvasEl, arr, vmin, vmax, palette) {{
      const ctx = canvasEl.getContext("2d");
      const im = ctx.createImageData(M, M);
      const span = Math.max(vmax - vmin, 1e-6);
      for (let i = 0; i < M * M; i++) {{
        const t = Math.max(0, Math.min(1, (arr[i] - vmin) / span));
        let r, g, b;
        if (palette === "gray") {{
          r = g = b = Math.round(t * 255);
        }} else if (palette === "diverging") {{
          // Cool blue (negative crater) -> dark slate (0) -> warm gold/white (positive peak)
          if (t < 0.5) {{
            const k = t * 2.0;
            r = Math.round(20 + 25 * k); g = Math.round(90 + 30 * k); b = Math.round(235 - 95 * k);
          }} else {{
            const k = (t - 0.5) * 2.0;
            r = Math.round(45 + 210 * k); g = Math.round(120 + 110 * k); b = Math.round(140 - 60 * k);
          }}
        }} else {{
          // Turbo-like uncertainty map: deep blue -> cyan -> amber -> red
          if (t < 0.35) {{
            const k = t / 0.35;
            r = Math.round(18 + 20 * k); g = Math.round(40 + 165 * k); b = Math.round(130 + 100 * k);
          }} else if (t < 0.7) {{
            const k = (t - 0.35) / 0.35;
            r = Math.round(38 + 212 * k); g = Math.round(205 - 35 * k); b = Math.round(230 - 185 * k);
          }} else {{
            const k = (t - 0.7) / 0.3;
            r = Math.round(250 - 10 * k); g = Math.round(170 - 125 * k); b = Math.round(45 + 20 * k);
          }}
        }}
        im.data[4 * i] = r; im.data[4 * i + 1] = g; im.data[4 * i + 2] = b; im.data[4 * i + 3] = 255;
      }}
      ctx.putImageData(im, 0, 0);
    }}

    function drawSunArrows(canvasEl, sunAzList) {{
      const ctx = canvasEl.getContext("2d");
      const cx = M - 16, cy = 16, rad = 11;
      ctx.save();
      ctx.fillStyle = "rgba(7,11,20,0.78)";
      ctx.beginPath(); ctx.arc(cx, cy, rad + 2, 0, Math.PI * 2); ctx.fill();
      sunAzList.forEach((az, i) => {{
        const a = az * Math.PI / 180.0;
        const dx = Math.sin(a) * rad, dy = -Math.cos(a) * rad;
        ctx.strokeStyle = i === 0 ? "#facc15" : "rgba(56,189,248,0.85)";
        ctx.lineWidth = i === 0 ? 2.0 : 1.3;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + dx, cy + dy); ctx.stroke();
      }});
      ctx.restore();
    }}

    async function ensureSession() {{
      if (ortSession) return ortSession;
      if (typeof ort === "undefined") throw new Error("ONNX Runtime Web failed to load.");
      ort.env.wasm.wasmPaths = new URL(ORT_WASM_PREFIX, window.location.href).href;
      ort.env.wasm.numThreads = 1;
      mlStatus.textContent = "Loading solar_unet_v1.onnx (3.96 MB) into browser WASM...";
      const modelUrl = new URL(ONNX_MODEL_URL, window.location.href).href;
      ortSession = await ort.InferenceSession.create(modelUrl, {{ executionProviders: ["wasm"] }});
      return ortSession;
    }}

    async function runMlInBrowser() {{
      mlRunBtn.disabled = true;
      try {{
        const sess = await ensureSession();
        const s = DECODED[activeIdx];
        const body = customPhotoArr ? "moon" : (s.body || "moon");
        const bondAlb = PLANET_BOND_ALB[body] || 0.14;
        const K = customPhotoArr ? 1 : parseInt(mlKSlider.value, 10);
        const baseAz = parseFloat(mlAzSlider.value);
        const baseEl = parseFloat(mlElSlider.value);
        const scale = customPhotoArr ? parseFloat(mlScaleSlider ? mlScaleSlider.value : "2.0") : (s.pixelScale * (s.W / M));

        // Build K diverse solar azimuths (e.g., 255°, 75°, 165°, 345° for K=4)
        const azOffsets = [0, 180, 90, 270];
        const sunAzList = [];
        const sunVecs = [];
        for (let k = 0; k < K; k++) {{
          const azk = (baseAz + azOffsets[k]) % 360;
          const elk = Math.max(10, Math.min(50, baseEl + (k % 2 === 0 ? 0 : 6)));
          sunAzList.push(azk);
          sunVecs.push(sunVecFromAzEl(azk, elk));
        }}

        let hPrior, hRef = null, imagesK = [];
        let transferRatio = 1.0;
        if (customPhotoArr) {{
          hPrior = new Float32Array(M * M); // Flat prior for user-uploaded photo
          imagesK = [customPhotoArr];
        }} else {{
          hRef = resampleBilinear(s.hArr, s.H, s.W, M, M);
          hPrior = resampleBilinear(s.pArr, s.H, s.W, M, M);
          const aRef = resampleBilinear(s.aArr, s.H, s.W, M, M);
          const medA = Math.max(0.03, medianOf(aRef));
          transferRatio = 0.14 / medA; // Domain-adapt any of 18 worlds into lunar-trained U-Net reflectance
          const aScaled = new Float32Array(M * M);
          for (let i = 0; i < M * M; i++) aScaled[i] = Math.max(0.02, Math.min(0.45, aRef[i] * transferRatio));
          const nrmRef = computeNormalsAndSlope(hRef, M, scale);
          for (let k = 0; k < K; k++) {{
            imagesK.push(renderLunarLambertJS(nrmRef, aScaled, sunVecs[k], M));
          }}
        }}

        // Build exact 7-channel input tensor (K, 7, M, M)
        const nrmP = computeNormalsAndSlope(hPrior, M, scale);
        const flatAlb = new Float32Array(M * M).fill(0.14);
        const xData = new Float32Array(K * 7 * M * M);
        const plane = M * M;

        for (let k = 0; k < K; k++) {{
          const imgK = imagesK[k];
          const rPriorK = renderLunarLambertJS(nrmP, flatAlb, sunVecs[k], M);
          const medI = Math.max(1e-4, medianOf(imgK));
          const medR = Math.max(1e-4, medianOf(rPriorK));
          const base = k * 7 * plane;
          const sv = sunVecs[k];
          for (let i = 0; i < plane; i++) {{
            const iRel = Math.max(-1.5, Math.min(2.5, imgK[i] / medI - 1.0));
            const rRel = Math.max(-1.5, Math.min(2.5, rPriorK[i] / medR - 1.0));
            const resid = Math.max(-2.5, Math.min(2.5, iRel - rRel));
            xData[base + 0 * plane + i] = iRel;
            xData[base + 1 * plane + i] = rRel;
            xData[base + 2 * plane + i] = resid;
            xData[base + 3 * plane + i] = sv[0];
            xData[base + 4 * plane + i] = sv[1];
            xData[base + 5 * plane + i] = sv[2];
            xData[base + 6 * plane + i] = nrmP.slope[i];
          }}
        }}

        mlStatus.textContent = `Running SolarConditionedUNet (K=${{K}}, 96×96) inside browser WASM...`;
        await new Promise(r => setTimeout(r, 15));
        const t0 = performance.now();
        const tensor = new ort.Tensor("float32", xData, [K, 7, M, M]);
        const outputs = await sess.run({{ x_in: tensor }});
        const elapsedMs = performance.now() - t0;
        const pred = outputs.pred_dz_da_sigma.data; // (1, 3, M, M)

        const dzM = new Float32Array(plane);
        const hPred = new Float32Array(plane);
        const aPred = new Float32Array(plane);
        const sPred = new Float32Array(plane);
        let dzSq = 0, sigSum = 0, dzMin = 1e9, dzMax = -1e9, sigMin = 1e9, sigMax = -1e9;
        const invTransfer = 1.0 / Math.max(transferRatio, 0.05);
        for (let i = 0; i < plane; i++) {{
          const dz = pred[0 * plane + i] * scale;
          const da = pred[1 * plane + i];
          const sg = pred[2 * plane + i] * scale;
          dzM[i] = dz;
          hPred[i] = hPrior[i] + dz;
          aPred[i] = Math.max(0.02, Math.min(0.95, (0.14 + da) * invTransfer));
          sPred[i] = sg;
          dzSq += dz * dz; sigSum += sg;
          if (dz < dzMin) dzMin = dz; if (dz > dzMax) dzMax = dz;
          if (sg < sigMin) sigMin = sg; if (sg > sigMax) sigMax = sg;
        }}
        const dzRms = Math.sqrt(dzSq / plane);
        const sigMean = sigSum / plane;

        // Paint 4 diagnostic canvases
        const in0 = imagesK[0];
        let inMin = 1e9, inMax = -1e9, aMinP = 1e9, aMaxP = -1e9;
        for (let i = 0; i < plane; i++) {{
          if (in0[i] < inMin) inMin = in0[i]; if (in0[i] > inMax) inMax = in0[i];
          if (aPred[i] < aMinP) aMinP = aPred[i]; if (aPred[i] > aMaxP) aMaxP = aPred[i];
        }}
        drawHeatmap(canIn, in0, inMin, inMax, "gray");
        drawSunArrows(canIn, sunAzList);
        const dzAbs = Math.max(Math.abs(dzMin), Math.abs(dzMax), 0.1);
        drawHeatmap(canH, dzM, -dzAbs, dzAbs, "diverging");
        drawHeatmap(canA, aPred, Math.max(0.01, aMinP), Math.max(aMaxP, aMinP + 0.04), "gray");
        drawHeatmap(canS, sPred, sigMin, Math.max(sigMax, sigMin + 0.05), "turbo");

        const worldTag = customPhotoArr ? `Photo (${{scale.toFixed(1)}} m/px)` : `${{body.toUpperCase()}} · K=${{K}}`;
        document.getElementById("mlInTag").textContent = customPhotoArr ? `Upload (${{customPhotoName.slice(0,14)}})` : `${{worldTag}} · ${{s.title.split(" · ")[0]}}`;
        document.getElementById("mlDhTag").textContent = `${{dzMin.toFixed(1)}}..+${{dzMax.toFixed(1)}} m`;
        document.getElementById("mlAlbTag").textContent = `mean ${{(aPred.reduce((p,v)=>p+v,0)/plane).toFixed(2)}} (${{body}})`;
        document.getElementById("mlSigTag").textContent = `mean ${{sigMean.toFixed(2)}} m`;
        document.getElementById("mlKpiMs").textContent = `${{elapsedMs.toFixed(0)}} ms (in-browser WASM)`;
        document.getElementById("mlKpiRms").textContent = `${{dzRms.toFixed(2)}} m`;
        document.getElementById("mlKpiSig").textContent = `${{sigMean.toFixed(2)}} m`;

        if (hRef) {{
          let errPrior = 0, errPred = 0;
          for (let i = 0; i < plane; i++) {{
            const dp = hPrior[i] - hRef[i], dm = hPred[i] - hRef[i];
            errPrior += dp * dp; errPred += dm * dm;
          }}
          const rmseP = Math.sqrt(errPrior / plane), rmseM = Math.sqrt(errPred / plane);
          const pct = ((rmseP - rmseM) / Math.max(rmseP, 1e-6)) * 100.0;
          document.getElementById("mlKpiAcc").textContent = `RMSE ${{rmseP.toFixed(2)}} m → ${{rmseM.toFixed(2)}} m (${{pct >= 0 ? "-" : "+"}}${{Math.abs(pct).toFixed(1)}}%)`;
        }} else {{
          document.getElementById("mlKpiAcc").textContent = `Custom photo (${{scale.toFixed(1)}} m/px · zero-shot 3D!)`;
        }}

        lastMlResult = {{
          hPred, hPrior, aPred, sPred, scale, K, body,
          az: baseAz, el: baseEl,
          sourceTitle: customPhotoArr ? `Uploaded Photo (${{customPhotoName}})` : s.title,
          latDeg: customPhotoArr ? 0.0 : s.latDeg,
          lonDeg: customPhotoArr ? 0.0 : s.lonDeg,
          tRef: customPhotoArr ? null : resampleBilinear(s.tArr, s.H, s.W, M, M),
          dRef: customPhotoArr ? null : resampleBilinear(s.dArr, s.H, s.W, M, M),
          elapsedMs, dzRms, sigMean,
        }};
        mlPush3dBtn.disabled = false;
        if (mlExportAscBtn) mlExportAscBtn.disabled = false;
        mlStatus.textContent = `✓ Live ONNX inference on ${{body.toUpperCase()}} finished in ${{elapsedMs.toFixed(0)}} ms (K=${{K}}, zero server!)`;
      }} catch (err) {{
        mlStatus.textContent = `Error: ${{err}}`;
      }} finally {{
        mlRunBtn.disabled = false;
      }}
    }}

    mlKSlider.addEventListener("input", () => {{ document.getElementById("mlKVal").textContent = mlKSlider.value; }});
    mlAzSlider.addEventListener("input", () => {{ document.getElementById("mlAzVal").textContent = `${{mlAzSlider.value}}°`; }});
    mlElSlider.addEventListener("input", () => {{ document.getElementById("mlElVal").textContent = `${{mlElSlider.value}}°`; }});
    if (mlScaleSlider) {{
      mlScaleSlider.addEventListener("input", () => {{
        document.getElementById("mlScaleVal").textContent = `${{parseFloat(mlScaleSlider.value).toFixed(1)}} m/px`;
      }});
    }}

    function loadCustomPhotoFile(file) {{
      if (!file) return;
      customPhotoName = file.name;
      const reader = new FileReader();
      reader.onload = () => {{
        const im = new Image();
        im.onload = () => {{
          const tmp = document.createElement("canvas"); tmp.width = M; tmp.height = M;
          const ctx = tmp.getContext("2d");
          ctx.drawImage(im, 0, 0, M, M);
          const px = ctx.getImageData(0, 0, M, M).data;
          const arr = new Float32Array(M * M);
          for (let i = 0; i < M * M; i++) {{
            const lum = (0.299 * px[4*i] + 0.587 * px[4*i+1] + 0.114 * px[4*i+2]) / 255.0;
            arr[i] = 0.05 + 0.18 * lum;
          }}
          customPhotoArr = arr;
          mlClearUploadBtn.style.display = "inline-block";
          if (mlCustomScaleWrap) mlCustomScaleWrap.style.display = "inline-flex";
          mlStatus.textContent = `Loaded custom photo "${{file.name}}" — running SolarConditionedUNet in browser...`;
          runMlInBrowser();
        }};
        im.src = reader.result;
      }};
      reader.readAsDataURL(file);
    }}

    mlUpload.addEventListener("change", (ev) => loadCustomPhotoFile(ev.target.files && ev.target.files[0]));
    if (mlSection) {{
      mlSection.addEventListener("dragover", (e) => {{
        e.preventDefault();
        mlSection.style.boxShadow = "0 0 0 2px #c084fc inset";
      }});
      mlSection.addEventListener("dragleave", () => {{ mlSection.style.boxShadow = ""; }});
      mlSection.addEventListener("drop", (e) => {{
        e.preventDefault();
        mlSection.style.boxShadow = "";
        const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (f && f.type.startsWith("image/")) loadCustomPhotoFile(f);
      }});
    }}

    if (mlPresetSelect) {{
      mlPresetSelect.addEventListener("change", async () => {{
        const val = mlPresetSelect.value;
        customPhotoArr = null; customPhotoName = "";
        mlClearUploadBtn.style.display = "none";
        if (mlCustomScaleWrap) mlCustomScaleWrap.style.display = "none";
        if (val === "active") {{ runMlInBrowser(); return; }}
        // Match embedded site first, else fetch live from 18-World Solar Sweep bundle
        let idx = DECODED.findIndex(x => x.key === val || (val === "apollo11" && x.key === "apollo11") || (val === "shackleton" && x.key === "shackleton_psr"));
        if (idx >= 0) {{
          document.querySelectorAll(".site-pill").forEach((el, k) => el.classList.toggle("active", k === idx));
          loadSite(idx);
          runMlInBrowser();
          return;
        }}
        try {{
          mlStatus.textContent = `Fetching ${{val}} from 18-World Solar Atlas...`;
          const resp = await fetch(`atlas/solar/${{val}}.json`);
          if (!resp.ok) throw new Error(`HTTP ${{resp.status}}`);
          const dec = decodeSiteObj(await resp.json());
          DECODED.push(dec);
          idx = DECODED.length - 1;
          loadSite(idx);
          runMlInBrowser();
        }} catch (e) {{
          mlStatus.textContent = `Preset load note: ${{e}} (running on active site instead)`;
          runMlInBrowser();
        }}
      }});
    }}

    mlClearUploadBtn.addEventListener("click", () => {{
      customPhotoArr = null; customPhotoName = "";
      mlClearUploadBtn.style.display = "none";
      if (mlCustomScaleWrap) mlCustomScaleWrap.style.display = "none";
      mlStatus.textContent = "Switched back to Active Site multi-angle input.";
    }});

    if (mlExportAscBtn) {{
      mlExportAscBtn.addEventListener("click", () => {{
        if (!lastMlResult) return;
        const r = lastMlResult;
        const lines = [
          `ncols         ${{M}}`,
          `nrows         ${{M}}`,
          `xllcorner     0.0`,
          `yllcorner     0.0`,
          `cellsize      ${{r.scale.toFixed(4)}}`,
          `NODATA_value  -9999`,
        ];
        for (let row = 0; row < M; row++) {{
          const vals = [];
          for (let col = 0; col < M; col++) vals.push(r.hPred[row * M + col].toFixed(3));
          lines.push(vals.join(" "));
        }}
        const slug = (r.body || "moon") + "_" + (r.sourceTitle || "ml").toLowerCase().replace(/[^a-z0-9]+/g, "_").slice(0, 28);
        triggerTextDownload(`lunarsfs_ml_${{slug}}.asc`, lines.join("\\n") + "\\n", "text/plain");
        mlStatus.textContent = `✓ Exported ${{M}}×${{M}} ML DEM (.asc, ${{r.scale.toFixed(1)}} m/px) for QGIS / Blender!`;
      }});
    }}

    mlRunBtn.addEventListener("click", runMlInBrowser);

    mlPush3dBtn.addEventListener("click", () => {{
      if (!lastMlResult) return;
      const r = lastMlResult;
      const plane = M * M;
      let hMin = 1e9, hMax = -1e9, hSum = 0, aMin = 1e9, aMax = -1e9, uMin = 1e9, uMax = -1e9;
      const nrm = computeNormalsAndSlope(r.hPred, M, r.scale);
      const hzArr = new Float32Array(plane);
      for (let i = 0; i < plane; i++) {{
        const h = r.hPred[i], a = r.aPred[i], u = r.sPred[i];
        hSum += h;
        if (h < hMin) hMin = h; if (h > hMax) hMax = h;
        if (a < aMin) aMin = a; if (a > aMax) aMax = a;
        if (u < uMin) uMin = u; if (u > uMax) uMax = u;
        hzArr[i] = Math.atan(nrm.slope[i]) * 180.0 / Math.PI;
      }}
      const tArr = r.tRef ? Float32Array.from(r.tRef) : new Float32Array(plane).fill(350.0);
      const dArr = r.dRef ? Float32Array.from(r.dRef) : new Float32Array(plane).fill(1.0);
      let tMin = 1e9, tMax = -1e9;
      for (let i = 0; i < plane; i++) {{ if (tArr[i] < tMin) tMin = tArr[i]; if (tArr[i] > tMax) tMax = tArr[i]; }}
      const mlSite = {{
        key: "live_browser_ml",
        title: `🧠 Live Browser ML · ${{r.sourceTitle.split(" · ")[0]}} (K=${{r.K}})`,
        badge: `In-Browser ONNX (${{(r.body || "moon").toUpperCase()}}) · ${{r.elapsedMs.toFixed(0)}} ms`,
        body: r.body || "moon",
        category: "global_mv",
        description: `Predicted 100% live inside your browser in ${{r.elapsedMs.toFixed(0)}} ms by SolarConditionedUNet (1.03M params, K=${{r.K}} Sun views, domain-adapted for ${{(r.body || "moon").toUpperCase()}}, zero server!). Drag Split Wipe to compare Prior vs Live Browser ML!`,
        metricsLine: `In-Browser ONNX WASM · ${{r.elapsedMs.toFixed(0)}} ms · K=${{r.K}} views · Sub-Prior RMS ${{r.dzRms.toFixed(2)}} m · Mean σ_z ${{r.sigMean.toFixed(2)}} m`,
        priorLabel: "Coarse Elevation Prior",
        isPsr: false,
        latDeg: r.latDeg,
        lonDeg: r.lonDeg,
        defaultAz: r.az,
        defaultEl: r.el,
        defaultExag: 2.0,
        landmarks: [],
        roverMission: {{ start: [r.scale * 16, r.scale * 76], goal: [r.scale * 78, r.scale * 20], max_slope_deg: 15.0 }},
        H: M, W: M, pixelScale: r.scale,
        h: {{ min: hMin, max: hMax }}, a: {{ min: aMin, max: aMax }},
        u: {{ min: uMin, max: uMax }}, hz: {{ min: 0, max: 45 }},
        p: {{ min: hMin, max: hMax }}, t: {{ min: tMin, max: Math.max(tMax, tMin + 1) }}, d: {{ min: 0, max: 1 }},
        hArr: r.hPred, hMean: hSum / plane,
        aArr: r.aPred, uArr: r.sPred, hzArr, pArr: r.hPrior, tArr, dArr,
        solarArr: null, solarElDeg: -1,
      }};
      let idx = DECODED.findIndex(x => x.key === "live_browser_ml");
      if (idx >= 0) DECODED[idx] = mlSite;
      else {{ DECODED.push(mlSite); idx = DECODED.length - 1; }}
      loadSite(idx);
      if (!splitEnabled) {{ splitEnabled = true; updateSplitVisuals(); render(); }}
      if (typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
      window.scrollTo({{ top: 0, behavior: "smooth" }});
    }});

    // Shared in-browser Multi-World Foundation v2 Neural SFS slab builder for Globe "Stick a Pin"
    const PLANET_TEMP_K = {{
      moon: 365, mercury: 610, mars: 265, phobos: 250, ceres: 215, vesta: 235,
      pluto: 48, charon: 52, europa: 112, ganymede: 128, callisto: 138, io: 145,
      enceladus: 76, mimas: 82, iapetus: 108, rhea: 88, dione: 85, tethys: 84,
    }};
    // Smooth separable 1D Gaussian blur on an N×N Float32Array (eliminates JPEG block grain!)
    function smoothGrid(src, N, passes) {{
      let cur = Float32Array.from(src);
      let tmp = new Float32Array(N * N);
      for (let p = 0; p < passes; p++) {{
        // Horizontal [1, 2, 1] / 4
        for (let r = 0; r < N; r++) {{
          const row = r * N;
          for (let c = 0; c < N; c++) {{
            const c0 = Math.max(0, c - 1), c1 = Math.min(N - 1, c + 1);
            tmp[row + c] = 0.25 * cur[row + c0] + 0.5 * cur[row + c] + 0.25 * cur[row + c1];
          }}
        }}
        // Vertical [1, 2, 1] / 4
        for (let r = 0; r < N; r++) {{
          const r0 = Math.max(0, r - 1) * N, r1 = r * N, r2 = Math.min(N - 1, r + 1) * N;
          for (let c = 0; c < N; c++) {{
            cur[r1 + c] = 0.25 * tmp[r0 + c] + 0.5 * tmp[r1 + c] + 0.25 * tmp[r2 + c];
          }}
        }}
      }}
      return cur;
    }}

    // Fast 4-level Multi-Grid 2D Poisson SFS Integrator (∇²h = ∂p/∂x + ∂q/∂y, Neumann BCs, <4 ms!)
    // Recovers smooth, streak-free macro crater & ridge topography before Neural SFS residual refinement.
    function integrateShadingMacroHeight(img, N, scale, sv) {{
      const clean = smoothGrid(img, N, 2);
      let mean = 0, sq = 0;
      for (let i = 0; i < N * N; i++) mean += clean[i];
      mean /= (N * N);
      for (let i = 0; i < N * N; i++) {{ const d = clean[i] - mean; sq += d * d; }}
      const std = Math.max(1e-4, Math.sqrt(sq / (N * N)));

      const hNorm = Math.hypot(sv[0], sv[1]) || 1.0;
      const sx = sv[0] / hNorm;
      const sy = sv[1] / hNorm; // North = -row, so +sy means uphill toward smaller row

      // Build target gradient fields (p = ∂h/∂col, q = ∂h/∂row) in dimensionless pixel units
      const pField = new Float32Array(N * N);
      const qField = new Float32Array(N * N);
      for (let i = 0; i < N * N; i++) {{
        const g = Math.max(-2.6, Math.min(2.6, (clean[i] - mean) / std));
        // Sun-facing slope has ∂h/∂x * sx + (-∂h/∂row) * sy > 0  =>  p = -g*sx, q = +g*sy
        pField[i] = -g * sx;
        qField[i] = g * sy;
      }}

      function solveLevel(pArr, qArr, sz, hInit, iters) {{
        // Divergence f = ∂p/∂c + ∂q/∂r
        const div = new Float32Array(sz * sz);
        for (let r = 0; r < sz; r++) {{
          const rm = Math.max(0, r - 1), rp = Math.min(sz - 1, r + 1);
          for (let c = 0; c < sz; c++) {{
            const cm = Math.max(0, c - 1), cp = Math.min(sz - 1, c + 1);
            const dpdx = 0.5 * (pArr[r * sz + cp] - pArr[r * sz + cm]);
            const dqdy = 0.5 * (qArr[rp * sz + c] - qArr[rm * sz + c]);
            div[r * sz + c] = dpdx + dqdy;
          }}
        }}
        let h = hInit ? Float32Array.from(hInit) : new Float32Array(sz * sz);
        const nxt = new Float32Array(sz * sz);
        for (let it = 0; it < iters; it++) {{
          for (let r = 0; r < sz; r++) {{
            const rm = Math.max(0, r - 1) * sz, r0 = r * sz, rp = Math.min(sz - 1, r + 1) * sz;
            for (let c = 0; c < sz; c++) {{
              const cm = Math.max(0, c - 1), cp = Math.min(sz - 1, c + 1);
              nxt[r0 + c] = 0.25 * (h[r0 + cm] + h[r0 + cp] + h[rm + c] + h[rp + c] - div[r0 + c]);
            }}
          }}
          h.set(nxt);
        }}
        // Remove DC mean
        let m = 0;
        for (let i = 0; i < sz * sz; i++) m += h[i];
        m /= (sz * sz);
        for (let i = 0; i < sz * sz; i++) h[i] -= m;
        return h;
      }}

      // Coarse-to-fine pyramid: 12 -> 24 -> 48 -> 96
      const sizes = [12, 24, 48, N];
      let hCur = null;
      for (let li = 0; li < sizes.length; li++) {{
        const sz = sizes[li];
        const pL = sz === N ? pField : resampleBilinear(pField, N, N, sz, sz);
        const qL = sz === N ? qField : resampleBilinear(qField, N, N, sz, sz);
        // Scale gradients proportionally to grid spacing ratio (N / sz)
        const gScale = N / sz;
        if (gScale !== 1.0) {{
          for (let i = 0; i < sz * sz; i++) {{ pL[i] *= gScale; qL[i] *= gScale; }}
        }}
        const hUp = hCur ? resampleBilinear(hCur, sizes[li - 1], sizes[li - 1], sz, sz) : null;
        hCur = solveLevel(pL, qL, sz, hUp, li < 2 ? 40 : 24);
      }}
      // Normalize macro slopes so 95th-percentile slope is ~15 deg (tan(15°) = 0.268 -> crisp real cast shadows!)
      const slopes = [];
      for (let r = 1; r < N - 1; r++) {{
        for (let c = 1; c < N - 1; c++) {{
          const gx = 0.5 * (hCur[r * N + c + 1] - hCur[r * N + c - 1]);
          const gy = 0.5 * (hCur[(r + 1) * N + c] - hCur[(r - 1) * N + c]);
          slopes.push(Math.hypot(gx, gy));
        }}
      }}
      slopes.sort((a, b) => a - b);
      const p95 = Math.max(1e-4, slopes[Math.floor(slopes.length * 0.95)] || 0.1);
      const targetSlope = 0.16; // ~9.1 deg regional slope (realistic relief + crisp grazing shadows!)
      const factor = (targetSlope / p95) * scale;
      for (let i = 0; i < N * N; i++) hCur[i] *= factor;
      return hCur;
    }}

    window._buildNeuralSlabFromGrayscale = async function(opts) {{
      const sess = await ensureSession();
      const body = opts.planet || "moon";
      const scale = Math.max(1.0, opts.scaleM || 2000.0);
      const bondAlb = PLANET_BOND_ALB[body] || 0.14;
      const plane = M * M;
      const sunAz = opts.sunAz || 255.0;
      const sunEl = 8.5; // Low grazing solar elevation so crater rims cast crisp shadows!
      const sv = sunVecFromAzEl(sunAz, sunEl);

      // Denoise & normalize real NASA global orbital crop to median 0.14 reflectance
      const rawClean = smoothGrid(opts.imgGray96, M, 1);
      const imgNorm = new Float32Array(plane);
      const medRaw = Math.max(0.02, medianOf(rawClean));
      for (let i = 0; i < plane; i++) {{
        imgNorm[i] = Math.max(0.02, Math.min(0.42, rawClean[i] * (0.14 / medRaw)));
      }}

      // Stage 1: Multi-Grid 2D Poisson SFS macro crater/basin relief (<4 ms, streak-free)
      const hMacro = integrateShadingMacroHeight(imgNorm, M, scale, sv);
      const hFlat = new Float32Array(plane);

      // Stage 2: Multi-World Foundation v2 Neural SFS refinement (residuals + albedo + uncertainty)
      const nrmP = computeNormalsAndSlope(hMacro, M, scale);
      const flatAlb = new Float32Array(plane).fill(0.14);
      const rPrior = renderLunarLambertJS(nrmP, flatAlb, sv, M);
      const medI = Math.max(1e-4, medianOf(imgNorm));
      const medR = Math.max(1e-4, medianOf(rPrior));
      const xData = new Float32Array(7 * plane);
      for (let i = 0; i < plane; i++) {{
        const iRel = Math.max(-1.5, Math.min(2.5, imgNorm[i] / medI - 1.0));
        const rRel = Math.max(-1.5, Math.min(2.5, rPrior[i] / medR - 1.0));
        xData[0 * plane + i] = iRel;
        xData[1 * plane + i] = rRel;
        xData[2 * plane + i] = Math.max(-2.5, Math.min(2.5, iRel - rRel));
        xData[3 * plane + i] = sv[0];
        xData[4 * plane + i] = sv[1];
        xData[5 * plane + i] = sv[2];
        xData[6 * plane + i] = nrmP.slope[i];
      }}

      await new Promise(r => setTimeout(r, 10));
      const t0 = performance.now();
      const tensor = new ort.Tensor("float32", xData, [1, 7, M, M]);
      const outputs = await sess.run({{ x_in: tensor }});
      const elapsedMs = performance.now() - t0;
      const pred = outputs.pred_dz_da_sigma.data;

      const hRaw = new Float32Array(plane);
      const aRaw = new Float32Array(plane);
      const sPred = new Float32Array(plane);
      const invRatio = bondAlb / 0.14;
      for (let i = 0; i < plane; i++) {{
        const dz = pred[0 * plane + i] * scale;
        const da = pred[1 * plane + i];
        const sg = pred[2 * plane + i] * scale;
        hRaw[i] = hMacro[i] + dz;
        aRaw[i] = Math.max(0.02, Math.min(0.95, (0.14 + 0.55 * da) * invRatio));
        sPred[i] = sg;
      }}
      // Gentle post-smoothing kills residual JPEG/ONNX high-frequency grain while keeping crisp crater rims!
      const hPred = smoothGrid(hRaw, M, 1);
      const aPred = smoothGrid(aRaw, M, 1);

      let hMin = 1e9, hMax = -1e9, hSum = 0, aMin = 1e9, aMax = -1e9, uMin = 1e9, uMax = -1e9, dzSq = 0, sigSum = 0;
      for (let i = 0; i < plane; i++) {{
        const h = hPred[i], a = aPred[i], sg = sPred[i];
        hSum += h; dzSq += h * h; sigSum += sg;
        if (h < hMin) hMin = h; if (h > hMax) hMax = h;
        if (a < aMin) aMin = a; if (a > aMax) aMax = a;
        if (sg < uMin) uMin = sg; if (sg > uMax) uMax = sg;
      }}
      const nrm = computeNormalsAndSlope(hPred, M, scale);
      const hzArr = new Float32Array(plane);
      const baseT = (PLANET_TEMP_K[body] || 220) * Math.max(0.55, Math.pow(Math.cos((opts.latDeg || 0) * Math.PI / 180.0), 0.25));
      const tArr = new Float32Array(plane);
      const dArr = new Float32Array(plane).fill(body === "moon" ? 0.5 : 0.85);
      let tMin = 1e9, tMax = -1e9;
      for (let i = 0; i < plane; i++) {{
        hzArr[i] = Math.atan(nrm.slope[i]) * 180.0 / Math.PI;
        const tv = Math.max(35, baseT - 0.35 * hzArr[i] + 8.0 * nrm.ny[i]);
        tArr[i] = tv;
        if (tv < tMin) tMin = tv; if (tv > tMax) tMax = tv;
      }}
      const dzRms = Math.sqrt(dzSq / plane);
      const sigMean = sigSum / plane;
      const scaleStr = scale >= 1000 ? `${{(scale / 1000).toFixed(2)}} km/px` : `${{scale.toFixed(0)}} m/px`;
      const pinSite = {{
        key: opts.key || `pin_${{body}}`,
        title: opts.title || `📍 ${{body.toUpperCase()}} Custom Pin`,
        badge: `Live In-Browser Poisson + Neural SFS · ${{elapsedMs.toFixed(0)}} ms`,
        body,
        category: "user_pin",
        description: `Live 3D slab reconstructed in ${{elapsedMs.toFixed(0)}} ms right inside your browser (Multi-Grid Poisson SFS + Multi-World Foundation v2 ONNX WASM) from real NASA/USGS ${{body.toUpperCase()}} orbital imagery (${{scaleStr}}, zero server!). Try Orbit Sun or lower Sun Elevation for dynamic cast shadows.`,
        metricsLine: `Pinned SFS+ML · ${{elapsedMs.toFixed(0)}} ms · Scale ${{scaleStr}} · Relief Span ${{(hMax - hMin).toFixed(0)}} m · σ_z ${{sigMean.toFixed(0)}} m`,
        priorLabel: "Flat Regional Prior",
        isPsr: false,
        latDeg: opts.latDeg,
        lonDeg: opts.lonDeg,
        defaultAz: sunAz,
        defaultEl: sunEl,
        defaultExag: 2.2,
        landmarks: [],
        roverMission: {{ start: [scale * 16, scale * 76], goal: [scale * 78, scale * 20], max_slope_deg: 18.0 }},
        H: M, W: M, pixelScale: scale,
        h: {{ min: hMin, max: Math.max(hMax, hMin + 1) }},
        a: {{ min: aMin, max: Math.max(aMax, aMin + 0.02) }},
        u: {{ min: uMin, max: Math.max(uMax, uMin + 1) }},
        hz: {{ min: 0, max: 45 }},
        p: {{ min: hMin, max: Math.max(hMax, hMin + 1) }},
        t: {{ min: tMin, max: Math.max(tMax, tMin + 1) }},
        d: {{ min: 0, max: 1 }},
        hArr: hPred, hMean: hSum / plane,
        aArr: aPred, uArr: sPred, hzArr, pArr: hFlat, tArr, dArr,
        solarArr: null, solarElDeg: -1,
      }};
      let idx = DECODED.findIndex(x => x.key === pinSite.key);
      if (idx >= 0) DECODED[idx] = pinSite;
      else {{
        DECODED.push(pinSite);
        idx = DECODED.length - 1;
        const pillsEl = document.getElementById("sitePills");
        if (pillsEl) {{
          const b = document.createElement("button");
          b.className = "site-pill";
          b.dataset.idx = String(idx);
          b.textContent = pinSite.title;
          b.addEventListener("click", () => {{
            document.querySelectorAll(".site-pill").forEach(el => el.classList.remove("active"));
            b.classList.add("active");
            loadSite(idx);
          }});
          pillsEl.appendChild(b);
        }}
      }}
      loadSite(idx);
      if (!splitEnabled) {{ splitEnabled = true; updateSplitVisuals(); render(); }}
      if (typeof window.setMainWorkspace === "function") window.setMainWorkspace("terrain");
      window.scrollTo({{ top: 0, behavior: "smooth" }});
      return pinSite;
    }};
  }})();
}}

// --- Shareable Deep-Link URLs (?site=... or ?planet=...&lat=...&lon=...&az=...&el=...&layer=...&ws=...) ---
(function initShareableUrls() {{
  const shareBtn = document.getElementById("shareViewBtn");
  function getActiveWs() {{
    const activeTab = document.querySelector(".main-tab.active");
    return activeTab ? (activeTab.dataset.ws || "terrain") : "terrain";
  }}
  if (shareBtn) {{
    shareBtn.addEventListener("click", async () => {{
      const s = DECODED[activeIdx] || DECODED[0];
      const u = new URL(window.location.href);
      u.search = "";
      const ws = getActiveWs();
      if (ws !== "terrain") u.searchParams.set("ws", ws);
      if (s && (s.key || "").startsWith("pin_")) {{
        u.searchParams.set("planet", s.body || "moon");
        u.searchParams.set("lat", Number(s.latDeg || 0).toFixed(2));
        u.searchParams.set("lon", Number(s.lonDeg || 0).toFixed(2));
      }} else if (s && s.key) {{
        u.searchParams.set("site", s.key);
      }}
      u.searchParams.set("az", parseFloat(azSlider.value).toFixed(1));
      u.searchParams.set("el", parseFloat(elSlider.value).toFixed(1));
      u.searchParams.set("exag", parseFloat(exagSlider.value).toFixed(1));
      if (mode !== 0) u.searchParams.set("layer", String(mode));
      if (splitEnabled) u.searchParams.set("split", "1");
      try {{ window.history.replaceState(null, "", u.toString()); }} catch (_) {{}}
      try {{
        await navigator.clipboard.writeText(u.toString());
        shareBtn.textContent = "✓ Link Copied!";
      }} catch (_) {{
        shareBtn.textContent = "✓ URL Updated";
      }}
      setTimeout(() => {{ shareBtn.textContent = "🔗 Share"; }}, 2200);
    }});
  }}

  async function applyInitialUrlParams() {{
    const params = new URLSearchParams(window.location.search);
    if (!params.toString()) return;
    const ws = params.get("ws");
    const planet = params.get("planet");
    const lat = params.get("lat");
    const lon = params.get("lon");
    const siteKey = params.get("site");

    if (planet && lat !== null && lon !== null && typeof window._openPinnedFromUrl === "function") {{
      const latNum = parseFloat(lat), lonNum = parseFloat(lon);
      if (Number.isFinite(latNum) && Number.isFinite(lonNum)) {{
        await window._openPinnedFromUrl(planet.toLowerCase(), latNum, lonNum);
      }}
    }} else if (siteKey) {{
      const idx = DECODED.findIndex(x => x.key === siteKey);
      if (idx >= 0) loadSite(idx);
    }}
    if (params.has("az")) azSlider.value = params.get("az");
    if (params.has("el")) elSlider.value = params.get("el");
    if (params.has("exag")) exagSlider.value = params.get("exag");
    if (params.has("layer")) {{
      const lv = parseInt(params.get("layer"), 10);
      if (!Number.isNaN(lv) && lv >= 0 && lv <= 7) {{
        mode = lv;
        document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", parseInt(b.dataset.mode, 10) === lv));
        updateLayerLegend();
      }}
    }}
    if (params.has("split")) {{
      splitEnabled = params.get("split") === "1";
      updateSplitVisuals();
    }}
    if (ws && ["terrain", "globe", "ml"].includes(ws) && typeof window.setMainWorkspace === "function") {{
      window.setMainWorkspace(ws);
    }}
    render();
  }}
  applyInitialUrlParams();
}})();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
