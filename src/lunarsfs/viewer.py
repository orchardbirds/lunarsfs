"""Standalone interactive HTML/WebGL2 real-time Lunar Sun-Relighting & Hazard Viewer.

Generates a single zero-dependency .html file that runs a GPU Lunar-Lambert +
ray-marched cast-shadow fragment shader in any browser. Users can drag Sun
azimuth/elevation sliders in real time, animate a full lunar day, toggle
Elevation / Albedo / Uncertainty / Artemis Landing Hazard overlays, and hover
any pixel for exact meter-scale telemetry.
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
    title: str = "LunarSFS Interactive Sun-Relighting Viewer",
    subtitle: str = "Real-time GPU McEwen Lunar-Lambert BRDF + Ray-Marched Cast Shadows",
) -> Path:
    """Write a standalone interactive WebGL2 relighting viewer HTML file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_np = height.detach().cpu().numpy().astype(np.float32) if isinstance(height, torch.Tensor) else np.asarray(height, dtype=np.float32)
    a_np = albedo.detach().cpu().numpy().astype(np.float32) if isinstance(albedo, torch.Tensor) else np.asarray(albedo, dtype=np.float32)
    H, W = h_np.shape

    if uncertainty is not None:
        u_np = uncertainty.detach().cpu().numpy().astype(np.float32) if isinstance(uncertainty, torch.Tensor) else np.asarray(uncertainty, dtype=np.float32)
    else:
        u_np = np.zeros_like(h_np)

    if hazard_score is not None:
        hz_np = hazard_score.detach().cpu().numpy().astype(np.float32) if isinstance(hazard_score, torch.Tensor) else np.asarray(hazard_score, dtype=np.float32)
    else:
        # Compute simple local slope degrees as default hazard proxy
        gy, gx = np.gradient(h_np, pixel_scale)
        hz_np = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)

    h_b64, h_min, h_max = _encode_uint16_field(h_np)
    a_b64, a_min, a_max = _encode_uint16_field(a_np)
    u_b64, u_min, u_max = _encode_uint16_field(u_np)
    hz_b64, hz_min, hz_max = _encode_uint16_field(hz_np)

    payload = {
        "H": int(H),
        "W": int(W),
        "pixelScale": float(pixel_scale),
        "h": {"b64": h_b64, "min": h_min, "max": h_max},
        "a": {"b64": a_b64, "min": a_min, "max": a_max},
        "u": {"b64": u_b64, "min": u_min, "max": u_max},
        "hz": {"b64": hz_b64, "min": hz_min, "max": hz_max},
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  :root {{
    --bg: #0b0e14; --panel: #131924; --border: #253046;
    --text: #e6edf7; --muted: #8b9bb4; --accent: #58a6ff; --warn: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); display: flex; flex-direction: column; min-height: 100vh;
  }}
  header {{
    padding: 14px 22px; border-bottom: 1px solid var(--border); background: var(--panel);
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
  }}
  header h1 {{ margin: 0; font-size: 17px; letter-spacing: 0.2px; }}
  header p {{ margin: 2px 0 0; font-size: 12px; color: var(--muted); }}
  main {{
    flex: 1; display: grid; grid-template-columns: minmax(320px, 1fr) 310px; gap: 18px;
    padding: 18px 22px; max-width: 1320px; width: 100%; margin: 0 auto; align-items: start;
  }}
  @media (max-width: 860px) {{ main {{ grid-template-columns: 1fr; }} }}
  .canvas-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px; display: flex; flex-direction: column; align-items: center;
  }}
  canvas {{
    width: 100%; max-width: 720px; aspect-ratio: 1 / 1; border-radius: 8px;
    background: #000; cursor: crosshair; image-rendering: auto;
  }}
  .controls {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; display: flex; flex-direction: column; gap: 14px;
  }}
  .ctrl-group label {{
    display: flex; justify-content: space-between; font-size: 12.5px; color: var(--muted); margin-bottom: 5px;
  }}
  .ctrl-group label strong {{ color: var(--text); font-weight: 600; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .mode-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button {{
    background: #1c2536; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 8px 10px; font-size: 12px; cursor: pointer; transition: 0.15s;
  }}
  button:hover {{ border-color: var(--accent); }}
  button.active {{ background: var(--accent); color: #08101c; border-color: var(--accent); font-weight: 600; }}
  .telemetry {{
    background: #0d121b; border: 1px solid var(--border); border-radius: 8px; padding: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.65;
  }}
  .telemetry .k {{ color: var(--muted); }}
  .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 99px; background: #1c2536; color: var(--accent); border: 1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{title}</h1>
    <p>{subtitle}</p>
  </div>
  <span class="badge" id="metaBadge"></span>
</header>
<main>
  <div class="canvas-card">
    <canvas id="glcanvas" width="720" height="720"></canvas>
  </div>
  <aside class="controls">
    <div class="ctrl-group">
      <label><span>Sun Azimuth (0°=N, 90°=E)</span><strong id="azVal">65°</strong></label>
      <input id="azSlider" type="range" min="0" max="360" step="0.5" value="65" />
    </div>
    <div class="ctrl-group">
      <label><span>Sun Elevation (Above Horizon)</span><strong id="elVal">18°</strong></label>
      <input id="elSlider" type="range" min="2" max="75" step="0.5" value="18" />
    </div>
    <div class="ctrl-group">
      <label><span>Vertical Exaggeration</span><strong id="exagVal">1.0×</strong></label>
      <input id="exagSlider" type="range" min="0.5" max="3.0" step="0.1" value="1.0" />
    </div>
    <div class="ctrl-group">
      <label><span>Display Mode</span></label>
      <div class="mode-grid">
        <button class="mode-btn active" data-mode="0">Lunar Relight</button>
        <button class="mode-btn" data-mode="1">Elevation</button>
        <button class="mode-btn" data-mode="2">Albedo</button>
        <button class="mode-btn" data-mode="3">Uncertainty σ_z</button>
        <button class="mode-btn" data-mode="4" style="grid-column: span 2;">Artemis Slope / Hazard Map</button>
      </div>
    </div>
    <button id="animBtn">▶ Animate Lunar Day</button>
    <div class="telemetry" id="telemetry">
      <div><span class="k">Cursor:</span> hover terrain to inspect</div>
      <div><span class="k">Elevation:</span> —</div>
      <div><span class="k">Local Slope:</span> —</div>
      <div><span class="k">Uncertainty σ_z:</span> —</div>
      <div><span class="k">Albedo:</span> —</div>
    </div>
  </aside>
</main>
<script>
const DATA = {json.dumps(payload)};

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

const H = DATA.H, W = DATA.W, SCALE = DATA.pixelScale;
const hArr = decodeU16(DATA.h);
const aArr = decodeU16(DATA.a);
const uArr = decodeU16(DATA.u);
const hzArr = decodeU16(DATA.hz);

document.getElementById("metaBadge").textContent =
  `${{W}}×${{H}} px · ${{SCALE.toFixed(2)}} m/px · ${{(W*SCALE).toFixed(0)}}m × ${{(H*SCALE).toFixed(0)}}m`;

const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl2");
if (!gl) {{
  alert("WebGL2 is required for the interactive LunarSFS viewer.");
}}
gl.getExtension("OES_texture_float_linear");

const vsSrc = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {{
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}}`;

const fsSrc = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_tex; // R=height, G=albedo, B=uncertainty, A=hazard/slope
uniform vec2 u_res;
uniform float u_scale;
uniform vec2 u_hRange;
uniform vec2 u_aRange;
uniform vec2 u_uRange;
uniform vec2 u_hzRange;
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

float sampleH(vec2 uv) {{
  return texture(u_tex, clamp(uv, 0.0, 1.0)).r * u_exag;
}}

void main() {{
  vec4 d = texture(u_tex, v_uv);
  float h0 = d.r * u_exag;
  float alb = d.g;
  float unc = d.b;
  float haz = d.a;

  vec2 px = 1.0 / u_res;
  float dz_de = (sampleH(v_uv + vec2(px.x, 0.0)) - sampleH(v_uv - vec2(px.x, 0.0))) / (2.0 * u_scale);
  float dz_dn = -(sampleH(v_uv + vec2(0.0, px.y)) - sampleH(v_uv - vec2(0.0, px.y))) / (2.0 * u_scale);
  vec3 n = normalize(vec3(-dz_de, -dz_dn, 1.0));

  vec3 s = vec3(cos(u_elRad) * sin(u_azRad), cos(u_elRad) * cos(u_azRad), sin(u_elRad));
  vec3 v = vec3(0.0, 0.0, 1.0);

  // Ray-marched horizon cast shadow along sun vector
  float horiz = max(length(s.xy), 1e-5);
  float tanEl = s.z / horiz;
  vec2 stepUv = vec2(s.x / horiz * px.x, -s.y / horiz * px.y);
  float maxSlope = -1e5;
  for (int k = 1; k <= 64; k++) {{
    vec2 suv = v_uv + stepUv * float(k);
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
    float sh = sampleH(suv);
    float slope = (sh - h0) / (float(k) * u_scale);
    maxSlope = max(maxSlope, slope);
  }}
  float vis = 1.0 / (1.0 + exp(-110.0 * (tanEl - maxSlope)));

  // McEwen Lunar-Lambert BRDF
  float mu0 = max(dot(n, s), 0.0);
  float mu = max(dot(n, v), 1e-4);
  float phaseDeg = degrees(acos(clamp(dot(s, v), -1.0, 1.0)));
  float L = clamp(1.0 - 0.019 * phaseDeg + 2.42e-4 * phaseDeg * phaseDeg - 1.46e-6 * phaseDeg * phaseDeg * phaseDeg, 0.0, 1.0);
  float brdf = (1.0 - L) * mu0 + L * (2.0 * mu0 / (mu0 + mu + 1e-5));
  float rad = alb * brdf * vis + 0.008 * alb * (1.0 - vis);
  float shade = clamp(rad / max(u_aRange.y * 0.95, 0.05), 0.0, 1.0);
  float shadeGamma = pow(shade, 1.0 / 1.35);

  if (u_mode == 0) {{
    outColor = vec4(vec3(shadeGamma), 1.0);
  }} else if (u_mode == 1) {{
    float t = (d.r - u_hRange.x) / max(u_hRange.y - u_hRange.x, 1e-5);
    vec3 col = viridis(t) * (0.45 + 0.65 * shadeGamma);
    outColor = vec4(col, 1.0);
  }} else if (u_mode == 2) {{
    float t = (alb - u_aRange.x) / max(u_aRange.y - u_aRange.x, 1e-5);
    outColor = vec4(vec3(clamp(t, 0.0, 1.0)), 1.0);
  }} else if (u_mode == 3) {{
    float t = (unc - u_uRange.x) / max(u_uRange.y - u_uRange.x, 1e-5);
    vec3 col = magma(t) * (0.55 + 0.55 * shadeGamma);
    outColor = vec4(col, 1.0);
  }} else {{
    // Artemis landing safety: green (<10 deg), amber (10-15 deg), red (>15 deg)
    vec3 safeCol = vec3(0.12, 0.72, 0.38);
    vec3 warnCol = vec3(0.96, 0.68, 0.14);
    vec3 badCol  = vec3(0.90, 0.18, 0.22);
    vec3 c = haz < 10.0 ? mix(safeCol, warnCol, clamp((haz - 5.0)/5.0, 0.0, 1.0))
                        : mix(warnCol, badCol, clamp((haz - 10.0)/6.0, 0.0, 1.0));
    outColor = vec4(c * (0.42 + 0.68 * shadeGamma), 1.0);
  }}
}}`;

function compile(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}

const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
gl.useProgram(prog);

const quad = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quad);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(prog, "a_pos");
gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

// Pack RGBA32F texture
const packed = new Float32Array(H * W * 4);
for (let i = 0; i < H * W; i++) {{
  packed[4*i] = hArr[i];
  packed[4*i+1] = aArr[i];
  packed[4*i+2] = uArr[i];
  packed[4*i+3] = hzArr[i];
}}
const tex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, W, H, 0, gl.RGBA, gl.FLOAT, packed);

let mode = 0;
let animating = false;
const azSlider = document.getElementById("azSlider");
const elSlider = document.getElementById("elSlider");
const exagSlider = document.getElementById("exagSlider");

function render() {{
  const az = parseFloat(azSlider.value);
  const el = parseFloat(elSlider.value);
  const exag = parseFloat(exagSlider.value);
  document.getElementById("azVal").textContent = az.toFixed(1) + "°";
  document.getElementById("elVal").textContent = el.toFixed(1) + "°";
  document.getElementById("exagVal").textContent = exag.toFixed(1) + "×";

  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniform2f(gl.getUniformLocation(prog, "u_res"), W, H);
  gl.uniform1f(gl.getUniformLocation(prog, "u_scale"), SCALE);
  gl.uniform2f(gl.getUniformLocation(prog, "u_hRange"), DATA.h.min, DATA.h.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_aRange"), DATA.a.min, DATA.a.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_uRange"), DATA.u.min, DATA.u.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_hzRange"), DATA.hz.min, DATA.hz.max);
  gl.uniform1f(gl.getUniformLocation(prog, "u_azRad"), az * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_elRad"), el * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_exag"), exag);
  gl.uniform1i(gl.getUniformLocation(prog, "u_mode"), mode);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}}

[azSlider, elSlider, exagSlider].forEach(el => el.addEventListener("input", render));
document.querySelectorAll(".mode-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    mode = parseInt(btn.dataset.mode, 10);
    render();
  }});
}});

const animBtn = document.getElementById("animBtn");
animBtn.addEventListener("click", () => {{
  animating = !animating;
  animBtn.textContent = animating ? "⏸ Pause Lunar Day" : "▶ Animate Lunar Day";
  if (animating) requestAnimationFrame(tick);
}});
function tick() {{
  if (!animating) return;
  let az = (parseFloat(azSlider.value) + 0.8) % 360.0;
  azSlider.value = az.toFixed(1);
  render();
  requestAnimationFrame(tick);
}}

const tel = document.getElementById("telemetry");
canvas.addEventListener("mousemove", e => {{
  const rect = canvas.getBoundingClientRect();
  const u = (e.clientX - rect.left) / rect.width;
  const v = (e.clientY - rect.top) / rect.height;
  const col = Math.max(0, Math.min(W - 1, Math.floor(u * W)));
  const row = Math.max(0, Math.min(H - 1, Math.floor(v * H)));
  const idx = row * W + col;
  const slope = hzArr[idx];
  const status = slope < 10.0 ? "SAFE (<10°)" : (slope < 15.0 ? "CAUTION (10–15°)" : "HAZARD (>15°)");
  tel.innerHTML =
    `<div><span class="k">Coords:</span> E ${{(col*SCALE).toFixed(1)}}m, S ${{(row*SCALE).toFixed(1)}}m</div>` +
    `<div><span class="k">Elevation:</span> ${{hArr[idx].toFixed(2)}} m</div>` +
    `<div><span class="k">Local Slope:</span> ${{slope.toFixed(1)}}° (${{status}})</div>` +
    `<div><span class="k">Uncertainty σ_z:</span> ±${{uArr[idx].toFixed(3)}} m</div>` +
    `<div><span class="k">Albedo:</span> ${{aArr[idx].toFixed(4)}}</div>`;
}});

render();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def export_multisite_demo(
    sites: list[dict[str, object]],
    out_path: str | Path,
) -> Path:
    """Export a multi-site interactive GitHub Pages WebGL2 showcase (`docs/index.html`).

    Each entry in `sites` should contain:
      - key, title, badge, description, metrics_line
      - height (2D ndarray/Tensor), albedo (2D), pixel_scale (float)
      - optional: uncertainty (2D), hazard_score (2D), default_az (float), default_el (float)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoded_sites: list[dict[str, object]] = []
    for s in sites:
        h_raw = s["height"]
        a_raw = s["albedo"]
        scale = float(s["pixel_scale"])
        h_np = h_raw.detach().cpu().numpy().astype(np.float32) if isinstance(h_raw, torch.Tensor) else np.asarray(h_raw, dtype=np.float32)
        a_np = a_raw.detach().cpu().numpy().astype(np.float32) if isinstance(a_raw, torch.Tensor) else np.asarray(a_raw, dtype=np.float32)
        H, W = h_np.shape

        u_raw = s.get("uncertainty")
        if u_raw is not None:
            u_np = u_raw.detach().cpu().numpy().astype(np.float32) if isinstance(u_raw, torch.Tensor) else np.asarray(u_raw, dtype=np.float32)
        else:
            u_np = np.zeros_like(h_np)

        hz_raw = s.get("hazard_score")
        if hz_raw is not None:
            hz_np = hz_raw.detach().cpu().numpy().astype(np.float32) if isinstance(hz_raw, torch.Tensor) else np.asarray(hz_raw, dtype=np.float32)
        else:
            gy, gx = np.gradient(h_np, scale)
            hz_np = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)

        h_b64, h_min, h_max = _encode_uint16_field(h_np)
        a_b64, a_min, a_max = _encode_uint16_field(a_np)
        u_b64, u_min, u_max = _encode_uint16_field(u_np)
        hz_b64, hz_min, hz_max = _encode_uint16_field(hz_np)

        encoded_sites.append(
            {
                "key": str(s["key"]),
                "title": str(s["title"]),
                "badge": str(s.get("badge", "NASA LROC NAC")),
                "description": str(s.get("description", "")),
                "metricsLine": str(s.get("metrics_line", "")),
                "defaultAz": float(s.get("default_az", 255.0)),
                "defaultEl": float(s.get("default_el", 18.0)),
                "H": int(H),
                "W": int(W),
                "pixelScale": scale,
                "h": {"b64": h_b64, "min": h_min, "max": h_max},
                "a": {"b64": a_b64, "min": a_min, "max": a_max},
                "u": {"b64": u_b64, "min": u_min, "max": u_max},
                "hz": {"b64": hz_b64, "min": hz_min, "max": hz_max},
            }
        )

    site_buttons_html = "\n".join(
        f'<button class="site-pill{" active" if i == 0 else ""}" data-idx="{i}">{s["title"]}</button>'
        for i, s in enumerate(encoded_sites)
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LunarSFS — Turning Moon Shadows into 3D</title>
<style>
  :root {{
    --bg: #080b11; --panel: #111722; --panel2: #0c111a; --border: #232f45;
    --text: #e9eff8; --muted: #8b9cb6; --accent: #58a6ff; --green: #3fb950;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 20% 0%, #131d31 0%, var(--bg) 52%);
    color: var(--text); min-height: 100vh;
  }}
  header {{
    border-bottom: 1px solid var(--border); background: rgba(17, 23, 34, 0.85);
    backdrop-filter: blur(10px); position: sticky; top: 0; z-index: 10;
  }}
  .header-inner {{
    max-width: 1280px; margin: 0 auto; padding: 14px 22px;
    display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
  }}
  .brand h1 {{ margin: 0; font-size: 19px; letter-spacing: 0.3px; }}
  .brand p {{ margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }}
  .pills {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .site-pill {{
    background: #172030; color: var(--text); border: 1px solid var(--border);
    border-radius: 99px; padding: 7px 14px; font-size: 12.5px; cursor: pointer; transition: 0.15s;
  }}
  .site-pill:hover {{ border-color: var(--accent); }}
  .site-pill.active {{ background: var(--accent); color: #07101d; border-color: var(--accent); font-weight: 600; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 20px 22px 44px; }}
  .site-banner {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    margin-bottom: 14px;
  }}
  .site-banner h2 {{ margin: 0; font-size: 17px; }}
  .site-banner .sub {{ margin: 3px 0 0; font-size: 13px; color: var(--muted); }}
  .metrics-chip {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    background: #141d2c; border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; color: #9ecbff;
  }}
  .grid {{ display: grid; grid-template-columns: minmax(320px, 1fr) 325px; gap: 18px; align-items: start; }}
  @media (max-width: 880px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .canvas-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 14px; display: flex; flex-direction: column; align-items: center;
  }}
  canvas {{
    width: 100%; max-width: 720px; aspect-ratio: 1 / 1; border-radius: 10px;
    background: #000; cursor: crosshair;
  }}
  .controls {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; display: flex; flex-direction: column; gap: 14px;
  }}
  .ctrl-group label {{
    display: flex; justify-content: space-between; font-size: 12.5px; color: var(--muted); margin-bottom: 5px;
  }}
  .ctrl-group label strong {{ color: var(--text); font-weight: 600; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .mode-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button.ctrl-btn {{
    background: #1a2436; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12px; cursor: pointer; transition: 0.15s;
  }}
  button.ctrl-btn:hover {{ border-color: var(--accent); }}
  button.ctrl-btn.active {{ background: var(--accent); color: #07101d; border-color: var(--accent); font-weight: 600; }}
  .telemetry {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 11px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.65;
  }}
  .telemetry .k {{ color: var(--muted); }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-top: 24px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 15px;
  }}
  .card h3 {{ margin: 0 0 6px; font-size: 14px; color: #9ecbff; }}
  .card p {{ margin: 0; font-size: 12.8px; color: var(--muted); line-height: 1.5; }}
  pre {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px;
    padding: 13px 16px; overflow-x: auto; font-size: 12.5px; color: #c9d7ee; margin-top: 18px;
  }}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <h1>LunarSFS — Turning Moon Shadows into 3D</h1>
      <p>Differentiable Lunar Photometric Stereo, Self-Calibration &amp; PSR Radiosity in PyTorch (MPS / CUDA / CPU)</p>
    </div>
    <div class="pills" id="sitePills">
      {site_buttons_html}
    </div>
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
    <div class="canvas-card">
      <canvas id="glcanvas" width="720" height="720"></canvas>
    </div>
    <aside class="controls">
      <div class="ctrl-group">
        <label><span>Sun Azimuth (0°=N, 90°=E)</span><strong id="azVal">255°</strong></label>
        <input id="azSlider" type="range" min="0" max="360" step="0.5" value="255" />
      </div>
      <div class="ctrl-group">
        <label><span>Sun Elevation (Above Horizon)</span><strong id="elVal">18°</strong></label>
        <input id="elSlider" type="range" min="2" max="75" step="0.5" value="18" />
      </div>
      <div class="ctrl-group">
        <label><span>Vertical Exaggeration</span><strong id="exagVal">1.0×</strong></label>
        <input id="exagSlider" type="range" min="0.5" max="3.0" step="0.1" value="1.0" />
      </div>
      <div class="ctrl-group">
        <label><span>Display Layer</span></label>
        <div class="mode-grid">
          <button class="ctrl-btn mode-btn active" data-mode="0">Lunar Relight</button>
          <button class="ctrl-btn mode-btn" data-mode="1">Elevation</button>
          <button class="ctrl-btn mode-btn" data-mode="2">Albedo</button>
          <button class="ctrl-btn mode-btn" data-mode="3">Uncertainty σ_z</button>
          <button class="ctrl-btn mode-btn" data-mode="4" style="grid-column: span 2;">Artemis Slope / Hazard Map</button>
        </div>
      </div>
      <button class="ctrl-btn" id="animBtn">▶ Animate Lunar Day</button>
      <div class="telemetry" id="telemetry">
        <div><span class="k">Cursor:</span> hover terrain to inspect</div>
        <div><span class="k">Elevation:</span> —</div>
        <div><span class="k">Slope (+2σ):</span> —</div>
        <div><span class="k">Uncertainty σ_z:</span> —</div>
        <div><span class="k">Albedo:</span> —</div>
      </div>
    </aside>
  </div>

  <div class="cards">
    <div class="card">
      <h3>Real NASA Spacecraft Data</h3>
      <p>Streams calibrated multi-illumination LRO LROC NAC images directly from NASA's AWS Cloud PDS—zero manual USGS ISIS setup required.</p>
    </div>
    <div class="card">
      <h3>0.01 px Self-Calibration</h3>
      <p>Differentiable per-orbit spatial warps and radiometric gain recovery snap misaligned orbital stacks into crisp sub-pixel agreement during 3D optimization.</p>
    </div>
    <div class="card">
      <h3>Bayesian Bootstrap UQ</h3>
      <p>Dirichlet-weighted ensembles quantify per-pixel elevation uncertainty σ_z and feed conservative +2σ slope margins into Artemis landing hazard maps.</p>
    </div>
    <div class="card">
      <h3>Seeing Inside Polar PSRs</h3>
      <p>Differentiable 1-bounce crater radiosity recovers meter-scale boulders and micro-craters inside 100% permanently shadowed polar craters from wall-bounce light alone.</p>
    </div>
  </div>

  <pre><code>pip install -e ".[dev,geospatial]"
lunarsfs sites                    # List built-in real NASA PDS lunar targets
lunarsfs site apollo11            # Reconstruct Apollo 11 Tranquility Base + GeoTIFF/.glb/WebGL
lunarsfs site apollo17            # Reconstruct Apollo 17 Taurus-Littrow &amp; Challenger LM
lunarsfs psr-demo                 # Reconstruct hidden boulders inside a 100% shadowed polar PSR</code></pre>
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

const DECODED = SITES.map(s => ({{
  ...s,
  hArr: decodeU16(s.h),
  aArr: decodeU16(s.a),
  uArr: decodeU16(s.u),
  hzArr: decodeU16(s.hz),
}}));

const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl2");
gl.getExtension("OES_texture_float_linear");

const vsSrc = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {{
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}}`;

const fsSrc = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_tex;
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
float sampleH(vec2 uv) {{ return texture(u_tex, clamp(uv, 0.0, 1.0)).r * u_exag; }}

void main() {{
  vec4 d = texture(u_tex, v_uv);
  float h0 = d.r * u_exag, alb = d.g, unc = d.b, haz = d.a;
  vec2 px = 1.0 / u_res;
  float dz_de = (sampleH(v_uv + vec2(px.x, 0.0)) - sampleH(v_uv - vec2(px.x, 0.0))) / (2.0 * u_scale);
  float dz_dn = -(sampleH(v_uv + vec2(0.0, px.y)) - sampleH(v_uv - vec2(0.0, px.y))) / (2.0 * u_scale);
  vec3 n = normalize(vec3(-dz_de, -dz_dn, 1.0));

  vec3 s = vec3(cos(u_elRad) * sin(u_azRad), cos(u_elRad) * cos(u_azRad), sin(u_elRad));
  vec3 v = vec3(0.0, 0.0, 1.0);
  float horiz = max(length(s.xy), 1e-5);
  float tanEl = s.z / horiz;
  vec2 stepUv = vec2(s.x / horiz * px.x, -s.y / horiz * px.y);
  float maxSlope = -1e5;
  for (int k = 1; k <= 64; k++) {{
    vec2 suv = v_uv + stepUv * float(k);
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
  float rad = alb * brdf * vis + 0.008 * alb * (1.0 - vis);
  float shade = clamp(rad / max(u_aRange.y * 0.95, 0.04), 0.0, 1.0);
  float shadeGamma = pow(shade, 1.0 / 1.35);

  if (u_mode == 0) {{
    outColor = vec4(vec3(shadeGamma), 1.0);
  }} else if (u_mode == 1) {{
    float t = (d.r - u_hRange.x) / max(u_hRange.y - u_hRange.x, 1e-5);
    outColor = vec4(viridis(t) * (0.45 + 0.65 * shadeGamma), 1.0);
  }} else if (u_mode == 2) {{
    float t = (alb - u_aRange.x) / max(u_aRange.y - u_aRange.x, 1e-5);
    outColor = vec4(vec3(clamp(t, 0.0, 1.0)), 1.0);
  }} else if (u_mode == 3) {{
    float t = (unc - u_uRange.x) / max(u_uRange.y - u_uRange.x, 1e-5);
    outColor = vec4(magma(t) * (0.55 + 0.55 * shadeGamma), 1.0);
  }} else {{
    vec3 safeCol = vec3(0.12, 0.72, 0.38);
    vec3 warnCol = vec3(0.96, 0.68, 0.14);
    vec3 badCol  = vec3(0.90, 0.18, 0.22);
    vec3 c = haz < 10.0 ? mix(safeCol, warnCol, clamp((haz - 5.0)/5.0, 0.0, 1.0))
                        : mix(warnCol, badCol, clamp((haz - 10.0)/6.0, 0.0, 1.0));
    outColor = vec4(c * (0.42 + 0.68 * shadeGamma), 1.0);
  }}
}}`;

function compile(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
gl.useProgram(prog);

const quad = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quad);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(prog, "a_pos");
gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

const tex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

let activeIdx = 0, mode = 0, animating = false;
const azSlider = document.getElementById("azSlider");
const elSlider = document.getElementById("elSlider");
const exagSlider = document.getElementById("exagSlider");

function loadSite(idx) {{
  activeIdx = idx;
  const s = DECODED[idx];
  document.getElementById("siteTitle").textContent = s.title;
  document.getElementById("siteDesc").textContent = s.description;
  document.getElementById("siteMetrics").textContent = s.metricsLine;
  azSlider.value = s.defaultAz;
  elSlider.value = s.defaultEl;

  const packed = new Float32Array(s.H * s.W * 4);
  for (let i = 0; i < s.H * s.W; i++) {{
    packed[4*i] = s.hArr[i];
    packed[4*i+1] = s.aArr[i];
    packed[4*i+2] = s.uArr[i];
    packed[4*i+3] = s.hzArr[i];
  }}
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, s.W, s.H, 0, gl.RGBA, gl.FLOAT, packed);
  render();
}}

function render() {{
  const s = DECODED[activeIdx];
  const az = parseFloat(azSlider.value), el = parseFloat(elSlider.value), exag = parseFloat(exagSlider.value);
  document.getElementById("azVal").textContent = az.toFixed(1) + "°";
  document.getElementById("elVal").textContent = el.toFixed(1) + "°";
  document.getElementById("exagVal").textContent = exag.toFixed(1) + "×";

  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniform2f(gl.getUniformLocation(prog, "u_res"), s.W, s.H);
  gl.uniform1f(gl.getUniformLocation(prog, "u_scale"), s.pixelScale);
  gl.uniform2f(gl.getUniformLocation(prog, "u_hRange"), s.h.min, s.h.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_aRange"), s.a.min, s.a.max);
  gl.uniform2f(gl.getUniformLocation(prog, "u_uRange"), s.u.min, s.u.max);
  gl.uniform1f(gl.getUniformLocation(prog, "u_azRad"), az * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_elRad"), el * Math.PI / 180.0);
  gl.uniform1f(gl.getUniformLocation(prog, "u_exag"), exag);
  gl.uniform1i(gl.getUniformLocation(prog, "u_mode"), mode);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}}

document.querySelectorAll(".site-pill").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".site-pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    loadSite(parseInt(btn.dataset.idx, 10));
  }});
}});
[azSlider, elSlider, exagSlider].forEach(el => el.addEventListener("input", render));
document.querySelectorAll(".mode-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    mode = parseInt(btn.dataset.mode, 10);
    render();
  }});
}});

const animBtn = document.getElementById("animBtn");
animBtn.addEventListener("click", () => {{
  animating = !animating;
  animBtn.textContent = animating ? "⏸ Pause Lunar Day" : "▶ Animate Lunar Day";
  if (animating) requestAnimationFrame(tick);
}});
function tick() {{
  if (!animating) return;
  azSlider.value = ((parseFloat(azSlider.value) + 0.8) % 360.0).toFixed(1);
  render();
  requestAnimationFrame(tick);
}}

const tel = document.getElementById("telemetry");
canvas.addEventListener("mousemove", e => {{
  const s = DECODED[activeIdx];
  const rect = canvas.getBoundingClientRect();
  const col = Math.max(0, Math.min(s.W - 1, Math.floor(((e.clientX - rect.left) / rect.width) * s.W)));
  const row = Math.max(0, Math.min(s.H - 1, Math.floor(((e.clientY - rect.top) / rect.height) * s.H)));
  const idx = row * s.W + col;
  const slope = s.hzArr[idx];
  const status = slope < 10.0 ? "SAFE (<10°)" : (slope < 15.0 ? "CAUTION (10–15°)" : "HAZARD (>15°)");
  tel.innerHTML =
    `<div><span class="k">Coords:</span> E ${{(col*s.pixelScale).toFixed(1)}}m, S ${{(row*s.pixelScale).toFixed(1)}}m</div>` +
    `<div><span class="k">Elevation:</span> ${{s.hArr[idx].toFixed(2)}} m</div>` +
    `<div><span class="k">Slope (+2σ):</span> ${{slope.toFixed(1)}}° (${{status}})</div>` +
    `<div><span class="k">Uncertainty σ_z:</span> ±${{s.uArr[idx].toFixed(3)}} m</div>` +
    `<div><span class="k">Albedo:</span> ${{s.aArr[idx].toFixed(4)}}</div>`;
}});

loadSite(0);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
