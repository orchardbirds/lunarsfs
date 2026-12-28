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
    """Export a multi-site interactive 3D + 2D GitHub Pages WebGL2 showcase (`docs/index.html`).

    Each entry in `sites` should contain:
      - key, title, badge, description, metrics_line
      - height (2D ndarray/Tensor), albedo (2D), pixel_scale (float)
      - optional: uncertainty (2D), hazard_score (2D), default_az (float), default_el (float),
        default_exag (float), landmarks (list of {name, detail, east_m, south_m})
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
                "defaultExag": float(s.get("default_exag", 1.8)),
                "landmarks": list(s.get("landmarks", [])),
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
    --bg: #070a10; --panel: #101622; --panel2: #0b1019; --border: #222e44;
    --text: #e9eff8; --muted: #8b9cb6; --accent: #58a6ff; --gold: #f6c453; --green: #3fb950;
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
    max-width: 1320px; margin: 0 auto; padding: 13px 22px;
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
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 18px 22px 44px; }}
  .site-banner {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    margin-bottom: 14px;
  }}
  .site-banner h2 {{ margin: 0; font-size: 17px; }}
  .site-banner .sub {{ margin: 3px 0 0; font-size: 13px; color: var(--muted); max-width: 760px; }}
  .metrics-chip {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    background: #141d2c; border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; color: #9ecbff;
  }}
  .grid {{ display: grid; grid-template-columns: minmax(340px, 1fr) 332px; gap: 18px; align-items: start; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .canvas-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 12px; position: relative; overflow: hidden;
  }}
  .viewport-wrap {{
    position: relative; width: 100%; aspect-ratio: 4 / 3; min-height: 440px;
    border-radius: 10px; overflow: hidden; background: radial-gradient(circle at 50% 42%, #131b2c 0%, #05070c 80%);
  }}
  canvas {{
    width: 100%; height: 100%; display: block; cursor: grab; user-select: none; touch-action: none;
  }}
  canvas:active {{ cursor: grabbing; }}
  canvas.mode-2d {{ cursor: crosshair; }}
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
  .hud-hint {{
    position: absolute; left: 12px; bottom: 10px; font-size: 11.5px; color: rgba(215, 228, 248, 0.78);
    background: rgba(8, 11, 18, 0.72); border: 1px solid rgba(55, 75, 110, 0.55);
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
  .controls {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 15px; display: flex; flex-direction: column; gap: 13px;
  }}
  .ctrl-group label {{
    display: flex; justify-content: space-between; font-size: 12.5px; color: var(--muted); margin-bottom: 5px;
  }}
  .ctrl-group label strong {{ color: var(--text); font-weight: 600; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .mode-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .row-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button.ctrl-btn {{
    background: #1a2436; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12px; cursor: pointer; transition: 0.15s;
  }}
  button.ctrl-btn:hover {{ border-color: var(--accent); }}
  button.ctrl-btn.active {{ background: var(--accent); color: #07101d; border-color: var(--accent); font-weight: 600; }}
  .landmark-list {{ display: flex; flex-direction: column; gap: 5px; }}
  .lm-item {{
    background: #141c2b; border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px;
    font-size: 11.8px; cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    transition: 0.15s;
  }}
  .lm-item:hover, .lm-item.active {{ border-color: var(--gold); background: #1c2436; }}
  .lm-item span.coord {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; color: var(--muted); }}
  .telemetry {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.8px; line-height: 1.62;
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
        <h1>LunarSFS — Turning Moon Shadows into 3D</h1>
        <p>Real NASA ShadowCam &amp; LROC NAC Photometric Stereo · Live 3D WebGL2 Relighting</p>
      </div>
      <a class="gh-link" href="https://github.com/orchardbirds/lunarsfs" target="_blank" rel="noopener">GitHub Repo ↗</a>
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
          <button class="ctrl-btn mode-btn" data-mode="4" style="grid-column: span 2;">Artemis Slope / Hazard Map</button>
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

      <div class="ctrl-group">
        <label><span>Landmarks (click to focus)</span></label>
        <div class="landmark-list" id="lmList"></div>
      </div>

      <div class="telemetry" id="telemetry">
        <div><span class="k">Cursor:</span> hover terrain to inspect</div>
        <div><span class="k">Elevation:</span> —</div>
        <div><span class="k">Slope (+2σ):</span> —</div>
        <div><span class="k">Uncertainty σ_z:</span> —</div>
      </div>
    </aside>
  </div>

  <div class="cards">
    <div class="card">
      <h3>Real NASA ShadowCam PSR</h3>
      <p>Two-scale 28 km Shackleton Crater wall 1-bounce radiosity recovers 2 m/px craters inside 100% permanent shadow (HF r: 0.59 → 0.72 on unseen ShadowCam passes).</p>
    </div>
    <div class="card">
      <h3>Zero-ISIS Apollo 11 &amp; 17</h3>
      <p>Streams calibrated multi-illumination LRO LROC NAC images directly from NASA's AWS Cloud PDS, resolving the Eagle &amp; Challenger Lunar Module descent stages in 3D.</p>
    </div>
    <div class="card">
      <h3>0.01 px Self-Calibration</h3>
      <p>LOLA-anchored FFT pre-alignment + differentiable spatial warps snap uncontrolled orbital strips (up to 28 px offset!) into sub-pixel agreement during optimization.</p>
    </div>
    <div class="card">
      <h3>Bayesian Bootstrap UQ</h3>
      <p>Dirichlet-weighted ensembles quantify per-pixel elevation error bars σ_z and feed conservative +2σ slope margins into Artemis landing safety maps.</p>
    </div>
  </div>

  <pre><code>git clone https://github.com/orchardbirds/lunarsfs.git &amp;&amp; cd lunarsfs
pip install -e ".[dev,geospatial]"
lunarsfs shadowcam       # Reconstruct Shackleton Crater's 100% shadowed floor from real NASA ShadowCam
lunarsfs site apollo17   # Reconstruct Apollo 17 Taurus-Littrow &amp; Challenger LM (+ GeoTIFF/.glb/WebGL)
lunarsfs site apollo11   # Reconstruct Apollo 11 Tranquility Base &amp; Eagle LM at 0.40 m/px</code></pre>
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
  }};
}});

const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl2", {{ antialias: true }});
const hasFloatLinear = !!gl.getExtension("OES_texture_float_linear");

// --- Minimal 4x4 matrix math for 3D orbit camera ---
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

// --- Shared lunar BRDF + ray-marched shadow fragment core ---
const commonFS = `
precision highp float;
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
  vec3 safeCol = vec3(0.12, 0.72, 0.38), warnCol = vec3(0.96, 0.68, 0.14), badCol = vec3(0.90, 0.18, 0.22);
  vec3 c = haz < 10.0 ? mix(safeCol, warnCol, clamp((haz - 5.0)/5.0, 0.0, 1.0))
                      : mix(warnCol, badCol, clamp((haz - 10.0)/6.0, 0.0, 1.0));
  return c * (0.42 + 0.68 * shadeGamma);
}}
`;

// Program 1: 3D Displaced Lunar Mesh + Pedestal Skirt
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

// Program 2: 2D Top-Down Full-Resolution Map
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

// Build 2D quad VAO
const vao2d = gl.createVertexArray();
gl.bindVertexArray(vao2d);
const qBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, qBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const loc2d = gl.getAttribLocation(prog2d, "a_pos");
gl.enableVertexAttribArray(loc2d);
gl.vertexAttribPointer(loc2d, 2, gl.FLOAT, false, 0, 0);

// Build 3D terrain + skirt mesh VAO (144x144 grid = silky 60 FPS everywhere)
const G = 144;
const verts = [];
const idxs = [];
for (let r = 0; r < G; r++) {{
  for (let c = 0; c < G; c++) {{
    verts.push(c / (G - 1), r / (G - 1), 0.0);
  }}
}}
for (let r = 0; r < G - 1; r++) {{
  for (let c = 0; c < G - 1; c++) {{
    const v00 = r * G + c, v01 = v00 + 1, v10 = v00 + G, v11 = v10 + 1;
    idxs.push(v00, v10, v01, v01, v10, v11);
  }}
}}
// Add 4 cutaway pedestal skirt walls around perimeter
function addSkirt(edgeIndices) {{
  const baseStart = verts.length / 3;
  for (const vi of edgeIndices) {{
    verts.push(verts[vi * 3], verts[vi * 3 + 1], 1.0);
  }}
  for (let i = 0; i < edgeIndices.length - 1; i++) {{
    const t0 = edgeIndices[i], t1 = edgeIndices[i + 1];
    const b0 = baseStart + i, b1 = baseStart + i + 1;
    idxs.push(t0, b0, t1, t1, b0, b1);
  }}
}}
addSkirt(Array.from({{length: G}}, (_, c) => c));                       // North edge
addSkirt(Array.from({{length: G}}, (_, c) => (G - 1) * G + (G - 1 - c))); // South edge
addSkirt(Array.from({{length: G}}, (_, r) => (G - 1 - r) * G));         // West edge
addSkirt(Array.from({{length: G}}, (_, r) => r * G + (G - 1)));         // East edge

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

// Texture
const tex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, tex);
const texFilter = hasFloatLinear ? gl.LINEAR : gl.NEAREST;
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, texFilter);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

// State
let activeIdx = 0, mode = 0, is3D = true, showPins = true;
let animSun = false, animCam = false, selectedLm = -1;
let camYaw = 0.58, camPitch = 0.72, camDist = 2.75, panX = 0.0, panZ = 0.0;
let lastMVP = null;

const azSlider = document.getElementById("azSlider");
const elSlider = document.getElementById("elSlider");
const exagSlider = document.getElementById("exagSlider");
const pinLayer = document.getElementById("pinLayer");
const lmList = document.getElementById("lmList");
const lmCallout = document.getElementById("lmCallout");
const lmTitle = document.getElementById("lmTitle");
const lmDetail = document.getElementById("lmDetail");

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
window.addEventListener("resize", () => {{ resizeCanvas(); render(); }});

function sampleTerrainHeight(s, u, v) {{
  const c = Math.max(0, Math.min(s.W - 1, Math.round(u * (s.W - 1))));
  const r = Math.max(0, Math.min(s.H - 1, Math.round(v * (s.H - 1))));
  return s.hArr[r * s.W + c];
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
    // Gently center 3D camera pan near the landmark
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

  s.landmarks.forEach((lm, idx) => {{
    // Sidebar item
    const item = document.createElement("div");
    item.className = "lm-item";
    item.innerHTML = `<span>${{lm.name}}</span><span class="coord">E${{lm.east_m.toFixed(0)}} S${{lm.south_m.toFixed(0)}}</span>`;
    item.addEventListener("click", () => selectLandmark(idx));
    lmList.appendChild(item);

    // Viewport floating pin
    const pin = document.createElement("div");
    pin.className = "pin";
    pin.dataset.idx = idx;
    pin.innerHTML = `<div class="pin-tag">${{lm.name}}</div><div class="pin-stem"></div><div class="pin-dot"></div>`;
    pin.addEventListener("click", (e) => {{ e.stopPropagation(); selectLandmark(idx); }});
    pinLayer.appendChild(pin);
  }});
}}

function updatePins() {{
  const s = DECODED[activeIdx];
  pinLayer.style.display = showPins ? "block" : "none";
  if (!showPins) return;
  const rect = canvas.getBoundingClientRect();
  const exag = parseFloat(exagSlider.value);
  const worldSpan = Math.max(s.W, s.H) * s.pixelScale;

  pinLayer.querySelectorAll(".pin").forEach(pin => {{
    const idx = parseInt(pin.dataset.idx, 10);
    const lm = s.landmarks[idx];
    const u = Math.max(0, Math.min(1, lm.east_m / (s.W * s.pixelScale)));
    const v = Math.max(0, Math.min(1, lm.south_m / (s.H * s.pixelScale)));
    pin.classList.toggle("selected", idx === selectedLm);

    let px, py;
    if (is3D && lastMVP) {{
      const h = sampleTerrainHeight(s, u, v);
      const x = (u - 0.5) * 2.0;
      const z = (v - 0.5) * 2.0;
      const y = ((h - s.hMean) * exag) / (0.5 * worldSpan);
      const proj = project3D(lastMVP, [x, y, z], rect.width, rect.height);
      if (!proj) {{ pin.style.opacity = "0"; return; }}
      [px, py] = proj;
    }} else {{
      // 2D letterboxed square matching canvas viewport
      const side = Math.min(rect.width, rect.height);
      const ox = (rect.width - side) * 0.5;
      const oy = (rect.height - side) * 0.5;
      px = ox + u * side;
      py = oy + v * side;
    }}
    pin.style.opacity = "1";
    pin.style.left = `${{px}}px`;
    pin.style.top = `${{py}}px`;
  }});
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

  const packed = new Float32Array(s.H * s.W * 4);
  for (let i = 0; i < s.H * s.W; i++) {{
    packed[4*i] = s.hArr[i];
    packed[4*i+1] = s.aArr[i];
    packed[4*i+2] = s.uArr[i];
    packed[4*i+3] = s.hzArr[i];
  }}
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, s.W, s.H, 0, gl.RGBA, gl.FLOAT, packed);
  buildLandmarksUI();
  render();
}}

function bindCommonUniforms(prog, s, az, el, exag) {{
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

function render() {{
  resizeCanvas();
  const s = DECODED[activeIdx];
  const az = parseFloat(azSlider.value), el = parseFloat(elSlider.value), exag = parseFloat(exagSlider.value);
  document.getElementById("azVal").textContent = az.toFixed(1) + "°";
  document.getElementById("elVal").textContent = el.toFixed(1) + "°";
  document.getElementById("exagVal").textContent = exag.toFixed(1) + "×";

  gl.clearColor(0.02, 0.03, 0.055, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.bindTexture(gl.TEXTURE_2D, tex);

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
  }}
  updatePins();
}}

// --- Mouse & wheel 3D orbit/pan/zoom + telemetry ---
let dragging = false, lastX = 0, lastY = 0;
canvas.addEventListener("pointerdown", e => {{
  if (!is3D) return;
  dragging = true; lastX = e.clientX; lastY = e.clientY;
  canvas.setPointerCapture(e.pointerId);
}});
canvas.addEventListener("pointerup", () => {{ dragging = false; }});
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
  // Telemetry readout on hover (2D exact or 3D plane intersection)
  const s = DECODED[activeIdx];
  const rect = canvas.getBoundingClientRect();
  let u = -1, v = -1;
  if (!is3D) {{
    const side = Math.min(rect.width, rect.height);
    u = (e.clientX - rect.left - (rect.width - side) * 0.5) / side;
    v = (e.clientY - rect.top - (rect.height - side) * 0.5) / side;
  }} else {{
    // Approximate ray intersection with terrain mean plane y=0 for responsive 3D hover telemetry
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((e.clientY - rect.top) / rect.height) * 2;
    const aspect = rect.width / rect.height;
    const tFov = Math.tan(21 * Math.PI / 180);
    const eye = [
      panX + camDist * Math.cos(camPitch) * Math.sin(camYaw),
      camDist * Math.sin(camPitch),
      panZ + camDist * Math.cos(camPitch) * Math.cos(camYaw),
    ];
    let fx = panX - eye[0], fy = -eye[1], fz = panZ - eye[2];
    const fl = Math.hypot(fx, fy, fz); fx/=fl; fy/=fl; fz/=fl;
    let rx = -fz, ry = 0, rz = fx;
    const rl = Math.hypot(rx, rz); rx/=rl; rz/=rl;
    const ux = ry*fz - rz*fy, uy = rz*fx - rx*fz, uz = rx*fy - ry*fx;
    const dx = fx + nx * aspect * tFov * rx + ny * tFov * ux;
    const dy = fy + ny * tFov * uy;
    const dz = fz + nx * aspect * tFov * rz + ny * tFov * uz;
    if (dy < -1e-4) {{
      const tHit = -eye[1] / dy;
      const hx = eye[0] + tHit * dx, hz = eye[2] + tHit * dz;
      u = hx * 0.5 + 0.5;
      v = hz * 0.5 + 0.5;
    }}
  }}
  if (u >= 0 && u <= 1 && v >= 0 && v <= 1) {{
    const col = Math.max(0, Math.min(s.W - 1, Math.floor(u * s.W)));
    const row = Math.max(0, Math.min(s.H - 1, Math.floor(v * s.H)));
    const idx = row * s.W + col;
    const slope = s.hzArr[idx];
    const status = slope < 10.0 ? "SAFE (<10°)" : (slope < 15.0 ? "CAUTION (10–15°)" : "HAZARD (>15°)");
    document.getElementById("telemetry").innerHTML =
      `<div><span class="k">Coords:</span> E ${{(col*s.pixelScale).toFixed(1)}}m, S ${{(row*s.pixelScale).toFixed(1)}}m</div>` +
      `<div><span class="k">Elevation:</span> ${{s.hArr[idx].toFixed(2)}} m</div>` +
      `<div><span class="k">Slope (+2σ):</span> ${{slope.toFixed(1)}}° (${{status}})</div>` +
      `<div><span class="k">Uncertainty σ_z:</span> ±${{s.uArr[idx].toFixed(3)}} m</div>`;
  }}
}});
canvas.addEventListener("wheel", e => {{
  if (!is3D) return;
  e.preventDefault();
  camDist = Math.max(1.25, Math.min(5.2, camDist * (1 + e.deltaY * 0.0012)));
  render();
}}, {{ passive: false }});
canvas.addEventListener("contextmenu", e => e.preventDefault());

// --- Controls wiring ---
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

const v3Btn = document.getElementById("view3dBtn"), v2Btn = document.getElementById("view2dBtn");
v3Btn.addEventListener("click", () => {{
  is3D = true; v3Btn.classList.add("active"); v2Btn.classList.remove("active");
  canvas.classList.remove("mode-2d");
  document.getElementById("hudHint").textContent = "Drag to orbit 3D · Scroll to zoom · Shift+drag to pan · Click pins to inspect";
  render();
}});
v2Btn.addEventListener("click", () => {{
  is3D = false; v2Btn.classList.add("active"); v3Btn.classList.remove("active");
  canvas.classList.add("mode-2d");
  document.getElementById("hudHint").textContent = "Top-down orthographic map · Hover for exact telemetry · Click pins to inspect";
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
function loop() {{
  if (!animSun && !animCam) return;
  if (animSun) azSlider.value = ((parseFloat(azSlider.value) + 0.7) % 360.0).toFixed(1);
  if (animCam && is3D) camYaw += 0.008;
  render();
  requestAnimationFrame(loop);
}}
animSunBtn.addEventListener("click", () => {{
  const was = animSun || animCam;
  animSun = !animSun;
  animSunBtn.classList.toggle("active", animSun);
  animSunBtn.textContent = animSun ? "⏸ Pause Sun" : "▶ Orbit Sun";
  if (!was && animSun) requestAnimationFrame(loop);
}});
animCamBtn.addEventListener("click", () => {{
  const was = animSun || animCam;
  animCam = !animCam;
  animCamBtn.classList.toggle("active", animCam);
  animCamBtn.textContent = animCam ? "⏸ Stop Spin" : "↻ Spin 3D";
  if (!was && animCam) requestAnimationFrame(loop);
}});

loadSite(0);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
