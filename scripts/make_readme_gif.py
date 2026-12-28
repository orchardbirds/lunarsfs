"""Render a compact, high-impact animated lunar day relighting GIF for README.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import rasterio
import torch

from lunarsfs.physics.normals import height_to_normals, sun_vector_from_az_el
from lunarsfs.physics.reflectance import lunar_lambert_reflectance
from lunarsfs.physics.shadows import compute_soft_visibility


def _load_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def _render_frame(h_t: torch.Tensor, a_t: torch.Tensor, scale: float, az: float, el: float, exag: float = 1.6) -> np.ndarray:
    with torch.no_grad():
        h_s = h_t * exag
        normals = height_to_normals(h_s, pixel_scale=scale)
        sun = sun_vector_from_az_el(az, el).unsqueeze(0)
        view = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        vis = compute_soft_visibility(h_s, sun, pixel_scale=scale, max_steps=64, softness=110.0)
        rad = lunar_lambert_reflectance(normals, a_t, sun, view) * vis + 0.012 * a_t * (1.0 - vis)
        img = rad[0].cpu().numpy()
        vmax = float(np.percentile(a_t.cpu().numpy(), 98)) * 0.92
        return np.clip(img / max(vmax, 0.04), 0.0, 1.0) ** (1.0 / 1.35)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_gif = root / "docs" / "assets" / "lunarsfs_relight.gif"

    # Load Shackleton PSR (interior crop) & Apollo 17
    c = 18
    sc_h = torch.from_numpy(_load_tif(root / "outputs/shackleton_psr/shackleton_psr_dem.tif")[c:-c, c:-c])
    sc_a = torch.from_numpy(_load_tif(root / "outputs/shackleton_psr/shackleton_psr_albedo.tif")[c:-c, c:-c])

    a17_h = torch.from_numpy(_load_tif(root / "outputs/apollo17/apollo17_dem.tif"))
    a17_a = torch.from_numpy(_load_tif(root / "outputs/apollo17/apollo17_albedo.tif"))

    azimuths = np.linspace(0.0, 360.0, 24, endpoint=False)
    frames_sc = [_render_frame(sc_h, sc_a, 2.0, float(az), 18.0, exag=1.8) for az in azimuths]
    frames_a17 = [_render_frame(a17_h, a17_a, 1.4, float(az), 18.0, exag=1.8) for az in azimuths]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.7), dpi=76)
    fig.patch.set_facecolor("#080c14")
    im1 = ax1.imshow(frames_sc[0], cmap="gray", vmin=0, vmax=1)
    im2 = ax2.imshow(frames_a17[0], cmap="gray", vmin=0, vmax=1)
    ax1.set_title("Shackleton PSR Floor (Real ShadowCam · 2.0 m/px)", color="#e6edf7", fontsize=9.2, pad=5)
    ax2.set_title("Apollo 17 Taurus-Littrow (Real LROC NAC · 1.4 m/px)", color="#e6edf7", fontsize=9.2, pad=5)
    for ax in (ax1, ax2):
        ax.axis("off")
    # Pin Challenger LM on Apollo 17
    ax2.scatter([128.0 / 1.4], [100.0 / 1.4], c="#f6c453", s=26, edgecolors="black", linewidths=0.7)
    ax2.text(128.0 / 1.4 + 4, 100.0 / 1.4 - 4, "Challenger LM", color="#f6c453", fontsize=7.5, fontweight="bold")
    sup = fig.suptitle("LunarSFS — Live 360° Lunar Day Relighting (Sun Azimuth 0° · El 18°)", color="#9ecbff", fontsize=10.5, fontweight="bold", y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    def _update(i: int):
        im1.set_data(frames_sc[i])
        im2.set_data(frames_a17[i])
        sup.set_text(f"LunarSFS — Live 360° Lunar Day Relighting (Sun Azimuth {azimuths[i]:5.1f}° · El 18°)")
        return (im1, im2, sup)

    anim = FuncAnimation(fig, _update, frames=len(azimuths), interval=125, blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=8))
    plt.close(fig)
    # Re-optimize GIF palette with Pillow to keep repo lightweight (<1 MB)
    from PIL import Image, ImageSequence

    with Image.open(out_gif) as im:
        frames = [f.convert("P", palette=Image.ADAPTIVE, colors=96) for f in ImageSequence.Iterator(im)]
        frames[0].save(out_gif, save_all=True, append_images=frames[1:], optimize=True, duration=125, loop=0)
    print(f"Saved animated README GIF -> {out_gif} ({out_gif.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
