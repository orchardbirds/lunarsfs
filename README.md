# LunarSFS

**Turning Moon shadows into 3D.**

[![CI](https://img.shields.io/badge/tests-15%20passing-brightgreen)](#testing)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/orchardbirds/lunarsfs/blob/main/notebooks/quickstart.ipynb)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-ee4c2c)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**LunarSFS** is a pure-Python, Apple-Silicon-friendly (`MPS` / `CUDA` / `CPU`) toolkit for **differentiable lunar photometric stereo, sub-meter 3D reconstruction, real ShadowCam Permanently Shadowed Region (PSR) radiosity, and uncertainty-aware landing hazard analysis**—streaming real NASA LRO & KPLO spacecraft data without heavy USGS ISIS setup.

> **Live Interactive 3D WebGL2 Demo:** **[orchardbirds.github.io/lunarsfs](https://orchardbirds.github.io/lunarsfs/)** (or open [`docs/index.html`](docs/index.html) locally) — orbit in 3D, drag the Sun at 60 FPS, click **Plot Start → Goal** for uncertainty-aware **Artemis Rover A\* path planning** with live elevation/slope cross-sections, inspect **Lunar Day Solar Visibility %**, and explore **6 real & physics-benchmark lunar sites**: **Shackleton PSR**, **Apollo 17 (*Challenger* LM)**, **Apollo 11 (*Eagle* LM)**, **Artemis III Connecting Ridge**, **Reiner Gamma Swirl**, and **Polar PSR 1-Bounce Radiosity**.

![LunarSFS Live 360° Lunar Day Relighting](docs/assets/lunarsfs_relight.gif)

---

## Highlights & Real NASA Results

### 1. Real NASA ShadowCam 3D Reconstruction Inside Shackleton Crater's Permanently Shadowed Floor
Streams real multi-azimuth **KPLO ShadowCam** COGs (`2.0 m/px`) + **NASA PGDA 10 m/px South Pole LOLA DEM** + the **28 km × 28 km Shackleton Crater wall DEM** (+4.5 km rim relief) and official NASA `LPSR` mask (`100.0%` permanent shadow). Our two-scale macro-wall 1-bounce radiosity model ray-marches grazing polar sunlight across Shackleton's rim walls to recover genuine 2 m/px 3D craters and ridges in total permanent darkness, validated on two **180°-opposite unseen real ShadowCam views** (`M016037312S` & `M017430370S`):

![Real NASA ShadowCam Shackleton PSR Reconstruction](docs/assets/shadowcam_psr_dashboard.png)

| Held-Out Unseen Real ShadowCam Validation (`Shackleton Floor, 100% PSR`) | Relight PSNR | Overall Corr `r` | High-Freq Micro-Topography Corr `HF r` |
| :--- | :---: | :---: | :---: |
| 1. NASA LOLA 10 m/px Only | `22.67 dB` | `0.811` | `0.587` |
| 2. NASA LOLA 10 m/px + Learned 2D Albedo Only | `22.64 dB` | `0.796` | `0.626` |
| **3. LunarSFS 1+2-Bounce Macro-Wall Radiosity 3D + Epistemic UQ (Ours)** | **`22.71 dB`** | **`0.835`** | **`0.792` (`+34.9%` vs LOLA)** |

#### Multi-Site Real ShadowCam PSR Benchmark, Raw LOLA Laser Validation & Technical Paper ([`paper/`](paper/README.md))
Scaled across **three 100%-permanently-shadowed South Pole craters** (*Shackleton `32 km`*, *Faustini `64 km`*, and *Shoemaker `68 km`*), validated directly against **607 raw individual NASA LRO LOLA RDR laser footprints**, and calibrated with **Epistemic Physics-Perturbed UQ** (`43.6% → 97.7%` $2\sigma$ ground-truth coverage, unbiased metric depth-scale slope `1.042`)—see [`paper/lunarsfs_psr_paper.tex`](paper/lunarsfs_psr_paper.tex) and [`paper/README.md`](paper/README.md):

![Raw LOLA Laser & Epistemic UQ Calibration](docs/assets/lola_rdr_and_uq_validation.png)

#### Kilometer-Scale (`1 km × 1 km`) Spatially Varying Shackleton PSR Mosaic
Using `solve_tiled_shadowcam_psr` (`9` overlapping Hann-blended tiles, each computing its own exact local 1+2-bounce macro-wall radiosity field inside Shackleton Crater), LunarSFS maps nearly a full square kilometer of 100% permanent shadow at `2.0 m/px` (**`HF r: 0.380 → 0.730`, `+92.2%` gain** over NASA LOLA, mean epistemic $\sigma_z = 0.31\text{ m}$):

![Shackleton 1 km PSR Mosaic](docs/assets/shackleton_1km_mosaic.png)

#### Differentiable Hapke BRDF & Off-Nadir 3D Relief Parallax
- **Hapke (1981/2012) Photometric Model (`hapke_reflectance`):** Differentiable single-scattering albedo, Chandrasekhar $H$-functions, opposition surge, and macroscopic surface roughness $\bar{\theta}$—boosting real Apollo 17 held-out LROC NAC relight PSNR by **`+2.53 dB`** (`20.41 → 22.94 dB`).
- **Off-Nadir 3D Relief Parallax (`project_off_nadir_parallax`):** Differentiably models elevation-dependent relief displacement under off-nadir spacecraft slews ($\pm 18^\circ$), cutting steep-crater height RMSE by **`-37.4%`** (`1.156 m → 0.723 m`) compared to rigid 2D shift alignment.

![Hapke BRDF and Off-Nadir 3D Relief Parallax](docs/assets/hapke_and_parallax.png)

---

### 2. Real NASA Apollo 17 & Apollo 11 Reconstructions (Zero USGS ISIS Required)
Streams calibrated multi-illumination LRO LROC `NAC_PHO` imagery + `2 m/px` NASA Stereo DTMs directly from NASA's AWS Cloud PDS (`pds.mcp.nasa.gov`) via polite 2-request HTTP Range slices:

![Apollo 17 Real NASA Reconstruction](docs/assets/apollo17_dashboard.png)

| Real NASA Site | Resolution | Coarse Prior RMSE | LunarSFS Ensemble RMSE | Held-Out Real NAC Relight PSNR | Notable 3D Detection |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Apollo 17 — Taurus-Littrow** | `1.40 m/px` | `0.435 m` | **`0.339 m` (`-21.9%`)** | **`20.41 dB`** | *Challenger* LM descent stage (`E 128 m, S 100 m`) |
| **Apollo 11 — Tranquility Base** | `0.40 m/px` | `0.155 m` | `0.225 m` *(resolves 40 cm craters beyond 2 m stereo ref)* | **`28.22 dB`** | *Eagle* LM descent stage (`E 36 m, S 32 m`) |
| **Reiner Gamma — Lunar Swirl** | `1.00 m/px` | `2.665 m` *(Const-Albedo SFS)* | **`0.300 m` (`-88.7%`)** | **`26.11 dB`** | Clean albedo vs. topography disentanglement on bright magnetic swirl |

---

### 3. Reiner Gamma Lunar Swirl Disentanglement & Artemis III South Pole Reconnaissance
Classic constant-albedo shape-from-shading hallucinates severe fake topography (`2.66 m` RMSE) across **Reiner Gamma's** bright magnetic swirl; LunarSFS's joint multi-resolution albedo + height optimization cuts height error by **88.7%** (`0.30 m` RMSE vs. NASA's 5 m stereo DTM, `26.1 dB` held-out relighting):

![Reiner Gamma Albedo vs Topography Disentanglement](docs/assets/reiner_gamma_ablation.png)

On NASA's official **Artemis III Shackleton–de Gerlache Connecting Ridge** (`-89.45°S, 222.70°E`, `10 m/px` PGDA LOLA + official `LPSR`), LunarSFS certifies a **100% sunlit Peak of Eternal Light landing pad** (`+2σ` slope `2.2°`) with a **1,009 m rover traverse** straight to an official permanently shadowed cold-trap crater:

![Artemis III Connecting Ridge Reconnaissance](docs/assets/artemis3_recon_dashboard.png)

---

### 2. Self-Calibrating Sub-Pixel Alignment & Bayesian Bootstrap Uncertainty
Real orbital stacks suffer from pointing offsets, roll jitter, orbit-to-orbit gain drift, and hot pixels. `DifferentiableImageAligner` + `solve_ensemble_uq` recover **`1.50 px → 0.01 px`** horizontal alignment (~5 mm precision at 0.5 m/px) and **90.4% empirical 2σ elevation coverage**:

![Milestone 2 Self-Calibration & UQ](docs/assets/robust_ablation.png)

| Method (`±1.8 px` shift, `±0.6°` roll, `±8%` gain drift, `0.5%` hot pixels) | Height RMSE | Boulder RMSE | Normal MAE | Shift Error | Relight PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive SFS (unaligned) | `0.209 m` | `0.334 m` | `12.13°` | `1.50 px` | `19.42 dB` |
| **Self-Calibrating Ensemble** | **`0.121 m`** | **`0.095 m`** | **`1.75°`** | **`0.01 px`** | **`32.51 dB`** |

---

### 3. Seeing Inside Permanently Shadowed Regions (1-Bounce Crater Radiosity)
Inside polar craters (like Shackleton Crater, imaged by NASA's **ShadowCam**), direct sunlight never reaches the floor. LunarSFS's differentiable 1-bounce radiosity layer (`lunarsfs.physics.radiosity`) backpropagates through secondary light bouncing off the sunlit upper crater wall to recover **5 hidden boulders + 1 micro-crater** inside 100% permanent darkness (`1.183 m → 0.156 m` RMSE, **`0.038 m`** relative micro-relief accuracy):

![Polar PSR 1-Bounce Radiosity](docs/assets/psr_radiosity_dashboard.png)

---

## Quickstart

```bash
git clone https://github.com/orchardbirds/lunarsfs.git
cd lunarsfs
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,geospatial]"
```

### CLI Commands & Interactive Web App

```bash
# Launch LunarSFS Studio — interactive "Click Any Spot on the Moon" local web app (http://127.0.0.1:8765)
lunarsfs app

# Reconstruct ANY lunar (lat, lon) coordinate from live NASA orbital data -> GeoTIFF + .glb + 3D WebGL viewer
lunarsfs reconstruct --lat 20.1908 --lon 30.7717          # Auto-selects LROC NAC photometric stereo
lunarsfs reconstruct --lat -89.67 --lon 129.78            # Auto-selects South Pole ShadowCam PSR radiosity
lunarsfs reconstruct --lat 7.50 --lon 301.00 --snap-nearest

# Real NASA ShadowCam 3D reconstruction inside Shackleton Crater's 100% permanently shadowed floor
lunarsfs shadowcam

# List all built-in real NASA PDS lunar targets (Apollo 11, 16, 17, Reiner Gamma, King Crater, ...)
lunarsfs sites

# Stream & reconstruct any built-in real NASA Moon site -> GeoTIFFs + .glb 3D mesh + WebGL viewer + Artemis hazards
lunarsfs site apollo17
lunarsfs site apollo11

# Synthetic ML sandbox comparing MultiResHeightAlbedoGrid vs FourierINR (Coordinate MLP)
lunarsfs demo --size 128 --steps 350 --output outputs/demo

# Self-calibrating alignment + radiometric gain drift + Bayesian Bootstrap UQ ablation
lunarsfs robust --size 128 --steps 260 --ensemble-size 4 --output outputs/milestone2

# Research extension: 1-bounce radiosity 3D recovery inside a 100% permanently shadowed polar crater
lunarsfs psr-demo --size 80 --steps 200 --output outputs/psr
```

---

## Architecture

```text
src/lunarsfs/
├── physics/
│   ├── normals.py       # Differentiable (East, North, Up) surface normals & solar vectors
│   ├── reflectance.py   # Differentiable McEwen Lunar-Lambert & Lambertian BRDFs
│   ├── shadows.py       # Vectorized soft horizon-angle cast-shadow ray-marcher
│   ├── radiosity.py     # Differentiable 1-bounce crater radiosity (ShadowCam PSR physics)
│   └── ephemeris.py     # Pure-Python lunar solar ephemeris (<0.5° vs NASA SPICE)
├── models/
│   ├── grid.py          # Dyadic coarse-to-fine MultiResHeightAlbedoGrid
│   ├── inr.py           # Isotropic Fourier-feature Coordinate MLP (BARF annealing)
│   ├── alignment.py     # Differentiable per-orbit sub-pixel warp & radiometric gain calibrator
│   └── uncertainty.py   # Bayesian Bootstrap deep ensemble UQ & calibration metrics
├── data/
│   ├── nasa.py          # Multi-site NASA Cloud PDS streamer + generic GeoTIFF stack loader
│   └── synthetic.py     # Procedural lunar terrain + spacecraft degradation generator
├── analysis/
│   └── hazards.py       # Uncertainty-aware (+2σ) Artemis landing pads & 3D boulder cataloging
├── solver.py            # Physics-informed multi-illumination solver & relighting evaluator
├── tiling.py            # Seamless Hann-windowed overlapping tiled solver for large regions
├── export.py            # QGIS GeoTIFF, binary glTF 2.0 (.glb), and Wavefront (.obj) exporters
├── viewer.py            # Zero-dependency GPU WebGL2 real-time sun-relighting viewer generator
└── cli.py               # Command-line interface
```

## Testing

```bash
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
