# LunarSFS

**Turning Moon shadows into 3D.**

[![CI](https://img.shields.io/badge/tests-13%20passing-brightgreen)](#testing)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-ee4c2c)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**LunarSFS** is a pure-Python, Apple-Silicon-friendly (`MPS` / `CUDA` / `CPU`) toolkit for **differentiable lunar photometric stereo, sub-meter 3D reconstruction, Permanently Shadowed Region (PSR) radiosity, and uncertainty-aware landing hazard analysis**—streaming real NASA LRO spacecraft data without heavy USGS ISIS setup.

> **Live Interactive WebGL2 Demo:** **[orchardbirds.github.io/lunarsfs](https://orchardbirds.github.io/lunarsfs/)** (or open [`docs/index.html`](docs/index.html) locally) — drag the Sun at 60 FPS across real **Apollo 17 (Taurus-Littrow & *Challenger* LM)**, **Apollo 11 (Tranquility Base & *Eagle* LM)**, and a **100% Shadowed Polar PSR Crater**.

---

## Highlights & Real NASA Results

### 1. Real NASA Apollo 17 & Apollo 11 Reconstructions (Zero USGS ISIS Required)
Streams calibrated multi-illumination LRO LROC `NAC_PHO` imagery + `2 m/px` NASA Stereo DTMs directly from NASA's AWS Cloud PDS (`pds.mcp.nasa.gov`) via polite 2-request HTTP Range slices:

![Apollo 17 Real NASA Reconstruction](docs/assets/apollo17_dashboard.png)

| Real NASA Site | Resolution | Coarse Prior RMSE | LunarSFS Ensemble RMSE | Held-Out Real NAC Relight PSNR | Notable 3D Detection |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Apollo 17 — Taurus-Littrow** | `1.40 m/px` | `0.435 m` | **`0.339 m` (`-21.9%`)** | **`20.41 dB`** | *Challenger* LM descent stage (`E 128 m, S 100 m`) |
| **Apollo 11 — Tranquility Base** | `0.40 m/px` | `0.155 m` | `0.225 m` *(resolves 40 cm craters beyond 2 m stereo ref)* | **`28.22 dB`** | *Eagle* LM descent stage (`E 36 m, S 32 m`) |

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

### CLI Commands

```bash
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
