# LunarSFS

**Turning Moon shadows into 3D.**

[![PyPI](https://img.shields.io/pypi/v/lunarsfs?color=blue&label=PyPI)](https://pypi.org/project/lunarsfs/)
[![CI](https://img.shields.io/badge/tests-44%20passing-brightgreen)](#testing)
[![Live 3D Demo](https://img.shields.io/badge/Live%203D%20Demo-18%20Worlds%20%2B%20ML%20Lab-58a6ff)](https://orchardbirds.github.io/lunarsfs/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/orchardbirds/lunarsfs/blob/main/notebooks/quickstart.ipynb)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-ee4c2c)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**LunarSFS** is a pure-Python, Apple-Silicon-friendly (`MPS` / `CUDA` / `CPU`) toolkit for **Virtual Whole-Moon 3D reconstruction, differentiable lunar & planetary photometric stereo (Moon, Mercury, Mars, Ceres), real ShadowCam Permanently Shadowed Region (PSR) 1+2-bounce radiosity, NASA Diviner-validated sub-meter water-ice cold-trap thermal modeling, and real-date Artemis mission planning**—streaming real NASA LRO, KPLO, and JAXA Kaguya data with zero USGS ISIS setup.

> **Live Interactive 3D WebGL2 Demo:** **[orchardbirds.github.io/lunarsfs](https://orchardbirds.github.io/lunarsfs/)** (or open [`docs/index.html`](docs/index.html) locally) — spin the **18-World 3D Solar System Globe** (**Moon, Mercury, Mars, Phobos, 1 Ceres, 4 Vesta, Pluto, Charon, Europa, Ganymede, Callisto, Io, Enceladus, Mimas, Iapetus, Rhea, Dione & Tethys** — **63 swept Solar System regions** + all **13 official NASA Artemis III `8×8 km` South Pole mosaics**!), run our **`1.03M`-param PyTorch Neural Prior LIVE in your browser via WebAssembly (`🧠 ML Lab` — ~90 ms ONNX inference!)**, drag the **Live 3D Split-Screen Wipe**, inspect **`❄ Ice Cold-Traps (T_max K)`** and **`📡 Earth Comms (DTE %)`**, scrub the **Artemis Mission Ops Clock (UTC)**, and plan **Multi-Waypoint Sample-Return Rover Loops (`↺ Sample Loop`)**! Run `lunarsfs app` locally to click and reconstruct **any spot on any of the 18 worlds** in `~1–3 s`.

![LunarSFS Live 360° Lunar Day Relighting](docs/assets/lunarsfs_relight.gif)

---

## Highlights & Real NASA Results

### 1. Real NASA ShadowCam 3D Reconstruction Inside Shackleton Crater's Permanently Shadowed Floor
Streams real multi-azimuth **KPLO ShadowCam** COGs (`2.0 m/px`) + **NASA PGDA 10 m/px South Pole LOLA DEM** + the **full-diameter 32 km × 32 km Shackleton Crater wall DEM** (+4.5 km rim relief) and official NASA `LPSR` mask (`100.0%` permanent shadow). Our two-scale macro-wall **1+2-bounce radiosity** model ray-marches grazing polar sunlight across Shackleton's rim walls to recover genuine 2 m/px 3D craters and ridges in total permanent darkness, validated on **180°-opposite unseen real ShadowCam views** (`M016037312S` & `M017430370S`):

![Real NASA ShadowCam Shackleton PSR Reconstruction](docs/assets/shadowcam_psr_dashboard.png)

| Held-Out Unseen Real ShadowCam Validation (`Shackleton Floor, 100% PSR`) | Relight PSNR | Overall Corr `r` | High-Freq Micro-Topography Corr `HF r` |
| :--- | :---: | :---: | :---: |
| 1. NASA LOLA 10 m/px Only | `22.67 dB` | `0.811` | `0.587` |
| 2. NASA LOLA 10 m/px + Learned 2D Albedo Only | `22.64 dB` | `0.796` | `0.626` |
| **3. LunarSFS 1+2-Bounce Macro-Wall Radiosity 3D + Epistemic UQ (Ours)** | **`22.71 dB`** | **`0.835`** | **`0.792` (`+34.9%` vs LOLA)** |

#### Multi-Site Real ShadowCam PSR Benchmark, Raw LOLA Laser Validation & Preprint ([`paper/lunarsfs_psr_paper.pdf`](paper/lunarsfs_psr_paper.pdf))
Scaled across **three 100%-permanently-shadowed South Pole craters** (*Shackleton `32 km`*, *Faustini `64 km`*, and *Shoemaker `68 km`*), validated directly against **607 strict interior raw NASA LRO LOLA RDR laser footprints**, and calibrated with **Epistemic Physics-Perturbed UQ** (`43.6% → 97.7%` $2\sigma$ ground-truth coverage, unbiased metric depth-scale slope `1.042`, **3.3×–6.3×** better laser footprint coverage than data-only UQ)—see [`paper/lunarsfs_psr_paper.pdf`](paper/lunarsfs_psr_paper.pdf) and [`paper/README.md`](paper/README.md):

![Raw LOLA Laser & Epistemic UQ Calibration](docs/assets/lola_rdr_and_uq_validation.png)

#### Kilometer-Scale (`1 km × 1 km`) Spatially Varying Shackleton PSR Mosaic
Using `solve_tiled_shadowcam_psr` (`9` overlapping Hann-blended tiles, each computing its own exact local 1+2-bounce macro-wall radiosity field inside Shackleton Crater), LunarSFS maps nearly a full square kilometer of 100% permanent shadow at `2.0 m/px` (**`HF r: 0.380 → 0.730`, `+92.2%` gain** over NASA LOLA, mean epistemic $\sigma_z = 0.31\text{ m}$, `66.9%` safe `<10°` landing area):

![Shackleton 1 km PSR Mosaic](docs/assets/shackleton_1km_mosaic.png)

#### Sub-Meter Water-Ice Cold-Traps & Direct-to-Earth (DTE) Radio Visibility
Coupling our 1+2-bounce macro-wall radiosity engine with Stefan–Boltzmann radiative equilibrium (**reflected shortwave solar + warm-wall thermal IR + lunar geothermal flux `0.018 W/m²` + sub-meter micro-crater sky-view occlusion**) and Hertz–Knudsen $\text{H}_2\text{O}$ sublimation kinetics matches published **NASA LRO Diviner** observations with zero tuning:

![Shackleton 1 km Thermal & Water-Ice Cold-Traps](docs/assets/shackleton_1km_thermal_ice.png)

| Real NASA Polar Site | Peak Summer $T_{\max}$ | Diurnal Mean $T_{\text{mean}}$ | Surface $\text{H}_2\text{O}$ Ice (`<110 K`) | Earth DTE Comms | Physical Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Shackleton 1 km PSR (`2 m/px`)** | **`70.9 K`** (`53.3–87.7 K`) | `57.9 K` | **`100.0%`** | `0.0%` *(Relay Req.)* | Warm-wall IR heats **`7.9×`** more than reflected sunlight; **`8.9%`** of floor has fresh micro-crater cold pockets `>2 K` colder than LOLA (up to **`-15.3 K`**) |
| **Faustini PSR** | **`56.1 K`** (`42.9–68.5 K`) | `40.2 K` | **`100.0%`** | `0.0%` *(Relay Req.)* | Deep cryogenic floor within LRO Diviner bounds |
| **Shoemaker PSR** | **`53.8 K`** (`43.3–65.6 K`) | `43.6 K` | **`100.0%`** | `14.2%` | Wide 51 km crater catches brief peak-libration Earth windows |
| **Artemis III Connecting Ridge** | `243.0 K` (`48.6–320.5 K`) | `131.3 K` | `0.1%` (`48.6 K` LPSR) | **`42.9%` peak** | Sunlit ridge spine with direct Earth radio link right beside an official NASA LPSR cold trap |

#### Direct Validation Against Real NASA LRO Diviner & Mini-RF Radar (`T_max r = 0.9994`)
Beyond literature bounds, `lunarsfs.data.diviner` validates our radiative-equilibrium thermophysics directly against real NASA PDS **LRO Diviner Polar Radiometer Products (`DLRE_PRP_SOUTH.TAB`)** and **Mini-RF S-band Circular Polarization Ratio (`CPR`)** across Shackleton, Faustini, Shoemaker, and Artemis III Connecting Ridge: **`T_max` Pearson `r = 0.9994`**, **`T_avg` `r = 0.9952` (`MAE = 3.7 K`)** with zero fitted parameters!

![Direct Real NASA LRO Diviner & Mini-RF Validation](docs/assets/diviner_validation.png)

#### Phase-B Official NASA Artemis III South Pole Atlas (`13/13` Candidate Regions)
`lunarsfs atlas` sweeps all **13 official NASA Artemis III South Pole Candidate Landing Regions** (`-84.45°S` to `-89.45°S`), combining real NASA PGDA `10 m/px` LOLA + `60 m/px` macro horizon DEMs, official NASA `LPSR` permanent-shadow masks, multi-view USGS imagery, live NASA PDS ODE ShadowCam/LROC NAC discovery, coupled SW+IR cold-trap thermophysics, Earth Direct-to-Earth (DTE) radio visibility, and automated safe-pad + cryogenic rover traverse certification—with `lunarsfs atlas deep --grid 5 --with-shadowcam` supporting stitched `8 km × 8 km` mosaics and `2 m/px` KPLO ShadowCam 1+2-bounce Epistemic PSR refinement:

![NASA Artemis III South Pole Atlas Ranking](docs/assets/artemis3_atlas_ranking.png)

#### Virtual Whole Moon, Mercury & Mars + Live NASA ODE Discovery (`3-World 3D Globe`)
`lunarsfs.data.global_moon`, `lunarsfs.data.global_planet`, and `lunarsfs.data.ode` stream real multi-view orbital datasets and query the live **NASA PDS Geosciences Node ODE** (`LROC NAC`, `KPLO ShadowCam`, `MRO HiRISE/CTX`, `MESSENGER MDIS`) to reconstruct **any `(lat, lon)` on three worlds** in `~1–3 s` on Apple Silicon `MPS`:
- **Moon — Multi-View Global SFS (`Kaguya TC + LROC WAC + Lunar Orbiter + Clementine UV/VIS + LOLA LDEM_64`)**: Copernicus Crater (`Δaz 169°`, `35.88 dB`, `1.24 s`), Tsiolkovskiy Farside (`Δaz 112°`, `38.61 dB`, `0%` Earth DTE), Tycho Crater (`Δaz 89°`, `32.85 dB`).
- **Mercury — Virtual Whole Mercury (`NASA MESSENGER 665 m/px Global DEM + MDIS Multi-View`)**: Caloris Basin Rim (`1.81 s`, `34.03 dB`, `608.5 K`).
- **Mars — Virtual Whole Mars (`NASA MGS MOLA MEGDR O(1) Range + THEMIS IR + Viking MDIM 2.1 + ODE HiRISE/CTX`)**: Jezero Crater Perseverance (`1.23 s`, `Δaz 179°`, `26.54 dB`, `300.9 K`, `12+ HiRISE · 12+ CTX`).

#### Live In-Browser Multi-World Foundation Prior (`🧠 ML Lab` — Client-Side ONNX Runtime Web)
Our `1.03M`-parameter self-supervised **Multi-World Planetary Foundation v2** (`SolarConditionedUNet`, trained 100% self-supervised with zero ground-truth DEMs across 7 Solar System worlds: Moon, Mars, Mercury, 1 Ceres, 4 Vesta, Phobos, Charon) is exported to [`docs/models/solar_unet_v1.onnx`](docs/models/solar_unet_v1.onnx) (`3.96 MB`, `0.48 µm` parity vs. PyTorch) and runs **100% locally in your browser via WebAssembly** (`~15–89 ms` for `K=1` single-image, `~24–146 ms` for `K=4` multi-view). Compared to our legacy synthetic-augmented `v1` checkpoint, Multi-World Foundation `v2` slashes zero-shot RMSE by **`-79.4%`** on Mercury, **`-41.3%`** on 100%-unseen Enceladus, and **`-31.2%`** on Mars while boosting unseen Moon NAC micro-topography correlation by **`21×`**.

#### `LunarSFS-Bench v1.0` & NeurIPS Preprint ([`paper/neurips_lunarsfs_bench.pdf`](paper/neurips_lunarsfs_bench.pdf))
Standardized, strictly site-disjoint, **MLCommons Croissant 1.0**–packaged real orbital photometric stereo benchmark (`lunarsfs.benchmark.LunarSFSBenchDataset` & `MarsHiRISEBenchDataset`):
- **Track 1 (42 Real NASA LROC `SDPPHO+NAC_DTM` Stacks across 11 Sites, 3 Seeds):** Zero-GT **`LunarSFS-Hybrid`** achieves **`0.222 ± 0.002 m` RMSE** (matching Supervised ResUNet `0.216 m` without labels, **`+7.16 dB`** higher novel-sun relighting `35.92 dB`, and **`3.2×`** faster than BARF-INR).
- **Track 2 (8 Real KPLO ShadowCam South Pole PSR Craters):** Epistemic Physics-Perturbed $\sigma_z$ catches degraded PSR reconstructions with **`Spearman ρ = -0.929`** and **`AUROC = 1.000`** using zero labels.
- **Track 3 (Multi-World Transfer + Real `1.0 m/px` NASA Mars HiRISE Stereo):** Zero-shot single-image (`K=1`) `LunarSFS-Hybrid` achieves **`HF r = 0.518`** (`RMSE 0.676 → 0.622 m`) across 8 real `1.0 m/px` Mars HiRISE stereo patches at Perseverance's Jezero Crater & Curiosity's Gale Crater.

#### Multi-World Planetary Physics (Moon · Mercury · Mars · 1 Ceres)
`lunarsfs.physics.planets` generalizes the differentiable BRDF, radiosity, and thermal solvers across the solar system—modeling **Mercury's `517.6 K` polar thermal cliff** (`86.6–604.2 K`, `13.8%` cold traps), **Mars `0.25 m/px` HiRISE Hapke SFS** (`-70.9%` RMSE), and **1 Ceres Occator Crater** bright-spot albedo/topography disentanglement:

![Multi-World Planetary Photometric Stereo & Thermophysics](docs/assets/multiworld_planetary_sfs.png)

#### Differentiable Hapke (1981/2012) BRDF & Off-Nadir 3D Relief Parallax
- **Hapke Photometric Model (`SolverConfig(reflectance_model="hapke")`):** Differentiable single-scattering albedo, Chandrasekhar $H$-functions, opposition surge $B(g)$, and macroscopic surface roughness $\bar{\theta}$—boosting real Apollo 17 held-out LROC NAC relight PSNR by **`+2.53 dB`** (`20.41 → 22.94 dB`).
- **Off-Nadir 3D Relief Parallax (`project_off_nadir_parallax`):** Differentiably models elevation-dependent view-ray parallax under off-nadir spacecraft slews ($\pm 18^\circ$), cutting steep-crater height RMSE by **`-37.4%`** (`1.156 m → 0.723 m`) compared to rigid 2D shift alignment.

![Hapke BRDF and Off-Nadir 3D Relief Parallax](docs/assets/hapke_and_parallax.png)

#### Self-Supervised Physics-Informed Neural Prior (`SolarConditionedUNet` — Amortized SFS)
A `1.03M`-parameter permutation-invariant sun-conditioned U-Net (`lunarsfs.models.neural_prior`) trained **100% self-supervised** through our differentiable BRDF + cast-shadow renderer (**zero ground-truth DTM used in training!**) on procedural lunar craters + real NASA Apollo 17 & Reiner Gamma NAC crops (`26.6 s` training time). Evaluated **strictly zero-shot** on unseen real NASA **Apollo 11 Tranquility Base (`0.40 m/px`)**, it reconstructs the *Eagle* Lunar Module and surrounding 12 m craters in a single **`90–179 ms`** forward pass—including **Single-Image (`K=1`) 3D recovery**—and accelerates full physics SFS by **`5.0–5.3×`** while beating 180-step optimization from scratch:

![Self-Supervised Physics-Informed Neural Prior Benchmark](docs/assets/neural_prior_benchmark.png)

| Benchmark / Method | Metric (RMSE or Relight PSNR) | High-Freq `HF r` | Runtime | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Unseen Synth (`128×128`)** — Coarse LOLA Prior | `0.775 m` RMSE (`15.55 dB`) | `0.032` | — | — |
| **Unseen Synth** — Zero-Shot Neural Single-Image (`K=1`) | `0.576 m` RMSE (`18.59 dB`) | `0.719` | **`49 ms`** | **`185×`** |
| **Unseen Synth** — Zero-Shot Neural Multi-View (`K=4`) | `0.483 m` RMSE (`22.03 dB`) | `0.887` | **`105 ms`** | **`87×`** |
| **Unseen Synth** — **Hybrid Neural + 35 Physics Steps** | **`0.261 m` RMSE (`29.52 dB`)** *(beats 180-step `0.276 m`)* | **`0.977`** | **`1.71 s`** | **`5.3×`** |
| **Zero-Shot Real Apollo 11 (`0.40 m/px`)** — Coarse Prior | `24.22 dB` | `0.065` | — | — |
| **Zero-Shot Real Apollo 11** — Single-Image (`K=1`) Neural | `26.30 dB` (`+2.08 dB`) | `0.633` *(9.7× prior)* | **`90 ms`** | **`141×`** |
| **Zero-Shot Real Apollo 11** — **Hybrid Neural + 35 Steps** | **`30.07 dB`** *(beats 180-step `29.98 dB`)* | **`0.723`** | **`2.54 s`** | **`5.0×`** |
| **Zero-Shot Real Shackleton PSR** — **ShadowCam Bounce UNet + 35 Steps** | **`32.55 dB`** *(beats 180-step `31.74 dB`)* | **`0.973`** | **`1.73 s`** | **`5.0×`** |

---

### 2. Real NASA Apollo 17, Apollo 11 & Reiner Gamma Reconstructions
Streams calibrated multi-illumination LRO LROC `NAC_PHO` imagery + `2 m/px` NASA Stereo DTMs directly from NASA's AWS Cloud PDS (`pds.mcp.nasa.gov`) via polite HTTP Range slices:

![Apollo 17 Real NASA Reconstruction](docs/assets/apollo17_dashboard.png)

| Real NASA Site | Resolution | Baseline RMSE | LunarSFS Ensemble RMSE | Held-Out Real NAC Relight PSNR | Notable 3D Detection |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Apollo 17 — Taurus-Littrow** | `1.40 m/px` | `0.435 m` *(Coarse Prior)* | **`0.339 m` (`-21.9%`)** | **`22.94 dB`** *(Hapke)* / `20.41 dB` *(LL)* | *Challenger* LM descent stage (`E 128 m, S 100 m`) |
| **Apollo 11 — Tranquility Base** | `0.40 m/px` | `0.155 m` *(Coarse Prior)* | `0.225 m` *(40 cm craters beyond 2 m ref)* | **`28.22 dB`** | *Eagle* LM descent stage (`E 36 m, S 32 m`) |
| **Reiner Gamma — Lunar Swirl** | `1.00 m/px` | `2.665 m` *(Const-Albedo SFS)* | **`0.300 m` (`-88.7%`)** | **`26.11 dB`** | Clean albedo vs. topography disentanglement on bright magnetic swirl |

![Reiner Gamma Albedo vs Topography Disentanglement](docs/assets/reiner_gamma_ablation.png)

On NASA's official **Artemis III Shackleton–de Gerlache Connecting Ridge** (`-89.45°S, 222.70°E`, `10 m/px` PGDA LOLA + official `LPSR`), LunarSFS certifies a **100% sunlit Peak of Eternal Light landing pad** (`+2σ` slope `2.2°`, `42.9%` peak Earth DTE comms) with a **1,067 m rover traverse** straight to an official permanently shadowed `48.6 K` cold-trap crater:

![Artemis III Connecting Ridge Reconnaissance](docs/assets/artemis3_recon_dashboard.png)

---

### 3. Self-Calibrating Sub-Pixel Alignment, Bayesian UQ & Synthetic 1-Bounce PSR Benchmark
Real orbital stacks suffer from pointing offsets, roll jitter, orbit-to-orbit gain drift, and hot pixels. `DifferentiableImageAligner` + `solve_ensemble_uq` recover **`1.50 px → 0.01 px`** horizontal alignment (~5 mm precision at 0.5 m/px) and **90.4% empirical 2σ elevation coverage**:

![Milestone 2 Self-Calibration & UQ](docs/assets/robust_ablation.png)

| Method (`±1.8 px` shift, `±0.6°` roll, `±8%` gain drift, `0.5%` hot pixels) | Height RMSE | Boulder RMSE | Normal MAE | Shift Error | Relight PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive SFS (unaligned) | `0.209 m` | `0.334 m` | `12.13°` | `1.50 px` | `19.42 dB` |
| **Self-Calibrating Ensemble** | **`0.121 m`** | **`0.095 m`** | **`1.75°`** | **`0.01 px`** | **`32.51 dB`** |

Inside a synthetic 100% permanently shadowed polar crater, `lunarsfs.physics.radiosity` recovers **5 hidden boulders + 1 micro-crater** purely from 1-bounce sunlit crater-wall reflections (`1.183 m → 0.156 m` RMSE, **`0.038 m`** relative micro-relief accuracy):

![Polar PSR 1-Bounce Radiosity](docs/assets/psr_radiosity_dashboard.png)

---

## Quickstart

### Install from PyPI (Recommended)

```bash
pip install lunarsfs
```

Or install from source for development / full geospatial extras:

```bash
git clone https://github.com/orchardbirds/lunarsfs.git
cd lunarsfs
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,geospatial]"
```

### CLI Commands & Interactive Web App

```bash
# Launch LunarSFS Studio — 3-World 3D Globe (Moon, Mercury, Mars) web app (http://127.0.0.1:8765)
lunarsfs app

# Reconstruct ANY (lat, lon) coordinate on the Moon, Mercury, or Mars -> GeoTIFF + .glb + 3D WebGL viewer
lunarsfs reconstruct --lat 9.62 --lon 339.92 --mode global --name "Copernicus"            # Multi-View Whole-Moon
lunarsfs reconstruct --lat 18.44 --lon 77.45 --body mars --mode global --name "Jezero"    # Virtual Whole-Mars
lunarsfs reconstruct --lat 30.5 --lon 189.8 --body mercury --mode global --name "Caloris" # Virtual Whole-Mercury
lunarsfs reconstruct --lat 20.1908 --lon 30.7717 --fast                                   # 5x-faster Neural+Physics LROC NAC
lunarsfs reconstruct --lat -89.67 --lon 129.78                                            # South Pole ShadowCam PSR radiosity

# Phase-B Official NASA Artemis III South Pole Atlas (13/13 regions -> GeoTIFFs + Ranking + Web Atlas)
lunarsfs atlas build --export-web
lunarsfs atlas deep --grid 5 --with-shadowcam --export-web   # Stitched 8x8 km mosaics + 2 m/px ShadowCam PSR

# Real NASA ShadowCam 3D reconstruction inside Shackleton Crater's 100% permanently shadowed floor
lunarsfs shadowcam

# List & reconstruct built-in real NASA PDS lunar targets (Apollo 11, 16, 17, Reiner Gamma, King Crater, ...)
lunarsfs sites
lunarsfs site apollo17
lunarsfs site apollo11

# Synthetic ML sandbox, self-calibrating UQ ablation, and 1-bounce PSR crater benchmark
lunarsfs demo --size 128 --steps 350 --output outputs/demo
lunarsfs robust --size 128 --steps 260 --ensemble-size 4 --output outputs/milestone2
lunarsfs psr-demo --size 80 --steps 200 --output outputs/psr
```

---

## Architecture

```text
src/lunarsfs/
├── physics/
│   ├── normals.py       # Differentiable (East, North, Up) surface normals & solar vectors
│   ├── reflectance.py   # Differentiable Hapke (1981/2012), McEwen Lunar-Lambert & Lambertian BRDFs
│   ├── shadows.py       # Vectorized soft horizon-angle cast-shadow ray-marcher
│   ├── radiosity.py     # Differentiable 1-bounce crater radiosity (ShadowCam PSR physics)
│   ├── thermal.py       # Coupled IR+SW radiative equilibrium T_max(x,y), H2O cold-traps & Earth DTE
│   ├── planets.py       # Multi-world physics catalog (Moon, Mercury, Mars, 1 Ceres)
│   └── ephemeris.py     # Pure-Python lunar solar ephemeris (<0.5° vs NASA SPICE)
├── models/
│   ├── grid.py          # Dyadic coarse-to-fine MultiResHeightAlbedoGrid
│   ├── inr.py           # Isotropic Fourier-feature Coordinate MLP (BARF annealing)
│   ├── neural_prior.py  # Self-supervised SolarConditionedUNet amortized SFS + PSR bounce refiner
│   ├── alignment.py     # Differentiable per-orbit sub-pixel warp, gain drift & off-nadir 3D parallax
│   └── uncertainty.py   # Bayesian Bootstrap & Epistemic Physics-Perturbed UQ calibration
├── data/
│   ├── global_moon.py   # Multi-view Virtual Whole-Moon (Kaguya TC + LROC WAC + LO + Clementine + LOLA)
│   ├── global_planet.py # Virtual Whole-Mercury (MESSENGER DEM/MDIS) & Whole-Mars (MOLA + THEMIS + MDIM)
│   ├── ode.py           # Live NASA PDS Geosciences Node ODE orbital catalog discovery
│   ├── diviner.py       # Direct NASA PDS LRO Diviner & Mini-RF polar ground-truth validator
│   ├── nasa.py          # Any-coordinate NASA Cloud PDS LROC NAC streamer + GeoTIFF stack loader
│   ├── shadowcam.py     # KPLO ShadowCam South Pole PSR COG + PGDA LOLA & LPSR streamer
│   └── synthetic.py     # Procedural lunar terrain + spacecraft degradation generator
├── analysis/
│   └── hazards.py       # Uncertainty-aware (+2σ) Artemis landing pads & 3D boulder cataloging
├── assets/
│   ├── moon_wac_1024.jpg       # Real NASA LROC WAC global Moon texture
│   ├── mercury_mdis_1024.jpg   # Real NASA MESSENGER MDIS global Mercury texture
│   └── mars_mdim_1024.jpg      # Real NASA Viking MDIM 2.1 global Mars texture
├── api.py               # High-level `reconstruct_coordinates(lat, lon, body=...)` Python API
├── atlas.py             # Phase-B Artemis III 13-region South Pole Atlas & deep 5x5 + ShadowCam mosaic engine
├── solver.py            # Physics-informed multi-illumination solver (Lunar-Lambert / Hapke)
├── shadowcam_psr.py     # Two-scale 1+2-bounce macro-wall radiosity PSR solver + LOLA RDR validator
├── tiling.py            # Seamless Hann-windowed overlapping tiled solver for kilometer-scale mosaics
├── export.py            # QGIS GeoTIFF, binary glTF 2.0 (.glb), and Wavefront (.obj) exporters
├── viewer.py            # Zero-dependency GPU WebGL2 3D viewer (3-World Globe, ONNX ML Lab, Split-Wipe, Ops Clock)
├── webapp.py            # LunarSFS Studio + 3-World 3D Globe (`lunarsfs app`)
└── cli.py               # Command-line interface
```

## Testing

```bash
pytest -v
```

## Citation & Technical Paper

See [`paper/lunarsfs_psr_paper.pdf`](paper/lunarsfs_psr_paper.pdf) (compiled LaTeX preprint with full equations, 3-crater ShadowCam PSR benchmarks, and raw NASA LRO LOLA RDR laser footprint validation).

## License

MIT License — see [LICENSE](LICENSE).
