# Technical Report — Turning Moon Shadows into 3D

**Full LaTeX Manuscript:** [`lunarsfs_psr_paper.tex`](lunarsfs_psr_paper.tex)

## Executive Summary
We present **LunarSFS**, an open-source differentiable PyTorch framework for lunar photometric stereo, two-scale Permanently Shadowed Region (PSR) crater-wall radiosity, sub-pixel orbital self-calibration, and Bayesian Bootstrap uncertainty quantification ($\sigma_z$) running natively on Apple Silicon (`MPS`), CUDA, and CPU.

### Key Quantitative Results (Real NASA Spacecraft Data)

#### 1. Multi-Site Real NASA ShadowCam South Pole PSR Benchmark (100% Permanent Shadow)
Evaluated strictly on held-out unseen real KPLO ShadowCam orbits (frozen 3D height & albedo):

| South Pole Crater (100% NASA LPSR) | Rim Wall Relief | NASA LOLA 10 m/px (`HF r`) | LOLA + 2D Albedo Only | **LunarSFS 1-Bounce Lambertian 3D** | LunarSFS Aniso Lunar-Lambert + Res 3D | Gain vs. LOLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shackleton Crater** (`-89.67°S, 129.78°E`) | `+4,514 m` | `0.594` | `0.626` | **`0.727`** | `0.711` | **`+22.5%`** |
| **Faustini Crater** (`-87.18°S, 84.31°E`) | `+3,276 m` | `0.636` | `0.880` | **`0.849`** | `0.818` | **`+33.6%`** |
| **Shoemaker Crater** (`-88.14°S, 45.91°E`) | `+2,051 m` | `0.476` | `0.717` | **`0.760`** | `0.753` | **`+59.8%`** |
| **3-Crater Mean** | — | **`0.568`** | `0.741` | **`0.779`** | `0.761` | **`+37.0%`** |

![Multi-Site ShadowCam Bar Chart](figures/multisite_psr_bars.png)
![Multi-Site ShadowCam Visual Comparison](figures/multisite_psr_visual.png)

#### 2. Full-Diameter (32–68 km) 1+2-Bounce, Raw NASA LOLA RDR Laser Validation & Epistemic UQ
Validating directly against **607 strict interior raw NASA LRO LOLA RDR individual laser-altimetry pulses** (queried from NASA PDS ODE GDS) plus a controlled Shackleton-scale synthetic metric benchmark with realistic unmodeled wall-albedo & 2-bounce misspecification:

| Validation Target (`100%` PSR) | Full Macro Rim | LOLA `HF r` | **1+2-Bounce `HF r`** | Raw LOLA RDR Shots | Data-Only UQ (`2σ` cov) | **Epistemic Physics-Perturbed UQ (`2σ` cov)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shackleton Crater** | `32 km` (`+4.52 km`) | `0.587` | **`0.792` (`+34.9%`)** | `249` shots (`1.25 m` RMSE) | `9.6%` (`σ=0.06 m`) | **`60.6%`** (`σ=0.39 m`, **6.3×**) |
| **Faustini Crater** | `64 km` (`+3.93 km`) | `0.645` | **`0.799` (`+23.9%`)** | `187` shots (`1.69 m` RMSE) | `15.5%` (`σ=0.09 m`) | **`54.0%`** (`σ=0.46 m`, **3.5×**) |
| **Shoemaker Crater** | `68 km` (`+6.12 km`) | `0.508` | **`0.738` (`+45.3%`)** | `171` shots (`1.44 m` RMSE) | `13.5%` (`σ=0.10 m`) | **`45.0%`** (`σ=0.44 m`, **3.3×**) |
| **Synthetic Shackleton Truth** | `32 km` (`±18%` wall err) | — | **`0.199 m` RMSE (`-51.3%`)** | Depth slope **`1.042`** (`r=0.905`) | `43.6%` (`σ=0.03 m`) | **`97.7%`** (`σ=0.32 m`, target `95.4%`) |

![Raw LOLA RDR & Epistemic UQ Validation](figures/lola_rdr_and_uq_validation.png)

#### 3. Key Scientific Findings
- **37.0% Mean Unseen-View Gain in 100% Permanent Darkness:** Two-scale macro-wall 1-bounce radiosity + LOLA-anchored FFT pre-alignment recovers 2.0 m/px floor craters and scarps invisible in NASA's 10 m/px LOLA DEM across all three South Pole PSR craters.
- **Azimuth Diversity Breaks Albedo-Slope Degeneracy:** Where multi-azimuth wall bounce shifts lighting direction significantly (Shackleton `180°` reversal, Shoemaker `57°` spread), 3D radiosity decisively beats the frozen-LOLA 2D albedo baseline; in single-azimuth clusters (Faustini), 2D albedo can partially memorize single-sided shading—quantifying a clear observability criterion ($\ge 90^\circ$ bounce-azimuth span) for future ShadowCam DEM campaigns.
- **Isotropic 1-Bounce Generalizes Better Than High-Capacity Anisotropic Residuals:** Extended rough crater walls act like smooth integrated emitters; adding per-view directional residual parameters slightly overfits when $N_{\text{train}} \le 4$ (`0.779` vs `0.761`).
- **Reiner Gamma Magnetic Swirl Disentanglement:** Joint multi-resolution height + albedo cuts height RMSE by **88.7%** (`2.665 m` constant-albedo SFS $\to$ **`0.300 m`** LunarSFS vs. NASA 5 m stereo DTM; `26.11 dB` calibrated relight PSNR).
- **Artemis III Connecting Ridge Reconnaissance:** Certifies a `100%` sunlit Peak-of-Eternal-Light landing pad (`+2σ` slope `2.2°`) with a `1,009 m` rover traverse along the ridge spine to an official NASA `LPSR` cold-trap crater.

### Reproducing All Paper Experiments
```bash
pip install -e ".[dev,geospatial]"
python scripts/run_multisite_psr_benchmark.py   # 3-crater ShadowCam PSR benchmark & figures
python scripts/run_reiner_gamma_ablation.py     # Reiner Gamma albedo-vs-topography ablation
python scripts/run_artemis3_recon.py            # Artemis III Connecting Ridge reconnaissance
```
