# LunarSFS-Bench v1.0 — Multi-Seed Benchmark & Ablation Tables

- **Track 1 (NAC-SFS)**: `22` train / `8` val / `12` strictly unseen test stacks across 12 NASA LROC `SDPPHO+NAC_DTM` sites (test sites: `apollo11, king_crater, reiner_gamma`), evaluated across `3` seeds (`[42, 123, 2026]`).

## Table 1 — Main 6-Family Benchmark on Strictly Unseen Real NASA Sites (Mean ± Std over 3 Seeds)

| Method | Height RMSE ↓ (m) | Normal MAE ↓ (°) | Micro-Topo `HF r` ↑ | Relight PSNR ↑ (dB) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Coarse Prior (LOLA-scale)** | `0.241 ± 0.000` | `1.28 ± 0.00` | `0.000 ± 0.000` | `28.37 ± 0.00` | `0.00s` |
| **2. Frankot-Chellappa PS** | `0.404 ± 0.000` | `5.23 ± 0.00` | `0.184 ± 0.000` | `16.47 ± 0.00` | `0.01s` |
| **3. Diff. Physics SFS (Lunar-Lambert)** | `0.296 ± 0.000` | `4.12 ± 0.00` | `0.273 ± 0.000` | `30.02 ± 0.00` | `0.89s` |
| **4. Diff. Physics SFS (Hapke BRDF)** | `0.309 ± 0.000` | `4.75 ± 0.00` | `0.258 ± 0.000` | `28.48 ± 0.00` | `0.96s` |
| **5. Coordinate INR (BARF MLP)** | `0.216 ± 0.003` | `2.00 ± 0.24` | `0.458 ± 0.017` | `31.69 ± 0.87` | `1.53s` |
| **6. Supervised ResUNet (DTM GT)** | `0.216 ± 0.006` | `1.30 ± 0.06` | `0.419 ± 0.070` | `28.76 ± 0.85` | `0.01s` |
| **7. Attention-PS Transformer (Self-Sup)** | `0.238 ± 0.002` | `1.35 ± 0.04` | `0.116 ± 0.062` | `36.69 ± 1.00` | `0.01s` |
| **8. SolarConditionedUNet (Self-Sup, 0-GT)** | `0.233 ± 0.002` | `1.46 ± 0.03` | `0.199 ± 0.011` | `37.56 ± 1.90` | `0.00s` |
| **9. LunarSFS-Hybrid (Self-Sup + 45-step BARF-INR)** | `0.222 ± 0.002` | `1.58 ± 0.04` | `0.373 ± 0.054` | `35.92 ± 0.41` | `0.48s` |

## Table 2 — Per-Site Zero-Shot Test Breakdown (`LunarSFS-Hybrid`)

| Held-Out Unseen NASA Site | Height RMSE (m) | Normal MAE (°) | `HF r` | Relight PSNR (dB) |
| :--- | :---: | :---: | :---: | :---: |
| `apollo11` | `0.194` | `2.07°` | `0.220` | `38.38` |
| `king_crater` | `0.236` | `1.57°` | `0.524` | `37.51` |
| `reiner_gamma` | `0.235` | `1.10°` | `0.375` | `31.88` |

## Table 3 — Physics & Alignment Ablation Matrix

| Variant | Height RMSE ↓ (m) | Normal MAE ↓ (°) | `HF r` ↑ | Relight PSNR ↑ (dB) |
| :--- | :---: | :---: | :---: | :---: |
| Lambertian + Self-Align | `0.279` | `3.90°` | `0.293` | `29.00` |
| Lunar-Lambert (No Align) | `0.267` | `3.71°` | `0.263` | `34.53` |
| Lunar-Lambert + Self-Align | `0.296` | `4.12°` | `0.273` | `30.02` |
| Hapke BRDF (No Align) | `0.286` | `4.47°` | `0.290` | `33.12` |
| Hapke BRDF + Self-Align | `0.309` | `4.75°` | `0.258` | `28.48` |

## Table 4 — Input View Scaling (`K=1` Single-Image → `K=6` Multi-View RMSE in meters)

| Neural Architecture | `K=1` (Single-Image) | `K=2` | `K=4` | `K=6` |
| :--- | :---: | :---: | :---: | :---: |
| **Supervised ResUNet** | `0.222 m` | `0.218 m` | `0.216 m` | `0.216 m` |
| **Attention-PS Transformer** | `0.239 m` | `0.244 m` | `0.240 m` | `0.238 m` |
| **SolarConditionedUNet (Self-Sup)** | `0.238 m` | `0.249 m` | `0.236 m` | `0.233 m` |

## Table 5 — Track 2 Real KPLO ShadowCam PSR Failure Detection (`n=8` Permanently Shadowed Craters)

- **Spearman `ρ(mean σ_z, ΔHF r)` = `-0.929`** · **Epistemic Failure-Detection AUROC = `1.000`**

| South Pole PSR Crater | LOLA `HF r` | 1+2-Bounce `HF r` | `ΔHF r` | Epistemic `σ_z` (m) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nobile Rim 2 PSR** | `0.225` | `0.824` | `+0.599` | **`0.23 m`** | ✓ Improved |
| **Shackleton Floor** | `0.587` | `0.792` | `+0.204` | **`0.37 m`** | ✓ Improved |
| **Haworth PSR** | `0.218` | `0.710` | `+0.492` | **`0.38 m`** | ✓ Improved |
| **Nobile Rim 1 PSR** | `0.080` | `0.324` | `+0.244` | **`0.42 m`** | ✓ Improved |
| **Connecting Ridge PSR** | `0.339` | `0.384` | `+0.045` | **`0.44 m`** | ✓ Improved |
| **De Gerlache Kocher PSR** | `0.054` | `0.095` | `+0.041` | **`0.47 m`** | ✓ Improved |
| **De Gerlache Rim 1 PSR** | `-0.067` | `-0.126` | `-0.059` | **`0.74 m`** | ⚠ Degraded (Flagged by high σ_z) |
| **Amundsen Rim PSR** | `0.335` | `0.241` | `-0.094` | **`0.79 m`** | ⚠ Degraded (Flagged by high σ_z) |

## Table 6 — Multi-World Planetary Foundation Transfer (Moon-Only vs. 7-World Joint Self-Supervised, Mean ± Std over 3 Seeds)

All models are `SolarConditionedUNet` (`1.03M` params) trained **100% self-supervised (0-GT)** on either Moon LROC NAC only (`22` stacks) or a mixture with `24` real DEM-backed orbital tiles from 6 other Solar System worlds (`Mars`, `Mercury`, `1 Ceres`, `4 Vesta`, `Phobos`, `Charon`), evaluated zero-shot on strictly held-out sites plus a **100% unseen world (Enceladus)**.

| Training Regime | Moon Unseen NAC RMSE ↓ / PSNR ↑ | Mars (Jezero+Gale) RMSE ↓ / PSNR ↑ | Mercury (Caloris+Prokofiev) RMSE ↓ / PSNR ↑ | Enceladus (**Unseen World**) RMSE ↓ / PSNR ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Moon-Only (`100 / 0`)** | `0.233 ± 0.002 m` / `36.82 dB` | `25.28 ± 4.28 m` / `24.15 dB` | `22.89 ± 7.71 m` / `16.27 dB` | `51.12 ± 1.39 m` / `28.30 dB` |
| **Multi-World Balanced (`70 / 30`)** | `0.233 ± 0.003 m` / `35.54 dB` | `24.22 ± 2.20 m` / `26.90 dB` | `15.51 ± 2.51 m` / `22.30 dB` | `50.17 ± 0.74 m` / `31.78 dB` |
| **Multi-World Equal (`50 / 50`)** | **`0.235 ± 0.002 m` / `35.90 dB`** | **`22.97 ± 2.56 m` / `27.10 dB`** | **`13.13 ± 3.87 m` / `26.46 dB`** | **`49.05 ± 0.28 m` / `34.17 dB`** |

*Takeaway*: Joint multi-world self-supervised training causes negligible negative transfer on high-resolution Moon NAC (`<2 mm`), while slashing zero-shot RMSE by **`-42.6%`** on unseen Mercury sites (`+10.19 dB` Relight PSNR), **`-9.1%`** on Mars (`+2.95 dB`), and improving zero-shot photometric relighting by **`+5.87 dB`** (`-4.1%` RMSE, `5×` lower seed variance) on **Enceladus** — a world never seen during training.
