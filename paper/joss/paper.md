---
title: 'LunarSFS: A Differentiable PyTorch Toolkit for Sub-Meter Lunar Photometric Stereo, ShadowCam PSR Radiosity, and Artemis Mission Analysis'
tags:
  - Python
  - PyTorch
  - planetary science
  - lunar topography
  - shape from shading
  - photometric stereo
  - ShadowCam
  - Artemis
authors:
  - name: Daniel Timbrell
    affiliation: 1
affiliations:
  - name: Independent Researcher, LunarSFS Project
    index: 1
date: 28 December 2026
bibliography: paper.bib
---

# Summary

`LunarSFS` is an open-source, pure-Python PyTorch framework (`pip install lunarsfs`) for sub-meter 3D lunar topography reconstruction, secondary-illumination crater-wall radiosity inside Permanently Shadowed Regions (PSRs), sub-meter volatile cold-trap thermophysics, and uncertainty-aware Artemis landing and rover traverse analysis. Running natively on Apple Silicon (`MPS`), CUDA GPUs, and CPUs without heavy legacy photogrammetry dependencies (such as USGS ISIS), `LunarSFS` streams calibrated multi-illumination orbital imagery directly from NASA's AWS Cloud Planetary Data System (LRO LROC NAC), NASA/KARI KPLO ShadowCam Cloud-Optimized GeoTIFFs, and NASA PGDA South Pole LOLA DEMs, exporting GIS-ready GeoTIFFs, binary glTF 2.0 (`.glb`) 3D meshes, and interactive browser-based WebGL2 mission viewers.

# Statement of Need

Safe robotic and human surface exploration of the lunar South Pole under NASA's Artemis program requires meter-scale elevation models to certify $<10^\circ$ landing pads, detect sub-meter boulders, plan power- and communications-feasible rover traverses, and locate exposed surface water-ice cold traps ($T_{\max} < 110\text{ K}$) inside Permanently Shadowed Regions [@paige2010diviner; @smith2010lola]. While stereo photogrammetry and shape-from-shading (SFS) suites such as NASA's Ames Stereo Pipeline [@alexandrov2018asp] produce high-quality planetary DEMs on sunlit terrain, four gaps remain for planetary researchers and mission planners:

1. **Permanently Shadowed Regions (PSRs):** Direct-sunlight SFS is physically blind inside polar craters where solar rays never reach the floor. KPLO ShadowCam [@robinson2023shadowcam] captures 2 m/px PSR floor imagery illuminated solely by secondary bounce light off sunlit upper crater walls, requiring coupled two-scale crater-wall radiosity and robust registration of uncontrolled strips with 10--28 px pointing offsets.
2. **Epistemic Uncertainty Quantification:** Standard SFS tools output point-estimate DEMs without per-pixel elevation error bars $\sigma_z(x,y)$ needed for conservative $+2\sigma$ landing hazard certification.
3. **Coupled Thermophysics & Mission Engineering:** Translating sub-meter reconstructed topography directly into radiative equilibrium surface temperatures (shortwave + warm-wall thermal IR), Hertz--Knudsen $\mathrm{H_2O}$ sublimation rates, Direct-to-Earth (DTE) radio line-of-sight visibility, and battery-constrained rover path planning typically requires stitching disparate proprietary tools.
4. **Accessible ML & Differentiable Rendering:** Researchers exploring physics-informed neural priors, differentiable Hapke photometry [@hapke2012theory], or amortized single-image reconstruction need a lightweight, hackable PyTorch codebase installable in one command.

`LunarSFS` bridges these gaps in a unified, modular, tested (25 automated tests) Python package with both a one-line coordinate CLI (`lunarsfs reconstruct --lat ... --lon ...`) and a local web studio (`lunarsfs app`).

# Software Architecture and Key Capabilities

`LunarSFS` is organized into five clean subpackages:

- **Differentiable Lunar Physics (`lunarsfs.physics`):** Vectorized `(East, North, Up)` normals, McEwen Lunar-Lambert [@mcewen1991photometric] and full Hapke (1981/2012) [@hapke1981bidirectional; @hapke2012theory] BRDFs, soft horizon-angle ray-marched cast shadows, 1- and 2-bounce crater-wall radiosity (`radiosity.py`, `shadowcam_psr.py`), pure-Python Cassini 3rd-Law lunar solar ephemeris, and coupled IR+SW thermal equilibrium, Hertz--Knudsen water-ice sublimation [@schorghofer2007subsurface], and optical-libration Earth DTE visibility (`thermal.py`).
- **Terrain Models, Self-Calibration & Neural Priors (`lunarsfs.models`):** Coarse-to-fine multi-resolution height/albedo pyramids (`MultiResHeightAlbedoGrid`), BARF-annealed Fourier coordinate MLPs (`FourierINR`), differentiable per-orbit spatial/radiometric alignment with off-nadir 3D relief parallax (`alignment.py`), Epistemic Physics-Perturbed ensemble UQ (`uncertainty.py`), and a 100\% self-supervised permutation-invariant `SolarConditionedUNet` (`neural_prior.py`) supporting zero-shot single-image ($K=1$) and multi-view inference plus $5\times$-faster hybrid physics refinement.
- **Zero-ISIS NASA Data Streamers (`lunarsfs.data`):** Polite HTTP Range streamers for any lunar coordinate via NASA Cloud PDS LROC `NAC_PHO`, KPLO ShadowCam COGs, NASA PGDA South Pole LOLA/LPSR rasters, and NASA ODE raw LOLA RDR laser footprints.
- **Artemis Hazard Analysis & Export (`lunarsfs.analysis`, `export.py`):** Conservative $+2\sigma$ landing-pad certification, boulder/protrusion cataloging, GeoTIFF/glTF/OBJ exporters, and Hann-windowed kilometer-scale tiling (`tiling.py`).
- **Interactive 3D WebGL2 Viewer & Studio (`viewer.py`, `webapp.py`):** Generates zero-dependency standalone HTML/WebGL2 3D viewers featuring live GPU relighting, a draggable 3D Before/After Split-Screen Wipe (`NASA LOLA Prior | LunarSFS 3D`), cryogenic Ice Cold-Trap and Earth DTE layers, and an uncertainty-aware A* Artemis rover simulator (modeling VIPER/LTV battery SoC, thermal cold-soak, and Earth comms).

# Real Spacecraft Validation

`LunarSFS` has been validated extensively on real NASA orbital datasets (full technical manuscript in `paper/lunarsfs_psr_paper.pdf` and live 7-site interactive demo at [https://orchardbirds.github.io/lunarsfs/](https://orchardbirds.github.io/lunarsfs/)):

- **Three-Crater Real ShadowCam PSR Benchmark & 1 km Mosaic:** Across 100\% permanently shadowed floors of Shackleton, Faustini, and Shoemaker craters, two-scale macro-wall radiosity improves held-out unseen ShadowCam high-frequency correlation ($\mathrm{HF}\,r$) from `0.568` (LOLA 10 m/px) to `0.779` (`+37.0\%`; `0.792` in Shackleton with 1+2-bounce). A seamless 9-tile `1 km x 1 km` Shackleton mosaic boosts unseen $\mathrm{HF}\,r$ from `0.380` to `0.730` (`+92.2\%`).
- **Raw NASA LOLA RDR Laser Footprint Validation:** Across 607 strict interior raw LOLA RDR laser footprints, Epistemic Physics-Perturbed UQ improves empirical $2\sigma$ elevation coverage by `3.3x--6.3x` over data-only bootstrap ensembles (`97.7\%` on synthetic truth vs. `95.4\%` Gaussian target).
- **Sub-Meter Water-Ice Cold-Traps & Diviner Consistency:** Coupled IR+SW thermal modeling predicts Shackleton 1 km floor peak summer temperatures of `70.9 K` (`53.3--87.7 K`, `100\%` surface $\mathrm{H_2O}$ cold traps, IR/SW heating ratio `7.9x`), matching NASA LRO Diviner observations [@paige2010diviner; @williams2019seasonal] while resolving `8.9\%` fresh micro-crater cold pockets $>2\text{ K}$ colder than LOLA predicts.
- **Sunlit LROC NAC Benchmarks & Zero-Shot Neural Prior:** Joint height--albedo disentanglement cuts Reiner Gamma magnetic swirl RMSE by `88.7\%` (`2.665 m -> 0.300 m`); differentiable Hapke BRDF lifts Apollo 17 relighting by `+2.53 dB` (`20.41 -> 22.94 dB`); off-nadir 3D parallax cuts steep-crater RMSE by `-37.4\%`; and `SolarConditionedUNet` (trained with zero ground-truth DEMs) reconstructs unseen real Apollo 11 (*Eagle* LM) in `90--179 ms` and accelerates hybrid physics SFS by `5.0x` (`30.07 dB` vs. `29.98 dB` 180-step scratch).

# Acknowledgements

This work relies on open planetary data archives provided by the NASA Lunar Reconnaissance Orbiter (LROC and LOLA) teams, the Arizona State University / KARI KPLO ShadowCam team, NASA Planetary Data System (PDS) Cloud Services, and NASA GSFC Planetary Geodesy Data Archive (PGDA).

# References
