# LunarSFS v0.2.0 — Public Launch Kit

Ready-to-paste showcase posts for **Show HN**, **r/MachineLearning**, **r/space / Planetary Science**, and **X / Bluesky**.

---

## 1. Show HN

**Title:** `Show HN: LunarSFS – Turning real NASA Moon shadows into 3D on Apple Silicon`

**URL:** `https://orchardbirds.github.io/lunarsfs/`

**First Comment:**
> Hi HN! I built **LunarSFS**, an open-source PyTorch toolkit (Apple Silicon MPS / CUDA / CPU) for differentiable lunar photometric stereo and 3D reconstruction straight from real NASA spacecraft data—no heavy USGS ISIS setup required.
>
> **What’s live in the browser demo (zero-dependency WebGL2, runs locally on your GPU):**
> - **Shackleton Crater PSR (Real NASA/KARI ShadowCam, 2.0 m/px):** Reconstructed *inside* 100% permanent shadow using two-scale 1+2-bounce crater-wall radiosity from Shackleton's +4.5 km sunlit rim walls (unseen real ShadowCam high-frequency correlation `0.587 → 0.792`, `+34.9%` over NASA LOLA 10 m/px).
> - **Apollo 17 & Apollo 11 (Real NASA LROC NAC, 1.4 m & 0.40 m/px):** Click the gold pins to inspect the 1972 *Challenger* and 1969 *Eagle* Lunar Module descent stages casting real-time ray-marched shadows in 3D.
> - **Artemis III Connecting Ridge (Real NASA PGDA LOLA + LPSR):** Toggle **☀ Lunar Day Vis %** to watch the *Peak of Eternal Light* ridge glow at 100% solar visibility while an uncertainty-aware A\* rover path routes straight into an official permanently shadowed cold-trap crater.
> - **Reiner Gamma Magnetic Swirl:** Proves joint height + albedo disentanglement eliminates classic SFS swirl-hill hallucinations (`2.66 m → 0.30 m` RMSE, `-88.7%`).
>
> **Engineering & Science Highlights:**
> - Streams real NASA PDS Cloud LROC `NAC_PHO`, KPLO ShadowCam COGs, and PGDA LOLA DEMs via a single CLI: `lunarsfs reconstruct --lat 20.1908 --lon 30.7717`.
> - Validated across three 100%-PSR South Pole craters (*Shackleton, Faustini, Shoemaker*) and **607 raw individual NASA LRO LOLA laser footprints**, with Epistemic Physics-Perturbed UQ improving 2σ coverage from `43.6% → 97.7%` on ground truth (metric depth-scale slope `1.042`).
>
> Repo (MIT): https://github.com/orchardbirds/lunarsfs
> Technical paper PDF + LaTeX: https://github.com/orchardbirds/lunarsfs/tree/main/paper
> Zero-setup Colab notebook: https://colab.research.google.com/github/orchardbirds/lunarsfs/blob/main/notebooks/quickstart.ipynb
>
> Happy to answer questions on lunar radiosity, differentiable ray-marched shadows, or NASA PDS streaming!

---

## 2. r/MachineLearning (`[P]` Project)

**Title:** `[P] LunarSFS: Differentiable 1+2-Bounce Crater-Wall Radiosity & Self-Calibrating Photometric Stereo on Real NASA ShadowCam PSR Data (PyTorch + Live 3D WebGL2 Demo)`

**Body:**
> We open-sourced **LunarSFS** (MIT, PyTorch MPS/CUDA/CPU) for sub-meter 3D lunar reconstruction from real NASA orbital imagery—including **100% permanently shadowed polar craters** where direct sunlight never hits the ground.
>
> - **Live 3D WebGL2 Demo (6 real sites + A\* Rover Planner + Solar Visibility):** https://orchardbirds.github.io/lunarsfs/
> - **Code + LaTeX Paper + Colab:** https://github.com/orchardbirds/lunarsfs
>
> **Core ML / Differentiable Physics Components:**
> 1. **Differentiable McEwen Lunar–Lambert BRDF + Soft Horizon Ray-Marched Shadows:** Backpropagates through cast shadow lengths directly into a coarse-to-fine multi-resolution height + albedo pyramid.
> 2. **Two-Scale 1+2-Bounce Crater-Wall Radiosity (32–68 km macro LOLA → 2 m/px ShadowCam floor):** Ray-marches grazing polar sunlight across full crater rims + wall-to-wall inter-reflections so secondary bounce light illuminates dark PSR floors from rotating wall azimuths. Across **Shackleton, Faustini, and Shoemaker** (all 100% NASA LPSR), unseen real ShadowCam `HF r` jumps from `0.58 → 0.78` (`0.587 → 0.792`, `+34.9%` on Shackleton).
> 3. **LOLA-Anchored FFT + Sub-Pixel Differentiable Alignment:** Snaps uncontrolled orbital strips (10–28 px raw offset) to sub-pixel agreement.
> 4. **Epistemic Physics-Perturbed Ensemble UQ:** Perturbing wall albedo, multi-bounce ambient fraction, and LOLA prior tracks alongside Dirichlet view weights fixes overconfident bootstrap error bars (`9.6% → 60.6%` vs. 249 raw NASA LOLA laser shots in Shackleton; `43.6% → 97.7%` on synthetic truth with metric depth-scale slope `1.042`).
> 5. **Reiner Gamma Albedo Disentanglement:** Cuts height RMSE by **88.7%** (`2.665 m → 0.300 m`) vs. constant-albedo SFS.

---

## 3. X / Bluesky Short Thread

1. **Post 1:**
   > Turning real NASA Moon shadows into 3D — right on a Mac M3 (and in your browser at 60 FPS).
   >
   > Meet **LunarSFS**: open-source PyTorch differentiable photometric stereo + crater-wall radiosity for real NASA LROC & ShadowCam data.
   >
   > Try the live 3D WebGL2 demo (orbit Apollo 17's *Challenger* LM, Shackleton's pitch-black PSR floor, and plan an Artemis III rover route):
   > https://orchardbirds.github.io/lunarsfs/

2. **Post 2:**
   > Inside Shackleton Crater's Permanently Shadowed Region (-89.67°S), direct sunlight NEVER hits the floor.
   >
   > By ray-marching 1+2-bounce sunlight off Shackleton's +4.5 km sunlit rim walls onto real NASA/KARI ShadowCam strips, LunarSFS recovers 2 m/px 3D floor craters invisible in NASA LOLA (`HF r: 0.59 → 0.79`, validated across 3 polar PSR craters & 607 raw LOLA laser shots).

3. **Post 3:**
   > Everything is MIT-licensed with a 1-command CLI for any Moon coordinate (`lunarsfs reconstruct --lat ... --lon ...`), Colab notebook, and full technical paper:
   > https://github.com/orchardbirds/lunarsfs

---

## 4. Publishing to PyPI (1-Minute One-Time Setup)

1. Visit https://pypi.org/manage/account/publishing/
2. Under **Add a new pending publisher**, enter:
   - **PyPI Project Name:** `lunarsfs`
   - **Owner:** `orchardbirds`
   - **Repository name:** `lunarsfs`
   - **Workflow name:** `publish.yml`
   - **Environment name:** `pypi`
3. Re-run the `Publish to PyPI` workflow on GitHub Actions (or publish the next GitHub Release) — `pip install lunarsfs` will go live globally!
