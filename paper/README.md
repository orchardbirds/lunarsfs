# Publications & Preprint Package — LunarSFS

This directory contains the complete technical preprint, arXiv upload bundle, and Journal of Open Source Software (JOSS) manuscript for **LunarSFS**.

## Artifacts

| Artifact | Path | Purpose |
| :--- | :--- | :--- |
| **Compiled Preprint PDF** | [`lunarsfs_psr_paper.pdf`](lunarsfs_psr_paper.pdf) | Full 2-column LaTeX preprint with all 7 figures, 4 tables & 12 references |
| **LaTeX Source** | [`lunarsfs_psr_paper.tex`](lunarsfs_psr_paper.tex) | Compiles cleanly via `tectonic` or `pdflatex` |
| **arXiv Upload Tarball** | [`lunarsfs_arxiv_bundle.tar.gz`](lunarsfs_arxiv_bundle.tar.gz) | Self-contained `.tar.gz` (`lunarsfs_psr_paper.tex` + `figures/*.png`) ready for `arxiv.org/submit` |
| **JOSS Manuscript** | [`joss/paper.md`](joss/paper.md) + [`joss/paper.bib`](joss/paper.bib) | Ready for submission to the *Journal of Open Source Software* (`openjournals/joss-reviews`) |
| **Citation Metadata** | [`../CITATION.cff`](../CITATION.cff) | GitHub native "Cite this repository" CFF 1.2.0 metadata |

---

## Summary of Validated Real NASA Results

1. **Three-Crater ShadowCam PSR Benchmark (100% Permanent Shadow):** Held-out unseen ShadowCam `HF r` improves from `0.568` (NASA LOLA) to **`0.779` (`+37.0%`)** across Shackleton, Faustini, and Shoemaker (`0.792` in Shackleton with full-diameter 32 km 1+2-bounce radiosity).
2. **607 Raw NASA LRO LOLA RDR Laser Footprints & Epistemic UQ:** Epistemic Physics-Perturbed UQ improves empirical $2\sigma$ footprint coverage **`3.3×–6.3×`** over data-only bootstrap UQ (`97.7%` on Shackleton-scale truth vs. `95.4%` Gaussian target; unbiased depth-scale slope **`1.042`**).
3. **1 km × 1 km Shackleton PSR 9-Tile Mosaic:** Spatially varying 1+2-bounce radiosity + Epistemic UQ lifts unseen ShadowCam `HF r` from `0.380` to **`0.730` (`+92.2%`)** (`σ_z = 0.31 m`, `66.9%` safe `<10°` landing area).
4. **Sub-Meter Water-Ice Cold-Traps & Earth DTE Comms:** Coupled shortwave + warm-wall thermal IR equilibrium predicts Shackleton 1 km floor `T_max = 70.9 K` (`53.3–87.7 K`, `IR/SW = 7.9×`, `100.0%` surface $\text{H}_2\text{O}$ cold traps), matching published NASA LRO Diviner bounds while resolving `8.9%` fresh micro-crater cold pockets `>2 K` colder than LOLA (`-15.3 K` max shift). Artemis III Connecting Ridge achieves **`42.9%` peak Earth DTE** next to a `48.6 K` LPSR cold trap.
5. **Hapke BRDF & Off-Nadir 3D Parallax:** Differentiable Hapke BRDF lifts Apollo 17 relighting **`+2.53 dB`** (`20.41 → 22.94 dB`); off-nadir 3D parallax cuts steep-crater RMSE **`-37.4%`** at `±18°`.
6. **Self-Supervised Physics-Informed Neural Prior (`SolarConditionedUNet`):** Trained 100% self-supervised (zero ground-truth DTM!) in `26.6 s`; zero-shot single-image (`K=1`) inference recovers unseen real NASA Apollo 11 (*Eagle* LM & 12 m craters) in **`90 ms`**, and Hybrid Neural + 35 Physics Steps beats 180-step scratch SFS (`30.07 dB` vs. `29.98 dB`) **`5.0×` faster**.

---

## Reproducing All Paper Experiments

```bash
pip install lunarsfs
# Or from source with dev + geospatial extras:
pip install -e ".[dev,geospatial]"

python scripts/run_multisite_psr_benchmark.py   # 3-crater ShadowCam PSR benchmark
python scripts/run_rigor_study.py               # Full-diameter 1+2-bounce, LOLA RDR & Epistemic UQ
python scripts/run_shackleton_1km_mosaic.py     # 1 km x 1 km Shackleton 9-tile PSR mosaic
python scripts/run_thermal_coldtrap_study.py    # Sub-meter thermal equilibrium, cold traps & DTE
python scripts/run_hapke_parallax_benchmark.py  # Differentiable Hapke BRDF & off-nadir 3D parallax
python scripts/run_reiner_gamma_ablation.py     # Reiner Gamma swirl disentanglement
python scripts/run_artemis3_recon.py            # Artemis III Connecting Ridge reconnaissance
python scripts/run_neural_prior_study.py        # Self-supervised SolarConditionedUNet benchmark
```

## Recompiling the PDF & arXiv Bundle

```bash
cd paper
tectonic lunarsfs_psr_paper.tex
tar -czf lunarsfs_arxiv_bundle.tar.gz lunarsfs_psr_paper.tex figures/*.png
```
