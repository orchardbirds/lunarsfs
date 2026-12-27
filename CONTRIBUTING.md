# Contributing to LunarSFS

Thank you for your interest in contributing to **LunarSFS**! Whether you're a planetary scientist, ML engineer, or graphics developer, contributions are welcome.

## Development Setup

```bash
git clone https://github.com/orchardbirds/lunarsfs.git
cd lunarsfs
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,geospatial]"
pytest -v
```

## Areas Where Contributions Are Especially Welcome
- **Reflectance Physics:** Full differentiable Hapke BRDF (coherent backscatter opposition surge, macroscopic roughness $\bar{\theta}$).
- **3D Representations:** True 3D Neural SDF (NeuS) or relightable 3D Gaussian Splatting for overhanging lunar pits and lava-tube skylights.
- **Data Loaders:** Chandrayaan-2 OHRC / ShadowCam PDS4 polar PSR loaders and direct LOLA RDR altimetry track validation.
- **Benchmarks:** Head-to-head quantitative comparisons against classical NASA Ames Stereo Pipeline `sfs`.

## Pull Request Checklist
1. Ensure all unit tests pass (`pytest -v`).
2. Keep physics tensors `float32`-clean so Apple Silicon (`mps`), CUDA, and CPU remain first-class targets.
3. Add a focused test in `tests/` for any new physics layer, model, or data loader.
