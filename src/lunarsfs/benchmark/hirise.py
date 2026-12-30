"""Real 1.0 m/px NASA Mars Reconnaissance Orbiter (MRO) HiRISE Stereo SFS Benchmark Track.

Streams official NASA/USGS Astrogeology S3 Cloud-Optimized GeoTIFFs (HTTP range reads)
for the two flagship NASA Mars rover sites:
  1. Jezero Crater (Mars 2020 Perseverance TRN 1.0 m/px DTM + 0.25 m/px Orthomosaic)
  2. Gale Crater (MSL Curiosity 1.0 m/px DEM Mosaic v3 + 0.25 m/px Orthophoto Mosaic v3)

Provides `fetch_mars_hirise_benchmark(...)` and `MarsHiRISEBenchDataset` for strict
zero-shot cross-planet meter-scale SFS evaluation (Moon -> Mars at 1.0 m/px!).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
import torch
from torch.utils.data import Dataset

from lunarsfs.models.neural_prior import _gaussian_blur_2d
from lunarsfs.physics.normals import height_to_normals


@dataclass(frozen=True)
class MarsHiRISESiteSpec:
    site_key: str
    title: str
    mission: str
    geology: str
    dtm_url: str
    ortho_url: str
    # Fractional (fx, fy) offsets inside the valid DTM bounding box to sample diverse terrain
    sample_fracs: tuple[tuple[float, float], ...]


MARS_HIRISE_SITES: tuple[MarsHiRISESiteSpec, ...] = (
    MarsHiRISESiteSpec(
        site_key="mars_jezero_perseverance",
        title="Jezero Crater — Perseverance Delta & Floor",
        mission="Mars 2020 Perseverance",
        geology="Fluvial Delta & Mafic Floor",
        dtm_url="https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/mars2020_trn/HiRISE/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif",
        ortho_url="https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/mars2020_trn/HiRISE/JEZ_hirise_soc_006_orthoMosaic_25cm_Eqc_latTs0_lon0_first.tif",
        sample_fracs=((0.35, 0.45), (0.42, 0.52), (0.50, 0.46), (0.58, 0.55), (0.45, 0.38), (0.54, 0.60)),
    ),
    MarsHiRISESiteSpec(
        site_key="mars_gale_curiosity",
        title="Gale Crater — Curiosity & Mt. Sharp Foothills",
        mission="MSL Curiosity",
        geology="Layered Sedimentary Mounds & Craters",
        dtm_url="https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars/MSL/MSL_Gale_DEM_Mosaic_1m_v3.tif",
        ortho_url="https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars/MSL/MSL_Gale_Orthophoto_Mosaic_25cm_v3.tif",
        sample_fracs=((0.45, 0.45), (0.52, 0.50), (0.40, 0.58), (0.56, 0.40), (0.48, 0.64), (0.60, 0.54)),
    ),
)


def _estimate_macro_sun_vector(prior_dem: np.ndarray, img_norm: np.ndarray, pixel_scale: float = 1.0) -> np.ndarray:
    """Estimate MRO afternoon solar vector using ONLY low-pass (>=16 m) prior slopes (zero HF GT leakage)."""
    H, W = prior_dem.shape
    t_prior = torch.from_numpy(prior_dem.astype(np.float32))
    sig = min(min(H, W) / 7.0, max(4.0, 10.0 / pixel_scale))
    t_img_lp = _gaussian_blur_2d(torch.from_numpy(img_norm.astype(np.float32)), sigma_px=sig)
    n_lp = height_to_normals(t_prior, pixel_scale=pixel_scale).numpy()  # (H, W, 3)

    # Crop 10px margin to ignore edge effects
    m = 10
    nx = n_lp[m:-m, m:-m, 0].reshape(-1)
    ny = n_lp[m:-m, m:-m, 1].reshape(-1)
    nz = n_lp[m:-m, m:-m, 2].reshape(-1)
    y = t_img_lp.numpy()[m:-m, m:-m].reshape(-1)
    y = y - float(np.mean(y))
    y_std = float(np.std(y)) + 1e-6

    # Grid search solar azimuth (0..355 deg) & MRO sun-synchronous elevation (30..58 deg)
    best_r = -2.0
    best_sv = np.array([-0.68, -0.18, 0.71], dtype=np.float32)  # typical 3 PM WSW MRO Sun
    for el_deg in (32.0, 38.0, 44.0, 50.0, 56.0):
        el = math.radians(el_deg)
        ce, se = math.cos(el), math.sin(el)
        for az_deg in range(0, 360, 5):
            az = math.radians(az_deg)
            sx, sy, sz = ce * math.sin(az), ce * math.cos(az), se
            pred = np.clip(nx * sx + ny * sy + nz * sz, 0.0, 1.0)
            p = pred - float(np.mean(pred))
            r = float(np.dot(p, y) / ((float(np.std(p)) + 1e-6) * y_std * len(y)))
            if r > best_r:
                best_r = r
                best_sv = np.array([sx, sy, sz], dtype=np.float32)
    best_sv = best_sv / (float(np.linalg.norm(best_sv)) + 1e-8)
    return best_sv.astype(np.float32)


def fetch_mars_hirise_benchmark(
    out_dir: str | Path = "data/lunarsfs_bench_mars_hirise",
    patches_per_site: int = 4,
    size_px: int = 128,
    prior_blur_m: float = 16.0,
) -> dict[str, Any]:
    """Stream real 1.0 m/px NASA Mars HiRISE stereo DTMs + 0.25 m/px orthophotos into `.npz` stacks."""
    out = Path(out_dir)
    patches_dir = out / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    gdal_env = dict(
        GDAL_HTTP_VERSION="1.1",
        CPL_VSIL_CURL_USE_HEAD="NO",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="30",
    )

    records: list[dict[str, Any]] = []
    with rasterio.Env(**gdal_env):
        for spec in MARS_HIRISE_SITES:
            with rasterio.open(spec.dtm_url) as dtm_ds, rasterio.open(spec.ortho_url) as ort_ds:
                # Overlap bounds between DTM and Ortho
                left = max(dtm_ds.bounds.left, ort_ds.bounds.left) + size_px * 2.0
                right = min(dtm_ds.bounds.right, ort_ds.bounds.right) - size_px * 2.0
                bottom = max(dtm_ds.bounds.bottom, ort_ds.bounds.bottom) + size_px * 2.0
                top = min(dtm_ds.bounds.top, ort_ds.bounds.top) - size_px * 2.0
                nodata_d = dtm_ds.nodata

                collected = 0
                for idx, (fx, fy) in enumerate(spec.sample_fracs):
                    if collected >= patches_per_site:
                        break
                    cx = left + fx * (right - left)
                    cy = bottom + fy * (top - bottom)
                    half = size_px * 0.5  # 1.0 m/px -> size_px meters
                    win_d = from_bounds(cx - half, cy - half, cx + half, cy + half, dtm_ds.transform)
                    win_o = from_bounds(cx - half, cy - half, cx + half, cy + half, ort_ds.transform)

                    dem = dtm_ds.read(1, window=win_d, out_shape=(size_px, size_px), resampling=Resampling.bilinear).astype(np.float32)
                    img_raw = ort_ds.read(1, window=win_o, out_shape=(size_px, size_px), resampling=Resampling.average).astype(np.float32)

                    # Validate zero nodata holes and non-trivial relief (> 2.5 m)
                    if not np.all(np.isfinite(dem)):
                        continue
                    if nodata_d is not None and np.any(np.abs(dem - float(nodata_d)) < 1.0):
                        continue
                    if float(np.min(dem)) < -15000.0 or float(np.max(dem)) > 25000.0:
                        continue
                    if float(np.mean(img_raw <= 1.0)) > 0.02 or float(np.std(img_raw)) < 5.0:
                        continue
                    relief = float(np.ptp(dem))
                    if relief < 2.5:
                        continue

                    dem = dem - float(np.mean(dem))
                    # Normalize 8-bit HiRISE ortho into physical reflectance range centered on lunar-like 0.14
                    med = max(float(np.median(img_raw)), 1.0)
                    img_norm = np.clip(img_raw * (0.14 / med), 0.01, 0.50).astype(np.float32)

                    prior_t = _gaussian_blur_2d(torch.from_numpy(dem), sigma_px=prior_blur_m / 1.0)
                    prior_np = prior_t.numpy().astype(np.float32)
                    sun_vec = _estimate_macro_sun_vector(prior_np, img_norm, pixel_scale=1.0)

                    prior_rmse = float(np.sqrt(np.mean((dem - prior_np) ** 2)))
                    sample_id = f"{spec.site_key}_p{collected}"
                    npz_rel = f"patches/{sample_id}.npz"
                    np.savez_compressed(
                        out / npz_rel,
                        images_train=img_norm[None, ...],
                        sun_train=sun_vec[None, ...],
                        images_test=img_norm[None, ...],
                        sun_test=sun_vec[None, ...],
                        dtm_gt=dem,
                        prior_lola=prior_np,
                        pixel_scale=np.float32(1.0),
                    )
                    records.append(
                        {
                            "sample_id": sample_id,
                            "site_key": spec.site_key,
                            "title": spec.title,
                            "mission": spec.mission,
                            "geology": spec.geology,
                            "planet": "mars",
                            "pixel_scale_m": 1.0,
                            "size_px": size_px,
                            "dtm_relief_m": round(relief, 2),
                            "prior_rmse_m": round(prior_rmse, 4),
                            "sun_vec": [round(float(x), 4) for x in sun_vec],
                            "npz_rel": npz_rel,
                        }
                    )
                    collected += 1

    manifest = {
        "benchmark_name": "LunarSFS-Bench Mars HiRISE 1m Track",
        "version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "license": "MIT (code) + NASA/USGS Public Domain (MRO HiRISE TRN / MSL)",
        "prior_blur_m": prior_blur_m,
        "total_samples": len(records),
        "samples": records,
    }
    (out / "hirise_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


JEZERO_MULTIORBIT_CORRIDORS: tuple[dict[str, Any], ...] = (
    {
        "corridor_key": "jezero_delta_west",
        "title": "Jezero Western Delta (4 MRO Orbits)",
        "centers_xy": ((4583600.0, 1094200.0), (4584100.0, 1096200.0), (4583500.0, 1092400.0)),
        "strips": (
            "ESP_036618_1985_SOUTH_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
            "ESP_037119_1985_SOUTH_Edited_affine_25cm_Eqc_latTs0_lon0_offNadir.tif",
            "ESP_037396_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
            "ESP_042315_1985_Edited_affine_25cm_Eqc_latTs0_lon0_offNadir.tif",
        ),
    },
    {
        "corridor_key": "jezero_perseverance_floor",
        "title": "Jezero Perseverance Landing Floor (4 MRO Orbits)",
        "centers_xy": ((4588000.0, 1093500.0), (4588800.0, 1095500.0), (4587500.0, 1091200.0)),
        "strips": (
            "ESP_037396_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
            "ESP_042315_1985_Edited_affine_25cm_Eqc_latTs0_lon0_offNadir.tif",
            "ESP_045994_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
            "ESP_046060_1985_Edited_affine_25cm_Eqc_latTs0_lon0_offNadir.tif",
        ),
    },
    {
        "corridor_key": "jezero_east_floor",
        "title": "Jezero Eastern Floor (4 MRO Orbits)",
        "centers_xy": ((4592400.0, 1092500.0), (4592900.0, 1095500.0), (4592200.0, 1090200.0)),
        "strips": (
            "ESP_045994_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
            "ESP_046060_1985_Edited_affine_25cm_Eqc_latTs0_lon0_offNadir.tif",
            "ESP_048842_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
            "ESP_048908_1985_Edited_affine_25cm_Eqc_latTs0_lon0_offNadir.tif",
        ),
    },
)


def fetch_mars_hirise_multiorbit_benchmark(
    out_dir: str | Path = "data/lunarsfs_bench_mars_hirise_multiorbit",
    patches_per_corridor: int = 2,
    size_px: int = 128,
    prior_blur_m: float = 16.0,
) -> dict[str, Any]:
    """Stream real multi-orbit (K=3 train + 1 held-out MRO pass) 1.0 m/px Jezero HiRISE stacks."""
    base = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/mars2020_trn/HiRISE/"
    dtm_url = base + "JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
    out = Path(out_dir)
    (out / "patches").mkdir(parents=True, exist_ok=True)

    gdal_env = dict(
        GDAL_HTTP_VERSION="1.1",
        CPL_VSIL_CURL_USE_HEAD="NO",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="30",
    )

    records: list[dict[str, Any]] = []
    with rasterio.Env(**gdal_env):
        with rasterio.open(dtm_url) as dtm_ds:
            nodata_d = dtm_ds.nodata
            for corr in JEZERO_MULTIORBIT_CORRIDORS:
                strip_handles = [rasterio.open(base + sf) for sf in corr["strips"]]
                try:
                    collected = 0
                    for cx, cy in corr["centers_xy"]:
                        if collected >= patches_per_corridor:
                            break
                        half = size_px * 0.5
                        win_d = from_bounds(cx - half, cy - half, cx + half, cy + half, dtm_ds.transform)
                        dem = dtm_ds.read(1, window=win_d, out_shape=(size_px, size_px), resampling=Resampling.bilinear).astype(np.float32)
                        if not np.all(np.isfinite(dem)):
                            continue
                        if nodata_d is not None and np.any(np.abs(dem - float(nodata_d)) < 1.0):
                            continue
                        relief = float(np.ptp(dem))
                        if relief < 2.0:
                            continue
                        dem = dem - float(np.mean(dem))
                        prior_np = _gaussian_blur_2d(torch.from_numpy(dem), sigma_px=prior_blur_m).numpy().astype(np.float32)

                        imgs_valid, svs_valid, orbit_ids = [], [], []
                        for sf, ds_s in zip(corr["strips"], strip_handles):
                            b = ds_s.bounds
                            if cx - half < b.left or cx + half > b.right or cy - half < b.bottom or cy + half > b.top:
                                continue
                            win_s = from_bounds(cx - half, cy - half, cx + half, cy + half, ds_s.transform)
                            arr = ds_s.read(1, window=win_s, out_shape=(size_px, size_px), resampling=Resampling.average).astype(np.float32)
                            if float(np.mean(arr <= 1.0)) > 0.02 or float(np.std(arr)) < 4.0:
                                continue
                            med = max(float(np.median(arr)), 1.0)
                            im_n = np.clip(arr * (0.14 / med), 0.01, 0.50).astype(np.float32)
                            sv = _estimate_macro_sun_vector(prior_np, im_n, pixel_scale=1.0)
                            imgs_valid.append(im_n)
                            svs_valid.append(sv)
                            orbit_ids.append(sf[:15])

                        if len(imgs_valid) < 3:
                            continue
                        imgs_arr = np.stack(imgs_valid, axis=0)
                        svs_arr = np.stack(svs_valid, axis=0)
                        sample_id = f"{corr['corridor_key']}_p{collected}"
                        npz_rel = f"patches/{sample_id}.npz"
                        np.savez_compressed(
                            out / npz_rel,
                            images_train=imgs_arr[:-1],
                            sun_train=svs_arr[:-1],
                            images_test=imgs_arr[-1:],
                            sun_test=svs_arr[-1:],
                            dtm_gt=dem,
                            prior_lola=prior_np,
                            pixel_scale=np.float32(1.0),
                        )
                        records.append(
                            {
                                "sample_id": sample_id,
                                "site_key": corr["corridor_key"],
                                "title": corr["title"],
                                "planet": "mars",
                                "pixel_scale_m": 1.0,
                                "n_train_views": int(len(imgs_valid) - 1),
                                "n_test_views": 1,
                                "orbit_ids": orbit_ids,
                                "dtm_relief_m": round(relief, 2),
                                "prior_rmse_m": round(float(np.sqrt(np.mean((dem - prior_np) ** 2))), 4),
                                "npz_rel": npz_rel,
                            }
                        )
                        collected += 1
                finally:
                    for h in strip_handles:
                        h.close()

    manifest = {
        "benchmark_name": "LunarSFS-Bench Mars HiRISE Multi-Orbit 1m Track",
        "version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "license": "MIT (code) + NASA/USGS Public Domain (MRO HiRISE TRN)",
        "prior_blur_m": prior_blur_m,
        "total_samples": len(records),
        "samples": records,
    }
    (out / "hirise_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class MarsHiRISEBenchDataset(Dataset):
    """PyTorch Dataset loader for the real 1.0 m/px NASA Mars HiRISE stereo SFS track."""

    def __init__(self, root_dir: str | Path = "data/lunarsfs_bench_mars_hirise") -> None:
        self.root = Path(root_dir)
        self.manifest = json.loads((self.root / "hirise_manifest.json").read_text(encoding="utf-8"))
        self.records: list[dict[str, Any]] = list(self.manifest["samples"])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        arr = np.load(self.root / rec["npz_rel"])
        return {
            "sample_id": rec["sample_id"],
            "site_key": rec["site_key"],
            "title": rec["title"],
            "planet": "mars",
            "pixel_scale": float(arr["pixel_scale"]),
            "images_train": torch.from_numpy(arr["images_train"].astype(np.float32)),
            "sun_train": torch.from_numpy(arr["sun_train"].astype(np.float32)),
            "images_test": torch.from_numpy(arr["images_test"].astype(np.float32)),
            "sun_test": torch.from_numpy(arr["sun_test"].astype(np.float32)),
            "dtm_gt": torch.from_numpy(arr["dtm_gt"].astype(np.float32)),
            "prior_lola": torch.from_numpy(arr["prior_lola"].astype(np.float32)),
        }
