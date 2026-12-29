"""Virtual Whole-Planet Streamer & Multi-View Solver across 18 Solar System Worlds.

Generalizes LunarSFS's zero-ISIS on-demand planetary SFS engine across:
  - **Inner Worlds**: Moon (LOLA + Kaguya/WAC/LO/Clementine), Mercury (MESSENGER DEM + MDIS),
    Mars (MOLA + THEMIS/MDIM), Phobos (HRSC DEM + Viking/SRC)
  - **Dwarf & Protoplanets**: 1 Ceres (Dawn HAMO DTM + FC), 4 Vesta (Dawn HAMO DTM + FC),
    Pluto & Charon (New Horizons 300 m DEM + LORRI/MVIC)
  - **Jupiter's Moons**: Europa, Ganymede, Callisto, Io (Galileo SSI / Voyager)
  - **Saturn's Moons**: Enceladus (Bland 2019 Global DEM + Cassini 100 m),
    Mimas, Iapetus, Rhea, Dione, Tethys (Cassini ISS / Voyager)
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lunarsfs.data.global_moon import (
    USGS_MOON_WMS_URL,
    GlobalMoonTile,
    _azimuth_diff_deg,
    _curl_bytes,
    _normalize_reflectance,
    estimate_solar_direction_from_dem,
    fetch_global_moon_tile,
    solve_global_moon_tile,
)
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    _gaussian_blur_2d,
    load_neural_prior,
)
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.planets import get_planet_config
from lunarsfs.physics.reflectance import lunar_lambert_reflectance

USGS_S3_MOSAIC_BASE = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/"
MERCURY_DEM_S3_URL = USGS_S3_MOSAIC_BASE + "Mercury_Messenger_USGS_DEM_Global_665m_v2.tif"
MARS_MOLA_MEG16_URL = (
    "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/"
    "mgsl_300x/meg016/megt90n000eb.img"
)
MARS_MEG16_PPD = 16
MARS_MEG16_LINES = 2880
MARS_MEG16_SAMPLES = 5760

PLANET_GLOBAL_SPECS: dict[str, dict[str, Any]] = {
    "moon": {
        "wms_map": "/maps/earth/moon_simp_cyl.map",
        "default_span_km": 3.2,
        "dem_label": "NASA LOLA LDEM_64",
        "texture_asset": "moon_wac_1024.jpg",
    },
    "mercury": {
        "wms_map": "/maps/mercury/mercury_simp_cyl.map",
        "primary_layer": ("MESSENGER", "NASA MESSENGER MDIS Global (166 m/px)"),
        "aux_layers": [
            ("MESSENGER_May2013", "MESSENGER MDIS May2013", 0.35, 1.2),
            ("MARINER", "Mariner 10 Global", 0.25, 1.6),
        ],
        "albedo_layer": "MESSENGER_Color",
        "dem_s3_url": MERCURY_DEM_S3_URL,
        "default_span_km": 24.0,
        "dem_label": "NASA MESSENGER 665m DEM",
        "texture_asset": "mercury_mdis_1024.jpg",
    },
    "mars": {
        "wms_map": "/maps/mars/mars_simp_cyl.map",
        "primary_layer": ("THEMIS", "NASA THEMIS IR Day (100 m/px)"),
        "aux_layers": [
            ("MDIM21", "NASA Viking MDIM 2.1", 0.40, 1.4),
            ("HRSC_MOLA_Blend_Hillshade", "HRSC+MOLA Relief", 0.25, 1.5),
        ],
        "albedo_layer": "MDIM21_color",
        "default_span_km": 16.0,
        "dem_label": "NASA MGS MOLA MEGDR",
        "texture_asset": "mars_mdim_1024.jpg",
    },
    "phobos": {
        "wms_map": "/maps/mars/phobos_simp_cyl.map",
        "primary_s3_url": USGS_S3_MOSAIC_BASE + "Phobos_Viking_Mosaic_40ppd_DLRcontrol.tif",
        "primary_layer": ("VIKING", "Viking / DLR Global Control (40 ppd)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": USGS_S3_MOSAIC_BASE + "Phobos_ME_HRSC_DEM_Global_2ppd.tif",
        "default_span_km": 4.0,
        "dem_label": "ESA Mars Express HRSC DEM",
        "texture_asset": "phobos_1024.jpg",
    },
    "ceres": {
        "wms_map": None,
        "primary_s3_url": USGS_S3_MOSAIC_BASE + "Ceres_Dawn_FC_DLR_global_20ppd_Oct2015.tif",
        "primary_layer": ("DAWN_FC", "NASA Dawn Framing Camera Global"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": USGS_S3_MOSAIC_BASE + "Ceres_Dawn_FC_HAMO_DTM_DLR_Global_60ppd_Oct2016.tif",
        "default_span_km": 40.0,
        "dem_label": "NASA Dawn HAMO 137m DTM",
        "texture_asset": "ceres_1024.jpg",
    },
    "vesta": {
        "wms_map": None,
        "primary_s3_url": USGS_S3_MOSAIC_BASE + "Vesta_Dawn_FC_HAMO_Mosaic_Global_74ppd.tif",
        "primary_layer": ("DAWN_FC", "NASA Dawn HAMO Global (74 ppd)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": USGS_S3_MOSAIC_BASE + "Vesta_Dawn_HAMO_DTM_DLR_Global_48ppd.tif",
        "default_span_km": 32.0,
        "dem_label": "NASA Dawn HAMO 93m DTM",
        "texture_asset": "vesta_1024.jpg",
    },
    "pluto": {
        "wms_map": "/maps/pluto/pluto_simp_cyl.map",
        "primary_layer": ("NEWHORIZONS_PLUTO_MOSAIC", "New Horizons LORRI/MVIC (300 m/px)"),
        "aux_layers": [],
        "albedo_layer": "NEWHORIZONS_PLUTO_ClrSHADE",
        "dem_s3_url": USGS_S3_MOSAIC_BASE + "Pluto_NewHorizons_Global_DEM_300m_Jul2017_16bit.tif",
        "default_span_km": 80.0,
        "dem_label": "New Horizons 300m Global DEM",
        "texture_asset": "pluto_1024.jpg",
    },
    "charon": {
        "wms_map": None,
        "primary_s3_url": USGS_S3_MOSAIC_BASE + "Charon_NewHorizons_Global_Mosaic_300m_Jul2017_8bit.tif",
        "primary_layer": ("NH_CHARON", "New Horizons LORRI Global (300 m/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": USGS_S3_MOSAIC_BASE + "Charon_NewHorizons_Global_DEM_300m_Jul2017_16bit.tif",
        "default_span_km": 60.0,
        "dem_label": "New Horizons 300m Global DEM",
        "texture_asset": "charon_1024.jpg",
    },
    "europa": {
        "wms_map": "/maps/jupiter/europa_simp_cyl.map",
        "primary_layer": ("GALILEO_VOYAGER", "Galileo SSI / Voyager Global (500 m/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 120.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "europa_1024.jpg",
    },
    "ganymede": {
        "wms_map": "/maps/jupiter/ganymede_simp_cyl.map",
        "primary_layer": ("GALILEO_VOYAGER", "Galileo SSI / Voyager Global (1 km/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 180.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "ganymede_1024.jpg",
    },
    "callisto": {
        "wms_map": "/maps/jupiter/callisto_simp_cyl.map",
        "primary_layer": ("GALILEO_VOYAGER", "Galileo SSI / Voyager Global (1 km/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 180.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "callisto_1024.jpg",
    },
    "io": {
        "wms_map": "/maps/jupiter/io_simp_cyl.map",
        "primary_layer": ("SSI_VGR_bw", "Galileo SSI / Voyager Global (1 km/px)"),
        "aux_layers": [("SSI_bw", "Galileo SSI B&W", 0.35, 1.2)],
        "albedo_layer": "SSI_VGR_color",
        "dem_s3_url": None,
        "default_span_km": 160.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "io_1024.jpg",
    },
    "enceladus": {
        "wms_map": "/maps/saturn/enceladus_simp_cyl.map",
        "primary_layer": ("CASSINI_100m", "NASA Cassini ISS Global (100 m/px)"),
        "aux_layers": [("CASSINI", "Cassini ISS Regional", 0.35, 1.2)],
        "albedo_layer": None,
        "dem_s3_url": USGS_S3_MOSAIC_BASE + "Enceladus/enceladus_cassini_iss_shapemodel_bland_2019/enceladus_2019pm_topography.tif",
        "default_span_km": 32.0,
        "dem_label": "Cassini Bland 2019 Global DEM",
        "texture_asset": "enceladus_1024.jpg",
    },
    "mimas": {
        "wms_map": "/maps/saturn/mimas_simp_cyl.map",
        "primary_layer": ("CASSINI_MIMAS_MOSAIC", "NASA Cassini ISS Mimas Global"),
        "aux_layers": [("CASSINI_VOYAGER", "Cassini / Voyager Global", 0.35, 1.3)],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 48.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "mimas_1024.jpg",
    },
    "iapetus": {
        "wms_map": "/maps/saturn/iapetus_simp_cyl.map",
        "primary_layer": ("CASSINI_VOYAGER", "NASA Cassini / Voyager Global (783 m/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 120.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "iapetus_1024.jpg",
    },
    "rhea": {
        "wms_map": "/maps/saturn/rhea_simp_cyl.map",
        "primary_layer": ("CASSINI_VOYAGER", "NASA Cassini / Voyager Global (417 m/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 96.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "rhea_1024.jpg",
    },
    "dione": {
        "wms_map": "/maps/saturn/dione_simp_cyl.map",
        "primary_layer": ("CASSINI_VOYAGER", "NASA Cassini / Voyager Global (154 m/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 64.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "dione_1024.jpg",
    },
    "tethys": {
        "wms_map": "/maps/saturn/tethys_simp_cyl.map",
        "primary_layer": ("CASSINI", "NASA Cassini ISS Global (293 m/px)"),
        "aux_layers": [],
        "albedo_layer": None,
        "dem_s3_url": None,
        "default_span_km": 80.0,
        "dem_label": "Neural-Physics Photoclinometry",
        "texture_asset": "tethys_1024.jpg",
    },
}


@dataclass
class GlobalPlanetTile(GlobalMoonTile):
    """Multi-world global tile extending GlobalMoonTile with planetary body metadata."""

    planet: str = "moon"
    dem_source: str = "NASA LOLA LDEM_64"


def canonical_planet_tile_id(
    planet: str,
    lat_deg: float,
    lon_deg: float,
    span_km: float,
    size_px: int,
    multiview: bool = True,
) -> str:
    """Deterministic planetary cache slug quantized cleanly per world."""
    p = planet.strip().lower()
    lon_360 = lon_deg % 360.0
    step = 0.02 if p == "moon" else 0.05
    lat_q = round(lat_deg / step) * step
    lon_q = round(lon_360 / step) * step
    ns = f"N{lat_q:.2f}" if lat_q >= 0 else f"S{abs(lat_q):.2f}"
    tag = "mv" if multiview else "sv"
    return f"{p}_{tag}_{ns}_E{lon_q:.2f}_{span_km:.1f}km_{size_px}px".replace(".", "p")


def fetch_planet_imagery_wms(
    planet: str,
    lat_min: float,
    lat_max: float,
    lon_min_180: float,
    lon_max_180: float,
    layer: str,
    size_px: int = 160,
) -> np.ndarray:
    """Fetch a global map-projected cutout from USGS Astrogeology WMS for Moon, Mercury, or Mars."""
    spec = PLANET_GLOBAL_SPECS[planet.lower()]
    bbox = f"{lon_min_180:.6f},{lat_min:.6f},{lon_max_180:.6f},{lat_max:.6f}"
    url = (
        f"{USGS_MOON_WMS_URL}?map={spec['wms_map']}"
        f"&SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap"
        f"&LAYERS={layer}&STYLES=&SRS=EPSG:4326"
        f"&BBOX={bbox}&WIDTH={size_px}&HEIGHT={size_px}&FORMAT=image/png"
    )
    raw = _curl_bytes(url, timeout=30)
    im = Image.open(io.BytesIO(raw)).convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def fetch_mars_mola_dem_patch(
    lat_min: float,
    lat_max: float,
    lon_min_360: float,
    lon_max_360: float,
    out_size: int = 160,
) -> np.ndarray:
    """Stream exact metric Mars elevation (m) via O(1) HTTP Range from NASA MOLA MEGDR (`megt90n000eb.img`)."""
    lat_lo = max(-89.9, min(lat_min, lat_max))
    lat_hi = min(89.9, max(lat_min, lat_max))
    r0 = max(0, min(MARS_MEG16_LINES - 2, int(math.floor((90.0 - lat_hi) * MARS_MEG16_PPD)) - 1))
    r1 = max(r0 + 2, min(MARS_MEG16_LINES, int(math.ceil((90.0 - lat_lo) * MARS_MEG16_PPD)) + 2))

    c_start = int(math.floor((lon_min_360 % 360.0) * MARS_MEG16_PPD)) - 1
    d_lon = (lon_max_360 - lon_min_360) % 360.0
    if d_lon <= 0.0:
        d_lon = abs(lon_max_360 - lon_min_360)
    n_cols = max(3, int(math.ceil(d_lon * MARS_MEG16_PPD)) + 3)

    rows_data = []
    for r in range(r0, r1):
        c0 = c_start % MARS_MEG16_SAMPLES
        if c0 + n_cols <= MARS_MEG16_SAMPLES:
            b0 = (r * MARS_MEG16_SAMPLES + c0) * 2
            b1 = b0 + n_cols * 2 - 1
            raw = _curl_bytes(MARS_MOLA_MEG16_URL, byte_range=(b0, b1))
            vals = np.frombuffer(raw, dtype=">i2").astype(np.float32)
        else:
            n_right = MARS_MEG16_SAMPLES - c0
            n_left = n_cols - n_right
            b0_r = (r * MARS_MEG16_SAMPLES + c0) * 2
            raw_r = _curl_bytes(MARS_MOLA_MEG16_URL, byte_range=(b0_r, b0_r + n_right * 2 - 1))
            b0_l = (r * MARS_MEG16_SAMPLES) * 2
            raw_l = _curl_bytes(MARS_MOLA_MEG16_URL, byte_range=(b0_l, b0_l + n_left * 2 - 1))
            vals = np.concatenate(
                [
                    np.frombuffer(raw_r, dtype=">i2").astype(np.float32),
                    np.frombuffer(raw_l, dtype=">i2").astype(np.float32),
                ]
            )
        rows_data.append(vals)

    grid = np.stack(rows_data, axis=0)
    t = torch.from_numpy(grid)[None, None]
    up = F.interpolate(t, size=(out_size, out_size), mode="bicubic", align_corners=True)[0, 0]
    return up.numpy().astype(np.float32)


def fetch_s3_geotiff_patch(
    s3_url: str,
    lat_min: float,
    lat_max: float,
    lon_min_180: float,
    lon_max_180: float,
    out_size: int = 160,
    is_dem: bool = True,
) -> np.ndarray:
    """Stream a global Simple-Cylindrical (-180..+180) GeoTIFF window via HTTP Range from USGS AWS S3."""
    import certifi
    import rasterio
    from rasterio.windows import Window

    gdal_env = rasterio.Env(
        CURL_CA_BUNDLE=certifi.where(),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_USE_HEAD="NO",
        GDAL_HTTP_VERSION="1.1",
        GDAL_HTTP_TIMEOUT="45",
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="2",
        VSI_CACHE="TRUE",
    )
    vsi_url = s3_url if s3_url.startswith("/vsicurl/") else "/vsicurl/" + s3_url
    last_exc: Exception | None = None
    for att in range(1, 4):
        try:
            with gdal_env, rasterio.open(vsi_url) as ds:
                H_ds, W_ds = ds.height, ds.width
                r0 = max(0, min(H_ds - 2, int(math.floor((90.0 - lat_max) / 180.0 * H_ds)) - 1))
                r1 = max(r0 + 2, min(H_ds, int(math.ceil((90.0 - lat_min) / 180.0 * H_ds)) + 2))
                c0 = max(0, min(W_ds - 2, int(math.floor((lon_min_180 + 180.0) / 360.0 * W_ds)) - 1))
                c1 = max(c0 + 2, min(W_ds, int(math.ceil((lon_max_180 + 180.0) / 360.0 * W_ds)) + 2))
                win = Window(c0, r0, c1 - c0, r1 - r0)
                arr = ds.read(1, window=win).astype(np.float32)
                nodata = ds.nodata
                if is_dem:
                    bad = (~np.isfinite(arr)) | (arr < -1e6) | (arr > 1e7)
                    if nodata is not None:
                        bad |= np.isclose(arr, float(nodata)) | (arr <= -32760.0)
                    if bad.any():
                        good = arr[~bad]
                        fill = float(np.median(good)) if good.size > 0 else 0.0
                        arr[bad] = fill
                    # Center absolute planetary radii (e.g. Vesta 290 km, Ceres 470 km) to local relative elevation (m)
                    if abs(float(np.median(arr))) > 25000.0:
                        arr = arr - float(np.median(arr))
                else:
                    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
                    hi = float(np.percentile(arr, 99.5)) if arr.size > 0 else 255.0
                    arr = np.clip(arr / max(hi, 1.0), 0.0, 1.0)
            t = torch.from_numpy(arr)[None, None]
            up = F.interpolate(t, size=(out_size, out_size), mode="bicubic", align_corners=True)[0, 0]
            out = up.numpy().astype(np.float32)
            return out if is_dem else np.clip(out, 0.0, 1.0)
        except Exception as exc:
            last_exc = exc
            if att < 3:
                time.sleep(1.5 * att)
    raise RuntimeError(f"S3 GeoTIFF window read failed for {s3_url}: {last_exc}") from last_exc


def fetch_mercury_messenger_dem_patch(
    lat_min: float,
    lat_max: float,
    lon_min_180: float,
    lon_max_180: float,
    out_size: int = 160,
) -> np.ndarray:
    """Stream exact metric Mercury elevation (m) via HTTP Range GeoTIFF window from USGS/NASA AWS S3."""
    return fetch_s3_geotiff_patch(MERCURY_DEM_S3_URL, lat_min, lat_max, lon_min_180, lon_max_180, out_size=out_size, is_dem=True)


def _photoclinometry_prior_from_image(
    img: np.ndarray,
    pixel_scale_m: float,
    sun_az_deg: float = 290.0,
    sun_el_deg: float = 32.0,
) -> np.ndarray:
    """Frankot-Chellappa photoclinometry prior for icy/volcanic moons lacking a global laser altimeter DEM."""
    H, W = img.shape
    z_img = (img - float(np.mean(img))) / max(float(np.std(img)), 1e-4)
    # Infer dominant shading axis via image gradient covariance, biased to western illumination
    az_r = math.radians(sun_az_deg)
    sx, sy = math.sin(az_r), math.cos(az_r)
    # Approximate local slope along solar azimuth proportional to brightness anomaly
    slope_scale = 0.10 / max(math.tan(math.radians(sun_el_deg)), 0.25)
    p = z_img * sx * slope_scale
    q = -z_img * sy * slope_scale

    fx = np.fft.fftfreq(W)[None, :] * (2.0 * math.pi / max(pixel_scale_m, 1.0))
    fy = np.fft.fftfreq(H)[:, None] * (2.0 * math.pi / max(pixel_scale_m, 1.0))
    denom = fx * fx + fy * fy
    denom[0, 0] = 1.0
    Z_hat = (-1j * fx * np.fft.fft2(p) - 1j * fy * np.fft.fft2(q)) / denom
    Z_hat[0, 0] = 0.0
    h = np.real(np.fft.ifft2(Z_hat)).astype(np.float32)
    h = h - float(np.mean(h))
    # Cap regional relief conservatively to ~2.5% of tile span so craters/ridges stay physically scaled
    max_relief = 0.025 * (H * pixel_scale_m)
    cur_span = float(np.percentile(h, 99) - np.percentile(h, 1))
    if cur_span > max_relief and cur_span > 1e-3:
        h = h * (max_relief / cur_span)
    return h.astype(np.float32)


def fetch_global_planet_tile(
    planet: str,
    lat_deg: float,
    lon_deg: float,
    span_km: float | None = None,
    size_px: int = 160,
    multiview: bool = True,
    query_ode: bool = True,
    cache_dir: str | Path = "data/global_planet_cache",
    verbose: bool = True,
) -> GlobalPlanetTile:
    """Stream (or load from cache) live NASA/USGS global imagery + metric DEM for Moon, Mercury, or Mars."""
    p = planet.strip().lower()
    if p == "moon":
        m_tile = fetch_global_moon_tile(
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            span_km=span_km if span_km is not None else 3.2,
            size_px=size_px,
            multiview=multiview,
            query_ode=query_ode,
            cache_dir=cache_dir,
            verbose=verbose,
        )
        return GlobalPlanetTile(**m_tile.__dict__, planet="moon", dem_source="NASA LOLA LDEM_64")

    if p not in PLANET_GLOBAL_SPECS:
        raise ValueError(f"Unsupported global planet {planet!r}. Expected one of {sorted(PLANET_GLOBAL_SPECS.keys())}.")

    cfg = get_planet_config(p)
    spec = PLANET_GLOBAL_SPECS[p]
    span = float(span_km) if span_km is not None else float(spec["default_span_km"])
    lat_c = float(np.clip(lat_deg, -87.5, 87.5))
    lon_360 = float(lon_deg) % 360.0
    lon_180 = ((lon_360 + 180.0) % 360.0) - 180.0

    tile_id = canonical_planet_tile_id(p, lat_c, lon_360, span, size_px, multiview=multiview)
    cdir = Path(cache_dir) / tile_id
    meta_file = cdir / "meta.json"
    img_file = cdir / "imagery.npy"
    stack_file = cdir / "imagery_stack.npy"
    dem_file = cdir / "dem.npy"
    alb_file = cdir / "albedo_prior.npy"

    if meta_file.exists() and img_file.exists() and dem_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        stack = np.load(stack_file).astype(np.float32) if stack_file.exists() else None
        alb_p = np.load(alb_file).astype(np.float32) if alb_file.exists() else None
        svs = np.asarray(meta["sun_vecs"], dtype=np.float32) if "sun_vecs" in meta else None
        if verbose:
            k_views = stack.shape[0] if stack is not None else 1
            print(f"[GlobalPlanet:{p.upper()}] Cache hit -> {tile_id} ({k_views} view(s), {meta['pixel_scale_m']:.1f} m/px)")
        return GlobalPlanetTile(
            tile_id=tile_id,
            lat_deg=float(meta["lat_deg"]),
            lon_deg=float(meta["lon_deg"]),
            span_km=float(meta["span_km"]),
            pixel_scale_m=float(meta["pixel_scale_m"]),
            image=np.load(img_file).astype(np.float32),
            lola_dem_m=np.load(dem_file).astype(np.float32),
            sun_vec=np.asarray(meta["sun_vec"], dtype=np.float32),
            sun_az_deg=float(meta["sun_az_deg"]),
            sun_el_deg=float(meta["sun_el_deg"]),
            imagery_source=str(meta["imagery_source"]),
            cache_hit=True,
            images=stack,
            sun_vecs=svs,
            view_sources=list(meta.get("view_sources", [meta["imagery_source"]])),
            view_weights=list(meta.get("view_weights", [1.0])),
            view_blur_sigmas=list(meta.get("view_blur_sigmas", [0.0])),
            view_azimuths_deg=list(meta.get("view_azimuths_deg", [float(meta["sun_az_deg"])])),
            albedo_prior=alb_p,
            az_spread_deg=float(meta.get("az_spread_deg", 0.0)),
            ode_coverage=meta.get("ode_coverage"),
            planet=p,
            dem_source=str(meta.get("dem_source", spec["dem_label"])),
        )

    radius_m = cfg.radius_km * 1000.0
    m_per_deg_lat = (math.pi / 180.0) * radius_m
    m_per_deg_lon = max(m_per_deg_lat * math.cos(math.radians(lat_c)), m_per_deg_lat * 0.06)
    dlat = (span * 1000.0) / m_per_deg_lat
    dlon = (span * 1000.0) / m_per_deg_lon

    lat_min = max(-89.5, lat_c - 0.5 * dlat)
    lat_max = min(89.5, lat_c + 0.5 * dlat)
    lon_lo_180 = max(-179.9, min(179.9 - dlon, lon_180 - 0.5 * dlon))
    lon_hi_180 = lon_lo_180 + dlon
    lon_lo_360 = lon_lo_180 % 360.0
    lon_hi_360 = lon_hi_180 % 360.0
    pixel_scale_m = (span * 1000.0) / float(size_px)

    if verbose:
        print(
            f"[GlobalPlanet:{p.upper()}] Streaming {spec['dem_label']} + {spec['primary_layer'][1]} "
            f"for ({lat_c:+.3f}°, {lon_360:.3f}°E) · {span:.1f} km ({pixel_scale_m:.1f} m/px)..."
        )

    # 1. Primary planetary imagery view (from USGS S3 COG if available, else USGS WMS)
    alb_lo = max(0.03, cfg.bond_albedo * 0.50)
    alb_hi = min(0.92, cfg.bond_albedo * 1.45)
    p_layer, p_label = spec["primary_layer"]
    if spec.get("primary_s3_url"):
        img0_raw = fetch_s3_geotiff_patch(
            spec["primary_s3_url"], lat_min, lat_max, lon_lo_180, lon_hi_180, out_size=size_px, is_dem=False
        )
    else:
        img0_raw = fetch_planet_imagery_wms(p, lat_min, lat_max, lon_lo_180, lon_hi_180, layer=p_layer, size_px=size_px)
    img0 = _normalize_reflectance(img0_raw, lo=alb_lo, hi=alb_hi)

    # 2. Stream exact planetary metric elevation prior (or photoclinometry prior for imagery-only outer moons)
    has_real_dem = True
    if p == "mars":
        dem = fetch_mars_mola_dem_patch(lat_min, lat_max, lon_lo_360, lon_hi_360, out_size=size_px)
    elif spec.get("dem_s3_url"):
        dem = fetch_s3_geotiff_patch(
            spec["dem_s3_url"], lat_min, lat_max, lon_lo_180, lon_hi_180, out_size=size_px, is_dem=True
        )
    else:
        has_real_dem = False
        dem = _photoclinometry_prior_from_image(img0, pixel_scale_m, sun_az_deg=285.0, sun_el_deg=32.0)

    if has_real_dem:
        sv0, az0, el0, _r2_0 = estimate_solar_direction_from_dem(img0, dem, pixel_scale_m, return_r2=True)
    else:
        az0, el0 = 285.0, 32.0
        az_r, el_r = math.radians(az0), math.radians(el0)
        sv0 = np.array([math.cos(el_r) * math.sin(az_r), math.cos(el_r) * math.cos(az_r), math.sin(el_r)], dtype=np.float32)

    views = [img0]
    sun_vecs = [sv0]
    view_sources = [p_label]
    view_weights = [1.0]
    view_blur_sigmas = [0.0]
    view_azimuths = [az0]
    albedo_prior: np.ndarray | None = None

    # 3. Complementary planetary views & colorized albedo anchor
    if multiview and spec.get("wms_map"):
        for layer, label, weight, blur_sig in spec.get("aux_layers", []):
            try:
                raw_aux = fetch_planet_imagery_wms(p, lat_min, lat_max, lon_lo_180, lon_hi_180, layer=layer, size_px=size_px)
                if float(raw_aux.std()) < 0.02:
                    continue
                img_aux = _normalize_reflectance(raw_aux, lo=alb_lo, hi=alb_hi)
                sv_aux, az_aux, _el_aux, r2_aux = estimate_solar_direction_from_dem(
                    img_aux, dem, pixel_scale_m, return_r2=True
                )
                min_sep = min(_azimuth_diff_deg(az_aux, prev_az) for prev_az in view_azimuths)
                if r2_aux >= 0.05 and (min_sep >= 15.0 or r2_aux >= 0.22):
                    views.append(img_aux)
                    sun_vecs.append(sv_aux)
                    view_sources.append(label)
                    view_weights.append(float(weight))
                    view_blur_sigmas.append(float(blur_sig))
                    view_azimuths.append(float(az_aux))
            except Exception:
                continue

        if spec.get("albedo_layer"):
            try:
                raw_alb = fetch_planet_imagery_wms(
                    p, lat_min, lat_max, lon_lo_180, lon_hi_180, layer=spec["albedo_layer"], size_px=size_px
                )
                if float(raw_alb.std()) >= 0.015:
                    alb_norm = _normalize_reflectance(raw_alb, lo=alb_lo, hi=alb_hi)
                    albedo_prior = _gaussian_blur_2d(torch.from_numpy(alb_norm), sigma_px=2.0).numpy().astype(np.float32)
            except Exception:
                albedo_prior = None

    az_spread = 0.0
    for i in range(len(view_azimuths)):
        for j in range(i + 1, len(view_azimuths)):
            az_spread = max(az_spread, _azimuth_diff_deg(view_azimuths[i], view_azimuths[j]))

    # 4. Optional live NASA ODE planetary archive coverage (Mars HiRISE/CTX, Mercury MDIS)
    ode_cov_dict: dict[str, Any] | None = None
    if query_ode and p in ("mercury", "mars"):
        try:
            from lunarsfs.data.ode import query_ode_planetary_coverage

            cov = query_ode_planetary_coverage(p, lat_c, lon_360, radius_deg=max(0.08, 0.5 * dlat), timeout=8)
            if cov.get("ok"):
                ode_cov_dict = cov
        except Exception:
            ode_cov_dict = None

    stack_arr = np.stack(views, axis=0).astype(np.float32)
    svs_arr = np.stack(sun_vecs, axis=0).astype(np.float32)
    source_summary = (
        f"Multi-View ({' + '.join(s.split(' (')[0] for s in view_sources)}"
        + (f" + {spec['albedo_layer']}" if albedo_prior is not None else "")
        + ")"
        if len(views) > 1 or albedo_prior is not None
        else p_label
    )

    cdir.mkdir(parents=True, exist_ok=True)
    np.save(img_file, img0)
    np.save(stack_file, stack_arr)
    np.save(dem_file, dem)
    if albedo_prior is not None:
        np.save(alb_file, albedo_prior)
    meta_file.write_text(
        json.dumps(
            {
                "planet": p,
                "tile_id": tile_id,
                "lat_deg": lat_c,
                "lon_deg": lon_360,
                "span_km": span,
                "pixel_scale_m": pixel_scale_m,
                "sun_vec": sv0.tolist(),
                "sun_vecs": svs_arr.tolist(),
                "sun_az_deg": az0,
                "sun_el_deg": el0,
                "imagery_source": source_summary,
                "dem_source": spec["dem_label"],
                "view_sources": view_sources,
                "view_weights": view_weights,
                "view_blur_sigmas": view_blur_sigmas,
                "view_azimuths_deg": view_azimuths,
                "az_spread_deg": az_spread,
                "ode_coverage": ode_cov_dict,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return GlobalPlanetTile(
        tile_id=tile_id,
        lat_deg=lat_c,
        lon_deg=lon_360,
        span_km=span,
        pixel_scale_m=pixel_scale_m,
        image=img0,
        lola_dem_m=dem,
        sun_vec=sv0,
        sun_az_deg=az0,
        sun_el_deg=el0,
        imagery_source=source_summary,
        cache_hit=False,
        images=stack_arr,
        sun_vecs=svs_arr,
        view_sources=view_sources,
        view_weights=view_weights,
        view_blur_sigmas=view_blur_sigmas,
        view_azimuths_deg=view_azimuths,
        albedo_prior=albedo_prior,
        az_spread_deg=az_spread,
        ode_coverage=ode_cov_dict,
        planet=p,
        dem_source=spec["dem_label"],
    )


def solve_global_planet_tile(
    tile: GlobalPlanetTile,
    refine_steps: int = 40,
    neural_checkpoint: str | Path | None = None,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> dict[str, object]:
    """Reconstruct crisp planetary 3D topography for Moon, Mercury, or Mars via neural-physics SFS."""
    if tile.planet == "moon":
        return solve_global_moon_tile(
            tile,
            refine_steps=refine_steps,
            neural_checkpoint=neural_checkpoint,
            device=device,
            verbose=verbose,
        )

    cfg = get_planet_config(tile.planet)
    dev = torch.device(device)
    t0 = time.perf_counter()

    ckpt_candidates = [
        Path(neural_checkpoint) if neural_checkpoint is not None else None,
        Path("outputs/neural_prior/solar_unet_v1.pt"),
        Path(__file__).resolve().parent.parent.parent / "outputs" / "neural_prior" / "solar_unet_v1.pt",
    ]
    ckpt = next((p for p in ckpt_candidates if p is not None and p.exists()), None)
    model = load_neural_prior(ckpt, device=dev) if ckpt is not None else SolarConditionedUNet(base_ch=32).to(dev)

    stack_np, svs_np, view_weights, view_blurs = tile.get_multiview_stack()
    imgs_t = torch.from_numpy(stack_np).to(dev)
    svs_t = torch.from_numpy(svs_np).to(dev)
    dem_t = torch.from_numpy(tile.lola_dem_m).to(dev)
    alb_prior_t = torch.from_numpy(tile.albedo_prior).to(dev) if tile.albedo_prior is not None else None

    # Scale imagery gently into lunar-like reflectance range for zero-shot SolarConditionedUNet transfer
    scale_to_lunar = 0.12 / max(cfg.bond_albedo, 0.03)
    model.eval()
    t_nn = time.perf_counter()
    with torch.no_grad():
        h_nn, alb_nn_l, sig_nn = model(
            (imgs_t * scale_to_lunar).clamp(0.01, 0.50),
            svs_t,
            dem_t,
            pixel_scale=tile.pixel_scale_m,
        )
    neural_sec = time.perf_counter() - t_nn
    alb_nn = (alb_nn_l / scale_to_lunar).clamp(0.03, 0.92)
    init_alb = 0.50 * alb_nn + 0.50 * alb_prior_t if alb_prior_t is not None else alb_nn

    if refine_steps > 0:
        grid = MultiResHeightAlbedoGrid(
            base_height=h_nn.detach(),
            init_albedo=float(init_alb.mean().clamp(0.04, 0.88).item()),
            albedo_bounds=(0.02, float(min(0.96, max(0.45, cfg.bond_albedo * 1.65)))),
        ).to(dev)
        k_views = imgs_t.shape[0]
        log_gain = torch.zeros(k_views, device=dev, requires_grad=True)
        # Positive atmospheric sky-ambient term for dusty Mars vs near-zero on airless Mercury
        sky_init = cfg.ambient_sky_frac * cfg.bond_albedo if cfg.has_atmosphere else 0.0
        sky_ambient = torch.full((k_views,), sky_init, device=dev, requires_grad=True)

        lr = 0.035 * max(1.0, min(tile.pixel_scale_m / 2.0, 25.0))
        opt = torch.optim.Adam(
            [
                {"params": grid.parameters(), "lr": lr},
                {"params": [log_gain, sky_ambient], "lr": 0.015},
            ]
        )
        w_sum = max(sum(view_weights), 1e-6)
        w_norm = [w / w_sum for w in view_weights]
        nadir_view = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=svs_t.dtype)

        for _ in range(refine_steps):
            opt.zero_grad()
            h_pred, a_pred = grid()
            nrm = height_to_normals(h_pred, pixel_scale=tile.pixel_scale_m)
            gains = torch.exp(log_gain.clamp(-0.6, 0.6))
            amb = sky_ambient.clamp(min=0.0, max=0.15) if cfg.has_atmosphere else sky_ambient.clamp(-0.04, 0.04)
            ren_all = lunar_lambert_reflectance(nrm, a_pred, svs_t, nadir_view)

            loss_photo = torch.tensor(0.0, device=dev)
            for k in range(k_views):
                ren_k = gains[k] * ren_all[k] + amb[k]
                if view_blurs[k] >= 0.6:
                    ren_k = _gaussian_blur_2d(ren_k, sigma_px=view_blurs[k])
                loss_photo = loss_photo + w_norm[k] * F.smooth_l1_loss(ren_k, imgs_t[k], beta=0.02)

            dh_low = _gaussian_blur_2d(h_pred - dem_t, sigma_px=3.5)
            loss_prior = (dh_low ** 2).mean()
            gx_h = h_pred[:, 1:] - h_pred[:, :-1]
            gy_h = h_pred[1:, :] - h_pred[:-1, :]
            loss_smooth_h = (gx_h ** 2).mean() + (gy_h ** 2).mean()
            gx_a = a_pred[:, 1:] - a_pred[:, :-1]
            gy_a = a_pred[1:, :] - a_pred[:-1, :]
            loss_smooth_a = (gx_a ** 2).mean() + (gy_a ** 2).mean()
            loss_alb_prior = F.mse_loss(a_pred, alb_prior_t) if alb_prior_t is not None else torch.tensor(0.0, device=dev)
            loss_cal = 0.05 * (log_gain ** 2).mean() + 0.05 * ((sky_ambient - sky_init) ** 2).mean()

            # Scale smoothness weight inversely with pixel_scale^2 so large 100-150 m/px craters retain crisp relief
            s_norm = (20.0 / max(tile.pixel_scale_m, 1.0)) ** 2
            loss = (
                loss_photo
                + 1.5e-4 * s_norm * loss_prior
                + 4e-5 * s_norm * loss_smooth_h
                + 2.5e-2 * loss_smooth_a
                + 0.18 * loss_alb_prior
                + loss_cal
            )
            loss.backward()
            opt.step()

        with torch.no_grad():
            h_ref, a_ref = grid()
            h_ref, a_ref = h_ref.detach(), a_ref.detach()
            nrm_f = height_to_normals(h_ref, pixel_scale=tile.pixel_scale_m)
            gains_f = torch.exp(log_gain.clamp(-0.6, 0.6))
            amb_f = sky_ambient.clamp(min=0.0, max=0.15) if cfg.has_atmosphere else sky_ambient.clamp(-0.04, 0.04)
            ren_all_f = lunar_lambert_reflectance(nrm_f, a_ref, svs_t, nadir_view)
            resid_acc = torch.zeros_like(h_ref)
            psnr_views = []
            for k in range(k_views):
                ren_k = gains_f[k] * ren_all_f[k] + amb_f[k]
                if view_blurs[k] >= 0.6:
                    ren_k = _gaussian_blur_2d(ren_k, sigma_px=view_blurs[k])
                resid_acc = resid_acc + w_norm[k] * (ren_k - imgs_t[k]).abs()
                mse_k = float(((ren_k - imgs_t[k]) ** 2).mean().item())
                psnr_views.append(float(-10.0 * math.log10(max(mse_k, 1e-8))))
            sig_ref = (0.4 * sig_nn + resid_acc * tile.pixel_scale_m * 0.45).clamp(min=0.5)
            primary_psnr = psnr_views[0]
    else:
        h_ref, a_ref, sig_ref, primary_psnr = h_nn, init_alb, sig_nn, 0.0

    elapsed = time.perf_counter() - t0
    dz = (h_ref - dem_t).detach()
    dz_rms = float(torch.sqrt((dz * dz).mean()).item())
    if verbose:
        az_list = ", ".join(f"{a:.0f}°" for a in (tile.view_azimuths_deg or [tile.sun_az_deg]))
        ode_note = f" | ODE: {tile.ode_coverage['summary']}" if tile.ode_coverage else ""
        print(
            f"[GlobalPlanet:{tile.planet.upper()}] Reconstructed {tile.tile_id} ({imgs_t.shape[0]} view(s), "
            f"Δaz={tile.az_spread_deg:.0f}°, az=[{az_list}]) in {elapsed:.2f}s (neural {neural_sec*1000:.0f} ms) | "
            f"sub-DEM RMS={dz_rms:.1f} m | PSNR={primary_psnr:.2f} dB{ode_note}"
        )
    return {
        "height_mean": h_ref,
        "height_std": sig_ref,
        "albedo_mean": a_ref,
        "height_lola": dem_t,
        "neural_time_ms": neural_sec * 1000.0,
        "elapsed_sec": elapsed,
        "sub_lola_rms_m": dz_rms,
        "num_views": int(imgs_t.shape[0]),
        "az_spread_deg": float(tile.az_spread_deg),
        "primary_psnr_db": float(primary_psnr),
        "has_albedo_anchor": bool(tile.albedo_prior is not None),
    }
