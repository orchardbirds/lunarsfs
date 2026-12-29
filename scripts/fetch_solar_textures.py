"""Download real NASA/ESA/USGS 1024x512 equirectangular global textures for all Tier 1 Solar System worlds."""

from __future__ import annotations

import io
import os
from pathlib import Path

import certifi
import numpy as np
import rasterio
from PIL import Image, ImageEnhance
from rasterio.enums import Resampling

from lunarsfs.data.global_moon import USGS_MOON_WMS_URL, _curl_bytes
from lunarsfs.data.global_planet import USGS_S3_MOSAIC_BASE

os.environ["CURL_CA_BUNDLE"] = certifi.where()

REPO = Path(__file__).resolve().parent.parent
PKG_ASSETS = REPO / "src" / "lunarsfs" / "assets"
DOCS_ASSETS = REPO / "docs" / "assets"

TEXTURE_SOURCES: dict[str, dict] = {
    "phobos": {
        "file": "phobos_1024.jpg",
        "s3": USGS_S3_MOSAIC_BASE + "Phobos_Viking_Mosaic_40ppd_DLRcontrol.tif",
        "tint": (1.03, 0.98, 0.94),
    },
    "ceres": {
        "file": "ceres_1024.jpg",
        "s3": USGS_S3_MOSAIC_BASE + "Ceres_Dawn_FC_DLR_global_20ppd_Oct2015.tif",
        "tint": (0.98, 0.99, 1.02),
    },
    "vesta": {
        "file": "vesta_1024.jpg",
        "s3": USGS_S3_MOSAIC_BASE + "Vesta_Dawn_FC_HAMO_Mosaic_Global_74ppd.tif",
        "tint": (1.02, 1.00, 0.96),
    },
    "pluto": {
        "file": "pluto_1024.jpg",
        "wms": ("/maps/pluto/pluto_simp_cyl.map", "NEWHORIZONS_PLUTO_MOSAIC"),
        "tint": (1.10, 0.96, 0.86),
    },
    "charon": {
        "file": "charon_1024.jpg",
        "s3": USGS_S3_MOSAIC_BASE + "Charon_NewHorizons_Global_Mosaic_300m_Jul2017_8bit.tif",
        "tint": (1.00, 0.97, 0.96),
    },
    "europa": {
        "file": "europa_1024.jpg",
        "wms": ("/maps/jupiter/europa_simp_cyl.map", "GALILEO_VOYAGER"),
        "tint": (1.04, 1.00, 0.93),
    },
    "ganymede": {
        "file": "ganymede_1024.jpg",
        "s3": USGS_S3_MOSAIC_BASE + "Ganymede_Voyager_GalileoSSI_Global_ClrMosaic_1435m.tif",
        "tint": None,
    },
    "callisto": {
        "file": "callisto_1024.jpg",
        "wms": ("/maps/jupiter/callisto_simp_cyl.map", "GALILEO_VOYAGER"),
        "tint": (1.02, 0.97, 0.92),
    },
    "io": {
        "file": "io_1024.jpg",
        "wms": ("/maps/jupiter/io_simp_cyl.map", "SSI_VGR_color"),
        "tint": None,
    },
    "enceladus": {
        "file": "enceladus_1024.jpg",
        "wms": ("/maps/saturn/enceladus_simp_cyl.map", "CASSINI_100m"),
        "tint": (0.95, 0.99, 1.06),
    },
    "mimas": {
        "file": "mimas_1024.jpg",
        "wms": ("/maps/saturn/mimas_simp_cyl.map", "CASSINI_MIMAS_MOSAIC"),
        "tint": (0.97, 0.99, 1.03),
    },
    "iapetus": {
        "file": "iapetus_1024.jpg",
        "wms": ("/maps/saturn/iapetus_simp_cyl.map", "CASSINI_VOYAGER"),
        "tint": (1.03, 0.98, 0.94),
    },
    "rhea": {
        "file": "rhea_1024.jpg",
        "wms": ("/maps/saturn/rhea_simp_cyl.map", "CASSINI_VOYAGER"),
        "tint": (0.98, 0.99, 1.02),
    },
    "dione": {
        "file": "dione_1024.jpg",
        "wms": ("/maps/saturn/dione_simp_cyl.map", "CASSINI_VOYAGER"),
        "tint": (0.97, 0.99, 1.03),
    },
    "tethys": {
        "file": "tethys_1024.jpg",
        "wms": ("/maps/saturn/tethys_simp_cyl.map", "CASSINI"),
        "tint": (0.97, 0.99, 1.03),
    },
}


def fetch_wms_global(wms_map: str, layer: str) -> Image.Image:
    url = (
        f"{USGS_MOON_WMS_URL}?map={wms_map}"
        f"&SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap"
        f"&LAYERS={layer}&STYLES=&SRS=EPSG:4326"
        f"&BBOX=-180,-90,180,90&WIDTH=1024&HEIGHT=512&FORMAT=image/jpeg"
    )
    raw = _curl_bytes(url, timeout=45)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def fetch_s3_global(url: str) -> Image.Image:
    env = rasterio.Env(
        CURL_CA_BUNDLE=certifi.where(),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_USE_HEAD="NO",
        GDAL_HTTP_VERSION="1.1",
        GDAL_HTTP_TIMEOUT="45",
        GDAL_HTTP_MAX_RETRY="4",
    )
    with env, rasterio.open("/vsicurl/" + url) as ds:
        if ds.count >= 3:
            arr = ds.read([1, 2, 3], out_shape=(3, 512, 1024), resampling=Resampling.bilinear)
            arr = np.transpose(arr, (1, 2, 0)).astype(np.float32)
        else:
            band = ds.read(1, out_shape=(512, 1024), resampling=Resampling.bilinear).astype(np.float32)
            arr = np.stack([band, band, band], axis=-1)
    # Normalize cleanly to 0..255 preserving contrast while filling 0 nodata gaps gently
    nz = arr[arr > 1.0]
    if nz.size > 100:
        lo, hi = float(np.percentile(nz, 1.0)), float(np.percentile(nz, 99.5))
        med = float(np.median(nz))
        arr = np.where(arr <= 0.5, med * 0.45, arr)
        arr = np.clip((arr - lo) / max(hi - lo, 1.0) * 235.0 + 12.0, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def main() -> None:
    PKG_ASSETS.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    for body, spec in TEXTURE_SOURCES.items():
        fname = spec["file"]
        p1, p2 = PKG_ASSETS / fname, DOCS_ASSETS / fname
        if p1.exists() and p2.exists() and p1.stat().st_size > 10000:
            print(f"[SKIP] {body:10s} -> {fname} ({p1.stat().st_size // 1024} KB)")
            continue
        print(f"[FETCH] {body:10s} -> {fname}...", flush=True)
        try:
            if "wms" in spec:
                im = fetch_wms_global(*spec["wms"])
            else:
                im = fetch_s3_global(spec["s3"])
            if spec.get("tint"):
                arr = np.asarray(im, dtype=np.float32)
                for c, mult in enumerate(spec["tint"]):
                    arr[..., c] *= mult
                im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
            im = ImageEnhance.Contrast(im).enhance(1.06)
            im.save(p1, format="JPEG", quality=84, optimize=True)
            im.save(p2, format="JPEG", quality=84, optimize=True)
            print(f"  ✓ {fname}: {p1.stat().st_size // 1024} KB", flush=True)
        except Exception as exc:
            print(f"  ✗ {body} failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
