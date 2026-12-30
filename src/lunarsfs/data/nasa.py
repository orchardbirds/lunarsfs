"""Real NASA PDS / LROC NAC + Stereo DTM streaming loader for multiple iconic lunar sites.

Supports:
1. Built-in catalog of verified NASA PDS4 `SDPPHO` (map-projected multi-illumination
   LROC NAC photometric stacks) + matching `SDNDTM` stereo DTMs hosted on NASA's
   AWS Cloud PDS (`pds.mcp.nasa.gov`):
     - apollo11      : Tranquility Base (0.6741°N, 23.4730°E)
     - apollo17      : Taurus-Littrow Valley (20.1908°N, 30.7717°E)
     - apollo16      : Descartes Highlands (-8.9730°S, 15.5002°E)
     - reiner_gamma  : Reiner Gamma Lunar Swirl (7.5000°N, 301.0000°E)
     - apollo15_sivb : Apollo 15 S-IVB Rocket Impact (-1.5100°S, 348.1200°E)
     - king_crater   : King Crater Ejecta & Melt (4.0593°N, 122.8657°E)
2. Polite 2-request HTTP Range slicing of PDS3 BSQ `.IMG` files (no USGS ISIS setup
   and no GDAL `/vsicurl/` per-row rate-limit storms).
3. Generic GeoTIFF + JSON manifest loader for any local lunar dataset.
"""

from __future__ import annotations

import json
import math
import os
import re
import ssl
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lunarsfs.data.synthetic import SyntheticLunarScene, _gaussian_blur_2d
from lunarsfs.physics.ephemeris import lunar_sun_az_el
from lunarsfs.physics.normals import sun_vector_from_az_el


NASA_CLOUD_LROC_BASE = (
    "https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/"
    "pds4/lroc/lro-l-lroc-5-rdr/LROLRC_2001/DATA/SDP"
)
ODE_API_BASE = "https://oderest.rsl.wustl.edu/live2/"


@dataclass(frozen=True)
class LunarSiteSpec:
    """Catalog entry for a verified NASA PDS multi-illumination lunar site."""

    key: str
    title: str
    description: str
    lat_deg: float
    lon_deg: float
    pho_folder: str
    dtm_rel_path: str | None = None
    dtm_res_label: str = "2 m/px"


LUNAR_SITE_CATALOG: dict[str, LunarSiteSpec] = {
    "apollo11": LunarSiteSpec(
        key="apollo11",
        title="Apollo 11 — Tranquility Base",
        description="First crewed lunar landing site (Eagle LM & Little West Crater, Mare Tranquillitatis)",
        lat_deg=0.6741,
        lon_deg=23.4730,
        pho_folder="E010N0230",
        dtm_rel_path="NAC_DTM/APOLLO11/NAC_DTM_APOLLO11.TIF",
        dtm_res_label="2 m/px",
    ),
    "apollo17": LunarSiteSpec(
        key="apollo17",
        title="Apollo 17 — Taurus-Littrow Valley",
        description="Final Apollo landing site (Challenger LM, valley floor craters & boulders)",
        lat_deg=20.1908,
        lon_deg=30.7717,
        pho_folder="E199N0308",
        dtm_rel_path="NAC_DTM/APOLLO17_2M/NAC_DTM_APOLLO17_2M.TIF",
        dtm_res_label="2 m/px",
    ),
    "apollo16": LunarSiteSpec(
        key="apollo16",
        title="Apollo 16 — Descartes Highlands",
        description="Lunar highlands landing site (Orion LM & rugged highland craters)",
        lat_deg=-8.9730,
        lon_deg=15.5002,
        pho_folder="E090S0155",
        dtm_rel_path="NAC_DTM/APOLLO16/NAC_DTM_APOLLO16.TIF",
        dtm_res_label="2 m/px",
    ),
    "reiner_gamma": LunarSiteSpec(
        key="reiner_gamma",
        title="Reiner Gamma — Lunar Magnetic Swirl",
        description="Iconic high-albedo magnetic anomaly testing pure albedo vs. slope disentanglement",
        lat_deg=7.5000,
        lon_deg=301.0000,
        pho_folder="E074N3010",
        dtm_rel_path="NAC_DTM/REINER/NAC_DTM_REINER.TIF",
        dtm_res_label="5 m/px",
    ),
    "apollo15_sivb": LunarSiteSpec(
        key="apollo15_sivb",
        title="Apollo 15 S-IVB Impact Crater",
        description="Fresh artificial rocket-stage impact crater with bright ejecta rays",
        lat_deg=-1.5100,
        lon_deg=348.1200,
        pho_folder="E009S3481",
        dtm_rel_path=None,
    ),
    "king_crater": LunarSiteSpec(
        key="king_crater",
        title="King Crater Ejecta & Impact Melt",
        description="Fresh farside impact melt flows and blocky crater ejecta",
        lat_deg=4.0593,
        lon_deg=122.8657,
        pho_folder="E041N1229",
        dtm_rel_path=None,
    ),
}


@dataclass
class GeoMetadata:
    """Optional geospatial metadata preserved for GeoTIFF export."""

    crs_wkt: str | None = None
    transform: tuple[float, float, float, float, float, float] | None = None
    center_lat: float | None = None
    center_lon: float | None = None
    site_name: str = "lunar_site"
    dtm_res_label: str = "2 m/px"
    has_reference_dtm: bool = True


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _latlon_to_equirectangular_moon(
    lat_deg: float,
    lon_deg: float,
    std_parallel_deg: float = 0.0,
    central_meridian_deg: float = 180.0,
    radius_m: float = 1737400.0,
) -> tuple[float, float]:
    """Project selenographic (lat, lon) to LROC Equirectangular Moon (x, y) meters."""
    deg2rad = math.pi / 180.0
    dlon = lon_deg - central_meridian_deg
    while dlon > 180.0:
        dlon -= 360.0
    while dlon < -180.0:
        dlon += 360.0
    x = radius_m * (dlon * deg2rad) * math.cos(std_parallel_deg * deg2rad)
    y = radius_m * (lat_deg * deg2rad)
    return x, y


def _moon_equirectangular_wkt(std_parallel_deg: float, central_meridian_deg: float) -> str:
    return (
        'PROJCS["Equirectangular Moon",'
        'GEOGCS["GCS_Moon",DATUM["D_Moon",SPHEROID["Moon_localRadius",1737400,0]],'
        'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]],'
        'PROJECTION["Equirectangular"],'
        f'PARAMETER["standard_parallel_1",{std_parallel_deg}],'
        f'PARAMETER["central_meridian",{central_meridian_deg}],'
        'PARAMETER["false_easting",0],PARAMETER["false_northing",0],'
        'UNIT["metre",1]]'
    )


_PDS_HEADER_CACHE: dict[str, dict[str, float]] = {}
_LAST_PDS_REQ_TS: float = 0.0


def _pds_range_get(
    url: str,
    byte_range: str,
    ctx: ssl.SSLContext,
    timeout: int = 45,
    min_interval_sec: float = 1.0,
    max_attempts: int = 3,
) -> bytes:
    """Polite HTTP Range GET with automatic NASA CloudFront 429 / 503 exponential backoff."""
    global _LAST_PDS_REQ_TS
    last_exc: Exception | None = None
    for att in range(1, max_attempts + 1):
        wait_gap = min_interval_sec - (time.perf_counter() - _LAST_PDS_REQ_TS)
        if wait_gap > 0:
            time.sleep(wait_gap)
        req = urllib.request.Request(
            url,
            headers={"Range": f"bytes={byte_range}", "User-Agent": "LunarSFS/0.7"},
        )
        try:
            _LAST_PDS_REQ_TS = time.perf_counter()
            return urllib.request.urlopen(req, timeout=timeout, context=ctx).read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 502, 503, 504) and att < max_attempts:
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                backoff = float(retry_hdr) if (retry_hdr and retry_hdr.isdigit()) else min(30.0, 10.0 * att)
                time.sleep(backoff)
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if att < max_attempts:
                time.sleep(2.0 * att)
                continue
            raise
    raise RuntimeError(f"PDS Range GET failed for {url}: {last_exc}")


def _read_pds3_header(img_url: str, ctx: ssl.SSLContext) -> dict[str, float]:
    """Read first 8 KB of a PDS3 .IMG (cached in-memory) to parse exact projection & raster parameters."""
    if img_url in _PDS_HEADER_CACHE:
        return _PDS_HEADER_CACHE[img_url]
    raw = _pds_range_get(img_url, "0-8191", ctx=ctx, timeout=25)
    hdr = raw.decode("latin1", errors="ignore")

    def _get(key: str, default: float | None = None) -> float:
        m = re.search(rf"{re.escape(key)}\s*=\s*([-+]?[0-9]*\.?[0-9]+)", hdr)
        if not m:
            if default is not None:
                return default
            raise ValueError(f"Missing PDS3 key {key}")
        return float(m.group(1))

    parsed = {
        "record_bytes": _get("RECORD_BYTES"),
        "img_rec": _get("^IMAGE"),
        "lines": _get("LINES"),
        "samples": _get("LINE_SAMPLES"),
        "map_scale": _get("MAP_SCALE"),
        "line_off": _get("LINE_PROJECTION_OFFSET"),
        "samp_off": _get("SAMPLE_PROJECTION_OFFSET"),
        "center_lat": _get("CENTER_LATITUDE", 0.0),
        "center_lon": _get("CENTER_LONGITUDE", 180.0),
    }
    _PDS_HEADER_CACHE[img_url] = parsed
    return parsed


def _fetch_pds3_band1_window(
    img_url: str,
    center_lat: float,
    center_lon: float,
    half_extent_m: float,
    out_size: int,
    ctx: ssl.SSLContext,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Stream an exact Band-1 cutout from a PDS3 BSQ PC_REAL .IMG in ONLY 2 HTTP Range requests."""
    hdr = _read_pds3_header(img_url, ctx)
    rec_bytes = int(hdr["record_bytes"])
    img_rec = int(hdr["img_rec"])
    lines = int(hdr["lines"])
    samples = int(hdr["samples"])
    map_scale = hdr["map_scale"]
    line_off = hdr["line_off"]
    samp_off = hdr["samp_off"]

    cx, cy = _latlon_to_equirectangular_moon(
        center_lat,
        center_lon,
        std_parallel_deg=hdr["center_lat"],
        central_meridian_deg=hdr["center_lon"],
    )
    left, right = cx - half_extent_m, cx + half_extent_m
    bottom, top = cy - half_extent_m, cy + half_extent_m

    # Exact PDS3 Equirectangular Moon pixel-edge origin (matches GDAL/rasterio to 0.000 m)
    img_left = -(samp_off + 0.5) * map_scale
    img_top = (line_off + 0.5) * map_scale

    c0 = int(math.floor((left - img_left) / map_scale))
    c1 = int(math.ceil((right - img_left) / map_scale))
    r0 = int(math.floor((img_top - top) / map_scale))
    r1 = int(math.ceil((img_top - bottom) / map_scale))

    if r0 < 0 or c0 < 0 or r1 > lines or c1 > samples or r1 <= r0 or c1 <= c0:
        return np.zeros((out_size, out_size), dtype=np.float32), 0.0, hdr

    # Request 2: ONE single contiguous byte range covering rows [r0, r1) of Band 1
    data_start = (img_rec - 1) * rec_bytes
    row_bytes = samples * 4
    byte_start = data_start + r0 * row_bytes
    byte_end = data_start + r1 * row_bytes - 1

    raw = _pds_range_get(img_url, f"{byte_start}-{byte_end}", ctx=ctx, timeout=45)
    strip = np.frombuffer(raw, dtype="<f4").reshape(r1 - r0, samples)
    crop = strip[:, c0:c1].copy()

    valid = np.isfinite(crop) & (crop > -1e20) & (crop >= 0.0) & (crop < 2.0)
    valid_frac = float(valid.mean())
    if valid_frac < 0.995:
        return np.zeros((out_size, out_size), dtype=np.float32), valid_frac, hdr

    if not np.all(valid):
        crop = np.where(valid, crop, float(np.median(crop[valid])))

    if crop.shape != (out_size, out_size):
        t = torch.from_numpy(crop).unsqueeze(0).unsqueeze(0)
        crop = (
            torch.nn.functional.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=True)[0, 0]
            .numpy()
            .astype(np.float32)
        )
    return crop.astype(np.float32), valid_frac, hdr


def _ode_query_products(
    pt: str,
    lat: float,
    lon_360: float,
    radius_deg: float,
    ctx: ssl.SSLContext,
    limit: int = 120,
) -> list[dict[str, object]]:
    """Query NASA PDS ODE for LRO LROC products overlapping a lat/lon bounding box."""
    cos_lat = max(math.cos(math.radians(lat)), 0.05)
    dlon = min(30.0, radius_deg / cos_lat)
    minlat = max(-90.0, lat - radius_deg)
    maxlat = min(90.0, lat + radius_deg)
    wlon = (lon_360 - dlon) % 360.0
    elon = (lon_360 + dlon) % 360.0
    # Avoid wrap-around query split near 0/360 by clamping cleanly
    if wlon > elon:
        wlon, elon = max(0.0, lon_360 - dlon), min(360.0, lon_360 + dlon)
    ode_url = (
        f"{ODE_API_BASE}?target=moon&query=product&results=mf&output=JSON"
        f"&ihid=LRO&iid=LROC&pt={pt}"
        f"&minlat={minlat:.4f}&maxlat={maxlat:.4f}"
        f"&westernlon={wlon:.4f}&easternlon={elon:.4f}&limit={limit}"
    )
    ode_data = json.loads(urllib.request.urlopen(ode_url, timeout=30, context=ctx).read().decode())
    prods = ode_data.get("ODEResults", {}).get("Products", {})
    prods = prods.get("Product", []) if isinstance(prods, dict) else []
    if isinstance(prods, dict):
        prods = [prods]
    return prods


def _discover_stereo_dtm_url(
    lat: float,
    lon_360: float,
    ctx: ssl.SSLContext,
) -> tuple[str, str, str] | None:
    """Query NASA ODE `SDNDTM` to find an overlapping LROC stereo DTM GeoTIFF (if any)."""
    try:
        prods = _ode_query_products("SDNDTM", lat, lon_360, radius_deg=0.015, ctx=ctx, limit=25)
    except Exception:
        return None

    best: tuple[float, str, str, str] | None = None
    for p in prods:
        pf = p.get("Product_files", {}).get("Product_file", [])
        if isinstance(pf, dict):
            pf = [pf]
        for f in pf:
            fname = str(f.get("FileName", ""))
            url = str(f.get("URL", ""))
            if not fname.upper().endswith(".TIF") or "DTM" not in fname.upper():
                continue
            # Prefer higher resolution (smaller pixel scale); parse e.g. NAC_DTM_...
            res_m = float(p.get("Map_scale") or 0.0)
            if res_m <= 0.0:
                res_m = 5.0
            # Rewrite ASU PDS URL to NASA AWS Cloud PDS mirror when path matches SDP/NAC_DTM/...
            m = re.search(r"(NAC_DTM/[^\s]+?\.TIF)$", url, flags=re.IGNORECASE)
            cloud_url = f"{NASA_CLOUD_LROC_BASE}/{m.group(1)}" if m else url
            res_label = f"{res_m:.0f} m/px" if res_m >= 1.0 else f"{res_m:.1f} m/px"
            if best is None or res_m < best[0]:
                best = (res_m, cloud_url, url, res_label)
    if best is None:
        return None
    return best[1], best[2], best[3]


def find_nearest_nac_pho_sites(
    center_lat: float,
    center_lon: float,
    radii_deg: tuple[float, ...] = (0.25, 1.0, 3.0, 8.0),
    max_results: int = 5,
) -> list[dict[str, object]]:
    """Search NASA PDS ODE around `(center_lat, center_lon)` for nearby `NAC_PHO` stacks."""
    ctx = _ssl_context()
    lon_360 = center_lon % 360.0
    found: dict[str, dict[str, object]] = {}

    for rad in radii_deg:
        try:
            prods = _ode_query_products("SDPPHO", center_lat, lon_360, radius_deg=rad, ctx=ctx, limit=200)
        except Exception:
            continue
        for p in prods:
            pname = str(p.get("Product_name", ""))
            m = re.match(r"^NAC_PHO_([A-Z0-9]+)_M.*\.IMG$", pname, flags=re.IGNORECASE)
            if not m:
                continue
            folder = m.group(1).upper()
            plat = float(p.get("Center_latitude", center_lat))
            plon = float(p.get("Center_longitude", lon_360)) % 360.0
            # Great-circle distance on Moon (R = 1737.4 km)
            dlat = math.radians(plat - center_lat)
            dlon = math.radians(((plon - lon_360 + 180.0) % 360.0) - 180.0)
            a = (
                math.sin(dlat / 2.0) ** 2
                + math.cos(math.radians(center_lat)) * math.cos(math.radians(plat)) * math.sin(dlon / 2.0) ** 2
            )
            dist_km = 2.0 * 1737.4 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
            entry = found.setdefault(
                folder,
                {"pho_folder": folder, "lat_deg": plat, "lon_deg": plon, "dist_km": dist_km, "count": 0},
            )
            entry["count"] = int(entry["count"]) + 1
            if dist_km < float(entry["dist_km"]):
                entry["dist_km"] = dist_km
                entry["lat_deg"] = plat
                entry["lon_deg"] = plon
        if any(int(v["count"]) >= 4 for v in found.values()):
            break

    ranked = [v for v in found.values() if int(v["count"]) >= 4]
    ranked.sort(key=lambda v: float(v["dist_km"]))
    return ranked[:max_results]


def fetch_lunar_coordinate_stack(
    center_lat: float,
    center_lon: float,
    cache_dir: str | Path | None = None,
    size_px: int = 160,
    max_views: int = 8,
    min_elevation_deg: float = 12.0,
    max_elevation_deg: float = 55.0,
    snap_nearest: bool = False,
    site_name: str | None = None,
    pho_folder: str | None = None,
    dtm_rel_path: str | None = None,
    dtm_res_label: str = "2 m/px",
    verbose: bool = True,
) -> Path:
    """Stream a real NASA LROC NAC_PHO multi-illumination stack for ANY lunar `(lat, lon)`.

    Automatically discovers overlapping NASA PDS `SDPPHO` multi-sun observations and any
    matching `SDNDTM` stereo DTM via NASA ODE. If the exact coordinate is not covered by a
    map-projected `NAC_PHO` stack, either snaps to the nearest verified stack (`snap_nearest=True`)
    or raises an informative error listing the closest NASA stacks and their coordinates.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds as window_from_bounds

    lat = float(center_lat)
    lon_360 = float(center_lon) % 360.0
    slug = f"lat{lat:+.3f}_lon{lon_360:.3f}".replace("+", "N").replace("-", "S").replace(".", "p")
    cache_path = Path(cache_dir) if cache_dir is not None else Path("data") / slug
    manifest_path = cache_path / "manifest.json"
    if manifest_path.exists():
        if verbose:
            print(f"Using cached NASA lunar stack at {manifest_path}")
        return manifest_path

    cache_path.mkdir(parents=True, exist_ok=True)
    ctx = _ssl_context()
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".IMG,.TIF,.img,.tif"
    os.environ["GDAL_HTTP_VERSION"] = "1.1"
    os.environ["GDAL_HTTP_TIMEOUT"] = "30"
    os.environ["GDAL_HTTP_MAX_RETRY"] = "3"

    label = site_name or f"Lunar Site ({lat:+.4f}°, {lon_360:.4f}°E)"
    if verbose:
        print(f"Querying NASA PDS ODE for {label}...")

    prods = _ode_query_products("SDPPHO", lat, lon_360, radius_deg=0.012, ctx=ctx, limit=150)

    def _collect_candidates(
        raw_prods: list[dict[str, object]],
        q_lat: float,
        q_lon: float,
        target_folder: str | None,
    ) -> tuple[str | None, list[dict[str, object]]]:
        by_folder: dict[str, list[dict[str, object]]] = {}
        for p in raw_prods:
            pname = str(p.get("Product_name", ""))
            m = re.match(r"^NAC_PHO_([A-Z0-9]+)_(M.+)\.IMG$", pname, flags=re.IGNORECASE)
            if not m:
                continue
            fld = m.group(1).upper()
            if target_folder is not None and fld != target_folder.upper():
                continue
            nac_id = m.group(2)
            obs_time = str(p.get("Observation_time") or p.get("UTC_start_time") or "")
            if not obs_time:
                continue
            az, el = lunar_sun_az_el(q_lat, q_lon, obs_time)
            if not (min_elevation_deg <= el <= max_elevation_deg):
                continue

            pf = p.get("Product_files", {}).get("Product_file", [])
            if isinstance(pf, dict):
                pf = [pf]
            pho_cloud_base = f"{NASA_CLOUD_LROC_BASE}/NAC_PHO/{fld}"
            ode_img_url = next(
                (str(f.get("URL")) for f in pf if str(f.get("FileName", "")).upper() == pname.upper()),
                f"{pho_cloud_base}/{pname}",
            )
            by_folder.setdefault(fld, []).append(
                {
                    "nac_id": nac_id,
                    "cloud_url": f"{pho_cloud_base}/{pname}",
                    "url": ode_img_url,
                    "start_time": obs_time,
                    "sun_az_deg": az,
                    "sun_el_deg": el,
                }
            )
        if not by_folder:
            return None, []
        # Pick the folder with best morning+afternoon coverage, breaking ties by total views
        def _score(items: list[dict[str, object]]) -> tuple[int, int]:
            e = sum(1 for c in items if float(c["sun_az_deg"]) < 180.0)
            w = sum(1 for c in items if float(c["sun_az_deg"]) >= 180.0)
            return (min(e, w), len(items))

        best_folder = max(by_folder.keys(), key=lambda k: _score(by_folder[k]))
        return best_folder, by_folder[best_folder]

    chosen_folder, candidates = _collect_candidates(prods, lat, lon_360, pho_folder)

    if len(candidates) < 4:
        nearby = find_nearest_nac_pho_sites(lat, lon_360)
        if snap_nearest and nearby:
            best_near = nearby[0]
            lat = float(best_near["lat_deg"])
            lon_360 = float(best_near["lon_deg"])
            chosen_folder = str(best_near["pho_folder"])
            if verbose:
                print(
                    f"  No direct NAC_PHO stack at exact coordinates; snapping {best_near['dist_km']:.1f} km "
                    f"to nearest NASA stack {chosen_folder} ({lat:+.4f}°, {lon_360:.4f}°E)..."
                )
            prods = _ode_query_products("SDPPHO", lat, lon_360, radius_deg=0.02, ctx=ctx, limit=150)
            chosen_folder, candidates = _collect_candidates(prods, lat, lon_360, chosen_folder)
            if site_name is None:
                label = f"NASA NAC_PHO {chosen_folder} ({lat:+.4f}°, {lon_360:.4f}°E)"
        else:
            hint_lines = [
                f"  - {s['pho_folder']}: ({s['lat_deg']:+.4f}°, {s['lon_deg']:.4f}°E) — "
                f"{s['dist_km']:.1f} km away ({s['count']} views)"
                for s in nearby
            ]
            hint = (
                "\nNearest verified NASA multi-illumination NAC_PHO stacks:\n" + "\n".join(hint_lines)
                + "\nRe-run with `--snap-nearest` to automatically reconstruct the closest stack."
                if hint_lines
                else "\nTip: For South Pole PSRs (lat <= -80°), use `--mode shadowcam`, or run `lunarsfs sites`."
            )
            raise RuntimeError(
                f"Only found {len(candidates)} overlapping NASA NAC_PHO views at ({lat:+.4f}°, {lon_360:.4f}°E).{hint}"
            )

    if len(candidates) < 4 or chosen_folder is None:
        raise RuntimeError(f"Only found {len(candidates)} overlapping NAC_PHO views for {label}.")

    # Interleave morning (East sun) and afternoon (West sun) views across elevation range
    east_views = sorted([c for c in candidates if float(c["sun_az_deg"]) < 180.0], key=lambda c: float(c["sun_el_deg"]))
    west_views = sorted([c for c in candidates if float(c["sun_az_deg"]) >= 180.0], key=lambda c: float(c["sun_el_deg"]))

    def _pick_spread(pool: list[dict[str, object]], k: int) -> list[dict[str, object]]:
        if len(pool) <= k:
            return pool
        idxs = np.linspace(0, len(pool) - 1, k).round().astype(int)
        return [pool[int(i)] for i in idxs]

    e_sel = _pick_spread(east_views, max(4, max_views + 2))
    w_sel = _pick_spread(west_views, max(4, max_views + 2))
    ordered: list[dict[str, object]] = []
    for idx in range(max(len(e_sel), len(w_sel))):
        if idx < len(e_sel):
            ordered.append(e_sel[idx])
        if idx < len(w_sel):
            ordered.append(w_sel[idx])

    if verbose:
        print(
            f"Found {len(candidates)} overlapping NAC_PHO views in {chosen_folder} "
            f"({len(east_views)} morning, {len(west_views)} afternoon)."
        )
        print(f"Streaming {size_px}x{size_px} cutouts from NASA Cloud PDS...")

    # Peek at the first candidate header to learn exact native map_scale & projection parameters
    first_hdr = None
    for mirror_url in (str(ordered[0]["cloud_url"]), str(ordered[0]["url"])):
        try:
            first_hdr = _read_pds3_header(mirror_url, ctx)
            break
        except Exception:
            continue
    if first_hdr is None:
        raise RuntimeError(f"Could not read PDS3 header for {ordered[0]['nac_id']}.")

    pixel_scale = float(first_hdr["map_scale"])
    half_extent = 0.5 * size_px * pixel_scale
    std_par = float(first_hdr["center_lat"])
    cent_mer = float(first_hdr["center_lon"])
    cx, cy = _latlon_to_equirectangular_moon(lat, lon_360, std_parallel_deg=std_par, central_meridian_deg=cent_mer)
    left, right = cx - half_extent, cx + half_extent
    bottom, top = cy - half_extent, cy + half_extent

    target_transform = from_bounds(left, bottom, right, top, size_px, size_px)
    target_crs_wkt = _moon_equirectangular_wkt(std_par, cent_mer)

    saved_views: list[dict[str, object]] = []
    for cand in ordered:
        if len(saved_views) >= max_views:
            break
        nac_id = str(cand["nac_id"])
        tif_name = f"{nac_id}.tif"
        tif_path = cache_path / tif_name

        if tif_path.exists():
            with rasterio.open(tif_path) as existing:
                band1 = existing.read(1).astype(np.float32)
            saved_views.append(
                {
                    "nac_id": nac_id,
                    "file": tif_name,
                    "start_time": cand["start_time"],
                    "sun_az_deg": round(float(cand["sun_az_deg"]), 3),
                    "sun_el_deg": round(float(cand["sun_el_deg"]), 3),
                    "mean_radiance": round(float(band1.mean()), 5),
                }
            )
            if verbose:
                print(f"  Reused cached {nac_id}: az={cand['sun_az_deg']:.1f}°, el={cand['sun_el_deg']:.1f}°")
            continue

        band1 = None
        valid_frac = 0.0
        last_exc: Exception | None = None
        for mirror_url in (str(cand["cloud_url"]), str(cand["url"])):
            try:
                band1, valid_frac, _ = _fetch_pds3_band1_window(
                    mirror_url, lat, lon_360, half_extent, size_px, ctx
                )
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(0.4)

        if band1 is None:
            if verbose:
                print(f"  Warning: failed reading {nac_id}: {last_exc}")
            continue
        if valid_frac < 0.995:
            if verbose:
                print(f"  Skipping {nac_id} (valid coverage {valid_frac*100:.1f}%)")
            continue

        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=size_px,
            width=size_px,
            count=1,
            dtype="float32",
            crs=target_crs_wkt,
            transform=target_transform,
        ) as dst:
            dst.write(band1, 1)

        saved_views.append(
            {
                "nac_id": nac_id,
                "file": tif_name,
                "start_time": cand["start_time"],
                "sun_az_deg": round(float(cand["sun_az_deg"]), 3),
                "sun_el_deg": round(float(cand["sun_el_deg"]), 3),
                "mean_radiance": round(float(band1.mean()), 5),
            }
        )
        if verbose:
            print(
                f"  Saved {nac_id}: az={cand['sun_az_deg']:.1f}°, "
                f"el={cand['sun_el_deg']:.1f}°, mean I/F={band1.mean():.4f}"
            )

    if len(saved_views) < 4:
        raise RuntimeError(f"Only retrieved {len(saved_views)} valid cutouts for {label} (need >= 4).")

    # 3. Stream matching NASA Stereo DTM (catalog path OR automatic ODE SDNDTM discovery!)
    ref_dtm_name: str | None = None
    dtm_source_name: str | None = None
    datum_offset_m = 0.0
    dtm_urls: list[str] = []
    if dtm_rel_path is not None:
        dtm_urls = [f"{NASA_CLOUD_LROC_BASE}/{dtm_rel_path}"]
        dtm_source_name = dtm_rel_path.split("/")[-1]
    else:
        discovered = _discover_stereo_dtm_url(lat, lon_360, ctx)
        if discovered is not None:
            dtm_urls = [discovered[0], discovered[1]]
            dtm_res_label = discovered[2]
            dtm_source_name = discovered[0].split("/")[-1]

    if dtm_urls:
        if verbose:
            print(f"Streaming matching NASA stereo DTM ({dtm_source_name})...")
        dtm_path = cache_path / "reference_dtm.tif"
        for dtm_url in dtm_urls:
            try:
                with rasterio.open("/vsicurl/" + dtm_url) as dtm_src:
                    actual_res = float(abs(dtm_src.res[0])) if dtm_src.res else 0.0
                    if actual_res > 0.0:
                        dtm_res_label = f"{actual_res:.0f} m/px" if actual_res >= 1.0 else f"{actual_res:.1f} m/px"
                    if dtm_src.crs is not None:
                        d_left, d_bottom, d_right, d_top = transform_bounds(
                            target_crs_wkt, dtm_src.crs, left, bottom, right, top
                        )
                    else:
                        d_left, d_bottom, d_right, d_top = left, bottom, right, top
                    win = window_from_bounds(d_left, d_bottom, d_right, d_top, transform=dtm_src.transform)
                    dtm_arr = dtm_src.read(
                        1,
                        window=win,
                        out_shape=(size_px, size_px),
                        resampling=Resampling.cubic,
                        boundless=True,
                        fill_value=np.nan,
                    ).astype(np.float32)

                valid_dtm = np.isfinite(dtm_arr) & (dtm_arr > -1e20)
                if valid_dtm.any():
                    if not np.all(valid_dtm):
                        dtm_arr = np.where(valid_dtm, dtm_arr, float(np.median(dtm_arr[valid_dtm])))
                    datum_offset_m = float(dtm_arr.mean())
                    dtm_rel = (dtm_arr - datum_offset_m).astype(np.float32)
                    with rasterio.open(
                        dtm_path,
                        "w",
                        driver="GTiff",
                        height=size_px,
                        width=size_px,
                        count=1,
                        dtype="float32",
                        crs=target_crs_wkt,
                        transform=target_transform,
                    ) as dst:
                        dst.write(dtm_rel, 1)
                    ref_dtm_name = dtm_path.name
                    break
            except Exception as exc:
                if verbose:
                    print(f"  Warning: could not fetch stereo DTM from {dtm_url} ({exc})")

    manifest = {
        "site_key": slug,
        "site_name": label,
        "source": f"NASA PDS LRO LROC NAC_PHO ({chosen_folder})"
        + (f" + {dtm_source_name}" if ref_dtm_name and dtm_source_name else ""),
        "center_lat": lat,
        "center_lon": lon_360,
        "pixel_scale_m": pixel_scale,
        "size_px": size_px,
        "datum_offset_m": datum_offset_m,
        "dtm_res_label": dtm_res_label if ref_dtm_name else "flat-prior",
        "crs_wkt": target_crs_wkt,
        "transform": list(target_transform)[:6],
        "reference_dtm": ref_dtm_name,
        "views": saved_views,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if verbose:
        print(f"Cached real NASA {label} dataset ({len(saved_views)} views) -> {manifest_path}")
    return manifest_path


def fetch_nasa_site_stack(
    site_key: str = "apollo17",
    cache_dir: str | Path | None = None,
    center_lat: float | None = None,
    center_lon: float | None = None,
    size_px: int = 160,
    max_views: int = 8,
    min_elevation_deg: float = 12.0,
    max_elevation_deg: float = 55.0,
    verbose: bool = True,
) -> Path:
    """Stream a real NASA LROC NAC_PHO multi-illumination stack (+ stereo DTM) for any catalog site."""
    if site_key not in LUNAR_SITE_CATALOG:
        raise ValueError(
            f"Unknown site {site_key!r}. Available sites: {', '.join(sorted(LUNAR_SITE_CATALOG))}"
        )
    spec = LUNAR_SITE_CATALOG[site_key]
    lat = spec.lat_deg if center_lat is None else center_lat
    lon = spec.lon_deg if center_lon is None else center_lon
    cache_path = Path(cache_dir) if cache_dir is not None else Path("data") / site_key
    return fetch_lunar_coordinate_stack(
        center_lat=lat,
        center_lon=lon,
        cache_dir=cache_path,
        size_px=size_px,
        max_views=max_views,
        min_elevation_deg=min_elevation_deg,
        max_elevation_deg=max_elevation_deg,
        snap_nearest=False,
        site_name=spec.title,
        pho_folder=spec.pho_folder,
        dtm_rel_path=spec.dtm_rel_path,
        dtm_res_label=spec.dtm_res_label,
        verbose=verbose,
    )


def fetch_apollo17_stack(
    cache_dir: str | Path = "data/apollo17",
    center_lat: float = 20.1908,
    center_lon: float = 30.7717,
    size_px: int = 160,
    max_views: int = 8,
    min_elevation_deg: float = 12.0,
    max_elevation_deg: float = 55.0,
    verbose: bool = True,
) -> Path:
    """Convenience wrapper fetching the Apollo 17 Taurus-Littrow benchmark stack."""
    return fetch_nasa_site_stack(
        site_key="apollo17",
        cache_dir=cache_dir,
        center_lat=center_lat,
        center_lon=center_lon,
        size_px=size_px,
        max_views=max_views,
        min_elevation_deg=min_elevation_deg,
        max_elevation_deg=max_elevation_deg,
        verbose=verbose,
    )


def load_geotiff_stack(
    manifest_path: str | Path,
    holdout_indices: list[int] | None = None,
    lola_blur_sigma_m: float = 16.0,
    device: torch.device | str = "cpu",
) -> tuple[SyntheticLunarScene, GeoMetadata]:
    """Load any local lunar GeoTIFF stack + manifest.json into a LunarSFS scene."""
    import rasterio

    manifest_path = Path(manifest_path)
    base_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    device = torch.device(device)

    pixel_scale = float(manifest["pixel_scale_m"])
    views_meta = manifest["views"]
    if len(views_meta) < 3:
        raise ValueError("Need at least 3 illumination views in manifest.")

    images_np: list[np.ndarray] = []
    az_el_all: list[tuple[float, float]] = []
    for v in views_meta:
        with rasterio.open(base_dir / v["file"]) as src:
            arr = src.read(1).astype(np.float32)
        images_np.append(arr)
        az_el_all.append((float(v["sun_az_deg"]), float(v["sun_el_deg"])))

    H, W = images_np[0].shape
    if manifest.get("reference_dtm"):
        with rasterio.open(base_dir / manifest["reference_dtm"]) as src:
            dtm_np = src.read(1).astype(np.float32)
        height_ref = torch.from_numpy(dtm_np).to(device=device)
    else:
        height_ref = torch.zeros((H, W), device=device, dtype=torch.float32)

    if manifest.get("lola_prior"):
        with rasterio.open(base_dir / manifest["lola_prior"]) as src:
            lola_np = src.read(1).astype(np.float32)
        height_lola = torch.from_numpy(lola_np).to(device=device)
    else:
        sigma_px = max(3.0, lola_blur_sigma_m / pixel_scale)
        height_lola = _gaussian_blur_2d(height_ref, sigma_px=sigma_px)

    # Hold out 1 view from the majority sun hemisphere so training retains morning+afternoon balance
    n_total = len(images_np)
    if holdout_indices is None:
        east_idx = [i for i, (az, _) in enumerate(az_el_all) if az < 180.0]
        west_idx = [i for i, (az, _) in enumerate(az_el_all) if az >= 180.0]
        majority = west_idx if len(west_idx) >= len(east_idx) else east_idx
        if len(majority) >= 3:
            holdout_indices = [majority[len(majority) // 2]]
        else:
            holdout_indices = [n_total - 1]
    holdout_set = set(holdout_indices)

    train_imgs, test_imgs = [], []
    train_az_el, test_az_el = [], []
    for i, (img, ae) in enumerate(zip(images_np, az_el_all)):
        t_img = torch.from_numpy(img).to(device=device)
        if i in holdout_set:
            test_imgs.append(t_img)
            test_az_el.append(ae)
        else:
            train_imgs.append(t_img)
            train_az_el.append(ae)

    train_images_t = torch.stack(train_imgs, dim=0)
    test_images_t = torch.stack(test_imgs, dim=0)

    train_sun_vecs = torch.stack(
        [sun_vector_from_az_el(az, el, device=device) for az, el in train_az_el], dim=0
    )
    test_sun_vecs = torch.stack(
        [sun_vector_from_az_el(az, el, device=device) for az, el in test_az_el], dim=0
    )

    nadir = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
    train_view_vecs = nadir.unsqueeze(0).expand_as(train_sun_vecs).clone()
    test_view_vecs = nadir.unsqueeze(0).expand_as(test_sun_vecs).clone()

    albedo_placeholder = torch.full((H, W), 0.10, device=device, dtype=torch.float32)
    gy, gx = torch.gradient(height_ref)
    slope_mag = torch.sqrt(gx * gx + gy * gy)
    boulder_mask = slope_mag > torch.quantile(slope_mag, 0.90)

    n_train = train_images_t.shape[0]
    scene = SyntheticLunarScene(
        height_gt=height_ref,
        albedo_gt=albedo_placeholder,
        height_lola=height_lola,
        pixel_scale=pixel_scale,
        train_images=train_images_t,
        train_sun_vecs=train_sun_vecs,
        train_view_vecs=train_view_vecs,
        train_sun_az_el=train_az_el,
        test_images=test_images_t,
        test_sun_vecs=test_sun_vecs,
        test_view_vecs=test_view_vecs,
        test_sun_az_el=test_az_el,
        boulder_mask=boulder_mask,
        true_shift_dx_px=torch.zeros(n_train, device=device),
        true_shift_dy_px=torch.zeros(n_train, device=device),
        true_rot_rad=torch.zeros(n_train, device=device),
        true_gain=torch.ones(n_train, device=device),
    )

    tf = manifest.get("transform")
    geo = GeoMetadata(
        crs_wkt=manifest.get("crs_wkt"),
        transform=tuple(tf) if tf is not None else None,
        center_lat=manifest.get("center_lat"),
        center_lon=manifest.get("center_lon"),
        site_name=manifest.get("site_name", "lunar_site"),
        dtm_res_label=manifest.get("dtm_res_label", "2 m/px"),
        has_reference_dtm=bool(manifest.get("reference_dtm")),
    )
    return scene, geo
