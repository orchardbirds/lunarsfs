"""Stream real NASA LRO Diviner Polar Resource Products (PRP) and Mini-RF South Pole CPR radar.

Provides zero-bloat O(1) HTTP Range slicing into NASA PDS `DLRE_PRP_SOUTH.TAB`
(David A. Paige et al., UCLA — 1200x1200x2 500 m triangular mesh across the lunar
South Pole) returning measured Diviner `temp_avg` (K), `temp_max` (K), and `ice_depth` (m),
plus South Polar Stereographic sampling of NASA/JHU-APL LRO Mini-RF S-band Radar
Circular Polarization Ratio (CPR) mosaics (`LSZ_XXXXX_3CP_PFU_90S000_V1.IMG`).
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIVINER_PRP_SOUTH_URL = (
    "https://pds-geosciences.wustl.edu/lro/urn-nasa-pds-lro_diviner_derived1/"
    "data_derived_prp/dlre_prp_south.tab"
)
MINIRF_SP_CPR_URL = (
    "https://pds-geosciences.wustl.edu/lro/lro-l-mrflro-4-cdr-v1/"
    "lromrf_0005/data/sar/mosaics/lsz_xxxxx_3cp_pfu_90s000_v1.img"
)
R_MOON_KM = 1737.4
PRP_ROW_BYTES = 210
PRP_GRID_N = 1200


@dataclass
class DivinerSiteSample:
    """Real NASA LRO Diviner spacecraft thermal measurements around a South Pole target."""

    site_name: str
    lat_deg: float
    lon_deg: float
    n_facets: int
    temp_max_mean_k: float
    temp_max_min_k: float
    temp_max_max_k: float
    temp_avg_mean_k: float
    ice_depth_min_m: float | None
    surface_ice_frac_pct: float
    facets_lon: np.ndarray
    facets_lat: np.ndarray
    facets_tmax_k: np.ndarray
    facets_tavg_k: np.ndarray
    facets_ice_depth_m: np.ndarray


def _curl_range(url: str, start_byte: int, end_byte: int) -> str:
    """Fetch an exact byte range using system curl (clean macOS Keychain TLS)."""
    res = subprocess.run(
        ["curl", "-sS", "-f", "-r", f"{start_byte}-{end_byte}", url],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.stdout


def fetch_diviner_south_pole_patch(
    lat_deg: float,
    lon_deg: float,
    radius_km: float = 1.5,
    site_name: str = "South Pole Site",
    cache_path: Path | None = None,
) -> DivinerSiteSample:
    """Fetch real NASA LRO Diviner PRP facets within `radius_km` of (lat_deg, lon_deg).

    Uses O(1) HTTP Range slicing into the 1200x1200x2 sorted polar grid (`DLRE_PRP_SOUTH.TAB`),
    downloading only ~20-80 KB instead of the full 604 MB table.
    """
    if cache_path is not None and cache_path.exists():
        raw_lines = cache_path.read_text(encoding="utf-8").splitlines()
    else:
        phi = math.radians(lat_deg)
        lam = math.radians(lon_deg)
        x_km = R_MOON_KM * math.cos(phi) * math.cos(lam)
        y_km = R_MOON_KM * math.cos(phi) * math.sin(lam)

        # Grid indices: i runs x from +300 -> -300 km (0.5 km step); j runs y from -300 -> +300 km
        pad_cells = max(2, int(math.ceil(radius_km / 0.5)) + 2)
        i_ctr = int(round((300.0 - x_km) / 0.5))
        j_ctr = int(round((y_km + 300.0) / 0.5))
        i_min = max(0, i_ctr - pad_cells)
        i_max = min(PRP_GRID_N - 1, i_ctr + pad_cells)
        j_min = max(0, j_ctr - pad_cells)
        j_max = min(PRP_GRID_N - 1, j_ctr + pad_cells)

        raw_lines = []
        for i in range(i_min, i_max + 1):
            row_start = 1 + i * (PRP_GRID_N * 2) + j_min * 2
            row_end = 1 + i * (PRP_GRID_N * 2) + j_max * 2 + 1
            b0 = row_start * PRP_ROW_BYTES
            b1 = (row_end + 1) * PRP_ROW_BYTES - 1
            chunk = _curl_range(DIVINER_PRP_SOUTH_URL, b0, b1)
            raw_lines.extend(chunk.splitlines())

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text("\n".join(raw_lines), encoding="utf-8")

    # Target selenocentric (x, y) for exact Euclidean radius filtering
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    tx = R_MOON_KM * math.cos(phi) * math.cos(lam)
    ty = R_MOON_KM * math.cos(phi) * math.sin(lam)

    lons, lats, t_avgs, t_maxs, ice_ds, dists = [], [], [], [], [], []
    for line in raw_lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 15:
            continue
        try:
            fx = (float(parts[0]) + float(parts[3]) + float(parts[6])) / 3.0
            fy = (float(parts[1]) + float(parts[4]) + float(parts[7])) / 3.0
            clon = float(parts[9])
            clat = float(parts[10])
            t_avg = float(parts[12])
            t_max = float(parts[13])
            ice_d = float(parts[14])
        except ValueError:
            continue
        if t_max <= 0.0 or t_max > 450.0:
            continue
        d_km = math.hypot(fx - tx, fy - ty)
        if d_km <= radius_km:
            lons.append(clon)
            lats.append(clat)
            t_avgs.append(t_avg)
            t_maxs.append(t_max)
            ice_ds.append(ice_d)
            dists.append(d_km)

    if not t_maxs:
        raise RuntimeError(f"No Diviner PRP facets found within {radius_km} km of ({lat_deg}, {lon_deg})")

    t_max_arr = np.asarray(t_maxs, dtype=np.float32)
    t_avg_arr = np.asarray(t_avgs, dtype=np.float32)
    ice_arr = np.asarray(ice_ds, dtype=np.float32)
    valid_ice = ice_arr[ice_arr >= 0.0]

    return DivinerSiteSample(
        site_name=site_name,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        n_facets=len(t_max_arr),
        temp_max_mean_k=float(t_max_arr.mean()),
        temp_max_min_k=float(t_max_arr.min()),
        temp_max_max_k=float(t_max_arr.max()),
        temp_avg_mean_k=float(t_avg_arr.mean()),
        ice_depth_min_m=float(valid_ice.min()) if valid_ice.size > 0 else None,
        surface_ice_frac_pct=float((t_max_arr < 110.0).mean() * 100.0),
        facets_lon=np.asarray(lons, dtype=np.float32),
        facets_lat=np.asarray(lats, dtype=np.float32),
        facets_tmax_k=t_max_arr,
        facets_tavg_k=t_avg_arr,
        facets_ice_depth_m=ice_arr,
    )


def sample_minirf_cpr_south_pole(
    img_path: Path,
    lat_deg: float,
    lon_deg: float,
    radius_km: float = 2.0,
) -> dict[str, float]:
    """Sample real NASA LRO Mini-RF S-band Radar Circular Polarization Ratio (CPR) around (lat, lon).

    Uses exact PDS3 polar stereographic parameters from `LSZ_XXXXX_3CP_PFU_90S000_V1.LBL`:
      1294 x 1294 float32 (PC_REAL), scale = 0.9476047 km/px, center offset = 647.5 px.
    """
    arr = np.fromfile(img_path, dtype="<f4").reshape(1294, 1294)
    # Mask ISIS special null/saturation values (very negative or > 5.0)
    valid = np.isfinite(arr) & (arr > 0.0) & (arr < 5.0)

    # South Polar Stereographic: r = 2 R tan((90 + lat)/2), +X = 90E, +Y = 0E (line increases downward = -Y)
    phi_rad = math.radians(lat_deg)
    lam_rad = math.radians(lon_deg)
    r_km = 2.0 * R_MOON_KM * math.tan(0.5 * (math.pi * 0.5 + phi_rad))
    x_km = r_km * math.sin(lam_rad)
    y_km = r_km * math.cos(lam_rad)

    scale_km = 0.94760470075467
    # ISIS Polar Stereographic center_lon=0: sample increases +X (+90E), line increases -Y (180E)
    col_c = 646.5 + x_km / scale_km
    row_c = 646.5 - y_km / scale_km
    rad_px = max(1, int(math.ceil(radius_km / scale_km)))

    r0, r1 = max(0, int(row_c) - rad_px), min(1294, int(row_c) + rad_px + 1)
    c0, c1 = max(0, int(col_c) - rad_px), min(1294, int(col_c) + rad_px + 1)
    patch = arr[r0:r1, c0:c1]
    v_patch = patch[valid[r0:r1, c0:c1]]
    if v_patch.size == 0:
        return {"cpr_mean": float("nan"), "cpr_max": float("nan"), "n_valid_px": 0}
    return {
        "cpr_mean": float(v_patch.mean()),
        "cpr_median": float(np.median(v_patch)),
        "cpr_max": float(v_patch.max()),
        "cpr_gt_0p6_pct": float((v_patch > 0.6).mean() * 100.0),
        "n_valid_px": int(v_patch.size),
    }
