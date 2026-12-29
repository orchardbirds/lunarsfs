"""Live NASA PDS Orbital Data Explorer (ODE) Discovery for Any Lunar Coordinate.

Queries Washington University's NASA PDS Geosciences Node ODE REST API
(`https://oderest.rsl.wustl.edu/live2/`) in ~0.2–0.5 s to discover real sub-meter
orbital coverage at ANY selenographic `(lat, lon)`:
  - `CDRNAC4` : 2.94M calibrated ~0.5–1.5 m/px LROC NAC frames + exact sun geometry
  - `SDPPHO`  : 765 map-projected multi-illumination LROC NAC photometric GeoTIFF stacks
  - `ASPDTM` / `SDNDTM`: 2,774 sub-meter stereo NAC DTMs hosted on NASA Cloud PDS
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from lunarsfs.physics.ephemeris import lunar_sun_az_el

ODE_REST_BASE = "https://oderest.rsl.wustl.edu/live2/"


@dataclass
class ODENACProduct:
    """Single overlapping sub-meter NASA LRO LROC NAC product returned by ODE."""

    product_id: str
    resolution_m: float
    incidence_deg: float | None
    emission_deg: float | None
    observation_utc: str
    sun_az_deg: float | None
    sun_el_deg: float | None
    external_url: str
    label_url: str


@dataclass
class ODELunarCoverage:
    """Live NASA PDS archive coverage summary for an arbitrary lunar `(lat, lon)`."""

    lat_deg: float
    lon_deg: float
    radius_deg: float
    nac_count: int = 0
    best_nac_res_m: float | None = None
    nac_az_spread_deg: float = 0.0
    nac_incidence_range_deg: tuple[float, float] | None = None
    sdppho_folders: list[str] = field(default_factory=list)
    aspdtm_count: int = 0
    aspdtm_urls: list[str] = field(default_factory=list)
    nac_products: list[ODENACProduct] = field(default_factory=list)
    ok: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def summary_line(self) -> str:
        if not self.ok:
            return f"ODE offline ({self.error or 'unreachable'})"
        parts = []
        if self.nac_count > 0:
            res_s = f"{self.best_nac_res_m:.2f} m/px" if self.best_nac_res_m else "sub-m"
            parts.append(f"{self.nac_count}+ LROC NAC ({res_s}, Δaz {self.nac_az_spread_deg:.0f}°)")
        else:
            parts.append("0 NAC in query box")
        if self.sdppho_folders:
            parts.append(f"SDPPHO: {', '.join(self.sdppho_folders[:2])}")
        if self.aspdtm_count > 0:
            parts.append(f"{self.aspdtm_count} NASA Stereo DTM(s)")
        return " · ".join(parts)


def _ode_get_json(params: dict[str, str], timeout: int = 12) -> dict[str, Any]:
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{ODE_REST_BASE}?{qs}"
    res = subprocess.run(
        ["curl", "-sS", "-f", "--max-time", str(timeout), url],
        check=True,
        capture_output=True,
    )
    return json.loads(res.stdout.decode("utf-8"))


def _extract_products(payload: dict[str, Any]) -> list[dict[str, Any]]:
    prods = payload.get("ODEResults", {}).get("Products", {})
    if not isinstance(prods, dict):
        return []
    plist = prods.get("Product", [])
    if isinstance(plist, dict):
        return [plist]
    return plist if isinstance(plist, list) else []


def _parse_float(val: Any) -> float | None:
    try:
        if val is None or val == "":
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _angular_spread_deg(azimuths: list[float]) -> float:
    """Maximum pairwise angular span (0..180 deg) among a set of solar azimuths."""
    if len(azimuths) < 2:
        return 0.0
    best = 0.0
    for i in range(len(azimuths)):
        for j in range(i + 1, len(azimuths)):
            d = abs(azimuths[i] - azimuths[j]) % 360.0
            d = min(d, 360.0 - d)
            if d > best:
                best = d
    return best


def _extract_product_id(prod: dict[str, Any]) -> str:
    for key in ("pdsid", "Product_id", "LabelURL", "External_url"):
        v = str(prod.get(key) or "").strip()
        if v:
            if "/" in v:
                return v.rstrip("/").split("/")[-1].split(".")[0]
            return v
    return "UNKNOWN"


def _extract_sdppho_folder(prod: dict[str, Any]) -> str | None:
    for key in ("External_url", "LabelURL"):
        url = str(prod.get(key) or "")
        if "NAC_PHO/" in url:
            seg = url.split("NAC_PHO/", 1)[1].split("/")[0]
            if seg:
                return seg
    return None


def query_ode_lunar_coverage(
    lat_deg: float,
    lon_deg: float,
    radius_deg: float = 0.05,
    max_nac: int = 16,
    timeout: int = 12,
) -> ODELunarCoverage:
    """Query NASA PDS ODE for overlapping LROC NAC, SDPPHO, and ASPDTM products at `(lat, lon)`."""
    lon_360 = float(lon_deg) % 360.0
    lat_c = float(max(-89.9, min(89.9, lat_deg)))
    dlon = radius_deg / max(math.cos(math.radians(lat_c)), 0.08)
    minlat = max(-90.0, lat_c - radius_deg)
    maxlat = min(90.0, lat_c + radius_deg)
    wlon = (lon_360 - dlon) % 360.0
    elon = (lon_360 + dlon) % 360.0
    # Avoid antimeridian wrap issue in ODE bbox query
    if wlon > elon:
        wlon = max(0.0, lon_360 - dlon)
        elon = min(359.99, lon_360 + dlon)

    cov = ODELunarCoverage(lat_deg=lat_c, lon_deg=lon_360, radius_deg=radius_deg)
    base_bbox = {
        "query": "product",
        "results": "m",
        "output": "JSON",
        "target": "moon",
        "ihid": "LRO",
        "iid": "LROC",
        "minlat": f"{minlat:.4f}",
        "maxlat": f"{maxlat:.4f}",
        "westernlon": f"{wlon:.4f}",
        "easternlon": f"{elon:.4f}",
    }

    try:
        # 1. Calibrated sub-meter LROC NAC frames (`CDRNAC4`)
        nac_json = _ode_get_json({**base_bbox, "pt": "CDRNAC4", "limit": str(max_nac)}, timeout=timeout)
        nac_raw = _extract_products(nac_json)
        azs: list[float] = []
        incs: list[float] = []
        res_vals: list[float] = []

        for p in nac_raw:
            pid = _extract_product_id(p)
            res_m = _parse_float(p.get("Map_resolution"))
            inc = _parse_float(p.get("Incidence_angle"))
            em = _parse_float(p.get("Emission_angle"))
            utc = str(p.get("Observation_time") or "")
            s_az, s_el = None, None
            if utc:
                try:
                    dt = datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(timezone.utc)
                    s_az, s_el = lunar_sun_az_el(lat_c, lon_360, dt)
                    azs.append(s_az)
                except Exception:
                    pass
            if inc is not None:
                incs.append(inc)
            if res_m is not None and res_m > 0:
                res_vals.append(res_m)
            cov.nac_products.append(
                ODENACProduct(
                    product_id=pid,
                    resolution_m=res_m or 0.0,
                    incidence_deg=inc,
                    emission_deg=em,
                    observation_utc=utc,
                    sun_az_deg=s_az,
                    sun_el_deg=s_el,
                    external_url=str(p.get("External_url") or ""),
                    label_url=str(p.get("LabelURL") or ""),
                )
            )
        cov.nac_count = len(cov.nac_products)
        cov.best_nac_res_m = min(res_vals) if res_vals else None
        cov.nac_az_spread_deg = _angular_spread_deg(azs)
        cov.nac_incidence_range_deg = (min(incs), max(incs)) if incs else None

        # 2. Check map-projected multi-illumination `SDPPHO` photometric stacks (slightly wider box)
        pho_bbox = {
            **base_bbox,
            "pt": "SDPPHO",
            "minlat": f"{max(-90.0, lat_c - max(0.15, radius_deg)):.4f}",
            "maxlat": f"{min(90.0, lat_c + max(0.15, radius_deg)):.4f}",
            "limit": "8",
        }
        pho_json = _ode_get_json(pho_bbox, timeout=timeout)
        folders = []
        for p in _extract_products(pho_json):
            f = _extract_sdppho_folder(p)
            if f and f not in folders:
                folders.append(f)
        cov.sdppho_folders = folders

        # 3. Check NASA stereo NAC DTMs (`ASPDTM`)
        dtm_json = _ode_get_json({**base_bbox, "pt": "ASPDTM", "limit": "5"}, timeout=timeout)
        dtms = _extract_products(dtm_json)
        cov.aspdtm_count = len(dtms)
        cov.aspdtm_urls = [str(p.get("External_url") or "") for p in dtms if p.get("External_url")]
        cov.ok = True
    except Exception as exc:
        cov.ok = False
        cov.error = str(exc)

    return cov


def query_ode_planetary_coverage(
    planet: str,
    lat_deg: float,
    lon_deg: float,
    radius_deg: float = 0.10,
    timeout: int = 10,
) -> dict[str, Any]:
    """Query NASA PDS ODE for overlapping high-res orbital imagery on Moon, Mars (HiRISE/CTX), or Mercury (MDIS)."""
    p = planet.strip().lower()
    if p == "moon":
        cov = query_ode_lunar_coverage(lat_deg, lon_deg, radius_deg=radius_deg, timeout=timeout)
        d = cov.to_dict()
        d["summary"] = cov.summary_line()
        return d

    lon_360 = float(lon_deg) % 360.0
    lat_c = float(max(-89.5, min(89.5, lat_deg)))
    dlon = radius_deg / max(math.cos(math.radians(lat_c)), 0.08)
    minlat = max(-90.0, lat_c - radius_deg)
    maxlat = min(90.0, lat_c + radius_deg)
    wlon = max(0.0, lon_360 - dlon)
    elon = min(359.99, lon_360 + dlon)

    base = {
        "query": "product",
        "results": "m",
        "output": "JSON",
        "target": p,
        "minlat": f"{minlat:.4f}",
        "maxlat": f"{maxlat:.4f}",
        "westernlon": f"{wlon:.4f}",
        "easternlon": f"{elon:.4f}",
        "limit": "12",
    }
    try:
        parts = []
        counts: dict[str, int] = {}
        if p == "mars":
            for label, extra in [
                ("HiRISE (0.25-0.5 m/px)", {"ihid": "MRO", "iid": "HIRISE", "pt": "RDRV11"}),
                ("CTX (5-6 m/px)", {"ihid": "MRO", "iid": "CTX", "pt": "EDR"}),
            ]:
                js = _ode_get_json({**base, **extra}, timeout=timeout)
                prods = _extract_products(js)
                counts[extra["iid"].lower()] = len(prods)
                if prods:
                    parts.append(f"{len(prods)}+ {label}")
        elif p == "mercury":
            for label, extra in [
                ("MESSENGER MDIS-NAC", {"ihid": "MESSENGER", "iid": "MDIS-NAC", "pt": "CDR"}),
                ("MESSENGER MDIS-WAC", {"ihid": "MESSENGER", "iid": "MDIS-WAC", "pt": "CDR"}),
            ]:
                js = _ode_get_json({**base, **extra}, timeout=timeout)
                prods = _extract_products(js)
                counts[extra["iid"].lower()] = len(prods)
                if prods:
                    parts.append(f"{len(prods)}+ {label}")
        summary = " · ".join(parts) if parts else f"Global {p.title()} mosaic ready (0 targeted frames in box)"
        return {"ok": True, "planet": p, "lat_deg": lat_c, "lon_deg": lon_360, "counts": counts, "summary": summary}
    except Exception as exc:
        return {"ok": False, "planet": p, "error": str(exc), "summary": f"ODE offline ({exc})"}
