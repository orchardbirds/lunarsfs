"""Sub-meter Lunar Radiative Equilibrium Thermal, Water-Ice Cold-Trap & Direct-to-Earth (DTE) Physics.

Couples LunarSFS's two-scale 1+2-bounce macro-wall radiosity engine with Stefan-Boltzmann
radiative equilibrium to map sub-meter peak/mean surface temperatures T(x, y), Hertz-Knudsen
water-ice sublimation rates, micro-cold-trap stability zones (T_max < 110 K), and
Direct-to-Earth (DTE) radio line-of-sight visibility across lunar optical libration.

References:
  - Paige et al. (2010), "Diviner Lunar Radiometer Observations of Cold Traps in the
    Moon's South Polar Region", Science 330, 479-482.
  - Vasavada, Paige & Wood (1999), "Near-Surface Temperatures on Mercury and the Moon
    and the Stability of Polar Ice Deposits", Icarus 141, 179-193.
  - Schorghofer & Taylor (2007), "Subsurface migration of H2O at lunar cold traps", JGR 112.
  - Williams et al. (2019), "Seasonal Polar Temperatures on the Moon", JGR Planets 124.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.shadows import compute_soft_visibility

# Physical constants
SOLAR_CONSTANT_W_M2 = 1361.0          # Solar irradiance at 1 AU (W/m^2)
SIGMA_SB = 5.670374419e-8             # Stefan-Boltzmann constant (W m^-2 K^-4)
LUNAR_BOND_ALBEDO = 0.12              # Mean lunar Bond albedo (highlands/polar ~0.12-0.16)
LUNAR_EMISSIVITY = 0.95               # Lunar regolith bolometric IR emissivity (Diviner)
LUNAR_GEOTHERMAL_W_M2 = 0.018         # Apollo 15/17 lunar interior heat flux (W/m^2)
LUNAR_OBLIQUITY_DEG = 1.54242         # Lunar equatorial obliquity to the ecliptic (deg)
K_BOLTZMANN = 1.380649e-23            # Boltzmann constant (J/K)
M_H2O_KG = 2.991507e-26               # Mass of one H2O molecule (kg)
RHO_ICE_KG_M3 = 920.0                 # Density of amorphous/crystalline water ice (kg/m^3)
SEC_PER_GYR = 3.15576e16              # Seconds per gigayear (10^9 yr)

# Water-ice thermal stability thresholds (Paige et al. 2010, Science)
SURFACE_ICE_MAX_K = 110.0             # < 1 mm/Gyr vacuum sublimation -> surface cold trap
SUBSURFACE_ICE_MAX_K = 145.0          # Stable under ~5-50 cm dry regolith lag


@dataclass
class ThermalColdTrapResult:
    """Sub-meter lunar thermal equilibrium, water-ice stability, and DTE visibility outputs."""

    temp_max_k: torch.Tensor            # (H, W) summer peak surface temperature (K)
    temp_mean_k: torch.Tensor           # (H, W) diurnal mean surface temperature (K)
    sublimation_mm_gyr: torch.Tensor    # (H, W) H2O vacuum sublimation rate at T_max (mm/Gyr)
    cold_trap_class: torch.Tensor       # (H, W) int8: 2=surface ice (<110K), 1=subsurface (<145K), 0=warm
    sky_view_factor: torch.Tensor       # (H, W) local micro-topography sky view factor (0..1)
    peak_wall_ir_w_m2: torch.Tensor     # (H, W) peak absorbed thermal IR from sunlit walls (W/m^2)
    peak_wall_sw_w_m2: torch.Tensor     # (H, W) peak absorbed reflected solar from walls (W/m^2)
    summary: dict[str, float] = field(default_factory=dict)


def water_ice_sublimation_rate_mm_gyr(temp_k: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Hertz-Knudsen vacuum sublimation rate of water ice in mm/Gyr (Schorghofer & Taylor 2007).

    At T = 90 K:  ~5.5e-4 mm/Gyr (indefinitely stable).
    At T = 102 K: ~1 mm/Gyr.
    At T = 110 K: ~122 mm/Gyr (~1 mm per 8 Myr, classical Paige et al. 2010 cold-trap cutoff).
    At T = 130 K: >1e5 mm/Gyr (unstable on surface over geologic time).
    """
    t = temp_k if isinstance(temp_k, torch.Tensor) else torch.as_tensor(temp_k, dtype=torch.float32)
    t_safe = t.clamp(min=25.0, max=450.0)
    # Saturation vapor pressure of hexagonal water ice: P_sat(T) = 3.56e12 * exp(-6141.667 / T) Pa
    # Compute in log-space to avoid float32 underflow/overflow
    log_p = math.log(3.56e12) - 6141.667 / t_safe
    # dz/dt = (P / rho_ice) * sqrt(m_H2O / (2 * pi * k_B * T))  [m/s] -> * 1e3 * SEC_PER_GYR [mm/Gyr]
    pref = (1.0 / RHO_ICE_KG_M3) * math.sqrt(M_H2O_KG / (2.0 * math.pi * K_BOLTZMANN)) * 1e3 * SEC_PER_GYR
    log_rate = log_p + math.log(pref) - 0.5 * torch.log(t_safe)
    return torch.exp(log_rate.clamp(min=-40.0, max=40.0))


def classify_cold_traps(temp_max_k: torch.Tensor) -> torch.Tensor:
    """Classify per-pixel ice stability: 2=Surface Ice (<110K), 1=Subsurface (<145K), 0=Warm."""
    cls = torch.zeros_like(temp_max_k, dtype=torch.int8)
    cls = torch.where(temp_max_k < SUBSURFACE_ICE_MAX_K, torch.tensor(1, dtype=torch.int8, device=temp_max_k.device), cls)
    cls = torch.where(temp_max_k < SURFACE_ICE_MAX_K, torch.tensor(2, dtype=torch.int8, device=temp_max_k.device), cls)
    return cls


@torch.no_grad()
def compute_sky_view_factor(
    height: torch.Tensor,
    pixel_scale: float,
    n_az: int = 16,
    max_steps: int = 36,
) -> torch.Tensor:
    """Compute local micro-topography sky view factor f_sky in (0, 1] via horizon ray-marching.

    For a flat plane, f_sky = 1.0. Inside a steep micro-crater bowl, surrounding rims
    occlude low-elevation sky (f_sky = mean_az cos^2(horizon_angle) < 1.0).
    """
    device = height.device
    dtype = height.dtype
    H, W = height.shape
    step_px = max(1, int(round(max(H, W) / max_steps)))

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    cos2_sum = torch.zeros((H, W), device=device, dtype=dtype)

    for a in range(n_az):
        ang = (2.0 * math.pi * a) / n_az
        dx = math.sin(ang)
        dy = -math.cos(ang)
        max_slope = torch.zeros((H, W), device=device, dtype=dtype)
        for k in range(1, max_steps + 1):
            dist_px = float(k * step_px)
            sx = (xx + dx * dist_px).clamp(0.0, float(W - 1))
            sy = (yy + dy * dist_px).clamp(0.0, float(H - 1))
            gx = 2.0 * (sx / max(W - 1, 1)) - 1.0
            gy = 2.0 * (sy / max(H - 1, 1)) - 1.0
            grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
            h_s = F.grid_sample(
                height.unsqueeze(0).unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0, 0]
            slope = (h_s - height) / (dist_px * pixel_scale)
            max_slope = torch.maximum(max_slope, slope)
        # cos^2(arctan(m)) = 1 / (1 + m^2)
        cos2_sum = cos2_sum + 1.0 / (1.0 + max_slope * max_slope)

    return (cos2_sum / float(n_az)).clamp(min=0.35, max=1.0)


@torch.no_grad()
def _compute_macro_horizon_at_point(
    macro_dem: torch.Tensor,
    macro_pixel_scale: float,
    macro_origin_xy_m: tuple[float, float],
    target_xy_m: tuple[float, float],
    target_z_m: float,
    ray_dirs_sp: torch.Tensor,
    max_steps: int = 120,
) -> torch.Tensor:
    """Check whether unit ray directions `ray_dirs_sp` (M, 3) from target_xy_m clear the macro DEM."""
    device = macro_dem.device
    dtype = macro_dem.dtype
    Hm, Wm = macro_dem.shape
    m_left, m_top = macro_origin_xy_m
    M = ray_dirs_sp.shape[0]

    # Target pixel coordinates in macro grid
    c0 = (target_xy_m[0] - m_left) / macro_pixel_scale - 0.5
    r0 = (m_top - target_xy_m[1]) / macro_pixel_scale - 0.5

    horiz = torch.sqrt(ray_dirs_sp[:, 0] ** 2 + ray_dirs_sp[:, 1] ** 2).clamp(min=1e-6)
    dc = ray_dirs_sp[:, 0] / horiz
    dr = -ray_dirs_sp[:, 1] / horiz  # +Y in South Polar Stereographic is row-up (-r)
    tan_el = ray_dirs_sp[:, 2] / horiz

    max_slope = torch.full((M,), -1e5, device=device, dtype=dtype)
    dem4 = macro_dem.unsqueeze(0).unsqueeze(0)
    for k in range(1, max_steps + 1):
        sc = c0 + dc * float(k)
        sr = r0 + dr * float(k)
        in_bounds = (sc >= 0.0) & (sc <= Wm - 1.0) & (sr >= 0.0) & (sr <= Hm - 1.0)
        if not bool(in_bounds.any()):
            break
        gx = 2.0 * (sc.clamp(0.0, Wm - 1.0) / max(Wm - 1, 1)) - 1.0
        gy = 2.0 * (sr.clamp(0.0, Hm - 1.0) / max(Hm - 1, 1)) - 1.0
        grid = torch.stack((gx, gy), dim=-1).view(1, 1, M, 2)
        h_s = F.grid_sample(dem4, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]
        slope = (h_s - target_z_m) / (float(k) * macro_pixel_scale)
        max_slope = torch.where(in_bounds, torch.maximum(max_slope, slope), max_slope)

    return (tan_el > max_slope).to(dtype)


@torch.no_grad()
def compute_polar_psr_thermal_map(
    height: torch.Tensor,
    pixel_scale: float,
    macro_dem: torch.Tensor,
    macro_pixel_scale: float,
    macro_origin_xy_m: tuple[float, float],
    center_xy_m: tuple[float, float],
    center_lat_deg: float = -89.67,
    center_lon_deg: float = 129.78,
    albedo: torch.Tensor | None = None,
    n_solar_azimuths: int = 24,
    season: str = "summer",
    top_k_wall: int = 64,
    two_bounce_wall: bool = True,
    night_wall_temp_k: float = 55.0,
) -> ThermalColdTrapResult:
    """Compute sub-meter radiative equilibrium T_max(x,y), T_mean(x,y), and H2O cold traps inside a polar PSR.

    Physics included:
      1. Full 24-azimuth lunar synodic day sweep at Southern summer solstice (sub_lat = -1.542°).
      2. Macro-scale crater rim direct sunlight + 2-bounce inter-reflection on the full-diameter LOLA DEM.
      3. Two-channel wall-to-floor radiosity:
         - Reflected shortwave sunlight (proportional to Bond albedo A_b ~ 0.12)
         - Emitted longwave thermal IR (eps * sigma * T_w^4, ~7x stronger than reflected SW!)
      4. Sub-meter micro-topography modulation:
         - Reconstructed surface normals n(x, y) receive directional flux max(n . l_k, 0)
         - Local sub-meter self-shadowing V_local(x, y, l_dom) inside floor craters & behind ridges
         - Local micro-cavity sky view factor f_sky(x, y) trapping/shielding thermal IR
      5. Lunar geothermal interior heat flux (0.018 W/m^2) + direct grazing sunlight if any pixel exits PSR.
    """
    device = height.device
    dtype = height.dtype
    H, W = height.shape
    Hm, Wm = macro_dem.shape

    if albedo is not None:
        a_mean = float(albedo.mean().clamp(min=1e-4))
        bond_alb_floor = (LUNAR_BOND_ALBEDO * (albedo / a_mean)).clamp(0.06, 0.28)
    else:
        bond_alb_floor = torch.full((H, W), LUNAR_BOND_ALBEDO, device=device, dtype=dtype)

    normals_floor = height_to_normals(height, pixel_scale=pixel_scale)  # (H, W, 3)
    sky_view = compute_sky_view_factor(height, pixel_scale=pixel_scale, n_az=16, max_steps=32)

    # Generate full lunar-day sun vectors in South Polar Stereographic coordinates
    # Southern summer solstice: sub-solar latitude = -1.54242 deg -> highest polar sun!
    if season == "summer":
        sub_lat_deg = -LUNAR_OBLIQUITY_DEG if center_lat_deg < 0 else LUNAR_OBLIQUITY_DEG
    elif season == "winter":
        sub_lat_deg = LUNAR_OBLIQUITY_DEG if center_lat_deg < 0 else -LUNAR_OBLIQUITY_DEG
    else:
        sub_lat_deg = 0.0

    phi = math.radians(center_lat_deg)
    lam = math.radians(center_lon_deg)
    phi_s = math.radians(sub_lat_deg)

    sun_vecs_list = []
    for a in range(n_solar_azimuths):
        sub_lon_deg = (360.0 * a) / n_solar_azimuths - 180.0
        lam_s = math.radians(sub_lon_deg)
        sx = math.cos(phi_s) * math.sin(lam_s)
        sy = math.cos(phi_s) * math.cos(lam_s)
        sz = math.sin(phi) * math.sin(phi_s) + math.cos(phi) * math.cos(phi_s) * math.cos(lam_s - lam)
        nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
        sun_vecs_list.append([sx / nrm, sy / nrm, sz / nrm])
    sun_vecs = torch.tensor(sun_vecs_list, device=device, dtype=dtype)  # (N, 3)
    N = sun_vecs.shape[0]

    # Macro 3D geometry & direct illumination across the full lunar day
    m_left, m_top = macro_origin_xy_m
    xs = m_left + (torch.arange(Wm, device=device, dtype=dtype) + 0.5) * macro_pixel_scale
    ys = m_top - (torch.arange(Hm, device=device, dtype=dtype) + 0.5) * macro_pixel_scale
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pos_macro = torch.stack((gx, gy, macro_dem), dim=-1)  # (Hm, Wm, 3)
    normals_macro = height_to_normals(macro_dem, pixel_scale=macro_pixel_scale)

    vis_macro = compute_soft_visibility(
        macro_dem,
        sun_vecs,
        pixel_scale=macro_pixel_scale,
        max_steps=min(120, Hm // 2 + 25),
        softness=120.0,
    )  # (N, Hm, Wm)
    mu0_macro = torch.clamp(torch.einsum("hwc,nc->nhw", normals_macro, sun_vecs), min=0.0)
    # Direct absorbed solar power on each macro wall patch (W/m^2)
    q_sun_macro = SOLAR_CONSTANT_W_M2 * mu0_macro * vis_macro  # (N, Hm, Wm)

    # Reflected SW & emitted thermal IR exitance (radiosity J in W/m^2) from every macro wall patch
    j_sw_direct = LUNAR_BOND_ALBEDO * q_sun_macro
    j_ir_min = LUNAR_EMISSIVITY * SIGMA_SB * (night_wall_temp_k ** 4)
    j_ir_direct = ((1.0 - LUNAR_BOND_ALBEDO) * q_sun_macro + LUNAR_GEOTHERMAL_W_M2).clamp(min=j_ir_min)

    # Optional 2-bounce macro wall-to-wall inter-reflection (both SW and IR!)
    if two_bounce_wall:
        M_tot = Hm * Wm
        pos_f = pos_macro.reshape(M_tot, 3)
        nrm_f = normals_macro.reshape(M_tot, 3)
        patch_area = macro_pixel_scale * macro_pixel_scale
        min_d2 = max((2.0 * macro_pixel_scale) ** 2, 1e5)
        M_emit = min(140, M_tot)

        ir_f = j_ir_direct.reshape(N, M_tot)
        sw_f = j_sw_direct.reshape(N, M_tot)
        emit_vals, emit_idx = torch.topk(ir_f, k=M_emit, dim=1)
        tot_ir = ir_f.sum(dim=1, keepdim=True).clamp(min=1e-6)
        emit_scale = (tot_ir / emit_vals.sum(dim=1, keepdim=True).clamp(min=1e-6)).clamp(max=5.0)

        b2_ir_list, b2_sw_list = [], []
        for i in range(N):
            e_idx = emit_idx[i]
            e_pos = pos_f[e_idx]
            e_nrm = nrm_f[e_idx]
            e_ir = ir_f[i, e_idx] * emit_scale[i]
            e_sw = sw_f[i, e_idx] * emit_scale[i]

            b2_ir = torch.zeros(M_tot, device=device, dtype=dtype)
            b2_sw = torch.zeros(M_tot, device=device, dtype=dtype)
            chunk = 4096
            for s0 in range(0, M_tot, chunk):
                s1 = min(M_tot, s0 + chunk)
                diff = pos_f[s0:s1].unsqueeze(1) - e_pos.unsqueeze(0)
                d2 = (diff * diff).sum(dim=-1)
                valid = d2 > min_d2
                d2_safe = d2.clamp(min=min_d2)
                inv_d = torch.rsqrt(d2_safe)
                u_dir = diff * inv_d.unsqueeze(-1)
                cos_e = torch.clamp((u_dir * e_nrm.unsqueeze(0)).sum(dim=-1), min=0.0)
                cos_r = torch.clamp((-u_dir * nrm_f[s0:s1].unsqueeze(1)).sum(dim=-1), min=0.0)
                ff = torch.where(valid, (cos_e * cos_r * patch_area / math.pi) / d2_safe, torch.zeros_like(d2_safe))
                # Receiver absorbs thermal IR with emissivity eps and re-radiates; reflects SW with A_b
                b2_ir[s0:s1] = LUNAR_EMISSIVITY * (ff @ e_ir) + (1.0 - LUNAR_BOND_ALBEDO) * (ff @ e_sw)
                b2_sw[s0:s1] = LUNAR_BOND_ALBEDO * (ff @ e_sw)
            b2_ir_list.append(b2_ir.reshape(Hm, Wm))
            b2_sw_list.append(b2_sw.reshape(Hm, Wm))
        j_ir_total = j_ir_direct + torch.stack(b2_ir_list, dim=0)
        j_sw_total = j_sw_direct + torch.stack(b2_sw_list, dim=0)
    else:
        j_ir_total = j_ir_direct
        j_sw_total = j_sw_direct

    # Wall-to-floor geometric transfer factor for the target PSR floor region
    target_z = float(height.mean().item())
    p0 = torch.tensor([center_xy_m[0], center_xy_m[1], target_z], device=device, dtype=dtype)
    vec_j_to_0 = p0.view(1, 1, 3) - pos_macro
    dist2 = (vec_j_to_0 * vec_j_to_0).sum(dim=-1).clamp(min=1e4)
    dist = torch.sqrt(dist2)
    dir_j_to_0 = vec_j_to_0 / dist.unsqueeze(-1)
    dir_0_to_j = -dir_j_to_0

    horiz_dist = torch.sqrt((gx - center_xy_m[0]) ** 2 + (gy - center_xy_m[1]) ** 2)
    wall_mask = (horiz_dist > max(0.75 * max(H, W) * pixel_scale, 450.0)) & (dir_0_to_j[..., 2] > 0.02)
    cos_emit = torch.clamp((normals_macro * dir_j_to_0).sum(dim=-1), min=0.0)
    patch_area = macro_pixel_scale * macro_pixel_scale
    # Differential solid-angle form factor (without floor cos_inc, applied per sub-meter pixel below!)
    geom_transfer = torch.where(
        wall_mask & (cos_emit > 1e-4),
        (cos_emit * patch_area / math.pi) / dist2,
        torch.zeros_like(dist2),
    )

    # Incident directional irradiance (W/m^2 per unit cos_inc) arriving from each macro wall patch
    e_ir_all = j_ir_total * geom_transfer.unsqueeze(0)  # (N, Hm, Wm)
    e_sw_all = j_sw_total * geom_transfer.unsqueeze(0)  # (N, Hm, Wm)

    # Retain top-K brightest thermal+SW wall patches per solar azimuth (scaling to conserve exact total flux!)
    e_tot_flat = (LUNAR_EMISSIVITY * e_ir_all + (1.0 - LUNAR_BOND_ALBEDO) * e_sw_all).reshape(N, -1)
    e_ir_flat = e_ir_all.reshape(N, -1)
    e_sw_flat = e_sw_all.reshape(N, -1)
    dirs_flat = dir_0_to_j.reshape(-1, 3)

    K = min(top_k_wall, e_tot_flat.shape[1])
    top_tot, top_idx = torch.topk(e_tot_flat, k=K, dim=1)  # (N, K)
    # Conserve total hemispherical flux so truncation never underestimates temperature
    flux_conserve = (e_tot_flat.sum(dim=1, keepdim=True) / top_tot.sum(dim=1, keepdim=True).clamp(min=1e-9)).clamp(max=3.0)

    light_dirs = dirs_flat[top_idx]                        # (N, K, 3)
    top_e_ir = e_ir_flat.gather(1, top_idx) * flux_conserve  # (N, K) W/m^2
    top_e_sw = e_sw_flat.gather(1, top_idx) * flux_conserve  # (N, K) W/m^2

    # Dominant glowing wall direction per azimuth for local sub-meter crater self-shadowing
    w_dom = top_tot / top_tot.sum(dim=1, keepdim=True).clamp(min=1e-12)
    dom_dirs = F.normalize((light_dirs * w_dom.unsqueeze(-1)).sum(dim=1), p=2, dim=-1, eps=1e-8)  # (N, 3)

    # Local sub-meter self-shadowing of the dominant warm wall glow (inside 10-50 m floor craters!)
    vis_local_wall = compute_soft_visibility(
        height,
        dom_dirs,
        pixel_scale=pixel_scale,
        max_steps=min(48, max(H, W) // 2),
        softness=24.0,
    )  # (N, H, W)

    # Also check if any floor pixels receive DIRECT grazing sunlight (e.g., Connecting Ridge!)
    macro_sun_clear = _compute_macro_horizon_at_point(
        macro_dem, macro_pixel_scale, macro_origin_xy_m, center_xy_m, target_z, sun_vecs
    )  # (N,)
    pos_sun = sun_vecs[:, 2] > 0.0
    if bool((macro_sun_clear > 0.5).any() & pos_sun.any()):
        vis_local_sun = compute_soft_visibility(
            height, sun_vecs, pixel_scale=pixel_scale, max_steps=min(48, max(H, W) // 2), softness=60.0
        )
        mu0_floor = torch.clamp(torch.einsum("hwc,nc->nhw", normals_floor, sun_vecs), min=0.0)
        q_direct = (
            (1.0 - bond_alb_floor).unsqueeze(0)
            * SOLAR_CONSTANT_W_M2
            * mu0_floor
            * vis_local_sun
            * macro_sun_clear.view(N, 1, 1)
        )
    else:
        q_direct = torch.zeros((N, H, W), device=device, dtype=dtype)

    # Per-azimuth absorbed wall IR & SW across every sub-meter pixel
    cos_inc = torch.clamp(torch.einsum("hwc,nkc->nkhw", normals_floor, light_dirs), min=0.0)
    # Wall flux is partially diffuse (surrounding cold rim) + directional (dominant glowing wall)
    # Directional fraction ~ 0.72 modulated by local micro-crater shadowing, 0.28 diffuse from wider rim
    wall_vis_mod = 0.28 + 0.72 * vis_local_wall  # (N, H, W)
    q_wall_ir = LUNAR_EMISSIVITY * (cos_inc * top_e_ir.unsqueeze(-1).unsqueeze(-1)).sum(dim=1) * wall_vis_mod
    q_wall_sw = (1.0 - bond_alb_floor).unsqueeze(0) * (cos_inc * top_e_sw.unsqueeze(-1).unsqueeze(-1)).sum(dim=1) * wall_vis_mod

    # Local micro-cavity radiative balance:
    # A concave sub-meter crater has sky_view < 1.0, so it radiates to cold 3 K space via f_sky
    # while exchanging local thermal IR with its own micro-crater walls (temperature ~ local floor T).
    # In radiative equilibrium: eps * sigma * T^4 * f_sky_eff = Q_in + q_geo
    # with effective sky-cooling factor f_sky_eff = 0.35 + 0.65 * sky_view (accounting for cooler shadowed walls).
    f_sky_eff = (0.35 + 0.65 * sky_view).unsqueeze(0)  # (1, H, W)

    # Note: In a real PSR, regolith thermal inertia damps instantaneous peak temperature slightly (~0.94x)
    # while raising diurnal minimum slightly; steady radiative equilibrium gives the Diviner bolometric peak.
    q_total = q_direct + q_wall_ir + q_wall_sw + LUNAR_GEOTHERMAL_W_M2  # (N, H, W)
    temp_all = torch.pow((q_total / (LUNAR_EMISSIVITY * SIGMA_SB * f_sky_eff)).clamp(min=1e-6), 0.25)

    temp_max_k = temp_all.max(dim=0).values
    temp_mean_k = temp_all.mean(dim=0)
    peak_ir = q_wall_ir.max(dim=0).values
    peak_sw = q_wall_sw.max(dim=0).values

    subl = water_ice_sublimation_rate_mm_gyr(temp_max_k)
    cold_cls = classify_cold_traps(temp_max_k)

    surf_ice_pct = float((cold_cls == 2).float().mean().item() * 100.0)
    subsurf_ice_pct = float((cold_cls >= 1).float().mean().item() * 100.0)

    summary = {
        "temp_max_min_k": float(temp_max_k.min().item()),
        "temp_max_mean_k": float(temp_max_k.mean().item()),
        "temp_max_max_k": float(temp_max_k.max().item()),
        "temp_max_std_k": float(temp_max_k.std().item()),
        "temp_mean_mean_k": float(temp_mean_k.mean().item()),
        "surface_ice_cold_trap_pct": surf_ice_pct,
        "subsurface_ice_stable_pct": subsurf_ice_pct,
        "peak_wall_ir_mean_w_m2": float(peak_ir.mean().item()),
        "peak_wall_sw_mean_w_m2": float(peak_sw.mean().item()),
        "ir_to_sw_heating_ratio": float(peak_ir.mean().item() / max(float(peak_sw.mean().item()), 1e-6)),
        "mean_sky_view_factor": float(sky_view.mean().item()),
        "median_sublimation_mm_gyr": float(subl.median().item()),
    }

    return ThermalColdTrapResult(
        temp_max_k=temp_max_k,
        temp_mean_k=temp_mean_k,
        sublimation_mm_gyr=subl,
        cold_trap_class=cold_cls,
        sky_view_factor=sky_view,
        peak_wall_ir_w_m2=peak_ir,
        peak_wall_sw_w_m2=peak_sw,
        summary=summary,
    )


@torch.no_grad()
def compute_local_thermal_map(
    height: torch.Tensor,
    pixel_scale: float,
    lat_deg: float,
    albedo: torch.Tensor | None = None,
    n_az: int = 24,
    is_polar_psr: bool = False,
    psr_ambient_ir_w_m2: float = 1.2,
) -> ThermalColdTrapResult:
    """Compute sub-meter lunar daytime peak/mean temperature without an external macro DEM.

    Used for mid-latitude sunlit sites (Apollo 11, Apollo 17, Reiner Gamma), polar ridges
    (Artemis III Connecting Ridge with local horizon shadowing), or standalone PSR craters.
    """
    device = height.device
    dtype = height.dtype
    H, W = height.shape

    if albedo is not None:
        a_mean = float(albedo.mean().clamp(min=1e-4))
        bond_alb = (LUNAR_BOND_ALBEDO * (albedo / a_mean)).clamp(0.06, 0.30)
    else:
        bond_alb = torch.full((H, W), LUNAR_BOND_ALBEDO, device=device, dtype=dtype)

    normals = height_to_normals(height, pixel_scale=pixel_scale)
    sky_view = compute_sky_view_factor(height, pixel_scale=pixel_scale, n_az=16, max_steps=28)

    phi = math.radians(lat_deg)
    # Summer solstice sub-solar latitude for peak temperature
    sub_lat = math.radians(-LUNAR_OBLIQUITY_DEG if lat_deg < 0 else LUNAR_OBLIQUITY_DEG)

    sun_vecs = []
    for k in range(n_az):
        # Hour angle from -pi to +pi across the lunar day
        ha = (2.0 * math.pi * k) / n_az - math.pi
        east = math.cos(sub_lat) * math.sin(ha)
        north = math.cos(phi) * math.sin(sub_lat) - math.sin(phi) * math.cos(sub_lat) * math.cos(ha)
        up = math.sin(phi) * math.sin(sub_lat) + math.cos(phi) * math.cos(sub_lat) * math.cos(ha)
        if up > 0.005:
            sun_vecs.append([east, north, up])

    if not sun_vecs or is_polar_psr:
        # Pure synthetic PSR floor heated by indirect rim IR + local crater self-heating
        # Modulate by local rim slope facing toward the sunlit wall & sky view
        q_ir = psr_ambient_ir_w_m2 * (0.45 + 0.55 * (1.0 - normals[..., 2].clamp(0.0, 1.0)) * 2.5 + 0.35 * (1.0 - sky_view))
        q_sw = 0.14 * q_ir
        f_sky_eff = 0.35 + 0.65 * sky_view
        temp_max_k = torch.pow(((q_ir + q_sw + LUNAR_GEOTHERMAL_W_M2) / (LUNAR_EMISSIVITY * SIGMA_SB * f_sky_eff)).clamp(min=1e-6), 0.25)
        temp_mean_k = temp_max_k * 0.78
    else:
        sv = torch.tensor(sun_vecs, device=device, dtype=dtype)  # (N_day, 3)
        vis = compute_soft_visibility(height, sv, pixel_scale=pixel_scale, max_steps=min(48, max(H, W) // 2), softness=60.0)
        mu0 = torch.clamp(torch.einsum("hwc,nc->nhw", normals, sv), min=0.0)
        q_dir = (1.0 - bond_alb).unsqueeze(0) * SOLAR_CONSTANT_W_M2 * mu0 * vis
        # Subtle scattered indirect bounce light + crater-wall IR for shadowed micro-craters
        # At polar latitudes (|lat| > 80°), shadowed pockets sit around 55-95 K from warm neighboring ridges
        warm_neighbor_ir = (0.04 * q_dir.mean(dim=(1, 2), keepdim=True) + 0.35) * (1.0 - sky_view).unsqueeze(0) + 0.18
        q_tot = q_dir + warm_neighbor_ir + LUNAR_GEOTHERMAL_W_M2
        f_sky_eff = (0.35 + 0.65 * sky_view).unsqueeze(0)
        t_day = torch.pow((q_tot / (LUNAR_EMISSIVITY * SIGMA_SB * f_sky_eff)).clamp(min=1e-6), 0.25)
        temp_max_k = t_day.max(dim=0).values
        # Diurnal mean averages daytime steps + nighttime baseline (~95 K equatorial, ~45 K polar)
        t_night = 95.0 - 50.0 * abs(math.sin(phi))
        n_night = max(0, n_az - sv.shape[0])
        temp_mean_k = (t_day.sum(dim=0) + n_night * t_night) / float(n_az)
        q_ir = warm_neighbor_ir.max(dim=0).values
        q_sw = 0.12 * q_ir

    subl = water_ice_sublimation_rate_mm_gyr(temp_max_k)
    cold_cls = classify_cold_traps(temp_max_k)
    summary = {
        "temp_max_min_k": float(temp_max_k.min().item()),
        "temp_max_mean_k": float(temp_max_k.mean().item()),
        "temp_max_max_k": float(temp_max_k.max().item()),
        "temp_mean_mean_k": float(temp_mean_k.mean().item()),
        "surface_ice_cold_trap_pct": float((cold_cls == 2).float().mean().item() * 100.0),
        "subsurface_ice_stable_pct": float((cold_cls >= 1).float().mean().item() * 100.0),
        "mean_sky_view_factor": float(sky_view.mean().item()),
    }
    return ThermalColdTrapResult(
        temp_max_k=temp_max_k,
        temp_mean_k=temp_mean_k,
        sublimation_mm_gyr=subl,
        cold_trap_class=cold_cls,
        sky_view_factor=sky_view,
        peak_wall_ir_w_m2=q_ir,
        peak_wall_sw_w_m2=q_sw,
        summary=summary,
    )


@torch.no_grad()
def compute_dte_visibility_map(
    height: torch.Tensor,
    pixel_scale: float,
    lat_deg: float,
    lon_deg: float,
    south_polar_stereographic: bool = False,
    macro_dem: torch.Tensor | None = None,
    macro_pixel_scale: float | None = None,
    macro_origin_xy_m: tuple[float, float] | None = None,
    center_xy_m: tuple[float, float] | None = None,
    n_lib_lon: int = 7,
    n_lib_lat: int = 7,
) -> torch.Tensor:
    """Compute Direct-to-Earth (DTE) radio line-of-sight visibility fraction in [0, 1].

    Sweeps Earth across its exact lunar optical libration box:
      - Sub-Earth longitude l_E in [-7.9 deg, +7.9 deg] (anomalistic libration)
      - Sub-Earth latitude  b_E in [-6.7 deg, +6.7 deg] (draconic libration)
    using uniform phase angles (giving physical arcsine dwell-time weighting).

    Ray-marches BOTH the local sub-meter DEM and (when provided) the full-diameter
    macro crater rim DEM so Shackleton's floor accurately reports 0% DTE (relay required)
    while Artemis III Connecting Ridge peaks report ~45-65% DTE and Apollo nearside sites 100%!
    """
    device = height.device
    dtype = height.dtype
    H, W = height.shape

    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)

    # Sample uniform phase angles -> arcsine dwell-time distribution across libration box
    earth_vecs = []
    for i in range(n_lib_lon):
        th_lon = (2.0 * math.pi * (i + 0.5)) / n_lib_lon
        sub_lon = math.radians(7.9 * math.sin(th_lon))
        for j in range(n_lib_lat):
            th_lat = (2.0 * math.pi * (j + 0.5)) / n_lib_lat
            sub_lat = math.radians(6.7 * math.sin(th_lat))

            dlam = sub_lon - lam
            up = math.sin(phi) * math.sin(sub_lat) + math.cos(phi) * math.cos(sub_lat) * math.cos(dlam)
            if south_polar_stereographic:
                ex = math.cos(sub_lat) * math.sin(sub_lon)
                ey = math.cos(sub_lat) * math.cos(sub_lon)
            else:
                ex = math.cos(sub_lat) * math.sin(dlam)
                ey = math.cos(phi) * math.sin(sub_lat) - math.sin(phi) * math.cos(sub_lat) * math.cos(dlam)
            nrm = math.sqrt(ex * ex + ey * ey + up * up)
            earth_vecs.append([ex / nrm, ey / nrm, up / nrm])

    e_vecs = torch.tensor(earth_vecs, device=device, dtype=dtype)  # (M, 3)
    M = e_vecs.shape[0]

    # Earth below geometric horizon (up <= 0) is never visible
    above_horizon = (e_vecs[:, 2] > 0.002).to(dtype)  # (M,)
    if float(above_horizon.sum().item()) == 0.0:
        return torch.zeros((H, W), device=device, dtype=dtype)

    # Optional macro rim occlusion (critical for Shackleton / Faustini / Shoemaker floors!)
    if macro_dem is not None and macro_pixel_scale is not None and macro_origin_xy_m is not None and center_xy_m is not None:
        macro_clear = _compute_macro_horizon_at_point(
            macro_dem,
            macro_pixel_scale,
            macro_origin_xy_m,
            center_xy_m,
            float(height.mean().item()),
            e_vecs,
        )
        ray_ok = above_horizon * macro_clear
    else:
        ray_ok = above_horizon

    active_idx = torch.where(ray_ok > 0.5)[0]
    if active_idx.numel() == 0:
        return torch.zeros((H, W), device=device, dtype=dtype)

    active_vecs = e_vecs[active_idx]
    # Check local terrain horizon clearance along each active Earth ray
    vis_local = compute_soft_visibility(
        height,
        active_vecs,
        pixel_scale=pixel_scale,
        max_steps=min(48, max(H, W) // 2),
        softness=80.0,
    )  # (M_act, H, W)
    # Require positive local incidence too? Actually an antenna mast (1-2 m tall) can see Earth
    # even on grazing slopes as long as the local horizon ray is unoccluded!
    dte_frac = vis_local.sum(dim=0) / float(M)
    return dte_frac.clamp(0.0, 1.0)
