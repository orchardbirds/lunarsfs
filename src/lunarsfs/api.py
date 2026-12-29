"""High-level any-coordinate reconstruction API for LunarSFS.

Enables one-call 3D lunar reconstruction from any selenographic `(lat, lon)` coordinate:
automatically streams real NASA LROC `NAC_PHO` (mid/low latitudes) or KPLO `ShadowCam` +
NASA PGDA LOLA (South Pole PSRs, `lat <= -80°`), runs differentiable photometric stereo
or 1-bounce crater-wall radiosity with Bayesian Bootstrap UQ, and exports GeoTIFFs,
a binary `.glb` 3D mesh, Artemis hazard maps, and an interactive 3D WebGL2 HTML viewer.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.global_moon import fetch_global_moon_tile, solve_global_moon_tile
from lunarsfs.data.global_planet import fetch_global_planet_tile, solve_global_planet_tile
from lunarsfs.data.nasa import fetch_lunar_coordinate_stack, load_geotiff_stack
from lunarsfs.data.shadowcam import fetch_polar_shadowcam_stack, load_shadowcam_psr_stack
from lunarsfs.device import get_device
from lunarsfs.export import export_geotiff, export_glb_mesh
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    load_neural_prior,
    reconstruct_with_neural_prior,
)
from lunarsfs.models.uncertainty import EnsembleUQResult, solve_ensemble_uq
from lunarsfs.physics.planets import compute_planetary_thermal_map, list_supported_planets
from lunarsfs.physics.thermal import compute_dte_visibility_map, compute_local_thermal_map
from lunarsfs.shadowcam_psr import solve_real_shadowcam_psr
from lunarsfs.solver import SolverConfig
from lunarsfs.viewer import export_interactive_viewer
from lunarsfs.viz import save_apollo_dashboard, save_hazard_dashboard, save_real_shadowcam_dashboard


@dataclass
class ReconstructionBundle:
    """Artifacts and quantitative metrics returned by `reconstruct_coordinates`."""

    mode: str
    site_name: str
    center_lat: float
    center_lon: float
    pixel_scale_m: float
    output_dir: Path
    dem_tif: Path
    uncertainty_tif: Path
    albedo_tif: Path
    glb_mesh: Path
    viewer_html: Path
    dashboard_png: Path
    hazards_png: Path
    report_json: Path
    metrics: dict[str, float]
    hazard_summary: dict[str, float]


def resolve_reconstruction_mode(lat: float, mode: str = "auto") -> str:
    """Choose `'shadowcam'` (South Pole <= -80°), `'nac'`, `'global'`, or `'auto'`."""
    mode_l = mode.lower().strip()
    if mode_l in {"nac", "shadowcam", "global"}:
        return mode_l
    if mode_l != "auto":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'nac', 'shadowcam', or 'global'.")
    return "shadowcam" if lat <= -80.0 else "nac"


def _coord_slug(lat: float, lon: float, planet: str = "moon") -> str:
    lon_360 = lon % 360.0
    ns = f"N{lat:.3f}" if lat >= 0 else f"S{abs(lat):.3f}"
    return f"{planet.strip().lower()}_{ns}_E{lon_360:.3f}".replace(".", "p")


def reconstruct_coordinates(
    lat: float,
    lon: float,
    mode: str = "auto",
    planet: str = "moon",
    name: str | None = None,
    size: int = 160,
    pixel_scale: float = 2.0,
    max_views: int = 8,
    lola_blur_m: float = 16.0,
    steps: int = 220,
    ensemble_size: int = 3,
    snap_nearest: bool = False,
    fast_neural: bool = False,
    instant_neural: bool = False,
    neural_checkpoint: str | Path | None = None,
    global_span_km: float | None = None,
    multiview_global: bool = True,
    query_ode: bool = True,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    seed: int = 42,
    device: str = "auto",
    verbose: bool = True,
) -> ReconstructionBundle:
    """Stream real NASA orbital data at `(lat, lon)` on Moon, Mercury, or Mars, solve 3D terrain + UQ, and export all artifacts."""
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude must be within [-90, 90] degrees (got {lat}).")

    planet_l = planet.strip().lower()
    supported = set(list_supported_planets())
    if planet_l not in supported:
        raise ValueError(f"Unsupported planet {planet!r}; expected one of {sorted(supported)}.")

    dev = get_device(device)
    chosen_mode = "global" if planet_l != "moon" else resolve_reconstruction_mode(lat, mode)
    lon_360 = float(lon) % 360.0
    slug = _coord_slug(lat, lon_360, planet=planet_l)

    cache_path = Path(data_dir) if data_dir is not None else Path("data") / slug
    out_dir = Path(output_dir) if output_dir is not None else Path("outputs") / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(
            f"LunarSFS Any-Coordinate Reconstruction | {planet_l.upper()} ({lat:+.4f}°, {lon_360:.4f}°E) | "
            f"mode={chosen_mode} | device={dev}"
        )

    def _run_global_whole_moon() -> ReconstructionBundle:
        default_cache = "global_moon_cache" if planet_l == "moon" else f"global_{planet_l}_cache"
        g_cache = Path(data_dir) if data_dir is not None else Path("data") / default_cache
        tile = fetch_global_planet_tile(
            planet=planet_l,
            lat_deg=lat,
            lon_deg=lon_360,
            span_km=global_span_km,
            size_px=size,
            multiview=multiview_global,
            query_ode=query_ode,
            cache_dir=g_cache,
            verbose=verbose,
        )
        ref_steps = 0 if instant_neural else min(40, max(20, steps // 5))
        g_res = solve_global_planet_tile(
            tile,
            refine_steps=ref_steps,
            neural_checkpoint=neural_checkpoint,
            device=dev,
            verbose=verbose,
        )
        h_m = g_res["height_mean"]
        u_m = g_res["height_std"]
        a_m = g_res["albedo_mean"]
        h_lola = g_res["height_lola"]
        sc = tile.pixel_scale_m
        site_label = name or f"{planet_l.title()} ({lat:+.3f}°, {lon_360:.3f}°E) · Global SFS"

        dem_tif = export_geotiff(h_m, out_dir / f"{slug}_dem.tif", pixel_scale=sc)
        unc_tif = export_geotiff(u_m, out_dir / f"{slug}_uncertainty.tif", pixel_scale=sc)
        alb_tif = export_geotiff(a_m, out_dir / f"{slug}_albedo.tif", pixel_scale=sc)
        glb_path = export_glb_mesh(h_m, a_m, out_dir / f"{slug}_3d.glb", pixel_scale=sc, vertical_exaggeration=1.6)
        haz = analyze_landing_hazards(
            h_m,
            pixel_scale=sc,
            uncertainty=u_m,
            lander_diameter_m=max(15.0, sc * 2.0),
            min_boulder_height_m=max(1.5, sc * 0.25),
        )
        haz_path = save_hazard_dashboard(h_m.detach().cpu().numpy(), haz, sc, site_label, out_dir / f"{slug}_hazards.png")
        dash_path = haz_path

        if planet_l == "moon":
            th_map = compute_local_thermal_map(h_m.detach().cpu(), pixel_scale=sc, lat_deg=lat, albedo=a_m.detach().cpu(), n_az=16)
            dte_map = compute_dte_visibility_map(h_m.detach().cpu(), pixel_scale=sc, lat_deg=lat, lon_deg=lon_360)
        else:
            th_map = compute_planetary_thermal_map(
                h_m.detach().cpu(), pixel_scale=sc, lat_deg=lat, planet=planet_l, albedo=a_m.detach().cpu(), n_az=16
            )
            dte_map = torch.full_like(h_m.detach().cpu(), 0.5)
        az_str = "/".join(f"{a:.0f}°" for a in (tile.view_azimuths_deg or [tile.sun_az_deg]))
        ode_sub = f" · ODE: {tile.ode_coverage['summary']}" if tile.ode_coverage and tile.ode_coverage.get("summary") else ""
        viewer_path = export_interactive_viewer(
            h_m,
            a_m,
            out_dir / f"{slug}_viewer.html",
            pixel_scale=sc,
            uncertainty=u_m,
            hazard_score=haz.ucb_slope_deg,
            prior_height=h_lola,
            temp_max_k=th_map.temp_max_k,
            dte_vis=dte_map,
            title=f"LunarSFS {planet_l.title()} — {site_label}",
            subtitle=f"{tile.imagery_source} + {tile.dem_source} · {sc:.1f} m/px · Sun az {az_str} (Δaz {tile.az_spread_deg:.0f}°){ode_sub}",
        )
        metrics_dict = {
            "sub_lola_rms_m": float(g_res["sub_lola_rms_m"]),
            "neural_time_ms": float(g_res["neural_time_ms"]),
            "elapsed_sec": float(g_res["elapsed_sec"]),
            "num_views": float(g_res.get("num_views", 1)),
            "az_spread_deg": float(g_res.get("az_spread_deg", 0.0)),
            "primary_psnr_db": float(g_res.get("primary_psnr_db", 0.0)),
            "has_albedo_anchor": 1.0 if g_res.get("has_albedo_anchor") else 0.0,
            "temp_max_min_k": float(th_map.summary.get("temp_max_min_k", th_map.temp_max_k.min().item())),
            "temp_max_mean_k": float(th_map.summary["temp_max_mean_k"]),
            "temp_max_max_k": float(th_map.summary.get("temp_max_max_k", th_map.temp_max_k.max().item())),
            "dte_mean_pct": float(dte_map.mean().item() * 100.0),
            "cache_hit": 1.0 if tile.cache_hit else 0.0,
        }
        report_path = out_dir / "report.json"
        report_path.write_text(
            json.dumps(
                {
                    "mode": "global",
                    "planet": planet_l,
                    "tile_id": tile.tile_id,
                    "imagery_source": tile.imagery_source,
                    "dem_source": tile.dem_source,
                    "view_sources": tile.view_sources,
                    "view_azimuths_deg": tile.view_azimuths_deg,
                    "ode_coverage": tile.ode_coverage,
                    "site_name": site_label,
                    "center_lat": lat,
                    "center_lon": lon_360,
                    "pixel_scale_m": sc,
                    "metrics": metrics_dict,
                    "hazard_summary": haz.summary,
                },
                indent=2,
            )
        )
        return ReconstructionBundle(
            mode="global",
            site_name=site_label,
            center_lat=lat,
            center_lon=lon_360,
            pixel_scale_m=sc,
            output_dir=out_dir,
            dem_tif=dem_tif,
            uncertainty_tif=unc_tif,
            albedo_tif=alb_tif,
            glb_mesh=glb_path,
            viewer_html=viewer_path,
            dashboard_png=dash_path,
            hazards_png=haz_path,
            report_json=report_path,
            metrics=metrics_dict,
            hazard_summary=haz.summary,
        )

    if chosen_mode == "global":
        return _run_global_whole_moon()

    if chosen_mode == "shadowcam":
        manifest_path = fetch_polar_shadowcam_stack(
            center_lat=lat,
            center_lon=lon_360,
            cache_dir=cache_path,
            size_px=size,
            pixel_scale=pixel_scale,
            max_views=max_views,
            site_name=name,
            verbose=verbose,
        )
        data = load_shadowcam_psr_stack(manifest_path, device=dev)
        res = solve_real_shadowcam_psr(
            data, steps=steps, ensemble_size=ensemble_size, seed=seed, verbose=verbose
        )
        dem_tif = export_geotiff(res.height_mean, out_dir / f"{slug}_dem.tif", geo=data.geo, pixel_scale=data.pixel_scale)
        unc_tif = export_geotiff(res.height_std, out_dir / f"{slug}_uncertainty.tif", geo=data.geo, pixel_scale=data.pixel_scale)
        alb_tif = export_geotiff(res.albedo_mean, out_dir / f"{slug}_albedo.tif", geo=data.geo, pixel_scale=data.pixel_scale)
        glb_path = export_glb_mesh(
            res.height_mean, res.albedo_mean, out_dir / f"{slug}_3d.glb", pixel_scale=data.pixel_scale, vertical_exaggeration=1.5
        )
        haz = analyze_landing_hazards(
            res.height_mean,
            pixel_scale=data.pixel_scale,
            uncertainty=res.height_std,
            lander_diameter_m=12.0,
            min_boulder_height_m=1.2,
        )
        dash_path = save_real_shadowcam_dashboard(data, res, out_dir / f"{slug}_dashboard.png")
        haz_path = save_hazard_dashboard(
            res.height_mean.cpu().numpy(), haz, data.pixel_scale, data.site_name, out_dir / f"{slug}_hazards.png"
        )
        viewer_path = export_interactive_viewer(
            res.height_mean,
            res.albedo_mean,
            out_dir / f"{slug}_viewer.html",
            pixel_scale=data.pixel_scale,
            uncertainty=res.height_std,
            hazard_score=haz.ucb_slope_deg,
            title=f"LunarSFS — {data.site_name}",
            subtitle=(
                f"Center ({lat:+.4f}°, {lon_360:.4f}°E) · {data.pixel_scale:.1f} m/px "
                f"Real NASA ShadowCam PSR Radiosity"
            ),
        )
        report_path = out_dir / "report.json"
        report_path.write_text(
            json.dumps(
                {
                    "mode": "shadowcam",
                    "site_name": data.site_name,
                    "center_lat": lat,
                    "center_lon": lon_360,
                    "pixel_scale_m": data.pixel_scale,
                    "metrics": res.metrics,
                    "hazard_summary": haz.summary,
                    "top_landing_sites": [asdict(s) for s in haz.top_landing_sites],
                },
                indent=2,
            )
        )
        return ReconstructionBundle(
            mode="shadowcam",
            site_name=data.site_name,
            center_lat=lat,
            center_lon=lon_360,
            pixel_scale_m=data.pixel_scale,
            output_dir=out_dir,
            dem_tif=dem_tif,
            uncertainty_tif=unc_tif,
            albedo_tif=alb_tif,
            glb_mesh=glb_path,
            viewer_html=viewer_path,
            dashboard_png=dash_path,
            hazards_png=haz_path,
            report_json=report_path,
            metrics=res.metrics,
            hazard_summary=haz.summary,
        )

    # Mid/low-latitude real NASA LROC NAC_PHO photometric stereo (with automatic Virtual Whole-Moon fallback!)
    try:
        manifest_path = fetch_lunar_coordinate_stack(
            center_lat=lat,
            center_lon=lon_360,
            cache_dir=cache_path,
            size_px=size,
            max_views=max_views,
            snap_nearest=snap_nearest,
            site_name=name,
            verbose=verbose,
        )
    except Exception as exc:
        if mode.lower().strip() == "auto":
            if verbose:
                print(
                    f"[Auto-Fallback -> Virtual Whole Moon] No curated NAC_PHO stack at ({lat:+.3f}°, {lon_360:.3f}°E) "
                    f"({exc}); streaming global NASA LOLA + Kaguya TC Ortho instead!"
                )
            return _run_global_whole_moon()
        raise
    scene_probe, _ = load_geotiff_stack(manifest_path, lola_blur_sigma_m=lola_blur_m, device=dev)
    patch_extent_m = scene_probe.height_gt.shape[0] * scene_probe.pixel_scale
    eff_lola_sigma_m = min(lola_blur_m, max(4.5, 0.11 * patch_extent_m))
    scene, geo = load_geotiff_stack(manifest_path, lola_blur_sigma_m=eff_lola_sigma_m, device=dev)

    shadow_steps = max(48, scene.height_gt.shape[0] // 2)
    cfg = SolverConfig(
        steps=steps,
        lr=0.045,
        align_lr=0.035,
        weight_lola=0.25 if geo.has_reference_dtm else 0.02,
        weight_albedo_tv=0.015,
        weight_height_smooth=0.004,
        lola_sigma_m=eff_lola_sigma_m,
        shadow_steps=shadow_steps,
        learn_alignment=True,
        learn_rotation=False,
        learn_gain=True,
        log_every=max(1, steps // 4),
    )

    init_alb = float(torch.clamp(scene.train_images.mean() * 2.5, 0.06, 0.18).item())

    if fast_neural or instant_neural:
        ckpt_candidates = [
            Path(neural_checkpoint) if neural_checkpoint is not None else None,
            Path("outputs/neural_prior/solar_unet_v1.pt"),
            Path(__file__).resolve().parent.parent.parent / "outputs" / "neural_prior" / "solar_unet_v1.pt",
        ]
        ckpt_found = next((p for p in ckpt_candidates if p is not None and p.exists()), None)
        if ckpt_found is not None:
            nn_model = load_neural_prior(ckpt_found, device=dev)
            if verbose:
                print(f"Loaded SolarConditionedUNet prior from {ckpt_found}")
        else:
            nn_model = SolarConditionedUNet(base_ch=32).to(dev)
            if verbose:
                print("No pretrained checkpoint found; running hybrid refinement from fresh SolarConditionedUNet.")
        ref_steps = 0 if instant_neural else min(40, max(20, steps // 5))
        nn_res = reconstruct_with_neural_prior(
            nn_model,
            scene.train_images,
            scene.train_sun_vecs,
            scene.height_lola,
            pixel_scale=scene.pixel_scale,
            refine_steps=ref_steps,
        )
        # Compute calibrated relight PSNR on held-out test views
        with torch.no_grad():
            from lunarsfs.physics.normals import height_to_normals
            from lunarsfs.physics.reflectance import lunar_lambert_reflectance
            from lunarsfs.physics.shadows import compute_soft_visibility
            nrm = height_to_normals(nn_res.height_refined, pixel_scale=scene.pixel_scale)
            vis = compute_soft_visibility(nn_res.height_refined, scene.test_sun_vecs, pixel_scale=scene.pixel_scale, max_steps=48)
            pred = lunar_lambert_reflectance(nrm, nn_res.albedo_refined, scene.test_sun_vecs, scene.test_view_vecs) * vis
            num = (pred * scene.test_images).sum(dim=(1, 2), keepdim=True)
            den = (pred * pred).sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
            mse = float(((pred * (num / den) - scene.test_images) ** 2).mean().item())
            peak = float(scene.test_images.max().item())
            relight_psnr = float(10.0 * torch.log10(torch.tensor((peak * peak) / max(mse, 1e-10))).item())

        uq_res = EnsembleUQResult(
            height_mean=nn_res.height_refined,
            height_std=nn_res.sigma_neural,
            albedo_mean=nn_res.albedo_refined,
            albedo_std=torch.zeros_like(nn_res.albedo_refined),
            member_heights=nn_res.height_refined.unsqueeze(0),
            member_results=[],
            metrics={
                "relight_psnr_db": relight_psnr,
                "uq_mean_std_m": float(nn_res.sigma_neural.mean().item()),
                "neural_time_ms": nn_res.neural_time_sec * 1000.0,
                "refine_time_sec": nn_res.refine_time_sec,
            },
            elapsed_sec=nn_res.neural_time_sec + nn_res.refine_time_sec,
        )
        if verbose:
            print(
                f"Neural Prior ({'instant' if instant_neural else f'hybrid+{ref_steps} steps'}): "
                f"neural={nn_res.neural_time_sec*1000:.0f} ms, refine={nn_res.refine_time_sec:.2f} s, "
                f"Relight PSNR={relight_psnr:.2f} dB"
            )
    else:
        def _factory(base_h: torch.Tensor, member_seed: int) -> MultiResHeightAlbedoGrid:
            torch.manual_seed(member_seed)
            return MultiResHeightAlbedoGrid(base_height=base_h, init_albedo=init_alb, min_res=16)

        uq_res = solve_ensemble_uq(
            model_factory=_factory,
            scene=scene,
            config=cfg,
            num_members=ensemble_size,
            dirichlet_alpha=1.5,
            prior_perturb_std=0.12 if geo.has_reference_dtm else 0.05,
            seed=seed,
            model_name=f"{slug}Ensemble",
            verbose=verbose,
        )

    dem_tif = export_geotiff(uq_res.height_mean, out_dir / f"{slug}_dem.tif", geo=geo, pixel_scale=scene.pixel_scale)
    unc_tif = export_geotiff(uq_res.height_std, out_dir / f"{slug}_uncertainty.tif", geo=geo, pixel_scale=scene.pixel_scale)
    alb_tif = export_geotiff(uq_res.albedo_mean, out_dir / f"{slug}_albedo.tif", geo=geo, pixel_scale=scene.pixel_scale)
    glb_path = export_glb_mesh(
        uq_res.height_mean,
        uq_res.albedo_mean,
        out_dir / f"{slug}_3d.glb",
        pixel_scale=scene.pixel_scale,
        vertical_exaggeration=1.5,
    )
    haz = analyze_landing_hazards(
        uq_res.height_mean,
        pixel_scale=scene.pixel_scale,
        uncertainty=uq_res.height_std,
        lander_diameter_m=10.0,
        min_boulder_height_m=0.8,
    )
    dash_path = save_apollo_dashboard(scene, uq_res, geo.site_name, out_dir / f"{slug}_dashboard.png")
    haz_path = save_hazard_dashboard(
        uq_res.height_mean.cpu().numpy(), haz, scene.pixel_scale, geo.site_name, out_dir / f"{slug}_hazards.png"
    )
    actual_lat = geo.center_lat if geo.center_lat is not None else lat
    actual_lon = geo.center_lon if geo.center_lon is not None else lon_360
    th_map = compute_local_thermal_map(
        uq_res.height_mean.detach().cpu(), pixel_scale=scene.pixel_scale, lat_deg=actual_lat, albedo=uq_res.albedo_mean.detach().cpu(), n_az=16
    )
    dte_map = compute_dte_visibility_map(
        uq_res.height_mean.detach().cpu(), pixel_scale=scene.pixel_scale, lat_deg=actual_lat, lon_deg=actual_lon
    )
    viewer_path = export_interactive_viewer(
        uq_res.height_mean,
        uq_res.albedo_mean,
        out_dir / f"{slug}_viewer.html",
        pixel_scale=scene.pixel_scale,
        uncertainty=uq_res.height_std,
        hazard_score=haz.ucb_slope_deg,
        prior_height=scene.height_lola,
        temp_max_k=th_map.temp_max_k,
        dte_vis=dte_map,
        title=f"LunarSFS — {geo.site_name}",
        subtitle=f"Center ({actual_lat:+.4f}°, {actual_lon:.4f}°E) · {scene.pixel_scale:.2f} m/px Real NASA LROC NAC",
    )
    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "mode": "nac",
                "site_name": geo.site_name,
                "center_lat": actual_lat,
                "center_lon": actual_lon,
                "pixel_scale_m": scene.pixel_scale,
                "has_reference_dtm": geo.has_reference_dtm,
                "metrics": uq_res.metrics,
                "hazard_summary": haz.summary,
                "top_landing_sites": [asdict(s) for s in haz.top_landing_sites],
                "top_boulders": [asdict(b) for b in haz.boulders[:20]],
            },
            indent=2,
        )
    )
    return ReconstructionBundle(
        mode="nac",
        site_name=geo.site_name,
        center_lat=actual_lat,
        center_lon=actual_lon,
        pixel_scale_m=scene.pixel_scale,
        output_dir=out_dir,
        dem_tif=dem_tif,
        uncertainty_tif=unc_tif,
        albedo_tif=alb_tif,
        glb_mesh=glb_path,
        viewer_html=viewer_path,
        dashboard_png=dash_path,
        hazards_png=haz_path,
        report_json=report_path,
        metrics=uq_res.metrics,
        hazard_summary=haz.summary,
    )
