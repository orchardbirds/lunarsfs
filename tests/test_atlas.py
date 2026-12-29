"""Unit tests for Phase-B Artemis III South Pole Atlas builder (`lunarsfs.atlas`)."""

from __future__ import annotations

import json
from pathlib import Path

from lunarsfs.atlas import (
    ARTEMIS3_REGIONS,
    compute_artemis_mission_score,
    export_atlas_for_web,
    generate_ranking_report,
    load_or_init_manifest,
)
from lunarsfs.cli import build_parser


def test_artemis3_catalog_and_mission_scoring() -> None:
    """Verify all 13 official Artemis III candidate regions and monotonic mission scoring."""
    assert len(ARTEMIS3_REGIONS) == 13
    for r in ARTEMIS3_REGIONS:
        assert -90.0 <= r.lat_deg <= -84.0
        assert 0.0 <= r.lon_deg <= 360.0

    high = compute_artemis_mission_score(80.0, 95.0, 85.0, 8.0, 300.0)
    low = compute_artemis_mission_score(10.0, 15.0, 0.0, 0.0, None)
    assert 80.0 <= high <= 100.0
    assert 0.0 <= low < 25.0
    assert high > low


def test_atlas_manifest_resume_ranking_and_web_export(tmp_path: Path) -> None:
    """Verify checkpointed manifest persistence, ranking table, web export & CLI parser."""
    atlas_dir = tmp_path / "atlas"
    web_dir = tmp_path / "docs_atlas"
    fig_path = tmp_path / "ranking.png"

    man = load_or_init_manifest(atlas_dir, regions=ARTEMIS3_REGIONS[:2], size_px=64, pixel_scale_m=10.0)
    assert len(man["tiles"]) == 2
    assert all(t["status"] == "pending" for t in man["tiles"])

    # Simulate 2 completed tiles with compact web payloads
    for idx, t in enumerate(man["tiles"]):
        rid = t["tile_id"]
        t["status"] = "done"
        t["metrics"] = {
            "mission_score": 82.5 - idx * 14.0,
            "safe_landing_area_pct": 65.0 - idx * 10.0,
            "peak_solar_vis_pct": 88.0 - idx * 8.0,
            "peak_dte_pct": 52.0 - idx * 15.0,
            "ice_cold_trap_pct": 4.2 + idx * 1.5,
            "temp_max_min_k": 52.0 + idx * 6.0,
            "pad_to_ice_m": 420.0 + idx * 250.0,
        }
        rdir = atlas_dir / rid
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / f"{rid}_web.json").write_text(json.dumps({"key": rid, "title": t["title"]}), encoding="utf-8")

    (atlas_dir / "atlas_manifest.json").write_text(json.dumps(man), encoding="utf-8")

    md = generate_ranking_report(atlas_dir, figure_out=fig_path)
    assert md.exists() and fig_path.exists()
    txt = md.read_text(encoding="utf-8")
    assert "Connecting Ridge" in txt

    web_man = export_atlas_for_web(atlas_dir, web_atlas_dir=web_dir, ranking_fig_path=fig_path)
    wm = json.loads(web_man.read_text(encoding="utf-8"))
    assert wm["tile_count"] == 2
    assert (web_dir / f"{ARTEMIS3_REGIONS[0].region_id}.json").exists()

    p = build_parser()
    a = p.parse_args(["atlas", "build", "--export-web", "--size", "160"])
    assert a.command == "atlas" and a.atlas_action == "build" and a.export_web is True
    a_deep = p.parse_args(["atlas", "deep", "--grid", "5", "--with-shadowcam", "--export-web"])
    assert a_deep.atlas_action == "deep" and a_deep.grid == 5 and a_deep.with_shadowcam is True


def test_stitch_subtile_arrays_preserves_geometry() -> None:
    """Verify G×G sub-tile mosaic stitching preserves exact spatial ordering."""
    import numpy as np
    from lunarsfs.atlas import stitch_subtile_arrays

    grid = [
        [np.full((4, 4), r * 3 + c, dtype=np.float32) for c in range(3)]
        for r in range(3)
    ]
    stitched = stitch_subtile_arrays(grid)
    assert stitched.shape == (12, 12)
    assert stitched[0, 0] == 0.0 and stitched[0, 11] == 2.0
    assert stitched[11, 0] == 6.0 and stitched[11, 11] == 8.0
