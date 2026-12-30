"""Unit & integration tests for LunarSFS-Bench (dataset splits, Croissant metadata, and 6-family baselines)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from lunarsfs.benchmark.baselines import (
    AttentionPSTransformer,
    evaluate_reconstruction,
    infer_neural_model,
    solve_frankot_chellappa,
    solve_hybrid_neural_physics,
    solve_physics_baseline,
    train_neural_benchmark_model,
)
from lunarsfs.benchmark.dataset import (
    BENCH_NAC_SITES,
    LunarSFSBenchDataset,
    _save_bench_manifest,
    write_croissant_metadata,
)
from lunarsfs.data.synthetic import generate_synthetic_lunar_scene


def test_bench_site_catalog_has_strict_geographic_disjoint_splits() -> None:
    """Verify all 12 NASA LROC SDPPHO+NAC_DTM sites have zero overlap across train/val/test."""
    assert len(BENCH_NAC_SITES) == 12
    by_split = {sp: {s.site_key for s in BENCH_NAC_SITES if s.split == sp} for sp in ("train", "val", "test")}
    assert len(by_split["train"]) == 6
    assert len(by_split["val"]) == 2
    assert len(by_split["test"]) == 4
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])
    # Distinct pho folders too (zero shared NASA folders across splits)
    folders = [s.pho_folder for s in BENCH_NAC_SITES]
    assert len(folders) == len(set(folders))


def test_pytorch_dataset_croissant_and_all_six_baseline_families(tmp_path: Path) -> None:
    """Smoke-test LunarSFSBenchDataset, Croissant 1.0 JSON-LD, and all 6 benchmark model families."""
    pdir = tmp_path / "patches"
    pdir.mkdir(parents=True)
    samples_by_id = {}
    for sp, sid, seed in [("train", "tr_0", 1), ("train", "tr_1", 2), ("val", "va_0", 3), ("test", "te_0", 4)]:
        sc = generate_synthetic_lunar_scene(size=32, seed=seed, device="cpu")
        npz_rel = f"patches/{sid}.npz"
        np.savez_compressed(
            tmp_path / npz_rel,
            images_train=sc.train_images.numpy().astype(np.float32),
            sun_train=sc.train_sun_vecs.numpy().astype(np.float32),
            images_test=sc.test_images.numpy().astype(np.float32),
            sun_test=sc.test_sun_vecs.numpy().astype(np.float32),
            dtm_gt=sc.height_gt.numpy().astype(np.float32),
            prior_lola=sc.height_lola.numpy().astype(np.float32),
            pixel_scale=np.float32(sc.pixel_scale),
        )
        samples_by_id[sid] = {
            "sample_id": sid,
            "site_key": f"site_{sid}",
            "split": sp,
            "geology": "Synthetic Test",
            "npz_rel": npz_rel,
        }

    man = _save_bench_manifest(tmp_path, samples_by_id, lola_blur_m=16.0)
    cr_path = write_croissant_metadata(tmp_path, man)
    cr = json.loads(cr_path.read_text(encoding="utf-8"))
    assert cr["@type"] == "sc:Dataset" and cr["cr:conformsTo"] == "http://mlcommons.org/croissant/1.0"

    ds_tr = LunarSFSBenchDataset(tmp_path, split="train")
    ds_te = LunarSFSBenchDataset(tmp_path, split="test")
    assert len(ds_tr) == 2 and len(ds_te) == 1
    train_list = [ds_tr[i] for i in range(len(ds_tr))]
    te_sample = ds_te[0]

    # 1. Frankot-Chellappa
    h_fc, a_fc, dt_fc = solve_frankot_chellappa(te_sample)
    m_fc = evaluate_reconstruction(h_fc, a_fc, te_sample, dt_fc)
    assert np.isfinite(m_fc["height_rmse_m"]) and m_fc["relight_psnr_db"] > 5.0

    # 2. Diff Physics SFS (Hapke) & 3. Coordinate INR (BARF)
    h_ph, a_ph, dt_ph = solve_physics_baseline(te_sample, "grid", "hapke", True, steps=12, seed=42)
    m_ph = evaluate_reconstruction(h_ph, a_ph, te_sample, dt_ph)
    assert np.isfinite(m_ph["height_rmse_m"])

    h_inr, a_inr, dt_inr = solve_physics_baseline(te_sample, "inr", "lunar_lambert", False, steps=10, seed=42)
    m_inr = evaluate_reconstruction(h_inr, a_inr, te_sample, dt_inr)
    assert np.isfinite(m_inr["height_rmse_m"])

    # 4. Supervised U-Net, 5. Attention-PS Transformer, 6. Self-Supervised UNet + Hybrid
    sup_m = train_neural_benchmark_model("unet", "supervised", train_list, steps=4, crop_px=32, seed=42)
    attn_m = train_neural_benchmark_model("attn_ps", "self_supervised", train_list, steps=4, crop_px=32, seed=42)
    ss_m = train_neural_benchmark_model("unet", "self_supervised", train_list, steps=4, crop_px=32, seed=42)
    assert isinstance(attn_m, AttentionPSTransformer)

    for mdl in (sup_m, attn_m, ss_m):
        hm, am, dtm = infer_neural_model(mdl, te_sample)
        mm = evaluate_reconstruction(hm, am, te_sample, dtm)
        assert hm.shape == (32, 32) and np.isfinite(mm["height_rmse_m"])

    hh, ah, dth = solve_hybrid_neural_physics(ss_m, te_sample, refine_steps=8, seed=42)
    mh = evaluate_reconstruction(hh, ah, te_sample, dth)
    assert hh.shape == (32, 32) and np.isfinite(mh["height_rmse_m"])


def test_mars_hirise_dataset_and_macro_sun_estimator(tmp_path: Path) -> None:
    """Verify MarsHiRISEBenchDataset loader & macro-slope Sun estimator without network."""
    from lunarsfs.benchmark.hirise import (
        MARS_HIRISE_SITES,
        MarsHiRISEBenchDataset,
        _estimate_macro_sun_vector,
    )

    assert len(MARS_HIRISE_SITES) >= 2
    sc = generate_synthetic_lunar_scene(size=48, seed=7, device="cpu")
    sv_est = _estimate_macro_sun_vector(
        sc.height_lola.numpy(), sc.train_images[0].numpy(), pixel_scale=float(sc.pixel_scale)
    )
    assert sv_est.shape == (3,)
    assert abs(float(np.linalg.norm(sv_est)) - 1.0) < 1e-4
    assert sv_est[2] > 0.3

    (tmp_path / "patches").mkdir(parents=True)
    np.savez_compressed(
        tmp_path / "patches" / "mars_test_p0.npz",
        images_train=sc.train_images[:1].numpy().astype(np.float32),
        sun_train=sv_est[None, :],
        images_test=sc.train_images[:1].numpy().astype(np.float32),
        sun_test=sv_est[None, :],
        dtm_gt=sc.height_gt.numpy().astype(np.float32),
        prior_lola=sc.height_lola.numpy().astype(np.float32),
        pixel_scale=np.float32(1.0),
    )
    (tmp_path / "hirise_manifest.json").write_text(
        json.dumps(
            {
                "benchmark_name": "Test HiRISE",
                "total_samples": 1,
                "samples": [
                    {
                        "sample_id": "mars_test_p0",
                        "site_key": "mars_jezero_perseverance",
                        "title": "Jezero Test",
                        "npz_rel": "patches/mars_test_p0.npz",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ds = MarsHiRISEBenchDataset(tmp_path)
    assert len(ds) == 1
    item = ds[0]
    assert item["planet"] == "mars" and item["dtm_gt"].shape == (48, 48)


def test_published_croissant_metadata_is_strictly_valid() -> None:
    """Verify paper/benchmark/croissant.json passes strict MLCommons Croissant 1.0 schema checks."""
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    cr_path = root / "paper" / "benchmark" / "croissant.json"
    val_script = root / "scripts" / "validate_croissant.py"
    if not (cr_path.exists() and val_script.exists()):
        return
    spec = importlib.util.spec_from_file_location("validate_croissant", val_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    errs = mod.validate_croissant_file(cr_path)
    assert errs == [], f"Croissant 1.0 validation errors: {errs}"
