"""Unit tests for the Self-Supervised Physics-Informed Neural Prior (SolarConditionedUNet)."""

from __future__ import annotations

from pathlib import Path

import torch

from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    load_neural_prior,
    reconstruct_with_neural_prior,
    save_neural_prior,
    self_supervised_physics_loss,
)


def test_solar_unet_variable_views_and_zero_init() -> None:
    """SolarConditionedUNet handles K=1 single-view and K=4 multi-view and starts at exact LOLA prior."""
    sc = generate_synthetic_lunar_scene(size=48, pixel_scale=0.5, seed=7)
    model = SolarConditionedUNet(base_ch=16)

    # Single-view K=1
    h1, a1, s1 = model(sc.train_images[:1], sc.train_sun_vecs[:1], sc.height_lola, pixel_scale=0.5)
    assert h1.shape == sc.height_lola.shape
    assert a1.shape == sc.height_lola.shape
    assert s1.shape == sc.height_lola.shape
    # Zero-initialized residual head starts right at LOLA prior
    assert torch.allclose(h1, sc.height_lola, atol=1e-5)

    # Multi-view K=4 on non-multiple-of-8 dimensions (padding test!)
    h_odd = sc.height_lola[:45, :43]
    im_odd = sc.train_images[:, :45, :43]
    h4, a4, s4 = model(im_odd, sc.train_sun_vecs, h_odd, pixel_scale=0.5)
    assert h4.shape == (45, 43)
    assert float(s4.min().item()) > 0.0


def test_self_supervised_physics_loss_backprops_to_unet() -> None:
    """Gradients flow end-to-end from differentiable lunar renderer + shadows into SolarConditionedUNet."""
    sc = generate_synthetic_lunar_scene(size=48, pixel_scale=0.5, seed=11)
    model = SolarConditionedUNet(base_ch=16)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    losses = []
    for _ in range(4):
        opt.zero_grad()
        h_p, a_p, s_p = model(sc.train_images[:2], sc.train_sun_vecs[:2], sc.height_lola, pixel_scale=0.5)
        loss, _ = self_supervised_physics_loss(
            h_p, a_p, s_p, sc.height_lola, sc.train_images, sc.train_sun_vecs, pixel_scale=0.5, shadow_steps=12
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Self-supervised physics loss did not decrease: {losses}"


def test_hybrid_neural_refinement_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify save/load checkpoint roundtrip and Hybrid Neural+Physics refinement."""
    sc = generate_synthetic_lunar_scene(size=48, pixel_scale=0.5, seed=13)
    model = SolarConditionedUNet(base_ch=16)
    ckpt = save_neural_prior(model, tmp_path / "test_unet.pt", metadata={"note": "unit-test"})
    loaded = load_neural_prior(ckpt)

    res = reconstruct_with_neural_prior(
        loaded, sc.train_images, sc.train_sun_vecs, sc.height_lola, pixel_scale=0.5, refine_steps=8
    )
    assert res.height_refined.shape == sc.height_lola.shape
    assert res.neural_time_sec >= 0.0
    assert res.refine_time_sec > 0.0
