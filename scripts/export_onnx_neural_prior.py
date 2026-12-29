"""Export trained SolarConditionedUNet weights to a single self-contained ONNX model for live in-browser inference.

Exports `outputs/neural_prior/solar_unet_v1.pt` -> `docs/models/solar_unet_v1.onnx`
with dynamic view count `K` (supports single-image K=1 through multi-view K=4+ live in
ONNX Runtime Web) and verifies strict numerical parity against PyTorch via `onnxruntime`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    build_neural_prior_inputs,
    load_neural_prior,
)


class _SolarUNetONNXCore(nn.Module):
    """Pure-tensor neural core taking `(K, 7, H, W)` and returning `(1, 3, H, W)` = `[dz_px, da, sigma_px]`."""

    def __init__(self, unet: SolarConditionedUNet) -> None:
        super().__init__()
        self.unet = unet

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        u = self.unet
        f1 = u.enc1(x_in)
        f2 = u.enc2(F.avg_pool2d(f1, 2))
        f3 = u.enc3(F.avg_pool2d(f2, 2))
        f4 = u.enc4(F.avg_pool2d(f3, 2))

        p1 = u.pool1(f1)
        p2 = u.pool2(f2)
        p3 = u.pool3(f3)
        p4 = u.pool4(f4)

        u3 = F.interpolate(p4, scale_factor=2.0, mode="bilinear", align_corners=False)
        d3 = u.dec3(torch.cat((u3, p3), dim=1))
        u2 = F.interpolate(d3, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = u.dec2(torch.cat((u2, p2), dim=1))
        u1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = u.dec1(torch.cat((u1, p1), dim=1))

        dz_px = u.max_delta_px * torch.tanh(u.head_dz(d1) / u.max_delta_px)
        da = 0.12 * torch.tanh(u.head_da(d1))
        sigma_px = F.softplus(u.head_sigma(d1) - 1.5) + 0.05
        return torch.cat((dz_px, da, sigma_px), dim=1)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ckpt_path = root / "outputs" / "neural_prior" / "solar_unet_v1.pt"
    out_path = root / "docs" / "models" / "solar_unet_v1.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    unet = load_neural_prior(ckpt_path, device="cpu")
    unet.eval()
    core = _SolarUNetONNXCore(unet).eval()

    dummy = torch.randn(2, 7, 96, 96, dtype=torch.float32)
    torch.onnx.export(
        core,
        (dummy,),
        str(out_path),
        input_names=["x_in"],
        output_names=["pred_dz_da_sigma"],
        dynamic_axes={
            "x_in": {0: "num_views", 2: "height", 3: "width"},
            "pred_dz_da_sigma": {2: "height", 3: "width"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Ensure single self-contained ONNX binary (no detached external weights file)
    model_proto = onnx.load(str(out_path), load_external_data=True)
    onnx.checker.check_model(model_proto)
    onnx.save_model(model_proto, str(out_path), save_as_external_data=False)

    # Verify strict numerical parity vs PyTorch across K=1 and K=4 at 96x96
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    for K in (1, 4):
        imgs = torch.rand(K, 96, 96) * 0.15 + 0.05
        svs = torch.tensor(
            [[0.8, 0.2, 0.56], [-0.75, 0.3, 0.59], [0.2, -0.82, 0.53], [-0.3, -0.78, 0.55]][:K],
            dtype=torch.float32,
        )
        svs = svs / svs.norm(dim=-1, keepdim=True)
        h_prior = torch.randn(96, 96) * 2.0
        scale = 1.0

        with torch.no_grad():
            h_pt, a_pt, s_pt = unet(imgs, svs, h_prior, pixel_scale=scale)
            x_in = build_neural_prior_inputs(imgs, svs, h_prior, pixel_scale=scale)

        t0 = time.perf_counter()
        ort_out = sess.run(None, {"x_in": x_in.numpy()})[0][0]  # (3, H, W)
        ms = (time.perf_counter() - t0) * 1000.0

        h_ort = h_prior.numpy() + ort_out[0] * scale
        a_ort = np.clip(0.14 + ort_out[1], 0.03, 0.45)
        s_ort = ort_out[2] * scale

        err_h = float(np.max(np.abs(h_pt.numpy() - h_ort)))
        err_a = float(np.max(np.abs(a_pt.numpy() - a_ort)))
        err_s = float(np.max(np.abs(s_pt.numpy() - s_ort)))
        assert max(err_h, err_a, err_s) < 1e-4, f"Parity error too high: {err_h}, {err_a}, {err_s}"
        print(
            f"[ONNX Parity K={K}] max_abs_err(h={err_h:.2e} m, a={err_a:.2e}, σ={err_s:.2e} m) | "
            f"CPU ORT latency={ms:.1f} ms"
        )

    sz_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported self-contained browser ONNX model -> {out_path} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
