"""Geospatial GeoTIFF and 3D mesh (.glb / .obj) exporters for LunarSFS."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from lunarsfs.data.nasa import GeoMetadata
from lunarsfs.physics.normals import height_to_normals


def export_geotiff(
    array: torch.Tensor | np.ndarray,
    out_path: str | Path,
    geo: GeoMetadata | None = None,
    pixel_scale: float = 0.5,
) -> Path:
    """Export a 2D float32 lunar map (DEM, albedo, σ_z, or slope) as a GeoTIFF."""
    import rasterio
    from rasterio.transform import Affine

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = array.detach().cpu().numpy().astype(np.float32) if isinstance(array, torch.Tensor) else np.asarray(array, dtype=np.float32)
    H, W = arr.shape

    if geo is not None and geo.transform is not None:
        transform = Affine(*geo.transform)
        crs = geo.crs_wkt
    else:
        transform = Affine(pixel_scale, 0.0, 0.0, 0.0, -pixel_scale, H * pixel_scale)
        crs = None

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(arr, 1)
    return out_path


def _build_terrain_mesh(
    height: torch.Tensor | np.ndarray,
    albedo: torch.Tensor | np.ndarray | None,
    pixel_scale: float,
    vertical_exaggeration: float = 1.0,
    uncertainty: torch.Tensor | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (positions, normals, colors_rgba, indices) in glTF Y-up convention."""
    h_t = height.detach().cpu().float() if isinstance(height, torch.Tensor) else torch.as_tensor(height, dtype=torch.float32)
    h_scaled = h_t * vertical_exaggeration
    H, W = h_scaled.shape

    # Surface normals in (East, North, Up) -> glTF (X=East, Y=Up, Z=South=-North)
    n_enu = height_to_normals(h_scaled, pixel_scale=pixel_scale).numpy()
    normals = np.stack((n_enu[..., 0], n_enu[..., 2], -n_enu[..., 1]), axis=-1).reshape(-1, 3).astype(np.float32)

    h_np = h_scaled.numpy()
    xs = (np.arange(W, dtype=np.float32) - (W - 1) * 0.5) * pixel_scale
    zs = (np.arange(H, dtype=np.float32) - (H - 1) * 0.5) * pixel_scale
    zz, xx = np.meshgrid(zs, xs, indexing="ij")
    yy = (h_np - float(h_np.mean())).astype(np.float32)
    positions = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)

    # Vertex colors (RGBA float32): albedo grayscale or subtle uncertainty tint
    if albedo is not None:
        a_np = albedo.detach().cpu().numpy().astype(np.float32) if isinstance(albedo, torch.Tensor) else np.asarray(albedo, dtype=np.float32)
        lo, hi = float(np.percentile(a_np, 2)), float(np.percentile(a_np, 98))
        gray = np.clip((a_np - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        # Apply gentle gamma for realistic lunar visual contrast
        gray = np.power(0.18 + 0.72 * gray, 1.0 / 1.4).astype(np.float32)
    else:
        gray = np.full((H, W), 0.55, dtype=np.float32)

    r = gray.copy()
    g = gray.copy()
    b = gray.copy()

    if uncertainty is not None:
        u_np = uncertainty.detach().cpu().numpy().astype(np.float32) if isinstance(uncertainty, torch.Tensor) else np.asarray(uncertainty, dtype=np.float32)
        u_norm = np.clip(u_np / max(float(np.percentile(u_np, 98)), 1e-5), 0.0, 1.0)
        # Tint high-uncertainty pixels gently toward warm amber
        r = np.clip(r * (1.0 - 0.5 * u_norm) + 0.95 * (0.5 * u_norm), 0.0, 1.0)
        g = np.clip(g * (1.0 - 0.5 * u_norm) + 0.35 * (0.5 * u_norm), 0.0, 1.0)
        b = np.clip(b * (1.0 - 0.65 * u_norm), 0.0, 1.0)

    colors = np.stack((r, g, b, np.ones_like(r)), axis=-1).reshape(-1, 4).astype(np.float32)

    # Two triangles per grid quad (CCW winding looking from +Y up)
    r_idx = np.arange(H - 1, dtype=np.uint32)[:, None]
    c_idx = np.arange(W - 1, dtype=np.uint32)[None, :]
    v00 = (r_idx * W + c_idx).ravel()
    v01 = v00 + 1
    v10 = v00 + W
    v11 = v10 + 1
    tri1 = np.stack((v00, v10, v01), axis=-1)
    tri2 = np.stack((v01, v10, v11), axis=-1)
    indices = np.concatenate((tri1, tri2), axis=0).astype(np.uint32).ravel()

    return positions, normals, colors, indices


def export_glb_mesh(
    height: torch.Tensor | np.ndarray,
    albedo: torch.Tensor | np.ndarray | None,
    out_path: str | Path,
    pixel_scale: float = 0.5,
    vertical_exaggeration: float = 1.0,
    uncertainty: torch.Tensor | np.ndarray | None = None,
) -> Path:
    """Export reconstructed lunar 3D terrain as a binary glTF 2.0 (.glb) file.

    Opens natively in macOS QuickLook, Blender, Three.js, and web viewers.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    positions, normals, colors, indices = _build_terrain_mesh(
        height, albedo, pixel_scale, vertical_exaggeration, uncertainty
    )

    pos_bytes = positions.tobytes()
    nrm_bytes = normals.tobytes()
    col_bytes = colors.tobytes()
    idx_bytes = indices.tobytes()

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    pos_bytes = _pad4(pos_bytes)
    nrm_bytes = _pad4(nrm_bytes)
    col_bytes = _pad4(col_bytes)
    idx_bytes = _pad4(idx_bytes)

    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_col = off_nrm + len(nrm_bytes)
    off_idx = off_col + len(col_bytes)
    bin_blob = pos_bytes + nrm_bytes + col_bytes + idx_bytes

    pos_min = positions.min(axis=0).tolist()
    pos_max = positions.max(axis=0).tolist()

    gltf = {
        "asset": {"version": "2.0", "generator": "LunarSFS"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "LunarTerrain"}],
        "materials": [
            {
                "name": "LunarRegolith",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.95,
                },
            }
        ],
        "meshes": [
            {
                "name": "LunarTerrainMesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_col, "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(positions.shape[0]),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(normals.shape[0]),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": int(colors.shape[0]),
                "type": "VEC4",
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": int(indices.shape[0]),
                "type": "SCALAR",
            },
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob

    out_path.write_bytes(header + json_chunk + bin_chunk)
    return out_path


def export_obj_mesh(
    height: torch.Tensor | np.ndarray,
    out_path: str | Path,
    pixel_scale: float = 0.5,
    vertical_exaggeration: float = 1.0,
) -> Path:
    """Export reconstructed terrain as a standard Wavefront .obj mesh."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    positions, _, _, indices = _build_terrain_mesh(height, None, pixel_scale, vertical_exaggeration)
    tris = indices.reshape(-1, 3) + 1
    lines = ["# LunarSFS 3D Terrain Mesh"]
    lines.extend(f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in positions)
    lines.extend(f"f {a} {b} {c}" for a, b, c in tris)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path
