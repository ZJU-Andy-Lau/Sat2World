"""Lossless ENU Gaussian export and interoperable 3DGS PLY."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from geometry.enu_rpc import CropCamera, ENURPC
from render.enu_gaussians import RenderCamera


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def export_field(root, field, metadata, *, camera=None, surface=None, side=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    values = {name: _array(item) for name, item in field.items()}
    np.savez_compressed(root / "gaussians.npz", **values)
    data = {**metadata, "format": "sat2world_enu_gaussians_v1", "width": side, "units": "m",
            "axes": ["East", "North", "Up"], "quaternion_order": "wxyz", "sh_degree": 0}
    if camera is not None:
        data["camera"] = {"projection": camera.projection, "fit": camera.fit, "depth_shift": camera.depth_shift}
        matrices = {"correction": camera.correction, "affine": camera.affine, "depth_axis": camera.depth_axis,
                    "K": camera.K, "w2c": camera.w2c}
        if camera.rpc is not None:
            rpc = camera.rpc.rpc
            data["camera"].update(up_min=rpc.up_min, up_max=rpc.up_max)
            matrices["full_to_crop"] = camera.rpc.full_to_crop
            matrices.update({name: value for name, value in vars(rpc).items() if torch.is_tensor(value)})
        np.savez(root / "camera.npz", **{name: _array(item) for name, item in matrices.items() if item is not None})
    if surface is not None:
        np.savez_compressed(root / "surface.npz", **{name: _array(item) for name, item in surface.items()})
    (root / "scene.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    _write_ply(root / "gaussians.ply", values)


def _write_ply(path, field):
    x, rgb = field["means"], field["rgb"]
    alpha = np.clip(field["alpha"], 1e-6, 1 - 1e-6)
    names = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
    columns = np.column_stack((x, np.zeros_like(x), (rgb - .5) / math.sqrt(1 / (4 * math.pi)),
                               np.log(alpha / (1 - alpha)), np.log(field["scales"]), field["quats"]))
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(x)}",
              *(f"property float {name}" for name in names), "end_header", ""]
    with path.open("wb") as stream:
        stream.write("\n".join(header).encode("ascii"))
        stream.write(columns.astype("<f4").tobytes())


def load_render_export(root, device):
    root = Path(root)
    data = json.loads((root / "scene.json").read_text())
    if data.get("format") != "sat2world_enu_gaussians_v1" or "camera" not in data:
        raise ValueError("export does not contain a stage-four target camera")
    with np.load(root / "gaussians.npz") as archive:
        field = {name: torch.from_numpy(archive[name]).to(device) for name in archive.files}
    with np.load(root / "camera.npz") as archive:
        tensors = {name: torch.from_numpy(archive[name]) for name in archive.files}
    camera = data["camera"]
    names = ("world_center", "world_scale", "image_center", "image_scale", "forward", "inverse_seed")
    rpc = None
    if "full_to_crop" in tensors:
        rpc = ENURPC(*(tensors[name] for name in names), camera["up_min"], camera["up_max"])
        rpc = CropCamera(rpc, tensors["full_to_crop"])
    return field, RenderCamera(
        camera["projection"], rpc, tensors["correction"], camera["fit"],
        tensors["affine"], tensors["depth_axis"], camera["depth_shift"], tensors.get("K"), tensors.get("w2c"),
    ), data
