"""Predict ENU Gaussians from source RGB, RPC, crop windows and an external height."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torch.nn.functional import avg_pool2d

from dataset.enu_dataset import enu_ray_grid
from dataset.io import read_image_tif, read_rpc_file
from dataset.phase1_dataset import directed_edges
from geometry.enu_rpc import CropCamera, ENUFrame, fit_enu_rpc
from geometry.phase1_geometry import GRID, PATCH, SIZE, unproject
from model.enu_stage4_gaussians import ENUGaussianModel
from render.enu_gaussian_io import export_field, load_render_export
from render.enu_gaussians import fit_render_camera, given_pinhole, render_gaussians
from scripts.phase1_match import run_metadata, to_device


def _window(entry):
    top, left = entry.get("window", (0, 0))
    if any(type(value) is not int or value < 0 for value in (top, left)):
        raise ValueError("each crop window specifies two nonnegative integer coordinates")
    return top, left, SIZE, SIZE


def _camera(rpc, frame, entry, cfg):
    top, left, height, width = _window(entry)
    fitted, _ = fit_enu_rpc(rpc, frame, (height, width), cfg["fit"], pixel_origin=(top, left))
    return CropCamera(fitted, torch.eye(3, dtype=torch.float64))


def inference_sample(spec, cfg):
    entries = spec["sources"]
    if not 3 <= len(entries) <= 5:
        raise ValueError("use three to five source views, starting with the trusted reference")
    height = torch.tensor(float(spec["height_m"]), dtype=torch.float64)
    if not bool(height.isfinite()):
        raise ValueError("the external ellipsoidal height must be finite")
    top, left, _, _ = _window(entries[0])
    identity = torch.eye(3, dtype=torch.float64)
    rpcs = [read_rpc_file(entry["rpc"]) for entry in entries]
    origin, valid, _ = unproject(
        rpcs[0], height.new_tensor([[top + (SIZE - 1) / 2, left + (SIZE - 1) / 2]]), height, identity,
    )
    if not bool(valid[0]):
        raise ValueError("the reference crop center failed RPC inversion")
    frame = ENUFrame.at(origin[0])
    images, masks = zip(*(read_image_tif(entry["image"], window=_window(entry), return_valid_mask=True)
                          for entry in entries))
    images, masks = torch.stack(images), torch.stack(masks)
    if images.shape[-2:] != (SIZE, SIZE) or images.min() < 0 or images.max() > 1:
        raise ValueError("source crops must be 512x512 with RGB in [0,1]")
    cameras = [_camera(rpc, frame, entry, cfg) for rpc, entry in zip(rpcs, entries, strict=True)]
    levels = torch.tensor(cfg["ray_up_m"], dtype=torch.float64)
    rays, valid, _ = enu_ray_grid(cameras, levels, GRID)
    fine, fine_valid, _ = enu_ray_grid(cameras, levels, cfg["fine_ray_grid"])
    if any(float(item.float().mean()) < cfg["min_ray_valid"] for item in (valid, fine_valid)):
        raise ValueError("insufficient source ray coverage")
    patch_masks = avg_pool2d(masks[:, None].float(), PATCH, PATCH).reshape(len(entries), GRID**2) >= .75
    sample = {"inputs": {"images": images, "image_masks": masks, "patch_masks": patch_masks, "raymap": rays,
                         "ray_valid": valid, "fine_raymap": fine, "fine_ray_valid": fine_valid,
                         "edges": directed_edges(len(entries))}, "labels": []}
    metadata = {"sources": entries, "reference_index": 0, "enu_origin": frame.origin.tolist(),
                "enu_center_ecef": frame.center_ecef.tolist(), "enu_rotation": frame.rotation.tolist(),
                "height_datum": "ellipsoidal", "input_height_m": float(height)}
    target = spec.get("target")
    target_camera = _camera(read_rpc_file(target["rpc"]), frame, target, cfg) if target and "rpc" in target else None
    if target:
        metadata["target"] = target
    return sample, cameras, target_camera, metadata


def _save_render(path, rendered):
    rgb = (rendered["rgb"].permute(1, 2, 0).detach().cpu().clamp(0, 1) * 255).round().byte().numpy()
    Image.fromarray(rgb).save(path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene-spec", type=Path)
    mode.add_argument("--render-export", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--omega-weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-gaussians", action="store_true",
                        help="Export every valid source-grid point instead of applying the checkpoint budget")
    args = parser.parse_args()
    if args.render_export and args.all_gaussians:
        parser.error("--all-gaussians requires --scene-spec")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.render_export:
        field, camera, metadata = load_render_export(args.render_export, "cuda")
        result = render_gaussians(field, camera, metadata["width"], with_surface=True)
        _save_render(args.output / "render.png", result)
        return
    if args.omega_weights is None or args.checkpoint is None:
        parser.error("--scene-spec requires --omega-weights and --checkpoint")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if state["phase"] != "enu_stage4_gaussians_v1":
        raise ValueError("inference requires a stage-four checkpoint")
    provenance = run_metadata(args.omega_weights)
    if (provenance["weights_sha256"] != state["immutable"]["weight_sha256"]
            or provenance["omega_commit"] != state["immutable"]["omega_commit"]):
        raise ValueError("checkpoint and frozen Omega weights differ")
    cfg = state["config"]
    spec = json.loads(args.scene_spec.read_text())
    sample, cameras, target, metadata = inference_sample(spec, cfg["data"])
    inputs, _ = to_device(sample, "cuda")
    model = ENUGaussianModel(args.omega_weights, cfg)
    model.initialize(state)
    model.cuda().eval()
    options = dict(cfg["stage4"])
    if "inference_side" in options:
        options["prediction_side"] = options["render_side"] = options["inference_side"]
    prediction_side = options.get("prediction_side", cfg["geometry"]["dense_grid"])
    if args.all_gaussians:
        options.update(max_gaussians=None, voxel_m=0.)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, surface = model.prepare_surface(inputs, cameras)
        surface = model.gaussian_surface(inputs, surface, options)
        field, _ = model.predict_field(inputs, surface, list(range(len(cameras))), options)
    valid_key = "valid" if options["center"] == "final" else "rpc_valid"
    metadata.update(prediction_side=prediction_side, render_side=options["render_side"],
                    max_gaussians=options["max_gaussians"],
                    valid_candidates=int(surface[valid_key].sum()), gaussian_count=len(field["means"]))
    render_cam = None
    if target is not None:
        identity = torch.eye(3, dtype=torch.float64)
        render_cam = fit_render_camera(target, identity, cfg["data"]["fit"]["up_range_m"], options["projection"],
                                       p95_px=options["fit_p95_px"], max_px=options["fit_max_px"])
    elif spec.get("target"):
        render_cam = given_pinhole(spec["target"]["K"], spec["target"]["w2c"])
    if render_cam is not None:
        result = render_gaussians(field, render_cam, options["render_side"], with_surface=True)
        _save_render(args.output / "render.png", result)
    export_field(args.output, field, metadata, camera=render_cam, side=options["render_side"],
                 surface={"points_enu_m": surface["points"], "valid": surface["valid"],
                          "correction_crop": surface["correction"]})


if __name__ == "__main__":
    main()
