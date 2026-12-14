"""Prepare repeatable Sat2World matching crops and their independent supervision."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from dataset.io import read_height_tif, read_image_tif, read_rpc_file, scan_dataset_root
from geometry.phase1_geometry import GRID, PATCH, SIZE, patch_centers, project, raymaps, unproject
from loss.phase1_labels import VISIBLE, directed_labels


class UnusableCrop(ValueError):
    """A candidate lacks sufficient geometry or labels for the requested protocol."""


def discover_root(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    if any(root.glob("scene_*/view_*")):
        return root
    options = sorted({p.parent.parent for p in root.glob("*/scene_*/view_*")}
                     | {p.parent.parent for p in root.glob("*/*/scene_*/view_*")})
    if len(options) == 1:
        return options[0]
    if options:
        raise ValueError(f"Specify the train/validation roots explicitly: {options}")
    raise FileNotFoundError(f"No unpacked scene_*/view_* dataset at {root}")


def directed_edges(view_count: int) -> list[tuple[int, int]]:
    return [(src, tgt) for src in range(view_count) for tgt in range(view_count) if src != tgt]


def crop_transform(window) -> torch.Tensor:
    top, left = window[:2]
    return torch.tensor(((1, 0, -top), (0, 1, -left), (0, 0, 1)), dtype=torch.float64)


MAX_AFFINE_SHIFT_PX = 10.0


def pixel_perturbation(rng: np.random.Generator, maximum: float) -> tuple[torch.Tensor, float]:
    identity = torch.eye(3, dtype=torch.float64)
    if maximum == 0.0:
        return identity, 0.0
    if not 0 < maximum <= MAX_AFFINE_SHIFT_PX:
        raise ValueError(f"maximum affine displacement must be in [0,{MAX_AFFINE_SHIFT_PX:g}] pixels")
    center = (SIZE - 1) / 2
    linear = torch.from_numpy(rng.uniform(-0.004, 0.004, size=(2, 2)))
    delta = torch.zeros_like(identity)
    delta[:2, :2] = linear
    delta[:2, 2] = torch.from_numpy(rng.normal(size=2)) - linear.sum(dim=1) * center
    control = delta.new_tensor(((0, 0, 1), (0, SIZE - 1, 1), (SIZE - 1, 0, 1),
                                (SIZE - 1, SIZE - 1, 1), (center, center, 1)))
    measured = (control @ delta[:2].T).norm(dim=1).max()
    affine = identity + (maximum / measured) * delta
    if torch.linalg.det(affine[:2, :2]) <= 0:
        raise ValueError("generated perturbation is not invertible with positive orientation")
    return affine, float((control @ (affine - identity)[:2].T).norm(dim=1).max())


# Keep the small CPU coefficient tables across epochs on a full JAX split.
@lru_cache(maxsize=8192)
def cached_rpc(path):
    return read_rpc_file(path)


def _height_center(rpcs) -> float:
    offsets = [float(rpc.HEIGHT_OFF) for rpc in rpcs]
    if math.isfinite(offsets[0]):
        return offsets[0]
    valid = [h for h in offsets[1:] if math.isfinite(h)]
    if not valid:
        raise UnusableCrop("RPC height offsets are all invalid")
    return float(np.median(valid))


def _make_windows(views, rpcs, rng, height_center: float, min_overlap: float, center_first: bool):
    identity = torch.eye(3, dtype=torch.float64)
    if any(min(view.full_hw) < SIZE for view in views):
        raise UnusableCrop("a source image is smaller than 512")
    ref_h, ref_w = views[0].full_hw
    # The first proposal uses the image center. Later attempts cover other parts of the reference.
    for attempt in range(10):
        if attempt == 0 and center_first:
            center = identity.new_tensor(((ref_h - 1) / 2, (ref_w - 1) / 2))
        else:
            row = rng.uniform((SIZE - 1) / 2, ref_h - (SIZE + 1) / 2)
            col = rng.uniform((SIZE - 1) / 2, ref_w - (SIZE + 1) / 2)
            center = identity.new_tensor((row, col))
        anchor, good, _ = unproject(rpcs[0], center[None], identity.new_tensor(height_center), identity)
        if not bool(good[0]):
            continue
        windows = []
        for view, rpc in zip(views, rpcs):
            xy, valid = project(rpc, anchor, identity)
            if not bool(valid[0]):
                break
            hw = view.full_hw
            start = (xy[0] - (SIZE - 1) / 2).round().long().tolist()
            windows.append((min(max(start[0], 0), hw[0] - SIZE), min(max(start[1], 0), hw[1] - SIZE), SIZE, SIZE))
        if len(windows) != len(views):
            continue
        transforms = [crop_transform(win) for win in windows]
        grid = patch_centers()[::11]
        geo, valid, _ = unproject(rpcs[0], grid, identity.new_tensor(height_center), transforms[0])
        overlap = valid.clone()
        for rpc, transform in zip(rpcs[1:], transforms[1:]):
            pixels, ok = project(rpc, geo, transform)
            overlap &= ok & ((pixels >= 0) & (pixels <= SIZE - 1)).all(-1)
        if float(overlap.float().mean()) >= min_overlap:
            return windows, transforms
    raise UnusableCrop("could not find a 512-pixel window with the requested common coverage")


def _load_crop(views, windows):
    images, image_masks, heights, height_masks = [], [], [], []
    for view, window in zip(views, windows):
        image, valid_image = read_image_tif(view.image_path, window=window, return_valid_mask=True)
        height, mask = read_height_tif(view.height_path, window=window)
        if image.shape != (3, SIZE, SIZE) or height.shape != (1, SIZE, SIZE):
            raise UnusableCrop(f"RGB/height dimensions disagree at {view.image_path}")
        if image.min() < 0 or image.max() > 1:
            raise UnusableCrop(f"declared RGB scaling exceeds [0,1] at {view.image_path}")
        images.append(image)
        image_masks.append(valid_image)
        heights.append(height[0])
        height_masks.append(mask[0].bool())
    images, image_masks = torch.stack(images), torch.stack(image_masks)
    patch_masks = avg_pool2d(image_masks[:, None].float(), PATCH, PATCH).view(len(views), GRID**2) >= 0.75
    return images, image_masks, heights, height_masks, patch_masks


def _base_crop(scene, crop_index, config, rng):
    view_count = int(config["views"])
    if len(scene.views) < view_count:
        raise UnusableCrop("scene has insufficient views")
    reference = scene.views[0]
    for attempt, order in enumerate(rng.permutation(len(scene.views) - 1)):
        cyclic = ((int(order) + k) % (len(scene.views) - 1) + 1 for k in range(view_count - 1))
        views = [reference, *(scene.views[k] for k in cyclic)]
        rpcs = [cached_rpc(view.rpc_path) for view in views]
        try:
            height_center = _height_center(rpcs)
            windows, transforms = _make_windows(views, rpcs, rng, height_center, config["min_overlap"], crop_index == 0)
            images, image_masks, heights, height_masks, patch_masks = _load_crop(views, windows)
        except UnusableCrop:
            continue
        edges = directed_edges(view_count)
        labels = [
            directed_labels(
                rpcs, transforms, heights, height_masks, image_masks, patch_masks, patch_centers(), src, tgt,
                height_tolerance=config["height_tolerance_m"],
                surface_relief=config["surface_relief_m"], boundary_margin=config["boundary_margin_px"],
                elevation_offset=config["elevation_offset_m"],
            )
            for src, tgt in edges
        ]
        if any(int((label["status"] == VISIBLE).sum()) < int(config["min_visible"]) for label in labels):
            continue
        metadata = {
            "scene": scene.scene_id, "crop_index": crop_index, "view_ids": [view.view_id for view in views],
            "windows": windows, "image_paths": [view.image_path for view in views],
            "rpc_paths": [view.rpc_path for view in views], "height_paths": [view.height_path for view in views],
            "full_hw": [view.full_hw for view in views], "height_center_m": height_center,
            "view_selection_attempts": attempt + 1,
        }
        return images, image_masks, patch_masks, labels, metadata, edges, rpcs, transforms
    raise UnusableCrop("no view combination passed coverage and positive-label checks")


def _materialize(base, maximum: float, config, rng, variant: str) -> dict[str, Any]:
    images, image_masks, patch_masks, labels, meta, edges, rpcs, transforms = base
    perturbed_transforms, forward_affines, pixel_shifts, overlap_fractions = [], [], [], []
    for view_index, transform in enumerate(transforms):
        affine, actual = pixel_perturbation(rng, maximum if view_index else 0.0)
        perturbed_transforms.append(affine @ transform)
        forward_affines.append(affine.tolist())
        pixel_shifts.append(actual)
    height_center = meta["height_center_m"]
    offsets = torch.tensor(config["ray_offsets_m"], dtype=torch.float64)
    scale = float(config["enu_scale_m"])
    ray_features, geodetic, ray_valid, origin, error = raymaps(
        rpcs, perturbed_transforms, height_center, offsets, scale
    )
    for src, tgt in edges:
        coarse_world = geodetic[src][:, 3]
        coarse_xy, coarse_valid = project(rpcs[tgt], coarse_world, perturbed_transforms[tgt])
        overlap = ray_valid[src][:, 3] & coarse_valid & ((coarse_xy >= 0) & (coarse_xy <= SIZE - 1)).all(-1)
        overlap_fractions.append(float(overlap.float().mean()))
    if min(overlap_fractions) < config["min_overlap"]:
        raise UnusableCrop("perturbed cameras have insufficient estimated overlap")
    lines = []
    for src, tgt in edges:
        pixels, valid = project(rpcs[tgt], geodetic[src].reshape(-1, 3), perturbed_transforms[tgt])
        valid = valid.view(-1, 7) & ray_valid[src]
        lines.append(torch.cat((torch.where(valid[..., None], pixels.view(-1, 7, 2), 0.0).float(),
                                valid[..., None].float()), dim=-1))
    height_standard = config["height_standardization"]
    condition = torch.tensor((
        (height_center - height_standard["mean_m"]) / height_standard["scale_m"],
        0.0, float(-offsets[0]) / scale, float(offsets[-1]) / scale,
        math.log(scale), 1.0, 1.0,
    ), dtype=torch.float32)
    pixels_relative_to_center = torch.cat([label["source_height_m"][label["status"] == VISIBLE]
                                          - height_center for label in labels])
    input_data = {
        "images": images, "image_masks": image_masks, "patch_masks": patch_masks,
        "raymap": ray_features, "condition": condition, "projected_rays": torch.stack(lines),
        "edges": edges,
    }
    metadata = {
        **meta, "variant": variant, "max_pixel_shift": max(pixel_shifts), "input_forward_affines": forward_affines,
        "scene_origin_lat_lon_h": origin.tolist(), "ray_heights_m": (height_center + offsets).tolist(),
        "actual_overlap_min": min(overlap_fractions),
        "ray_valid_fraction": float(torch.stack(ray_valid).float().mean()),
        "ray_max_roundtrip_px": float(error.max()) if error.numel() else None,
        "ray_label_height_coverage": float(((pixels_relative_to_center >= offsets[0])
                                            & (pixels_relative_to_center <= offsets[-1])).float().mean()),
        "labels_per_edge": [{name: int((label["status"] == value).sum())
                             for name, value in (("unknown", -1), ("unmatched", 0), ("visible", 1))}
                            for label in labels],
    }
    return {"inputs": input_data, "labels": labels, "metadata": metadata}


def _scene_bounds(scene):
    view = scene.views[0]
    rpc = cached_rpc(view.rpc_path)
    h, w = view.full_hw
    frame = torch.eye(3, dtype=torch.float64)
    limits = frame.new_tensor(((0, 0), (h - 1, 0), (0, w - 1), (h - 1, w - 1)))
    geo, ok, _ = unproject(rpc, limits, frame.new_tensor(_height_center([rpc])), frame)
    if not bool(ok.all()):
        raise UnusableCrop(f"unable to estimate scene {scene.scene_id} footprint")
    lower, upper = geo[:, :2].amin(0), geo[:, :2].amax(0)
    return lower, upper


def _overlaps(first, second, margin_deg=0.0005):
    return bool(((first[0] <= second[1] + margin_deg) & (second[0] <= first[1] + margin_deg)).all())


def split_scenes(train_path, val_path, config, *, index_scenes=scan_dataset_root):
    train_root = discover_root(train_path)
    val_root = discover_root(val_path) if val_path else train_root
    train_scenes = index_scenes(train_root)
    val_scenes = index_scenes(val_root) if val_root != train_root else train_scenes
    val_scene_ids = config.get("val_scene_ids") or [val_scenes[-1].scene_id]
    if val_root == train_root:
        val_scenes = [scene for scene in val_scenes if scene.scene_id in val_scene_ids]
    if not val_scenes:
        raise ValueError(f"no validation scene at {val_root} for {val_scene_ids}")
    val_bounds = [_scene_bounds(scene) for scene in val_scenes]
    geographic_train_scenes = []
    for scene in train_scenes:
        bounds = _scene_bounds(scene)
        if not any(_overlaps(bounds, val) for val in val_bounds):
            geographic_train_scenes.append(scene)
    if not geographic_train_scenes and not config.get("allow_shared_aoi", False):
        raise ValueError("no geographic training AOI remains after reserving validation footprints")
    independent_aoi = bool(geographic_train_scenes)
    train_scenes = geographic_train_scenes or train_scenes

    return train_root, val_root, train_scenes, val_scenes, independent_aoi


def prepare_samples(train_path, val_path, config, seed):
    train_root, val_root, train_scenes, val_scenes, independent_aoi = split_scenes(train_path, val_path, config)

    def collect(scenes, count, group, group_seed):
        samples = []
        skipped = []
        accepted = 0
        for attempt in range(max(12, count * 4)):
            if accepted >= count:
                break
            scene = scenes[attempt % len(scenes)]
            # Validation and training use separate seed domains and view/window draws.
            rng = np.random.default_rng(np.random.SeedSequence([group_seed, scene.scene_id, attempt]))
            try:
                base = _base_crop(scene, attempt, config, rng)
                if group == "val":
                    levels = (0.0, float(rng.uniform(0.5, 5.0)))
                else:
                    zero_fraction = config["zero_fraction"]
                    use_zero = math.ceil((accepted + 1) * zero_fraction) > math.ceil(accepted * zero_fraction)
                    levels = (0.0,) if use_zero else (float(rng.uniform(0.05, 5.0)),)
                variants = [_materialize(base, shift, config, rng, "zero" if shift == 0 else "small")
                            for shift in levels]
            except UnusableCrop as exc:
                skipped.append({"scene": scene.scene_id, "crop": attempt, "reason": str(exc)})
                continue
            existing = {tuple(map(tuple, item["metadata"]["windows"])) + tuple(item["metadata"]["view_ids"])
                        for item in samples if item["metadata"]["scene"] == scene.scene_id}
            key = tuple(map(tuple, base[4]["windows"])) + tuple(base[4]["view_ids"])
            if key in existing:
                continue
            samples.extend(variants)
            accepted += 1
        if accepted < count:
            raise ValueError(f"{group}: requested {count} usable distinct crops, found {accepted}; failures {skipped[-4:]}")
        return samples, skipped

    train, train_skips = collect(train_scenes, config["train_crops"], "train", seed)
    val, val_skips = collect(val_scenes, config["val_crops"], "val", seed + 1_000_003)
    manifest = {
        "train_root": str(train_root), "val_root": str(val_root), "seed": seed,
        "independent_reference_footprints": independent_aoi,
        "train": [sample["metadata"] for sample in train], "val": [sample["metadata"] for sample in val],
        "train_skips": train_skips, "val_skips": val_skips,
    }
    return train, val, manifest
