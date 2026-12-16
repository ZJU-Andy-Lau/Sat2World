"""Stage-one and stage-two examples with scene-local ENU cameras."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from dataset.io import read_height_tif
from dataset.phase1_dataset import (
    UnusableCrop, _height_center, _load_crop, cached_rpc, crop_transform, directed_edges,
    pixel_perturbation, split_scenes,
)
from geometry.enu_rpc import CropCamera, ENUFrame, RPCFitError, dense_pixel_grid, fit_enu_rpc, load_or_fit
from geometry.phase1_geometry import GRID, SIZE, patch_centers, unproject
from loss.phase1_labels import VISIBLE, _surface_at, directed_labels


def _scene_frame(scene, config):
    ref = scene.views[0]
    origin = config.get("aoi_origins", {}).get(Path(ref.image_path).parents[1].as_posix())
    if origin is not None:
        return ENUFrame.at(origin)
    rpc = cached_rpc(ref.rpc_path)
    identity = torch.eye(3, dtype=torch.float64)
    pixel = identity.new_tensor([[(size-1)/2 for size in ref.full_hw]])
    geodetic, valid, _ = unproject(rpc, pixel, identity.new_tensor(_height_center([rpc])), identity)
    if not bool(valid[0]):
        raise UnusableCrop(f"could not establish ENU frame on reference {ref.rpc_path}")
    return ENUFrame.at(geodetic[0])


def _windows(views, fitted, rng, attempt):
    ref = views[0]
    h, w = ref.full_hw
    if any(min(view.full_hw) < SIZE for view in views):
        raise UnusableCrop("an image is smaller than the 512 crop")
    if attempt == 0:
        anchor = torch.tensor([[(h-1)/2, (w-1)/2]], dtype=torch.float64)
    else:
        anchor = torch.tensor([[rng.uniform((SIZE-1)/2, h-(SIZE+1)/2),
                                rng.uniform((SIZE-1)/2, w-(SIZE+1)/2)]], dtype=torch.float64)
    xyz, valid, _ = fitted[0].unproject_at_up(anchor, anchor.new_zeros(1))
    if not bool(valid[0]):
        raise UnusableCrop("reference crop anchor is out of the ENU RPC support")
    windows = []
    for view, rpc in zip(views, fitted):
        pixel, ok = rpc.project(xyz)
        # Far views can have no mutual coverage. The projected location is clamped to
        # the image; the overlap graph and matching labels then handle the empty edges.
        if not bool(pixel.isfinite().all()):
            raise UnusableCrop("view anchor projection is not finite")
        if not bool(ok[0]):
            pixel = pixel.clamp(min=-1e6, max=1e6)
        starts = (pixel[0] - (SIZE-1)/2).round().long().tolist()
        pos = [min(max(offset, 0), side-SIZE) for offset, side in zip(starts, view.full_hw)]
        windows.append((*pos, SIZE, SIZE))
    return windows


def _connected(count, edges, overlap, minimum):
    linked = {0}
    for _ in range(count-1):
        linked |= {node for (left, right), share in zip(edges, overlap) if share >= minimum
                   for node in (left, right) if left in linked or right in linked}
    return len(linked) == count


def _base(scene, frame, views, fits, reports, rng, attempt, config):
    windows = _windows(views, fits, rng, attempt)
    transforms = [crop_transform(window) for window in windows]
    base_cameras = [CropCamera(rpc, transform) for rpc, transform in zip(fits, transforms)]
    return _crop_sample(scene, frame, views, windows, base_cameras, reports, attempt, config)


def _crop_sample(scene, frame, views, windows, base_cameras, reports, attempt, config):
    transforms = [crop_transform(window) for window in windows]
    images, image_masks, heights, height_masks, patch_masks = _load_crop(views, windows)
    raw = [cached_rpc(view.rpc_path) for view in views]
    edges = directed_edges(len(views))
    labels, dense, visible_fractions = _crop_supervision(
        raw, frame, transforms, base_cameras, heights, height_masks, image_masks, patch_masks, edges, config,
    )
    metadata = {
        "scene": scene.scene_id, "crop_index": attempt, "view_ids": [view.view_id for view in views],
        "windows": windows, "image_paths": [view.image_path for view in views],
        "height_paths": [view.height_path for view in views], "rpc_paths": [view.rpc_path for view in views],
        "full_hw": [view.full_hw for view in views], "enu_origin": frame.origin.tolist(),
        "enu_center_ecef": frame.center_ecef.tolist(), "enu_rotation": frame.rotation.tolist(),
        "height_datum": config["height_datum"], "edges": edges, "edge_visible_fractions": visible_fractions,
        "fit": reports,
    }
    inputs = {"images": images, "image_masks": image_masks, "patch_masks": patch_masks, "edges": edges}
    geometry = {"cameras": base_cameras, "crop_transforms": transforms, "dense": dense}
    return {"inputs": inputs, "labels": labels, "metadata": metadata, "geometry": geometry}


def _crop_supervision(raw, frame, transforms, cameras, heights, height_masks, image_masks, patch_masks,
                      edges, config):
    centers = patch_centers()
    labels = [
        directed_labels(raw, transforms, heights, height_masks, image_masks, patch_masks, centers, src, tgt,
                        height_tolerance=config["height_tolerance_m"], surface_relief=config["surface_relief_m"],
                        boundary_margin=config["boundary_margin_px"], elevation_offset=config["elevation_offset_m"],
                        enu_frame=frame, enu_cameras=cameras)
        for src, tgt in edges
    ]
    visible_fractions = [float((label["status"] == VISIBLE).float().mean()) for label in labels]
    if not _connected(len(cameras), edges, visible_fractions, config["min_overlap"]):
        raise UnusableCrop("the graph of sufficiently overlapping views is disconnected")
    dense = _dense_truth(raw, frame, transforms, heights, height_masks, image_masks, config)
    return labels, dense, visible_fractions


def _dense_truth(raw, frame, transforms, heights, height_masks, image_masks, config):
    if not config.get("dense_grid"):
        return None
    side = int(config["dense_grid"])
    up_lo, up_hi = config["fit"]["up_range_m"]
    continuous = config.get("continuous_dense_grid", False)
    pixels = dense_pixel_grid(side, continuous=continuous)
    dense = []
    valid = []
    for index, rpc in enumerate(raw):
        support = height_masks[index] & image_masks[index]
        if continuous:
            height, surface_valid = _surface_at(heights[index], support, pixels, config["surface_relief_m"])
        else:
            row, col = pixels.long().unbind(-1)
            height, surface_valid = heights[index][row, col].double(), support[row, col]
        height = torch.where(surface_valid, height + config["elevation_offset_m"], 0.0)
        world, ok, _ = unproject(rpc, pixels, height, transforms[index], tolerance=.005)
        xyz = frame.from_geodetic(world)
        ok = ok & surface_valid
        ok = ok & (xyz[:, 2] >= up_lo) & (xyz[:, 2] <= up_hi)
        dense.append(torch.where(ok[:, None], xyz, 0.0).view(side, side, 3).float())
        valid.append(ok.view(side, side))
    if continuous and not all(mask.any() for mask in valid):
        raise UnusableCrop("a view has no valid ENU dense supervision")
    return {"enu_m": torch.stack(dense), "valid": torch.stack(valid)}


def enu_ray_grid(cameras, levels, side):
    """Invert the observed RPC at the centers of this crop lattice."""
    centers = patch_centers() if side == GRID else dense_pixel_grid(side, continuous=True)
    pix = centers[:, None, :].expand(-1, len(levels), -1).reshape(-1, 2)
    heights = levels.expand(len(centers), -1).reshape(-1)
    rays, validity, ray_errors = [], [], []
    for camera in cameras:
        chunks = [camera.unproject_at_up(pixels, up)
                  for pixels, up in zip(pix.split(8192), heights.split(8192), strict=True)]
        xyz, ok, err = (torch.cat(parts) for parts in zip(*chunks, strict=True))
        rays.append(torch.where(ok[:, None], xyz / 200., 0.).view(side, side, len(levels), 3).float())
        validity.append(ok.view(side, side, len(levels)))
        ray_errors.append(float(err[ok].max()) if ok.any() else float("inf"))
    return torch.stack(rays), torch.stack(validity), max(ray_errors)


def _variant(base, view_shifts, rng, config, *, record_view_shifts=False, draws=None):
    if draws is None:
        draws = [pixel_perturbation(rng, shift) for shift in view_shifts]
    affines, shifts = zip(*draws, strict=True)
    matrices = torch.stack(affines)
    correction = torch.linalg.inv(matrices)
    base_cameras = base["geometry"]["cameras"]
    meta = base["metadata"]
    inputs = base["inputs"]
    geometry = {**base["geometry"], "target_affines": correction}
    if config.get("affine_augmentation") == "rpc_refit":
        frame = ENUFrame.at(torch.as_tensor(meta["enu_origin"], dtype=torch.float64))
        cameras, fits = [], []
        for camera, path, window, affine, shift, clean_fit in zip(
                base_cameras, meta["rpc_paths"], meta["windows"], matrices, shifts, meta["fit"], strict=True):
            if shift == 0.:
                cameras.append(camera)
                fits.append(clean_fit)
                continue
            try:
                rpc, report = fit_enu_rpc(cached_rpc(path), frame, window[2:], config["fit"],
                                          pixel_origin=window[:2], pixel_affine=affine)
            except RPCFitError as error:
                raise UnusableCrop(f"perturbed ENU RPC fit failed: {error}") from error
            cameras.append(CropCamera(rpc, torch.eye(3, dtype=affine.dtype)))
            fits.append(report)
        meta = {**meta, "fit": fits, "affine_augmentation": "rpc_refit"}
    else:
        cameras = [CropCamera(camera.rpc, affine @ camera.full_to_crop)
                   for camera, affine in zip(base_cameras, matrices, strict=True)]
    levels = torch.tensor(config["ray_up_m"], dtype=torch.float64)
    rays, valid, ray_error = enu_ray_grid(cameras, levels, GRID)
    if float(valid.float().mean()) < config["min_ray_valid"] or not all(item.any() for item in valid):
        raise UnusableCrop("insufficient valid ENU ray samples")
    inputs = {**inputs, "raymap": rays, "ray_valid": valid}
    if config.get("fine_ray_grid"):
        fine_rays, fine_valid, fine_error = enu_ray_grid(cameras, levels, config["fine_ray_grid"])
        if float(fine_valid.float().mean()) < config["min_ray_valid"] or not all(item.any() for item in fine_valid):
            raise UnusableCrop("insufficient valid fine ENU ray samples")
        inputs.update(fine_raymap=fine_rays, fine_ray_valid=fine_valid)
        meta = {**meta, "fine_ray_valid_fraction": float(fine_valid.float().mean()),
                "fine_ray_max_roundtrip_px": fine_error}
    variant = "zero" if not max(shifts) else "strong" if max(shifts) > 5. else "small"
    metadata = {**meta, "variant": variant, "max_pixel_shift": max(shifts),
                "input_forward_affines": matrices.tolist(),
                "ray_up_m": levels.tolist(), "ray_valid_fraction": float(valid.float().mean()),
                "ray_max_roundtrip_px": ray_error}
    if record_view_shifts:
        metadata["view_pixel_shifts_px"] = list(shifts)
    return {**base, "inputs": inputs, "metadata": metadata, "geometry": {**geometry, "cameras": cameras}}


def augment_enu_training_sample(base, ray_config, bounds, seed, cursor, *, clean_reference=False, observation=0):
    """Draw an affine for each eligible view using the checkpointed micro-batch cursor."""
    entropy = [seed, 0xAFF1, cursor]
    if observation:
        entropy.append(observation)
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    views = len(base["geometry"]["cameras"])
    for _ in range(16):
        if ray_config.get("affine_sampling") == "full-frame":
            from geometry.full_frame_affine import draw_full_affine, extent, restrict

            draws, records = [], []
            for index, (hw, window) in enumerate(zip(base["metadata"]["full_hw"], base["metadata"]["windows"], strict=True)):
                if index == 0 and clean_reference:
                    kind, global_matrix = "reference", torch.eye(3, dtype=torch.double)
                else:
                    kind, global_matrix = draw_full_affine(rng, hw, limit=ray_config.get("affine_output_limit", 11.))
                local = restrict(global_matrix, window)
                draws.append((local, extent(local, window[2:])))
                records.append({"kind": kind, "forward": global_matrix.tolist()})
            try:
                result = _variant(base, None, rng, ray_config, record_view_shifts=True, draws=draws)
                result["metadata"]["full_frame_perturbations"] = records
                return result
            except UnusableCrop as error:
                last_error = error
                continue
        shifts = rng.uniform(*bounds, size=views-int(clean_reference))
        if clean_reference:
            shifts = [0., *shifts]
        try:
            return _variant(base, shifts, rng, ray_config, record_view_shifts=True)
        except UnusableCrop as error:
            last_error = error
    metadata = base["metadata"]
    raise UnusableCrop(f"scene {metadata['scene']} crop {metadata['crop_index']}: "
                       f"no usable affine draw in {bounds} at micro-batch {cursor+1}") from last_error


def prepare_enu_samples(train_path, val_path, config, seed, cache_dir):
    train_root, val_root, train_scenes, val_scenes, independent = split_scenes(train_path, val_path, config)
    frames, fitted, failures = {}, {}, {}
    views_per_sample = int(config["views"])

    def collect(scenes, count, group, base_seed):
        samples, skips, accepted = [], [], 0
        for attempt in range(max(16, count*5)):
            if accepted == count:
                break
            scene = scenes[attempt % len(scenes)]
            frame_id = scene.views[0].rpc_path
            rng = np.random.default_rng(np.random.SeedSequence([base_seed, scene.scene_id, attempt]))
            try:
                if frame_id not in frames:
                    frames[frame_id] = _scene_frame(scene, config)
                frame = frames[frame_id]
                chosen = [scene.views[0]]
                chosen.extend(scene.views[int(index)+1] for index in rng.permutation(len(scene.views)-1))
                fitted_views, fits, reports = [], [], []
                for view in chosen:
                    path = view.rpc_path
                    key = (frame_id, path)
                    if key not in fitted and key not in failures:
                        try:
                            fitted[key] = load_or_fit(cached_rpc(path), path, frame, view.full_hw, config["fit"], cache_dir)
                        except RPCFitError as error:
                            failures[key] = str(error)
                    if key in failures:
                        if view is chosen[0]:
                            raise UnusableCrop(f"reference RPC fit failed: {failures[key]}")
                        continue
                    rpc, report = fitted[key]
                    fitted_views.append(view)
                    fits.append(rpc)
                    reports.append(report)
                    if len(fitted_views) == views_per_sample:
                        break
                if len(fitted_views) < views_per_sample:
                    raise UnusableCrop("not enough fitted cameras")
                base = _base(scene, frame, fitted_views, fits, reports, rng, attempt, config)
                bounds = config.get("online_train_affine_px")
                clean_reference = config.get("clean_reference", False)
                if group == "train" and bounds is not None:
                    # Check crop eligibility once. Training redraws from the base RPCs.
                    augment_enu_training_sample(base, config, bounds, base_seed, attempt, clean_reference=clean_reference)
                    base["metadata"]["variant"] = "online"
                    examples = [base]
                elif group == "val" and (clean_reference or config.get("reference_relative_affine")):
                    examples = [
                        _variant(base, [0.]*views_per_sample, rng, config),
                        augment_enu_training_sample(base, config, bounds or (.5, 5.), base_seed, attempt,
                                                    clean_reference=clean_reference),
                    ]
                else:
                    if group == "val":
                        shifts = (0.0, float(rng.uniform(.5, 5)))
                    else:
                        fraction = config["zero_fraction"]
                        zero = math.ceil((accepted+1)*fraction) > math.ceil(accepted*fraction)
                        shifts = (0.0,) if zero else (float(rng.uniform(.05, 5)),)
                    examples = [_variant(base, [0., *([shift]*(views_per_sample-1))], rng, config)
                                for shift in shifts]
            except UnusableCrop as error:
                skips.append({"scene": scene.scene_id, "attempt": attempt, "reason": str(error)})
                continue
            samples.extend(examples)
            accepted += 1
        if accepted < count:
            raise ValueError(f"{group}: only {accepted}/{count} valid ENU crops; last failures: {skips[-4:]}")
        return samples, skips

    train, train_skips = collect(train_scenes, config["train_crops"], "train", seed)
    val, val_skips = collect(val_scenes, config["val_crops"], "val", seed+1_000_003)
    source_paths = {name for sample in train+val for key in ("image_paths", "height_paths")
                    for name in sample["metadata"][key]}
    fingerprints = {name: _file_digest(name) for name in sorted(source_paths)}
    manifest = {"train_root": str(train_root), "val_root": str(val_root), "seed": seed,
                "independent_reference_footprints": independent, "source_sha256": fingerprints,
                "train": [s["metadata"] for s in train], "val": [s["metadata"] for s in val],
                "train_skips": train_skips, "val_skips": val_skips,
                "fit_failures": [{"reference": key[0], "view": key[1], "reason": message}
                                 for key, message in failures.items()]}
    if config.get("online_train_affine_px") is not None:
        manifest["online_training_affine"] = {"per_view_max_shift_px": config["online_train_affine_px"],
                                               "reference_perturbed": not config.get("clean_reference", False),
                                               "draw_per_micro_batch": True}
    if config.get("reference_relative_affine"):
        manifest["affine_supervision"] = "reference_relative"
    elif config.get("clean_reference"):
        manifest["affine_supervision"] = "absolute_clean_reference"
    return train, val, manifest


def _file_digest(name):
    digest = hashlib.sha256()
    with Path(name).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
