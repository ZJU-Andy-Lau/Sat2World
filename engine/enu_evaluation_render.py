"""Held-out satellite metrics and source/synthetic renders for ENU testing."""

from pathlib import Path

import torch
from torch.nn import functional as F

from dataset.enu_stage4_dataset import render_coverage
from dataset.io import read_height_tif, read_image_tif
from engine.enu_ddp import amp_context
from engine.enu_evaluation import elevation_image, rgb_image, save_grid
from loss.enu_stage4_objective import photo_objective, target_height_metrics
from render.enu_gaussian_io import export_field
from render.enu_gaussians import UnusableRender, fit_render_camera, low_angle_camera, render_gaussians


def _render(field, camera, side, packed):
    image = render_gaussians(field, camera, side, packed=packed, with_surface=True)
    if not bool(image["rgb"].isfinite().all() & image["alpha"].isfinite().all()):
        raise UnusableRender("nonfinite rendering")
    return image


def _gradient_error(rendered, target, mask):
    total, count = 0., 0
    for dim in (0, 1):
        second = mask.narrow(dim, 1, mask.size(dim) - 1)
        adjacent = second & mask.narrow(dim, 0, second.size(dim))
        error = rendered.diff(dim=dim + 1) - target.diff(dim=dim + 1)
        total += float(error[:, adjacent].abs().sum())
        count += int(adjacent.sum()) * error.shape[0]
    return total / count if count else None


def _region_metrics(rendered, target, support, height_data):
    """Describe edge/detail and elevated relief on masks defined by the target alone."""
    luma = target.mean(0)
    texture = F.pad(luma.diff(dim=0).abs(), (0, 0, 0, 1)) + F.pad(luma.diff(dim=1).abs(), (0, 1))
    interior = (support & F.pad(support[1:], (0, 0, 0, 1)) & F.pad(support[:, 1:], (0, 1)))
    detail = torch.zeros_like(support)
    if bool(interior.any()):
        detail = interior & (texture >= texture[interior].quantile(.8)) & (texture > 0.)
    height, valid = (item.to(support.device) for item in height_data)
    height, valid = height[0].float(), valid[0].bool()
    relief = torch.zeros_like(valid)
    if bool(valid.any()):
        upper = F.max_pool2d(torch.where(valid, height, -torch.inf)[None, None], 5, 1, 2)[0, 0]
        lower = -F.max_pool2d(torch.where(valid, -height, -torch.inf)[None, None], 5, 1, 2)[0, 0]
        relief = valid & (height > height[valid].quantile(.2) + 8.) & (upper - lower >= 3.)
    relief = support & (F.adaptive_avg_pool2d(relief[None, None].float(), support.shape)[0, 0] >= .5)
    output = {}
    for name, mask in (("textured", detail), ("high_relief", relief)):
        count = int(mask.sum())
        output[f"{name}_count"] = count
        if count:
            diff = (rendered - target)[:, mask]
            output[f"{name}_rgb_mae"] = float(diff.abs().mean())
            output[f"{name}_psnr"] = float(-10 * diff.square().mean().clamp_min(1e-8).log10())
    return output


def _satellite_panels(path, image, target, mask):
    error = (image["rgb"] - target).abs().mean(0)
    valid = image["surface_valid"] & image["up"].isfinite()
    lo, hi = image["up"][valid].quantile(image["up"].new_tensor([.02, .98])).tolist() if valid.any() else (0., 1.)
    save_grid(path, [
        ("Target RGB", rgb_image(target)), ("Render RGB", rgb_image(image["rgb"])),
        ("RGB MAE x3", rgb_image(torch.where(mask, error * 3., 0.))),
        ("Alpha", rgb_image(image["alpha"])), ("Metric support", rgb_image(mask)),
        (f"Rendered Up [{lo:.1f}, {hi:.1f}] m", elevation_image(image["up"], valid, lo, hi, mask.shape[0])),
    ])


def evaluate_field(model, inputs, surface, sample, cfg, options, visual_dir, low_views, save_gaussians, device, precision):
    """Render a single source field into all reserved targets and preview cameras."""
    side, packed = options["render_side"], options["packed"]
    up_range = cfg["data"]["fit"]["up_range_m"]
    source_ids = sample["metadata"]["view_ids"]
    rows, previews = [], []
    directory = Path(visual_dir) if visual_dir else None

    def camera_for(camera, correction):
        return fit_render_camera(camera, correction, up_range, options["projection"],
                                 p95_px=options["fit_p95_px"], max_px=options["fit_max_px"])

    try:
        with amp_context(device, precision):
            gaussians = model.gaussian_surface(inputs, surface, options)
            field, scale_ref = model.predict_field(inputs, gaussians, list(range(len(source_ids))), options)
        if not all(bool(t.isfinite().all()) for t in field.values()):
            raise UnusableRender("nonfinite Gaussian attributes")
    except UnusableRender as error:
        return {"failure": str(error), "targets": [], "previews": []}

    for target in sample["targets"]:
        row = {"view_id": target["view_id"], "window": target["window"], "status": "failed"}
        try:
            observed = target["camera"]
            camera = camera_for(observed, torch.eye(3, dtype=torch.float64))
            color, mask = read_image_tif(target["image_path"], window=target["window"], return_valid_mask=True)
            coverage = render_coverage(observed.to(device), [c.to(device) for c in sample["clean_cameras"]],
                                       side, up_range, None)["coverage"]
            image = _render(field, camera, side, packed)
            raw, metrics, resized, support = photo_objective(image, color, mask, coverage, field["scales"],
                                                           scale_ref, options)
            metrics.update(render_loss=float(raw), pixel_count=int(support.sum()),
                           rgb_rmse=float((image["rgb"] - resized)[:, support].square().mean().sqrt()),
                           rgb_gradient_mae=_gradient_error(image["rgb"], resized, support))
            height_data = read_height_tif(target["height_path"], window=target["window"])
            metrics.update(target_height_metrics(image, target, sample, support, cfg["data"], height_data=height_data))
            metrics.update(_region_metrics(image["rgb"], resized, support, height_data))
            row.update(metrics=metrics, camera_fit=camera.fit, status="ok")
            if directory:
                name = f"satellite_heldout_{target['view_id']}.png"
                _satellite_panels(directory / name, image, resized, support)
                row["preview"] = name
        except UnusableRender as error:
            row["reason"] = str(error)
        rows.append(row)

    if directory:
        images = inputs["images"][0]
        for index, view in enumerate(source_ids):
            row = {"kind": "source_satellite", "view_id": view, "status": "failed"}
            try:
                camera = camera_for(surface["cameras"][index], surface["correction"][index])
                image = _render(field, camera, side, packed)
                target = F.interpolate(images[index:index + 1].float(), size=(side, side), mode="area")[0]
                name = f"satellite_source_{view}.jpg"
                save_grid(directory / name, [("Source RGB (input)", rgb_image(target)),
                                             ("Render from source camera", rgb_image(image["rgb"])),
                                             ("Alpha", rgb_image(image["alpha"]))])
                row.update(status="ok", file=name)
            except UnusableRender as error:
                row["reason"] = str(error)
            previews.append(row)

        for elevation, azimuth in low_views:
            row = {"kind": "synthetic_low", "elevation_deg": elevation, "azimuth_deg": azimuth, "status": "failed"}
            try:
                camera = low_angle_camera(field["means"], elevation, azimuth_deg=azimuth)
                image = _render(field, camera, side, True)
                name = f"low_e{elevation:g}_a{azimuth:g}.jpg"
                save_grid(directory / name, [("Synthetic RGB (no ground truth)", rgb_image(image["rgb"])),
                                             ("Alpha", rgb_image(image["alpha"]))])
                row.update(status="ok", file=name, intrinsics_native=camera.K.tolist(), w2c=camera.w2c.tolist())
            except UnusableRender as error:
                row["reason"] = str(error)
            previews.append(row)

        if save_gaussians:
            export_field(directory / "field", field, {"enu_origin": sample["metadata"]["enu_origin"],
                                                      "source_view_ids": source_ids}, side=side)
    return {"gaussian_count": len(field["means"]), "targets": rows, "previews": previews}
