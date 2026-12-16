"""Masked RGB and geometry losses for ENU Gaussian rendering."""

import hashlib

import torch
from torch.nn import functional as F

from dataset.enu_stage4_dataset import render_coverage
from engine.enu_ddp import profile_phase
from loss.common import ssim_map
from loss.enu_stage3_objective import stage3_objective
from render.enu_gaussians import UnusableRender, fit_render_camera, render_gaussians


def render_target(sample, inputs, surface):
    target = sample["render_target"]
    index = target["index"]
    if index is None:
        identity = torch.eye(3, dtype=torch.float64)
        return (target["camera"], identity, target["rgb"], target["mask"],
                list(range(inputs["images"].shape[1])))
    return (surface["cameras"][index], surface["correction"][index],
            inputs["images"][0, index], inputs["image_masks"][0, index],
            [view for view in range(inputs["images"].shape[1]) if view != index])


def _target_support(mask, side):
    return F.adaptive_avg_pool2d(mask[None, None].float(), (side, side))[0, 0] >= 1.


def photo_objective(rendered, rgb, mask, coverage, scale, scale_ref, options):
    alpha = rendered["alpha"]
    side = alpha.shape[0]
    target = F.interpolate(rgb[None].to(alpha), size=(side, side), mode="area")[0]
    support = _target_support(mask.to(alpha.device), side)
    support &= coverage.to(device=alpha.device)
    if float(support.float().mean()) < options["min_support"]:
        raise UnusableRender("insufficient fixed image support")
    residual = (rendered["rgb"] - target)[:, support]
    l1 = residual.abs().mean()
    mse = residual.square().mean()
    ssim_valid = F.avg_pool2d(support[None, None].float(), 5, stride=1, padding=2)[0, 0] >= 1.
    similarity = ssim_map(rendered["rgb"][None], target[None], eps=1e-12)[0, 0]
    ssim = similarity[ssim_valid].mean() if bool(ssim_valid.any()) else l1.new_tensor(1.)
    l_cov = (options["alpha_floor"] - alpha[support]).relu().square().mean()
    l_scale = (scale.log() - scale_ref.log()).square().mean()
    loss = l1 + options["ssim_weight"] * (1 - ssim)
    loss = loss + options["coverage_weight"] * l_cov + options["scale_weight"] * l_scale
    metrics = {"rgb_mae": float(l1.detach()), "psnr": float(-10 * mse.detach().clamp_min(1e-8).log10()),
               "ssim": float(ssim.detach()), "alpha_coverage": float((alpha[support] > .5).float().mean()),
               "alpha_mean": float(alpha[support].detach().mean()), "image_support": float(support.float().mean()),
               "coverage_loss": float(l_cov.detach()), "scale_loss": float(l_scale.detach())}
    return loss, metrics, target, support


def single_source_objective(model, inputs, surface, sample, camera, options, *, baseline, preview):
    target = sample["render_target"]
    masks = target["source_coverage"]
    side = options["render_side"]
    supported = masks & _target_support(target["mask"].to(masks.device), side)
    eligible = (supported.float().mean(dim=(1, 2)) >= options["min_support"]).nonzero().flatten()
    if not len(eligible):
        raise UnusableRender("no source with sufficient fixed target support")
    cursor = sample["metadata"]["cursor"]
    source = int(eligible[cursor % len(eligible)])
    field, scale_ref = model.predict_field(
        inputs, surface, [source], options, similarity=sample["geometry"].get("enu_similarity"), learned=not baseline,
    )
    image = render_gaussians(field, camera, side, packed=options["packed"])
    with torch.autocast(inputs["images"].device.type, enabled=False):
        loss, scores, rgb, support = photo_objective(
            image, target["rgb"], target["mask"], masks[source], field["scales"], scale_ref,
            {**options, "scale_weight": 0.},
        )
    source_id = sample["metadata"]["view_ids"][source]
    target_id = sample["metadata"]["render_target_view_id"]
    scores = {f"cross_view_{key}": scores[key] for key in ("psnr", "ssim", "rgb_mae", "alpha_coverage", "image_support")}
    scores.update(cross_view_valid=1., cross_view_loss=float(loss.detach()), cross_view_pair=f"{source_id} → {target_id}",
                  cross_view_gaussians=len(field["alpha"]))
    artifact = None
    if preview:
        artifact = {"render": image, "target": rgb, "support": support,
                    "source": inputs["images"][0, source], "pair": scores["cross_view_pair"]}
    return loss, scores, artifact


def geometry_metrics(surface, sample, *, record_support=False, training_metrics=False):
    from geometry.enu_bundle import affine_displacements

    geometry = sample["geometry"]
    truth = geometry["dense"]["enu_m"].to(surface["points"])
    truth_valid = geometry["dense"]["valid"].to(surface["valid"])
    valid = truth_valid & surface["valid"]
    if training_metrics:
        truth_valid = truth_valid & truth.isfinite().all(-1)
        valid = truth_valid & surface["valid"]
    support = {}
    if record_support:
        support["geometry_mask_sha256"] = hashlib.sha256(valid.cpu().contiguous().numpy().tobytes()).hexdigest()
    delta = surface["points"][valid] - truth[valid]
    similarity = geometry.get("enu_similarity")
    if similarity is not None:
        delta = similarity.inverse_delta(delta)
    metrics = {"geometry_valid": float(valid.float().mean()) if len(delta) else 0., **support}
    if len(delta):
        metrics.update(xy_error_m=float(delta[:, :2].norm(dim=-1).mean()),
                       point_error_m=float(delta.norm(dim=-1).mean()),
                       height_error_m=float(delta[:, 2].abs().mean()))
    target = geometry["target_affines"].to(surface["correction"])
    corrections = surface["correction"]
    if training_metrics:
        # Keep the logging definitions of the full stage-three objective.
        height = surface["up"] - truth[..., 2]
        height_valid = truth_valid & surface["image_valid"] & height.isfinite()
        height = height[height_valid]
        if len(height):
            metrics["height_error_m"] = float(height.abs().mean() / (similarity.scale if similarity else 1.))
        target, corrections = target[1:], corrections[1:]
    elif not len(delta):
        return metrics
    if len(target):
        truth_shift = affine_displacements(target)
        error = (affine_displacements(corrections) - truth_shift).norm(dim=-1).mean()
        metrics["affine_error_px"] = float(error)
        if training_metrics:
            metrics["affine_identity_px"] = float(truth_shift.norm(dim=-1).mean())
    return metrics


@torch.no_grad()
def target_height_metrics(image, target, sample, support, data, *, height_data=None):
    from dataset.io import read_height_tif
    from dataset.phase1_dataset import cached_rpc, crop_transform
    from geometry.enu_rpc import ENUFrame, dense_pixel_grid
    from geometry.phase1_geometry import unproject

    side = support.shape[-1]
    height, valid = (read_height_tif(target["height_path"], window=target["window"])
                     if height_data is None else height_data)
    relief = F.adaptive_max_pool2d(height[None], (side, side)) + F.adaptive_max_pool2d(-height[None], (side, side))
    height = F.adaptive_avg_pool2d(height[None], (side, side))[0, 0].flatten().double()
    valid = F.adaptive_avg_pool2d(valid[None].float(), (side, side))[0, 0].flatten() >= 1.
    valid &= relief.flatten() <= data["surface_relief_m"]
    rpc = cached_rpc(target["rpc_path"])
    rc = dense_pixel_grid(side, continuous=True)
    height = torch.where(valid, height + data["elevation_offset_m"], float(rpc.HEIGHT_OFF))
    world, ok, _ = unproject(rpc, rc, height, crop_transform(target["window"]), tolerance=.005)
    frame = ENUFrame.at(world.new_tensor(sample["metadata"]["enu_origin"]))
    up = frame.from_geodetic(world)[:, 2].to(image["up"])
    valid = (ok & valid).to(support.device) & support.flatten()
    accepted = valid & image["surface_valid"].flatten() & up.isfinite()
    row = {"render_height_support": int(accepted.sum()),
           "render_height_coverage": float(accepted.sum() / valid.sum().clamp_min(1))}
    if bool(accepted.any()):
        row["render_height_mae_m"] = float((image["up"].flatten()[accepted] - up[accepted]).abs().mean())
    return row


def stage4_objective(model, inputs, labels, sample, cfg, *, update, preview=False, baseline=False, train=True,
                     generator=None, diagnostics=None, prepared=None, full_geometry_diagnostics=True):
    options = cfg["stage4"]
    device = inputs["images"].device
    profile = sample.get("compute_profile_seconds")
    with profile_phase(profile, "geometry_forward", device):
        encoded, affine, surface = model.prepare_surface(inputs, sample["geometry"]["cameras"], prepared=prepared)
    total = None
    with torch.no_grad(), torch.autocast(inputs["images"].device.type, enabled=False):
        metrics = geometry_metrics(surface, sample, training_metrics=train and not full_geometry_diagnostics,
                                   record_support=not train and options.get("selection") is not None)
    optimize_geometry = train and model.mode != "frozen"
    if optimize_geometry or (diagnostics is not None and full_geometry_diagnostics):
        if generator is None and train:
            generator = torch.Generator().manual_seed(cfg["seed"] + sample["metadata"]["cursor"])
        with (profile_phase(profile, "geometry_loss", device),
              torch.set_grad_enabled(torch.is_grad_enabled() and optimize_geometry)):
            geometry = stage3_objective(
                model.geometry, inputs, labels, sample["geometry"], cfg, generator=generator,
                export=preview and diagnostics is not None, encoded=encoded, update=update,
                affine_prediction=affine, surface=surface,
            )
        if diagnostics is not None:
            diagnostics["geometry"] = geometry
        if optimize_geometry:
            total = geometry[0]
            metrics["geometry_loss"] = float(total.detach())
            if diagnostics is None:
                match_error = geometry[3].match_error_px()
                if match_error is not None:
                    metrics["match_error_px"] = match_error
    try:
        observed, correction, rgb, mask, sources = render_target(sample, inputs, surface)
        up_range = cfg["data"]["fit"]["up_range_m"]
        camera = fit_render_camera(observed, correction, up_range, options["projection"],
                                   p95_px=options["fit_p95_px"], max_px=options["fit_max_px"])
        supervision = sample["render_target"]
        if "coverage_sources" in supervision:
            source_cameras, source_masks = supervision["coverage_sources"]
            with (profile_phase(profile, "gpu_coverage", device), torch.no_grad(),
                  torch.autocast(device.type, enabled=False)):
                coverage = render_coverage(
                    supervision["camera"].to(device), [source.to(device) for source in source_cameras],
                    options["render_side"], up_range, None if source_masks is None else source_masks.to(device),
                )
            sample = {**sample, "render_target": {**supervision, **coverage}}
        similarity = sample["geometry"].get("enu_similarity")
        appearance_stats = {}
        with profile_phase(profile, "gaussian_surface", device):
            gaussian_surface = model.gaussian_surface(inputs, surface, options, learned=not baseline)
        with profile_phase(profile, "fused_render", device):
            field, scale_ref = model.predict_field(inputs, gaussian_surface, sources, options, similarity=similarity,
                                                  learned=not baseline, appearance_stats=appearance_stats)
            image = render_gaussians(field, camera, options["render_side"], packed=options["packed"],
                                     with_surface=preview or not train)
        with torch.autocast(inputs["images"].device.type, enabled=False):
            photo, render_metrics, target, support = photo_objective(
                image, rgb, mask, sample["render_target"]["coverage"], field["scales"], scale_ref, options,
            )
    except UnusableRender as error:
        return total, {**metrics, "render_valid": 0., "render_failure": str(error)}, None
    if diagnostics is not None:
        diagnostics["render_support"] = int(support.sum())
    color_deviation = appearance_stats.pop("color_deviation")
    opacity_deviation = appearance_stats.pop("opacity_deviation")
    metrics.update(camera.fit, **render_metrics, **appearance_stats, render_valid=1., gaussians=len(field["means"]),
                   prediction_side=gaussian_surface["up"].shape[-1], render_side=options["render_side"],
                   render_loss=float(photo.detach()), color_deviation=float(color_deviation.detach()),
                   opacity_deviation=float(opacity_deviation.detach()))
    photo = (photo + options.get("color_anchor_weight", 0.) * color_deviation
             + options.get("opacity_anchor_weight", 0.) * opacity_deviation)
    cross_view = None
    cross_weight = options.get("cross_view_render_weight", 0.)
    if cross_weight:
        try:
            with profile_phase(profile, "cross_view_render", device):
                cross_loss, cross_metrics, cross_view = single_source_objective(
                    model, inputs, gaussian_surface, sample, camera, options, baseline=baseline, preview=preview,
                )
            metrics.update(cross_metrics)
            photo = photo + cross_weight * cross_loss
        except UnusableRender as error:
            metrics.update(cross_view_valid=0., cross_view_failure=str(error))
    if not train:
        metrics.update(target_height_metrics(image, sample["render_target"], sample, support, cfg["data"]))
    weight = options["render_weight"] * min(1., (update + 1) / options["render_warmup"])
    render_term = photo if total is None else weight * photo
    if train:
        metrics["weighted_render_loss"] = float(render_term.detach())
    total = render_term if total is None else total + render_term
    artifact = None
    if preview:
        artifact = {"field": field, "render": image, "target": target, "support": support,
                    "camera": camera, "surface": gaussian_surface}
        if cross_view is not None:
            artifact["cross_view"] = cross_view
    return total, metrics, artifact


def distributed_stage4_objective(model, inputs, labels, sample, cfg, *, generator, export, update, prepared=None, frozen_diagnostics_every=1):
    """Adapt the stage-four objective to the existing scene-level DDP trainer."""
    if "crop_failure" in sample:
        loss, metrics, artifact = None, {"render_valid": 0., "render_failure": sample["crop_failure"]}, None
        diagnostics = {}
    else:
        diagnostics = {}
        full = (export or frozen_diagnostics_every == 1 or
                (frozen_diagnostics_every > 0 and sample["metadata"]["cursor"] % frozen_diagnostics_every == 0))
        diagnostic_options = {} if full else {"full_geometry_diagnostics": False}
        loss, metrics, artifact = stage4_objective(model, inputs, labels, sample, cfg, update=update, preview=export,
                                                   generator=generator, diagnostics=diagnostics, prepared=prepared,
                                                   **diagnostic_options)
    if "geometry" in diagnostics:
        _, components, support, stats, examples, extra = diagnostics["geometry"]
    else:
        components, support, stats, examples, extra = {}, {}, None, [], {}
    if loss is None:
        # A differentiable zero keeps every rank in the reducer when a crop is unavailable.
        parameter = next(p for p in model.parameters() if p.requires_grad)
        loss = parameter.flatten()[0] * 0.
        extra["no_loss"] = True
    if "render_support" in diagnostics:
        support["render_rgb"] = diagnostics["render_support"]
    for name in ("geometry_loss", "render_loss", "cross_view_loss", "weighted_render_loss"):
        if name in metrics:
            components[name] = loss.new_tensor(metrics[name])
    extra.update(gaussians=metrics, render_preview=artifact)
    return loss, components, support, stats, examples, extra
