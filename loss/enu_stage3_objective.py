"""Supervised dense ENU and multiview geometry on the observed RPCs."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from geometry.enu_bundle import pixel_affine
from geometry.phase1_geometry import SIZE
from loss.enu_affine_objective import affine_objective
from loss.enu_height_structure import height_regions, height_structure
from loss.enu_surface_supervision import surface_shape
from loss.phase1_labels import VISIBLE
from model.enu_stage3_reconstruction import unproject_surface


LOSS_NAMES = (
    "height_abs_m", "point_abs_m", "height_relative_m", "point_consistency_m",
    "self_reprojection_px", "cross_reprojection_px",
)
RAMPED = {"height_relative_m", "point_consistency_m", "self_reprojection_px", "cross_reprojection_px"}


def sample_points(points, valid, pixels):
    """Sample prediction features on the native 4 px lattice; require valid neighbors."""
    grid = (2 * (pixels.flip(-1) + .5) / SIZE - 1).float()[None, None]
    field = points.float().movedim(-1, 0)[None]
    sampled = F.grid_sample(field, grid, align_corners=False)[0, :, 0].T
    support = F.grid_sample(valid[None, None].float(), grid, align_corners=False)[0, 0, 0] >= 1 - 1e-6
    return sampled, support


def residual_stats(residual, valid, beta=1.):
    """Huber objective and Euclidean distance on the same finite support."""
    valid = valid & residual.isfinite().all(-1)
    residual = torch.where(valid[..., None], residual.float(), 0.)
    count = valid.sum()
    loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=beta, reduction="sum")
    return loss / (count.clamp_min(1) * residual.shape[-1]), residual.detach().norm(dim=-1).sum() / count.clamp_min(1), count


def _height_differences(up, truth, valid):
    residuals, masks = [], []
    for axis in (0, 1):
        spatial = axis + 1
        residuals.append((up.diff(dim=spatial)-truth.diff(dim=spatial)).flatten())
        if spatial == 1:
            masks.append((valid[:, :-1] & valid[:, 1:]).flatten())
        else:
            masks.append((valid[:, :, :-1] & valid[:, :, 1:]).flatten())
    return torch.cat(residuals)[:, None], torch.cat(masks)


def self_reprojection(surface, stride):
    side = surface["up"].shape[-1]
    pixels = surface["pixels"].view(side, side, 2)[::stride, ::stride]
    residuals, masks = [], []
    for i, camera in enumerate(surface["cameras"]):
        world = surface["points"][i, ::stride, ::stride]
        predicted, valid = camera.project(world, surface["correction"][i])
        masks.append(valid & surface["valid"][i, ::stride, ::stride])
        residuals.append(predicted - pixels)
    return torch.stack(residuals), torch.stack(masks)


def visible_correspondences(labels, edges, centers, budget):
    for (source, target), label in zip(edges, labels, strict=True):
        query = (label["status"] == VISIBLE).nonzero().flatten()
        if not len(query):
            continue
        if len(query) > budget:
            selected = torch.linspace(0, len(query)-1, budget, device=query.device).round().long()
            query = query[selected]
        yield source, target, centers[query], label["target_px"][query]


def cross_view_residuals(surface, labels, edges, centers, budget):
    points, valid = surface["points"], surface["valid"]
    point_terms, pixel_terms, point_masks, pixel_masks = [], [], [], []
    preview = None
    for source, target, source_pixels, target_pixels in visible_correspondences(labels, edges, centers, budget):
        source_points, source_ok = sample_points(points[source], valid[source], source_pixels)
        target_points, target_ok = sample_points(points[target], valid[target], target_pixels)
        predicted, project_ok = surface["cameras"][target].project(source_points, surface["correction"][target])
        projection_valid = source_ok & project_ok & predicted.isfinite().all(-1)
        point_terms.append(source_points - target_points)
        point_masks.append(source_ok & target_ok)
        pixel_terms.append(predicted - target_pixels)
        pixel_masks.append(projection_valid)
        if preview is None and projection_valid.any():
            both = source_ok & target_ok
            preview = {"source_view": source, "target_view": target,
                       "truth_rc": target_pixels[projection_valid].detach(),
                       "predicted_rc": predicted[projection_valid].detach(),
                       "consistency_rc": source_pixels[both].detach(),
                       "consistency_m": (source_points-target_points)[both].norm(dim=-1).detach()}
    if point_terms:
        return (torch.cat(point_terms), torch.cat(point_masks),
                torch.cat(pixel_terms), torch.cat(pixel_masks), preview)
    empty = points.flatten()[:0]
    return empty.reshape(0, 3), valid.flatten()[:0], empty.reshape(0, 2), valid.flatten()[:0], None


def target_affine_gain(options, update):
    progress = (update - options["target_affine_warmup_updates"]) / options["target_affine_ramp_updates"]
    return options["target_affine_grad"] * min(1., max(0., progress))


def rpc_cross_reprojection(surface, correspondences, target_corrections, physical_scale):
    """Reproject exact source-ray points and estimate target pixel sensitivity per physical meter."""
    pixel_terms, masks, sensitivities = [], [], []
    segments = []
    for source, target, source_pixels, target_pixels in correspondences:
        up, sampled = sample_points(surface["up"][source, ..., None], surface["rpc_valid"][source], source_pixels)
        up = up[:, 0].double()
        xy, source_ok, xy_by_up = unproject_surface(
            surface["cameras"][source], source_pixels, up, surface["correction"][source], return_up_derivative=True,
        )
        points = torch.cat((xy, up[:, None]), dim=-1)
        target_camera, target_correction = surface["cameras"][target], target_corrections[target]
        projected, target_ok = target_camera.project(points, target_correction)
        residual = projected - target_pixels
        valid = sampled & source_ok & target_ok & residual.isfinite().all(-1)
        pixel_terms.append(residual)
        masks.append(valid)
        segments.append((source, target, target_pixels, projected.detach()))
        with torch.no_grad():
            half_step = 0.5 * physical_scale * torch.cat((xy_by_up, torch.ones_like(up[:, None])), dim=-1)
            ahead, ahead_ok = target_camera.project(points.detach() + half_step, target_correction.detach())
            behind, behind_ok = target_camera.project(points.detach() - half_step, target_correction.detach())
            slope = (ahead - behind).norm(dim=-1)  # denominator is one physical meter
            sensitivities.append(torch.where(ahead_ok & behind_ok & slope.isfinite(), slope, torch.nan))
    if pixel_terms:
        return torch.cat(pixel_terms), torch.cat(masks), torch.cat(sensitivities), segments
    empty = surface["up"].flatten()[:0]
    return empty.reshape(0, 2), surface["rpc_valid"].flatten()[:0], empty, segments


def _surface_cross_metrics(pure_px, final_px, common, sensitivity, metrics, support):
    for name, selection in (
        ("low", sensitivity < 0.1),
        ("medium", (sensitivity >= 0.1) & (sensitivity < 0.5)),
        ("high", sensitivity >= 0.5),
    ):
        keep = common & selection
        count = int(keep.sum())
        support[f"rpc_sensitivity_{name}"] = count
        if count:
            metrics[f"rpc_cross_{name}_px"] = float(pure_px[keep].norm(dim=-1).mean())
            metrics[f"final_cross_{name}_px"] = float(final_px[keep].norm(dim=-1).mean())


def _rpc_preview(segments, common):
    for source, target, truth, predicted in segments:
        mask, common = common[:len(truth)], common[len(truth):]
        if mask.any():
            return {"source_view": source, "target_view": target,
                    "truth_rc": truth[mask].cpu(), "predicted_rc": predicted[mask].cpu()}
    return None


def stage3_objective(model, inputs, labels, geometry, cfg, *, generator=None, export=False, encoded=None, update=0,
                     affine_prediction=None, surface=None, decoded=None):
    if encoded is None:
        encoded = model.encode(inputs)
    affine = (model.predict_affines(encoded[3][0], return_raw_reference=True)
              if affine_prediction is None else affine_prediction)
    base, losses, support, stats, examples, metrics = affine_objective(
        model, inputs, labels, geometry, cfg, generator=generator, export=export, encoded=encoded,
        affine_prediction=affine,
    )
    options = cfg["geometry"]
    dense = geometry["dense"]
    supervision = options.get("surface_supervision")
    if surface is None:
        reconstruction_options = {"return_rpc_surface": True} if supervision is not None else {}
        if decoded is not None:
            reconstruction_options["decoded"] = decoded
        surface = model.reconstruct(inputs, geometry["cameras"], encoded=encoded, affine_prediction=affine,
                                    **reconstruction_options)
    device = surface["up"].device
    with torch.autocast(device_type=device.type, enabled=False):
        truth = dense["enu_m"].to(device)
        truth_valid = dense["valid"].to(device) & truth.isfinite().all(-1)
        height_valid = truth_valid & surface["image_valid"] & surface["up"].isfinite()
        point_valid = truth_valid & surface["valid"]
        height_error = (surface["up"] - truth[..., 2])[..., None]
        point_error = surface["points"] - truth
        relative_h, relative_h_valid = _height_differences(surface["up"], truth[..., 2], height_valid)
        self_px, self_ok = self_reprojection(surface, options["self_reprojection_stride"])
        cross_xyz, cross_ok, cross_px, cross_px_ok, preview = cross_view_residuals(
            surface, labels, inputs["edges"], model.centers, options["geometry_queries_per_edge"],
        )
        similarity = geometry.get("enu_similarity")
        truth_up_in_meters = truth[..., 2]
        if similarity is not None:
            # Evaluate the Huber terms, metrics and zero-height baseline in physical ENU.
            similarity = similarity.to(device)
            height_error = height_error / similarity.scale
            relative_h = relative_h / similarity.scale
            point_error = similarity.inverse_delta(point_error)
            cross_xyz = similarity.inverse_delta(cross_xyz)
            truth_up_in_meters = similarity.inverse_up(truth_up_in_meters)
        active_px, active_ok = cross_px, cross_px_ok
        rpc_preview = None
        if supervision is not None:
            gain = target_affine_gain(supervision, update) if generator is not None else 0.
            corrections = surface["correction"]
            if gain:
                predicted_corrections = pixel_affine(affine[0])
                corrections = corrections + gain * (predicted_corrections - predicted_corrections.detach())
            corresponding = visible_correspondences(
                labels, inputs["edges"], model.centers, options["geometry_queries_per_edge"],
            )
            pure_px, pure_ok, sensitivity, segments = rpc_cross_reprojection(
                surface, corresponding, corrections, similarity.scale if similarity is not None else 1.,
            )
            active_ok = cross_px_ok & pure_ok
            active_px = pure_px if supervision["cross_reprojection_source"] == "pure_rpc" else cross_px
            metrics["target_affine_grad_gain"] = gain
            with torch.no_grad():
                count = int(active_ok.sum())
                support["rpc_cross_common"] = count
                metrics["rpc_cross_reprojection_mae_px"] = float(pure_px[active_ok].norm(dim=-1).mean()) if count else None
                metrics["final_cross_reprojection_mae_px"] = float(cross_px[active_ok].norm(dim=-1).mean()) if count else None
                _surface_cross_metrics(pure_px, cross_px, active_ok, sensitivity, metrics, support)
                if export:
                    rpc_preview = _rpc_preview(segments, active_ok)
        all_terms = {
            "height_abs_m": (height_error, height_valid, "height_mae_m"),
            "point_abs_m": (point_error, point_valid, "dense_enu_mae_m"),
            "height_relative_m": (relative_h, relative_h_valid, "height_relative_mae_m"),
            "point_consistency_m": (cross_xyz, cross_ok, "point_consistency_mae_m"),
            "self_reprojection_px": (self_px, self_ok, "self_reprojection_mae_px"),
            "cross_reprojection_px": (active_px, active_ok, "cross_reprojection_mae_px"),
        }
        ramp = 1.
        if generator is not None and options["geometry_warmup_updates"]:
            ramp = min(1., .1 + .9 * update/options["geometry_warmup_updates"])
        total = base
        for name, (residual, mask, metric) in all_terms.items():
            weight = options["loss_weights"].get(name, 0.)
            if weight:
                value, distance, count = residual_stats(residual, mask)
                losses[name] = value
                total = total + weight * (ramp if name in RAMPED else 1.) * value
            else:
                _, distance, count = residual_stats(residual.detach(), mask)
            support[name] = int(count)
            metrics[metric] = float(distance) if support[name] else None
        shape_preview = {}
        if supervision is not None:
            rpc_points = surface["rpc_points"]
            normal_weight = options["loss_weights"].get("height_normal", 0.)
            if not normal_weight:
                rpc_points = rpc_points.detach()
            physical_truth = similarity.inverse(truth) if similarity is not None else truth
            structure = supervision.get("structure")
            raised = None
            if structure is not None:
                regions = height_regions(physical_truth, truth_valid, structure["ground_window"])
                up = surface["up"]
                if similarity is not None:
                    up = similarity.inverse_up(up)
                structured, structured_metrics, structured_support = height_structure(
                    up, physical_truth, truth_valid, surface["image_valid"], regions, structure,
                )
                if options["loss_weights"].get("point_ground_abs_m", 0.):
                    ground_loss, _, ground_count = residual_stats(point_error, point_valid & regions[0])
                    structured["point_ground_abs_m"] = ground_loss
                    structured_support["point_ground_abs_m"] = int(ground_count)
                for key, loss in structured.items():
                    weight = options["loss_weights"].get(key, 0.)
                    if weight:
                        losses[key] = loss
                        total = total + weight * ramp * loss
                metrics.update(structured_metrics)
                support.update(structured_support)
                if structure["normal_balance"]:
                    raised = regions[1]
            shape_loss, shape_support, shape_metrics, shape_preview = surface_shape(
                similarity.inverse(rpc_points) if similarity is not None else rpc_points,
                physical_truth, surface["rpc_valid"], truth_valid, supervision, export=export, raised=raised,
            )
            if normal_weight:
                losses["height_normal"] = shape_loss
                total = total + normal_weight * ramp * shape_loss
            metrics.update(shape_metrics)
            support.update(shape_support)
        _, xy, num_xy = residual_stats(point_error[..., :2], point_valid)
        _, flat, num_flat = residual_stats(truth_up_in_meters[..., None], height_valid)
        metrics["dense_xy_mae_m"] = float(xy) if num_xy else None
        metrics["height_zero_mae_m"] = float(flat) if num_flat else None
        metrics["dense_valid_fraction"] = float(surface["valid"].float().mean())
        metrics["geometry_loss_ramp"] = ramp
        if export:
            with torch.no_grad():
                px, px_valid = self_reprojection(surface, 1)
                artifact = metrics["export"]
                points, up = surface["points"], surface["up"]
                if similarity is not None:
                    points = similarity.inverse(points)
                    truth = similarity.inverse(truth)
                    up = similarity.inverse_up(up)
                    if preview is not None:
                        preview["consistency_m"] = preview["consistency_m"] / similarity.scale
                artifact.update(dense_enu_m=points.cpu(), dense_valid=surface["valid"].cpu(),
                                dense_truth_enu_m=truth.cpu(), dense_truth_valid=truth_valid.cpu(),
                                height_up_m=up.cpu(), height_supervision_valid=height_valid.cpu(),
                                point_sampling_rc=surface["pixels"].cpu(),
                                self_reprojection_map_px=px.norm(dim=-1).cpu(), self_reprojection_valid=px_valid.cpu())
                artifact.update(shape_preview)
                if rpc_preview is not None:
                    artifact["rpc_cross_reprojection_preview"] = rpc_preview
                if preview is not None:
                    artifact["cross_reprojection_preview"] = {
                        key: value.cpu() if torch.is_tensor(value) else value for key, value in preview.items()
                    }
    return total, losses, support, stats, examples, metrics
