"""Stage-two matching, image-affine and dense ENU supervision."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from geometry.enu_bundle import (adjust_enu, affine_displacements, fit_pixel_affine, observation_terms,
                                 pixel_affine, points_in_reference_gauge)
from geometry.enu_rpc import CropCamera, dense_pixel_grid
from geometry.phase1_geometry import GRID, PATCH, SIZE
from loss.phase1_labels import VISIBLE
from loss.phase1_objective import choose_match, matching_objective


def _track_observations(model, inputs, encoded, labels, cfg):
    n = inputs["images"].shape[1]
    device = inputs["images"].device
    ids = inputs["patch_masks"][0, 0].nonzero().flatten()
    if cfg["geometry"]["known_matches"]:
        visible = torch.stack([lab["status"] == VISIBLE for lab, (src, _) in zip(labels, inputs["edges"]) if src == 0])
        ids = ids[visible[:, ids].any(0)]
    if ids.numel() < 4:
        raise ValueError("too few source patches for a stage-two sample")
    selected = torch.linspace(0, len(ids)-1, min(len(ids), cfg["geometry"]["tracks"]), device=device).round().long()
    query = ids[selected]
    source = model.centers[query]
    points, visible, weights = [source], [torch.ones_like(query, dtype=torch.bool)], [torch.ones_like(query, dtype=torch.float32)]
    context = [source.new_zeros(5)]
    for target in range(1, n):
        logits, indices, coords, confidences, usable = model.match_chunk(
            inputs, encoded, 0, target, query, cfg["matching"]["top_k"]
        )
        output, ok, _, conf = choose_match(logits, indices, usable, coords, confidences)
        ok = ok & ((output >= 0) & (output <= SIZE-1)).all(-1) & (conf >= cfg["matching"]["confidence_threshold"])
        weight = ok.float()
        shift = (output-source)*weight[:, None]/SIZE
        spread = ((source-(SIZE-1)/2)/SIZE).norm(dim=-1)
        context.append(torch.cat((shift.sum(0)/weight.sum().clamp_min(1), conf.mean()[None],
                                  weight.mean()[None], (spread*weight).mean()[None])))
        if cfg["geometry"]["known_matches"]:
            lab = labels[inputs["edges"].index((0, target))]
            points.append(lab["target_px"][query])
            visible.append(lab["status"][query] == VISIBLE)
            weights.append(torch.ones_like(conf))
        else:
            # The reverse query is anchored at the nearest patch to the selected
            # target coordinate, so its round-trip tolerance is measured at patch scale.
            cell = ((output.detach()+.5)/PATCH).floor().long().clamp(0, GRID-1)
            reverse_query = cell[:, 0]*GRID + cell[:, 1]
            with torch.no_grad():
                reverse_data = model.match_chunk(inputs, encoded, target, 0, reverse_query, cfg["matching"]["top_k"])
                back, back_ok, _, back_conf = choose_match(
                    reverse_data[0], reverse_data[1], reverse_data[4], reverse_data[2], reverse_data[3],
                )
                reciprocal = (back-source).norm(dim=-1) <= cfg["geometry"]["cycle_tolerance_px"]
                reciprocal &= inputs["patch_masks"][0, target, reverse_query] & back_ok
                reciprocal &= back_conf >= cfg["matching"]["confidence_threshold"]
            points.append(output)
            visible.append(ok & reciprocal)
            weights.append(torch.minimum(conf, back_conf))
    return query, source, torch.stack(points), torch.stack(visible), torch.stack(weights), torch.stack(context)


def _reference_truth(inputs, labels, queries):
    reference_labels = [label for (src, _), label in zip(inputs["edges"], labels) if src == 0]
    visible = torch.stack([label["status"][queries] == VISIBLE for label in reference_labels])
    world = torch.stack([label["world_enu_m"][queries].double() for label in reference_labels])
    return world.sum(0)/visible.sum(0).clamp_min(1)[:, None], visible.any(0)


def _masked_huber(prediction, target, mask):
    weights = mask[..., None].to(prediction)
    return (F.smooth_l1_loss(prediction, target, reduction="none", beta=1.0)*weights).sum()/(
        weights.sum().clamp_min(1)*prediction.shape[-1]
    )


def _dense_predictions(cameras, params, residuals, pixels):
    worlds, flags = [], []
    for camera, affine, residual in zip(cameras, pixel_affine(params), residuals):
        offset = residual.flatten(0, 1).double()
        xyz, ok, _ = camera.unproject_at_up(pixels, offset[:, 2], affine)
        # The decoded U is orthogonal to the EN residual predicted around its RPC anchor.
        enu = torch.cat((xyz[:, :2]+offset[:, :2], offset[:, 2:]), -1)
        worlds.append(enu.reshape_as(residual))
        flags.append(ok.view(residual.shape[:-1]))
    return torch.stack(worlds), torch.stack(flags)


def _camera_controls(cameras, direct, final, truth, valid, pixels, *, first_view, clean_reference=None):
    """Evaluate all camera estimates on an identical set of held-out pixels."""
    errors = [[], [], []]
    en_errors = []
    losses = [[], []]
    targets, fit_errors = {}, []
    count = 0
    for index, camera in enumerate(cameras[first_view:], start=first_view):
        ids = valid[index].flatten().nonzero().flatten()[::27]
        if not len(ids):
            continue
        count += len(ids)
        xyz = truth[index].flatten(0, 1)[ids]
        observed = pixels[ids]
        if clean_reference is not None:
            xyz, reference_ok = points_in_reference_gauge(clean_reference, cameras[0], xyz)
        initial, use = camera.project(xyz)
        if clean_reference is not None:
            use = use & reference_ok
            fit = fit_pixel_affine(initial[use], observed[use])
            if fit is not None:
                targets[index] = fit
                fitted, _ = camera.project(xyz, fit)
                fit_errors.append((fitted[use]-observed[use]).norm(dim=-1))
        estimates = (direct[index], final[index])
        world_residuals, projections = [], [initial]
        for matrix in estimates:
            px, proj_ok = camera.project(xyz, matrix)
            world, inv_ok, _ = camera.unproject_at_up(observed, xyz[:, 2], matrix)
            use = use & proj_ok & inv_ok
            world_residuals.append(world[:, :2]-xyz[:, :2])
            projections.append(px)
        for values, projection in zip(errors, projections):
            values.append((projection[use]-observed[use]).norm(dim=-1))
        for terms, residual in zip(losses, world_residuals):
            terms.append(_masked_huber(residual, torch.zeros_like(residual), use))
        en_errors.append(world_residuals[-1][use].norm(dim=-1))
    zero = final.sum()*0
    terms = [torch.stack(values).mean() if values else zero for values in losses]
    px_errors = [torch.cat(values) if values else final.new_empty(0) for values in errors]
    return (terms, px_errors, torch.cat(en_errors) if en_errors else final.new_empty(0), count,
            targets, torch.cat(fit_errors) if fit_errors else final.new_empty(0))


def _stat(values, squared=False):
    if not values.numel():
        return None
    return float(values.square().mean().sqrt() if squared else values.mean())



def estimate_enu_scene(model, inputs, cameras, cfg, *, encoded=None, known_labels=None, refine=True):
    """Produce corrected cameras and ENU points without supervision in the prediction path."""
    if cfg["geometry"]["known_matches"] and known_labels is None:
        raise ValueError("known-match diagnostic requires explicitly supplied labels")
    encoded = model.encode(inputs) if encoded is None else encoded
    device = inputs["images"].device
    query, source, observations, observed, weights, context = _track_observations(
        model, inputs, encoded, known_labels, cfg
    )
    params, reference_raw = model.predict_affines(encoded[3][0], context, return_raw_reference=True)
    residuals = model.predict_dense(encoded[2][0], encoded[1][0])
    grid = (2*(source.flip(-1)+0.5)/SIZE-1).float().view(1, -1, 1, 2)
    initial_up = F.grid_sample(residuals[0, :, :, 2][None, None].float(), grid,
                               align_corners=False)[0, 0, :, 0]
    with torch.autocast(device_type=device.type, enabled=False):
        cameras = [camera.to(device) for camera in cameras]
        pixels = dense_pixel_grid(model.dense_grid, device=device, continuous=cfg["geometry"].get("continuous_dense_grid", False))
        initial_points, seed_ok, _ = cameras[0].unproject_at_up(source, initial_up, pixel_affine(params[0]))
        observed = observed & seed_ok[None]
        solve_options = {}
        if not cfg["geometry"]["known_matches"]:
            with torch.no_grad():
                r, _, _, usable, _ = observation_terms(
                    cameras, params.double(), initial_points, observations.double(), observed,
                )
                observed = observed & usable & (r.norm(dim=-1) <= cfg["geometry"]["seed_gate_m"])
                quadrant = 2*(source[:, 0] >= SIZE/2).long() + (source[:, 1] >= SIZE/2).long()
                tiles = F.one_hot(quadrant, 4).bool()
                spread = (observed[..., None] & tiles[None]).any(1).sum(-1)
                supported = (observed.sum(-1) >= cfg["geometry"]["min_camera_tracks"]) & (spread >= 3)
                if refine and "bundle_delta_limit_px" in cfg["geometry"]:
                    holdout = torch.arange(len(query), device=device) % 4 == 0
                    fit = observed & ~holdout
                    check = observed & holdout
                    spread = (fit[..., None] & tiles[None]).any(1).sum(-1)
                    supported = ((fit.sum(-1) >= cfg["geometry"]["min_camera_tracks"]) &
                                 (spread >= 3) & (check.sum(-1) >= 3))
                    solve_options["validation_observed"] = check & supported[:, None]
                    observed = fit
                observed = observed & supported[:, None]
        count = cfg["geometry"].get("known_control_points", 0)
        if known_labels is not None and count > 0:
            world, usable = _reference_truth(inputs, known_labels, query)
            if cfg["geometry"].get("reference_relative_affine", False):
                world, reference_ok, _ = cameras[0].unproject_at_up(source, world[:, 2])
                usable = usable & reference_ok
            choices = usable.nonzero().flatten()
            if choices.numel():
                ix = torch.linspace(0, len(choices)-1, min(len(choices), count), device=device).round().long()
                strength = initial_points.new_zeros(len(query))
                strength[choices[ix]] = 64.0
                solve_options = {"control_xyz": world, "control_weight": strength}
        if refine:
            final, tracks, before, after, ok, events = adjust_enu(
                cameras, params, initial_points, observations, observed, weights, cfg["geometry"], **solve_options,
            )
        else:
            final, tracks = params, initial_points
            before = after = tracks.new_zeros((*observed.shape, 2))
            ok, events = torch.zeros_like(observed), []
        dense, dense_valid = _dense_predictions(cameras, final, residuals, pixels)
    return {"query": query, "cameras": cameras, "pixels": pixels, "initial_params": params,
            "reference_raw": reference_raw,
            "final_params": final, "residuals": residuals, "dense": dense, "dense_valid": dense_valid,
            "tracks": tracks, "observations": observations, "observation_valid": ok, "before": before,
            "after": after, "steps": events}


def geometry_objective(model, inputs, labels, geometry, cfg, *, generator=None, export=False, update=0):
    encoded = model.encode(inputs)
    loss_match, matching_losses, support, stats, examples = matching_objective(
        model, inputs, labels, cfg["matching"], generator=generator, collect_examples=export, encoded=encoded[:2]
    )
    known_labels = labels if cfg["geometry"]["known_matches"] else None
    refine = generator is None or update >= cfg["geometry"].get("bundle_warmup_updates", 0)
    geometry_result = estimate_enu_scene(model, inputs, geometry["cameras"], cfg, encoded=encoded,
                                         known_labels=known_labels, refine=refine)
    cameras, pixels = geometry_result["cameras"], geometry_result["pixels"]
    params, params_final = geometry_result["initial_params"], geometry_result["final_params"]
    residuals, dense, dense_valid = geometry_result["residuals"], geometry_result["dense"], geometry_result["dense_valid"]
    query, tracks, observations = geometry_result["query"], geometry_result["tracks"], geometry_result["observations"]
    ok, before, after, events = (geometry_result[key] for key in ("observation_valid", "before", "after", "steps"))
    device = inputs["images"].device
    with torch.autocast(device_type=device.type, enabled=False):
        truth = geometry["dense"]["enu_m"].to(device, dtype=torch.float64)
        truth_valid = geometry["dense"]["valid"].to(device)
        valid = truth_valid & dense_valid
        height_loss = _masked_huber(residuals[..., 2:], truth[..., 2:], truth_valid)
        point_loss = _masked_huber(dense, truth, valid)
        correction, direct = pixel_affine(params_final), pixel_affine(params)
        relative = cfg["geometry"].get("reference_relative_affine", False)
        reference_is_clean = cfg["geometry"].get("clean_reference", False)
        regularize_reference = relative or reference_is_clean
        correct_reference = model.correct_reference
        first_view = 0 if correct_reference else 1
        clean_reference = None
        if relative:
            clean_reference = CropCamera(cameras[0].rpc, geometry["crop_transforms"][0].to(device))
        camera_losses, px_errors, en_controls, available, relative_targets, fit_error = _camera_controls(
            cameras, direct, correction, truth, truth_valid, pixels, first_view=first_view,
            clean_reference=clean_reference,
        )
        camera_initial_loss, camera_loss = camera_losses
        px_before, px_head, px_after = px_errors
        if relative:
            target_affines = torch.eye(3, device=device, dtype=direct.dtype).repeat(len(cameras), 1, 1)
            active_views = list(relative_targets)
            if active_views:
                target_affines[active_views] = torch.stack(list(relative_targets.values()))
        else:
            target_affines = geometry["target_affines"].to(device)
            active_views = list(range(first_view, len(cameras)))
        # Subtracting shifts on the same grid gives the difference of transformed pixel positions.
        gt_shift = affine_displacements(target_affines[active_views])
        direct_shift = affine_displacements(direct[active_views])
        final_shift = affine_displacements(correction[active_views])
        affine_direct_loss = (F.smooth_l1_loss(direct_shift, gt_shift, beta=.5) if active_views else direct.sum()*0)
        affine_final_loss = (F.smooth_l1_loss(final_shift, gt_shift, beta=.5) if active_views else correction.sum()*0)
        if regularize_reference:
            raw_reference_affine = pixel_affine(geometry_result["reference_raw"])
            raw_reference_offset = affine_displacements(raw_reference_affine)
            reference_loss = F.smooth_l1_loss(raw_reference_offset, torch.zeros_like(raw_reference_offset), beta=.5)
        linked = ok & (ok.sum(0) >= 2)[None]
        bundle_loss = _masked_huber(after, torch.zeros_like(after), linked)
        # Compare tracks in the solver's reference gauge, while dense XYZ uses metric truth.
        track_grid = (2*(observations.flip(-1)+0.5)/SIZE-1).float()[:, :, None]
        track_samples = F.grid_sample(dense.float().permute(0, 3, 1, 2), track_grid,
                                      align_corners=False)[..., 0].transpose(1, 2).double()
        # Restrict dense-to-track feedback to geometrically consistent observations.
        agrees = linked & (after.detach().norm(dim=-1) < 2.0)
        track_target, track_valid = _reference_truth(inputs, labels, query)
        if clean_reference is not None:
            track_samples, dense_track_valid = points_in_reference_gauge(clean_reference, cameras[0], track_samples)
            track_target, reference_track_valid = points_in_reference_gauge(clean_reference, cameras[0], track_target)
            agrees = agrees & dense_track_valid
            track_valid = track_valid & reference_track_valid
        consistency = _masked_huber(track_samples, tracks[None].expand_as(track_samples), agrees)
        track_loss = _masked_huber(tracks, track_target, track_valid & (linked.sum(0) >= 2))
        losses = {"height_enu": height_loss, "dense_enu": point_loss, "camera_enu": camera_loss,
                  "camera_initial_enu": camera_initial_loss, "bundle_enu": bundle_loss,
                  "track_enu": track_loss, "dense_track_enu": consistency, "match": loss_match,
                  "affine_direct_px": affine_direct_loss, "affine_final_px": affine_final_loss}
        weights = {"height_enu": 1., "dense_enu": 1., "camera_enu": 1., "camera_initial_enu": .5,
                   "bundle_enu": .25, "track_enu": .25, "dense_track_enu": .10,
                   "match": cfg["geometry"]["match_weight"], "affine_direct_px": 0., "affine_final_px": 0.}
        if regularize_reference:
            losses["reference_identity_px"] = reference_loss
            weights["reference_identity_px"] = 1.
        weights.update(cfg["geometry"].get("loss_weights", {}))
        total = sum(losses[key]*weight for key, weight in weights.items())
        losses.update({f"match_{key}": val for key, val in matching_losses.items()})
    support.update({"height_enu": int(truth_valid.sum()), "dense_enu": int(valid.sum()),
                    "affine_controls": gt_shift.shape[0]*gt_shift.shape[1],
                    "camera_controls": px_after.numel(), "track_observations": int(linked.sum()),
                    "schur_attempted": len(events), "schur_accepted": sum(event["accepted"] for event in events),
                    "bundle_enabled": int(refine)})
    if regularize_reference:
        support["reference_affine_controls"] = raw_reference_offset.shape[0]
    training_errors = cfg.get("data", {}).get("min_footprint_iou") is not None
    if generator is not None and not export and not training_errors:
        return total, losses, support, stats, examples, {}

    with torch.no_grad():
        height_error = (residuals[..., 2].double()-truth[..., 2]).abs()[truth_valid]
        dense_error = (dense-truth)[valid]
        affine_error = (final_shift-gt_shift).norm(dim=-1)
        report = {
            "height_mae_m": _stat(height_error),
            "dense_xy_mae_m": _stat(dense_error[:, :2].norm(dim=-1)),
            "dense_enu_mae_m": _stat(dense_error.norm(dim=-1)),
            "affine_final_grid_mae_px": _stat(affine_error),
        }
    if generator is not None and not export:
        return total, losses, support, stats, examples, report
    report.update({
        "height_rmse_m": _stat(height_error, squared=True),
        "dense_enu_rmse_m": _stat(dense_error.norm(dim=-1), squared=True),
        **{f"dense_{axis}_mae_m": _stat(dense_error[:, i].abs()) for i, axis in enumerate(("east", "north", "up"))},
        "camera_initial_px": _stat(px_before),
        "camera_head_px": _stat(px_head),
        "camera_corrected_px": _stat(px_after),
        "camera_enu_mae_m": _stat(en_controls),
        "camera_control_valid_fraction": px_after.numel()/max(1, available),
        "affine_direct_grid_mae_px": _stat((direct_shift-gt_shift).norm(dim=-1)),
        "bundle_before_m": _stat(before.norm(dim=-1)[linked]),
        "bundle_after_m": _stat(after.norm(dim=-1)[linked]),
        "dense_valid_fraction": float(valid.float().mean()),
        "accepted_schur_steps": sum(event["accepted"] for event in events),
        "schur_acceptance": sum(event["accepted"] for event in events)/len(events) if events else None,
    })
    if regularize_reference:
        report.update({"reference_raw_grid_mae_px": _stat(raw_reference_offset.detach().norm(dim=-1)),
                       "reference_effective_grid_mae_px": _stat(affine_displacements(correction[0]).norm(dim=-1))})
    if relative:
        report["relative_target_fit_mae_px"] = _stat(fit_error)
    if export:
        # Store a portable tensor-only representation of the effective corrected cameras.
        report["export"] = {
            "dense_enu_m": dense.detach().float().cpu(), "dense_valid": dense_valid.cpu(),
            "dense_truth_enu_m": truth.float().cpu(), "dense_truth_valid": truth_valid.cpu(),
            "height_up_m": residuals[..., 2].detach().float().cpu(),
            "correction_head_crop": direct.detach().cpu(), "correction_truth_crop": target_affines.cpu(),
            "reference_estimated": correct_reference,
            "point_sampling_rc": pixels.cpu(), "tracks_enu_m": tracks.detach().cpu(),
            "track_observations_rc": observations.detach().cpu(), "track_observations_valid": ok.cpu(),
            "correction_crop": correction.detach().cpu(),
            "correction_full": torch.stack([torch.linalg.inv(S.to(device)) @ A @ S.to(device)
                                            for S, A in zip(geometry["crop_transforms"], correction)]).detach().cpu(),
            "crop_transforms": torch.stack(geometry["crop_transforms"]),
            "base_enu_rpc": [{k: v.cpu() if torch.is_tensor(v) else v for k, v in vars(c.rpc).items()}
                             for c in cameras],
            "rpc_pixel_space": geometry.get("rpc_pixel_space", "full"),
            "initial_full_to_crop": torch.stack([c.full_to_crop for c in cameras]).cpu(),
            "schur_steps": events,
        }
        if regularize_reference:
            report["export"]["reference_raw_correction_crop"] = raw_reference_affine.detach().cpu()
            report["export"]["affine_supervision"] = "reference_relative" if relative else "absolute_clean_reference"
        if relative:
            report["export"]["affine_target_valid"] = torch.tensor(
                [i == 0 or i in relative_targets for i in range(len(cameras))])
    return total, losses, support, stats, examples, report
