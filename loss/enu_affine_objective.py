"""Matching and clean-reference image-plane calibration supervision."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from geometry.enu_bundle import affine_control_grid, affine_displacements, pixel_affine
from loss.phase1_objective import matching_objective


def affine_supervision(model, camera_tokens, target, *, export=False):
    params, raw_ref = model.predict_affines(camera_tokens, return_raw_reference=True)
    return affine_grid_supervision(pixel_affine(params), pixel_affine(raw_ref), target, export=export)


def affine_grid_supervision(matrices, ref_matrix, target, *, export=False):
    target = target.to(matrices)
    truth = affine_displacements(target[1:])
    pred = affine_displacements(matrices[1:])
    ref_shift = affine_displacements(ref_matrix)
    losses = {
        "affine_direct_px": F.smooth_l1_loss(pred, truth, beta=0.5).float(),
        "reference_identity_px": F.smooth_l1_loss(ref_shift, torch.zeros_like(ref_shift), beta=0.5).float(),
    }
    error = pred.detach() - truth
    metrics = {
        "affine_final_grid_mae_px": float(error.norm(dim=-1).mean()),
        "affine_identity_grid_mae_px": float(truth.norm(dim=-1).mean()),
        "affine_center_mae_px": float(error[:, truth.shape[1] // 2].norm(dim=-1).mean()),
        "affine_identity_center_mae_px": float(truth[:, truth.shape[1] // 2].norm(dim=-1).mean()),
        "affine_linear_grid_mae_px": float((error - error.mean(dim=1, keepdim=True)).norm(dim=-1).mean()),
        "affine_identity_linear_grid_mae_px": float((truth - truth.mean(dim=1, keepdim=True)).norm(dim=-1).mean()),
        "reference_raw_grid_mae_px": float(ref_shift.detach().norm(dim=-1).mean()),
        "reference_effective_grid_mae_px": 0.0,
    }
    if export:
        matrices_cpu = matrices.detach().cpu()
        metrics["export"] = {
            "correction_head_crop": matrices_cpu, "correction_crop": matrices_cpu,
            "correction_truth_crop": target.cpu(), "reference_estimated": False, "camera_token_only": True,
            "reference_raw_correction_crop": ref_matrix.detach().cpu(),
            "affine_supervision": "absolute_clean_reference",
        }
    return losses, metrics


def paired_grid_residual(first, second, target_first, target_second):
    """Compare corrected locations of the same clean grid points across observations."""
    grid = affine_control_grid(first)
    def transform(points, matrix):
        return points @ matrix[..., :2, :2].transpose(-1, -2) + matrix[..., None, :2, 2]

    observed_a = transform(grid, torch.linalg.inv(target_first))
    observed_b = transform(grid, torch.linalg.inv(target_second))
    corrected_a = transform(observed_a, first)
    corrected_b = transform(observed_b, second)
    return corrected_a - corrected_b, observed_a - observed_b


def affine_objective(model, inputs, labels, geometry, cfg, *, generator=None, export=False, encoded=None, paired_inputs=None,
                     paired_geometry=None, affine_prediction=None):
    paired_camera = None
    if paired_inputs is not None:
        if encoded is not None:
            raise ValueError('paired calibration requires the shared appearance forward')
        encoded, paired_camera = model.encode_paired(inputs, paired_inputs)
    if encoded is None:
        encoded = model.encode(inputs)
    loss_match, matching_losses, support, stats, examples = matching_objective(
        model, inputs, labels, cfg["matching"], generator=generator,
        collect_examples=export, encoded=encoded[:2],
    )
    options = cfg["geometry"]
    weights = options.get("loss_weights", {})
    if affine_prediction is None:
        affine_prediction = model.predict_affines(encoded[3][0], return_raw_reference=True)
    params, raw_ref = affine_prediction
    first = pixel_affine(params)
    losses, metrics = affine_grid_supervision(first, pixel_affine(raw_ref), geometry["target_affines"], export=export)
    if paired_camera is not None:
        params, raw_ref = model.predict_affines(paired_camera[0], return_raw_reference=True)
        second = pixel_affine(params)
        other_losses, other_metrics = affine_grid_supervision(
            second, pixel_affine(raw_ref), paired_geometry["target_affines"], export=export,
        )
        losses = {key: (value + other_losses[key]) * .5 for key, value in losses.items()}
        if export:
            metrics["paired_export"] = other_metrics.pop("export")
        metrics.update({key: (metrics[key] + value) * .5 for key, value in other_metrics.items()})
        relative, baseline = paired_grid_residual(
            first[1:], second[1:], geometry["target_affines"][1:].to(first), paired_geometry["target_affines"][1:].to(second),
        )
        losses["affine_delta_px"] = F.smooth_l1_loss(relative, torch.zeros_like(relative), beta=.5).float()
        metrics.update(affine_delta_grid_mae_px=float(relative.detach().norm(dim=-1).mean()),
                       affine_delta_identity_grid_mae_px=float(baseline.norm(dim=-1).mean()))
    support["affine_observations"] = 1 + int(paired_camera is not None)
    total = options["match_weight"] * loss_match + sum(weights.get(key, 1.) * value for key, value in losses.items())
    support["affine_views"] = encoded[3].shape[1] - 1
    return total, {**losses, "match": loss_match, **matching_losses}, support, stats, examples, metrics
