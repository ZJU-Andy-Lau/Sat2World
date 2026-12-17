"""Height structure supervision from metric DSM geometry on the decoder lattice."""

import torch
from torch.nn import functional as F

from loss.enu_surface_supervision import _blocks, _fit_graph_plane


STRUCTURE_TERMS = ("height_plane_m", "height_plane_slope", "height_step_m", "height_object_relative_m",
                   "point_ground_abs_m")
STRUCTURE_METRICS = ("ground_height_mae_m", "raised_height_mae_m", "raised_height_bias_m",
                     "high_height_mae_m", "high_height_bias_m", "raised_plane_ripple_m",
                     "raised_plane_slope_error", "height_step_mae_m", "object_relative_mae_m")


def _pool(field, size, *, maximum=False):
    pool = F.max_pool2d if maximum else F.avg_pool2d
    radius = size // 2
    return pool(pool(field, (1, size), stride=1, padding=(0, radius)),
                (size, 1), stride=1, padding=(radius, 0))


@torch.no_grad()
def height_regions(truth, valid, size):
    """Estimate a local lower surface in the physical ENU frame, with explicit support."""
    up = truth[..., 2]
    low = -_pool(-up.masked_fill(~valid, torch.inf), size, maximum=True)
    ground = _pool(low, size, maximum=True)
    coverage = _pool(valid.float(), size) / _pool(torch.ones_like(up), size).clamp_min(1e-6)
    support = valid & ground.isfinite() & (coverage >= .75)
    above = torch.where(support, up - ground, 0.)
    return support & (above < 2.), support & (above >= 5.), support & (above >= 12.)


def _masked_average(value, valid):
    count = valid.sum()
    return torch.where(valid, value, 0.).sum() / count.clamp_min(1), count


def _planes(up, truth, valid, raised, options):
    ripple_losses, slope_losses, rms, angles, accepted = [], [], [], [], []
    for side in options["plane_blocks"]:
        truth_blocks = _blocks(truth, side)
        valid_blocks = _blocks(valid & raised, side).all(-1)
        true_center, true_slope, true_ok = _fit_graph_plane(truth_blocks)
        distance = truth_blocks[..., 2] - true_center[:, None, 2] - (
            (truth_blocks[..., :2] - true_center[:, None, :2]) * true_slope[:, None]).sum(-1)
        keep = (valid_blocks & true_ok & (distance.square().mean(-1) <= options["plane_rms_m"] ** 2)
                & (distance.abs().amax(-1) <= 3 * options["plane_rms_m"]))
        pred_blocks = torch.cat((truth_blocks[..., :2], _blocks(up, side)[..., None]), dim=-1)
        center, slope, _ = _fit_graph_plane(pred_blocks)
        residual = pred_blocks[..., 2] - center[:, None, 2] - (
            (pred_blocks[..., :2] - center[:, None, :2]) * slope[:, None]).sum(-1)
        slope_error = slope - true_slope
        ripple_losses.append(F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.15,
                                               reduction="none").mean(-1))
        slope_losses.append(F.smooth_l1_loss(slope_error, torch.zeros_like(slope_error), beta=.05,
                                              reduction="none").mean(-1))
        rms.append(residual.detach().square().mean(-1).sqrt())
        angles.append(slope_error.detach().norm(dim=-1))
        accepted.append(keep)
    keep = torch.cat(accepted)
    ripple, count = _masked_average(torch.cat(ripple_losses), keep)
    slope, _ = _masked_average(torch.cat(slope_losses), keep)
    ripple_rms, _ = _masked_average(torch.cat(rms), keep)
    slope_error, _ = _masked_average(torch.cat(angles), keep)
    return ripple, slope, ripple_rms, slope_error, count


def _step_residuals(up, truth, valid, min_jump):
    residuals, keeps = [], []
    # Compare a cross-boundary pair against one-sided gradients on both flanks.
    for along_rows in (False, True):
        h, target, mask = ((a.transpose(-1, -2) if along_rows else a) for a in (up, truth, valid))
        for stride in (1, 2):
            n = h.shape[-1] - stride - 2
            if n <= 0:
                continue
            a, b = target[..., 1:n + 1], target[..., stride + 1:stride + 1 + n]
            flank = torch.maximum((a - target[..., :n]).abs(),
                                  (target[..., stride + 2:] - b).abs())
            jump = b - a
            keep = (mask[..., :n] & mask[..., 1:n + 1] & mask[..., stride + 1:stride + 1 + n]
                    & mask[..., stride + 2:] & (jump.abs() >= min_jump)
                    & (jump.abs() > 2 * flank + .5))
            residuals.append((h[..., stride + 1:stride + 1 + n] - h[..., 1:n + 1] - jump).flatten())
            keeps.append(keep.flatten())
    return torch.cat(residuals), torch.cat(keeps)


def height_structure(up, truth, truth_valid, image_valid, regions, options):
    """Return separate metric losses and diagnostics on fixed label support."""
    valid = truth_valid & image_valid & up.isfinite()
    truth = torch.where(truth_valid[..., None], truth.float(), 0.)
    up = torch.where(valid, up.float(), 0.)
    error = up - truth[..., 2]
    ground, raised, high = (mask & valid for mask in regions)
    losses, metrics, supports = {}, {}, {}

    def observed(name, value, mask):
        mean, count = _masked_average(value.detach(), mask)
        supports[name] = int(count)
        metrics[name] = float(mean) if supports[name] else None

    observed("ground_height_mae_m", error.abs(), ground)
    observed("raised_height_mae_m", error.abs(), raised)
    observed("raised_height_bias_m", error, raised)
    observed("high_height_mae_m", error.abs(), high)
    observed("high_height_bias_m", error, high)

    ripple, slope, ripple_rms, slope_error, planes = _planes(up, truth, valid, raised, options)
    losses.update(height_plane_m=ripple, height_plane_slope=slope)
    supports["raised_planes"] = int(planes)
    metrics["raised_plane_ripple_m"] = float(ripple_rms) if supports["raised_planes"] else None
    metrics["raised_plane_slope_error"] = float(slope_error) if supports["raised_planes"] else None

    step, step_valid = _step_residuals(up, truth[..., 2], valid, options["step_min_m"])
    losses["height_step_m"], _ = _masked_average(
        F.smooth_l1_loss(step, torch.zeros_like(step), beta=.5, reduction="none"), step_valid)
    observed("height_step_mae_m", step.abs(), step_valid)

    # Supervise the object's height relative to nearby visible ground. The
    # ground error serves as a detached anchor so this term cannot move it.
    size = options["anchor_window"]
    density = _pool(ground.float(), size)
    ground_error = _pool(torch.where(ground, error.detach(), 0.), size) / density.clamp_min(1e-6)
    relative = error - ground_error
    support = raised & (density >= .05)
    losses["height_object_relative_m"], _ = _masked_average(
        F.smooth_l1_loss(relative, torch.zeros_like(relative), beta=.5, reduction="none"), support)
    observed("object_relative_mae_m", relative.abs(), support)
    return losses, metrics, supports
