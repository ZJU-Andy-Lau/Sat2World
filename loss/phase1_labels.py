"""Three-state matching supervision, defined using the unperturbed reference geometry."""

from __future__ import annotations

import torch

from geometry.phase1_geometry import GRID, PATCH, SIZE, project, unproject


UNKNOWN = -1
UNMATCHED = 0
VISIBLE = 1


def _surface_at(height, valid, points, max_relief):
    finite = points.isfinite().all(dim=-1)
    bounds = points.new_tensor((height.shape[-2] - 1, height.shape[-1] - 1))
    safe = points.nan_to_num().clamp_min(0).minimum(bounds)
    lo = safe.floor().long()
    hi = (lo + 1).minimum(bounds.long())
    rows = torch.stack((lo[:, 0], lo[:, 0], hi[:, 0], hi[:, 0]), dim=-1)
    cols = torch.stack((lo[:, 1], hi[:, 1], lo[:, 1], hi[:, 1]), dim=-1)
    samples = height[rows, cols]
    support = valid[rows, cols].all(-1) & samples.isfinite().all(-1) & finite
    support &= (samples.amax(-1) - samples.amin(-1)) <= max_relief
    frac = safe - lo
    top = torch.lerp(samples[:, 0].double(), samples[:, 1].double(), frac[:, 1])
    bottom = torch.lerp(samples[:, 2].double(), samples[:, 3].double(), frac[:, 1])
    return torch.lerp(top, bottom, frac[:, 0]), support


def directed_labels(
    rpcs, transforms, heights, height_masks, image_masks, patch_masks, points, src, tgt,
    *, height_tolerance: float, surface_relief: float, boundary_margin: float, elevation_offset: float,
    enu_frame=None, enu_cameras=None,
):
    source_height, supported = _surface_at(
        heights[src], height_masks[src] & image_masks[src], points, surface_relief
    )
    source_height = torch.where(supported, source_height + elevation_offset, 0.0)
    geo, source_ok, _ = unproject(rpcs[src], points, source_height, transforms[src])
    xyz = None
    if enu_frame is not None:
        xyz = enu_frame.from_geodetic(geo)
        pixels, target_ok = enu_cameras[tgt].project(xyz)
    else:
        pixels, target_ok = project(rpcs[tgt], geo, transforms[tgt])
    src_patch = ((points.nan_to_num() + 0.5) / PATCH).floor().clamp(0, GRID - 1).long()
    src_index = src_patch[:, 0] * GRID + src_patch[:, 1]
    source_inside = ((points >= 0) & (points <= SIZE - 1)).all(-1)
    reliable = supported & source_ok & target_ok & source_inside & patch_masks[src, src_index]

    known_outside = ((pixels < -0.5 - boundary_margin) | (pixels > SIZE - 0.5 + boundary_margin)).any(-1)
    inside = ((pixels >= boundary_margin) & (pixels <= SIZE - 1 - boundary_margin)).all(-1)
    target_height, support = _surface_at(
        heights[tgt], height_masks[tgt] & image_masks[tgt], pixels, surface_relief
    )
    patch_xy = ((pixels.nan_to_num() + 0.5) / PATCH).floor().clamp(0, GRID - 1).long()
    target_patch = patch_xy[:, 0] * GRID + patch_xy[:, 1]
    support &= reliable & inside & patch_masks[tgt, target_patch]
    difference = target_height + elevation_offset - source_height

    status = torch.full_like(target_patch, UNKNOWN)
    status[(reliable & known_outside) | (support & (difference > 2.0 * height_tolerance))] = UNMATCHED
    status[support & (difference.abs() <= height_tolerance)] = VISIBLE
    labels = {
        "status": status,
        "target_patch": torch.where(status == VISIBLE, target_patch, -1),
        "target_px": torch.where((status == VISIBLE)[:, None], pixels, 0.0).float(),
        "source_height_m": source_height.float(),
    }
    if xyz is not None:
        labels["world_enu_m"] = torch.where((status == VISIBLE)[:, None], xyz, 0.0).float()
    return labels
