"""Fixed DSM/RPC control tracks and point-only full-frame forward intersection."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from dataset.io import read_height_tif, read_image_tif
from geometry.phase1_geometry import project, unproject
from loss.phase1_labels import _surface_at


@dataclass(frozen=True)
class ControlTracks:
    view_ids: tuple
    anchor: torch.Tensor
    truth: torch.Tensor
    pixels: torch.Tensor
    visible: torch.Tensor


def _inside(pixels, hw):
    bounds = pixels.new_tensor(hw) - 2
    return pixels.isfinite().all(-1) & ((pixels >= 1) & (pixels <= bounds)).all(-1)


def _candidate_tracks(views, rpcs, frame, surfaces, side, min_views, height_tolerance, max_relief):
    ids = tuple(views)
    identity = torch.eye(3, dtype=torch.double)
    candidates = []
    for view_id in ids:
        h, w = views[view_id].full_hw
        if min(h, w) < 4:
            continue
        pixels = torch.cartesian_prod(torch.linspace(1, h-2, side, dtype=torch.double),
                                      torch.linspace(1, w-2, side, dtype=torch.double))
        height, mask = surfaces[view_id]
        z, supported = _surface_at(height, mask, pixels, max_relief)
        pixels, z = pixels[supported], z[supported]
        if not len(pixels):
            continue
        geo, good, _ = unproject(rpcs[view_id], pixels, z, identity, tolerance=.003)
        geo, pixels = geo[good], pixels[good]
        if not len(geo):
            continue
        locations, observations = [], []
        for target in ids:
            if target == view_id:
                rc = pixels
                valid = torch.ones(len(geo), dtype=torch.bool)
            else:
                rc, valid = project(rpcs[target], geo, identity)
                valid &= _inside(rc, views[target].full_hw)
                target_z, surface_valid = _surface_at(*surfaces[target], rc, max_relief)
                valid &= surface_valid & ((target_z - geo[:, 2]).abs() <= height_tolerance)
            locations.append(torch.where(valid[:, None], rc, torch.nan))
            observations.append(valid)
        locations, observations = torch.stack(locations, 1), torch.stack(observations, 1)
        keep = observations.sum(-1) >= min_views
        candidates.append(ControlTracks(ids, torch.full((int(keep.sum()),), view_id, dtype=torch.long),
                                        frame.from_geodetic(geo[keep]), locations[keep], observations[keep]))
    if not candidates:
        return ControlTracks(ids, torch.empty(0, dtype=torch.long), torch.empty(0, 3, dtype=torch.double),
                             torch.empty(0, len(ids), 2, dtype=torch.double), torch.empty(0, len(ids), dtype=torch.bool))
    return ControlTracks(ids, *(torch.cat([getattr(item, key) for item in candidates])
                                for key in ("anchor", "truth", "pixels", "visible")))


def _spatial_selection(tracks, count):
    """Deterministic farthest-point sampling, prioritizing uncovered cameras."""
    xy, visible = tracks.truth[:, :2].numpy(), tracks.visible.numpy()
    if not len(xy):
        return tracks
    nearest = np.full(len(xy), np.inf)
    used = np.zeros(len(xy), dtype=bool)
    coverage = np.zeros(len(tracks.view_ids), dtype=np.int64)
    selected = []
    for _ in range(min(count, len(xy))):
        available = ~used & (nearest >= 1.)  # At least 1 m between control points.
        if not available.any():
            break
        uncovered = (coverage == 0) & visible.any(0)
        preferred = available & visible[:, uncovered].any(1)
        if preferred.any():
            available = preferred
        if not selected:
            most = visible[available].sum(1).max()
            available &= visible.sum(1) == most
            distance = np.square(xy - np.median(xy, axis=0)).sum(1)
            index = int(np.argmin(np.where(available, distance, np.inf)))
        else:
            index = int(np.argmax(np.where(available, nearest, -np.inf)))
        selected.append(index)
        used[index] = True
        coverage += visible[index]
        nearest = np.minimum(nearest, np.square(xy - xy[index]).sum(1))
    return ControlTracks(tracks.view_ids, tracks.anchor[selected], tracks.truth[selected],
                         tracks.pixels[selected], tracks.visible[selected])


@torch.no_grad()
def build_tracks(views, rpcs, frame, count=300, min_views=3, height_tolerance=3., max_relief=6.):
    """Generate observations from the untouched truth cameras and their height maps."""
    surfaces = {}
    for view_id, view in views.items():
        height, valid = read_height_tif(view.height_path)
        rgb, image_valid = read_image_tif(view.image_path, return_valid_mask=True)
        if tuple(height.shape[-2:]) != tuple(view.full_hw) or tuple(image_valid.shape) != tuple(view.full_hw):
            raise ValueError(f"truth image/height dimensions differ for view {view_id}")
        surfaces[view_id] = (height[0], valid[0].bool() & image_valid)
        del rgb
    side = max(16, math.ceil(math.sqrt(4 * count / max(1, len(views)))))
    for density in (side, side * 2):
        candidates = _candidate_tracks(views, rpcs, frame, surfaces, density, min_views, height_tolerance, max_relief)
        tracks = _spatial_selection(candidates, count)
        if len(tracks.truth) >= count:
            break
    return tracks


@dataclass(frozen=True)
class Intersection:
    points: torch.Tensor
    projected: torch.Tensor
    status: tuple
    iterations: torch.Tensor
    conditioning: torch.Tensor


def _projections(points, frame, rpcs, matrices, *, jacobian=False):
    """Exact original RPC forward mapping, with image-space affine left-multiplied."""
    if jacobian:
        delta = torch.eye(3, dtype=torch.double) * .1
        offsets = torch.cat((torch.zeros(1, 3, dtype=torch.double), delta, -delta))
        geo = frame.to_geodetic((points[None] + offsets[:, None]).reshape(-1, 3))
    else:
        geo = frame.to_geodetic(points)
    pixels, valid, gradients = [], [], []
    for view_id, rpc in rpcs.items():
        rc, ok = project(rpc, geo, matrices[view_id])
        if jacobian:
            rc, ok = rc.reshape(7, len(points), 2), ok.reshape(7, len(points))
            gradient = ((rc[1:4] - rc[4:7]) / .2).permute(1, 2, 0)
            gradients.append(gradient)
            ok = ok.all(0) & gradient.isfinite().all((1, 2))
            rc = rc[0]
        pixels.append(rc)
        valid.append(ok)
    output = (torch.stack(pixels, 1), torch.stack(valid, 1))
    return (*output, torch.stack(gradients, 1)) if jacobian else output


@torch.no_grad()
def triangulate_tracks(tracks, rpcs, frame, matrices, *, max_iterations=40, min_condition=1e-3):
    """Minimize all observed pixel residuals over free metric E,N,U using LM."""
    ids = tracks.view_ids
    rpcs = {i: rpcs[i] for i in ids}
    matrices = {i: torch.as_tensor(matrices[i], dtype=torch.double) for i in ids}
    obs, visible = tracks.pixels.double(), tracks.visible
    n = len(obs)
    if not n:
        return Intersection(torch.empty(0, 3, dtype=torch.double), obs.clone(), (),
                            torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.double))

    # Initialize using a single scene height from the input RPC offsets, not the
    # individual DSM labels. Height is free in every subsequent iteration.
    nominal_height = obs.new_tensor(float(np.median([float(rpc.HEIGHT_OFF) for rpc in rpcs.values()])))
    points, hits = obs.new_zeros(n, 3), torch.zeros(n, dtype=torch.long)
    for index, view_id in enumerate(ids):
        keep = visible[:, index]
        if not keep.any():
            continue
        geo, valid, _ = unproject(rpcs[view_id], obs[keep, index], nominal_height, matrices[view_id], tolerance=.01)
        points[keep] += torch.where(valid[:, None], frame.from_geodetic(geo), 0.)
        hits[keep] += valid.long()
    points /= hits.clamp_min(1)[:, None]

    # 0 running, 1 converged, 2 initialization, 3 projection, 4 rank, 5 iteration limit.
    status = torch.zeros(n, dtype=torch.long)
    status[(hits == 0) | (visible.sum(1) < 2)] = 2
    damping = obs.new_full((n,), 1e-3)
    conditioning = obs.new_zeros(n)
    iterations = torch.zeros(n, dtype=torch.long)
    eye = torch.eye(3, dtype=torch.double)
    for _ in range(max_iterations):
        active = status == 0
        if not active.any():
            break
        iterations += active.long()
        predicted, valid, jac = _projections(points, frame, rpcs, matrices, jacobian=True)
        status[active & ~(valid | ~visible).all(1)] = 3
        mask = visible & valid
        residual = torch.where(mask[..., None], predicted-obs, 0.).reshape(n, -1)
        design = torch.where(mask[..., None, None], jac, 0.).reshape(n, -1, 3)
        singular = torch.linalg.svdvals(design)
        ratio = singular[:, -1] / singular[:, 0].clamp_min(1e-12)
        conditioning[status == 0] = ratio[status == 0]
        status[(status == 0) & (ratio < min_condition)] = 4
        hessian = design.transpose(-1, -2) @ design
        gradient = (design.transpose(-1, -2) @ residual[..., None])[..., 0]
        diagonal = hessian.diagonal(dim1=-1, dim2=-2).clamp_min(1e-8)
        stationarity = (gradient.abs() / diagonal.sqrt()).amax(-1)
        status[(status == 0) & (stationarity <= 1e-5)] = 1
        active = status == 0
        if not active.any():
            break
        normal = hessian + torch.diag_embed(damping[:, None] * diagonal)
        normal = torch.where(active[:, None, None], normal, eye)
        step, solve_info = torch.linalg.solve_ex(normal, -gradient[..., None])
        step = step[..., 0]
        status[active & ((solve_info != 0) | ~step.isfinite().all(-1))] = 3
        active = status == 0
        step = step * (100. / step.norm(dim=-1).clamp_min(1e-8)).clamp(max=1.)[:, None]
        candidate = points + torch.where(active[:, None], step, 0.)
        trial, trial_valid = _projections(candidate, frame, rpcs, matrices)
        trial_residual = torch.where(visible[..., None], trial-obs, 0.)
        cost = residual.square().sum(-1)
        trial_cost = trial_residual.square().sum((1, 2))
        accept = active & (trial_valid | ~visible).all(1) & (trial_cost <= cost)
        points = torch.where(accept[:, None], candidate, points)
        damping = torch.where(active, torch.where(accept, damping*.3, damping*10.), damping).clamp(1e-9, 1e9)
    status[status == 0] = 5
    predicted, valid = _projections(points, frame, rpcs, matrices)
    status[(status == 1) & ~(valid | ~visible).all(1)] = 3
    good = status == 1
    labels = ("running", "ok", "initialization_failed", "invalid_projection", "weak_geometry", "iteration_limit")
    return Intersection(torch.where(good[:, None], points, torch.nan),
                        torch.where((good[:, None] & visible)[..., None], predicted, torch.nan),
                        tuple(labels[int(s)] for s in status), iterations, conditioning)
