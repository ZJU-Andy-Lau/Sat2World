"""Fixed-height RPC geometry in continuous (row, column) crop pixels."""

from __future__ import annotations

import torch

from geometry.rpc import RPCModelParameterTorch
from geometry.scene_geometry import make_patch_centers


SIZE = 512
PATCH = 16
GRID = SIZE // PATCH


def patch_centers() -> torch.Tensor:
    points, _ = make_patch_centers((SIZE, SIZE), (SIZE, SIZE), (GRID, GRID), device="cpu", dtype=torch.float64)
    return points


def apply_pixel_transform(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def project(
    rpc: RPCModelParameterTorch, geodetic: torch.Tensor, full_to_crop: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project (lat_deg, lon_deg, height_m) and test the unclamped denominators."""
    lat, lon, height = geodetic.double().unbind(-1)
    normalized = (
        (lat - rpc.LAT_OFF) / rpc.LAT_SCALE,
        (lon - rpc.LONG_OFF) / rpc.LONG_SCALE,
        (height - rpc.HEIGHT_OFF) / rpc.HEIGHT_SCALE,
    )
    coeffs = rpc.RPC_PLH_COEF(*normalized)
    line_den = (coeffs * rpc.LDEM).sum(-1)
    samp_den = (coeffs * rpc.SDEM).sum(-1)
    samp, line = rpc.RPC_OBJ2PHOTO(lat, lon, height)
    pixels = apply_pixel_transform(torch.stack((line, samp), dim=-1), full_to_crop)
    valid = pixels.isfinite().all(-1) & geodetic.isfinite().all(-1)
    valid &= (line_den.abs() >= 1e-6) & (samp_den.abs() >= 1e-6)
    valid &= (lat.abs() <= 90) & (lon.abs() <= 180)
    return pixels, valid


def unproject(
    rpc: RPCModelParameterTorch,
    pixels: torch.Tensor,
    height: torch.Tensor,
    full_to_crop: torch.Tensor,
    *,
    tolerance: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the fitted inverse as an initializer, then refine against the direct RPC."""
    full_pixels = apply_pixel_transform(pixels.double(), torch.linalg.inv(full_to_crop))
    height = height.double().expand(pixels.shape[:-1])
    lat, lon = rpc.RPC_PHOTO2OBJ(full_pixels[..., 1], full_pixels[..., 0], height)
    geo = torch.stack((lat, lon, height), dim=-1)
    for _ in range(3):
        projected, valid = project(rpc, geo, full_to_crop)
        residual = pixels - projected
        use = valid & (residual.norm(dim=-1) > tolerance)
        if not bool(use.any()):
            break
        partial = geo[use]
        base = projected[use]
        step = 1e-6
        offsets = partial.new_tensor(((step, 0, 0), (0, step, 0)))
        first, first_ok = project(rpc, partial + offsets[0], full_to_crop)
        second, second_ok = project(rpc, partial + offsets[1], full_to_crop)
        jacobian = torch.stack((first - base, second - base), dim=-1) / step
        well_formed = first_ok & second_ok & jacobian.isfinite().all(dim=(-1, -2))
        jacobian = torch.where(well_formed[:, None, None], jacobian, torch.zeros_like(jacobian))
        transpose = jacobian.transpose(-1, -2)
        damped = transpose @ jacobian + torch.eye(2, dtype=geo.dtype, device=geo.device) * 1e-3
        delta = torch.linalg.solve(damped, (transpose @ residual[use].unsqueeze(-1)).squeeze(-1))
        delta = torch.where(well_formed[:, None], delta.clamp(-1e-3, 1e-3), 0.0)
        geo[use, :2] += delta
    projected, valid = project(rpc, geo, full_to_crop)
    error = (pixels - projected).norm(dim=-1)
    return geo, valid & (error <= tolerance), error


def ecef(geodetic: torch.Tensor) -> torch.Tensor:
    lat, lon, height = geodetic.double().unbind(-1)
    lat, lon = lat.deg2rad(), lon.deg2rad()
    a = 6378137.0
    e2 = 6.6943799901413165e-3
    n = a / (1.0 - e2 * lat.sin().square()).sqrt()
    return torch.stack(((n + height) * lat.cos() * lon.cos(), (n + height) * lat.cos() * lon.sin(),
                        (n * (1.0 - e2) + height) * lat.sin()), dim=-1)


def to_enu(geodetic: torch.Tensor, origin: torch.Tensor) -> torch.Tensor:
    lat, lon = origin[:2].deg2rad()
    zero = torch.zeros_like(lat)
    rotation = torch.stack((
        torch.stack((-lon.sin(), lon.cos(), zero)),
        torch.stack((-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos())),
        torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())),
    ))
    return (ecef(geodetic) - ecef(origin)) @ rotation.T


def raymaps(rpcs, transforms, height_center: float, offsets: torch.Tensor, scale: float):
    points = patch_centers()
    levels = height_center + offsets
    origin, good, _ = unproject(rpcs[0], points.new_full((1, 2), (SIZE - 1) / 2),
                                levels[3], transforms[0])
    if not bool(good[0]):
        raise ValueError("reference crop center cannot be localized at the shared reference height")
    expanded_points = points[:, None, :].expand(-1, 7, -1).reshape(-1, 2)
    absolute = levels.expand(len(points), -1).reshape(-1)
    features, objects, masks, valid_errors = [], [], [], []
    for rpc, transform in zip(rpcs, transforms):
        geo, valid, error = unproject(rpc, expanded_points, absolute, transform)
        normalized = to_enu(geo, origin[0]) / scale
        relative = ((absolute - height_center) / scale)[:, None]
        value = torch.cat((normalized, relative, valid.double()[:, None]), dim=-1)
        features.append(torch.where(valid[:, None], value, 0.0).view(-1, 7, 5).float())
        objects.append(torch.where(valid[:, None], geo, origin).view(-1, 7, 3))
        masks.append(valid.view(-1, 7))
        valid_errors.append(error[valid])
    return torch.stack(features), objects, masks, origin[0], torch.cat(valid_errors)
