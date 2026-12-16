"""Physical Gaussian scale and opacity priors from the source image footprint."""

import torch

from geometry.phase1_geometry import SIZE
from render.enu_gaussians import RPC_FILTER_VARIANCE, physical_camera
from render.rpc_gaussian_renderer import quaternion_to_matrix


def _det2(matrix):
    return matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] * matrix[..., 1, 0]


def _projected_spacing(grid, valid, rc, jacobian, pixel_step):
    """Measure spacing along the decoder lattice in corrected source pixels."""
    side = grid.shape[0]
    center = grid[rc[:, 0], rc[:, 1]]
    offsets = rc.new_tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])
    neighbors = rc[:, None] + offsets
    inside = ((neighbors >= 0) & (neighbors < side)).all(-1)
    row, col = neighbors.clamp(0, side - 1).unbind(-1)
    projected = (grid[row, col] - center[:, None]) @ jacobian.transpose(-1, -2)
    distances = projected.norm(dim=-1) / pixel_step
    good = inside & valid[row, col] & distances.isfinite() & (distances > .25) & (distances < 2.)
    distances, good = distances.unflatten(-1, (2, 2)), good.unflatten(-1, (2, 2))
    mean = torch.where(good, distances, 0.).sum(-1) / good.sum(-1).clamp_min(1)
    return torch.where(good.any(-1), mean, 1.).clamp(.75, 4. / 3.)


@torch.no_grad()
def source_footprints(grid, valid, indices, camera, correction, lattice_count, sigma_px, prior_scale):
    """Build a horizontal covariance prior and a source-cell area ratio for selected centers."""
    side = grid.shape[0]
    camera = physical_camera(camera).to(grid.device)
    crop_linear = (correction.to(camera.full_to_crop) @ camera.full_to_crop)[:2, :2]
    result = []
    with torch.autocast(grid.device.type, enabled=False):
        for selected in indices.split(32768):
            row, col = selected.div(side, rounding_mode="floor"), selected.remainder(side)
            _, good, full_jacobian = camera.rpc.project(grid[row, col], jacobian=True)
            jacobian = (crop_linear @ full_jacobian).float()
            good = good & jacobian.isfinite().all(dim=(-2, -1)) & (_det2(jacobian[..., :2]).abs() > 1e-6)
            jacobian = torch.where(good[:, None, None], jacobian, 0.)
            local = _projected_spacing(grid, valid, torch.stack((row, col), -1), jacobian, SIZE / side)
            cell_area_ratio = local.prod(-1)
            # Invert the horizontal image metric. ENU Up thickness remains a separate axis.
            # Normalize each row by its local sampling step before forming J^T J.
            horizontal = jacobian[..., :2] / local[..., None]
            column_e, column_n = horizontal.unbind(-1)
            a, d = column_e.square().sum(-1), column_n.square().sum(-1)
            b = (column_e * column_n).sum(-1)
            major = (.5 * (a + d + torch.hypot(a - d, 2 * b))).clamp_min(1e-8).sqrt()
            minor = _det2(horizontal).abs().clamp_min(1e-8) / major
            yaw_half = .25 * torch.atan2(2 * b, a - d)
            horizontal_scale = (sigma_px * (SIZE / lattice_count)
                                / torch.stack((major, minor), -1).clamp_min(1e-8)).clamp(.15, 8.)
            up_scale = horizontal_scale.prod(-1).sqrt() * .6
            scales = torch.cat((horizontal_scale, up_scale[:, None]), -1).clamp(.15, 8.)
            scales = torch.where(good[:, None], scales, prior_scale)
            yaw_half = torch.where(good, yaw_half, 0.)
            result.append((scales, yaw_half, jacobian, cell_area_ratio))
    return tuple(torch.cat(parts) for parts in zip(*result, strict=True))


def rotate_about_up(quats, yaw_half):
    """Compose the source-derived yaw with the learned quaternion in its local frame."""
    c, s = yaw_half.cos(), yaw_half.sin()
    w, x, y, z = quats.unbind(-1)
    return torch.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), -1)


def _kernel_area(axes):
    """The source-pixel kernel area up to the common Gaussian integral factor."""
    row, col = axes.unbind(-2)
    a = row.square().sum(-1) + RPC_FILTER_VARIANCE
    d = col.square().sum(-1) + RPC_FILTER_VARIANCE
    b = (row * col).sum(-1)
    return (a * d - b.square()).clamp_min(RPC_FILTER_VARIANCE**2).sqrt()


def footprint_opacity_factor(scales, quats, jacobian, prior_scale, cell_area_ratio):
    """Match local integrated optical thickness to the fixed-scale reference."""
    with torch.autocast(scales.device.type, enabled=False):
        reference_area = _kernel_area(jacobian * prior_scale.clamp(.15, 8.))
        axes = (jacobian @ quaternion_to_matrix(quats)) * scales[:, None]
        return (cell_area_ratio * reference_area / _kernel_area(axes)).clamp(.25, 4.)
