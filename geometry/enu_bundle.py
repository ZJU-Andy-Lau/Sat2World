"""Two-step differentiable ENU adjustment with pixel-space affine camera variables."""

from __future__ import annotations

import torch

from geometry.phase1_geometry import SIZE, apply_pixel_transform


def pixel_affine(parameters):
    """Parameters are row/column translation followed by four preconditioned linear terms."""
    parameters = parameters.double()
    half = SIZE/2
    center = (SIZE-1)/2
    linear = parameters[..., 2:].reshape(*parameters.shape[:-1], 2, 2)/half
    eye = torch.eye(2, dtype=parameters.dtype, device=parameters.device)
    shift = parameters[..., :2] - center*linear.sum(-1)
    top = torch.cat((linear+eye, shift[..., None]), -1)
    bottom = top.new_tensor((0., 0., 1.)).expand(*top.shape[:-2], 1, -1)
    return torch.cat((top, bottom), -2)



def affine_control_grid(reference, side=5):
    axis = torch.linspace(0, SIZE-1, side, dtype=reference.dtype, device=reference.device)
    line, sample = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((line.flatten(), sample.flatten()), -1)


def affine_displacements(matrices, side=5):
    pixels = affine_control_grid(matrices, side)
    return (pixels @ matrices[..., :2, :2].transpose(-1, -2) + matrices[..., None, :2, 2]) - pixels


def limit_affine(params, maximum_px):
    extent = affine_displacements(pixel_affine(params), side=2).norm(dim=-1).amax(-1, keepdim=True)
    factor = (maximum_px/extent.clamp_min(1e-8)).clamp(max=1)
    return params * factor.to(params)



def points_in_reference_gauge(clean_reference, initial_reference, points):
    """Preserve Up and the observed reference pixel under an identity reference correction."""
    reference_pixels, projected = clean_reference.project(points)
    shifted, inverted, _ = initial_reference.unproject_at_up(reference_pixels, points[..., 2])
    return shifted, projected & inverted


def fit_pixel_affine(initial, observed):
    """Fit a six-parameter pixel correction on finite, non-collinear control points."""
    if initial.shape[0] < 3:
        return None
    centered = (initial-(SIZE-1)/2)/(SIZE/2)
    basis = torch.cat((torch.ones_like(centered[:, :1]), centered), dim=-1)
    if torch.linalg.svdvals(basis)[-1] <= 1e-6:
        return None
    offsets = torch.linalg.lstsq(basis, observed-initial).solution
    return pixel_affine(torch.cat((offsets[0], offsets[1:].T.flatten())))


def _affine_basis(pixels):
    row, col = ((pixels-(SIZE-1)/2)/(SIZE/2)).unbind(-1)
    one, zero = torch.ones_like(row), torch.zeros_like(row)
    return torch.stack((torch.stack((one, zero, row, col, zero, zero), -1),
                        torch.stack((zero, one, zero, zero, row, col), -1)), -2)


def observation_terms(cameras, params, points, observations, observed):
    """Residual r=(E,N)-Q(pixel,U); Jacobians w.r.t. image affine and ENU point."""
    affines = pixel_affine(params)
    residuals, camera_j, point_j, masks, covariance = [], [], [], [], []
    eye = torch.eye(2, dtype=points.dtype, device=points.device).expand(len(points), -1, -1)
    for camera, affine, pixels, visible in zip(cameras, affines, observations, observed):
        visible = visible & pixels.isfinite().all(-1)
        safe_pixels = torch.where(visible[..., None], pixels, 0.0)
        xyz, valid, _, pixel_j, up_j = camera.unproject_at_up(safe_pixels, points[:, 2], affine, jacobian=True)
        valid = visible & valid
        # Invalid rays contribute neither values nor non-finite Jacobians to the systems.
        xy = torch.where(valid[:, None], xyz[:, :2], points[:, :2])
        pixel_j = torch.where(valid[:, None, None], pixel_j, 0.0)
        up_j = torch.where(valid[:, None], up_j, 0.0)
        residuals.append(points[:, :2] - xy)
        corrected_to_initial = apply_pixel_transform(safe_pixels, torch.linalg.inv(affine))
        camera_j.append(pixel_j @ _affine_basis(corrected_to_initial))
        point_j.append(torch.cat((eye, -up_j[..., None]), -1))
        covariance.append(pixel_j @ pixel_j.transpose(-1, -2) + 0.04*eye)
        masks.append(valid)
    return tuple(torch.stack(values) for values in (residuals, camera_j, point_j, masks, covariance))


def _limit_step(delta, maximum):
    size = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return delta * (maximum/size).clamp(max=1.0)


def adjust_enu(cameras, initial_params, initial_points, observations, observed, weights, config,
               *, control_xyz=None, control_weight=None, validation_observed=None):
    """Eliminate point blocks and hold the reference at its initial affine estimate."""
    params, points = initial_params.double(), initial_points.double()
    observations, weights = observations.double(), weights.double()
    initial_params, initial_points = params, points
    if control_xyz is None:
        control_xyz = initial_points.detach()
        control_weight = points.new_zeros(len(points))
    eq = observation_terms(cameras, params, points, observations, observed)
    initial_r = eq[0]
    validation_eq = None
    if validation_observed is not None:
        with torch.no_grad():
            validation_eq = observation_terms(cameras, params, initial_points, observations, validation_observed)
    record = []
    n_cameras = len(cameras)-1
    diag_cam = torch.eye(6, dtype=points.dtype, device=points.device)
    diag_point = torch.eye(3, dtype=points.dtype, device=points.device)
    for _ in range(2):
        r, jc, jp, valid, covariance = eq
        # The reference stays fixed at its head estimate. Drop weak-parallax tracks.
        count = valid.sum(dim=0)
        mean_up_j = (jp[..., 2]*valid[..., None]).sum(0)/count.clamp_min(1)[:, None]
        spread = ((jp[..., 2]-mean_up_j).norm(dim=-1)*valid).amax(0)
        usable = valid & ((count >= 2) & (spread > 0.015))[None]
        if int((usable.sum(0) >= 2).sum()) < 4:
            record.append({"accepted": False, "reason": "insufficient_parallax"})
            continue
        robust = (2.0/r.detach().norm(dim=-1).clamp_min(2.0)).sqrt()
        scale = usable * weights.detach().clamp_min(0).sqrt() * robust
        chol = torch.linalg.cholesky(covariance.detach())

        def whiten(matrix):
            return torch.linalg.solve_triangular(chol, matrix, upper=False)*scale[..., None, None]

        rc, ac, bp = whiten(r[..., None])[..., 0], whiten(jc), whiten(jp)
        hc_blocks = torch.einsum("vkij,vkil->vjl", ac[1:], ac[1:]) + (
            config["damping"]+config["affine_prior"])*diag_cam
        hp = torch.einsum("vkij,vkil->kjl", bp, bp) + (
            config["damping"]+config["point_prior"]+control_weight[:, None, None])*diag_point
        cross = torch.einsum("vkij,vkil->kvjl", ac[1:], bp[1:]).reshape(len(points), 6*n_cameras, 3)
        gc = torch.einsum("vkij,vki->vj", ac[1:], rc[1:]) + config["affine_prior"]*(params[1:]-initial_params[1:])
        gp = (torch.einsum("vkij,vki->kj", bp, rc) + config["point_prior"]*(points-initial_points)
              + control_weight[:, None]*(points-control_xyz))
        inverse_cross = torch.linalg.solve(hp, cross.transpose(1, 2))
        inverse_gp = torch.linalg.solve(hp, gp[..., None])
        schur = torch.block_diag(*hc_blocks.unbind(0)) - (cross @ inverse_cross).sum(0)
        rhs = -gc.flatten() + (cross @ inverse_gp).sum(0).flatten()
        dc = torch.linalg.solve(schur, rhs)
        dp = -torch.linalg.solve(hp, gp[..., None] + cross.transpose(1, 2) @ dc[:, None])[..., 0]
        dc = _limit_step(dc.view(n_cameras, 6), config["max_step_px"])
        dp = _limit_step(dp, config["max_step_m"])
        candidate_params = torch.cat((params[:1], params[1:]+dc), 0)
        if validation_eq is not None:
            candidate_params = initial_params + limit_affine(
                candidate_params-initial_params, config["bundle_delta_limit_px"],
            )
        candidate_points = points+dp
        candidate = observation_terms(cameras, candidate_params, candidate_points, observations, observed)
        before = (rc.square().sum() + config["affine_prior"]*(params-initial_params).square().sum()
                  + config["point_prior"]*(points-initial_points).square().sum()
                  + (control_weight[:, None]*(points-control_xyz).square()).sum())
        after = (whiten(candidate[0][..., None]).square().sum()
                 + config["affine_prior"]*(candidate_params-initial_params).square().sum()
                 + config["point_prior"]*(candidate_points-initial_points).square().sum()
                 + (control_weight[:, None]*(candidate_points-control_xyz).square()).sum())
        affine = pixel_affine(candidate_params)
        det = torch.linalg.det(affine[..., :2, :2])
        within_budget = (affine_displacements(affine, side=2).norm(dim=-1) <= config.get("affine_limit_px", float("inf"))).all()
        accept = bool(torch.isfinite(after) & (after <= before) & (det > 0.8).all()
                      & (candidate[3] | ~usable).all() & within_budget)
        reason = "improved" if accept else "rejected_step"
        if accept and validation_eq is not None:
            with torch.no_grad():
                check = observation_terms(cameras, candidate_params, initial_points, observations, validation_observed)
                valid_check = validation_eq[3][1:]
                old = validation_eq[0][1:].norm(dim=-1).square()
                new = check[0][1:].norm(dim=-1).square()
                camera_change = ((new-old)*valid_check).sum(-1)
                accept = bool((check[3][1:] | ~valid_check).all() & (camera_change <= 1e-7).all()
                              & (camera_change.sum() < -1e-6))
            reason = "improved" if accept else "holdout_rejected"
            if accept:
                validation_eq = check
        if accept:
            params, points, eq = candidate_params, candidate_points, candidate
        record.append({"accepted": accept, "reason": reason})
    return params, points, initial_r, eq[0], eq[3], record
