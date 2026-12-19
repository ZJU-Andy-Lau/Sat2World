"""Differentiable splatting in physical ENU for crop-local RPC cameras."""

from dataclasses import dataclass
import fcntl
from functools import cache
import locale
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from geometry.phase1_geometry import SIZE, apply_pixel_transform
from render.rpc2pinhole_camera_fit import RPC2PinholeFitCfg, _fit_pnp, _project_pinhole
from render.rpc_gaussian_renderer import cov3d_from_scale_rotation


RPC_FILTER_VARIANCE = .3


class UnusableRender(ValueError):
    pass


@dataclass
class RenderCamera:
    projection: str
    rpc: object
    correction: torch.Tensor
    fit: dict
    affine: torch.Tensor
    depth_axis: torch.Tensor
    depth_shift: float
    K: torch.Tensor | None = None
    w2c: torch.Tensor | None = None


def physical_camera(camera):
    return getattr(camera, "camera", camera)


def _controls(camera, correction, up_range, side, levels, staggered):
    step = SIZE / side
    axis = (torch.arange(side, dtype=torch.float64, device=correction.device)
            + (.37 if staggered else .5)) * step - .5
    rc = torch.cartesian_prod(axis, axis)
    u = torch.linspace(*up_range, levels + 2, dtype=axis.dtype, device=axis.device)[1:-1]
    rc, u = rc.repeat_interleave(levels, 0), u.repeat(rc.shape[0])
    points, valid, _ = camera.unproject_at_up(rc, u, correction)
    projected, ok = camera.project(points, correction)
    valid = valid & ok & points.isfinite().all(-1) & ((projected - rc).norm(dim=-1) < .1)
    return points[valid], rc[valid].flip(-1), float(valid.float().mean())


def _metrics(prediction, target, coverage):
    error = (prediction - target).norm(dim=-1)
    if not error.numel() or not bool(error.isfinite().all()):
        raise UnusableRender("non-finite camera reprojection")
    return {"fit_p50_px": float(error.median()), "fit_p95_px": float(error.quantile(.95)),
            "fit_max_px": float(error.max()), "fit_control_fraction": coverage}


@torch.no_grad()
def fit_render_camera(camera, correction, up_range, projection, *, p95_px=.75, max_px=2., enforce=True):
    if projection not in {"pinhole", "affine", "rpc"}:
        raise ValueError(f"unknown projection {projection}")
    camera = physical_camera(camera).to("cpu")
    correction = correction.detach().to(device="cpu", dtype=torch.float64)
    xyz, xy, train_coverage = _controls(camera, correction, up_range, 12, 5, False)
    test, expected, test_coverage = _controls(camera, correction, up_range, 11, 6, True)
    coverage = min(train_coverage, test_coverage)
    if len(xyz) < 12 or len(test) < 12 or coverage < .95:
        raise UnusableRender(f"insufficient independent RPC controls ({coverage:.1%})")
    design = torch.cat((xyz, torch.ones_like(xyz[:, :1])), -1)
    solution = torch.linalg.lstsq(design, xy).solution.T.contiguous()
    jac = solution[:, :3]
    depth_axis = torch.linalg.cross(jac[0], jac[1])
    if not bool(depth_axis.isfinite().all()) or float(depth_axis.norm()) < 1e-8:
        raise UnusableRender("rank-deficient camera projection")
    depth_axis = depth_axis / depth_axis.norm()
    if depth_axis[2] > 0:
        depth_axis = -depth_axis
    depth_shift = 100. - float((xyz @ depth_axis).min())
    K, w2c = None, None
    if projection == "rpc":
        predicted = camera.project(test, correction)[0].flip(-1)
    elif projection == "affine":
        predicted = test @ jac.T + solution[:, 3]
    else:
        candidates = []
        for focal in (100_000., 500_000.):
            try:
                intr, rotation, offset, _, _, _ = _fit_pnp(
                    xyz, xy, SIZE, SIZE, RPC2PinholeFitCfg(focal=focal, use_ransac=False),
                )
                observed, depth = _project_pinhole(intr, rotation, offset, xyz.numpy())
                if np.isfinite(observed).all() and (depth > 0).all():
                    score = float(np.linalg.norm(observed - xy.numpy(), axis=-1).mean())
                    candidates.append((score, intr, rotation, offset))
            except (RuntimeError, cv2.error):
                continue
        if not candidates:
            raise UnusableRender("virtual pinhole failed")
        _, intr, rotation, offset = min(candidates, key=lambda item: item[0])
        observed, depth = _project_pinhole(intr, rotation, offset, test.numpy())
        if not (depth > 0).all():
            raise UnusableRender("virtual pinhole rejected negative depth")
        predicted = torch.from_numpy(observed)
        K = torch.from_numpy(intr)
        w2c = torch.eye(4, dtype=torch.float64)
        w2c[:3] = torch.from_numpy(np.concatenate((rotation, offset), axis=1))
    fit = _metrics(predicted, expected, coverage)
    if enforce and (fit["fit_p95_px"] > p95_px or fit["fit_max_px"] > max_px):
        raise UnusableRender(f"{projection} projection exceeds pixel limits: {fit}")
    return RenderCamera(projection, camera, correction, fit, solution, depth_axis, depth_shift, K, w2c)


def given_pinhole(intrinsics, world_to_camera):
    K = torch.as_tensor(intrinsics, dtype=torch.float64)
    w2c = torch.as_tensor(world_to_camera, dtype=torch.float64)
    if K.shape != (3, 3) or w2c.shape != (4, 4):
        raise ValueError("target K and ENU world-to-camera matrices need shapes 3x3 and 4x4")
    rotation = w2c[:3, :3]
    if (not bool(K.isfinite().all() & w2c.isfinite().all())
            or not torch.allclose(K[2], K.new_tensor([0., 0., 1.]))
            or K[1, 0] != 0 or K[0, 1] != 0 or K[0, 0] <= 0 or K[1, 1] <= 0
            or not torch.allclose(w2c[3], w2c.new_tensor([0., 0., 0., 1.]))
            or not torch.allclose(rotation @ rotation.T, torch.eye(3, dtype=w2c.dtype), atol=1e-5)
            or torch.linalg.det(rotation) <= 0):
        raise ValueError("invalid target pinhole intrinsics or rigid ENU camera pose")
    return RenderCamera("pinhole", None, torch.eye(3), {"provided": True}, torch.empty(0),
                        torch.empty(0), 0., K, w2c)


@torch.no_grad()
def low_angle_camera(points, elevation_deg, *, azimuth_deg=135., fov_deg=50.):
    """Look toward the bulk of an ENU field from a downward angle above the horizontal."""
    bounds = torch.quantile(points.float(), points.new_tensor([.02, .98], dtype=torch.float32), dim=0)
    bounds = bounds.to(device="cpu", dtype=torch.float64)
    center, extent = (bounds[0] + bounds[1]) * .5, (bounds[1] - bounds[0]) * .5
    elevation, azimuth = math.radians(elevation_deg), math.radians(azimuth_deg)
    outward = center.new_tensor([math.cos(elevation) * math.sin(azimuth),
                                 math.cos(elevation) * math.cos(azimuth), math.sin(elevation)])
    forward = -outward
    right = torch.linalg.cross(forward, center.new_tensor([0., 0., 1.]))
    right = right / right.norm()
    rotation = torch.stack((right, torch.linalg.cross(forward, right), forward))
    signs = center.new_tensor([-1., 1.])
    corners = torch.cartesian_prod(signs, signs, signs) * extent
    camera_corners = corners @ rotation.T
    tangent = math.tan(math.radians(fov_deg) * .5)
    distance = (camera_corners[:, :2].abs().amax(dim=1) / (.9 * tangent) - camera_corners[:, 2]).max() + 1.
    eye = center + distance * outward
    w2c = torch.eye(4, device=center.device, dtype=center.dtype)
    w2c[:3, :3], w2c[:3, 3] = rotation, -(rotation @ eye)
    f, c = SIZE / (2 * tangent), (SIZE - 1) * .5
    intrinsics = center.new_tensor([[f, 0., c], [0., f, c], [0., 0., 1.]])
    return given_pinhole(intrinsics, w2c)


def _project_field(field, camera, side):
    points = field["means"]
    scale = side / SIZE
    if camera.projection == "rpc":
        rpc = camera.rpc.to(points.device)
        transform = camera.correction.to(points.device) @ rpc.full_to_crop
        rc, valid, jac = rpc.rpc.project(points, jacobian=True)
        xy = apply_pixel_transform(rc, transform).flip(-1).float()
        jac = (transform[:2, :2] @ jac).flip(-2).float()
        valid = valid & xy.isfinite().all(-1) & jac.isfinite().all(dim=(-1, -2))
    else:
        jac = camera.affine[:, :3].to(points)
        xy = points @ jac.T + camera.affine[:, 3].to(points)
        valid = xy.isfinite().all(-1)
    jac = jac * scale
    cov = cov3d_from_scale_rotation(field["scales"], field["quats"])
    cov = jac @ cov @ jac.transpose(-1, -2) + RPC_FILTER_VARIANCE * torch.eye(2, device=points.device)
    xx, xy_cov, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    determinant = (xx * yy - xy_cov.square()).clamp_min(1e-8)
    conics = torch.stack((yy, -xy_cov, xx), -1) / determinant[:, None]
    max_eigen = .5 * (xx + yy + ((xx - yy).square() + 4 * xy_cov.square()).clamp_min(1e-8).sqrt())
    radius = (3.33 * max_eigen.detach().sqrt()).ceil().int()
    # gsplat samples centers at x+0.5 and y+0.5.
    xy = (xy + .5) * scale
    depth = points @ camera.depth_axis.to(points) + camera.depth_shift
    valid = valid & (depth > 0)
    valid &= ((xy + radius[:, None] > 0) & (xy - radius[:, None] < side)).all(-1)
    return xy[valid], conics[valid], radius[valid], depth[valid], valid


@cache
def prepare_gsplat_cuda():
    """Load gsplat once per process, without concurrent edits to its JIT cache."""
    from torch.utils.cpp_extension import _get_build_directory

    build_dir = Path(_get_build_directory("gsplat_cuda", verbose=False))
    # gsplat 1.5.3 may delete its build directory and PyTorch's own lock.
    with (build_dir.parent / ".sat2world-gsplat-cuda.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # PyTorch's JIT versioner reads CUDA sources with the process's default
        # text encoding. gsplat contains UTF-8 source comments, including when
        # a compiled extension already exists in the cache.
        if locale.getpreferredencoding(False).lower() != "utf-8":
            for name in ("C.UTF-8", "C.utf8", "en_US.UTF-8"):
                try:
                    locale.setlocale(locale.LC_CTYPE, name)
                    break
                except locale.Error:
                    continue
            else:
                raise RuntimeError("gsplat JIT needs a UTF-8 text encoding. Restart Python with PYTHONUTF8=1.")
        from gsplat.cuda._backend import _C

        if _C is None:
            raise RuntimeError("gsplat CUDA extension is unavailable. Install a compatible CUDA build "
                               "or configure CUDA_HOME and nvcc in this Python environment.")


def render_gaussians(field, camera, side, *, packed=False, with_surface=False):
    """Render colors and alpha, with alpha-normalized Up/depth for diagnostic output."""
    prepare_gsplat_cuda()
    from gsplat import rasterization
    from gsplat.cuda._wrapper import isect_offset_encode, isect_tiles, rasterize_to_pixels

    points = field["means"].float()
    if not len(points):
        raise UnusableRender("empty Gaussian field")
    field = {name: value.float() for name, value in field.items()}
    with torch.autocast(points.device.type, enabled=False):
        color = field["rgb"]
        if camera.projection == "pinhole":
            K = camera.K.to(points).clone()
            K[:2, 2] += .5
            K[:2] *= side / SIZE
            w2c = camera.w2c.to(points)
            if with_surface:
                depth = (points @ w2c[2, :3] + w2c[2, 3])[:, None]
                color = torch.cat((color, points[:, 2:3], depth), -1)
            image, alpha, _ = rasterization(
                points, field["quats"], field["scales"], field["alpha"], color,
                w2c[None], K[None], side, side, packed=packed, near_plane=.01,
            )
        else:
            xy, conics, radius, depth, valid = _project_field(field, camera, side)
            if not len(xy):
                raise UnusableRender("no Gaussians project to the target")
            color = color[valid]
            if with_surface:
                color = torch.cat((color, points[valid, 2:3], depth[:, None]), -1)
            # The CUDA tile kernel accepts radii on both image axes in gsplat 1.5.
            radii = radius[None, :, None].expand(1, -1, 2).contiguous()
            n = (side + 15) // 16
            _, intersections, indices = isect_tiles(xy.detach()[None], radii, depth.detach()[None], 16, n, n)
            offsets = isect_offset_encode(intersections, 1, n, n)
            image, alpha = rasterize_to_pixels(
                xy[None], conics[None], color[None].contiguous(), field["alpha"][valid][None],
                side, side, 16, offsets, indices,
            )
        result = {"rgb": image[0, ..., :3].permute(2, 0, 1), "alpha": alpha[0, ..., 0]}
        if with_surface:
            up, depth = (image[0, ..., 3:5] / alpha[0].clamp_min(1e-6)).unbind(-1)
            result.update(up=up, depth=depth, surface_valid=result["alpha"] > .05)
        return result
