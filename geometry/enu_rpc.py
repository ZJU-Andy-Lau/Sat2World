"""Fit and evaluate scene-local RPCs. Object coordinates are (east, north, up) in metres."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from geometry.phase1_geometry import SIZE, apply_pixel_transform, ecef, unproject


# Coefficient order is part of the on-disk format.
EXPONENTS = tuple((degree - b - c, b, c)
                  for degree in range(4) for c in range(degree + 1) for b in range(degree - c + 1))
# Each derivative of a cubic is a quadratic in the first ten basis terms.
# For CPU ray grids, contract the small coefficient table instead of materializing
# an N x 20 x 3 basis Jacobian for every Newton iteration.
_QUADRATIC = EXPONENTS[:10]
_DERIVATIVE_INDEX = torch.tensor([
    [EXPONENTS.index(tuple(power + (i == axis) for i, power in enumerate(term))) for term in _QUADRATIC]
    for axis in range(3)
])
_DERIVATIVE_FACTOR = torch.tensor([[term[axis] + 1 for term in _QUADRATIC] for axis in range(3)])


FIT_VERSION = 2


class RPCFitError(ValueError):
    pass


@dataclass(frozen=True)
class ENUFrame:
    origin: torch.Tensor
    center_ecef: torch.Tensor
    rotation: torch.Tensor

    @classmethod
    def at(cls, origin):
        origin = torch.as_tensor(origin, dtype=torch.float64)
        lat, lon = origin[:2].deg2rad()
        sl, cl, so, co = lat.sin(), lat.cos(), lon.sin(), lon.cos()
        zeros = torch.zeros_like(lat)
        rotation = torch.stack((-so, co, zeros, -sl*co, -sl*so, cl, cl*co, cl*so, sl)).view(3, 3)
        return cls(origin, ecef(origin), rotation)

    def from_geodetic(self, points):
        return (ecef(points) - self.center_ecef) @ self.rotation.T

    def to_ecef(self, points):
        return points.double() @ self.rotation + self.center_ecef

    def to_geodetic(self, points):
        x, y, z = self.to_ecef(points).unbind(-1)
        radius = torch.hypot(x, y)
        a, e2 = 6378137.0, 6.6943799901413165e-3
        lat = torch.atan2(z, radius*(1-e2))
        for _ in range(6):
            normal = a/(1-e2*lat.sin().square()).sqrt()
            lat = torch.atan2(z+e2*normal*lat.sin(), radius)
        height = radius*lat.cos()+z*lat.sin()-a*(1-e2*lat.sin().square()).sqrt()
        return torch.stack((lat.rad2deg(), torch.atan2(y, x).rad2deg(), height), -1)


def _basis(x, derivatives=False):
    x, y, z = x.unbind(-1)
    powers = [(torch.ones_like(t), t, t.square(), t.square()*t) for t in (x, y, z)]
    a, b, c = powers
    values = torch.stack([a[i]*b[j]*c[k] for i, j, k in EXPONENTS], dim=-1)
    if not derivatives:
        return values
    gradient = torch.stack([
        torch.stack([i*a[max(i-1, 0)]*b[j]*c[k] for i, j, k in EXPONENTS], -1),
        torch.stack([a[i]*j*b[max(j-1, 0)]*c[k] for i, j, k in EXPONENTS], -1),
        torch.stack([a[i]*b[j]*k*c[max(k-1, 0)] for i, j, k in EXPONENTS], -1),
    ], dim=-1)
    return values, gradient


def _evaluate(x, coefficients, derivatives=False):
    compact = derivatives and x.device.type == "cpu"
    basis = _basis(x, derivatives and not compact)
    values, gradient = basis if derivatives and not compact else (basis, None)
    numerator, denominator = coefficients.unbind(-2)
    num, den = values @ numerator.T, values @ denominator.T
    regular = (den > 0.05).all(-1) & den.isfinite().all(-1)
    safe = torch.where(regular[..., None], den, 1.0)
    result = num / safe
    valid = regular & result.isfinite().all(-1)
    if derivatives:
        if compact:
            derived = coefficients[..., _DERIVATIVE_INDEX] * _DERIVATIVE_FACTOR
            evaluated = values[..., :10] @ derived.flatten(0, 2).T
            dnum, dden = evaluated.unflatten(-1, (*coefficients.shape[:2], 3)).unbind(-2)
        else:
            dnum, dden = numerator @ gradient, denominator @ gradient
        jacobian = (dnum - result[..., None] * dden) / safe[..., None]
        return result, valid, jacobian
    return result, valid


@dataclass(frozen=True)
class ENURPC:
    world_center: torch.Tensor
    world_scale: torch.Tensor
    image_center: torch.Tensor
    image_scale: torch.Tensor
    forward: torch.Tensor
    inverse_seed: torch.Tensor
    up_min: float
    up_max: float

    def to(self, device):
        return ENURPC(**{name: val.to(device) if torch.is_tensor(val) else val
                         for name, val in vars(self).items()})

    def project(self, xyz, *, jacobian=False):
        xyz = xyz.double()
        normalized = (xyz - self.world_center) / self.world_scale
        output = _evaluate(normalized, self.forward, jacobian)
        value, valid = output[:2]
        valid = valid & normalized.isfinite().all(-1)
        valid = valid & (normalized[..., :2].abs() <= 1.25).all(-1)
        valid = valid & (xyz[..., 2] >= self.up_min - 1e-6) & (xyz[..., 2] <= self.up_max + 1e-6)
        pixel = value*self.image_scale + self.image_center
        if jacobian:
            return pixel, valid, output[2]*self.image_scale[:, None]/self.world_scale
        return pixel, valid

    def unproject_at_up(self, pixels, up, *, iterations=2, jacobian=False):
        pixels, up = pixels.double(), up.double()
        up = up.expand(pixels.shape[:-1])
        norm_pixels = (pixels - self.image_center) / self.image_scale
        seed_inputs = torch.cat((norm_pixels, ((up-self.world_center[2])/self.world_scale[2])[..., None]), -1)
        en, good = _evaluate(seed_inputs, self.inverse_seed)
        en = en*self.world_scale[:2] + self.world_center[:2]
        for _ in range(iterations):
            xyz = torch.cat((en, up[..., None]), -1)
            projected, ok, gradient = self.project(xyz, jacobian=True)
            solution, usable = _solve2(gradient[..., :2], pixels - projected)
            good = good & ok & usable
            en = en + torch.where(good[..., None], solution.clamp(-20.0, 20.0), 0.0)
        xyz = torch.cat((en, up[..., None]), -1)
        final = self.project(xyz, jacobian=jacobian)
        projected, ok = final[:2]
        error = (projected-pixels).norm(dim=-1)
        good = good & ok & error.isfinite() & (error <= 0.05)
        if jacobian:
            gradient = final[2]
            inv, usable = _inverse2(gradient[..., :2])
            return xyz, good & usable, error, inv, -(inv @ gradient[..., 2:])[..., 0]
        return xyz, good, error


def _inverse2(a):
    x, y = a[..., 0, 0], a[..., 0, 1]
    z, w = a[..., 1, 0], a[..., 1, 1]
    det = x*w-y*z
    ok = a.isfinite().all(dim=(-2, -1)) & (det.abs() > 1e-10)
    safe = torch.where(ok, det, 1.0)
    inv = torch.stack((w, -y, -z, x), -1).reshape(a.shape) / safe[..., None, None]
    return torch.where(ok[..., None, None], inv, 0.0), ok


def _solve2(a, b):
    inv, ok = _inverse2(a)
    return (inv @ b[..., None])[..., 0], ok


@dataclass(frozen=True)
class CropCamera:
    rpc: ENURPC
    full_to_crop: torch.Tensor

    def to(self, device):
        return CropCamera(self.rpc.to(device), self.full_to_crop.to(device))

    def project(self, xyz, correction=None):
        pixel, valid = self.rpc.project(xyz)
        pixel = apply_pixel_transform(pixel, self.full_to_crop)
        if correction is not None:
            pixel = apply_pixel_transform(pixel, correction)
        return pixel, valid

    def unproject_at_up(self, pixel, up, correction=None, *, jacobian=False):
        transform = self.full_to_crop if correction is None else correction @ self.full_to_crop
        inverse = torch.linalg.inv(transform)
        full = apply_pixel_transform(pixel.double(), inverse)
        local = self.rpc.unproject_at_up(full, up, jacobian=jacobian)
        if jacobian:
            xyz, good, error, en_full, en_up = local
            return xyz, good, error, en_full @ inverse[:2, :2], en_up
        return local


def dense_pixel_grid(side, *, device=None, continuous=False):
    """Pixel coordinates of a regular decoder lattice."""
    axis = (torch.arange(side, dtype=torch.float64, device=device)+.5)*(SIZE/side)-.5
    if not continuous:
        axis = axis.round()
    row, column = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((row.flatten(), column.flatten()), -1)


def legacy_at_up(rpc, frame, pixels, up):
    """Generate controls at constant ENU Up with the original RPC's height parameter."""
    pixels, up = pixels.double(), up.double().expand(pixels.shape[:-1])
    height = frame.origin[2] + up
    identity = torch.eye(3, dtype=torch.float64)
    for _ in range(4):
        geodetic, ok, _ = unproject(rpc, pixels, height, identity, tolerance=0.003)
        xyz = frame.from_geodetic(geodetic)
        residual = up - xyz[..., 2]
        if bool((residual[ok].abs() <= 1e-4).all()):
            break
        height = height + torch.where(ok, residual, 0.0)
    return xyz, ok & (residual.abs() <= 1e-3)


def _fit(inputs, targets):
    features = _basis(inputs)
    n = features.shape[-1]
    ridge = features.new_full((2*n-1,), 1e-8)
    ridge[n:] = 1e-2
    penalty = torch.diag(ridge)
    fitted = []
    for target in targets.T:
        matrix = torch.cat((features, -target[:, None]*features[:, 1:]), -1)
        params = torch.linalg.lstsq(torch.cat((matrix, penalty)),
                                   torch.cat((target, target.new_zeros(2*n-1))),
                                   driver="gelsd").solution
        fitted.append(torch.stack((params[:n], torch.cat((target.new_ones(1), params[n:])))))
    return torch.stack(fitted)


def _grid(hw, size, up_range, layers, *, midpoints=False):
    axes = [torch.linspace(0, side-1, size, dtype=torch.float64) for side in hw]
    axes.append(torch.linspace(*up_range, layers, dtype=torch.float64))
    if midpoints:
        axes = [(axis[:-1]+axis[1:])/2 for axis in axes]
    row, col, up = torch.meshgrid(*axes, indexing="ij")
    return torch.stack((row.flatten(), col.flatten()), -1), up.flatten()


def fit_enu_rpc(rpc, frame, hw, config, *, pixel_origin=(0, 0), pixel_affine=None):
    """Fit in the window's observed pixel frame, optionally after a crop-local affine."""
    up_range = tuple(config["up_range_m"])
    p, u = _grid(hw, config["grid"], up_range, config["levels"])
    origin = p.new_tensor(pixel_origin)
    inverse_affine = torch.linalg.inv(pixel_affine) if pixel_affine is not None else None
    controls = p if inverse_affine is None else apply_pixel_transform(p, inverse_affine)
    x, ok = legacy_at_up(rpc, frame, controls + origin, u)
    if float(ok.double().mean()) < 0.99:
        raise RPCFitError("insufficient valid original RPC controls")
    x, p, u = x[ok], p[ok], u[ok]
    wc = (x.amin(0)+x.amax(0))/2
    ws = (x.amax(0)-x.amin(0))/2
    center = (torch.tensor(hw, dtype=torch.float64)-1)/2
    norm_x, norm_p = (x-wc)/ws, (p-center)/center
    forward = _fit(norm_x, norm_p)
    inverse = _fit(torch.cat((norm_p, ((u-wc[2])/ws[2])[:, None]), -1), norm_x[:, :2])
    camera = ENURPC(wc, ws, center, center, forward, inverse, *up_range)
    # Mid-layer and mid-cell controls are independent. Add held-out samples on all four image edges.
    hold, heights = _grid(hw, min(config["grid"], 17), up_range, min(config["levels"], 13), midpoints=True)
    edge_axis = torch.linspace(0, 1, 19, dtype=torch.float64)[1::2]
    rr, cc = hw[0]-1, hw[1]-1
    edge = torch.cat([torch.stack((torch.full_like(edge_axis, r), edge_axis*cc), -1) for r in (0, rr)]
                     + [torch.stack((edge_axis*rr, torch.full_like(edge_axis, c)), -1) for c in (0, cc)])
    edge_up = torch.linspace(*up_range, 10, dtype=torch.float64)
    hold = torch.cat((hold, edge.repeat_interleave(len(edge_up), 0)))
    heights = torch.cat((heights, edge_up.repeat(len(edge))))
    held_controls = hold if inverse_affine is None else apply_pixel_transform(hold, inverse_affine)
    xyz, valid = legacy_at_up(rpc, frame, held_controls + origin, heights)
    predictions, forward_valid = camera.project(xyz)
    recovered, inverse_valid, roundtrip = camera.unproject_at_up(hold, heights)
    mask = valid & forward_valid & inverse_valid
    if float(mask.double().mean()) < 0.99:
        raise RPCFitError("ENU RPC failed on more than 1% of held-out controls")
    errors = (predictions-hold).norm(dim=-1)[mask]
    meter = (recovered[..., :2]-xyz[..., :2]).norm(dim=-1)[mask]
    prob = errors.new_tensor([0.95, 0.99])
    p95, p99 = errors.quantile(prob).tolist()
    report = {"p95_px": p95, "p99_px": p99, "max_px": float(errors.max()),
              "inverse_p95_m": float(meter.quantile(.95)), "inverse_max_m": float(meter.max()),
              "roundtrip_max_px": float(roundtrip[mask].max()), "controls": len(x),
              "held_out": len(hold), "held_out_valid": int(mask.sum())}
    limits = config["limits_px"]
    if any(report[key] > limits[key] for key in ("p95_px", "p99_px", "max_px")):
        raise RPCFitError(f"ENU RPC exceeded projection error budget: {report}")
    return camera, report


def load_or_fit(rpc, rpc_file, frame, hw, config, cache_dir):
    digest = hashlib.sha256(Path(rpc_file).read_bytes()).hexdigest()
    identity = [FIT_VERSION, digest, frame.origin.tolist(), list(hw), config]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / f"{key}.pt"
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
    else:
        model, report = fit_enu_rpc(rpc, frame, hw, config)
        saved = {"model": vars(model), "report": report}
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            torch.save(saved, temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return ENURPC(**saved["model"]), {**saved["report"], "key": key, "file": str(Path(rpc_file).resolve())}
