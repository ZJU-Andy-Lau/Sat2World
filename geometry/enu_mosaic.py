"""Transform local predictions into a common ENU frame, preserving source-pixel identity."""
from collections import Counter
import math

import numpy as np
import torch
from torch.nn import functional as F

from engine.enu_ddp import amp_context
from geometry.enu_rpc import ENUFrame
from geometry.full_frame_affine import restrict
from geometry.phase1_geometry import SIZE, apply_pixel_transform


def frame_transform(local, scene):
    return scene.rotation @ local.rotation.T, scene.rotation @ (local.center_ecef - scene.center_ecef)


def rotate_quats(rotation, q):
    # Nearby ENU frames have relative rotations much smaller than pi.
    w = .5 * torch.sqrt(1 + rotation.trace())
    if w < 1e-6:
        raise ValueError("ENU frames too far apart")
    v = (rotation-rotation.T)[[2, 0, 1], [1, 2, 0]] / (4*w)
    v = v.expand_as(q[:, 1:])
    a, b = q[:, :1], q[:, 1:]
    return F.normalize(torch.cat((w*a-(v*b).sum(-1, keepdim=True),
                                  w*b+a*v+torch.linalg.cross(v, b)), -1), dim=-1)


def feather(window, hw, device):
    def axis(start, dim):
        d = torch.arange(SIZE, device=device, dtype=torch.float32)
        a = .001+.999*torch.sin(d.clamp(max=128)*(math.pi/256)).square()
        return (a if start else torch.ones_like(a)) * (a.flip(0) if start+SIZE < dim else 1)
    return axis(window[0], hw[0])[:, None]*axis(window[1], hw[1])[None, :]


def window_predictions(model, cfg, gaussian, saved, group, corrections, scene, device, precision, *, include_attributes=True):
    geometry = model.geometry if gaussian else model
    matrices = torch.stack([restrict(torch.from_numpy(corrections[i]), win)
                            for i, win in zip(group["ids"], group["windows"])]).to(device)
    inputs = {"image_masks": saved["masks"].to(device)[None]}
    up, offset = saved["up"].to(device), saved["offset"].to(device)
    opts = dict(cfg["stage4"]) if gaussian else {}
    features = {}
    if gaussian:
        inputs["images"] = saved["rgb"].to(device)[None]
        for name in ("multiview_tokens", "features", "local_rgb_features"):
            if name in saved:
                features[name] = saved[name].to(device)

    def project(side):
        if gaussian:
            with amp_context(device, precision):
                height, xy = model.gaussian_coordinates(
                    inputs, up, offset, opts, side=side, features=features.get("features"),
                )
        else:
            fields = torch.cat((up[:, None], offset.movedim(-1, 1)), 1)
            fields = F.interpolate(fields, (side, side), mode="bilinear", align_corners=False)
            height, xy = fields[:, 0], fields[:, 1:].movedim(1, -1)
        return geometry.project_dense_surface(
            inputs, saved["cameras"], height, xy, matrices, return_rpc_surface=True,
        )
    full = project(SIZE)
    rotation, shift = frame_transform(ENUFrame.at(group["origin"]), scene)
    rotation, shift = rotation.to(full["points"]), shift.to(full["points"])
    attrs = None
    if gaussian and include_attributes:
        # Use every valid native pixel for current multiview heads. Do density compensation
        # once, after deduplication. Older low-resolution heads keep their native lattice.
        side = SIZE if model.multiview_decoder is not None else up.shape[-1]
        opts.update(max_gaussians=None, voxel_m=0., opacity_reference_budget=None)
        if model.multiview_decoder is not None:
            opts["prediction_side"] = side
        surface = full if side == SIZE else project(side)
        surface.update(features)
        valid = surface["valid" if opts["center"] == "final" else "rpc_valid"]
        with amp_context(device, precision):
            field, _ = model.predict_field(inputs, surface, range(len(valid)), opts)
        if not all(x.isfinite().all() for x in field.values()):
            raise ValueError("nonfinite Gaussian prediction")
        attrs = up.new_zeros((*full["valid"].shape, 11))
        v, r, c = valid.nonzero(as_tuple=True)
        stride = SIZE//side
        attrs[v, r*stride+stride//2, c*stride+stride//2] = torch.cat((
            field["scales"], rotate_quats(rotation, field["quats"]), field["alpha"][:, None], field["rgb"]), -1)
    xyz = full["points"] @ rotation.T + shift
    ray = full["rpc_points"] @ rotation.T + shift
    return xyz, ray, full["valid"], attrs


def corrected_overlap(cameras, group, corrections):
    from shapely.geometry import Polygon
    from dataset.enu_epoch_dataset import _perimeter, footprint_iou
    from dataset.phase1_dataset import UnusableCrop

    edge = _perimeter(-.5, -.5, SIZE-.5, SIZE-.5)
    shapes = []
    for camera, i, win in zip(cameras, group["ids"], group["windows"], strict=True):
        local = restrict(torch.from_numpy(corrections[i]), win)
        xyz, ok, _ = camera.unproject_at_up(edge, edge.new_zeros(()), local)
        if not ok.all():
            raise UnusableCrop("invalid corrected footprint")
        shapes.append(Polygon(xyz[:, :2].numpy()))
    return footprint_iou(shapes)


def merge_windows(model, cfg, gaussian, groups, views, corrections, frame, device, precision, cache, *, export_window=None):
    # Two-pass bounded-influence fusion. The best interior prediction anchors the
    # surface layer so opposing sides of a roof step never average into midair.
    work = {}
    from dataset.phase1_dataset import UnusableCrop
    multiplicity = Counter()
    threshold = cfg["data"]["min_footprint_iou"]
    for i, view in views.items():
        h, w = view.full_hw
        work[i] = dict(score=np.zeros((h, w), np.float32), anchor=np.zeros((h, w, 3), np.float32),
                       total=np.zeros((h, w, 8), np.float32), count=np.zeros((h, w), np.uint16),
                       attrs=np.zeros((h, w, 11), np.float32) if gaussian else None)
    for k, g in enumerate(groups):
        saved = torch.load(cache/g["cache"], map_location="cpu", weights_only=False)
        try:
            g["corrected_iou"] = corrected_overlap(saved["cameras"], g, corrections)
            if g["corrected_iou"] < threshold:
                raise UnusableCrop("corrected footprint below threshold")
        except UnusableCrop as error:
            g["failure"] = str(error)
            if export_window is not None:
                # The neural window exists even if its corrected footprint
                # cannot enter the mosaic. Export its geometry for diagnosis.
                xyz, _, valid, _ = window_predictions(model, cfg, gaussian, saved, g, corrections, frame,
                                                      device, precision, include_attributes=False)
                export_window(g, xyz.cpu(), valid.cpu())
            continue
        multiplicity.update((i, tuple(win)) for i, win in zip(g["ids"], g["windows"]))
        xyz, ray, valid, attrs = window_predictions(model, cfg, gaussian, saved, g, corrections, frame, device, precision)
        for j, (i, win) in enumerate(zip(g["ids"], g["windows"])):
            r, c, h, w = win
            sl = np.s_[r:r+h, c:c+w]
            v = work[i]
            weight = feather(win, views[i].full_hw, device)*valid[j]
            score = weight.cpu().numpy()
            keep = score > v["score"][sl]
            v["score"][sl][keep] = score[keep]
            v["anchor"][sl][keep] = xyz[j].cpu().numpy()[keep]
            if gaussian:
                v["attrs"][sl][keep] = attrs[j].cpu().numpy()[keep]
        # Small disk-backed shards allow a second pass without retaining overlapping point maps.
        torch.save((xyz.cpu(), ray.cpu(), valid.cpu()), cache/(g["cache"]+".points"))
        if k % 10 == 0:
            print(f"[reproject] {k+1}/{len(groups)}", flush=True)

    for g in groups:
        if "failure" in g:
            continue
        path = cache/(g["cache"]+".points")
        xyz, ray, valid = torch.load(path, weights_only=True)
        if export_window is not None:
            export_window(g, xyz, valid)
        for j, (i, win) in enumerate(zip(g["ids"], g["windows"])):
            r, c, h, w = win
            sl = np.s_[r:r+h, c:c+w]
            v = work[i]
            anchor = torch.from_numpy(v["anchor"][sl])
            deviation = (xyz[j]-anchor).norm(dim=-1)
            weight = feather(win, views[i].full_hw, "cpu")*valid[j]/multiplicity[i, tuple(win)]
            weight *= (1-(deviation/2.).square()).clamp_min(0).square()
            vals = torch.cat((xyz[j], ray[j], deviation[..., None].square(), torch.ones_like(weight[..., None])), -1)
            v["total"][sl] += (vals*weight[..., None]).numpy()
            v["count"][sl] += (weight > 0).numpy()
        path.unlink()
    for v in work.values():
        total = v.pop("total")
        total[..., :7] /= np.maximum(total[..., 7:], 1e-12)
        v["xyz"], v["ray"] = total[..., :3].copy(), total[..., 3:6].copy()
        v["spread"] = np.sqrt(total[..., 6])
        v["valid"] = v.pop("score") > 0
        del v["anchor"]
    return work


def check_views(work, cameras, matrices, device):
    """Cross-project into valid source maps, checking depth and pixel round-trip."""
    maps = {i: torch.from_numpy(v["xyz"]).to(device) for i, v in work.items()}
    masks = {i: torch.from_numpy(v["valid"]).to(device) for i, v in work.items()}
    rpcs = {i: cameras[i].to(device) for i in work}
    corrections = {i: torch.from_numpy(matrices[i]).to(device) for i in work}

    def project(i, points):
        p, valid = rpcs[i].project(points)
        return apply_pixel_transform(p, corrections[i]), valid

    for i, v in work.items():
        hits = torch.zeros_like(masks[i], dtype=torch.int16)
        conflicts = torch.zeros_like(hits)
        density = torch.zeros_like(hits)
        reprojection = maps[i].new_full(hits.shape, float("nan"))
        for indices in masks[i].nonzero().split(131072):
            if not len(indices):
                continue
            idx = tuple(indices.T)
            xyz = maps[i][idx]
            p, ok = project(i, xyz)
            reprojection[idx] = (p-indices).norm(dim=-1).float().masked_fill(~ok, float("nan"))
            for j in work:
                if i == j:
                    continue
                rc, good = project(j, xyz)
                r, c = rc.round().long().T
                h, w = masks[j].shape
                good &= (r >= 0) & (r < h) & (c >= 0) & (c < w)
                target = (r.clamp(0, h-1), c.clamp(0, w-1))
                good &= masks[j][target]
                density[idx] += good.short()
                other = maps[j][target]
                back, valid = project(i, other)
                good &= valid
                consistent = good & ((back-indices).norm(dim=1) <= 3.) & ((other-xyz).norm(dim=1) <= 2.)
                hits[idx] += consistent.short()
                # A nearer surface may occlude this point in j; do not vote against it.
                conflicts[idx] += (good & ~consistent & (other[:, 2] <= xyz[:, 2]+2.)).short()
        v.update(hits=hits.cpu().numpy(), conflicts=conflicts.cpu().numpy(),
                 reprojection=reprojection.cpu().numpy(), density=density.cpu().numpy()+1)
        print(f"[consistency] view {i}: {int((hits > 0).sum())} confirmed", flush=True)
