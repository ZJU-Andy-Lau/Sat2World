"""Deterministic original-pixel groups for large satellite frames. No label construction."""
from itertools import combinations, product
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.nn.functional import avg_pool2d

from dataset.enu_dataset import enu_ray_grid
from dataset.enu_epoch_dataset import _footprint, _reference_origin, _window_at_anchor, footprint_iou
from dataset.io import ViewRecord, _match_dir_name, read_height_tif, read_image_tif
from dataset.phase1_dataset import cached_rpc, UnusableCrop
from geometry.enu_rpc import CropCamera, ENUFrame, fit_enu_rpc
from geometry.phase1_geometry import GRID, PATCH, SIZE


def embedded_rpc(tags):
    keys = ("LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF",
            "LINE_SCALE", "SAMP_SCALE", "LAT_SCALE", "LONG_SCALE", "HEIGHT_SCALE")
    rows = [(key, tags[key]) for key in keys]
    for key in ("LINE_NUM_COEFF", "LINE_DEN_COEFF", "SAMP_NUM_COEFF", "SAMP_DEN_COEFF"):
        values = tags[key].split()
        if len(values) != 20:
            raise ValueError(f"invalid {key}")
        rows.extend((f"{key}_{i+1}", v) for i, v in enumerate(values))
    if not all(np.isfinite(float(v)) for _, v in rows):
        raise ValueError("invalid RPC")
    return "".join(f"{k}: {v}\n" for k, v in rows)


def indexed_directories(root, prefix):
    """Resolve numeric directory IDs, including zero padding and gaps."""
    folders = {}
    for path in Path(root).iterdir():
        if not path.is_dir():
            continue
        index = _match_dir_name(path.name, prefix)
        if index is None:
            continue
        if index in folders:
            raise ValueError(f"duplicate {prefix} ID {index}: {folders[index]} and {path}")
        folders[index] = path
    return dict(sorted(folders.items()))


def read_views(root, scene, out, *, scene_dir=None):
    if scene_dir is None:
        folders = indexed_directories(root, "scene")
        if scene not in folders:
            raise ValueError(f"no scene {scene} under {root}")
        scene_dir = folders[scene]
    views = {}
    for i, p in indexed_directories(scene_dir, "view").items():
        rgb = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".tif", ".tiff")
               and (f.stem.startswith("image_") or "_RGB_" in f.stem.upper())]
        if len(rgb) != 1:
            raise ValueError(f"expected exactly one RGB in {p}")
        rpc = p / f"rpc_{scene}_{i}.txt"
        with rasterio.open(rgb[0]) as src:
            if not rpc.is_file():
                rpc = out / f"embedded_rpc_{i}.txt"
                rpc.write_text(embedded_rpc(src.tags(ns="RPC")))
            views[i] = ViewRecord(scene, i, str(rgb[0]), str(p/f"height_{scene}_{i}.tif"), str(rpc), src.shape)
    return dict(sorted(views.items()))


def starts(length, overlap):
    if not 0 <= overlap < 1 or length < SIZE:
        raise ValueError("invalid window size or overlap")
    stride = max(1, int(SIZE*(1-overlap)))
    last = length-SIZE
    return np.rint(np.linspace(0, last, 1+(last+stride-1)//stride)).astype(int).tolist()


def lattice(view, overlap):
    return product(*(starts(dim, overlap) for dim in view.full_hw))


def height_for(view, window, args):
    if args.height_m is not None:
        return args.height_m
    if args.height_dsm:
        # A georeferenced external DSM in ellipsoidal metres. Query the footprint
        # on a coarse grid, refining the initial RPC-offset search plane once.
        from rasterio.warp import transform
        from geometry.phase1_geometry import unproject
        rpc = cached_rpc(view.rpc_path)
        h = float(rpc.HEIGHT_OFF)
        pixels = torch.cartesian_prod(*(torch.linspace(o, o+s-1, 17, dtype=torch.double)
                                        for o, s in zip(window[:2], window[2:])))
        with rasterio.open(args.height_dsm) as src:
            for _ in range(2):
                geo, good, _ = unproject(rpc, pixels, pixels.new_tensor(h), torch.eye(3, dtype=torch.double))
                x, y = transform("EPSG:4326", src.crs, geo[good, 1].tolist(), geo[good, 0].tolist())
                values = np.ma.array(list(src.sample(zip(x, y), indexes=1, masked=True))).compressed()
                values = values[np.isfinite(values)]
                if not len(values):
                    raise UnusableCrop("external DSM has no valid height")
                h = float(np.quantile(values, .20))
        return h
    height, valid = read_height_tif(view.height_path, window=window)
    values = height[valid.bool()].numpy()
    if not values.size:
        raise UnusableCrop("no valid ground height")
    return float(np.quantile(values, .20))


def propose(views, ref, window, args, threshold, *, forced=None):
    h = height_for(views[ref], window, args)
    frame = ENUFrame.at(_reference_origin(views[ref], window, h))
    wins, shapes = {}, {}
    for i, view in views.items():
        try:
            win = window if i == ref else _window_at_anchor(view, frame.origin[None])
            if forced and i == forced[0]:
                win = forced[1]
            shape = _footprint(view, win, frame)
            if shape.is_valid and shape.area > 0:
                wins[i], shapes[i] = win, shape
        except UnusableCrop:
            continue
    if ref not in wins:
        return []
    pool = [i for i in wins if i != ref and footprint_iou([shapes[ref], shapes[i]]) >= threshold]
    options = []
    for n in range(min(args.source_views, len(pool)+1), 2, -1):
        for other in combinations(pool, n-1):
            if forced and forced[0] not in other:
                continue
            ids = [ref, *other]
            score = footprint_iou([shapes[i] for i in ids])
            if score >= threshold:
                options.append((ids, score))
    selected, used = [], set()
    for _ in range(1 if forced else args.groups_per_window):
        if not options:
            break
        ids, score = max(options, key=lambda a: (len(set(a[0])-used), len(a[0]), a[1]))
        if not set(ids)-used:
            break
        selected.append(dict(ids=ids, windows=[wins[i] for i in ids], iou=score,
                             origin=frame.origin.tolist(), supplement=bool(forced)))
        used.update(ids)
    return selected


def plan_windows(views, args, threshold):
    candidates = [args.reference_view] if args.reference_view is not None else list(views)
    if not set(candidates) <= views.keys() or len(views) < 3:
        raise ValueError("need at least three usable sources including the reference")
    best = None
    reports = {}
    for ref in candidates:
        groups, missed = [], []
        for top, left in lattice(views[ref], args.overlap):
            try:
                found = propose(views, ref, (top, left, SIZE, SIZE), args, threshold)
            except UnusableCrop:
                found = []
            if found:
                groups.extend(found)
            else:
                missed.append((top, left))
        if not groups:
            continue
        positions = len({p["windows"][0] for p in groups})
        quality = (positions/(positions+len(missed)), len(set(i for p in groups for i in p["ids"])),
                   min(p["iou"] for p in groups))
        reports[ref] = dict(score=quality, missed=missed)
        if not best or quality > best[0]:
            best = quality, ref, groups
    if best is None:
        raise ValueError("no valid overlapping groups")
    _, ref, groups = best
    masks = {i: np.zeros(v.full_hw, np.uint16) for i, v in views.items()}

    def mark(p):
        for i, (r, c, h, w) in zip(p["ids"], p["windows"]):
            masks[i][r:r+h, c:c+w] += 1

    for p in groups:
        mark(p)
    base = len(groups)
    before = {i: float((v > 0).mean()) for i, v in masks.items()}
    for i, view in views.items():
        if i == ref:
            continue
        for r, c in lattice(view, args.overlap):
            if len(groups)-base >= args.max_supplements:
                break
            if masks[i][r:r+SIZE, c:c+SIZE].all():
                continue
            window = (r, c, SIZE, SIZE)
            try:
                # Proposal only. Heights are always taken from the reference.
                anchor = _reference_origin(view, window, groups[0]["origin"][2])
                rr, cc = _window_at_anchor(views[ref], anchor[None])[:2]
                for dr, dc in ((0, 0), (-16, 0), (16, 0), (0, -16), (0, 16)):
                    top, left = (min(max(0, x), dim-SIZE) for x, dim in zip((rr+dr, cc+dc), views[ref].full_hw))
                    extra = propose(views, ref, (top, left, SIZE, SIZE), args, threshold, forced=(i, window))
                    if extra:
                        groups.extend(extra)
                        mark(extra[0])
                        break
            except UnusableCrop:
                continue
    return ref, groups, masks, dict(reference_scores=reports, base_groups=base, base_coverage=before,
                                    coverage={i: float((v > 0).mean()) for i, v in masks.items()})


def build_inputs(views, group, cfg, cache):
    frame = ENUFrame.at(group["origin"])
    levels = torch.tensor(cfg["ray_up_m"], dtype=torch.double)
    inputs, cameras, reports = [], [], []
    for i, win in zip(group["ids"], group["windows"]):
        key = (i, tuple(win), tuple(group["origin"]))
        if key not in cache:
            view = views[i]
            rgb, mask = read_image_tif(view.image_path, window=win, return_valid_mask=True)
            patches = avg_pool2d(mask[None].float(), PATCH, PATCH).flatten() >= .75
            if not patches.any() or rgb.min() < 0 or rgb.max() > 1:
                raise UnusableCrop("invalid RGB support or range")
            rpc, report = fit_enu_rpc(cached_rpc(view.rpc_path), frame, win[2:], cfg["fit"], pixel_origin=win[:2])
            cam = CropCamera(rpc, torch.eye(3, dtype=torch.double))
            data = dict(images=rgb, image_masks=mask, patch_masks=patches)
            for prefix, side in (("", GRID), ("fine_", cfg["fine_ray_grid"])):
                ray, valid, _ = enu_ray_grid([cam], levels, side)
                if valid.float().mean() < cfg["min_ray_valid"]:
                    raise UnusableCrop("insufficient rays")
                data[prefix+"raymap"], data[prefix+"ray_valid"] = ray[0], valid[0]
            cache[key] = data, cam, report
        data, cam, report = cache[key]
        inputs.append(data)
        cameras.append(cam)
        reports.append(report)
    return {k: torch.stack([d[k] for d in inputs]) for k in inputs[0]}, cameras, reports
