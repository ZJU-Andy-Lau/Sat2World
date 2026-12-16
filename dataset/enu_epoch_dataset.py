"""Regenerate overlapping, crop-local ENU samples for each training epoch."""

from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from dataset.enu_dataset import _crop_sample, _file_digest, _variant, augment_enu_training_sample
from dataset.io import height_tif_handles, read_height_tif, scan_dataset_root
from dataset.phase1_dataset import UnusableCrop, _height_center, cached_rpc, discover_root, split_scenes
from geometry.enu_rpc import CropCamera, ENUFrame, RPCFitError, fit_enu_rpc, legacy_at_up
from geometry.enu_similarity import augment_enu_coordinates, sample_enu_similarity
from geometry.phase1_geometry import SIZE, project, unproject


DEFAULT_GROUND_HEIGHT_QUANTILE = .20


def _perimeter(top, left, bottom, right, steps=17):
    rows = torch.linspace(top, bottom, steps, dtype=torch.float64)
    cols = torch.linspace(left, right, steps, dtype=torch.float64)
    return torch.cat((
        torch.stack((rows[:1].expand(steps-1), cols[:-1]), -1),
        torch.stack((rows[:-1], cols[-1:].expand(steps-1)), -1),
        torch.stack((rows[-1:].expand(steps-1), cols.flip(0)[:-1]), -1),
        torch.stack((rows.flip(0)[:-1], cols[:1].expand(steps-1)), -1),
    ))


def footprint_iou(polygons):
    """Area shared by all views divided by the area covered by any view."""
    if not all(shape.is_valid and shape.area > 0 for shape in polygons):
        raise UnusableCrop("invalid crop footprint")
    common = polygons[0]
    for shape in polygons[1:]:
        common = common.intersection(shape)
    return common.area / unary_union(polygons).area


def _footprint(view, window, frame):
    top, left, height, width = window
    edge = _perimeter(top-.5, left-.5, top+height-.5, left+width-.5)
    world, valid = legacy_at_up(cached_rpc(view.rpc_path), frame, edge, edge.new_zeros(()))
    if not bool(valid.all()):
        raise UnusableCrop("crop boundary cannot be projected to ENU Up=0")
    return Polygon(world[:, :2].numpy())


def _window_origin_range(view, window, radius):
    top, left = window[:2]
    height, width = view.full_hw
    return (max(0, top - radius), min(height - SIZE, top + radius),
            max(0, left - radius), min(width - SIZE, left + radius))


def _range_footprints(view, limits, frame):
    """The inner window belongs to every crop, and the outer window contains every crop."""
    top_lo, top_hi, left_lo, left_hi = limits
    inner = (top_hi, left_hi, SIZE - (top_hi - top_lo), SIZE - (left_hi - left_lo))
    outer = (top_lo, left_lo, SIZE + (top_hi - top_lo), SIZE + (left_hi - left_lo))
    if min(inner[2:]) <= 0:
        raise UnusableCrop("the crop origin range has no common pixel interior")
    return _footprint(view, inner, frame), _footprint(view, outer, frame)


def _iou_lower_bound(inner, outer):
    if not all(shape.is_valid and shape.area > 0 for shape in (*inner, *outer)):
        raise UnusableCrop("invalid footprint in crop bounds")
    common = inner[0]
    for footprint in inner[1:]:
        common = common.intersection(footprint)
    return common.area / unary_union(outer).area


def _sample_overlapping_windows(views, reference_window, frame, jitter, threshold, rng, *, nominal=None):
    """Sample within per-view origin intervals whose joint IoU is bounded below."""
    if nominal is None:
        centered = [reference_window] + [_window_at_anchor(view, frame.origin[None]) for view in views[1:]]
        footprints = [_footprint(view, window, frame) for view, window in zip(views, centered, strict=True)]
        nominal_iou = footprint_iou(footprints)
    else:
        centered, footprints, nominal_iou = nominal
    if nominal_iou < threshold:
        raise UnusableCrop(f"centered footprint IoU {nominal_iou:.4f}")

    reference = footprints[0]
    radius = jitter
    while radius:
        limits = [_window_origin_range(view, window, radius)
                  for view, window in zip(views[1:], centered[1:], strict=True)]
        try:
            envelopes = [_range_footprints(view, interval, frame)
                         for view, interval in zip(views[1:], limits, strict=True)]
            inner, outer = zip(*envelopes, strict=True)
            guaranteed = _iou_lower_bound((reference, *inner), (reference, *outer))
        except UnusableCrop:
            radius //= 2
            continue
        if guaranteed >= threshold:
            windows = [reference_window] + [
                (int(rng.integers(top_lo, top_hi + 1)), int(rng.integers(left_lo, left_hi + 1)), SIZE, SIZE)
                for top_lo, top_hi, left_lo, left_hi in limits
            ]
            # Recheck the selected geometry since RPC boundaries are discretized as polygons.
            try:
                iou = footprint_iou([reference] + [_footprint(view, window, frame)
                                                  for view, window in zip(views[1:], windows[1:], strict=True)])
            except UnusableCrop:
                radius //= 2
                continue
            if iou >= threshold:
                return windows, iou, radius, guaranteed
        radius //= 2
    if jitter:
        raise UnusableCrop(f"no nonzero crop range certified at centered IoU {nominal_iou:.4f}")
    return centered, nominal_iou, 0, nominal_iou


def _ground_height(height, valid, quantile, elevation_offset):
    """Estimate a ground elevation from the low end of the valid crop heights."""
    height = height.numpy()
    usable = valid.numpy().astype(bool) & np.isfinite(height)
    values = height[usable]
    if not values.size:
        raise UnusableCrop("reference crop has no valid height ground truth")
    return float(np.quantile(values, quantile)) + elevation_offset, values.size


def _reference_origin(view, window, ground_height):
    top, left, height, width = window
    identity = torch.eye(3, dtype=torch.float64)
    center = identity.new_tensor([[top+(height-1)/2, left+(width-1)/2]])
    rpc = cached_rpc(view.rpc_path)
    world, valid, _ = unproject(rpc, center, center.new_tensor(ground_height), identity)
    if not bool(valid[0]):
        raise UnusableCrop("reference crop center cannot define ENU")
    return world[0]


def _candidate_views(scene):
    return tuple(view for view in scene.views if min(view.full_hw) >= SIZE)


def _center_regions(views):
    # This plane only proposes shared crop centers. The sample ENU is built from its final reference window.
    rpcs = [cached_rpc(view.rpc_path) for view in views]
    height = float(np.median([_height_center([rpc]) for rpc in rpcs]))
    identity = torch.eye(3, dtype=torch.float64)
    half = (SIZE-1)/2
    regions = {}
    for view, rpc in zip(views, rpcs):
        h, w = view.full_hw
        # For an image exactly equal to the crop size the allowable center is a single point.
        edge = _perimeter(half-.01, half-.01, h-1-half+.01, w-1-half+.01)
        coordinates, valid, _ = unproject(rpc, edge, identity.new_tensor(height), identity)
        shape = Polygon(coordinates[:, :2].numpy())
        if bool(valid.all()) and shape.is_valid and shape.area > 0:
            regions[view.view_id] = shape
    return height, regions


def _propose_ground_anchor(common, height, rng):
    lower_r, lower_c, upper_r, upper_c = common.bounds
    for _ in range(24):
        lat, lon = rng.uniform((lower_r, lower_c), (upper_r, upper_c))
        if common.covers(Point(lat, lon)):
            break
    else:
        point = common.representative_point()
        lat, lon = point.x, point.y
    return torch.tensor([[lat, lon, height]], dtype=torch.float64)


def _window_at_anchor(view, anchor, offset_rc=(0, 0)):
    identity = torch.eye(3, dtype=torch.float64)
    pixels, valid = project(cached_rpc(view.rpc_path), anchor, identity)
    if not bool(valid[0]):
        raise UnusableCrop("shared anchor cannot be projected into a selected view")
    start = (pixels[0]-(SIZE-1)/2).round().long().tolist()
    top, left = (min(max(value + int(delta), 0), dim - SIZE)
                 for value, delta, dim in zip(start, offset_rc, view.full_hw, strict=True))
    return top, left, SIZE, SIZE


def _prepare_epoch_scene(scene, low, high):
    views = _candidate_views(scene)
    if len(views) >= low:
        height, regions = _center_regions(views)
        views = tuple(view for view in views if view.view_id in regions)
        if len(views) >= low:
            return (scene, views, height, regions, range(low, min(high, len(views)) + 1)), len(views)
    return None, len(views)


class EpochENUSampler:
    def __init__(self, scenes, config, seed, count, *, crops_per_scene=None, defer_footprints=False):
        self.config = config
        self.seed = seed
        self.ground_height_quantile = config.get("ground_height_quantile", DEFAULT_GROUND_HEIGHT_QUANTILE)
        sizes = config["views"]
        low, high = (sizes, sizes) if isinstance(sizes, int) else sizes
        self.scenes = []
        self.excluded_scenes = []
        for scene in scenes:
            if defer_footprints:
                self.scenes.append((scene, None, None, None, None))
                continue
            prepared, usable = _prepare_epoch_scene(scene, low, high)
            if prepared is not None:
                self.scenes.append(prepared)
            else:
                self.excluded_scenes.append({"scene": scene.scene_id, "usable_views": usable, "required_views": low})
        if not self.scenes:
            raise ValueError(f"no scene has {low} usable views for epoch sampling")
        self.count = len(self.scenes) * crops_per_scene if crops_per_scene is not None else count

    def _scene_at(self, index):
        entry = self.scenes[index]
        if entry[1] is not None:
            return entry
        scene = entry[0]
        sizes = self.config["views"]
        low, high = (sizes, sizes) if isinstance(sizes, int) else sizes
        prepared, usable = _prepare_epoch_scene(scene, low, high)
        if prepared is None:
            raise UnusableCrop(f"scene {scene.scene_id} in the reused manifest only has {usable}/{low} usable views")
        self.scenes[index] = prepared
        return prepared

    def _assemble_crop(self, scene, frame, views, windows, cameras, reports, slot, rng):
        return _crop_sample(scene, frame, views, windows, cameras, reports, slot, self.config)

    def __len__(self):
        return self.count

    def for_epoch(self, epoch):
        return [self._sample_crop(epoch, slot) for slot in range(self.count)]

    def training_sample(self, epoch, slot, cursor, *, paired=False):
        base = self._sample_crop(epoch, slot)
        if self.config.get("affine_augmentation") == "rpc_refit":
            return self.draw_affine_observation(base, epoch, cursor, paired=paired)[1]
        bounds = self.config.get("online_train_affine_px")
        if bounds is not None:
            return augment_enu_training_sample(base, self.config, bounds, self.seed, cursor,
                                               clean_reference=self.config.get("clean_reference", False))
        return base

    def _sample_crop(self, epoch, slot, *, retry=0):
        with height_tif_handles() as open_height:
            @lru_cache(maxsize=256)
            def reference_frame(reference, window):
                path = reference.height_path
                elevation, valid = read_height_tif(path, window=window, raster=open_height(path))
                ground_height, ground_support = _ground_height(
                    elevation, valid, self.ground_height_quantile, self.config["elevation_offset_m"],
                )
                origin = _reference_origin(reference, window, ground_height)
                return ENUFrame.at(origin), ground_height, ground_support

            return self._search_crop(epoch, slot, retry, reference_frame)

    def _search_crop(self, epoch, slot, retry, reference_frame):
        # Rotate extra slots when the training budget does not divide by the number of merged scenes.
        offset = epoch*self.count if self.config.get("merge_val_into_train") else 0
        scene, candidates, height, regions, sizes = self._scene_at((slot+offset) % len(self.scenes))
        entropy = [self.seed, 0xE001, epoch, scene.scene_id, slot]
        if retry:
            entropy.append(retry)
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        if self.config.get("prefer_more_views"):
            candidates_by_size = list(reversed(sizes))
        else:
            size = int(rng.choice(sizes))
            candidates_by_size = [size]+[int(n) for n in rng.permutation(list(sizes)) if n != size]
        if self.config.get("guided_crops"):
            crop = self._guided_crop(scene, candidates, regions, height, candidates_by_size,
                                     slot, entropy, reference_frame)
            if crop is not None:
                crop["metadata"]["crop_search"] = "guided"
                return crop
        last_error = None
        jitter = self.config.get("crop_jitter_px", 0)
        threshold = self.config["min_footprint_iou"]
        for size in candidates_by_size:
            subsets = list(combinations(candidates, size))
            for strategy in ("random", "interior", "retry"):
                for subset_id in rng.permutation(len(subsets)):
                    subset = subsets[subset_id]
                    common = regions[subset[0].view_id]
                    for view in subset[1:]:
                        common = common.intersection(regions[view.view_id])
                    for ref_index in rng.permutation(size):
                        reference = subset[ref_index]
                        views = (reference, *(view for index, view in enumerate(subset) if index != ref_index))
                        region = regions[reference.view_id] if common.is_empty or common.area == 0 else common
                        try:
                            if strategy == "interior":
                                point = region.representative_point()
                                proposal = torch.tensor([[point.x, point.y, height]], dtype=torch.float64)
                            else:
                                proposal = _propose_ground_anchor(region, height, rng)
                            # Establish the reference before checking any target origin ranges.
                            reference_window = _window_at_anchor(reference, proposal)
                            frame, ground_height, ground_support = reference_frame(reference, reference_window)
                            windows, iou, radius, bound = _sample_overlapping_windows(
                                views, reference_window, frame, jitter, threshold, rng,
                            )
                            return self._finish_crop(scene, reference, reference_window, frame, ground_height,
                                                     ground_support, views, windows, iou, radius, bound, slot,
                                                     entropy, rng)
                        except (RPCFitError, UnusableCrop) as error:
                            last_error = str(error)
                            continue
        raise UnusableCrop(f"epoch {epoch + 1}, scene {scene.scene_id}, crop {slot}: "
                           f"no valid overlapping group in {list(sizes)} views ({last_error})")

    def _finish_crop(self, scene, reference, reference_window, frame, ground_height, ground_support,
                     views, windows, iou, radius, bound, slot, entropy, rng):
        input_height = ground_height
        jitter_m = self.config.get("height_jitter_m", 0.)
        if jitter_m:
            height_rng = np.random.default_rng(np.random.SeedSequence(entropy + [0x4848]))
            input_height += float(height_rng.uniform(-jitter_m, jitter_m))
            frame = ENUFrame.at(_reference_origin(reference, reference_window, input_height))
        fitted = [fit_enu_rpc(cached_rpc(view.rpc_path), frame, win[2:], self.config["fit"],
                              pixel_origin=win[:2]) for view, win in zip(views, windows, strict=True)]
        cameras = [CropCamera(rpc, torch.eye(3, dtype=torch.float64)) for rpc, _ in fitted]
        base = self._assemble_crop(scene, frame, views, windows, cameras,
                                   [report for _, report in fitted], slot, rng)
        base["geometry"]["rpc_pixel_space"] = "crop"
        base["metadata"].update(variant="online", footprint_iou=iou, rpc_pixel_space="crop",
                                crop_safe_radius_px=radius, crop_iou_lower_bound=bound,
                                ground_height_m=ground_height, ground_height_support=ground_support)
        if self.config.get("height_jitter_m"):
            base["metadata"]["input_height_m"] = input_height
        return base

    def _guided_crop(self, scene, candidates, regions, height, sizes, slot, entropy, reference_frame):
        """Grow an overlapping group at one fixed ground point before trying another DSM window."""
        rng = np.random.default_rng(np.random.SeedSequence([*entropy, 0x475250]))
        threshold = self.config["min_footprint_iou"]
        jitter = self.config.get("crop_jitter_px", 0)
        for size in sizes:
            for ref_index in rng.permutation(len(candidates))[:8]:
                reference = candidates[ref_index]
                others = [candidates[i] for i in rng.permutation(len(candidates)) if i != ref_index]
                region = regions[reference.view_id]
                shared = region.intersection(regions[others[0].view_id]) if others else region
                try:
                    proposal = _propose_ground_anchor(shared if shared.area > 0 else region, height, rng)
                    window = _window_at_anchor(reference, proposal)
                    frame, ground, support = reference_frame(reference, window)
                    shapes = [_footprint(reference, window, frame)]
                except UnusableCrop:
                    continue
                views, windows = [reference], [window]
                for other in others:
                    try:
                        centered = _window_at_anchor(other, frame.origin[None])
                        shape = _footprint(other, centered, frame)
                        # Adding another polygon can only shrink the intersection and grow the union.
                        iou = footprint_iou([*shapes, shape])
                        if iou < threshold:
                            continue
                        if len(views) + 1 < size:
                            views.append(other)
                            windows.append(centered)
                            shapes.append(shape)
                            continue
                        group = [*views, other]
                        sampled, actual, radius, bound = _sample_overlapping_windows(
                            group, window, frame, jitter, threshold, rng,
                            nominal=([*windows, centered], [*shapes, shape], iou),
                        )
                        return self._finish_crop(scene, reference, window, frame, ground, support, group,
                                                 sampled, actual, radius, bound, slot, entropy, rng)
                    except (UnusableCrop, RPCFitError):
                        continue
        return None

    def draw_affine_observation(self, base, epoch, cursor, *, paired=False, augment_coordinates=True, retry_crops=True):
        """Retry the affine observation and optionally find a new crop if refitting fails."""
        slot = base["metadata"]["crop_index"]
        bounds = self.config["online_train_affine_px"]
        for retry in range(8 if retry_crops else 1):
            try:
                if retry:
                    base = self._sample_crop(epoch, slot, retry=retry)
                sample = augment_enu_training_sample(
                    base, self.config, bounds, self.seed, cursor, clean_reference=True,
                )
                if paired:
                    second = augment_enu_training_sample(
                        base, self.config, bounds, self.seed, cursor, clean_reference=True, observation=1,
                    )
                    sample["affine_pair"] = second
            except UnusableCrop as error:
                last_error = error
                continue
            if retry:
                sample["metadata"]["affine_crop_retries"] = retry
            similarity = self.config.get("enu_similarity")
            if augment_coordinates and similarity:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x53494D, cursor]))
                sample = augment_enu_coordinates(sample, sample_enu_similarity(rng, similarity))
            return base, sample
        raise UnusableCrop(f"epoch {epoch + 1}, crop {slot}: {last_error}")


def _merge_training_scenes(train_root, extra_root, *, index_scenes=None):
    index_scenes = index_scenes or scan_dataset_root
    primary = list(index_scenes(train_root))
    extra = index_scenes(extra_root)
    descriptors = [{"scene": scene.scene_id, "source_scene": scene.scene_id, "root": str(train_root)}
                   for scene in primary]
    used_ids = {scene.scene_id for scene in primary}
    next_id = max(used_ids | {scene.scene_id for scene in extra})+1
    for scene in extra:
        scene_id = scene.scene_id
        if scene_id in used_ids:
            scene_id = next_id
            next_id += 1
        used_ids.add(scene_id)
        descriptors.append({"scene": scene_id, "source_scene": scene.scene_id, "root": str(extra_root)})
        primary.append(replace(scene, scene_id=scene_id, views=[replace(v, scene_id=scene_id) for v in scene.views]))
    return primary, descriptors


def prepare_epoch_enu_samples(train_path, val_path, config, seed, *,
                              source_fingerprint="sha256", index_scenes=scan_dataset_root, archive=None):
    merge = config.get("merge_val_into_train", False)
    if archive is not None:
        if not config.get("all_scenes") or merge or val_path:
            raise ValueError("H5 training requires all-scenes sampling without a separate validation root")
        if train_path:
            requested = Path(train_path).expanduser().resolve()
            if requested != archive.root and requested not in archive.root.parents:
                raise ValueError(f"--data-root {requested} does not match the H5 source {archive.root}")
        train_root, train_scenes = archive.root, archive.remap_scenes(archive.scenes)
        val_root, val_scenes, independent = None, [], None
    elif merge:
        if not val_path:
            raise ValueError("merging validation into training requires a second dataset root")
        train_root, extra_root = discover_root(train_path), discover_root(val_path)
        if train_root.resolve() == extra_root.resolve():
            raise ValueError("the two training dataset roots must be distinct")
        train_scenes, scene_sources = _merge_training_scenes(train_root, extra_root, index_scenes=index_scenes)
        val_root, val_scenes, independent = None, [], None
    elif config.get("all_scenes"):
        train_root = discover_root(train_path)
        train_scenes = index_scenes(train_root)
        val_root, val_scenes, independent = None, [], None
    else:
        train_root, val_root, train_scenes, val_scenes, independent = split_scenes(
            train_path, val_path, config, index_scenes=index_scenes,
        )
    train = EpochENUSampler(train_scenes, config, seed, config["train_crops"],
                            crops_per_scene=config.get("crops_per_scene"))
    train_scenes = [scene for scene, *_ in train.scenes]
    train_ids = [scene.scene_id for scene in train_scenes]
    if train.excluded_scenes:
        if not (config.get("all_scenes") or merge):
            raise UnusableCrop("training scenes have too few valid source views: "
                               f"{sorted(item['scene'] for item in train.excluded_scenes)}")
        details = ", ".join(f"{item['scene']} ({item['usable_views']}/{item['required_views']})"
                            for item in train.excluded_scenes)
        print(f"[startup] Excluding {len(train.excluded_scenes)} training scenes with too few usable views "
              f"(scene ID and usable/required): {details}", flush=True)
    if len(train) < len(train_ids):
        raise ValueError("train_crops must allow at least one combination per training scene")
    val = []
    if val_scenes:
        val_seed = seed+1_000_003
        sampler = EpochENUSampler(val_scenes, config, val_seed, config["val_crops"])
        for slot, base in enumerate(sampler.for_epoch(0)):
            if config.get("affine_augmentation") == "rpc_refit":
                base, noisy = sampler.draw_affine_observation(base, 0, slot, augment_coordinates=False)
            else:
                noisy = augment_enu_training_sample(base, config, config["online_train_affine_px"], val_seed, slot,
                                                    clean_reference=True)
            rng = np.random.default_rng(np.random.SeedSequence([val_seed, slot]))
            zero = _variant(base, [0.]*len(base["geometry"]["cameras"]), rng, config)
            val.extend((zero, noisy))
    manifest = {
        "train_root": str(train_root), "val_root": str(val_root) if val_root is not None else None, "seed": seed,
        "independent_reference_footprints": independent, "train_crops_per_epoch": len(train),
        "train_scene_ids": train_ids,
        "views": config["views"], "min_footprint_iou": config["min_footprint_iou"],
        "ground_height_quantile": train.ground_height_quantile,
        "rpc_pixel_space": "crop", "affine_supervision": "absolute_clean_reference",
        "val": [sample["metadata"] for sample in val],
    }
    if source_fingerprint not in ("stat", "sha256"):
        raise ValueError(f"unknown source fingerprint {source_fingerprint}")
    if archive is not None:
        original = {scene.scene_id: scene for scene in archive.scenes}
        manifest[f"source_{source_fingerprint}"] = archive.source_entries(
            source_fingerprint, [original[sid] for sid in train_ids],
        )
    else:
        sources = {name for scene in (*train_scenes, *val_scenes) for view in scene.views
                   for name in (view.image_path, view.height_path, view.rpc_path)}
        if source_fingerprint == "sha256":
            manifest["source_sha256"] = {name: _file_digest(Path(name)) for name in sorted(sources)}
        else:
            manifest["source_stat"] = {
                name: [file_stat.st_size, file_stat.st_mtime_ns]
                for name, file_stat in ((name, Path(name).stat()) for name in sorted(sources))
            }
    if config.get("all_scenes"):
        manifest["validation_enabled"] = False
    if train.excluded_scenes:
        manifest["excluded_train_scenes"] = train.excluded_scenes
    if config.get("affine_augmentation") == "rpc_refit":
        manifest["affine_augmentation"] = "rpc_refit"
        manifest["crop_jitter_px"] = config["crop_jitter_px"]
        manifest["online_affine_max_corner_px"] = list(config["online_train_affine_px"])
    if config.get("fine_ray_grid"):
        manifest.update(fine_ray_grid=config["fine_ray_grid"],
                        height_jitter_m=config.get("height_jitter_m", 0.))
    if config.get("enu_similarity"):
        manifest["enu_similarity"] = config["enu_similarity"]
    if merge:
        manifest.update(validation_enabled=False, merged_training_root=str(extra_root), scene_sources=scene_sources)
    return train, val, manifest
