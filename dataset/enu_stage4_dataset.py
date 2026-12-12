"""Online ENU crops with a separately described rendering target."""

from shapely import wkb
import torch

from dataset.enu_epoch_dataset import EpochENUSampler
from dataset.io import _manifest_dict_to_scenes, _scenes_to_manifest_dict, read_image_tif
from dataset.phase1_dataset import UnusableCrop
from geometry.enu_rpc import dense_pixel_grid
from geometry.phase1_geometry import SIZE


class Stage4Sampler(EpochENUSampler):
    def __init__(self, scenes, config, seed, crops_per_scene, protocol, side, *, limit=None, single_source=False,
                 defer_footprints=False):
        if protocol not in ("same_group", "heldout"):
            raise ValueError(f"unknown rendering protocol {protocol}")
        self.protocol, self.render_side = protocol, side
        if single_source and protocol != "heldout":
            raise ValueError("single-source rendering requires a held-out target view")
        self.single_source = single_source
        self.defer_coverage = False
        super().__init__(scenes, config, seed, 0, crops_per_scene=crops_per_scene, defer_footprints=defer_footprints)
        if limit is not None:
            self.count = min(self.count, limit)

    def prepared_state(self, root):
        """Persist startup geometry without writing any RGB, DSM or RPC contents."""
        return {
            "index": _scenes_to_manifest_dict(root, [scene for scene, *_ in self.scenes]),
            "config": self.config, "seed": self.seed, "count": self.count,
            "ground_height_quantile": self.ground_height_quantile,
            "protocol": self.protocol, "render_side": self.render_side, "single_source": self.single_source,
            "excluded_scenes": self.excluded_scenes,
            "crop_regions": {
                scene.scene_id: {"candidate_ids": [view.view_id for view in candidates], "height": height,
                                 "regions": {view: polygon.wkb_hex for view, polygon in regions.items()},
                                 "sizes": [sizes.start, sizes.stop]}
                for scene, candidates, height, regions, sizes in self.scenes
            },
        }

    @classmethod
    def from_prepared_state(cls, state):
        """Restore a prepared sampler without touching individual dataset files."""
        sampler = cls.__new__(cls)
        sampler.config = state["config"]
        sampler.seed, sampler.count = state["seed"], state["count"]
        sampler.ground_height_quantile = state["ground_height_quantile"]
        sampler.protocol, sampler.render_side = state["protocol"], state["render_side"]
        sampler.single_source, sampler.excluded_scenes = state["single_source"], state["excluded_scenes"]
        sampler.defer_coverage = False
        index = state["index"]
        sampler.scenes = []
        for scene in _manifest_dict_to_scenes(index["root"], index):
            crop = state["crop_regions"][str(scene.scene_id)]
            views = {view.view_id: view for view in scene.views}
            candidates = tuple(views[view] for view in crop["candidate_ids"])
            regions = {int(view): wkb.loads(polygon, hex=True) for view, polygon in crop["regions"].items()}
            sampler.scenes.append((scene, candidates, crop["height"], regions, range(*crop["sizes"])))
        if not sampler.scenes or sampler.count < 1:
            raise ValueError("prepared dataset has no usable scenes")
        return sampler

    def training_sample(self, epoch, slot, cursor, *, paired=False):
        try:
            return super().training_sample(epoch, slot, cursor, paired=paired)
        except UnusableCrop as error:
            return {"crop_failure": str(error), "metadata": {"scene": self.scenes[slot % len(self.scenes)][0].scene_id,
                                                              "view_ids": [], "crop_index": slot,
                                                              "render_target_view_id": None}}

    def _assemble_crop(self, scene, frame, views, windows, cameras, reports, slot, rng):
        index = int(rng.integers(1, len(views)))
        target_id = views[index].view_id
        source_indices = [i for i in range(len(views)) if i != index]
        source_cameras = [cameras[i] for i in source_indices]
        supervision = {"view_id": target_id, "index": index, "camera": cameras[index],
                       "image_path": views[index].image_path, "window": windows[index],
                       "height_path": views[index].height_path, "rpc_path": views[index].rpc_path}
        if self.protocol == "heldout":
            target, mask = read_image_tif(views[index].image_path, window=windows[index], return_valid_mask=True)
            supervision.update(rgb=target, mask=mask, index=None)
            selected = source_indices
        else:
            selected = range(len(views))
        crop_views, crop_windows, crop_cameras, crop_reports = (
            [items[i] for i in selected] for items in (views, windows, cameras, reports)
        )
        base = super()._assemble_crop(scene, frame, crop_views, crop_windows, crop_cameras, crop_reports, slot, rng)
        source_masks = base["inputs"]["image_masks"] if self.single_source else None
        if self.defer_coverage:
            supervision["coverage_sources"] = (source_cameras, source_masks)
        else:
            supervision.update(render_coverage(cameras[index], source_cameras, self.render_side,
                                               self.config["fit"]["up_range_m"], source_masks))
        base["render_target"] = supervision
        base["metadata"]["render_target_view_id"] = target_id
        base["metadata"]["render_target_window"] = windows[index]
        base["metadata"]["render_target_rpc_path"] = views[index].rpc_path
        return base


def render_coverage(target, sources, side, up_range, source_masks):
    coverage, per_source = _coverage(target, sources, side, up_range, source_masks=source_masks)
    masks = {"coverage": coverage}
    if per_source is not None:
        masks["source_coverage"] = per_source
    return masks


def _coverage(target, sources, side, up_range, *, source_masks=None):
    """Fixed coverage from camera footprints, independent of the predicted field and alpha."""
    pixels = dense_pixel_grid(side, device=target.full_to_crop.device, continuous=True)
    support = torch.ones(len(pixels), dtype=torch.bool, device=pixels.device)
    per_source = None if source_masks is None else support.expand(len(sources), -1).clone()
    for up in (up_range[0] * .5, 0., up_range[1] * .5):
        world, visible, _ = target.unproject_at_up(pixels, pixels.new_tensor(up))
        seen = torch.zeros_like(visible)
        for index, source in enumerate(sources):
            coordinates, valid = source.project(world)
            inside = ((coordinates >= 1.) & (coordinates <= SIZE - 2.)).all(-1)
            seen |= valid & inside
            if per_source is not None:
                row, col = coordinates.round().long().clamp(0, SIZE - 1).unbind(-1)
                per_source[index] &= visible & valid & inside & source_masks[index, row, col]
        support &= visible & seen
    return support.reshape(side, side), None if per_source is None else per_source.reshape(-1, side, side)
