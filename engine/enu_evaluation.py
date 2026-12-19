"""Metrics, sample construction and visual artifacts for the standalone ENU test."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from dataset.enu_dataset import _variant
from dataset.enu_epoch_dataset import EpochENUSampler
from dataset.phase1_dataset import UnusableCrop
from engine.height_visualization import height_image, height_range
from geometry.enu_bundle import affine_control_grid, affine_displacements
from scripts.phase1_match import save_example


class EvaluationSamples(EpochENUSampler):
    """Keep the reference and rendered targets fixed across RPC conditions."""

    def __init__(self, scenes, data, seed, crops, source_views, heldout_views, conditions):
        self.source_views = source_views
        self.conditions = conditions
        data = {**data, "views": [source_views + int(heldout_views > 0), source_views + heldout_views],
                "merge_val_into_train": False, "height_jitter_m": 0., "guided_crops": True, "prefer_more_views": True}
        super().__init__(scenes, data, seed, 0, crops_per_scene=crops)

    def _assemble_crop(self, scene, frame, views, windows, cameras, reports, slot, rng):
        targets = set(rng.choice(np.arange(1, len(views)), len(views) - self.source_views, replace=False).tolist())
        sources = [i for i in range(len(views)) if i not in targets]
        source_items = ([items[i] for i in sources] for items in (views, windows, cameras, reports))
        sample = super()._assemble_crop(scene, frame, *source_items, slot, rng)
        sample["clean_cameras"] = sample["geometry"]["cameras"]
        sample["targets"] = [
            {"view_id": view.view_id, "image_path": view.image_path, "rpc_path": view.rpc_path,
             "height_path": view.height_path, "window": windows[i], "camera": cameras[i]}
            for i, view in enumerate(views) if i in targets
        ]
        return sample

    def __getitem__(self, slot):
        scene = self.scenes[slot % len(self.scenes)][0].scene_id
        try:
            base = self._sample_crop(0, slot)
        except UnusableCrop as error:
            return {"scene": scene, "slot": slot, "failure": str(error)}
        variants, failures = {}, {}
        for condition in self.conditions:
            try:
                if condition == "clean":
                    rng = np.random.default_rng(self.seed)
                    variants[condition] = _variant(base, [0.] * self.source_views, rng, self.config)
                elif self.config.get("affine_augmentation") == "rpc_refit":
                    _, variants[condition] = self.draw_affine_observation(
                        base, 0, slot, augment_coordinates=False, retry_crops=False,
                    )
                else:
                    from dataset.enu_dataset import augment_enu_training_sample

                    variants[condition] = augment_enu_training_sample(
                        base, self.config, self.config["online_train_affine_px"], self.seed, slot,
                        clean_reference=self.config.get("clean_reference", False),
                    )
            except UnusableCrop as error:
                failures[condition] = str(error)
        return {"scene": scene, "slot": slot, "variants": variants, "failures": failures}


def error_distribution(metrics, prefix, unit, error, thresholds=(), *, signed=False):
    values = error.detach().float()
    absolute = values.abs()
    metrics[f"{prefix}_count"] = len(values)
    if not len(values):
        return
    p50, p95 = absolute.quantile(absolute.new_tensor([.50, .95])).tolist()
    metrics.update({
        f"{prefix}_mae_{unit}": float(absolute.mean()),
        f"{prefix}_rmse_{unit}": float(absolute.square().mean().sqrt()),
        f"{prefix}_p50_{unit}": p50, f"{prefix}_p95_{unit}": p95,
        **{f"{prefix}_within_{t:g}{unit}": float((absolute <= t).float().mean()) for t in thresholds},
    })
    if signed:
        metrics[f"{prefix}_bias_{unit}"] = float(values.mean())


def geometry_metrics(extra, surface, sample):
    values = {}
    artifact = extra.get("export", {})
    matrices = artifact.get("correction_crop")
    if matrices is not None:
        target = artifact.get("correction_truth_crop", sample["geometry"]["target_affines"]).to(matrices)
        valid = artifact.get("affine_target_valid", torch.ones(len(matrices), dtype=torch.bool))[1:]
        delta = affine_displacements(matrices[1:][valid]) - affine_displacements(target[1:][valid])
        error_distribution(values, "affine_grid", "px", delta.norm(dim=-1).flatten(), (1., 2., 3.))
    if surface is not None:
        dense = sample["geometry"]["dense"]
        truth = dense["enu_m"].to(surface["points"])
        valid_truth = dense["valid"].to(truth.device) & truth.isfinite().all(-1)
        up, points = surface["up"], surface["points"]
        up_mask = valid_truth & surface["image_valid"] & up.isfinite()
        point_mask = valid_truth & surface["valid"] & points.isfinite().all(-1)
        error_distribution(values, "height", "m", (up - truth[..., 2])[up_mask], (1., 2., 5.), signed=True)
        delta = (points - truth)[point_mask]
        error_distribution(values, "xy", "m", delta[:, :2].norm(dim=-1), (1., 2., 5.))
        error_distribution(values, "xyz", "m", delta.norm(dim=-1), (1., 2., 5.))
        count = int(valid_truth.sum())
        values.update(height_truth_count=count, height_coverage=int(up_mask.sum()) / count if count else None,
                      xyz_coverage=int(point_mask.sum()) / count if count else None)
    return values


def summarize(rows):
    by_key = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                by_key[key].append(value)
    return {key: {"mean": float(np.mean(items)), "p50": float(np.median(items)),
                  "p95": float(np.quantile(items, .95)), "n": len(items),
                  **({"sum": int(sum(items))} if key.endswith(("_count", "_support")) else {})}
            for key, items in sorted(by_key.items())}


def merge_matching(aggregate, stats):
    # Keep exact query-weighted counts and mean without retaining all per-query
    # predictions across an entire large test split.
    aggregate.counts.update(stats.counts)
    aggregate.training_error_count += sum(t.numel() for t in stats.predicted_errors)
    aggregate.training_error_sum += sum(float(t.double().sum()) for t in stats.predicted_errors)


def rgb_image(tensor):
    values = tensor.detach().float().cpu().clamp(0, 1)
    if values.ndim == 3:
        values = values.permute(1, 2, 0)
    return Image.fromarray(values.mul(255).round().to(torch.uint8).numpy())


def save_grid(path, panels):
    side = panels[0][1].width
    cols = min(5, len(panels))
    rows = (len(panels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * side, rows * (side + 20)), "#191919")
    draw = ImageDraw.Draw(canvas)
    for i, (label, panel) in enumerate(panels):
        x, y = i % cols * side, i // cols * (side + 20)
        draw.text((x + 5, y + 4), label, fill="white")
        canvas.paste(panel, (x, y + 20))
    canvas.save(path)


def elevation_image(values, valid, lo, hi, side):
    normalized = ((values.float() - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
    x = torch.where(valid & values.isfinite(), normalized, 0.)
    colors = torch.stack((x, 1. - (2. * x - 1.).abs(), 1. - x))
    return rgb_image(torch.where(valid[None], colors, 0.)).resize((side, side))


def save_geometry(directory, sample, artifact, surface, examples):
    directory.mkdir(parents=True, exist_ok=True)
    images = sample["inputs"]["images"]
    ids = sample["metadata"]["view_ids"]
    save_grid(directory / "source_rgb.jpg", [(f"Source {view_id}", rgb_image(im)) for view_id, im in zip(ids, images)])
    if examples:
        save_example(directory / "matches.png", sample, [item for item in examples
                                                        if np.isfinite(item["error_px"])])
    matrices = artifact.get("correction_crop")
    if matrices is not None:
        target = artifact.get("correction_truth_crop", sample["geometry"]["target_affines"]).to(matrices)
        grid = affine_control_grid(matrices)
        side = images.shape[-1]
        pairs = []
        for i, view_id in enumerate(ids):
            panel = rgb_image(images[i])
            draw = ImageDraw.Draw(panel)
            a, b = (grid @ m[:2, :2].T + m[:2, 2] for m in (matrices[i], target[i]))
            for pred, truth in zip(a.tolist(), b.tolist()):
                x0, y0 = truth[1], truth[0]
                x1, y1 = pred[1], pred[0]
                draw.line((x0, y0, x0 + 6 * (x1-x0), y0 + 6 * (y1-y0)), fill="#ff8040", width=2)
                draw.ellipse((x0-2, y0-2, x0+2, y0+2), fill="white")
            pairs.append((f"View {view_id}: affine error x6", panel))
        save_grid(directory / "affine_grid.png", pairs)
    if surface is None:
        return
    dense = sample["geometry"]["dense"]
    truth = dense["enu_m"].cpu()
    truth_mask = dense["valid"].cpu() & truth.isfinite().all(-1)
    up = surface["up"].float().cpu()
    points = surface["points"].float().cpu()
    up_valid = surface["image_valid"].cpu() & up.isfinite()
    point_valid = surface["valid"].cpu() & points.isfinite().all(-1)
    valid = truth_mask & up_valid
    error = up - truth[..., 2]
    limits = height_range(up, up_valid)
    scale_label = f"[{limits[0]:.1f}, {limits[1]:.1f}] m" if limits is not None else "no valid prediction"
    error_hi = max(1., float(error[valid].abs().quantile(.95))) if bool(valid.any()) else 1.
    np.savez_compressed(directory / "geometry.npz", up_m=up.numpy(), points_enu_m=points.numpy(),
                        up_valid=up_valid.numpy(), point_valid=point_valid.numpy(), truth_enu_m=truth.numpy(),
                        truth_valid=truth_mask.numpy(), height_error_m=error.numpy(), height_error_valid=valid.numpy(),
                        affine_prediction=matrices.numpy(), affine_truth=target.numpy())
    side = images.shape[-1]
    for i, view_id in enumerate(ids):
        predicted = height_image(up[i], up_valid[i], limits)
        ground_truth = height_image(truth[i, ..., 2], truth_mask[i], limits)
        predicted.save(directory / f"height_pred_view_{view_id}.png")
        ground_truth.save(directory / f"height_truth_view_{view_id}.png")
        save_grid(directory / f"height_view_{view_id}.png", [
            ("Source RGB", rgb_image(images[i])),
            (f"Predicted Up {scale_label}", predicted.resize((side, side))),
            (f"DSM Up {scale_label}", ground_truth.resize((side, side))),
            (f"Abs. error [0, {error_hi:.1f}] m", elevation_image(error[i].abs(), valid[i], 0., error_hi, side)),
        ])
