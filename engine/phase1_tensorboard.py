"""TensorBoard scalars and matching and geometry previews."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE = ("#5eead4", "#fbbf24", "#93c5fd", "#fca5a5", "#f0abfc", "#bef264",
           "#fdba74", "#c4b5fd", "#67e8f9", "#f9a8d4", "#a7f3d0", "#fde68a")


def select_preview_points(examples, maximum):
    """Choose one high-confidence sample per occupied source region."""
    clean = [e for e in examples if all(math.isfinite(value) for field in (
        "source_rc", "target_gt_rc", "target_prediction_rc") for value in e[field])]
    if not clean:
        return []
    ordered = sorted(clean, key=lambda e: (-float(e["confidence"]), int(e["source_patch_index"])))
    chosen, regions = [], set()
    for example in ordered:
        region = tuple(int(coordinate // 64) for coordinate in example["source_rc"])
        if region in regions:
            continue
        regions.add(region)
        chosen.append(example)
        if len(chosen) >= maximum:
            break
    return sorted(chosen, key=lambda e: tuple(e["source_rc"]))


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def correspondence_preview(sample, examples, epoch, maximum):
    """Stack two image pairs using exactly the same sampled source points."""
    chosen = select_preview_points(examples, maximum)
    target_default = 1
    src, tgt = ((chosen[0]["source_view_index"], chosen[0]["target_view_index"])
                if chosen else (0, target_default))
    images = sample["inputs"]["images"][[src, tgt]].detach().cpu()
    arrays = images.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).numpy()
    _, height, width, _ = arrays.shape
    margin, gutter, heading, caption = 12, 16, 54, 50
    canvas = Image.new("RGB", (2*width+2*margin+gutter, 2*(height+heading)+caption), "#101827")
    draw = ImageDraw.Draw(canvas)
    metadata = sample["metadata"]
    view_ids = metadata.get("view_ids", list(range(len(sample["inputs"]["images"]))))
    full_title = f"Epoch {epoch} | scene {metadata['scene']} | crop {metadata['crop_index']} | {view_ids[src]} -> {view_ids[tgt]}"
    draw.text((margin, 11), full_title, fill="#f8fafc", font=_font(18))
    source_left, target_left = margin, margin+width+gutter

    for row, (title, field) in enumerate((
        ("Ground truth", "target_gt_rc"), ("Network prediction", "target_prediction_rc"),
    )):
        top = heading+row*(height+heading)
        text_y = top-22
        draw.text((source_left, text_y), f"{title}   |   Source view {view_ids[src]}", fill="#cbd5e1", font=_font(14))
        draw.text((target_left, text_y), f"Target view {view_ids[tgt]}", fill="#cbd5e1", font=_font(14))
        for left, array in zip((source_left, target_left), arrays):
            canvas.paste(Image.fromarray(array), (left, top))
        for index, example in enumerate(chosen):
            color = PALETTE[index % len(PALETTE)]
            r1, c1 = example["source_rc"]
            r2, c2 = example[field]
            source_xy = (source_left+c1, top+r1)
            in_target = 0 <= r2 < height and 0 <= c2 < width
            target_xy = (target_left+c2, top+r2)
            if in_target:
                draw.line((source_xy, target_xy), fill=color, width=2)
            for x, y in (source_xy, target_xy) if in_target else (source_xy,):
                draw.ellipse((x-5, y-5, x+5, y+5), fill="#101827", outline=color, width=2)
                draw.text((x+6, y-8), str(index+1), fill=color, stroke_width=1, stroke_fill="#101827", font=_font(13))
    count_good = sum(example["error_px"] <= 2 for example in chosen)
    note = (f"{len(chosen)} spatially separated visible queries | same numbers in both panels | within 2 px: {count_good}"
            if chosen else "No finite predictions for visible queries in this batch")
    draw.text((margin, canvas.height-31), note, fill="#e2e8f0", font=_font(15))
    return np.asarray(canvas)


class Phase1TensorBoard:
    def __init__(self, work, config, cursor):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise RuntimeError("Install TensorBoard in the phase-one Python environment or use the documented geo environment") from exc
        self.path = work / config.get("log_dir", "tensorboard")
        self.maximum = int(config["max_visual_points"])
        self.maximum_mesh = int(config.get("max_mesh_points", 2048))
        self.writer = SummaryWriter(log_dir=str(self.path), flush_secs=10, purge_step=cursor+1 if cursor else None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.writer.close()

    def scalars(self, prefix, values, cursor):
        self.scalars_many({prefix: values}, cursor)

    def scalars_many(self, groups, cursor):
        from tensorboard.compat.proto.summary_pb2 import Summary

        values = [Summary.Value(tag=f"{prefix}/{key}", simple_value=float(value))
                  for prefix, scalars in groups.items() for key, value in scalars.items()
                  if isinstance(value, (int, float)) and math.isfinite(value)]
        if values:
            self.writer._get_file_writer().add_summary(Summary(value=values), cursor)

    def preview(self, sample, examples, epoch, cursor, *, split="train"):
        rgb = correspondence_preview(sample, examples, epoch, self.maximum)
        tag = "matches/epoch_first_train_batch" if split == "train" else "validation/matching/preview"
        self.writer.add_image(tag, rgb, cursor, dataformats="HWC")
        if split == "train":
            self.scalars("matches", {"epoch": epoch}, cursor)
        self.writer.flush()

    def geometry_preview(self, sample, artifact, prefix, cursor):
        from engine.stage2_tensorboard import affine_panel, dense_panels, point_clouds, surface_supervision_panels

        self.writer.add_image(f"{prefix}/affine", affine_panel(sample, artifact), cursor, dataformats="HWC")
        if "dense_enu_m" not in artifact:
            return
        height, xyz = dense_panels(sample, artifact)
        for name, rgb in (("height", height), ("xyz", xyz)):
            self.writer.add_image(f"{prefix}/{name}", rgb, cursor, dataformats="HWC")
        if "self_reprojection_map_px" in artifact:
            for name, rgb in surface_supervision_panels(sample, artifact):
                self.writer.add_image(f"{prefix}/{name}", rgb, cursor, dataformats="HWC")
        clouds = point_clouds(sample, artifact, self.maximum_mesh)
        if clouds is not None:
            prediction, truth, colors = clouds
            for name, points in (("prediction", prediction), ("truth", truth)):
                self.writer.add_mesh(f"{prefix}/point_cloud_{name}", vertices=points[None], colors=colors[None],
                                     global_step=cursor)

    def flush(self):
        self.writer.flush()



class Stage4TensorBoard(Phase1TensorBoard):
    """Store only the primary error curves for Gaussian training."""

    errors = ("affine_error_px", "height_error_m", "xy_error_m", "match_error_px", "render_loss")

    def scalars_many(self, groups, cursor):
        primary = {}
        if "train" in groups:
            primary["train"] = groups["train"]
        elif "train/update/error" in groups:
            primary["train"] = {**groups.get("train/update/3dgs", {}), **groups["train/update/error"]}
        if "validation" in groups:
            primary["validation"] = groups["validation"]
        super().scalars_many(
            {split: {key: values[key] for key in self.errors if key in values} for split, values in primary.items()},
            cursor,
        )
