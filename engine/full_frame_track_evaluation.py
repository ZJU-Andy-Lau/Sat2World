"""Evaluate fixed truth tracks against the original and corrected full-frame RPCs."""

from collections import Counter
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from dataset.enu_full_frame import read_views
from dataset.enu_epoch_dataset import _reference_origin
from dataset.io import read_image_tif
from dataset.phase1_dataset import UnusableCrop, cached_rpc
from geometry.enu_rpc import ENUFrame
from geometry.full_frame_affine import apply, grid
from geometry.full_frame_tracks import ControlTracks, build_tracks, triangulate_tracks
from scripts.phase1_match import atomic_json


_GREEN = (60, 235, 90)
_YELLOW = (255, 235, 0)
_RED = (255, 55, 75)


def add_track_arguments(parser):
    parser.add_argument("--track-count", type=int, default=300, help="Target number of spatially distributed truth tracks (>100)")
    parser.add_argument("--track-min-views", type=int, default=3, help="Minimum visible cameras per truth track")
    parser.add_argument("--track-height-tolerance", type=float, default=3., help="DSM visibility tolerance in metres")
    parser.add_argument("--track-surface-relief", type=float, default=6., help="Maximum local DSM relief in metres")
    parser.add_argument("--track-arrow-scale", type=float, default=20., help="Multiply residual vector lengths by this factor (default 20)")
    parser.add_argument("--track-truth-root", type=Path, help="Prepared reference images/heights and independent clean RPCs")


def validate_track_arguments(parser, args):
    if (args.track_count <= 100 or args.track_min_views < 2
            or not all(math.isfinite(x) and x > 0 for x in (args.track_height_tolerance, args.track_surface_relief))
            or not math.isfinite(args.track_arrow_scale) or args.track_arrow_scale < 1):
        parser.error("track count must exceed 100, minimum views >= 2, positive tolerances and arrow scale >= 1")


def _track_options(args):
    return {key: getattr(args, key) for key in ("track_count", "track_min_views", "track_height_tolerance", "track_surface_relief")}


def save_truth_tracks(path, frame, tracks, args):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, origin=frame.origin.numpy(), view_ids=np.asarray(tracks.view_ids),
                            anchor=tracks.anchor.numpy(), truth=tracks.truth.numpy(), pixels=tracks.pixels.numpy(),
                            visible=tracks.visible.numpy(), options=json.dumps(_track_options(args)))
    temporary.replace(path)


def load_truth_tracks(path):
    with np.load(path, allow_pickle=False) as archive:
        frame = ENUFrame.at(archive["origin"])
        tracks = ControlTracks(tuple(map(int, archive["view_ids"])), *(torch.from_numpy(archive[key]) for key in
                                                                        ("anchor", "truth", "pixels", "visible")))
        options = json.loads(str(archive["options"]))
    return frame, tracks, options


def prepare_truth_tracks(views, output, args):
    """Build and save the control set before cameras are perturbed or inferred."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    views = dict(sorted(views.items()))
    path = output / "truth_tracks.npz"
    if path.is_file():
        frame, tracks, options = load_truth_tracks(path)
        if tracks.view_ids != tuple(views) or options != _track_options(args):
            raise ValueError("saved truth tracks use other views or settings; use a new output directory")
        return frame, tracks
    for view in views.values():
        try:
            h = float(cached_rpc(view.rpc_path).HEIGHT_OFF)
            frame = ENUFrame.at(_reference_origin(view, (0, 0, *view.full_hw), h))
            break
        except UnusableCrop:
            continue
    else:
        raise ValueError("no truth RPC can define an ENU control-track frame")
    tracks = build_tracks(views, {i: cached_rpc(v.rpc_path) for i, v in views.items()}, frame,
                          args.track_count, args.track_min_views, args.track_height_tolerance, args.track_surface_relief)
    save_truth_tracks(path, frame, tracks, args)
    print(f"[tracks] prepared {len(tracks.truth)} truth tracks before RPC perturbation", flush=True)
    return frame, tracks


def error_stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    result = dict(count=int(len(values)), mean_px=None, median_px=None, rmse_px=None,
                  p90_px=None, p95_px=None, max_px=None)
    if len(values):
        result.update(mean_px=float(values.mean()), median_px=float(np.median(values)),
                      rmse_px=float(np.sqrt(np.square(values).mean())), p90_px=float(np.quantile(values, .9)),
                      p95_px=float(np.quantile(values, .95)), max_px=float(values.max()))
    return result


def _csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (None if isinstance(value, (float, np.floating)) and not math.isfinite(value) else value)
                             for key, value in row.items()})


def _flat_stats(before, after):
    return {f"{name}_{key}": value for name, errors in (("before", before), ("after", after))
            for key, value in error_stats(errors).items()}


def pooled_track_statistics(scene_outputs):
    """Pool actual paired observation errors across scenes, including quantiles."""
    before, after = [], []
    for output in scene_outputs:
        with (Path(output) / "observations.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["paired"] == "True":
                    before.append(float(row["before_error_px"]))
                    after.append(float(row["after_error_px"]))
    return {"paired_observations": len(before), "overall": {"before": error_stats(before), "after": error_stats(after)}}


def _pixel(rc):
    return tuple(np.rint(np.clip(rc[::-1] * 16, -1e8, 1e8)).astype(int))


def _arrow_polygon(point, direction, length, width, outline=0):
    """An arrow whose tail-to-tip length is exactly the scaled residual."""
    tip = point + length*direction
    neck = tip - min(length*.45, 1.7*width)*direction
    normal = np.array([-direction[1], direction[0]])
    shaft = (min(width*.5, length/6)+outline)*normal
    head = (min(width*1.2, length*.3)+outline)*normal
    return np.stack((point-shaft, neck-shaft, neck-head, tip, neck+head, neck+shaft, point+shaft))


def _draw_arrow(image, point, direction, length, width, color):
    # Grow the arrowhead and shaft width with short vectors instead of
    # artificially extending their displacement. A flat tail and triangular
    # tip preserve the endpoints, including at subpixel drawing precision.
    polygon = np.array([_pixel(p) for p in _arrow_polygon(point, direction, length, width)], dtype=np.int32)
    border = min(max(1, width//3), int(length//10))
    if border:
        outline = np.array([_pixel(p) for p in _arrow_polygon(point, direction, length, width, border)], dtype=np.int32)
        cv2.fillPoly(image, [outline], (0, 0, 0), cv2.LINE_AA, 4)
    cv2.fillPoly(image, [polygon], color, cv2.LINE_AA, 4)


def _legend_scale(scale, target_length):
    """Choose a readable 1/2/5-unit scale bar using the actual arrow multiplier."""
    target = target_length/scale
    unit = 10.**math.floor(math.log10(target))
    residual = max(unit*m for m in (1, 2, 5) if unit*m <= target)
    return residual, round(residual*scale)


def _draw_residual_legend(image, scale):
    """Place a compact legend over the lower-right of the native image."""
    h, w = image.shape[:2]
    font = max(.38, min(1.0, .85*max(h, w)/2048))
    stroke = max(1, round(font*2))
    pad = max(5, round(font*12))
    symbol_width = max(2, round(font*5))
    symbol_length = max(24, round(font*50))
    title = f"Residual arrows x{scale:g}"
    labels = ("< 1 px", "1 - 3 px", "> 3 px", "Zero residual", "No intersection")
    note = "Length = residual x scale"
    residual, bar_pixels = _legend_scale(scale, max(30, round(font*125)))
    bar_label = f"{residual:g} px residual"

    def text_width(text):
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, stroke)[0][0]

    text_height, baseline = cv2.getTextSize("Residual", cv2.FONT_HERSHEY_SIMPLEX, font, stroke)
    row_height = text_height[1]+baseline+pad
    panel_w = max(text_width(title), text_width(note), symbol_length+pad+max(map(text_width, labels)),
                  bar_pixels+pad+text_width(bar_label))+4*pad
    panel_h = 8*row_height+2*pad
    x0, y0 = max(0, w-panel_w-pad), max(0, h-panel_h-pad)
    x1, y1 = min(w, x0+panel_w), min(h, y0+panel_h)
    roi = image[y0:y1, x0:x1]
    # Darken the underlying image while keeping some geographic context.
    roi[:] = (roi.astype(np.float32)*.12 + 18).astype(np.uint8)
    cv2.rectangle(image, (x0, y0), (x1-1, y1-1), (220, 220, 220), 1, cv2.LINE_AA)
    x = x0+2*pad

    def text(value, row, left=x, color=(255, 255, 255)):
        y = y0+pad+row*row_height+text_height[1]
        cv2.putText(image, value, (left, y), cv2.FONT_HERSHEY_SIMPLEX, font, color, stroke, cv2.LINE_AA)

    text(title, 0)
    for row, (label, color) in enumerate(zip(labels, (_GREEN, _YELLOW, _RED, _GREEN, (255, 255, 255)), strict=True), 1):
        y = y0+pad+row*row_height+text_height[1]//2
        if row <= 3:
            _draw_arrow(image, np.array([y, x], dtype=float), np.array([0., 1.]), symbol_length, symbol_width, color)
        else:
            cv2.circle(image, (x+symbol_length//2, y), max(3, symbol_width), color, stroke, cv2.LINE_AA)
        text(label, row, x+symbol_length+pad)
    y = y0+pad+6*row_height+text_height[1]//2
    tick = max(3, symbol_width)
    cv2.line(image, (x, y), (x+bar_pixels, y), (255, 255, 255), stroke, cv2.LINE_AA)
    for edge in (x, x+bar_pixels):
        cv2.line(image, (edge, y-tick), (edge, y+tick), (255, 255, 255), stroke, cv2.LINE_AA)
    text(bar_label, 6, x+bar_pixels+pad)
    text(note, 7, color=(220, 220, 220))


def _arrows(rgb, truth, projected, path, scale):
    image = rgb.copy()
    # Keep the maximum shaft width readable at the native image size.
    width = max(4, min(12, round(max(image.shape[:2]) * .003)))
    border = max(1, width // 3)

    for point, estimate in zip(truth, projected, strict=True):
        if not np.isfinite(estimate).all():
            start = _pixel(point)
            cv2.circle(image, start, width*16, (0, 0, 0), border+2, cv2.LINE_AA, 4)
            cv2.circle(image, start, width*16, (255, 255, 255), border, cv2.LINE_AA, 4)
            continue
        delta = estimate-point
        error = float(np.linalg.norm(delta))
        color = _GREEN if error < 1 else _YELLOW if error <= 3 else _RED
        if error == 0:
            # A zero vector has no direction; mark it as a green ring.
            start = _pixel(point)
            cv2.circle(image, start, width*16, (0, 0, 0), border+2, cv2.LINE_AA, 4)
            cv2.circle(image, start, width*16, color, border, cv2.LINE_AA, 4)
            continue
        length = scale*error
        if not math.isfinite(length):
            # An overflowed vector extends far beyond the image; only its
            # clipped shaft can be visible. Keep its direction well-defined.
            length = 4*math.hypot(*image.shape[:2])
        _draw_arrow(image, point, delta/error, length, width, color)
    _draw_residual_legend(image, scale)
    Image.fromarray(image).save(path)


def evaluate_calibration_tracks(views, frame, corrections, output, args, *, truth_views=None, tracks=None):
    """Build fixed truth correspondences, intersect, and publish per-observation results."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    views = dict(sorted(views.items()))
    if truth_views is None and args.track_truth_root is not None:
        rpc_dir = output / "truth_rpcs"
        rpc_dir.mkdir(exist_ok=True)
        truth_views = read_views(args.track_truth_root, args.scene_id, rpc_dir)
    truth_views = views if truth_views is None else dict(sorted(truth_views.items()))
    if truth_views.keys() != views.keys() or any(truth_views[i].full_hw != views[i].full_hw for i in views):
        raise ValueError("truth RPC dataset must contain the same view IDs and pixel grids")
    original = {i: cached_rpc(v.rpc_path) for i, v in views.items()}
    truth_rpc = {i: cached_rpc(v.rpc_path) for i, v in truth_views.items()}
    same_rpc = all(Path(views[i].rpc_path).read_bytes() == Path(truth_views[i].rpc_path).read_bytes() for i in views)
    identity = {i: np.eye(3) for i in views}
    corrected = {i: np.asarray(corrections.get(i, identity[i]), dtype=float) for i in views}
    for i, matrix in corrected.items():
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.allclose(matrix[2], (0., 0., 1.))
                or abs(np.linalg.det(matrix[:2, :2])) < 1e-8):
            raise ValueError(f"invalid applied affine for view {i}")
    shifts = {}
    for i, matrix in corrected.items():
        corners = grid(views[i].full_hw, 2)
        shifts[i] = float(np.linalg.norm(apply(matrix, corners)-corners, axis=-1).max())
    applied_views = [i for i, shift in shifts.items() if shift > 1e-6]
    if tracks is None:
        tracks = build_tracks(truth_views, truth_rpc, frame, args.track_count, args.track_min_views,
                              args.track_height_tolerance, args.track_surface_relief)
    if tracks.view_ids != tuple(views):
        raise ValueError("fixed tracks do not refer to the input view IDs")
    save_truth_tracks(output / "truth_tracks.npz", frame, tracks, args)
    print(f"[tracks] scene {args.scene_id}: {len(tracks.truth)}/{args.track_count} truth tracks", flush=True)
    before = triangulate_tracks(tracks, original, frame, identity)
    after = triangulate_tracks(tracks, original, frame, corrected)
    observed, truth = tracks.visible.numpy(), tracks.pixels.numpy()
    old, new = before.projected.numpy(), after.projected.numpy()
    old_errors, new_errors = np.linalg.norm(old-truth, axis=-1), np.linalg.norm(new-truth, axis=-1)
    paired = observed & np.isfinite(old_errors) & np.isfinite(new_errors)

    observation_rows, track_rows, view_rows, matrix_rows = [], [], [], []
    enu = {"truth": tracks.truth.numpy(), "before": before.points.numpy(), "after": after.points.numpy()}
    geo = {name: frame.to_geodetic(points).numpy() for name, points in
           (("truth", tracks.truth), ("before", before.points), ("after", after.points))}
    for t in range(len(tracks.truth)):
        row = dict(track_id=t, anchor_view=int(tracks.anchor[t]), observations=int(observed[t].sum()),
                   paired_observations=int(paired[t].sum()), before_status=before.status[t], after_status=after.status[t],
                   before_iterations=int(before.iterations[t]), after_iterations=int(after.iterations[t]),
                   before_condition=float(before.conditioning[t]), after_condition=float(after.conditioning[t]))
        for name in enu:
            row.update({f"{name}_{key}": val for key, val in zip(("east_m", "north_m", "up_m"), enu[name][t])})
            row.update({f"{name}_{key}": val for key, val in zip(("latitude_deg", "longitude_deg", "ellipsoid_m"), geo[name][t])})
        row.update(_flat_stats(old_errors[t, paired[t]], new_errors[t, paired[t]]))
        track_rows.append(row)
        matrix = {"track_id": t}
        for j, view_id in enumerate(tracks.view_ids):
            matrix[f"view_{view_id}_before_px"] = old_errors[t, j]
            matrix[f"view_{view_id}_after_px"] = new_errors[t, j]
            if not observed[t, j]:
                continue
            record = dict(track_id=t, view_id=view_id, anchor_view=int(tracks.anchor[t]),
                          truth_row=truth[t, j, 0], truth_col=truth[t, j, 1], paired=bool(paired[t, j]),
                          before_status=before.status[t], after_status=after.status[t])
            for name, prediction, errors in (("before", old, old_errors), ("after", new, new_errors)):
                delta = prediction[t, j]-truth[t, j]
                record.update({f"{name}_row": prediction[t, j, 0], f"{name}_col": prediction[t, j, 1],
                               f"{name}_delta_row_px": delta[0], f"{name}_delta_col_px": delta[1],
                               f"{name}_error_px": errors[t, j]})
            observation_rows.append(record)
        matrix_rows.append(matrix)
    for j, view_id in enumerate(tracks.view_ids):
        row = dict(view_id=view_id, observations=int(observed[:, j].sum()), paired_observations=int(paired[:, j].sum()),
                   applied_max_shift_px=shifts[view_id],
                   **_flat_stats(old_errors[paired[:, j], j], new_errors[paired[:, j], j]))
        view_rows.append(row)
        rgb = read_image_tif(views[view_id].image_path).permute(1, 2, 0).numpy()
        rgb = np.clip(rgb*255+.5, 0, 255).astype(np.uint8)
        selected = observed[:, j]
        _arrows(rgb, truth[selected, j], new[selected, j], output / f"view_{view_id}_corrected.png", 1.)
        if args.track_arrow_scale > 1:
            for name, points in (("before", old), ("corrected", new)):
                _arrows(rgb, truth[selected, j], points[selected, j],
                        output / f"view_{view_id}_{name}_x{args.track_arrow_scale:g}.png", args.track_arrow_scale)

    stats_fields = list(_flat_stats([], []))
    _csv(output / "observations.csv", ["track_id", "view_id", "anchor_view", "truth_row", "truth_col", "paired",
         "before_status", "after_status", *(f"{name}_{field}" for name in ("before", "after")
         for field in ("row", "col", "delta_row_px", "delta_col_px", "error_px"))], observation_rows)
    _csv(output / "tracks.csv", ["track_id", "anchor_view", "observations", "paired_observations", "before_status",
         "after_status", "before_iterations", "after_iterations", "before_condition", "after_condition",
         *(f"{name}_{field}" for name in ("truth", "before", "after") for field in
           ("east_m", "north_m", "up_m", "latitude_deg", "longitude_deg", "ellipsoid_m")), *stats_fields], track_rows)
    _csv(output / "views.csv", ["view_id", "observations", "paired_observations", "applied_max_shift_px", *stats_fields], view_rows)
    _csv(output / "track_view_errors_px.csv", ["track_id", *(f"view_{i}_{name}_px" for i in tracks.view_ids
                                                             for name in ("before", "after"))], matrix_rows)

    paired_tracks = int(paired.any(1).sum())
    missing_views = [row["view_id"] for row in view_rows if not row["paired_observations"]]
    status = "insufficient_tracks" if paired_tracks <= 100 else "incomplete_view_coverage" if missing_views else "complete"
    summary = dict(status=status, scene_id=int(args.scene_id), requested_tracks=args.track_count,
                   generated_tracks=len(tracks.truth), paired_tracks=paired_tracks, observations=int(observed.sum()),
                   paired_observations=int(paired.sum()), views_without_paired_observations=missing_views,
                   min_views=args.track_min_views, height_tolerance_m=args.track_height_tolerance,
                   max_surface_relief_m=args.track_surface_relief, arrow_scale=args.track_arrow_scale,
                   truth_rpc_same_as_input=same_rpc, enu_origin=frame.origin.tolist(),
                   applied_correction_views=applied_views,
                   correction_status="applied" if applied_views else "identity_only",
                   truth_rpc={str(i): v.rpc_path for i, v in truth_views.items()},
                   input_rpc={str(i): v.rpc_path for i, v in views.items()},
                   before_status=dict(Counter(before.status)), after_status=dict(Counter(after.status)),
                   overall={"before": error_stats(old_errors[paired]), "after": error_stats(new_errors[paired])},
                   views=view_rows)
    atomic_json(output / "summary.json", summary)
    lines = [f"# 场景 {args.scene_id} 全幅几何校正评估", "",
             f"有效配对 tracks 为 {paired_tracks}/{len(tracks.truth)}，共享观测为 {paired.sum()}/{observed.sum()}。",
             f"评估状态为 `{status}`。实际应用非单位校正的视图为 {len(applied_views)}/{len(views)}。", "",
             "| 视图 | 共同观测数 | 应用校正最大位移 (px) | 校正前 MAE (px) | 校正后 MAE (px) | 校正后中位数 (px) | 箭头 |",
             "|---|---:|---:|---:|---:|---:|---|"]

    def fmt(value):
        return f"{value:.4f}" if value is not None else "—"

    for row in view_rows:
        i = row["view_id"]
        lines.append(f"| {i} | {row['paired_observations']} | {fmt(row['applied_max_shift_px'])} | {fmt(row['before_mean_px'])} | {fmt(row['after_mean_px'])} | "
                     f"{fmt(row['after_median_px'])} | [残差方向](view_{i}_corrected.png) |")
    lines += ["", f"整体 MAE 从 {fmt(summary['overall']['before']['mean_px'])} px 变化到 "
                    f"{fmt(summary['overall']['after']['mean_px'])} px。", "",
              "[观测明细](observations.csv) · [每条 track](tracks.csv) · [每视图](views.csv) · [误差矩阵](track_view_errors_px.csv)",
              "", "箭头以真值像点为起点，方向指向重投影像点，显示长度严格等于残差乘以放大倍率。绿色 <1 px，黄色 1–3 px，红色 >3 px，颜色由原始误差决定。零残差为绿色圈，无法交会为白圈。右下角图例的比例尺适用于所有非零残差，极短箭头受图像像素分辨率限制。"]
    if args.track_arrow_scale > 1:
        lines.append(f"文件名带 x{args.track_arrow_scale:g} 的图像将位移放大相应倍数。")
    if same_rpc:
        lines.append("本次真值像点由输入 RPC 构造，校正前误差理论上接近零。该结果衡量相对于输入 RPC 的一致性。")
    if not applied_views:
        lines.append("本次所有视图均保留输入投影，校正前后统计应相同。请查看 calibration.json 中的选择结果及回退原因。")
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"[tracks] {status}, paired={paired_tracks}, MAE {fmt(summary['overall']['before']['mean_px'])} -> "
          f"{fmt(summary['overall']['after']['mean_px'])} px", flush=True)
    return summary
