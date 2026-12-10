"""Stage-two previews in crop pixels and metric ENU coordinates."""

import numpy as np
import torch
from PIL import Image, ImageDraw

from engine.phase1_tensorboard import _font
from geometry.enu_bundle import affine_control_grid, affine_displacements


BACKGROUND = "#101827"
TEXT = "#e2e8f0"
TRUTH = "#fbbf24"
HEAD = "#f8fafc"
FINAL = "#5eead4"


def affine_panel(sample, artifact):
    images = sample["inputs"]["images"]
    width, height, margin = 246, 246, 12
    canvas = Image.new("RGB", ((width+margin)*len(images)+margin, height+84), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), "Crop pixel corrections | arrows magnified 12x", fill=TEXT, font=_font(17))
    legend = ((12, "Target", TRUTH, "correction_truth_crop"),
              (105, "Head", HEAD, "correction_head_crop"),
              (190, "Refined", FINAL, "correction_crop"))
    if artifact.get("camera_token_only"):
        legend = legend[:2]
    for x, title, color, _ in legend:
        draw.line((x, 44, x+12, 44), fill=color, width=2)
        draw.text((x+17, 35), title, fill=color, font=_font(13))
    matrices = [artifact[key] for _, _, _, key in legend]
    grid = affine_control_grid(matrices[0]).reshape(5, 5, 2)[1:-1, 1:-1].reshape(-1, 2)
    displacements = [affine_displacements(matrix).reshape(-1, 5, 5, 2)[:, 1:-1, 1:-1].reshape(len(images), -1, 2)
                     for matrix in matrices]
    errors = (affine_displacements(matrices[-1])-affine_displacements(matrices[0])).norm(dim=-1).mean(-1)
    target_valid = artifact.get("affine_target_valid")
    for i, image in enumerate(images):
        has_target = target_valid is None or bool(target_valid[i])
        left, top = margin+(width+margin)*i, 56
        array = image.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
        canvas.paste(Image.fromarray(array).resize((width, height), Image.Resampling.BILINEAR), (left, top))
        scale = width/image.shape[-1]
        for j, (row, col) in enumerate(grid.tolist()):
            x, y = left+(col+.5)*scale, top+(row+.5)*scale
            draw.ellipse((x-2, y-2, x+2, y+2), fill=BACKGROUND)
            for field, (_, _, color, _) in zip(displacements, legend):
                if color == TRUTH and not has_target:
                    continue
                dr, dc = field[i, j].tolist()
                dx, dy = 12*scale*dc, 12*scale*dr
                length = float(np.hypot(dx, dy))
                if length > 1:
                    tip = (x+dx, y+dy)
                    ux, uy = dx/length, dy/length
                    draw.line(((x, y), tip), fill=color, width=2)
                    draw.polygon((tip, (tip[0]-4*ux-2*uy, tip[1]-4*uy+2*ux),
                                  (tip[0]-4*ux+2*uy, tip[1]-4*uy-2*ux)), fill=color)
        view = sample["metadata"]["view_ids"][i]
        label = "Reference" if i == 0 else f"View {view}"
        error = f"mean grid error {errors[i]:.2f} px" if i or artifact.get("reference_estimated") else "fixed gauge"
        if not has_target:
            error = "no valid affine controls"
        note = f"{label}  |  {error}"
        draw.text((left, top+height+5), note, fill=TEXT, font=_font(13))
    return np.asarray(canvas)


HEIGHT_COLORS = ((34, 23, 73), (42, 112, 143), (90, 193, 112), (253, 231, 37))
ERROR_COLORS = ((34, 23, 73), (154, 31, 94), (241, 97, 68), (252, 235, 168))


def _colorize(values, valid, low, high, colors):
    knots = np.linspace(0., 1., len(colors))
    scale = np.clip((np.nan_to_num(values)-low)/(high-low), 0., 1.)
    rgb = np.stack([np.interp(scale, knots, channel) for channel in zip(*colors)], -1).astype(np.uint8)
    rgb[~valid] = (12, 18, 28)
    return Image.fromarray(rgb)


def _range(values, valid, *, error=False):
    selected = values[valid & np.isfinite(values)]
    if not selected.size:
        return 0., 1.
    low = 0. if error else float(np.quantile(selected, .02))
    high = max(low+0.01, float(np.quantile(selected, .98)))
    return low, high


def _grid_panel(view_ids, columns, *, unit="m"):
    side, margin, header = 160, 12, 56
    canvas = Image.new("RGB", ((side+margin)*len(columns)+margin, header+(side+25)*len(view_ids)), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    for j, (name, values, valid, low, high, colors) in enumerate(columns):
        left = margin+j*(side+margin)
        draw.text((left, 8), name, fill=TEXT, font=_font(14))
        draw.text((left, 29), f"{low:.1f} to {high:.1f} {unit}", fill=TEXT, font=_font(12))
        ramp = np.linspace(low, high, side)[None].repeat(6, 0)
        canvas.paste(_colorize(ramp, np.ones_like(ramp, dtype=bool), low, high, colors), (left, 47))
        for i, view in enumerate(view_ids):
            top = header+i*(side+25)
            heatmap = _colorize(values[i], valid[i], low, high, colors)
            canvas.paste(heatmap.resize((side, side), Image.Resampling.NEAREST), (left, top))
            draw.text((left, top+side+3), f"View {view}", fill=TEXT, font=_font(12))
    return np.asarray(canvas)


def dense_panels(sample, artifact):
    view_ids = sample["metadata"]["view_ids"]
    truth = artifact["dense_truth_enu_m"].numpy()
    truth_valid = artifact["dense_truth_valid"].numpy()
    prediction = artifact["height_up_m"].numpy()
    height_valid = truth_valid & np.isfinite(prediction)
    height_error = np.abs(truth[..., 2]-prediction)
    low, high = _range(truth[..., 2], truth_valid)
    _, error_high = _range(height_error, height_valid, error=True)
    height = _grid_panel(view_ids, [
        ("Target Up", truth[..., 2], truth_valid, low, high, HEIGHT_COLORS),
        ("Predicted Up", prediction, height_valid, low, high, HEIGHT_COLORS),
        ("Absolute Up error", height_error, height_valid, 0., error_high, ERROR_COLORS),
    ])
    dense = artifact["dense_enu_m"].numpy()
    valid = truth_valid & artifact["dense_valid"].numpy() & np.isfinite(dense).all(-1)
    error = np.abs(dense-truth)
    distance = np.linalg.norm(error, axis=-1)
    _, error_high = _range(distance, valid, error=True)
    xyz = _grid_panel(view_ids, [
        (name, field, valid, 0., error_high, ERROR_COLORS)
        for name, field in zip(("East error", "North error", "Up error", "3D distance"),
                               (*error.transpose(3, 0, 1, 2), distance))
    ])
    return height, xyz


def point_clouds(sample, artifact, maximum):
    truth, prediction = (artifact[k] for k in ("dense_truth_enu_m", "dense_enu_m"))
    keep = artifact["dense_truth_valid"] & artifact["dense_valid"]
    keep &= torch.isfinite(truth).all(-1) & torch.isfinite(prediction).all(-1)
    indices = keep.flatten().nonzero().flatten()
    if not indices.numel():
        return None
    indices = indices[torch.linspace(0, len(indices)-1, min(len(indices), maximum)).round().long()]
    pixels = artifact["point_sampling_rc"].reshape(-1, 2)
    count = len(pixels)
    rows, cols = pixels[indices % count].round().long().unbind(-1)
    images = sample["inputs"]["images"].detach().cpu().permute(0, 2, 3, 1)
    rows = rows.clamp(0, images.shape[1]-1)
    cols = cols.clamp(0, images.shape[2]-1)
    colors = images[indices//count, rows, cols].clamp(0, 1).mul(255).round().byte()
    return prediction.reshape(-1, 3)[indices], truth.reshape(-1, 3)[indices], colors


def _reprojection_panel(sample, cross, title):
    target = cross["target_view"]
    image = sample["inputs"]["images"][target].detach().cpu()
    rgb = image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    canvas = Image.new("RGB", (rgb.shape[1], rgb.shape[0]+50), BACKGROUND)
    canvas.paste(Image.fromarray(rgb), (0, 50))
    draw = ImageDraw.Draw(canvas)
    view = sample["metadata"]["view_ids"][target]
    draw.text((10, 8), f"{title} into view {view}", fill=TEXT, font=_font(16))
    draw.text((10, 29), "Gold: target   Cyan: projected ENU point", fill=TEXT, font=_font(12))
    pairs = list(zip(cross["truth_rc"].tolist(), cross["predicted_rc"].tolist(), strict=True))
    indices = np.linspace(0, len(pairs)-1, min(len(pairs), 16)).round().astype(int)
    for index in indices:
        (r, c), (u, v) = pairs[index]
        r, c, u, v = np.clip([r, c, u, v], -512, 1024)
        draw.line((c, r+50, v, u+50), fill=HEAD, width=2)
        for x, y, color in ((c, r+50, TRUTH), (v, u+50, FINAL)):
            draw.ellipse((x-3, y-3, x+3, y+3), outline=color, width=2)
    return np.asarray(canvas)


def surface_supervision_panels(sample, artifact):
    view_ids = sample["metadata"]["view_ids"]
    height_residual = (artifact["height_up_m"] - artifact["dense_truth_enu_m"][..., 2]).numpy()
    height_valid = artifact["height_supervision_valid"].numpy()
    row = np.abs(np.diff(height_residual, axis=1, append=0.))
    col = np.abs(np.diff(height_residual, axis=2, append=0.))
    rows, cols = height_valid.copy(), height_valid.copy()
    rows[:, :-1] &= height_valid[:, 1:]
    rows[:, -1] = False
    cols[:, :, :-1] &= height_valid[:, :, 1:]
    cols[:, :, -1] = False
    high = max(_range(row, rows, error=True)[1], _range(col, cols, error=True)[1])
    yield "height_relative", _grid_panel(view_ids, [
        ("Row Up difference", row, rows, 0., high, ERROR_COLORS),
        ("Column Up difference", col, cols, 0., high, ERROR_COLORS),
    ])
    values = artifact["self_reprojection_map_px"].numpy()
    valid = artifact["self_reprojection_valid"].numpy()
    _, high = _range(values, valid, error=True)
    yield "self_reprojection", _grid_panel(sample["metadata"]["view_ids"], [
        ("Self reprojection", values, valid, 0., high, ERROR_COLORS),
    ], unit="px")
    if "normal_error_deg" in artifact:
        angle = artifact["normal_error_deg"].numpy()
        mask = artifact["normal_valid"].numpy()
        _, high = _range(angle, mask, error=True)
        yield "height_normal", _grid_panel(view_ids, [
            ("RPC height surface normal error", angle, mask, 0., high, ERROR_COLORS),
        ], unit="deg")
    rpc_cross = artifact.get("rpc_cross_reprojection_preview")
    if rpc_cross is not None:
        yield "rpc_cross_reprojection", _reprojection_panel(sample, rpc_cross, "Pure RPC reprojection")
    cross = artifact.get("cross_reprojection_preview")
    if cross is None:
        return
    yield "cross_reprojection", _reprojection_panel(sample, cross, "Cross-view reprojection")

    coordinates = cross["consistency_rc"]
    distances = cross["consistency_m"].numpy()
    if not distances.size:
        return
    source, target = cross["source_view"], cross["target_view"]
    image = sample["inputs"]["images"][source].detach().cpu()
    rgb = image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    canvas = Image.new("RGB", (rgb.shape[1], rgb.shape[0]+50), BACKGROUND)
    canvas.paste(Image.fromarray(rgb), (0, 50))
    draw = ImageDraw.Draw(canvas)
    _, high = _range(distances, np.isfinite(distances), error=True)
    colors = np.asarray(_colorize(distances[None], np.isfinite(distances)[None], 0., high, ERROR_COLORS))[0]
    draw.text((10, 8), f"Cross-view 3D consistency | {view_ids[source]} to {view_ids[target]}", fill=TEXT, font=_font(16))
    draw.text((10, 29), f"Predicted point distance | 0 to {high:.2f} m", fill=TEXT, font=_font(12))
    for (row, col), color in zip(coordinates.tolist(), colors.tolist(), strict=True):
        draw.ellipse((col-3, row+47, col+3, row+53), fill=tuple(color), outline=TEXT)
    yield "point_consistency", np.asarray(canvas)
