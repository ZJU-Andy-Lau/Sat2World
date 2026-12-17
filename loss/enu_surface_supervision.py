"""Shape supervision on the RPC intersection surface in physical ENU."""

import torch


def _corners(field, stride):
    return (field[:, :-stride, :-stride], field[:, :-stride, stride:],
            field[:, stride:, :-stride], field[:, stride:, stride:])


def _cell_support(truth, valid, max_jump_m):
    heights = torch.stack(_corners(truth[..., 2], 1), dim=-1)
    return (torch.stack(_corners(valid, 1), dim=-1).all(dim=-1)
            & (heights.amax(dim=-1) - heights.amin(dim=-1) <= max_jump_m))


def _triangle_normals(points, stride):
    tl, tr, bl, br = _corners(points, stride)
    cross = torch.stack((torch.linalg.cross(tr - tl, bl - tl),
                         torch.linalg.cross(br - bl, br - tr)), dim=-2)
    area = cross.norm(dim=-1, keepdim=True)
    upward = torch.where(cross[..., 2:] < 0., -cross, cross)
    return upward / area.clamp_min(1e-6), cross.isfinite().all(-1) & (cross[..., 2].abs() > 1e-4)


def _normal_scale(pred, truth, valid, truth_cells, stride):
    cells = truth_cells.unfold(1, stride, 1).unfold(2, stride, 1).all(dim=(-1, -2))
    corners = torch.stack(_corners(valid, stride), dim=-1).all(dim=-1)
    pred_n, pred_ok = _triangle_normals(pred, stride)
    true_n, true_ok = _triangle_normals(truth, stride)
    mask = (cells & corners)[..., None] & pred_ok & true_ok
    dot = (pred_n * true_n).sum(dim=-1).clamp(-1., 1.)
    count = mask.sum()
    loss = torch.where(mask, 1. - dot, 0.).sum() / count.clamp_min(1)
    return loss, count, pred_n, true_n, dot, mask


def _blocks(field, side):
    height, width = (dim // side * side for dim in field.shape[1:3])
    tail = field.shape[3:]
    return (field[:, :height, :width].reshape(field.shape[0], height // side, side, width // side, side, *tail)
            .transpose(2, 3).flatten(0, 2).flatten(1, 2))


def _fit_graph_plane(blocks):
    center = blocks.mean(dim=-2)
    xy, up = (blocks - center[:, None]).split((2, 1), dim=-1)
    x, y = xy.unbind(-1)
    xx, yy, xy_sum = x.square().sum(-1), y.square().sum(-1), (x * y).sum(-1)
    xu, yu = (x * up[..., 0]).sum(-1), (y * up[..., 0]).sum(-1)
    det = xx * yy - xy_sum.square()
    ok = det > (1e-4 * xx * yy).clamp_min(1e-6)
    denom = torch.where(ok, det, 1.)
    slopes = torch.stack(((yy * xu - xy_sum * yu) / denom, (xx * yu - xy_sum * xu) / denom), dim=-1)
    return center, slopes, ok


def _plane_distances(points, center, slopes):
    delta = points - center[:, None]
    return (delta[..., 2] - (delta[..., :2] * slopes[:, None]).sum(-1)) / (
        1. + slopes.square().sum(-1)).sqrt()[:, None]


@torch.no_grad()
def plane_diagnostics(pred, truth, valid, truth_cells, side, max_rms_m):
    if side > min(truth.shape[1:3]):
        return 0, None, None
    pred_blocks, truth_blocks = _blocks(pred, side), _blocks(truth, side)
    valid_blocks = _blocks(valid, side).all(-1)
    cells = torch.nn.functional.pad(truth_cells, (0, 1, 0, 1), value=False)
    inner = _blocks(cells, side).reshape(-1, side, side)[:, :-1, :-1].all(dim=(-1, -2))
    truth_center, truth_slopes, true_ok = _fit_graph_plane(truth_blocks)
    pred_center, pred_slopes, pred_ok = _fit_graph_plane(pred_blocks)
    truth_rms = _plane_distances(truth_blocks, truth_center, truth_slopes).square().mean(dim=-1).sqrt()
    keep = valid_blocks & inner & true_ok & pred_ok & (truth_rms <= max_rms_m)
    count = int(keep.sum())
    if not count:
        return 0, None, None
    absolute = _plane_distances(pred_blocks[keep], truth_center[keep], truth_slopes[keep])
    ripple = _plane_distances(pred_blocks[keep], pred_center[keep], pred_slopes[keep])
    return count, float(absolute.square().mean(dim=-1).sqrt().mean()), float(ripple.square().mean(dim=-1).sqrt().mean())


def surface_shape(pred, truth, pred_valid, truth_valid, options, *, export=False, raised=None):
    """Return differentiable normal loss and detached diagnostics."""
    pred_valid = pred_valid & pred.isfinite().all(-1)
    truth_valid = truth_valid & truth.isfinite().all(-1)
    pred = torch.where(pred_valid[..., None], pred.float(), 0.)
    truth = torch.where(truth_valid[..., None], truth.float(), 0.)
    valid = pred_valid & truth_valid
    truth_cells = _cell_support(truth, truth_valid, options["normal_max_jump_m"])
    losses, counts = [], []
    for stride in options["normal_scales"]:
        loss, count, pred_n, true_n, dot, mask = _normal_scale(pred, truth, valid, truth_cells, stride)
        if raised is not None:
            # Use only cells whose four corners belong to the raised region.
            group = torch.stack(_corners(raised, stride), dim=-1).all(-1)[..., None]
            raised_mask = mask & group
            other_mask = mask & ~group
            raised_count, other_count = raised_mask.sum(), other_mask.sum()
            delta = 1. - dot
            raised_loss = torch.where(raised_mask, delta, 0.).sum() / raised_count.clamp_min(1)
            other_loss = torch.where(other_mask, delta, 0.).sum() / other_count.clamp_min(1)
            balanced = (raised_loss + other_loss) / ((raised_count > 0).int() + (other_count > 0).int()).clamp_min(1)
            fraction = options["structure"]["normal_balance"]
            loss = (1. - fraction) * loss + fraction * balanced
        losses.append(loss)
        counts.append(count)
        if stride == 1:
            with torch.no_grad():
                angles = torch.rad2deg(torch.atan2(torch.linalg.cross(pred_n, true_n).norm(dim=-1), dot))
                angles = torch.where(mask, angles, 0.)
                angular_count = int(count)
                angular_mae = float(angles.sum() / count) if angular_count else None
                if export:
                    angle_map = angles.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
                    angle_valid = mask.any(dim=-1)
    support = torch.stack(counts)
    loss = torch.stack(losses).sum() / support.count_nonzero().clamp_min(1)
    plane_count, plane_error, ripple = plane_diagnostics(
        pred.detach(), truth, valid, truth_cells, options["plane_block"], options["plane_max_truth_rms_m"],
    )
    metrics = {"normal_angle_deg": angular_mae, "plane_distance_rms_m": plane_error, "plane_ripple_rms_m": ripple}
    counts = {"height_normal": int(support.sum()), "normal_angle_deg": angular_count, "plane_blocks": plane_count}
    preview = {"normal_error_deg": angle_map.cpu(), "normal_valid": angle_valid.cpu()} if export else {}
    return loss, counts, metrics, preview
