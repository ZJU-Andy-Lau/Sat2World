"""Full-frame assembly, diagnostics and native/virtual views."""
from copy import deepcopy
import json
import time

import numpy as np
from PIL import Image
import rasterio
import torch

from dataset.io import height_tif_handles, read_height_tif, read_image_tif
from engine.full_frame_block_index import export_block_overviews
from engine.height_visualization import HEIGHT_PERCENTILES, height_image, height_percentile_range, height_range
from geometry.enu_scene_calibration import calibrate
from geometry.enu_mosaic import check_views, merge_windows
from geometry.phase1_geometry import ecef, unproject
from dataset.phase1_dataset import cached_rpc
from scripts.phase1_match import atomic_json


def write_map(path, image, **geo):
    arr = np.asarray(image, np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=arr.shape[2],
                       dtype="float32", nodata=np.nan, tiled=True, compress="deflate", predictor=3, **geo) as dst:
        dst.write(arr.transpose(2, 0, 1))


def preview(path, arr):
    image = np.empty(arr.shape, dtype=np.uint8)
    for start in range(0, len(arr), 256):
        chunk = arr[start:start+256]
        image[start:start+256] = np.clip(np.nan_to_num(chunk)*255+.5, 0, 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def ply(path, points, rgb):
    data = np.empty(len(points), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    data["xyz"] = points
    data["rgb"] = np.clip(rgb*255, 0, 255)
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(points) +
                 "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                 "property uchar green\nproperty uchar blue\nend_header\n").encode())
        data.tofile(f)


def truth_metrics(view, frame, xyz, mask, heights, device):
    """Reconstruct independent truth from the original RPC and ellipsoid heights, never A_use."""
    rpc = deepcopy(cached_rpc(view.rpc_path))
    rpc.to_gpu(device)
    valid = torch.from_numpy(mask).to(device)
    pred = torch.from_numpy(xyz).to(device)
    z = heights.to(device)
    center = frame.center_ecef.to(device)
    rotation = frame.rotation.to(device)
    chunks = []
    for rc in valid.nonzero().split(131072):
        if not len(rc):
            continue
        idx = tuple(rc.T)
        world, ok, _ = unproject(rpc, rc.double(), z[idx], torch.eye(3, dtype=torch.double, device=device),
                                 tolerance=.003)
        truth = (ecef(world)-center) @ rotation.T
        chunks.append((pred[idx]-truth)[ok])
    if not chunks:
        return {}
    diff = torch.cat(chunks)
    if not len(diff):
        return {}
    return dict(xyz_evaluated=len(diff), xy_mae_m=float(diff[:, :2].norm(dim=1).mean()),
                xyz_mae_m=float(diff.norm(dim=1).mean()), up_mae_m=float(diff[:, 2].abs().mean()),
                xyz_p95_m=float(diff.norm(dim=1).quantile(.95)))


def export_window_heights(root, group, xyz, valid, frame, views, *, evaluate, open_height):
    """Visualize the real unfused reconstruction in the original window pixel grids."""
    name = f"block_{group['cache'].removesuffix('.pt')}"
    directory = root/name
    directory.mkdir(parents=True, exist_ok=True)
    good = valid.bool() & xyz.isfinite().all(-1)
    heights = torch.full(good.shape, float("nan"), dtype=torch.float32)
    if good.any():
        points = xyz[good]
        heights[good] = torch.cat([frame.to_geodetic(chunk)[:, 2].float() for chunk in points.split(262144)])
    heights = heights.numpy()
    good = np.isfinite(heights)
    limits = height_range(heights, good)
    rows = []
    for j, (i, win) in enumerate(zip(group["ids"], group["windows"], strict=True)):
        view_dir = directory/f"view_{i}"
        view_dir.mkdir(exist_ok=True)
        height_image(heights[j], good[j], limits).save(view_dir/"height.png")
        row = dict(view_id=i, window_rc_hw=list(win), prediction_valid_pixels=int(good[j].sum()),
                   prediction=f"view_{i}/height.png")
        if evaluate:
            path = views[i].height_path
            truth, truth_valid = read_height_tif(path, window=tuple(win), raster=open_height(path))
            truth, truth_valid = truth[0].numpy(), truth_valid[0].bool().numpy()
            if truth.shape != heights[j].shape:
                raise ValueError(f"truth height shape differs from {name} view {i}")
            height_image(truth, truth_valid, limits).save(view_dir/"height_truth.png")
            row.update(truth=f"view_{i}/height_truth.png", truth_valid_pixels=int(truth_valid.sum()))
        rows.append(row)
    record = dict(block_id=name, directory=name, included_in_fusion="failure" not in group,
                  status="rejected" if "failure" in group else "fused", failure=group.get("failure"),
                  height_color_range_m=limits, height_color_percentiles=HEIGHT_PERCENTILES, views=rows)
    atomic_json(directory/"metadata.json", record)
    return record


def export_geometry(out, work, views, frame, args, device, *, truth_views=None):
    from pyproj import Transformer
    root = out/"geometry"
    root.mkdir(exist_ok=True)
    lat, lon = frame.origin[:2].tolist()
    epsg = (32600 if lat >= 0 else 32700) + min(60, int((lon+180)//6)+1)
    transformer = Transformer.from_crs(4326, epsg, always_xy=True)
    reports, cloud, colors, utm = {}, [], [], []
    # Pool actual valid pixels across views, so the scene percentiles are
    # pixel-weighted rather than an average of separate view percentiles.
    predicted_heights = np.empty(sum(np.count_nonzero(v["valid"]) for v in work.values()), np.float32)
    height_count = 0
    for i, v in work.items():
        good = v["valid"]
        print(f"[geometry] exporting view {i}", flush=True)
        directory = root/f"view_{i}"
        directory.mkdir(exist_ok=True)
        xyz = v["xyz"]
        height = np.full(good.shape, np.nan, np.float32)
        info = reports[i] = {"coverage": float(good.mean()), "confirmed": float((v["hits"] > 0).mean())}
        if good.any():
            pts = torch.from_numpy(xyz[good])
            geo = torch.cat([frame.to_geodetic(chunk) for chunk in pts.split(262144)]).numpy()
            height[good] = geo[:, 2]
            trusted = (v["hits"] > 0) & (v["hits"] >= v["conflicts"])
            valid_geo = geo[trusted[good]]
            east, north = transformer.transform(valid_geo[:, 1], valid_geo[:, 0])
            utm.append(np.column_stack((east, north, valid_geo[:, 2])))
            cloud.append(xyz[trusted])
            colors.append(read_image_tif(views[i].image_path).permute(1, 2, 0).numpy()[trusted])
            finite = v["reprojection"][np.isfinite(v["reprojection"])]
            if len(finite):
                info["self_reprojection_mae_px"] = float(finite.mean())
            overlap = good & (v["count"] > 1)
            if overlap.any():
                info["overlap_deviation_m"] = float(v["spread"][overlap].mean())
        values = height[good & np.isfinite(height)]
        predicted_heights[height_count:height_count+len(values)] = values
        height_count += len(values)
        write_map(directory/"height_ellipsoid_m.tif", height)
        write_map(directory/"points_enu.tif", np.where(good[..., None], xyz, np.nan))
        write_map(directory/"support.tif", np.stack([good, v["count"], v["hits"], v["conflicts"],
                                                     v["spread"], v["reprojection"]], -1))
        preview(directory/"confirmed.png", v["hits"] > 0)
    limits = height_percentile_range(predicted_heights[:height_count], overwrite_input=True)
    del predicted_heights
    # All views share the same prediction-derived range. Read each exported
    # height map in turn instead of retaining a second scene-sized raster set.
    for i, v in work.items():
        directory = root/f"view_{i}"
        with rasterio.open(directory/"height_ellipsoid_m.tif") as src:
            height = src.read(1)
        good = np.isfinite(height)
        height_image(height, good, limits).save(directory/"height.png")
        if args.evaluate:
            truth_view = (truth_views or views)[i]
            gt, valid = read_height_tif(truth_view.height_path)
            truth, truth_valid = gt[0].numpy(), valid[0].bool().numpy()
            height_image(truth, truth_valid, limits).save(directory/"height_truth.png")
            mask = good & truth_valid
            if mask.any():
                info = reports[i]
                info.update(truth_metrics(truth_view, frame, v["xyz"], mask, gt[0], device))
                error = height-truth
                error[~mask] = np.nan
                info.update(height_mae_m=float(np.abs(error[mask]).mean()),
                            height_rmse_m=float(np.sqrt(np.square(error[mask]).mean())),
                            height_p95_m=float(np.quantile(np.abs(error[mask]), .95)), evaluated=int(mask.sum()))
                write_map(directory/"height_error_m.tif", error)
                preview(directory/"height_abs_error.png", np.abs(error)/5)
    if not cloud or not sum(map(len, cloud)):
        return reports, {"confirmed_points": 0, "height_color_range_m": limits,
                         "height_color_percentiles": HEIGHT_PERCENTILES}
    points, color, coords = map(np.concatenate, (cloud, colors, utm))
    res = args.dsm_resolution
    x0 = np.floor(coords[:, 0].min()/res)*res
    y0 = (np.floor(coords[:, 1].max()/res)+1)*res
    cols = np.floor((coords[:, 0]-x0)/res).astype(int)
    rows = np.floor((y0-coords[:, 1])/res).astype(int)
    shape = (rows.max()+1, cols.max()+1)
    if int(shape[0])*int(shape[1]) > 100_000_000:
        raise ValueError("DSM grid exceeds 100M cells, increase --dsm-resolution")
    z = np.full(shape, -np.inf)
    np.maximum.at(z, (rows, cols), coords[:, 2])
    z[~np.isfinite(z)] = np.nan
    counts = np.bincount(rows*shape[1]+cols, minlength=np.prod(shape)).reshape(shape)
    geo = dict(crs=f"EPSG:{epsg}", transform=rasterio.transform.from_origin(x0, y0, res, res))
    write_map(root/"dsm_ellipsoid_m.tif", z, **geo)
    write_map(root/"dsm_count.tif", counts, **geo)
    height_image(z, np.isfinite(z), limits).save(root/"dsm.png")
    # Keep distinct elevation layers at the same E,N. Average only within a small 3D voxel.
    voxels = np.floor((points-points.min(0))/max(.15, res*.6)).astype(np.int64)
    keys = np.ravel_multi_index(voxels.T, voxels.max(0)+1)
    _, labels = np.unique(keys, return_inverse=True)
    labels = labels.reshape(-1)
    n = np.bincount(labels)
    def reduce(values):
        return np.stack([np.bincount(labels, weights=v)/n for v in values.T], axis=-1)
    ply(root/"cloud_enu.ply", reduce(points), reduce(color))
    return reports, {"confirmed_points": len(points), "voxels": len(n), "epsg": epsg, "resolution_m": res,
                     "height_color_range_m": limits, "height_color_percentiles": HEIGHT_PERCENTILES}


def assemble_field(work, options, out, device):
    root = out/"gaussians"
    root.mkdir(exist_ok=True)
    parts = []
    for i, v in work.items():
        attr = v.pop("attrs")
        use = v["valid"] & (attr[..., 7] > 0)
        # Preserve single-view boundaries. Reject points contradicted by multiple
        # other views when no view confirms their depth.
        use &= (v["hits"] > 0) | (v["conflicts"] < 2)
        centers = v["xyz"] if options["center"] == "final" else v["ray"]
        values = np.concatenate((centers[use], attr[use]), -1)
        budget = options.get("opacity_reference_budget")
        if budget is not None:
            count = v["density"][use].astype(np.float32)
            reference = np.minimum(budget, count*options["opacity_reference_side"]**2)
            factor = np.minimum(1., reference/(count*512**2))
            values[:, 10] = -np.expm1(factor*np.log1p(-values[:, 10].clip(0, 1-1e-6)))
        np.savez(root/f"view_{i}.npz", gaussians=values, pixel_rc=np.column_stack(np.where(use)).astype(np.int32))
        parts.append(torch.from_numpy(values))
    if not sum(map(len, parts)):
        raise ValueError("empty Gaussian field")
    atomic_json(root/"format.json", {"coordinates": "scene ENU (m), origin in ../run.json", "quaternion": "wxyz",
                "columns": ["east", "north", "up", "sx", "sy", "sz", "qw", "qx", "qy", "qz", "alpha", "r", "g", "b"],
                "pixel_rc": "source pixel centres (row,column), zero based"})
    return torch.cat(parts).to(device)


def render_all(out, field, views, rpcs, corrections, args):
    from render.full_frame_gaussians import render_scene
    from render.enu_gaussians import low_angle_camera
    rows = {}
    def render(name, camera, hw, view=None, heldout=False):
        print(f"[render] {name} {hw}", flush=True)
        directory = out/"renders"/name
        directory.mkdir(exist_ok=True, parents=True)
        result = render_scene(field, camera, hw, args.render_tile)
        if not np.isfinite(result).all():
            raise ValueError(f"non-finite render at {name}")
        rgb, alpha = result[..., :3], result[..., 5]
        preview(directory/"rgb.png", rgb)
        preview(directory/"alpha.png", alpha)
        write_map(directory/"up_depth_m.tif", np.where(alpha[..., None] > .05, result[..., 3:5], np.nan))
        row = rows[name] = dict(coverage=float((alpha>.05).mean()), resolution_hw=list(hw))
        if view:
            import cv2
            target, good = read_image_tif(view.image_path, return_valid_mask=True)
            target = target.permute(1, 2, 0).numpy()
            good = good.numpy()
            error = rgb-target
            preview(directory/"comparison.png", np.concatenate((target, rgb, np.abs(error)*3), axis=1))
            if good.any():
                # Evaluate on a fixed mask, including visible failures and missing coverage.
                blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
                x, y = blur(rgb), blur(target)
                ssim = ((2*x*y+.01**2)*(2*(blur(rgb*target)-x*y)+.03**2) /
                        ((x*x+y*y+.01**2)*(blur(rgb*rgb)+blur(target*target)-x*x-y*y+.03**2)))
                # Only neighbour pairs whose two original pixels are valid.
                gradients = [np.abs(np.diff(error, axis=1))[good[:, 1:] & good[:, :-1]],
                             np.abs(np.diff(error, axis=0))[good[1:] & good[:-1]]]
                gradients = [float(x.mean()) for x in gradients if x.size]
                row.update(heldout=heldout, psnr=float(-10*np.log10(max(1e-12, np.square(error[good]).mean()))),
                           ssim=float(ssim[good].mean()), mae=float(np.abs(error[good]).mean()),
                           gradient_mae=float(np.mean(gradients)) if gradients else None)
        else:
            row.update(K_512=camera.K.tolist(), w2c=camera.w2c.tolist())
    if args.render_satellites:
        for i, view in views.items():
            camera = (rpcs[i], torch.from_numpy(corrections.get(i, np.eye(3))))
            render(f"satellite_{i}", camera, view.full_hw, view, i in args.holdout)
    bounds = torch.stack((field[:, :3].amin(0), field[:, :3].amax(0)))
    for az in (0, 90, 180, 270):
        camera = low_angle_camera(bounds, 45, azimuth_deg=az)
        name = f"e45_a{az}"
        render(name, camera, (args.low_side,)*2)
        rows[name].update(elevation_deg=45, azimuth_deg=az)
    # A resumed run may contain renders from the previous output policy.
    # Remove only the known generated files, after the new renders succeed.
    obsolete = [f"e20_a{az}" for az in (0, 90, 180, 270)] + ["e90_a0"]
    if not args.render_satellites:
        obsolete += [f"satellite_{i}" for i in views]
    for name in obsolete:
        directory = out/"renders"/name
        if directory.is_dir() and not directory.is_symlink():
            for file in ("rgb.png", "alpha.png", "up_depth_m.tif", "comparison.png"):
                (directory/file).unlink(missing_ok=True)
            if not any(directory.iterdir()):
                directory.rmdir()
    return rows


def reconstruct(model, cfg, kind, device, precision, args, all_views, views, groups, observations,
                frame, ref, rpcs, start, *, truth_views=None, truth_frame=None, truth_tracks=None, perturbation=None):
    out = args.output
    print(f"[calibrate] fitting full-frame affines with {args.correction}", flush=True)
    corrections, calibration = calibrate(views, ref, observations, rpcs, args.correction)
    atomic_json(out/"calibration.json", calibration)
    print("[calibrate]", {i: v["selected"] for i, v in calibration.items()}, flush=True)
    applied = [i for i, row in calibration.items() if row["applied_max_shift_px"] > 1e-6]
    if not applied:
        print("[calibrate] No non-identity correction applied; inspect calibration.json for reasons", flush=True)
    track_metrics = None
    if args.evaluate:
        from engine.full_frame_track_evaluation import evaluate_calibration_tracks

        track_metrics = evaluate_calibration_tracks(all_views, truth_frame or frame, corrections, out/"calibration_tracks", args,
                                                    truth_views=truth_views, tracks=truth_tracks)
    usable = [g for g in groups if "failure" not in g]
    block_root = out/"geometry"/"blocks"
    block_root.mkdir(parents=True, exist_ok=True)
    block_records = {}
    with height_tif_handles() as open_height:
        def export_window(group, xyz, valid):
            record = export_window_heights(block_root, group, xyz, valid, frame, truth_views or views,
                                           evaluate=args.evaluate, open_height=open_height)
            block_records[record["block_id"]] = record

        work = merge_windows(model, cfg, kind == "gaussians", usable, views, corrections, frame, device, precision,
                             out/"cache", export_window=export_window)
    block_rows = []
    for index, group in enumerate(groups):
        name = f"block_{index:06d}"
        row = block_records.get(name)
        if row is None:
            if "cache" in group:
                raise RuntimeError(f"missing height export for encoded {name}")
            row = dict(block_id=name, status="not_encoded", included_in_fusion=False, failure=group.get("failure"),
                       views=[dict(view_id=i, window_rc_hw=list(win))
                              for i, win in zip(group["ids"], group["windows"], strict=True)])
        block_rows.append(row)
    overviews = export_block_overviews(block_root, views, block_rows)
    block_summary = dict(planned=len(groups), exported=len(block_records), index="geometry/blocks/index.json",
                         overview_images=overviews)
    atomic_json(block_root/"index.json", {**block_summary, "height_color_percentiles": HEIGHT_PERCENTILES,
                                          "blocks": block_rows})
    (out/"windows.jsonl").write_text("".join(json.dumps(g)+"\n" for g in groups))
    usable = [g for g in usable if "failure" not in g]
    if not usable:
        raise ValueError("all groups failed corrected footprint checks, see windows.jsonl")
    check_views(work, rpcs, corrections, device)
    reports, scene = export_geometry(out, work, views, frame, args, device, truth_views=truth_views)
    summary = dict(views=reports, scene=scene, groups=len(usable), failed=len(groups)-len(usable),
                   block_height_visualization=block_summary,
                   min_iou=min(g["iou"] for g in usable), min_corrected_iou=min(g["corrected_iou"] for g in usable),
                   calibration=dict(requested=getattr(args, "correction_requested", args.correction),
                                    method=args.correction, applied_views=applied,
                                    status="applied" if applied else "identity_only"))
    if track_metrics is not None:
        summary["calibration_tracks"] = {key: track_metrics[key] for key in
                                         ("status", "generated_tracks", "paired_tracks", "paired_observations", "overall",
                                          "correction_status", "applied_correction_views")}
    if perturbation is not None:
        summary["rpc_perturbation"] = {key: perturbation[key] for key in ("bounds_px", "mode", "seed", "clean_reference")}
        summary["rpc_perturbation"]["reference_perturbation_px"] = perturbation["views"][str(ref)]["max_corner_displacement_px"]
    atomic_json(out/"geometry.json", summary)
    if kind == "gaussians":
        field = assemble_field(work, cfg["stage4"], out, device)
        del work
        if args.export_ply:
            from render.enu_gaussian_io import _write_ply
            x = field.cpu().numpy()
            _write_ply(out/"gaussians"/"scene.ply", dict(means=x[:, :3], scales=x[:, 3:6],
                                                       quats=x[:, 6:10], alpha=x[:, 10], rgb=x[:, 11:]))
            del x
        summary.update(gaussians=len(field), renders=render_all(out, field, all_views, rpcs, corrections, args))
    summary["elapsed_s"] = time.monotonic()-start
    summary["peak_cuda_mib"] = torch.cuda.max_memory_allocated()/2**20
    atomic_json(out/"summary.json", summary)
    lines = [f"# 场景 {args.scene_id} 整景推理", "", f"参考视图为 {ref}，完成 {len(usable)}/{len(groups)} 组。",
             f"融合窗口最小 IoU 在校正前为 {summary['min_iou']:.4f}，校正后为 {summary['min_corrected_iou']:.4f}。",
             f"高程先验为 {args.height_mode or args.height_dsm or args.height_m}。",
             f"实际校正方法为 {args.correction}，应用非单位校正的视图有 {len(applied)}/{len(views)} 张。",
             "[逐视校正矩阵和回退原因](calibration.json)", "",
             "| 视图 | 校正 | 有效覆盖 | 多视确认覆盖 | 高程 MAE (m) | XY MAE (m) | XYZ MAE (m) | 高程图 |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for i, v in reports.items():
        scores = " | ".join(f"{v[key]:.3f}" if key in v else "—" for key in ("height_mae_m", "xy_mae_m", "xyz_mae_m"))
        truth_link = f" · [真值](geometry/view_{i}/height_truth.png)" if args.evaluate else ""
        lines.append(f"| {i} | {calibration[i]['selected']} | {v['coverage']:.2%} | {v['confirmed']:.2%} | "
                     f"{scores} | [预测](geometry/view_{i}/height.png){truth_link} |")
    if scene["height_color_range_m"] is not None:
        lo, hi = scene["height_color_range_m"]
        lines += ["", f"全场景预测高程 P1–P99 色阶范围为 {lo:.3f} 至 {hi:.3f} m，真值图使用同一色阶。"]
    lines += ["", f"逐块高程已导出 {block_summary['exported']}/{block_summary['planned']} 组，块内共用预测色阶。",
              "[推理块高程索引](geometry/blocks/index.json)",
              "", "原图分块定位图的六位编号对应 `block_<编号>`，相同窗口的多个编号合并显示。R 表示未参与融合，X 表示未完成编码。", ""]
    for i, pages in overviews.items():
        links = " · ".join(f"[第 {n} 页](geometry/blocks/{page})" for n, page in enumerate(pages, 1))
        lines.append(f"- 视图 {i}{'（参考视图）' if int(i) == ref else ''} {links}")
    if scene["confirmed_points"]:
        lines += ["", "[整景点云](geometry/cloud_enu.ply) · [DSM](geometry/dsm.png)"]
    if track_metrics is not None:
        lines += ["", "## 几何校正 tracks 评估", f"共同求解 tracks 数 {track_metrics['paired_tracks']}，状态 `{track_metrics['status']}`。",
                  "[重投影误差表格及原图箭头](calibration_tracks/report.md)"]
    if perturbation is not None:
        lines += ["", "[逐视 RPC 扰动矩阵和其真值逆变换](rpc_perturbation.json)"]
    for name, row in summary.get("renders", {}).items():
        label = "留出" if row.get("heldout") else "回渲染" if "psnr" in row else "合成视角"
        h, w = row["resolution_hw"]
        lines += ["", f"### {name} · {label}", f"分辨率 {w}×{h}，覆盖率 {row['coverage']:.2%}"]
        if "psnr" in row:
            lines.append(f"PSNR {row['psnr']:.2f} dB，SSIM {row['ssim']:.4f}")
        lines.append(f"![{name}](renders/{name}/rgb.png)")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"[done] {out}/report.md ({summary['elapsed_s']:.1f}s)", flush=True)
    return summary
