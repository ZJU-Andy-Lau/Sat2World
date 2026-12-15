"""Evaluate Sat2World ENU checkpoints on a separate TIFF or H5 test split."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import torch

from dataset.io import load_or_build_scene_index
from engine.enu_ddp import _scene_loader, amp_context, resolve_precision
from engine.enu_evaluation import EvaluationSamples, geometry_metrics, merge_matching, save_geometry, summarize
from geometry.enu_bundle import pixel_affine
from loss.phase1_objective import MatchStatistics
from scripts.phase1_match import (
    affine_only_stage, atomic_json, enu_data_config, phase_name, run_metadata, run_objective, stage3, to_device,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--test-root", type=Path, help="Scene directory of the independent TIFF test split")
    data.add_argument("--test-h5", type=Path, help="Packed Sat2World H5 of the independent test split")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--omega-weights", type=Path, default=Path("weights/vggt_omega_1b_512.pt"))
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory for this test")
    parser.add_argument("--data-index-cache", type=Path, default=Path("work_dirs/enu_data_index"))
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--scene-ids", type=int, nargs="+")
    parser.add_argument("--crops-per-scene", type=int, default=2)
    parser.add_argument("--source-views", type=int, choices=(3, 4, 5), default=3)
    parser.add_argument("--heldout-views", type=int, choices=(0, 1, 2), default=2,
                        help="Maximum extra satellite views; zero is available for geometry-only evaluation")
    parser.add_argument("--rpc", choices=("clean", "perturbed", "both"), default="both")
    parser.add_argument("--perturb-px", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--workers", type=int, default=2, help="Spawned CPU crop workers, 0 for serial")
    parser.add_argument("--visualize-per-scene", type=int, default=1)
    parser.add_argument("--render-side", type=int, choices=(128, 256, 512))
    parser.add_argument("--prediction-side", type=int, choices=(128, 256, 512))
    parser.add_argument("--max-gaussians", type=int)
    parser.add_argument("--low-view", type=float, nargs=2, action="append", metavar=("ELEVATION", "AZIMUTH"),
                        help="Repeat to set synthetic views; default is four combinations of 20 or 45 degrees")
    parser.add_argument("--export-gaussians", action="store_true", help="Save NPZ and PLY for visualized crops")
    args = parser.parse_args()
    if args.crops_per_scene < 1 or min(args.workers, args.visualize_per_scene, args.seed) < 0:
        parser.error("invalid crop count, workers, seed or visualization count")
    if args.max_gaussians is not None and args.max_gaussians < args.source_views:
        parser.error("--max-gaussians must cover every source view")
    if args.perturb_px and (not all(math.isfinite(x) for x in args.perturb_px)
                            or not 0 < args.perturb_px[0] <= args.perturb_px[1]):
        parser.error("--perturb-px requires 0 < MIN <= MAX")
    low_views = args.low_view or [(20., 45.), (20., 225.), (45., 135.), (45., 315.)]
    if any(not (0 < up < 90 and 0 <= az < 360) for up, az in low_views):
        parser.error("low-view elevation must be in (0,90), azimuth in [0,360)")
    args.low_view = sorted(set(map(tuple, low_views)))
    return args


def checkpoint_kind(state):
    cfg, weights = state["config"], state["model"]
    if cfg.get("pipeline") != "enu" or cfg["data"].get("min_footprint_iou") is None:
        raise ValueError("evaluation requires a checkpoint using the online ENU crop pipeline")
    heads = {key for key in ("gaussian", "multiview_decoder") if key in weights}
    if heads:
        if len(heads) != 1 or "geometry" not in weights or not cfg.get("stage4") or not stage3(cfg):
            raise ValueError("incomplete or inconsistent Gaussian checkpoint")
        return "gaussians", weights
    if state["phase"] == "enu_stage4_gaussians_v1":
        if "geometry" not in weights or not stage3(cfg):
            raise ValueError("checkpoint has neither a Gaussian head nor a usable ENU geometry state")
        return "geometry", weights["geometry"]
    if state["phase"] != phase_name(cfg):
        raise ValueError("checkpoint phase differs from its ENU configuration")
    return "geometry", weights


def load_model(args, state, kind, weights, device):
    cfg = state["config"]
    if kind == "gaussians":
        from model.enu_stage4_gaussians import ENUGaussianModel

        model = ENUGaussianModel(args.omega_weights, cfg)
        required = model.trainable_state().keys()
        if weights.keys() != required:
            raise ValueError(f"Gaussian checkpoint keys differ from config (expected {sorted(required)})")
        # Training checkpoints use this phase tag. Validate it before loading every head.
        if state["phase"] != "enu_stage4_gaussians_v1":
            raise ValueError("unsupported Gaussian checkpoint phase")
        model.initialize(state)
    else:
        if stage3(cfg):
            from model.enu_stage3_reconstruction import ENUStage3Reconstructor

            model = ENUStage3Reconstructor(args.omega_weights, cfg["model"], cfg["geometry"],
                                           cfg["data"]["fit"]["up_range_m"], ray_up_m=cfg["data"]["ray_up_m"])
        elif affine_only_stage(cfg) and cfg["geometry"].get("cross_view_rays"):
            from model.enu_cross_view_calibrator import ENUCrossViewCalibrator

            model = ENUCrossViewCalibrator(args.omega_weights, cfg["model"], cfg["geometry"])
        elif affine_only_stage(cfg):
            from model.enu_calibrator import ENUCameraCalibrator

            model = ENUCameraCalibrator(args.omega_weights, cfg["model"], cfg["geometry"])
        elif cfg["training_stage"] == "geometry":
            from model.enu_reconstruction import ENUReconstructor

            if cfg["geometry"].get("known_matches"):
                raise ValueError("this legacy geometry checkpoint requires ground-truth matches at inference")
            model = ENUReconstructor(args.omega_weights, cfg["model"], cfg["geometry"])
        else:
            from model.enu_matcher import ENUMatcher

            model = ENUMatcher(args.omega_weights, cfg["model"])
        model.load_trainable_state(weights)
    return model.to(device).eval()


def _geometry(model, kind, sample, cfg, device, precision, visual):
    inputs, labels = to_device(sample, device)
    surface = None
    with amp_context(device, precision):
        if stage3(cfg):
            from loss.enu_stage3_objective import stage3_objective

            if kind == "gaussians":
                geometry = model.geometry
                encoded, affine, surface = model.prepare_surface(inputs, sample["geometry"]["cameras"])
            else:
                geometry = model
                encoded = model.encode(inputs)
                affine = model.predict_affines(encoded[3][0], return_raw_reference=True)
                surface = model.reconstruct(inputs, sample["geometry"]["cameras"], encoded=encoded,
                                            affine_prediction=affine, return_rpc_surface=True)
            _, _, supports, stats, examples, extra = stage3_objective(
                geometry, inputs, labels, sample["geometry"], cfg, encoded=encoded, affine_prediction=affine,
                surface=surface, export=visual,
            )
            artifact = extra.pop("export", {})
            artifact["correction_crop"] = pixel_affine(affine[0]).cpu()
        elif affine_only_stage(cfg):
            from loss.enu_affine_objective import affine_objective

            encoded = model.encode(inputs)
            affine = model.predict_affines(encoded[3][0], return_raw_reference=True)
            _, _, supports, stats, examples, extra = affine_objective(
                model, inputs, labels, sample["geometry"], cfg, encoded=encoded, affine_prediction=affine, export=visual,
            )
            artifact = extra.pop("export", {})
            artifact["correction_crop"] = pixel_affine(affine[0]).cpu()
        else:
            legacy_dense = cfg["training_stage"] == "geometry"
            _, _, supports, stats, examples, extra = run_objective(
                model, inputs, labels, sample, cfg, export=visual or legacy_dense,
            )
            artifact = extra.pop("export", {})
            if legacy_dense:
                surface = {"up": artifact["height_up_m"], "points": artifact["dense_enu_m"],
                           "valid": artifact["dense_valid"], "image_valid": artifact["dense_valid"]}
    details = {key: value for key, value in extra.items() if isinstance(value, (int, float))}
    details.update(geometry_metrics({"export": artifact}, surface, sample))
    return inputs, surface, stats, supports, examples, artifact, details


def _index(args, data, conditions):
    if args.test_h5:
        from dataset.h5_data import H5Data

        archive = H5Data(args.test_h5)
        scenes = archive.remap_scenes(archive.scenes)
    else:
        scenes = load_or_build_scene_index(args.test_root, args.data_index_cache)
    if args.scene_ids:
        wanted = set(args.scene_ids)
        missing = wanted - {scene.scene_id for scene in scenes}
        if missing:
            raise ValueError(f"Unknown test scene IDs {sorted(missing)}")
        scenes = [scene for scene in scenes if scene.scene_id in wanted]
    return EvaluationSamples(scenes, data, args.seed, args.crops_per_scene, args.source_views, args.heldout_views, conditions)


def _safe(value):
    if isinstance(value, dict):
        return {key: _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _summary(rows, conditions, matching):
    result = {}
    for condition in conditions:
        selected = [row for row in rows if row.get("rpc_condition") == condition]
        successful = [row for row in selected if row["status"] == "ok"]
        scenes = defaultdict(list)
        for row in selected:
            scenes[row["scene"]].append(row)

        def aggregate(entries):
            ok = [row for row in entries if row["status"] == "ok"]
            targets = [t for row in ok for t in row.get("render", {}).get("targets", ())]
            render_ok = [t for t in targets if t["status"] == "ok"]
            return {"crops": len(entries), "usable_crops": len(ok),
                    "heldout_targets_ok": len(render_ok), "heldout_targets_total": sum(len(row["targets"]) for row in ok if "render" in row),
                    "matching": summarize([row["matching"] for row in ok]),
                    "geometry": summarize([row["geometry"] for row in ok]),
                    "render": summarize([t["metrics"] for t in render_ok])}

        aggregate_all = aggregate(selected)
        aggregate_all["matching_micro"] = {
            k: v for k, v in matching[condition].report().items() if v is not None
        }
        aggregate_all["scenes"] = {scene: aggregate(entries) for scene, entries in sorted(scenes.items())}
        aggregate_all["visualized_crops"] = sum(bool(row.get("visualization")) for row in successful)
        result[condition] = aggregate_all
    comparable = defaultdict(dict)
    for row in rows:
        if row["status"] == "ok":
            comparable[row["slot"]][row["rpc_condition"]] = row
    geodelta, matchdelta, renderdelta = [], [], []
    for pair in comparable.values():
        if not {"clean", "perturbed"} <= pair.keys():
            continue
        a, b = pair["clean"], pair["perturbed"]

        def delta(a, b):
            return {key: b[key] - value for key, value in a.items()
                    if isinstance(value, (int, float)) and isinstance(b.get(key), (int, float))}

        geodelta.append(delta(a["geometry"], b["geometry"]))
        matchdelta.append(delta(a["matching"], b["matching"]))
        clean = {t["view_id"]: t["metrics"] for t in a.get("render", {}).get("targets", ()) if t["status"] == "ok"}
        noisy = {t["view_id"]: t["metrics"] for t in b.get("render", {}).get("targets", ()) if t["status"] == "ok"}
        renderdelta.extend(delta(clean[view], noisy[view]) for view in sorted(clean.keys() & noisy.keys()))
    return {"conditions": result, "paired_perturbed_minus_clean": {
        "crops": len(geodelta), "heldout_targets": len(renderdelta), "matching": summarize(matchdelta),
        "geometry": summarize(geodelta), "render": summarize(renderdelta),
    }}


def _markdown(run, summary, rows):
    def fmt(value):
        return "—" if value is None else f"{value:.5g}"

    lines = ["# Sat2World 测试报告", "",
             f"- Checkpoint `{run['checkpoint']}`，阶段 `{run['phase']}`，更新 {run['checkpoint_step']}",
             f"- 测试数据 `{run['test_data']}`，设备 {run['device']}，精度 {run['precision']}",
             f"- 模式 `{run['mode']}`，种子 {run['seed']}，{run['scenes']} 个场景，"
             f"每场景 {run['crops_per_scene']} 裁块，{run['source_views']} 个输入视图",
             f"- 排除场景 {len(run['excluded_scenes'])} 个，原因和样本信息见 [run.json](run.json) 与 [samples.jsonl](samples.jsonl)",
             "", "匹配使用全部有效 patch 查询；2 px 准确率的分母包括所有可见真值查询。"
             "仿射误差在非参考视图 5×5 像方网格上测量。高程、水平及 3D 误差以当地 ENU 米为单位，"
             "各项覆盖率与支持量一并输出。", "",
             "卫星渲染指标按独立目标视图计算，掩码来自目标有效像素及固定 RPC 覆盖。"
             "源视图与合成低视角图仅用于可视化。表中分位数基于逐裁块或逐目标指标；无有效数据时显示 —。",
             "", "机器可读结果见 [summary.json](summary.json)，包含每场景结果及配对差。"]

    def table(title, values):
        if not values:
            return
        lines.extend(["", f"### {title}", "", "| 指标 | 均值 | P50 | P95 | 样本数 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for key, item in values.items():
            lines.append(f"| `{key}` | {fmt(item['mean'])} | {fmt(item['p50'])} | {fmt(item['p95'])} | {item['n']} |")

    for mode, metrics in summary["conditions"].items():
        message = f"几何成功 {metrics['usable_crops']}/{metrics['crops']} 裁块，可视化 {metrics['visualized_crops']} 个裁块。"
        if run["mode"] == "gaussians":
            message += f"独立卫星目标渲染成功 {metrics['heldout_targets_ok']}/{metrics['heldout_targets_total']}。"
        lines.extend(["", f"## {mode}", "", message])
        micro = metrics["matching_micro"]
        if micro:
            lines.extend(["", "查询加权匹配指标 " + "，".join(f"`{key}` {fmt(micro.get(key))}" for key in (
                "match_error_px", "accuracy_2px", "accuracy_2px_before_rejection", "accepted_precision_2px", "visible_coverage"
            )) + "。"])
        for name, label in (("matching", "匹配"), ("geometry", "几何"), ("render", "独立卫星视图渲染")):
            table(label, metrics[name])
        lines.extend(["", "### 分场景摘要", "",
                      "| 场景 | 裁块 | 仿射 MAE px | 高程 MAE m | 3D MAE m | 匹配均误差 px | PSNR dB |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for scene, item in metrics["scenes"].items():
            fields = [(item["geometry"], key) for key in ("affine_grid_mae_px", "height_mae_m", "xyz_mae_m")]
            fields.extend(((item["matching"], "match_error_px"), (item["render"], "psnr")))
            scores = " | ".join(fmt(group.get(key, {}).get("mean")) for group, key in fields)
            lines.append(f"| {scene} | {item['usable_crops']}/{item['crops']} | {scores} |")
    paired = summary["paired_perturbed_minus_clean"]
    if paired["crops"]:
        lines.extend(["", "## 同裁块扰动差值", "",
                      f"扰动减原始 RPC，成功配对 {paired['crops']} 个裁块、{paired['heldout_targets']} 个独立卫星目标。"])
        table("几何", {k: paired["geometry"][k] for k in ("affine_grid_mae_px", "height_mae_m", "xy_mae_m", "xyz_mae_m")
                       if k in paired["geometry"]})
        table("渲染", {k: paired["render"][k] for k in ("psnr", "ssim", "rgb_mae") if k in paired["render"]})
    preview = [row for row in rows if row.get("visualization")]
    if preview:
        lines.extend(["", "## 可视化", ""])
        for row in preview:
            directory = row["visualization"]
            root = Path(run["output"]) / directory
            links = [f"[源图]({directory}/source_rgb.jpg)"]
            links.extend(f"[{label}]({directory}/{name})" for name, label in
                         (("matches.png", "匹配"), ("affine_grid.png", "仿射"), ("geometry.npz", "几何数据"),
                          ("field/gaussians.ply", "高斯点云"))
                         if (root / name).is_file())
            links.extend(f"[{p.name}]({directory}/{p.name})" for p in sorted(root.glob("height_view_*.png")))
            links.extend(f"[卫星 {t['view_id']}]({directory}/{t['preview']})"
                         for t in row.get("render", {}).get("targets", ()) if t.get("preview"))
            links.extend(f"[{p['kind']} {p.get('view_id', p.get('azimuth_deg'))}]({directory}/{p['file']})"
                         for p in row.get("render", {}).get("previews", ()) if p.get("file"))
            lines.append(f"- 场景 {row['scene']} / 样本 {row['slot']} / {row['rpc_condition']}  " + " · ".join(links))
    return "\n".join(lines) + "\n"


@torch.no_grad()
def main():
    args = parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if not torch.cuda.is_available():
        raise RuntimeError("ENU evaluation requires one CUDA GPU")
    device = torch.device("cuda:0")
    precision = resolve_precision(device, args.precision)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    kind, weights = checkpoint_kind(state)
    cfg = state["config"]
    options = dict(cfg.get("stage4", {})) if kind == "gaussians" else {}
    if kind == "gaussians":
        if not args.heldout_views:
            raise ValueError("a Gaussian checkpoint needs at least one held-out satellite target")
        for key in ("render_side", "prediction_side", "max_gaussians"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
    elif args.export_gaussians or args.render_side or args.prediction_side or args.max_gaussians:
        raise ValueError("render options require a checkpoint with a Gaussian head")
    conditions = ("clean", "perturbed") if args.rpc == "both" else (args.rpc,)
    data = enu_data_config(cfg)
    if "perturbed" in conditions:
        data["online_train_affine_px"] = args.perturb_px or data.get("online_train_affine_px") or (3., 10.)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"test output must be empty: {out}")
    with (out / "samples.jsonl").open("x", encoding="utf-8") as stream:
        print(f"[test] indexing {args.test_h5 or args.test_root}", flush=True)
        samples = _index(args, data, conditions)
        provenance = run_metadata(args.omega_weights)
        provenance["cuda"] = torch.version.cuda
        if options:
            provenance["gsplat"] = version("gsplat")
        reference = state["immutable"]
        if (reference["weight_sha256"] != provenance["weights_sha256"]
                or reference["omega_commit"] != provenance["omega_commit"]):
            raise ValueError("checkpoint and frozen Omega weights differ")
        run = {"checkpoint": str(args.checkpoint.resolve()), "phase": state["phase"],
               "checkpoint_step": state.get("progress", {}).get("step"), "mode": kind,
               "output": str(out), "test_data": str((args.test_h5 or args.test_root).resolve()),
               "device": torch.cuda.get_device_name(device), "precision": precision, "versions": provenance,
               "seed": args.seed, "scenes": len(samples.scenes), "excluded_scenes": samples.excluded_scenes,
               "crops_per_scene": args.crops_per_scene, "source_views": args.source_views,
               "max_heldout_views": args.heldout_views, "rpc_conditions": conditions,
               "perturb_px": samples.config.get("online_train_affine_px") if "perturbed" in conditions else None,
               "min_footprint_iou": data["min_footprint_iou"], "low_views": args.low_view if options else [],
               "render_options": options, "workers": args.workers}
        atomic_json(out / "run.json", run)
        print(f"[test] loading {kind} model; {len(samples)} crops, precision {precision}", flush=True)
        model = load_model(args, state, kind, weights, device)
        del state, weights
        rows, matching = [], {mode: MatchStatistics() for mode in conditions}
        shown = defaultdict(int)
        start = time.perf_counter()
        with _scene_loader(samples, range(len(samples)), args.workers, backend="process", prefetch=max(1, 2 * args.workers)) as loader:
            for pair in loader:
                slot, scene = pair["slot"], pair["scene"]
                for condition in conditions:
                    row = {"slot": slot, "scene": scene, "rpc_condition": condition}
                    failure = pair.get("failure") or pair.get("failures", {}).get(condition)
                    if failure:
                        row.update(status="failed", failure=failure)
                    else:
                        sample = pair["variants"][condition]
                        relative = Path("visuals") / condition / f"scene_{scene}" / f"crop_{slot:06d}"
                        visual_dir = out / relative if shown[condition, scene] < args.visualize_per_scene else None
                        inputs, surface, stats, support, examples, artifact, geometry = _geometry(
                            model, kind, sample, cfg, device, precision, bool(visual_dir),
                        )
                        merge_matching(matching[condition], stats)
                        meta = sample["metadata"]
                        row.update(status="ok", source_views=meta["view_ids"], windows=meta["windows"],
                                   footprint_iou=meta["footprint_iou"], enu_origin=meta["enu_origin"],
                                   forward_affines=meta["input_forward_affines"],
                                   targets=[{"view_id": t["view_id"], "window": t["window"]} for t in sample["targets"]],
                                   geometry=geometry, matching=stats.report(), supports=dict(support))
                        if visual_dir:
                            save_geometry(visual_dir, sample, artifact, surface, examples)
                            row["visualization"] = relative.as_posix()
                            shown[condition, scene] += 1
                        if options:
                            from engine.enu_evaluation_render import evaluate_field

                            row["render"] = evaluate_field(model, inputs, surface, sample, cfg, options,
                                                           visual_dir, args.low_view, args.export_gaussians,
                                                           device, precision)
                    row = _safe(row)
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                print(f"[test] {slot + 1}/{len(samples)} scene={scene}", flush=True)
    summary = _summary(rows, conditions, matching)
    summary["wall_seconds"] = time.perf_counter() - start
    atomic_json(out / "summary.json", summary)
    (out / "report.md").write_text(_markdown(run, summary, rows), encoding="utf-8")
    print(f"[test] report: {out / 'report.md'}", flush=True)
    if any(not part["usable_crops"] or (options and not part["heldout_targets_ok"])
           for part in summary["conditions"].values()):
        raise SystemExit("At least one requested RPC condition had no usable geometry or held-out rendering; see the report.")


if __name__ == "__main__":
    main()
