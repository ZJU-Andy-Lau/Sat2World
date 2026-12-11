"""Single-GPU training and evaluation of the ENU 3DGS model."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import mkdtemp
import time

import torch
import yaml

from dataset.enu_stage4_dataset import Stage4Sampler
from dataset.io import load_or_build_scene_index
from dataset.phase1_dataset import UnusableCrop, discover_root
from engine.checkpoint import restore_rng_state
from engine.distributed import seed_everything
from engine.enu_ddp import SceneCursors, SceneSamples, _scene_loader, _stop_signals, truncate_event_log
from engine.phase1_tensorboard import Phase1TensorBoard
from engine.stage4_selection import select_render_checkpoint, validate_selection_options
from loss.enu_stage4_objective import stage4_objective
from model.enu_stage4_gaussians import ENUGaussianModel, OPACITY_PRIOR
from render.enu_gaussian_io import export_field
from render.enu_gaussians import UnusableRender, fit_render_camera
from scripts.phase1_match import (append_event, atomic_json, enu_data_config, phase_name, run_metadata,
                                  save_state, stage_optimizer, stage_scheduler, to_device, validate_config)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("default_configs/enu_stage4_3dgs_4090.yaml"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--val-root")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--data-index-cache", type=Path, default=Path("work_dirs/enu_data_index"))
    parser.add_argument("--omega-weights", type=Path)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--geometry-reference", type=Path,
                        help="Stage-three checkpoint defining geometry acceptance when initializing from stage four")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--mode", choices=("frozen", "joint", "shared"))
    parser.add_argument("--protocol", choices=("heldout", "same_group"))
    parser.add_argument("--projection", choices=("pinhole", "affine", "rpc"))
    parser.add_argument("--center", choices=("final", "rpc"))
    parser.add_argument("--source-views", type=int, choices=(3, 4, 5), help="Number of views supplying Gaussians")
    parser.add_argument("--render-side", type=int, choices=(128, 256))
    parser.add_argument("--max-gaussians", type=int)
    parser.add_argument("--crops-per-scene", type=int, default=2)
    parser.add_argument("--val-crops", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--camera-check", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="Use fixed Gaussian attributes in evaluation")
    parser.add_argument("--export", action="store_true", help="Export the first usable evaluation target")
    args = parser.parse_args()
    if args.workers < 0 or min(args.crops_per_scene, args.val_crops) < 1:
        parser.error("worker and crop counts are invalid")
    if any(value is not None and value <= 0 for value in (args.epochs, args.max_updates)):
        parser.error("epochs and maximum updates must be positive")
    if args.max_gaussians is not None and args.max_gaussians < 5:
        parser.error("the Gaussian budget must cover at least five views")
    if args.baseline and not args.eval_only:
        parser.error("--baseline requires --eval-only")
    if not args.camera_check and args.omega_weights is None:
        parser.error("--omega-weights is required for training and evaluation")
    return args


def load_config(path):
    options = yaml.safe_load(path.read_text())
    base = yaml.safe_load((path.parent / options["base"]).read_text())
    validate_config(base)
    stage4 = options["stage4"]
    if (stage4["mode"] not in ("frozen", "joint", "shared")
            or stage4["protocol"] not in ("heldout", "same_group")
            or stage4["projection"] not in ("pinhole", "affine", "rpc")
            or stage4["center"] not in ("final", "rpc")
            or stage4["render_side"] not in (128, 256)
            or stage4["max_gaussians"] < 5
            or min(stage4[key] for key in ("render_warmup", "checkpoint_interval", "eval_interval",
                                           "max_consecutive_render_failures")) < 1
            or not 0 < stage4["min_support"] <= 1):
        raise ValueError("invalid stage-four configuration")
    limit = stage4.get("color_limit")
    opacity_limit = stage4.get("opacity_limit")
    shape_limit = stage4.get("shape_residual_limit", 1.)
    appearance = stage4.get("appearance", "coupled")
    if (appearance not in ("coupled", "source", "fine_rgb", "multiview")
            or (limit is not None and not 0 < limit <= 1)
            or (appearance in ("source", "fine_rgb", "multiview") and limit is None)
            or (opacity_limit is not None and not 0 < opacity_limit < OPACITY_PRIOR)
            or not 0 < shape_limit <= 1
            or any(not 0 <= stage4.get(key, 1.) <= 1
                   for key in ("feature_grad_gain", "center_grad_gain"))
            or any(not math.isfinite(stage4.get(key, 0.)) or stage4.get(key, 0.) < 0
                   for key in ("color_anchor_weight", "opacity_anchor_weight"))):
        raise ValueError("invalid stage-four appearance or rendering gradient settings")
    gaussian_clip = stage4.get("gaussian_gradient_clip")
    if gaussian_clip is not None and (not math.isfinite(gaussian_clip) or gaussian_clip <= 0):
        raise ValueError("gaussian_gradient_clip must be finite and positive")
    cross_weight = stage4.get("cross_view_render_weight", 0.)
    if not math.isfinite(cross_weight) or cross_weight < 0:
        raise ValueError("cross_view_render_weight must be finite and nonnegative")
    if stage4.get("selection") is not None:
        validate_selection_options(stage4["selection"])
    cfg = {**base, "stage4": options["stage4"]}
    return cfg


def source_index(root, cache):
    return load_or_build_scene_index(discover_root(root), cache)


def _identity(samplers):
    state = []
    for sampler in samplers:
        if sampler is None:
            state.append(None)
            continue
        entries = {}
        for scene, *_ in sampler.scenes:
            for view in scene.views:
                for name in (view.image_path, view.height_path, view.rpc_path):
                    file = Path(name).stat()
                    entries[name] = (file.st_size, file.st_mtime_ns)
        state.append({"scene_ids": [scene.scene_id for scene, *_ in sampler.scenes], "files": entries})
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def _samplers(args, cfg):
    options, seed = cfg["stage4"], cfg["seed"]
    data = enu_data_config(cfg)
    if options["protocol"] == "heldout":
        data["views"] = [4, 5]
    if args.source_views is not None:
        if args.source_views == 5 and options["protocol"] == "same_group":
            raise ValueError("five sources plus a target require --protocol heldout")
        data["views"] = args.source_views + 1
    data["merge_val_into_train"] = False
    single_source = options.get("cross_view_render_weight", 0.) > 0
    prototype = source_index(args.data_root, args.data_index_cache)
    training = Stage4Sampler(prototype, data, seed, args.crops_per_scene, options["protocol"], options["render_side"],
                             single_source=single_source)
    validation = None
    if args.val_root or args.eval_only or args.camera_check:
        records = source_index(args.val_root, args.data_index_cache) if args.val_root else prototype
        validation = Stage4Sampler(records, data, seed + 1_000_003, args.val_crops,
                                   options["protocol"], options["render_side"], limit=args.val_crops,
                                   single_source=single_source)
    return training, validation


def _camera_check(sampler, cfg, work):
    rows = []
    bounds = cfg["data"]["fit"]["up_range_m"]
    for slot in range(len(sampler)):
        try:
            sample = sampler._sample_crop(0, slot)
        except UnusableCrop as error:
            scene = sampler.scenes[slot % len(sampler.scenes)][0].scene_id
            rows.extend({"projection": name, "scene": scene, "pass": False, "reason": str(error), "crop_failure": True}
                        for name in ("pinhole", "affine", "rpc"))
            continue
        target = sample["render_target"]
        for name in ("pinhole", "affine", "rpc"):
            try:
                camera = fit_render_camera(target["camera"], torch.eye(3), bounds, name, enforce=False)
                options = cfg["stage4"]
                passed = (camera.fit["fit_p95_px"] <= options["fit_p95_px"]
                          and camera.fit["fit_max_px"] <= options["fit_max_px"])
                row = {**camera.fit, "pass": bool(passed)}
            except UnusableRender as error:
                row = {"pass": False, "reason": str(error)}
            rows.append({"projection": name, "scene": sample["metadata"]["scene"], "target": target["view_id"], **row})
    atomic_json(work / "camera_check.json", rows)
    for name in ("pinhole", "affine", "rpc"):
        selected = [row for row in rows if row["projection"] == name]
        print(name, f"{sum(row['pass'] for row in selected)}/{len(selected)}", _mean(selected), flush=True)


def _validate_source(state, config, immutable, resume):
    original = state["config"]
    if state["phase"] not in ("enu_stage3_ray_relative_v2", "enu_stage4_gaussians_v1"):
        raise ValueError("expected the ray-relative stage-three checkpoint or a stage-four checkpoint")
    if any(state["immutable"][key] != immutable[key] for key in ("weight_sha256", "omega_commit")):
        raise ValueError("the checkpoint needs the original frozen Omega weights")
    if original["model"] != config["model"] or original["geometry"] != config["geometry"]:
        raise ValueError("the checkpoint needs its original model and stage-three geometry setup")
    if any(original["data"][key] != config["data"][key] for key in ("fine_ray_grid", "ray_up_m", "fit")):
        raise ValueError("the checkpoint needs its original ENU ray lattice and fitting configuration")
    if resume and (state["phase"] != phase_name(config) or original != config or state["immutable"] != immutable):
        raise ValueError("exact resume needs the original stage-four configuration and dataset")


def _mean(rows):
    sums, count = defaultdict(float), defaultdict(int)
    for row in rows:
        for name, value in row.items():
            if type(value) in (int, float) and math.isfinite(value):
                sums[name] += value
                count[name] += 1
    return {name: value / count[name] for name, value in sums.items()}


def _preview(writer, artifact, step, prefix):
    if writer is None or artifact is None:
        return
    image, target, support = artifact["render"], artifact["target"], artifact["support"]
    panels = {"rgb": image["rgb"], "target": target, "error": (image["rgb"] - target).abs(),
              "alpha": image["alpha"][None], "support": support[None].float()}
    if "source" in artifact:
        panels["source"] = artifact["source"]
        panels["error"] = panels["error"].masked_fill(~support[None], 0.)
        writer.writer.add_text(f"{prefix}/pair", artifact["pair"], step)
    for name in ("up", "depth"):
        if name not in image:
            continue
        values = image[name]
        valid = image["surface_valid"]
        if bool(valid.any()):
            lo, hi = torch.quantile(values[valid], values.new_tensor([.02, .98]))
            panels[name] = torch.where(valid, ((values - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1), 0.)[None]
    for name, panel in panels.items():
        writer.writer.add_image(f"{prefix}/{name}", panel.detach().cpu().clamp(0, 1), step)


def _artifact_surface(artifact, sample):
    surface = artifact["surface"]
    points = surface["points"]
    similarity = sample["geometry"].get("enu_similarity")
    if similarity is not None:
        points = similarity.inverse(points)
    return {"points_enu_m": points, "valid": surface["valid"], "correction_crop": surface["correction"]}


@torch.no_grad()
def evaluate(model, sampler, cfg, args, writer, step, *, baseline=False, capture_export=False):
    model.eval()
    rows, export, shown, cross_shown = [], None, False, False
    show_cross = writer is not None and cfg["stage4"].get("cross_view_render_weight", 0.) > 0
    source = SceneSamples(sampler, sampler.seed, False)
    with _scene_loader(source, range(len(sampler)), args.workers) as data:
        for cursor, sample in enumerate(data):
            sample["metadata"]["cursor"] = cursor
            if "crop_failure" in sample:
                rows.append({"render_valid": 0., "scene": sample["metadata"]["scene"],
                             "render_failure": sample["crop_failure"]})
                continue
            inputs, labels = to_device(sample, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, metrics, artifact = stage4_objective(
                    model, inputs, labels, sample, cfg, update=step, baseline=baseline, train=False,
                    preview=not shown or (show_cross and not cross_shown),
                )
            if artifact is not None:
                if not shown:
                    _preview(writer, artifact, step, "validation/render")
                    shown = True
                if show_cross and not cross_shown and "cross_view" in artifact:
                    _preview(writer, artifact["cross_view"], step, "validation/cross_view")
                    cross_shown = True
                if capture_export and export is None:
                    export = (artifact["field"], sample["metadata"], artifact["camera"],
                              _artifact_surface(artifact, sample))
            views = sample["metadata"]["view_ids"]
            target_view = sample["metadata"]["render_target_view_id"]
            rows.append({**metrics, "scene": sample["metadata"]["scene"], "target_view": target_view,
                         "source_views": [view for view in views if view != target_view], "geometry_views": views})
    summary = _mean([{key: value for key, value in row.items() if key not in ("scene", "target_view")} for row in rows])
    kind = "baseline" if baseline else "evaluation"
    result = {"event": kind, "step": step, "metrics": summary, "targets": rows}
    atomic_json(args.work_dir / f"{kind}_{step:06d}.json", result)
    if writer:
        writer.scalars("validation", summary, step)
    print(json.dumps({"event": kind, "step": step, **summary}), flush=True)
    return result, export


def write_export(cfg, work, export, *, selected_step=None):
    if export is not None:
        directory = work / "export"
        if selected_step is not None:
            directory.mkdir(parents=True, exist_ok=True)
            directory = Path(mkdtemp(prefix=f"step_{selected_step:06d}.", dir=directory))
        field, metadata, camera, surface = export
        export_field(directory, field, metadata, camera=camera, surface=surface,
                     side=cfg["stage4"]["render_side"])
        return str(directory.resolve().relative_to(work.resolve()))
    return None


def clip_training_gradients(geometry, gaussian, geometry_limit, gaussian_limit):
    if gaussian_limit is None:
        return {"gradient_norm": float(torch.nn.utils.clip_grad_norm_(geometry + gaussian, geometry_limit))}
    geometric = float(torch.nn.utils.clip_grad_norm_(geometry, geometry_limit)) if geometry else 0.
    radiometric = float(torch.nn.utils.clip_grad_norm_(gaussian, gaussian_limit))
    return {"gradient_norm": math.hypot(geometric, radiometric),
            "geometry_gradient_norm": geometric, "gaussian_gradient_norm": radiometric}


def train(model, sampler, validation, cfg, args, state, immutable, writer, *, geometry_reference=None):
    options = cfg["stage4"]
    show_cross = writer is not None and options.get("cross_view_render_weight", 0.) > 0
    cross_shown = False
    selection = options.get("selection")
    main_group = {"name": "gaussian", "params": list(model.gaussian_parameters()), "lr": options["gaussian_lr"]}
    groups = [main_group]
    if options["mode"] != "frozen":
        groups.extend(stage_optimizer(model.geometry, cfg["train"]).param_groups)
        for group in groups[1:]:
            group["lr"] *= options["geometry_lr_factor"]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["train"]["weight_decay"])
    geometry_parameters = [parameter for group in groups[1:] for parameter in group["params"]]
    limit = len(sampler) * cfg["train"]["max_epochs"]
    stop = min(limit, args.max_updates) if args.max_updates else limit
    scheduler = stage_scheduler(optimizer, {**cfg["train"], "schedule_updates": limit})
    progress = {"step": 0, "cursor": 0, "failed_renders": 0}
    log = args.work_dir / "events.jsonl"
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        progress = state["progress"]
        restore_rng_state(state["rng"], torch.device("cuda"))
        truncate_event_log(log, progress["cursor"], progress["step"], byte_offset=progress.get("log_offset"))
        append_event(log, {"event": "resume", "cursor": progress["cursor"], "step": progress["step"]})

    def checkpoint(filename="last.pt"):
        if writer:
            writer.flush()
        progress["log_offset"] = log.stat().st_size if log.exists() else 0
        save_state(args.work_dir / filename, model, optimizer, scheduler, cfg, immutable, progress)

    if state is None:
        if validation is not None:
            current = None
            if geometry_reference is not None:
                current = {k: v.cpu().clone() for k, v in model.trainable_state()["geometry"].items()}
                model.load_inherited_geometry(geometry_reference)
            baseline, _ = evaluate(model, validation, cfg, args, writer, 0, baseline=True)
            if current is not None:
                model.load_inherited_geometry(current)
            if selection is not None:
                select_render_checkpoint(baseline, baseline, selection)
                progress["validation_reference"] = baseline
        checkpoint()
    elif selection is not None:
        if "validation_reference" not in progress:
            raise ValueError("resume checkpoint lacks the fixed stage-three validation reference")
        best_path = args.work_dir / "best.pt"
        if best_path.is_file():
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            if best["immutable"] != immutable or best["config"] != cfg:
                raise ValueError("best.pt belongs to a different training run")
            progress["best_selection"] = best["progress"]["best_selection"]
        elif progress.pop("best_selection", None) is not None:
            print("[startup] best.pt is missing; the next eligible evaluation can replace it", flush=True)

    def validate_and_select():
        step = progress["step"]
        result, export = evaluate(model, validation, cfg, args, writer, step, capture_export=args.export)
        if selection is None:
            write_export(cfg, args.work_dir, export)
            return
        decision = select_render_checkpoint(progress["validation_reference"], result, selection)
        best = progress.get("best_selection")
        promoted = False
        if decision["accepted"]:
            score = [decision["metrics"]["psnr"], decision["metrics"]["ssim"]]
            if best is None or score > best["score"]:
                progress["best_selection"] = {"step": step, "score": score, "metrics": decision["metrics"]}
                promoted = True
        append_event(log, {"event": "selection", "step": step, "cursor": progress["cursor"],
                           **decision, "promoted": promoted})
        if writer:
            writer.scalars("validation/selection", {"accepted": int(decision["accepted"]),
                                                    "promoted": int(promoted)}, step)
        if promoted:
            directory = write_export(cfg, args.work_dir, export, selected_step=step)
            if directory is not None:
                progress["best_selection"]["export"] = directory
            checkpoint("best.pt")
    positions = SceneCursors(progress["cursor"], len(sampler), cfg["train"]["max_epochs"], 1, 0)
    data = SceneSamples(sampler, cfg["seed"], False)
    with _stop_signals() as stopping, _scene_loader(data, positions, args.workers) as loader:
        while progress["cursor"] < limit and progress["step"] < stop:
            started = time.perf_counter()
            cursor = progress["cursor"]
            sample = next(loader)
            input_seconds = time.perf_counter() - started
            sample["metadata"]["cursor"] = cursor
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            position = cursor % len(sampler)
            if position == 0:
                cross_shown = False
            if "crop_failure" in sample:
                loss, metrics, artifact = None, {"render_valid": 0., "render_failure": sample["crop_failure"]}, None
            else:
                inputs, labels = to_device(sample, "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics, artifact = stage4_objective(
                        model, inputs, labels, sample, cfg, update=progress["step"],
                        preview=position == 0 or (show_cross and not cross_shown),
                    )
            progress["failed_renders"] = 0 if metrics["render_valid"] else progress["failed_renders"] + 1
            valid = loss is not None and bool(torch.isfinite(loss.detach()))
            if valid:
                loss.backward()
                norms = clip_training_gradients(geometry_parameters, main_group["params"],
                                                cfg["train"]["gradient_clip"], options.get("gaussian_gradient_clip"))
                valid = math.isfinite(norms["gradient_norm"])
                if valid:
                    optimizer.step()
                    scheduler.step()
                    progress["step"] += 1
                    metrics.update(total_loss=float(loss.detach()), **norms)
                else:
                    metrics["skip_reason"] = "non-finite gradient norm"
            elif loss is not None:
                metrics["skip_reason"] = "non-finite loss"
            progress["cursor"] += 1
            progress["consecutive_skips"] = 0 if valid else progress.get("consecutive_skips", 0) + 1
            metrics.update(seconds=time.perf_counter() - started, input_wait_seconds=input_seconds,
                           peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            metrics = {key: value for key, value in metrics.items()
                       if not isinstance(value, float) or math.isfinite(value)}
            event = {"event": "update" if valid else "skipped", **metrics, "step": progress["step"],
                     "cursor": progress["cursor"], "scene": sample["metadata"]["scene"],
                     "target_view": sample["metadata"]["render_target_view_id"],
                     "views": sample["metadata"]["view_ids"]}
            append_event(log, event, console=False)
            line = " ".join(f"{name}={metrics[name]:.4g}" for name in (
                "total_loss", "psnr", "cross_view_psnr", "ssim", "alpha_coverage", "affine_error_px",
                "height_error_m", "point_error_m",
                "seconds", "peak_allocated_mib",
            ) if name in metrics)
            print(f"E{cursor // len(sampler) + 1:04d} B{position + 1:03d}/{len(sampler)} "
                  f"V{len(event['views'])} U{event['step']} {line} "
                  f"{metrics.get('render_failure', metrics.get('skip_reason', ''))}".rstrip(),
                  flush=True)
            if writer:
                writer.scalars("train", metrics, progress["cursor"])
                if position == 0:
                    _preview(writer, artifact, progress["cursor"], "train/render")
                if show_cross and not cross_shown and artifact is not None and "cross_view" in artifact:
                    _preview(writer, artifact["cross_view"], progress["cursor"], "train/cross_view")
                    cross_shown = True
            if progress["failed_renders"] >= options["max_consecutive_render_failures"]:
                checkpoint()
                raise RuntimeError("too many consecutive failed rendering targets")
            if progress["consecutive_skips"] >= options["max_consecutive_render_failures"]:
                checkpoint()
                raise FloatingPointError("too many consecutive stage-four updates were skipped")
            finished = progress["step"] >= stop or progress["cursor"] >= limit
            validation_due = validation is not None and (
                finished or (valid and progress["step"] % options["eval_interval"] == 0)
            )
            if validation_due and not stopping[0]:
                validate_and_select()
            if finished or stopping[0] or validation_due or (
                valid and progress["step"] % options["checkpoint_interval"] == 0
            ):
                checkpoint()
            if stopping[0]:
                return


def main():
    args = parse_args()
    cfg = load_config(args.config)
    for key in ("mode", "protocol", "projection", "center", "render_side", "max_gaussians"):
        if getattr(args, key) is not None:
            cfg["stage4"][key] = getattr(args, key)
    if args.epochs:
        cfg["train"]["max_epochs"] = args.epochs
    cfg["stage4"].update(source_views=args.source_views, crops_per_scene=args.crops_per_scene, val_crops=args.val_crops)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(cfg["seed"])
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((work / ".training.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sampler, validation = _samplers(args, cfg)
        if args.camera_check:
            _camera_check(validation, cfg, work)
            return
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("stage four requires a CUDA device with BF16 support")
        protected = cfg["stage4"].get("selection") is not None and not args.eval_only
        if protected and not args.val_root:
            raise ValueError("geometry checkpoint selection requires an explicit --val-root")
        last = work / "last.pt"
        resume = args.auto_resume and last.is_file()
        path = last if resume else args.init_from
        if path is None or (last.exists() and not resume and not args.eval_only):
            raise ValueError("use --auto-resume for an existing run or --init-from with a fresh directory")
        provenance = run_metadata(args.omega_weights.resolve(strict=True))
        immutable = {key: provenance[key] for key in ("weights_sha256", "omega_commit")}
        immutable["weight_sha256"] = immutable.pop("weights_sha256")
        immutable["data_manifest_sha256"] = _identity((sampler, validation))
        state = torch.load(path, map_location="cpu", weights_only=False)
        reference = None
        if protected:
            from dataset.enu_dataset import _file_digest

            if args.geometry_reference is not None:
                reference_path = args.geometry_reference.resolve(strict=True)
                immutable["geometry_reference_sha256"] = _file_digest(reference_path)
                if not resume:
                    reference_state = torch.load(reference_path, map_location="cpu", weights_only=False)
                    if reference_state["phase"] != "enu_stage3_ray_relative_v2":
                        raise ValueError("--geometry-reference requires a stage-three checkpoint")
                    _validate_source(reference_state, cfg, immutable, False)
                    reference = reference_state["model"]
            elif resume:
                reference_hash = state["immutable"].get("geometry_reference_sha256")
                if reference_hash is None:
                    raise ValueError("this checkpoint predates geometry selection. Start a new protected run")
                immutable["geometry_reference_sha256"] = reference_hash
            elif state["phase"] == "enu_stage3_ray_relative_v2":
                immutable["geometry_reference_sha256"] = _file_digest(path.resolve(strict=True))
            else:
                raise ValueError("initializing from stage four requires the original --geometry-reference")
        _validate_source(state, cfg, immutable, resume)
        model = ENUGaussianModel(args.omega_weights, cfg)
        model.initialize(state)
        model.cuda()
        if args.eval_only:
            _, export = evaluate(model, validation, cfg, args, None, state["progress"]["step"],
                                 baseline=args.baseline, capture_export=args.export)
            write_export(cfg, work, export)
            return
        atomic_json(work / "config.json", cfg)
        atomic_json(work / "environment.json", {**provenance, **immutable, "device": torch.cuda.get_device_name(),
                                               "gsplat": version("gsplat"), "cuda": torch.version.cuda})
        print(f"stage four {cfg['stage4']['mode']} · {cfg['stage4']['protocol']} · {cfg['stage4']['projection']} · "
              f"{len(sampler)} crops/epoch · checkpoint {path}", flush=True)
        writer = (stack.enter_context(Phase1TensorBoard(work, cfg["tensorboard"],
                                                       state["progress"]["cursor"] if resume else 0))
                  if cfg["stage4"]["tensorboard"] else None)
        if writer is not None:
            print(f"[startup] TensorBoard log directory {writer.path.resolve()}", flush=True)
        train(model, sampler, validation, cfg, args, state if resume else None, immutable, writer,
              geometry_reference=reference)


if __name__ == "__main__":
    main()
