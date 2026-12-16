"""Single-GPU training and evaluation of the ENU 3DGS model."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
import faulthandler
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp
import time

import torch
import yaml
from torch.distributed.elastic.multiprocessing.errors import record as elastic_record

from dataset.enu_stage4_dataset import Stage4Sampler
from dataset.io import load_or_build_scene_index, read_cached_scene_index
from dataset.phase1_dataset import UnusableCrop, discover_root
from engine.checkpoint import restore_rng_state
from engine.distributed import get_world_size, init_distributed, is_main_process, seed_everything
from engine.enu_ddp import (SceneCursors, SceneSamples, _scene_loader, _stop_signals, amp_context,
                            check_single_node, cpu_control_group, grad_scaler, primary_result,
                            resolve_precision, train_distributed, truncate_event_log)
from engine.phase1_tensorboard import Stage4TensorBoard
from engine.stage4_selection import select_render_checkpoint, validate_selection_options
from loss.enu_stage4_objective import distributed_stage4_objective, stage4_objective
from loss.phase1_objective import MatchStatistics
from model.enu_stage4_gaussians import ENUGaussianModel, OPACITY_PRIOR
from render.enu_gaussian_io import export_field
from render.enu_gaussians import (UnusableRender, fit_render_camera, low_angle_camera, prepare_gsplat_cuda,
                                  render_gaussians)
from scripts.phase1_match import (_distributed_scene_errors, append_event, atomic_json, enu_data_config, phase_name, run_metadata,
                                  save_state, stage_optimizer, stage_scheduler, to_device, validate_config)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--affine-sampling", choices=("legacy", "full-frame"), help="Training only. New RPC-refit runs default to full-frame")
    parser.add_argument("--config", type=Path, default=Path("default_configs/enu_stage4_3dgs_4090.yaml"))
    parser.add_argument("--data-root", help="Original TIFF dataset root")
    parser.add_argument("--h5-data", type=Path, help="Use a Sat2World H5 archive for all-scenes training")
    parser.add_argument("--val-root")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--data-index-cache", type=Path, default=Path("work_dirs/enu_data_index"))
    parser.add_argument("--omega-weights", type=Path,
                        default=Path(__file__).resolve().parents[1] / "weights" / "vggt_omega_1b_512.pt")
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--geometry-reference", type=Path,
                        help="Stage-three checkpoint defining geometry acceptance when initializing from stage four")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--distributed", action="store_true", help="Use the scene-level trainer, including on one GPU")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--all-scenes", action="store_true", help="Train on all eligible scenes without validation")
    parser.add_argument("--batch-size", type=int, default=1, help="Maximum number of scenes per forward on each GPU")
    parser.add_argument("--accumulate-steps", type=int, help="Forward groups per optimizer update on each GPU")
    parser.add_argument("--refresh-data-index", action="store_true")
    parser.add_argument("--dataset-fingerprint", choices=("stat", "sha256"))
    parser.add_argument("--preflight-only", action="store_true", help="Build the full stage-four data manifest and exit")
    parser.add_argument("--prepared-data", type=Path,
                        help="With --preflight-only, save a prepared dataset. During training, reuse that fixed snapshot.")
    parser.add_argument("--reuse-data-manifest", type=Path,
                        help="Reuse a completed stage-four data_manifest.json and its TIFF index for unchanged data")
    training_mode = parser.add_mutually_exclusive_group()
    training_mode.add_argument("--mode", choices=("frozen", "joint", "shared"))
    training_mode.add_argument("--gaussian-head-only", dest="mode", action="store_const", const="frozen",
                               help="Freeze the stage-three model and train only the Gaussian heads")
    parser.add_argument("--protocol", choices=("heldout", "same_group"))
    parser.add_argument("--projection", choices=("pinhole", "affine", "rpc"))
    parser.add_argument("--center", choices=("final", "rpc"))
    parser.add_argument("--source-views", type=int, choices=(3, 4, 5), help="Number of views supplying Gaussians")
    parser.add_argument("--render-side", type=int, choices=(128, 256, 512))
    parser.add_argument("--max-gaussians", type=int)
    parser.add_argument("--footprint-sigma-px", type=float,
                        help="Enable source RPC adaptive Gaussian footprints with this sigma at unit lattice stride")
    parser.add_argument("--crops-per-scene", type=int, default=2)
    parser.add_argument("--val-crops", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--loader-backend", choices=("thread", "process"), default="thread")
    parser.add_argument("--prefetch-crops", type=int, help="Maximum queued crops per GPU, including running tasks")
    parser.add_argument("--worker-threads", type=int, default=1, help="CPU Torch threads per process worker")
    parser.add_argument("--local-data-root", type=Path, help="Verified node-local mirror of the reused training manifest")
    parser.add_argument("--frozen-diagnostics-every", type=int, default=1,
                        help="Run full frozen geometry diagnostics every N crops and on previews (0 means previews only)")
    parser.add_argument("--profile-updates", type=int, default=0,
                        help="Record synchronized phase times in events.jsonl for the first N updates")
    parser.add_argument("--guided-crops", action="store_true",
                        help="Use reference-first overlap search for future training crops, including on resume")
    parser.add_argument("--gpu-render-coverage", action="store_true",
                        help="Compute fixed rendering masks on CUDA instead of in the CPU data pipeline")
    parser.add_argument("--disable-activation-checkpointing", action="store_true",
                        help="Keep Omega and ray attention activations in memory during training")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--camera-check", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="Use fixed Gaussian attributes in evaluation")
    parser.add_argument("--export", action="store_true", help="Export the first usable evaluation target")
    args = parser.parse_args()
    if args.data_root is None and args.h5_data is None:
        parser.error("provide --data-root or --h5-data")
    if args.h5_data and (not args.all_scenes or args.local_data_root or args.prepared_data or args.refresh_data_index):
        parser.error("--h5-data requires --all-scenes and is separate from local mirrors and prepared TIFF indexes")
    if args.workers < 0 or min(args.crops_per_scene, args.val_crops) < 1:
        parser.error("worker and crop counts are invalid")
    if args.worker_threads < 1 or (args.prefetch_crops is not None and args.prefetch_crops < 1):
        parser.error("worker thread count and prefetch depth must be positive")
    if args.loader_backend == "process" and not args.workers:
        parser.error("--loader-backend process requires positive --workers")
    if args.local_data_root and not args.reuse_data_manifest:
        parser.error("--local-data-root requires --reuse-data-manifest")
    if args.frozen_diagnostics_every < 0:
        parser.error("--frozen-diagnostics-every must be nonnegative")
    if args.profile_updates < 0:
        parser.error("--profile-updates must be nonnegative")
    if (args.batch_size != 1 or args.profile_updates or args.gpu_render_coverage or args.guided_crops
        or args.disable_activation_checkpointing) and (
        args.eval_only or args.camera_check or args.preflight_only
    ):
        parser.error("profiling and performance options require training")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if any(value is not None and value <= 0 for value in (args.epochs, args.max_updates, args.accumulate_steps)):
        parser.error("epochs, maximum updates and accumulation steps must be positive")
    if args.all_scenes and (args.val_root or args.eval_only or args.camera_check):
        parser.error("--all-scenes disables validation; omit it when evaluating or using --val-root")
    if args.reuse_data_manifest and (not args.all_scenes or args.prepared_data or args.refresh_data_index):
        parser.error("--reuse-data-manifest requires --all-scenes and an existing index")
    if args.prepared_data and args.refresh_data_index and not args.preflight_only:
        parser.error("rebuild --prepared-data with --preflight-only before training on a refreshed index")
    if args.max_gaussians is not None and args.max_gaussians < 5:
        parser.error("the Gaussian budget must cover at least five views")
    if args.baseline and not args.eval_only:
        parser.error("--baseline requires --eval-only")
    if not args.camera_check and args.omega_weights is None:
        parser.error("--omega-weights is required for training and evaluation")
    return args


def load_config(path, *, footprint_sigma_px=None):
    options = yaml.safe_load(path.read_text())
    base = yaml.safe_load((path.parent / options["base"]).read_text())
    validate_config(base)
    stage4 = options["stage4"]
    if footprint_sigma_px is not None:
        stage4["footprint_sigma_px"] = footprint_sigma_px
    budget = stage4["max_gaussians"]
    if (stage4["mode"] not in ("frozen", "joint", "shared")
            or stage4["protocol"] not in ("heldout", "same_group")
            or stage4["projection"] not in ("pinhole", "affine", "rpc")
            or stage4["center"] not in ("final", "rpc")
            or stage4["render_side"] not in (128, 256, 512)
            or (budget is not None and (type(budget) is not int or budget < 5))
            or min(stage4[key] for key in ("render_warmup", "checkpoint_interval", "eval_interval",
                                           "max_consecutive_render_failures")) < 1
            or not 0 < stage4["min_support"] <= 1):
        raise ValueError("invalid stage-four configuration")
    limit = stage4.get("color_limit")
    opacity_limit = stage4.get("opacity_limit")
    shape_limit = stage4.get("shape_residual_limit", 1.)
    appearance = stage4.get("appearance", "coupled")
    for key in ("prediction_side", "inference_side"):
        if key in stage4 and (appearance != "multiview" or stage4[key] not in (128, 256, 512)):
            raise ValueError(f"{key} requires the multiview decoder and a side of 128, 256 or 512")
    sigma_px = stage4.get("footprint_sigma_px")
    if sigma_px is not None and (appearance != "multiview" or type(sigma_px) not in (int, float)
                                 or not math.isfinite(sigma_px) or sigma_px <= 0):
        raise ValueError("footprint_sigma_px requires multiview appearance and a finite positive sigma")
    native = stage4.get("native_surface")
    if native is not None and (
        not isinstance(native, dict) or set(native) != {"max_up_m", "max_xy_m"}
        or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in native.values())
        or appearance != "multiview" or stage4["center"] != "final"
        or stage4.get("prediction_side") != 512 or stage4.get("inference_side") != 512
        or base["geometry"]["dense_grid"] != 128
    ):
        raise ValueError("native_surface requires the multiview head, final centers and a 128-to-512 surface")
    reference_budget = stage4.get("opacity_reference_budget")
    reference_side = stage4.get("opacity_reference_side")
    if ((reference_budget is None) != (reference_side is None)
            or (reference_budget is not None and
                (type(reference_budget) is not int or reference_budget < 5 or reference_side not in (128, 256, 512)))):
        raise ValueError("opacity density compensation needs a reference budget and grid")
    elevation = stage4.get("low_view_elevation_deg")
    if elevation is not None and (not math.isfinite(elevation) or not 0 < elevation < 90):
        raise ValueError("low_view_elevation_deg must be between 0 and 90 degrees")
    multiplier = stage4.get("scale_multiplier", 1.)
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("scale_multiplier must be finite and positive")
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


def source_index(root, cache, *, refresh=False):
    return load_or_build_scene_index(discover_root(root), cache, refresh=refresh)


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


def _sampler_data_config(args, cfg):
    options = cfg["stage4"]
    data = enu_data_config(cfg)
    if options["protocol"] == "heldout":
        data["views"] = [4, 5]
    if args.source_views is not None:
        if args.source_views == 5 and options["protocol"] == "same_group":
            raise ValueError("five sources plus a target require --protocol heldout")
        data["views"] = args.source_views + 1
    data["merge_val_into_train"] = False
    return data


def _samplers(args, cfg, *, roots=None):
    options, seed = cfg["stage4"], cfg["seed"]
    data = _sampler_data_config(args, cfg)
    single_source = options.get("cross_view_render_weight", 0.) > 0
    refresh = getattr(args, "refresh_data_index", False)
    if roots is None:
        index, train_root, val_root = source_index, args.data_root, args.val_root
    else:
        index, (train_root, val_root) = load_or_build_scene_index, roots
    prototype = index(train_root, args.data_index_cache, refresh=refresh)
    if roots is not None:
        print(f"[startup] Preparing RPC crop footprints for {len(prototype)} indexed training scenes", flush=True)
    training = Stage4Sampler(prototype, data, seed, args.crops_per_scene, options["protocol"], options["render_side"],
                             single_source=single_source)
    validation = None
    if args.val_root or args.eval_only or args.camera_check:
        records = index(val_root, args.data_index_cache, refresh=refresh) if val_root else prototype
        if roots is not None:
            print(f"[startup] Preparing RPC crop footprints for {len(records)} indexed validation scenes", flush=True)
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


def _validate_training_source(state, cfg, immutable, resume, enable_guided):
    """Allow an explicit, one-way change in future crop proposals at an update boundary."""
    saved_options = state["config"].get("stage4", {})
    if resume and saved_options.get("guided_crops"):
        cfg["stage4"]["guided_crops"] = True
    switching = resume and enable_guided and not saved_options.get("guided_crops")
    checked = cfg
    if switching:
        checked = {**cfg, "stage4": dict(cfg["stage4"])}
        if "guided_crops" in saved_options:
            checked["stage4"]["guided_crops"] = saved_options["guided_crops"]
        else:
            checked["stage4"].pop("guided_crops")
    _validate_source(state, checked, immutable, resume)
    return switching


def _mean(rows):
    sums, count = defaultdict(float), defaultdict(int)
    for row in rows:
        for name, value in row.items():
            if type(value) in (int, float) and math.isfinite(value):
                sums[name] += value
                count[name] += 1
    return {name: value / count[name] for name, value in sums.items()}


@torch.no_grad()
def _preview(writer, artifact, step, prefix, *, low_view_elevation=None):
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
    if low_view_elevation is not None:
        field = artifact["field"]
        camera = low_angle_camera(field["means"], low_view_elevation)
        preview = render_gaussians(field, camera, target.shape[-1], packed=True)
        panels["low_view_rgb"] = preview["rgb"]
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
def evaluate(model, sampler, cfg, args, writer, step, *, baseline=False, capture_export=False,
             device=torch.device("cuda"), precision="bf16", cursor=None):
    model.eval()
    rows, export, shown, cross_shown = [], None, False, False
    show_cross = writer is not None and cfg["stage4"].get("cross_view_render_weight", 0.) > 0
    low_view_elevation = cfg["stage4"].get("low_view_elevation_deg")
    matching, geometry_rows, loss_rows = MatchStatistics(), [], []
    tensorboard_step = step if cursor is None else cursor
    source = SceneSamples(sampler, sampler.seed, False)
    with _scene_loader(source, range(len(sampler)), args.workers) as data:
        for slot, sample in enumerate(data):
            sample["metadata"]["cursor"] = slot
            if "crop_failure" in sample:
                rows.append({"render_valid": 0., "scene": sample["metadata"]["scene"],
                             "render_failure": sample["crop_failure"]})
                continue
            inputs, labels = to_device(sample, device)
            diagnostic = {} if cursor is not None or writer is not None else None
            with amp_context(device, precision):
                total, metrics, artifact = stage4_objective(
                    model, inputs, labels, sample, cfg, update=step, baseline=baseline, train=False,
                    preview=not shown or (show_cross and not cross_shown), diagnostics=diagnostic,
                )
            if diagnostic and "geometry" in diagnostic:
                geo_loss, losses, _, stats, examples, extra = diagnostic["geometry"]
                matching.merge(stats)
                geometry_rows.append({key: value for key, value in extra.items() if key != "export"})
                loss_rows.append({"total": float(geo_loss if total is None else total + geo_loss),
                                  **{key: float(value) for key, value in losses.items()},
                                  **{key: metrics[key] for key in ("render_loss", "cross_view_loss") if key in metrics}})
                if writer and cursor is not None and not shown and "export" in extra:
                    writer.geometry_preview(sample, extra["export"], "validation/geometry", tensorboard_step)
                    writer.preview(sample, examples, 0, tensorboard_step, split="validation")
            if artifact is not None:
                if not shown:
                    _preview(writer, artifact, tensorboard_step, "validation/render", low_view_elevation=low_view_elevation)
                    shown = True
                if show_cross and not cross_shown and "cross_view" in artifact:
                    _preview(writer, artifact["cross_view"], tensorboard_step, "validation/cross_view")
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
    if cursor is not None:
        result.update(matching=matching.report(), geometry=_mean(geometry_rows), loss=_mean(loss_rows))
    atomic_json(args.work_dir / f"{kind}_{step:06d}.json", result)
    if writer:
        writer.scalars("validation", {**summary, "match_error_px": matching.match_error_px()}, tensorboard_step)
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


def stage4_optimizer(model, cfg):
    options = cfg["stage4"]
    main_group = {"name": "gaussian", "params": list(model.gaussian_parameters()), "lr": options["gaussian_lr"]}
    groups = [main_group]
    if options["mode"] != "frozen":
        groups.extend(stage_optimizer(model.geometry, cfg["train"]).param_groups)
        for group in groups[1:]:
            group["lr"] *= options["geometry_lr_factor"]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["train"]["weight_decay"])
    geometry_parameters = [parameter for group in groups[1:] for parameter in group["params"]]
    return optimizer, geometry_parameters, main_group["params"]


def train(model, sampler, validation, cfg, args, state, immutable, writer, *, geometry_reference=None):
    options = cfg["stage4"]
    show_cross = writer is not None and options.get("cross_view_render_weight", 0.) > 0
    cross_shown = False
    selection = options.get("selection")
    optimizer, geometry_parameters, gaussian_parameters = stage4_optimizer(model, cfg)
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
        if options.get("guided_crops") and not state["config"]["stage4"].get("guided_crops"):
            append_event(log, {"event": "enable_guided_crops", "cursor": progress["cursor"], "step": progress["step"]})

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
                norms = clip_training_gradients(geometry_parameters, gaussian_parameters,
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
                "height_error_m", "point_error_m", "gaussians",
                "seconds", "peak_allocated_mib",
            ) if name in metrics)
            print(f"E{cursor // len(sampler) + 1:04d} B{position + 1:03d}/{len(sampler)} "
                  f"V{len(event['views'])} U{event['step']} {line} "
                  f"{metrics.get('render_failure', metrics.get('skip_reason', ''))}".rstrip(),
                  flush=True)
            if writer:
                writer.scalars("train", metrics, progress["cursor"])
                if position == 0:
                    _preview(writer, artifact, progress["cursor"], "train/render",
                             low_view_elevation=options.get("low_view_elevation_deg"))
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


def _local_main(args, cfg):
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
        from geometry.full_frame_affine import configure_sampling
        if not args.eval_only:
            configure_sampling(cfg, sampler, args.affine_sampling, state if resume else None)
        _validate_training_source(state, cfg, immutable, resume, args.guided_crops)
        if cfg["stage4"].get("guided_crops"):
            sampler.config = {**sampler.config, "guided_crops": True}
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
        options = cfg["stage4"]
        prediction_side = options.get("prediction_side", cfg["geometry"]["dense_grid"])
        budget = options["max_gaussians"]
        capacity = "all valid Gaussians" if budget is None else f"up to {budget} Gaussians"
        print(f"stage four {options['mode']} · {options['protocol']} · {options['projection']} · "
              f"grid {prediction_side} · render {options['render_side']} · {capacity} · "
              f"{len(sampler)} crops/epoch · checkpoint {path}", flush=True)
        writer = (stack.enter_context(Stage4TensorBoard(work, cfg["tensorboard"],
                                                       state["progress"]["cursor"] if resume else 0))
                  if cfg["stage4"]["tensorboard"] else None)
        if writer is not None:
            print(f"[startup] TensorBoard log directory {writer.path.resolve()}", flush=True)
        train(model, sampler, validation, cfg, args, state if resume else None, immutable, writer,
              geometry_reference=reference)


def _stage4_manifest(train, validation, train_root, val_root):
    excluded = train.excluded_scenes
    if excluded:
        details = ", ".join(f"{item['scene']} ({item['usable_views']}/{item['required_views']})" for item in excluded)
        print(f"[startup] Excluding {len(excluded)} scenes with too few usable views (scene ID and usable/required): "
              f"{details}", flush=True)
    train_scenes = [scene for scene, *_ in train.scenes]
    val_scenes = [scene for scene, *_ in validation.scenes] if validation is not None else []
    manifest = {
        "train_root": str(train_root), "val_root": str(val_root) if val_root else None,
        "train_scene_ids": [scene.scene_id for scene in train_scenes],
        "val_scene_ids": [scene.scene_id for scene in val_scenes],
        "validation_enabled": validation is not None, "validation_crops": len(validation) if validation else 0,
        "excluded_train_scenes": excluded, "train_crops_per_epoch": len(train),
        "seed": train.seed, "views": train.config["views"], "protocol": train.protocol,
        "min_footprint_iou": train.config["min_footprint_iou"], "rpc_pixel_space": "crop",
    }
    return manifest


def _distributed_manifest(args, cfg):
    from dataset.enu_dataset import _file_digest

    train_root = discover_root(args.data_root).resolve()
    val_root = discover_root(args.val_root).resolve() if args.val_root else None
    print(f"[startup] Resolved training root {train_root}", flush=True)
    if val_root is not None and val_root == train_root:
        raise ValueError("use --all-scenes to train on the full root, or supply a distinct validation root")
    train, validation = _samplers(args, cfg, roots=(train_root, val_root))
    manifest = _stage4_manifest(train, validation, train_root, val_root)
    sources = sorted({name for sampler in (train, validation) if sampler is not None
                      for scene, *_ in sampler.scenes for view in scene.views
                      for name in (view.image_path, view.height_path, view.rpc_path)})
    fingerprint = args.dataset_fingerprint or "stat"
    print(f"[startup] Fingerprinting {len(sources)} input files ({fingerprint})", flush=True)
    entries = {}
    started = reported = time.monotonic()
    for count, name in enumerate(sources, 1):
        path = Path(name)
        if fingerprint == "sha256":
            entries[name] = _file_digest(path)
        else:
            stat = path.stat()
            entries[name] = [stat.st_size, stat.st_mtime_ns]
        now = time.monotonic()
        if now - reported >= 10.:
            print(f"[startup] Fingerprinted {count}/{len(sources)} input files ({now - started:.1f}s)", flush=True)
            reported = now
    manifest[f"source_{fingerprint}"] = entries
    return train, validation, manifest


def _reuse_stage4_data(args, cfg, path, *, archive=None, allow_index_superset=False):
    root = archive.root if archive is not None else Path(args.data_root).expanduser().resolve(strict=True)
    data = _sampler_data_config(args, cfg)
    options = cfg["stage4"]
    print(f"[startup][data-manifest] loading {path}", flush=True)
    try:
        with path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{path} is missing. Point --reuse-data-manifest to an existing stage-four run manifest.") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"{path} must contain a stage-four data manifest object")
    ids = manifest.get("train_scene_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"{path} must contain a nonempty train_scene_ids list from a stage-four run")
    excluded = manifest.get("excluded_train_scenes", [])
    saved_root = manifest.get("train_root")
    if archive is None and isinstance(saved_root, str) and root in Path(saved_root).parents:
        # Match discovery on the full startup path when --data-root names a wrapper directory.
        root = discover_root(root)
    expected = {
        "train_root": str(root), "val_root": None, "validation_enabled": False, "validation_crops": 0,
        "val_scene_ids": [], "seed": cfg["seed"], "views": data["views"], "protocol": options["protocol"],
        "min_footprint_iou": data["min_footprint_iou"], "rpc_pixel_space": "crop",
    }
    mismatches = [f"{key}: saved {manifest.get(key)!r}, requested {value!r}"
                  for key, value in expected.items() if manifest.get(key) != value]
    available = [kind for kind in ("stat", "sha256") if isinstance(manifest.get(f"source_{kind}"), dict)]
    fingerprint = args.dataset_fingerprint or (available[0] if len(available) == 1 else "stat")
    if fingerprint not in available:
        mismatches.append(f"dataset_fingerprint: saved {available!r}, requested {fingerprint!r}")
    saved_crops = manifest.get("train_crops_per_epoch")
    if type(saved_crops) is not int or saved_crops <= 0 or saved_crops % len(ids):
        mismatches.append(f"train_crops_per_epoch: saved {saved_crops!r}, expected a positive multiple of {len(ids)} scenes")
    if mismatches:
        raise ValueError(f"{path} must be a stage-four all-scenes data_manifest.json for the same dataset and "
                         f"sampling options. Differences: {'; '.join(mismatches)}")
    source_entries = manifest[f"source_{fingerprint}"]
    records = archive.scenes if archive is not None else read_cached_scene_index(root, args.data_index_cache)
    index = {scene.scene_id: scene for scene in records}
    excluded_ids = {item["scene"] for item in excluded}
    invalid_ids = len(set(ids)) != len(ids) or bool(set(ids) & excluded_ids)
    if archive is not None or allow_index_superset:
        matching_ids = set(ids) <= index.keys()
    else:
        matching_ids = set(index) == set(ids) | excluded_ids
    if invalid_ids or not matching_ids:
        raise ValueError(f"The training scene IDs in {path} do not match the dataset index")
    scenes = [index[scene_id] for scene_id in ids]
    sources = {name for scene in scenes for view in scene.views
               for name in (view.image_path, view.height_path, view.rpc_path)}
    if sources != source_entries.keys():
        raise ValueError(f"The source paths in {path} do not match the dataset index")
    if archive is not None and archive.source_entries(fingerprint, scenes) != source_entries:
        raise ValueError(f"The H5 source fingerprints do not match {path}")
    if archive is not None:
        scenes = archive.remap_scenes(scenes)
    train = Stage4Sampler(scenes, data, cfg["seed"], args.crops_per_scene, options["protocol"], options["render_side"],
                          single_source=options.get("cross_view_render_weight", 0.) > 0, defer_footprints=True)
    train.excluded_scenes = excluded
    if saved_crops != len(train):
        # The scene index and source fingerprints are independent of the run's crop budget.
        # The resulting manifest is still compared with the checkpoint on exact resume.
        manifest["train_crops_per_epoch"] = len(train)
        print(f"[startup][data-manifest] crops per epoch for this run: {saved_crops} -> {len(train)}", flush=True)
    print(f"[startup][data-manifest] reused {len(scenes)} scenes, {len(train)} crops per epoch; "
          "RPC footprints will be prepared on first use", flush=True)
    return train, None, manifest


def _stage4_h5_data(args, cfg):
    from dataset.h5_data import H5Data

    archive = H5Data(args.h5_data)
    if args.data_root:
        requested = Path(args.data_root).expanduser().resolve()
        if requested != archive.root and requested not in archive.root.parents:
            raise ValueError(f"--data-root {requested} does not match the H5 source {archive.root}")
    if args.reuse_data_manifest:
        return _reuse_stage4_data(args, cfg, args.reuse_data_manifest, archive=archive)
    options = cfg["stage4"]
    data = _sampler_data_config(args, cfg)
    train = Stage4Sampler(archive.remap_scenes(archive.scenes), data, cfg["seed"], args.crops_per_scene,
                          options["protocol"], options["render_side"],
                          single_source=options.get("cross_view_render_weight", 0.) > 0)
    original = {scene.scene_id: scene for scene in archive.scenes}
    kind = args.dataset_fingerprint or "stat"
    manifest = _stage4_manifest(train, None, archive.root, None)
    manifest[f"source_{kind}"] = archive.source_entries(kind, [original[sid] for sid in manifest["train_scene_ids"]])
    return train, None, manifest


def _stage4_data(args, cfg):
    if getattr(args, "h5_data", None):
        return _stage4_h5_data(args, cfg)
    previous_manifest = getattr(args, "reuse_data_manifest", None)
    if previous_manifest is not None:
        return _reuse_stage4_data(args, cfg, previous_manifest)
    path = args.prepared_data
    if path is None:
        return _distributed_manifest(args, cfg)
    options = cfg["stage4"]
    request = {
        "data_root": os.path.abspath(os.path.expanduser(args.data_root)),
        "val_root": os.path.abspath(os.path.expanduser(args.val_root)) if args.val_root else None,
        "data": enu_data_config(cfg), "seed": cfg["seed"], "fingerprint": args.dataset_fingerprint or "stat",
        "protocol": options["protocol"], "render_side": options["render_side"], "source_views": args.source_views,
        "crops_per_scene": args.crops_per_scene, "val_crops": args.val_crops,
        "single_source": options.get("cross_view_render_weight", 0.) > 0,
        "validate_on_training_root": not args.val_root and (args.eval_only or args.camera_check),
    }
    # Normalize tuples and lists before comparing the saved JSON request.
    request = json.loads(json.dumps(request))
    snapshot = None
    if not args.preflight_only:
        print(f"[startup][prepared-data] loading {path}", flush=True)
    try:
        with path.open(encoding="utf-8") as stream:
            snapshot = json.load(stream)
    except FileNotFoundError:
        pass
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid prepared dataset JSON at {path}. Use a new path with --preflight-only.") from error
    else:
        if isinstance(snapshot, dict) and {"manifest_version", "index_stamps"} <= snapshot.keys():
            raise ValueError(
                f"{path} is a TIFF scene index, not a --prepared-data snapshot. "
                "Keep the scene index and use --preflight-only --prepared-data with a new .prepared.json path."
            )
        if (not isinstance(snapshot, dict) or snapshot.get("version") != 1
                or not {"request", "manifest", "train", "validation"} <= snapshot.keys()):
            raise ValueError(f"Invalid prepared dataset format at {path}. Use a new path with --preflight-only.")

    if args.preflight_only:
        train, val, manifest = _distributed_manifest(args, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {"version": 1, "request": request, "manifest": manifest,
                           "train": train.prepared_state(manifest["train_root"]),
                           "validation": val.prepared_state(manifest["val_root"] or manifest["train_root"])
                           if val is not None else None})
        print(f"[startup][prepared-data] saved {path} ({len(train)} crops per epoch)", flush=True)
        return train, val, manifest

    if snapshot is None:
        raise ValueError(f"Prepared dataset {path} is missing. Run --preflight-only with --prepared-data first.")
    if snapshot["request"] != request:
        raise ValueError(f"Prepared dataset {path} has different data inputs or sampler options. Run preflight again.")
    train = Stage4Sampler.from_prepared_state(snapshot["train"])
    val = Stage4Sampler.from_prepared_state(snapshot["validation"]) if snapshot["validation"] is not None else None
    manifest = snapshot["manifest"]
    if (len(train) != manifest["train_crops_per_epoch"]
            or [scene.scene_id for scene, *_ in train.scenes] != manifest["train_scene_ids"]
            or manifest["validation_enabled"] != (val is not None)):
        raise ValueError(f"Prepared dataset {path} does not match its manifest. Run preflight again.")
    print(f"[startup][prepared-data] hit {path} ({len(train)} crops per epoch)", flush=True)
    return train, val, manifest


def _distributed_errors(cfg, stats, extra):
    if stats is not None:
        return _distributed_scene_errors(cfg, stats, extra)
    metrics = extra.get("gaussians", {})
    keys = ("affine_error_px", "affine_identity_px", "height_error_m", "xy_error_m")
    errors = {key: metrics[key] for key in keys if key in metrics}
    if "point_error_m" in metrics:
        errors["3d_error_m"] = metrics["point_error_m"]
    return errors


def _distributed_main(args, cfg, stack):
    from dataset.enu_dataset import _file_digest

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    check_single_node(world_size)
    if world_size > 1 and int(os.environ.get("RANK", "0")) == 0:
        print(f"[startup] Initializing {world_size} NCCL ranks for {args.config}", flush=True)
    runtime = init_distributed()
    device = runtime["device"]
    control = cpu_control_group(timeout=timedelta(hours=2))

    def primary(function):
        return primary_result(function, group=control)

    if world_size > 1 and is_main_process():
        print(f"[startup] Distributed groups initialized (object traffic: {'gloo' if control else 'nccl'})", flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(cfg["seed"])
    options, work = cfg["stage4"], args.work_dir
    # Checkpoints store scenes per rank per optimizer update, as in the original one-scene forward.
    cfg["train"]["accumulate_steps"] = args.batch_size * (args.accumulate_steps or 1)
    cfg["train"]["checkpoint_interval"] = options["checkpoint_interval"]
    options["all_scenes"] = args.all_scenes
    if not args.val_root and not args.eval_only and not args.camera_check:
        options.pop("selection", None)

    def prepare_work():
        work.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context((work / ".training.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = work / "last.pt"
        if args.auto_resume and last.is_file():
            return str(last)
        if last.exists() and not (args.preflight_only or args.eval_only or args.camera_check):
            raise FileExistsError(f"{work} already contains last.pt; use --auto-resume or a new directory")
        return None

    resume_path = primary(prepare_work)
    if is_main_process():
        print(f"[startup] Preparing training data at {args.h5_data or args.data_root}", flush=True)
    def prepare_data():
        sampler, validation, manifest = _stage4_data(args, cfg)
        if args.local_data_root:
            from dataset.stage4_mirror import use_mirror
            use_mirror(sampler, manifest, args.local_data_root)
            print(f"[startup] Reading training rasters and RPCs from {args.local_data_root}", flush=True)
        return sampler, validation, manifest

    sampler, validation, manifest = primary(prepare_data)

    def persist_data():
        prefix = "evaluation_" if args.eval_only else "preflight_" if args.preflight_only and resume_path else ""
        atomic_json(work / f"{prefix}config.json", cfg)
        atomic_json(work / f"{prefix}data_manifest.json", manifest)
        print(f"[startup] Indexed {len(manifest['train_scene_ids'])} training scenes, "
              f"{len(sampler)} crops per epoch and {manifest['validation_crops']} validation crops", flush=True)

    if args.preflight_only:
        primary(persist_data)
        return
    if args.camera_check:
        primary(lambda: _camera_check(validation, cfg, work))
        return
    if device.type != "cuda":
        raise RuntimeError("stage-four distributed training needs one CUDA GPU per rank for gsplat")
    precision = resolve_precision(device, args.precision, control_group=control)
    execution = {"version": 1, "world_size": get_world_size(), "precision": precision}
    weights = args.omega_weights.resolve(strict=True)
    if is_main_process():
        print(f"[startup] Verifying frozen Omega weights at {weights}", flush=True)
    provenance = primary(lambda: run_metadata(weights))
    immutable = {"weight_sha256": provenance["weights_sha256"], "omega_commit": provenance["omega_commit"],
                 "data_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}
    resume = resume_path is not None
    path = Path(resume_path) if resume else args.init_from
    if path is None:
        raise ValueError("provide --init-from or an existing --auto-resume run")
    state = torch.load(path, map_location="cpu", weights_only=False)
    reference = None
    selection = options.get("selection") if not args.eval_only else None
    if selection is not None:
        if args.geometry_reference:
            reference_path = args.geometry_reference.resolve(strict=True)
            immutable["geometry_reference_sha256"] = primary(lambda: _file_digest(reference_path))
            if not resume:
                def load_reference():
                    nonlocal reference
                    reference_state = torch.load(reference_path, map_location="cpu", weights_only=False)
                    if reference_state["phase"] != "enu_stage3_ray_relative_v2":
                        raise ValueError("--geometry-reference requires a stage-three checkpoint")
                    _validate_source(reference_state, cfg, immutable, False)
                    reference = reference_state["model"]

                primary(load_reference)
        elif resume:
            immutable["geometry_reference_sha256"] = state["immutable"]["geometry_reference_sha256"]
        elif state["phase"] == "enu_stage3_ray_relative_v2":
            immutable["geometry_reference_sha256"] = primary(lambda: _file_digest(path.resolve(strict=True)))
        else:
            raise ValueError("initializing from stage four with validation selection requires --geometry-reference")
    from geometry.full_frame_affine import configure_sampling
    if not args.eval_only:
        configure_sampling(cfg, sampler, args.affine_sampling, state if resume else None)
    switching_crops = _validate_training_source(state, cfg, immutable, resume, args.guided_crops)
    if resume and state.get("distributed", {}).get("execution") != execution:
        raise ValueError("exact resume needs the original trainer, world size and precision; use --init-from to migrate")

    def warmup_renderer():
        print("[startup] Preparing gsplat CUDA extension on rank 0", flush=True)
        prepare_gsplat_cuda()
        print("[startup] gsplat CUDA extension ready", flush=True)

    primary(warmup_renderer)
    if is_main_process():
        print(f"[startup] Loading stage four with {precision} autocast from {path}", flush=True)
    model = ENUGaussianModel(weights, cfg)
    model.initialize(state)
    model.to(device)
    if args.eval_only:
        def evaluate_only():
            result, artifact = evaluate(model, validation, cfg, args, None, state["progress"]["step"],
                                        baseline=args.baseline, capture_export=args.export, device=device,
                                        precision=precision, cursor=state["progress"]["cursor"])
            write_export(cfg, work, artifact)

        primary(evaluate_only)
        return

    if options.get("guided_crops"):
        sampler.config = {**sampler.config, "guided_crops": True}
    sampler.defer_coverage = args.gpu_render_coverage
    if args.disable_activation_checkpointing:
        model.geometry.omega.use_checkpoint = False
        model.geometry.ray_attention.activation_checkpointing = False
    if is_main_process() and args.batch_size > 1:
        print(f"[startup] Up to {args.batch_size} scenes per forward per GPU, "
              f"{cfg['train']['accumulate_steps']} scenes per update per GPU", flush=True)
    depth = args.prefetch_crops
    if depth is None and args.loader_backend == "process":
        depth = max(2 * args.workers, args.batch_size)
    loader = {"backend": args.loader_backend, "prefetch": depth, "cpu_threads": args.worker_threads}
    performance = {"batch_size": args.batch_size, "workers": args.workers, "gpu_render_coverage": args.gpu_render_coverage,
                   "activation_checkpointing": model.geometry.omega.use_checkpoint,
                   "profile_updates": args.profile_updates, "loader_backend": args.loader_backend,
                   "prefetch_crops": (depth or args.workers) if args.workers else 0,
                   "worker_threads": args.worker_threads, "frozen_diagnostics_every": args.frozen_diagnostics_every,
                   "local_data_root": str(args.local_data_root) if args.local_data_root else None,
                   "h5_data": str(args.h5_data.resolve()) if args.h5_data else None}
    primary(persist_data)
    primary(lambda: atomic_json(work / "environment.json", {**provenance, **immutable, "distributed": execution,
                         "performance": performance, "device": torch.cuda.get_device_name(device),
                         "gsplat": version("gsplat"), "cuda": torch.version.cuda}))
    optimizer, geo_parameters, gaussian_parameters = stage4_optimizer(model, cfg)
    train_cfg = cfg["train"]
    planned = train_cfg["max_epochs"] * math.ceil(len(sampler) / (get_world_size() * train_cfg["accumulate_steps"]))
    stop = min(planned, args.max_updates) if args.max_updates else planned
    scheduler = stage_scheduler(optimizer, {**train_cfg, "schedule_updates": planned,
                                            "warmup_updates": min(planned, train_cfg["warmup_updates"])})
    scaler = grad_scaler(precision)
    progress = {"step": 0, "cursor": 0}
    events = work / "events.jsonl"

    def record(event):
        append_event(events, event, console=event["event"] not in {"batch", "update", "skipped", "epoch"})

    def record_many(records):
        payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records)
        with events.open("a", encoding="utf-8") as stream:
            stream.write(payload)

    if resume:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["distributed"]["scaler"])
        progress = state["progress"]
        restore_rng_state(state["distributed"]["rng_by_rank"][runtime["rank"]], device)

        def resume_log():
            truncate_event_log(events, progress["cursor"], progress["step"],
                               byte_offset=state["distributed"]["event_log_offset"])
            record({"event": "resume", "step": progress["step"], "cursor": progress["cursor"], "path": str(path)})
            if switching_crops:
                record({"event": "enable_guided_crops", "cursor": progress["cursor"], "step": progress["step"]})
                print(f"[startup] Switching to reference-first crop sampling at cursor {progress['cursor']}", flush=True)

        primary(resume_log)
    else:
        primary(lambda: record({"event": "initialize_stage4", "path": str(path),
                                "source_update": state["progress"]["step"]}))

    writer = None

    def open_tensorboard():
        nonlocal writer
        if options["tensorboard"] and cfg["tensorboard"].get("enabled"):
            writer = stack.enter_context(Stage4TensorBoard(work, cfg["tensorboard"], progress["cursor"]))
            record({"event": "tensorboard", "log_dir": str(writer.path)})

    primary(open_tensorboard)

    def baseline():
        weights = None
        if reference is not None:
            weights = {key: value.cpu().clone() for key, value in model.trainable_state()["geometry"].items()}
            model.load_inherited_geometry(reference)
        try:
            result, _ = evaluate(model, validation, cfg, args, writer, 0, baseline=True, device=device,
                                 precision=precision, cursor=0)
        finally:
            if weights is not None:
                model.load_inherited_geometry(weights)
        if selection is not None:
            select_render_checkpoint(result, result, selection)
            progress["validation_reference"] = result

    if not resume and validation is not None:
        primary(baseline)

    best_pending = False

    def checkpoint(states):
        nonlocal best_pending
        with events.open("rb") as stream:
            os.fsync(stream.fileno())
            offset = os.fstat(stream.fileno()).st_size
        distributed_state = {"execution": execution, "rng_by_rank": states, "scaler": scaler.state_dict(),
                             "event_log_offset": offset}
        save_state(work / "last.pt", model, optimizer, scheduler, cfg, immutable, progress,
                   distributed_state=distributed_state)
        if best_pending:
            save_state(work / "best.pt", model, optimizer, scheduler, cfg, immutable, progress,
                       distributed_state=distributed_state)
            best_pending = False

    def validation_pass():
        nonlocal best_pending
        step = progress["step"]
        result, artifact = evaluate(model, validation, cfg, args, writer, step, capture_export=args.export,
                                    device=device, precision=precision, cursor=progress["cursor"])
        if selection is None:
            write_export(cfg, work, artifact)
            return
        decision = select_render_checkpoint(progress["validation_reference"], result, selection)
        score = [decision["metrics"]["psnr"], decision["metrics"]["ssim"]] if decision["accepted"] else None
        best = progress.get("best_selection")
        best_pending = score is not None and (best is None or score > best["score"])
        if best_pending:
            progress["best_selection"] = {"step": step, "score": score, "metrics": decision["metrics"]}
            directory = write_export(cfg, work, artifact, selected_step=step)
            if directory is not None:
                progress["best_selection"]["export"] = directory
        record({"event": "selection", "step": step, "cursor": progress["cursor"], **decision, "promoted": best_pending})

    def preview(monitor, artifact, cursor, *, fused, cross):
        if fused:
            _preview(monitor, artifact, cursor, "train/render",
                     low_view_elevation=options.get("low_view_elevation_deg"))
        if cross:
            _preview(monitor, artifact["cross_view"], cursor, "train/cross_view")

    def clip():
        return clip_training_gradients(geo_parameters, gaussian_parameters, train_cfg["gradient_clip"],
                                       options.get("gaussian_gradient_clip"))["gradient_norm"]

    train_distributed(model, sampler, optimizer, scheduler, cfg, device, progress, stop,
                      objective=partial(distributed_stage4_objective, frozen_diagnostics_every=args.frozen_diagnostics_every),
                      to_device=to_device, errors=_distributed_errors,
                      checkpoint=checkpoint, record=record, precision=precision, scaler=scaler, workers=args.workers,
                      monitor=writer, validation=validation_pass if validation is not None else None,
                      control_group=control, clip_gradients=clip, render_preview=preview,
                      validation_interval=options["eval_interval"], record_many=record_many,
                      profile_updates=args.profile_updates, batch_size=args.batch_size, loader_options=loader)


@elastic_record
def main():
    faulthandler.enable()
    args = parse_args()
    cfg = load_config(args.config, footprint_sigma_px=args.footprint_sigma_px)
    for key in ("mode", "protocol", "projection", "center", "render_side", "max_gaussians"):
        if getattr(args, key) is not None:
            cfg["stage4"][key] = getattr(args, key)
    if args.epochs:
        cfg["train"]["max_epochs"] = args.epochs
    cfg["stage4"].update(source_views=args.source_views, crops_per_scene=args.crops_per_scene, val_crops=args.val_crops)
    if args.guided_crops:
        cfg["stage4"]["guided_crops"] = True
    if args.frozen_diagnostics_every != 1 and cfg["stage4"]["mode"] != "frozen":
        raise ValueError("--frozen-diagnostics-every can only be changed with frozen geometry")
    distributed = (args.distributed or int(os.environ.get("WORLD_SIZE", "1")) > 1 or args.precision != "auto"
                   or args.profile_updates or args.gpu_render_coverage or args.disable_activation_checkpointing
                   or args.loader_backend != "thread" or args.prefetch_crops is not None or args.frozen_diagnostics_every != 1
                   or args.batch_size > 1 or args.all_scenes or args.accumulate_steps or args.preflight_only
                   or args.dataset_fingerprint
                   or args.prepared_data or args.reuse_data_manifest)
    try:
        if distributed:
            with ExitStack() as stack:
                _distributed_main(args, cfg, stack)
        else:
            _local_main(args, cfg)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
