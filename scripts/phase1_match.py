"""Sat2World matching and ENU geometry training and validation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
import errno
import faulthandler
import fcntl
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.distributed.elastic.multiprocessing.errors import record as elastic_record

from dataset.phase1_dataset import MAX_AFFINE_SHIFT_PX, prepare_samples
from engine.checkpoint import capture_rng_state, restore_rng_state
from engine.distributed import get_world_size, init_distributed, is_main_process, seed_everything
from engine.enu_ddp import (amp_context, check_single_node, cpu_control_group, grad_scaler,
                            primary_result, resolve_precision, train_distributed, truncate_event_log)
from engine.phase1_logging import format_batch_line
from loss.phase1_objective import MatchStatistics, matching_objective
from loss.enu_height_structure import STRUCTURE_METRICS, STRUCTURE_TERMS
from model.phase1_matcher import Phase1Matcher
from third_party import vggt_omega


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--affine-sampling", choices=("legacy", "full-frame"), help="Training only. New RPC-refit runs default to full-frame")
    parser.add_argument("--config", default="default_configs/phase1_match_4090.yaml")
    parser.add_argument("--data-root")
    parser.add_argument("--h5-data", type=Path, help="Packaged stage-three dataset for --all-scenes training")
    parser.add_argument("--val-root")
    parser.add_argument("--merge-val-into-train", action="store_true",
                        help="Use --val-root as additional training data and disable validation")
    parser.add_argument("--omega-weights", type=Path,
                        default=Path(__file__).resolve().parents[1] / "weights" / "vggt_omega_1b_512.pt",
                        help="Frozen Omega weights (default: weights/vggt_omega_1b_512.pt under the repository root)")
    parser.add_argument("--work-dir", required=True)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", type=Path)
    resume.add_argument("--auto-resume", action="store_true", help="Resume work-dir/last.pt when present")
    parser.add_argument("--distributed", action="store_true", help="Use the scene-level trainer, including on one GPU")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--workers", type=int, default=0, help="CPU prefetch workers per rank")
    parser.add_argument("--all-scenes", action="store_true", help="Train on every eligible scene under --data-root")
    parser.add_argument("--crops-per-scene", type=int, help="Global epoch budget per train scene")
    parser.add_argument("--data-index-cache", type=Path,
                        help="Shared online ENU index directory (default: work_dirs/enu_data_index)")
    parser.add_argument("--refresh-data-index", action="store_true", help="Rebuild the online ENU raster index")
    parser.add_argument("--dataset-fingerprint", choices=("stat", "sha256"),
                        help="Distributed dataset identity. Default: stat")
    parser.add_argument("--stage", choices=("match", "geometry"), help="ENU pipeline only")
    parser.add_argument("--views", type=int, help="ENU views per scene")
    parser.add_argument("--init-from", type=Path, help="Initialize ENU geometry weights from the preceding stage or fine-tune a stage-three checkpoint")
    parser.add_argument("--fresh", action="store_true", help="Initialize ENU geometry from frozen Omega only")
    parser.add_argument("--rpc-cache", type=Path, default=Path("work_dirs/enu_rpc_cache"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-updates", type=int, help="Override this invocation's stopping point only")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch budget")
    parser.add_argument("--batch-size", type=int, help="Stage three: maximum scenes per forward per GPU")
    parser.add_argument("--accumulate-steps", type=int,
                        help="Batches per optimizer update per GPU (one when --batch-size is given without this flag)")
    parser.add_argument("--rgb-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if args.data_root is None and args.h5_data is None:
        parser.error("--data-root or --h5-data is required")
    if args.h5_data and (args.val_root or args.merge_val_into_train or args.refresh_data_index or args.data_index_cache):
        parser.error("--h5-data uses the packaged index and does not accept a TIFF index or a separate validation root")
    if ((args.batch_size is not None and args.batch_size < 1)
            or (args.accumulate_steps is not None and args.accumulate_steps < 1)):
        parser.error("--batch-size and --accumulate-steps must be positive")
    if args.eval_only and not args.checkpoint and not args.resume:
        parser.error("--eval-only requires --checkpoint or --resume")
    if args.checkpoint and not args.eval_only:
        parser.error("--checkpoint is for evaluation; use --resume to continue training")
    if args.init_from and (args.resume or args.checkpoint or args.eval_only):
        parser.error("--init-from initializes weights for a new run and cannot be combined with resume or evaluation")
    if args.auto_resume and (args.eval_only or args.sanity_only or args.checkpoint):
        parser.error("--auto-resume is for training")
    if args.workers < 0 or (args.crops_per_scene is not None and args.crops_per_scene <= 0):
        parser.error("--workers must be nonnegative and --crops-per-scene must be positive")
    if args.fresh and (args.init_from or args.resume or args.checkpoint):
        parser.error("--fresh cannot be combined with --init-from, --resume or --checkpoint")
    return args


def enu_data_config(cfg):
    """Use the same sampler options for both phases of epoch-based ENU training."""
    data = dict(cfg["data"])
    if cfg.get("training_stage") == "geometry" or data.get("min_footprint_iou") is not None:
        geometry = cfg.get("geometry", {})
        for key in ("dense_grid", "continuous_dense_grid", "online_train_affine_px",
                    "clean_reference", "reference_relative_affine", "affine_augmentation"):
            if key in geometry:
                data[key] = geometry[key]
        if cfg.get("training_stage") == "geometry" and geometry.get("reconstruct_enu") and "enu_similarity" in geometry:
            data["enu_similarity"] = geometry["enu_similarity"]
    return data


def validate_surface_supervision(geometry, side):
    options = geometry.get("surface_supervision")
    structured = any(geometry.get("loss_weights", {}).get(key, 0.) for key in STRUCTURE_TERMS)
    weight = geometry.get("loss_weights", {}).get("height_normal", 0.)
    if options is None:
        if weight or structured:
            raise ValueError("height shape losses require surface_supervision")
        return
    numeric = ("normal_max_jump_m", "plane_max_truth_rms_m", "target_affine_grad")
    steps = ("target_affine_warmup_updates", "target_affine_ramp_updates")
    if not (isinstance(options, dict) and options.keys() - {"structure"} == {
        "cross_reprojection_source", "normal_scales", "plane_block", *numeric, *steps,
    }):
        raise ValueError("invalid surface_supervision fields")
    structure = options.get("structure")
    if structure is None:
        if structured:
            raise ValueError("height structure losses require surface_supervision.structure")
    elif (not isinstance(structure, dict) or structure.keys() != {
        "normal_balance", "ground_window", "anchor_window", "plane_blocks", "plane_rms_m", "step_min_m"
    } or any(type(structure[k]) not in (int, float) or not math.isfinite(structure[k])
             for k in ("normal_balance", "plane_rms_m", "step_min_m"))
        or not 0 <= structure["normal_balance"] <= 1
        or min(structure["plane_rms_m"], structure["step_min_m"]) <= 0
        or any(type(structure[k]) is not int or not 3 <= structure[k] <= side or structure[k] % 2 != 1
               for k in ("ground_window", "anchor_window"))
        or not isinstance(structure["plane_blocks"], (tuple, list)) or not structure["plane_blocks"]
        or not all(type(k) is int and 3 <= k <= side for k in structure["plane_blocks"])
    ):
        raise ValueError("invalid height structure options")
    if not all(type(options[key]) in (int, float) and math.isfinite(options[key]) for key in numeric):
        raise ValueError("surface_supervision thresholds and gradient gain must be finite numbers")
    if options["normal_max_jump_m"] <= 0 or options["plane_max_truth_rms_m"] <= 0:
        raise ValueError("surface supervision thresholds must be positive")
    scales, block = options["normal_scales"], options["plane_block"]
    if not (isinstance(scales, (list, tuple)) and scales and
            all(type(stride) is int and 1 <= stride < side for stride in scales) and
            list(scales) == sorted(set(scales)) and scales[0] == 1 and type(block) is int and 3 <= block <= side):
        raise ValueError("invalid normal scales or planar block size")
    source, gain = options["cross_reprojection_source"], options["target_affine_grad"]
    if source not in ("final", "pure_rpc") or not 0 <= gain <= 1 or (gain and source != "pure_rpc"):
        raise ValueError("target affine gradients require pure RPC reprojection and a gain in [0,1]")
    if any(type(options[key]) is not int or options[key] < minimum for key, minimum in zip(steps, (0, 1))):
        raise ValueError("target affine warmup/ramp must have nonnegative/positive integer lengths")


def validate_config(cfg):
    data, model, matching, train = (cfg[name] for name in ("data", "model", "matching", "train"))
    enu = cfg.get("pipeline") == "enu"
    if type(train.get("reconstruction_only", False)) is not bool or (
        train.get("reconstruction_only", False) and not (enu and stage3(cfg))
    ):
        raise ValueError("reconstruction_only requires a stage-three configuration")
    if enu:
        data = enu_data_config(cfg)
    height_jitter = data.get("height_jitter_m", 0.)
    if not math.isfinite(height_jitter) or height_jitter < 0:
        raise ValueError("height_jitter_m must be nonnegative and finite")

    if data.get("fine_ray_grid") is not None:
        from model.enu_ray_attention import FINE_RAY_GRID

        if not enu or data["fine_ray_grid"] != FINE_RAY_GRID:
            raise ValueError(f"fine_ray_grid must be {FINE_RAY_GRID} for the ENU fine_rgb lattice")
    offsets = data["ray_up_m"] if enu else data["ray_offsets_m"]
    if len(offsets) != 7 or not all(math.isfinite(x) for x in offsets) or offsets[3] != 0:
        raise ValueError("ray_offsets_m must contain seven finite heights with center zero")
    if any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("ray_offsets_m must increase strictly")
    views = data["views"]
    iou = data.get("min_footprint_iou")
    if iou is not None:
        ground_quantile = data.get("ground_height_quantile", .20)
        if not 0 < ground_quantile <= .5:
            raise ValueError("ground_height_quantile must be in (0, 0.5]")
        bounds = [views, views] if isinstance(views, int) else views
        if (not enu or train.get("max_epochs") is None
                or data.get("clean_reference") is not True or not data.get("online_train_affine_px")
                or not 0.8 <= iou <= 1 or not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(isinstance(value, int) for value in bounds) or not 3 <= bounds[0] <= bounds[1] <= 5
                or data["train_crops"] <= 0 or (not data.get("merge_val_into_train") and data["val_crops"] <= 0)):
            raise ValueError("epoch sampling requires ENU, a clean reference, 3–5 views, and IoU >= .8")
    elif not isinstance(views, int) or (views < 2 if enu else views not in (2, 3)):
        raise ValueError("invalid view count")
    online_affine = data.get("online_train_affine_px")
    if online_affine is None:
        if not 0 < data["zero_fraction"] <= 1:
            raise ValueError("invalid zero_fraction")
    elif not (enu and (cfg["training_stage"] == "geometry" or iou is not None)
              and isinstance(online_affine, (tuple, list))
              and len(online_affine) == 2 and 0 < online_affine[0] < online_affine[1] <= MAX_AFFINE_SHIFT_PX):
        raise ValueError(f"online_train_affine_px requires ENU sampling with 0 < low < high <= {MAX_AFFINE_SHIFT_PX:g}")
    augmentation = data.get("affine_augmentation", "rpc")
    if augmentation not in {"rpc", "rpc_refit"}:
        raise ValueError("affine augmentation must operate on RPC geometry")
    if augmentation == "rpc_refit":
        if not (enu and iou is not None and data.get("clean_reference") and online_affine is not None):
            raise ValueError("rpc_refit requires online epoch sampling with a clean reference")
        jitter = data.get("crop_jitter_px", 0)
        if type(jitter) is not int or jitter <= 0:
            raise ValueError("rpc_refit requires positive integer per-view crop_jitter_px")
        if any(cfg.get("geometry", {}).get(key) for key in
               ("camera_refinement", "late_camera_geometry", "camera_row_angle", "center_ray_gain")):
            raise ValueError("rpc_refit uses standard raymap tokens without calibration-specific features")
    if enu:
        low, high = data["fit"]["up_range_m"]
        if low > offsets[0] or high < offsets[-1] or low >= high:
            raise ValueError("ENU RPC fit domain must cover all ray levels")
        if min(data["fit"]["grid"], data["fit"]["levels"]) < 5:
            raise ValueError("ENU fits need at least five spatial and height nodes")
        if model["camera_pool"] not in {"regions", "mean", "off"} or model["lora"]["rank"] <= 0:
            raise ValueError("invalid ENU camera pool or LoRA rank")
        if cfg["training_stage"] == "geometry" or iou is not None:
            side = data.get("dense_grid")
            if not isinstance(side, int) or side < 32 or side > 512 or 512 % side:
                raise ValueError("dense_grid must be a divisor of 512 between 32 and 512")
        if cfg["training_stage"] == "geometry":
            geometry = cfg["geometry"]
            affine_only = geometry.get("affine_only", False)
            cross_view = geometry.get("cross_view_rays", False)
            reconstruct_enu = geometry.get("reconstruct_enu", False)
            if not isinstance(reconstruct_enu, bool):
                raise ValueError("reconstruct_enu must be boolean")
            height_parameterization = geometry.get("height_parameterization", "absolute")
            if height_parameterization not in ("absolute", "ray_relative"):
                raise ValueError("invalid stage-three height parameterization")
            if height_parameterization == "ray_relative" and not reconstruct_enu:
                raise ValueError("ray-relative height requires stage-three reconstruction")
            similarity = geometry.get("enu_similarity")
            if similarity is not None:
                if not reconstruct_enu or not isinstance(similarity, dict):
                    raise ValueError("ENU similarity requires stage-three reconstruction")
                if similarity.keys() != {"scale", "yaw_deg", "translation_m"}:
                    raise ValueError("ENU similarity requires scale, yaw_deg and translation_m")
                scale, yaw, translation = (similarity[k] for k in ("scale", "yaw_deg", "translation_m"))
                if (not isinstance(scale, (list, tuple)) or len(scale) != 2
                        or not all(math.isfinite(x) and x > 0 for x in scale) or scale[0] > scale[1]
                        or not math.isfinite(yaw) or not 0 <= yaw <= 180
                        or not isinstance(translation, (list, tuple)) or len(translation) != 3
                        or not all(math.isfinite(x) and x >= 0 for x in translation)):
                    raise ValueError("invalid ENU similarity bounds")
            if geometry.get("surface_supervision") is not None and not reconstruct_enu:
                raise ValueError("surface_supervision requires stage-three reconstruction")
            if reconstruct_enu:
                if not cross_view or affine_only or not geometry.get("clean_reference"):
                    raise ValueError("stage three requires the cross-view calibrator and a clean reference")
                if side != 128 or not data.get("continuous_dense_grid"):
                    raise ValueError("stage three needs the continuous 128x128 prediction grid")
                validate_surface_supervision(geometry, side)
                if not 0 < geometry["dense_backbone_grad"] <= 1 or not 0 < geometry["dense_xy_limit_m"] < math.inf:
                    raise ValueError("invalid dense backbone gradient or XY range")
                for key in ("self_reprojection_stride", "geometry_queries_per_edge", "geometry_warmup_updates"):
                    value = geometry[key]
                    if type(value) is not int or value < int(key != "geometry_warmup_updates"):
                        raise ValueError(f"invalid stage-three option {key}")
            if not isinstance(cross_view, bool):
                raise ValueError("cross_view_rays must be boolean")
            # Older saved cross-view configs enabled pairing implicitly.
            paired_affine = geometry.get("paired_affine", cross_view)
            if not isinstance(paired_affine, bool):
                raise ValueError("paired_affine must be boolean")
            if reconstruct_enu and paired_affine:
                raise ValueError("stage-three reconstruction uses one observation")
            if paired_affine and not cross_view:
                raise ValueError("paired_affine requires cross-view ray training")
            if cross_view and not ((affine_only or reconstruct_enu) and augmentation == "rpc_refit" and data.get("fine_ray_grid") and
                                   geometry.get("lora_scope") == "all" and geometry.get("lora_targets") == "all-linear"
                                   and model["lora"]["enabled"]):
                raise ValueError("cross-view ray training requires RPC refit, calibration, and full all-linear LoRA")
            if cross_view and not (type(geometry.get("ray_candidates")) is int
                                   and 1 <= geometry["ray_candidates"] <= 1024
                                   and type(geometry.get("ray_query_chunk")) is int
                                   and geometry["ray_query_chunk"] > 0):
                raise ValueError("cross-view ray attention requires valid ray_candidates and ray_query_chunk")
            if cross_view:
                ray_gain = geometry.get("ray_residual_gain", 0.)
                if not math.isfinite(ray_gain) or ray_gain <= 0:
                    raise ValueError("ray_residual_gain must be positive and finite")
                camera_gain = geometry.get("ray_camera_gain", 0.)
                if not math.isfinite(camera_gain) or camera_gain < 0:
                    raise ValueError("ray_camera_gain must be nonnegative and finite")
            if not isinstance(affine_only, bool):
                raise ValueError("affine_only must be boolean")
            if affine_only or reconstruct_enu:
                if not (geometry.get("clean_reference") and model.get("geometry")):
                    raise ValueError("affine-only calibration needs ENU rays and a clean reference")
                if geometry.get("lora_scope", "register") not in {"register", "register_and_last", "inter", "all"}:
                    raise ValueError("invalid affine-only LoRA scope")
                if geometry.get("lora_targets", "attention") not in {"attention", "all-linear"}:
                    raise ValueError("invalid affine-only LoRA targets")
                gain = geometry.get("center_ray_gain", 0.)
                if not math.isfinite(gain) or gain < 0:
                    raise ValueError("center_ray_gain must be nonnegative and finite")
                for option in ("camera_refinement", "late_camera_geometry", "camera_row_angle"):
                    if not isinstance(geometry.get(option, False), bool):
                        raise ValueError(f"{option} must be boolean")
                if geometry.get("camera_refinement") and (gain <= 0 or geometry.get("late_camera_geometry")):
                    raise ValueError("camera_refinement needs a positive gain and its own injection path")
                if geometry.get("camera_row_angle") and not (gain > 0 and geometry.get("late_camera_geometry")):
                    raise ValueError("camera_row_angle requires late camera injection with positive gain")
                if not math.isfinite(geometry["match_weight"]) or geometry["match_weight"] <= 0:
                    raise ValueError("affine-only training requires positive match_weight")
            for key in ("affine_limit_px", "bundle_delta_limit_px"):
                limit = geometry.get(key)
                if limit is not None and (not math.isfinite(limit) or limit <= 0):
                    raise ValueError(f"{key} must be positive and finite")
            for key in ("clean_reference", "reference_relative_affine"):
                if not isinstance(geometry.get(key, False), bool):
                    raise ValueError(f"{key} must be boolean")
            if geometry.get("clean_reference") and geometry.get("reference_relative_affine"):
                raise ValueError("clean_reference and reference_relative_affine are separate training modes")
            if geometry.get("bundle_warmup_updates", 0) < 0:
                raise ValueError("bundle_warmup_updates cannot be negative")
            loss_names = {"height_enu", "dense_enu", "camera_enu", "camera_initial_enu", "bundle_enu",
                          "track_enu", "dense_track_enu", "match", "affine_direct_px", "affine_final_px"}
            if geometry.get("reference_relative_affine") or geometry.get("clean_reference"):
                loss_names.add("reference_identity_px")
                if geometry.get("loss_weights", {}).get("reference_identity_px", 1.) <= 0:
                    raise ValueError("reference_identity_px must have positive weight")
            if affine_only or reconstruct_enu:
                loss_names = {"affine_direct_px", "reference_identity_px"}
                if reconstruct_enu:
                    from loss.enu_stage3_objective import LOSS_NAMES

                    loss_names.update((*LOSS_NAMES, "height_normal"))
                    if any(geometry["loss_weights"].get(key, 0.) <= 0. for key in LOSS_NAMES
                           if key != "height_abs_m"):
                        raise ValueError("stage three requires positive point, relative and reprojection weights")
                if paired_affine:
                    loss_names.add("affine_delta_px")
                    if geometry.get("loss_weights", {}).get("affine_delta_px", 1.) <= 0:
                        raise ValueError("paired training requires positive affine_delta_px weight")
                if geometry.get("loss_weights", {}).get("affine_direct_px", 1.) <= 0:
                    raise ValueError("affine-only training requires positive affine_direct_px weight")
            if reconstruct_enu:
                loss_names.update(STRUCTURE_TERMS)
            if any(key not in loss_names or not math.isfinite(value) or value < 0
                   for key, value in geometry.get("loss_weights", {}).items()):
                raise ValueError("unknown geometry loss or invalid loss weight")
    legacy = () if enu else (data["enu_scale_m"], data["height_standardization"]["scale_m"], model["ray_bias_sigma_px"])
    for value in (*legacy, data["height_tolerance_m"], matching["top_k"], matching["query_chunk"], matching["train_queries"], matching["fine_heatmap_sigma_px"],
                  train["accumulate_steps"], train["val_interval"], train["checkpoint_interval"]):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("scales and positive budgets must be finite and greater than zero")
    if not 0 <= matching["confidence_threshold"] <= 1:
        raise ValueError("confidence_threshold must be in [0,1]")
    if type(train["accumulate_steps"]) is not int:
        raise ValueError("accumulate_steps must be an integer")
    epochs = train.get("max_epochs")
    if epochs is not None:
        if (type(epochs) is not int or epochs <= 0
                or (not data.get("merge_val_into_train") and train.get("val_every_epochs", 1) <= 0)):
            raise ValueError("epoch mode requires positive epoch budgets")
    elif not 0 <= train["warmup_updates"] <= train["schedule_updates"]:
        raise ValueError("warmup_updates must be in [0,schedule_updates]")
    if train["warmup_updates"] < 0:
        raise ValueError("warmup_updates cannot be negative")
    tensorboard = cfg.get("tensorboard", {})
    if tensorboard.get("enabled") and (epochs is None or tensorboard["max_visual_points"] <= 0):
        raise ValueError("TensorBoard previews require epoch mode and a positive point count")


def run_metadata(weights):
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    package = Path(vggt_omega.__file__).resolve()
    commit = (package.parent / "UPSTREAM_COMMIT").read_text(encoding="ascii").strip()
    return {"weights": str(weights), "weights_sha256": digest.hexdigest(), "omega_package": str(package),
            "omega_commit": commit, "torch": str(torch.__version__)}


def stage_optimizer(model, config):
    grouped = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        geometric = name.startswith(("ray_encoder.", "scene_encoder.", "patch_geometry.", "camera_geometry.",
                                     "camera_center_geometry.", "ray_attention."))
        group = "lora" if name.startswith("omega.") else "geometry" if geometric else "head"
        if "reconstruction_lr" in config and name.startswith(("affine_head.", "point_decoder.", "surface_fusion.",
                                                               "height_head.", "point_head.")):
            group = "reconstruction"
        if "affine_lr" in config and name.startswith("affine_head."):
            group = "affine"
        rate = config[f"{group}_lr"]
        decay = config["weight_decay"] if param.ndim > 1 else 0.0
        key = (group, rate, decay)
        grouped.setdefault(key, []).append(param)
    return torch.optim.AdamW([{"name": name, "params": params, "lr": rate, "weight_decay": decay}
                              for (name, rate, decay), params in grouped.items()])


def stage_scheduler(optimizer, cfg):
    warmup = cfg["warmup_updates"]
    schedule = cfg["schedule_updates"]

    def multiplier(completed):
        if completed < warmup:
            return (completed + 1) / warmup
        fraction = min(1.0, (completed - warmup) / max(1, schedule - warmup))
        cosine = (1.0 + math.cos(math.pi * fraction)) * 0.5
        return cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def append_event(path, event, *, console=True):
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as out:
        out.write(line + "\n")
    if console:
        print(line, flush=True)


def affine_only_stage(cfg):
    return cfg.get("training_stage") == "geometry" and cfg["geometry"].get("affine_only", False)


def stage3(cfg):
    return cfg.get("training_stage") == "geometry" and cfg["geometry"].get("reconstruct_enu", False)


def cross_view_stage(cfg):
    return (affine_only_stage(cfg) or stage3(cfg)) and cfg["geometry"].get("cross_view_rays", False)


def phase_name(cfg):
    if cfg.get("stage4") is not None:
        return "enu_stage4_gaussians_v1"
    if cfg.get("pipeline") != "enu":
        return "match_only_v1"
    if stage3(cfg):
        if cfg["geometry"].get("height_parameterization") == "ray_relative":
            return "enu_stage3_ray_relative_v2"
        return "enu_stage3_dense_v1"
    if affine_only_stage(cfg):
        return "enu_match_affine_cross_view_v2" if cfg["geometry"].get("cross_view_rays") else "enu_match_affine_v1"
    if cfg["training_stage"] == "geometry":
        if cfg.get("data", {}).get("min_footprint_iou") is not None:
            return "enu_geometry_epoch_crops_v2"
        if cfg["geometry"].get("clean_reference"):
            return "enu_geometry_clean_reference_v1"
        if cfg["geometry"].get("reference_relative_affine"):
            return "enu_geometry_reference_relative_v1"
    return f"enu_{cfg['training_stage']}_v1"


def save_state(path, model, optimizer, scheduler, cfg, immutable, progress, *, distributed_state=None):
    payload = {"phase": phase_name(cfg), "model": model.trainable_state(),
               "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
               "config": cfg, "immutable": immutable, "progress": dict(progress),
               "rng": capture_rng_state() if distributed_state is None else None}
    if distributed_state is not None:
        payload["distributed"] = distributed_state
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as fp:
        temporary = Path(fp.name)
        try:
            torch.save(payload, fp)
            fp.flush()
            os.fsync(fp.fileno())
            fp.close()
            os.replace(temporary, path)
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOTSUP):
                    raise
            finally:
                os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)


def to_device(sample, device):
    inputs = {key: value.unsqueeze(0).to(device) if torch.is_tensor(value) else value
              for key, value in sample["inputs"].items()}
    labels = [{key: value.to(device) for key, value in direction.items()} for direction in sample["labels"]]
    return inputs, labels


def autocast(device):
    return amp_context(device, "bf16")


def memory_report(device):
    free, total = torch.cuda.mem_get_info(device)
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
        "free_at_sample_mib": round(free / 2**20, 1), "device_total_mib": round(total / 2**20, 1),
    }


def save_example(path, sample, examples):
    from PIL import Image, ImageDraw

    rgb = sample["inputs"]["images"][:2].mul(255).round().byte().permute(0, 2, 3, 1).numpy()
    canvas = Image.new("RGB", (1024, 512))
    for index, view in enumerate(rgb):
        canvas.paste(Image.fromarray(view), (512 * index, 0))
    draw = ImageDraw.Draw(canvas)
    selected = sorted(examples, key=lambda item: item["confidence"], reverse=True)
    boxes = set()
    for item in selected:
        row, col = item["source_rc"]
        box = (int(row // 64), int(col // 64))
        if box in boxes:
            continue
        boxes.add(box)
        row2, col2 = item["target_prediction_rc"]
        truth_row, truth_col = item["target_gt_rc"]
        color = "#22d3a0" if item["error_px"] <= 2 else "#ff8050"
        draw.line(((col, row), (512 + col2, row2)), fill=color, width=1)
        draw.ellipse((508 + col2, row2 - 4, 516 + col2, row2 + 4), outline=color, width=2)
        draw.ellipse((509 + truth_col, truth_row - 3, 515 + truth_col, truth_row + 3), outline="#ffffff", width=1)
        if len(boxes) == 24:
            break
    canvas.save(path)


def run_objective(model, inputs, labels, sample, cfg, *, generator=None, encoded=None, export=False, update=0,
                  prepared=None):
    if stage3(cfg):
        from loss.enu_stage3_objective import stage3_objective

        decoded = None
        if prepared is not None:
            encoded, decoded = prepared
        return stage3_objective(model, inputs, labels, sample["geometry"], cfg,
                                generator=generator, export=export, encoded=encoded, update=update, decoded=decoded)
    if affine_only_stage(cfg):
        from loss.enu_affine_objective import affine_objective

        paired_inputs, paired_geometry = None, None
        if "affine_pair" in sample:
            from model.enu_ray_attention import RAY_INPUT_KEYS

            paired = sample["affine_pair"]
            paired_inputs = {key: paired["inputs"][key].unsqueeze(0).to(inputs["images"].device)
                             for key in RAY_INPUT_KEYS}
            paired_geometry = paired["geometry"]
        return affine_objective(model, inputs, labels, sample["geometry"], cfg,
                                generator=generator, export=export, encoded=encoded,
                                paired_inputs=paired_inputs, paired_geometry=paired_geometry)
    if cfg.get("training_stage") == "geometry":
        from loss.enu_geometry_objective import geometry_objective

        return geometry_objective(model, inputs, labels, sample["geometry"], cfg,
                                  generator=generator, export=export, update=update)
    values = matching_objective(model, inputs, labels, cfg["matching"], generator=generator,
                                collect_examples=export, encoded=encoded)
    return (*values, {})


@torch.no_grad()
def validate(model, samples, cfg, device, work, step, kind, *, monitor=None, cursor=0, precision="bf16"):
    model.eval()
    config = cfg["matching"]
    enu = cfg.get("pipeline") == "enu"
    groups = {"all": MatchStatistics(), "zero": MatchStatistics(), "small": MatchStatistics()}
    by_scene = {}
    reports = []
    loss_totals = Counter()
    geometry_stage = cfg.get("training_stage") == "geometry"
    preview_index = max(range(len(samples)), key=lambda i: samples[i]["metadata"]["max_pixel_shift"]) if geometry_stage else 0
    for index, sample in enumerate(samples):
        inputs, labels = to_device(sample, device)
        with amp_context(device, precision):
            encoded = model(inputs) if enu and cfg["training_stage"] == "match" and index == 0 else None
            loss, components, supports, stats, examples, extra = run_objective(
                model, inputs, labels, sample, cfg, encoded=encoded, export=(index == preview_index),
            )
            if monitor:
                loss_totals.update({"total": float(loss), **{key: float(val) for key, val in components.items()}})
            if encoded is not None:
                matches = model.match_views(inputs, config, encoded)
                torch.save({"metadata": sample["metadata"],
                            "matches": {pair: {key: value.cpu() for key, value in record.items()}
                                        for pair, record in matches.items()}}, work / f"{kind}_{step:06d}_pairs.pt")
        status = sample["metadata"]
        geometry_export = extra.pop("export", None)
        if geometry_export is not None:
            torch.save({"metadata": status, **geometry_export}, work / f"{kind}_{step:06d}_enu_geometry.pt")
            if monitor:
                monitor.geometry_preview(sample, geometry_export, "validation/geometry", cursor)
                monitor.preview(sample, examples, cursor//max(1, cfg["data"]["train_crops"]), cursor, split="validation")
        groups["all"].merge(stats)
        groups.setdefault(status["variant"], MatchStatistics()).merge(stats)
        by_scene.setdefault(status["scene"], MatchStatistics()).merge(stats)
        reports.append({"metadata": status, "metrics": stats.report(), "supports": dict(supports), "loss": float(loss),
                        **({"geometry": extra} if extra else {})})
        if index == preview_index and examples:
            save_example(work / f"{kind}_{step:06d}.png", sample, examples)
            atomic_json(work / f"{kind}_{step:06d}_matches.json", examples)
    metrics = {key: stats.report() for key, stats in groups.items()}
    scene_metrics = {key: stats.report() for key, stats in by_scene.items()}
    usable_scenes = [m["accuracy_2px"] for m in scene_metrics.values() if m["accuracy_2px"] is not None]
    values = {"kind": kind, "step": step, "groups": metrics, "samples": reports, "scenes": scene_metrics,
              "scene_macro_accuracy_2px": sum(usable_scenes) / len(usable_scenes) if usable_scenes else None}
    geometry = [sample["geometry"] for sample in reports if "geometry" in sample]
    if geometry:
        observations = defaultdict(list)
        for sample_metrics in geometry:
            for key, value in sample_metrics.items():
                if not isinstance(value, (int, float)):
                    continue
                if math.isfinite(value):
                    observations[key].append(value)
                else:
                    sample_metrics[key] = None
        values["geometry"] = {key: float(np.mean(items)) for key, items in observations.items()}
        metrics["geometry"] = values["geometry"]
    atomic_json(work / f"{kind}_{step:06d}.json", values)
    event = {"event": kind, "step": step, "metrics": metrics, **memory_report(device)}
    if cfg.get("data", {}).get("min_footprint_iou") is not None:
        append_event(work / "events.jsonl", event, console=False)
    else:
        append_event(work / "events.jsonl", event)
    if monitor:
        monitor.scalars("validation/loss", {key: val/len(samples) for key, val in loss_totals.items()}, cursor)
        for group, scalars in metrics.items():
            prefix = "validation/geometry" if group == "geometry" else f"validation/matching/{group}"
            monitor.scalars(prefix, scalars, cursor)
        monitor.flush()
    return metrics


def sample_at(samples, cursor, seed):
    epoch, position = divmod(cursor, len(samples))
    order = torch.randperm(len(samples), generator=torch.Generator().manual_seed(seed + epoch))
    return samples[int(order[position])]


def _gradient_report(model):
    report = Counter()
    finite = True
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        prefix = name.partition(".")[0]
        block = name.split(".")[1:3] if name.startswith(("omega.inter_frame_blocks.", "omega.frame_blocks.")) else None
        norm = float(torch.linalg.vector_norm(param.grad.detach().float()))
        finite &= math.isfinite(norm)
        report[prefix] += norm * norm
        if prefix in {"ray_attention", "affine_head"}:
            report[".".join(name.split(".")[:2])] += norm * norm
        if block is not None:
            family, index = block
            tag = "lora_block" if family == "inter_frame_blocks" else "lora_frame_block"
            report[f"{tag}_{index}"] += norm * norm
    return {key: math.sqrt(value) if math.isfinite(value) else None for key, value in report.items()}, finite


def _assert_gradient_paths(model, groups, cfg):
    cross_view = cross_view_stage(cfg)
    if not model.geometry_enabled and not cross_view:
        return
    required = ["ray_encoder", "scene_encoder"]
    if cfg.get("pipeline") == "enu":
        required = ["ray_encoder", "patch_geometry"]
        if cross_view:
            required = [
                f"ray_attention.{name}"
                for name in ("ray_encoder", "coarse_q", "fine_q", "coarse_out", "fine_out")
            ]
            if cfg["geometry"].get("ray_camera_gain"):
                required.append("affine_head.geometry")
        elif cfg["model"]["camera_pool"] != "off":
            required.append("camera_geometry")
        if cfg["model"]["lora"]["enabled"]:
            required.extend(f"{'lora_block' if group == 'inter_frame_blocks' else 'lora_frame_block'}_{index}"
                            for group, index in sorted(model.lora_blocks))
        if affine_only_stage(cfg):
            required.extend(("affine_head", "descriptor", "fine_rgb"))
            if hasattr(model, "camera_refinement"):
                required.append("camera_refinement")
            elif hasattr(model, "camera_center_geometry"):
                required.append("camera_center_geometry")
        elif stage3(cfg):
            required.extend(("affine_head", "descriptor", "fine_rgb", "point_decoder",
                             "surface_fusion", "point_head", "height_head"))
        elif cfg["training_stage"] == "geometry":
            required.extend(("affine_head", "point_head"))
            if cfg["geometry"].get("reference_relative_affine"):
                required.append("reference_camera_embedding")
            if cfg["geometry"].get("separate_height_head"):
                required.extend(("height_head", "descriptor", "fine_rgb"))
    if stage3(cfg) and cfg["train"].get("reconstruction_only"):
        required = ["point_decoder", "surface_fusion", "point_head", "height_head"]
    if not all(groups.get(name, 0) > 0 for name in required):
        raise RuntimeError(f"training loss failed to reach required parameter groups {required}: {groups}")


def _geometry_errors(cfg, extra):
    errors = {}
    if cfg.get("training_stage") != "geometry":
        return errors
    errors["affine_error_px"] = extra["affine_final_grid_mae_px"]
    if affine_only_stage(cfg) or stage3(cfg):
        errors.update(affine_identity_px=extra["affine_identity_grid_mae_px"],
                      affine_center_px=extra["affine_center_mae_px"],
                      affine_identity_center_px=extra["affine_identity_center_mae_px"],
                      affine_linear_px=extra["affine_linear_grid_mae_px"],
                      affine_identity_linear_px=extra["affine_identity_linear_grid_mae_px"],
                      reference_raw_px=extra["reference_raw_grid_mae_px"])
        if "affine_delta_grid_mae_px" in extra:
            errors.update(affine_delta_px=extra["affine_delta_grid_mae_px"],
                          affine_delta_identity_px=extra["affine_delta_identity_grid_mae_px"])
    if not affine_only_stage(cfg):
        errors.update(height_error_m=extra["height_mae_m"],
                      xy_error_m=extra["dense_xy_mae_m"],
                      **{"3d_error_m": extra["dense_enu_mae_m"]})
        if stage3(cfg):
            errors.update(height_zero_error_m=extra["height_zero_mae_m"],
                          height_relative_error_m=extra["height_relative_mae_m"],
                          point_consistency_error_m=extra["point_consistency_mae_m"],
                          self_reprojection_px=extra["self_reprojection_mae_px"],
                          cross_reprojection_px=extra["cross_reprojection_mae_px"])
            if cfg["geometry"].get("surface_supervision") is not None:
                errors.update({key: extra.get(key) for key in (
                    "normal_angle_deg", "plane_distance_rms_m", "plane_ripple_rms_m",
                    "rpc_cross_reprojection_mae_px", "final_cross_reprojection_mae_px",
                    "rpc_cross_low_px", "rpc_cross_medium_px", "rpc_cross_high_px",
                    "final_cross_low_px", "final_cross_medium_px", "final_cross_high_px",
                )})
            if (cfg["geometry"].get("surface_supervision") or {}).get("structure"):
                errors.update({key: extra.get(key) for key in STRUCTURE_METRICS})
    return errors


def _distributed_scene_errors(cfg, stats, extra):
    errors = _geometry_errors(cfg, extra)
    if stats is not None:
        errors.update(match_error_px=stats.match_error_px(),
                      match_candidate_window_recall=stats.candidate_window_recall())
    return errors


def train(model, train_samples, val_samples, optimizer, scheduler, cfg, immutable, progress, work, device, stop,
          *, monitor=None):
    options = cfg["train"]
    log = work / "events.jsonl"
    skipped = 0
    checked_geometry = False
    batches_per_epoch = len(train_samples)
    epochs = options.get("max_epochs")
    batch_limit = epochs*batches_per_epoch if epochs is not None else None
    log_batches = options.get("log_each_batch", epochs is not None)
    geometry_stage = cfg.get("training_stage") == "geometry"
    data_options = enu_data_config(cfg) if cfg.get("pipeline") == "enu" else cfg.get("data", {})
    online_affine = data_options.get("online_train_affine_px")
    clean_reference = data_options.get("clean_reference", False)
    cross_view = cross_view_stage(cfg)
    paired_affine = cross_view and cfg["geometry"].get("paired_affine", True)
    if online_affine is not None:
        from dataset.enu_dataset import augment_enu_training_sample

    dynamic = cfg.get("data", {}).get("min_footprint_iou") is not None
    previous_seconds = progress.get("elapsed_seconds", 0.)
    start_time = time.perf_counter()
    loaded_epoch = None
    epoch_samples = train_samples

    def record(event):
        if dynamic:
            append_event(log, event, console=False)
        else:
            append_event(log, event)

    while progress["step"] < stop and (batch_limit is None or progress["cursor"] < batch_limit):
        if dynamic:
            epoch = progress["cursor"]//batches_per_epoch
            if epoch != loaded_epoch:
                epoch_samples = train_samples.for_epoch(epoch)
                loaded_epoch = epoch
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        losses = Counter()
        supports = Counter()
        failed = False
        sources = []
        accumulation = int(options["accumulate_steps"])
        if epochs is not None:
            accumulation = min(accumulation, batches_per_epoch-progress["cursor"] % batches_per_epoch)
        rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        for micro in range(accumulation):
            started = time.perf_counter()
            cursor = progress["cursor"]
            epoch_index, batch_index = divmod(cursor, batches_per_epoch)
            sample = sample_at(epoch_samples, cursor, cfg["seed"])
            if data_options.get("affine_augmentation") == "rpc_refit":
                _, sample = train_samples.draw_affine_observation(sample, epoch_index, cursor, paired=paired_affine)
            elif online_affine is not None:
                sample = augment_enu_training_sample(sample, data_options, online_affine, cfg["seed"], cursor,
                                                     clean_reference=clean_reference)
            progress["cursor"] += 1
            meta = sample["metadata"]
            sources.append((meta["scene"], meta["crop_index"], meta["variant"]))
            preview = monitor is not None and batch_index == 0
            batch_losses, counts, examples, extra = {}, {}, [], {}
            stats = None
            batch_status = "skipped_window" if failed else "ok"
            if not failed:
                inputs, labels = to_device(sample, device)
                generator = torch.Generator().manual_seed(cfg["seed"] + 25007 + cursor)
                stage_args = {"update": progress["step"]} if geometry_stage else {}
                with autocast(device):
                    loss, components, counts, stats, examples, extra = run_objective(
                        model, inputs, labels, sample, cfg, generator=generator, export=preview, **stage_args,
                    )
                if bool(torch.isfinite(loss)):
                    (loss / accumulation).backward()
                    batch_losses = {"total": float(loss.detach()),
                                    **{name: float(value.detach()) for name, value in components.items()}}
                    losses.update(batch_losses)
                    supports.update(counts)
                    if epochs is not None:
                        epoch_losses = progress.setdefault("epoch_loss_sums", {})
                        for key, value in batch_losses.items():
                            epoch_losses[key] = epoch_losses.get(key, 0.0) + value
                        progress["epoch_finite_batches"] = progress.get("epoch_finite_batches", 0) + 1
                else:
                    batch_status = "nonfinite_loss"
                    failed = True
            errors = {}
            if batch_status == "ok" and stats is not None:
                errors["match_error_px"] = stats.match_error_px()
                if cross_view:
                    errors["match_candidate_window_recall"] = stats.candidate_window_recall()
            if dynamic and geometry_stage and batch_status == "ok":
                errors.update(_geometry_errors(cfg, extra))
                epoch_errors = progress.setdefault("epoch_error_sums", {})
                for key, error in errors.items():
                    if error is not None:
                        count, total = epoch_errors.get(key, (0, 0.))
                        epoch_errors[key] = count + 1, total + error
            if log_batches:
                augmentation = {key: meta[key] for key in ("view_pixel_shifts_px", "input_forward_affines")
                                if online_affine is not None}
                event = {"event": "batch", "epoch": epoch_index+1, "batch": batch_index+1,
                         "batches_per_epoch": batches_per_epoch, "cursor": cursor+1,
                         "completed_updates": progress["step"], "accumulation": [micro+1, accumulation],
                         "scene": meta["scene"], "crop": meta["crop_index"], "variant": meta["variant"],
                         "views": meta["view_ids"], "status": batch_status, "loss": batch_losses,
                         "supports": dict(counts), "learning_rates": rates, "errors": errors,
                         "seconds": round(time.perf_counter()-started, 3), **augmentation}
                if "target_affine_grad_gain" in extra and batch_status == "ok":
                    event["target_affine_grad_gain"] = extra["target_affine_grad_gain"]
                if cross_view:
                    event.update(input_height_m=meta.get("input_height_m", meta["ground_height_m"]),
                                 fine_ray_valid_fraction=meta["fine_ray_valid_fraction"],
                                 fine_ray_max_roundtrip_px=meta["fine_ray_max_roundtrip_px"])
                    if paired_affine:
                        event["paired_view_pixel_shifts_px"] = sample["affine_pair"]["metadata"]["view_pixel_shifts_px"]
                if "enu_similarity" in meta:
                    event["enu_similarity"] = meta["enu_similarity"]
                if dynamic:
                    elapsed_seconds = previous_seconds + time.perf_counter()-start_time
                    event.update(elapsed_seconds=elapsed_seconds,
                                 eta_seconds=elapsed_seconds*(batch_limit-cursor-1)/(cursor+1),
                                 footprint_iou=meta["footprint_iou"], windows=meta["windows"],
                                 enu_origin=meta["enu_origin"], ground_height_m=meta["ground_height_m"],
                                 ground_height_support=meta["ground_height_support"],
                                 rpc_fit_p95_px=[f["p95_px"] for f in meta["fit"]])
                    if "crop_iou_lower_bound" in meta:
                        event.update(crop_safe_radius_px=meta["crop_safe_radius_px"],
                                     crop_iou_lower_bound=meta["crop_iou_lower_bound"])
                    if "affine_augmentation" in meta:
                        event.update(affine_augmentation=meta["affine_augmentation"],
                                     affine_crop_retries=meta.get("affine_crop_retries", 0))
                    print(format_batch_line(event, epochs, geometry_stage), flush=True)
                record(event)
            if monitor:
                monitor.scalars("train/batch/loss", batch_losses, cursor+1)
                monitor.scalars("train/batch/support", counts, cursor+1)
                if errors:
                    monitor.scalars("train/batch/error", errors, cursor+1)
                monitor.scalars("train/batch", {"seconds": time.perf_counter()-started}, cursor+1)
                if "target_affine_grad_gain" in extra and batch_status == "ok":
                    monitor.scalars("train/batch/geometry", {
                        "target_affine_grad_gain": extra["target_affine_grad_gain"],
                    }, cursor+1)
                if preview:
                    monitor.preview(sample, examples, epoch_index+1, cursor+1)
                    if "export" in extra and batch_status == "ok":
                        artifact = extra.pop("export")
                        monitor.geometry_preview(sample, artifact, "train/geometry", cursor+1)
                        if "paired_export" in extra:
                            monitor.geometry_preview(sample["affine_pair"], extra.pop("paired_export"),
                                                     "train/geometry/paired", cursor+1)
                        monitor.scalars("train/geometry/epoch_first_batch", extra, cursor+1)
        groups, finite = _gradient_report(model)
        updated = not failed and finite and bool(supports["coarse"])
        if not updated:
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            record({"event": "skipped", "step": progress["step"], "cursor": progress["cursor"],
                               "supports": dict(supports), "finite_gradients": finite, "finite_loss": not failed})
            if skipped >= 4:
                raise FloatingPointError("four consecutive invalid accumulation windows")
        else:
            skipped = 0
            if not checked_geometry:
                _assert_gradient_paths(model, groups, cfg)
                checked_geometry = True
            norm = float(torch.nn.utils.clip_grad_norm_(
                (param for param in model.parameters() if param.requires_grad),
                options["gradient_clip"], error_if_nonfinite=True,
            ))
            previous = model.descriptor[-1].weight.detach().clone() if progress["step"] == 0 else None
            optimizer.step()
            scheduler.step()
            progress["step"] += 1
            torch.cuda.synchronize(device)
            delta = None if previous is None else float((model.descriptor[-1].weight.detach()-previous).abs().max())
            if delta is not None and delta <= 0:
                raise RuntimeError("AdamW did not change the descriptor weights on the first update")
            update_losses = {key: value/accumulation for key, value in losses.items()}
            elapsed = time.perf_counter()-t0
            memory = memory_report(device)
            record({"event": "update", "step": progress["step"], "cursor": progress["cursor"], "sources": sources,
                               "loss": update_losses, "supports": dict(supports), "gradient_norm": norm,
                               "gradient_by_module": groups, "first_descriptor_max_delta": delta,
                               "learning_rates": rates, "seconds": round(elapsed, 3), **memory})
            if monitor:
                for prefix, values in (("loss", update_losses), ("lr", rates), ("grad_norm", groups),
                                       ("runtime", {"seconds": elapsed, "gradient_norm": norm, **memory})):
                    monitor.scalars(f"train/update/{prefix}", values, progress["cursor"])
        step, cursor = progress["step"], progress["cursor"]
        final = step == stop or (batch_limit is not None and cursor >= batch_limit)
        epoch_done = epochs is not None and cursor % batches_per_epoch == 0
        if epoch_done:
            epoch = cursor//batches_per_epoch
            count = progress.pop("epoch_finite_batches", 0)
            epoch_losses = {key: value/max(1,count) for key, value in progress.pop("epoch_loss_sums", {}).items()}
            epoch_errors = {key: total/n for key, (n, total) in progress.pop("epoch_error_sums", {}).items()}
            record({"event": "epoch", "epoch": epoch, "cursor": cursor, "step": step,
                    "finite_batches": count, "loss": epoch_losses, **({"errors": epoch_errors} if epoch_errors else {})})
            if monitor:
                monitor.scalars("train/epoch/loss", epoch_losses, cursor)
                if epoch_errors:
                    monitor.scalars("train/epoch/error", epoch_errors, cursor)
                monitor.scalars("train/epoch", {"number": epoch, "finite_batches": count}, cursor)
        validate_due = val_samples and (
            (updated and step % options["val_interval"] == 0) if epochs is None
            else epoch_done and (cursor//batches_per_epoch) % options.get("val_every_epochs", 1) == 0
        )
        if val_samples and (validate_due or final):
            scores = validate(model, val_samples, cfg, device, work, step, "validation", monitor=monitor, cursor=cursor)
            all_metrics = scores["all"]
            score = [all_metrics["accuracy_2px"] or 0.0, all_metrics["coarse_candidate_recall"] or 0.0]
            if affine_only_stage(cfg):
                score.insert(0, -scores["geometry"]["affine_final_grid_mae_px"])
            elif stage3(cfg):
                r = scores["geometry"]
                score = [-r["dense_enu_mae_m"], -r["affine_final_grid_mae_px"]] if "dense_enu_mae_m" in r else None
            elif geometry_stage:
                geometry_metrics = scores["geometry"]
                dense_error = geometry_metrics.get("dense_enu_mae_m", math.inf)
                affine_error = geometry_metrics.get("affine_final_grid_mae_px", math.inf)
                camera_error = geometry_metrics.get("camera_corrected_px", math.inf)
                score = [-dense_error - affine_error, -camera_error] if all(
                    math.isfinite(value) for value in (dense_error, affine_error, camera_error)) else None
            if dynamic:
                progress["elapsed_seconds"] = previous_seconds + time.perf_counter()-start_time
            if score is not None and (progress["best_score"] is None or score > progress["best_score"]):
                progress["best_score"] = score
                save_state(work / "best.pt", model, optimizer, scheduler, cfg, immutable, progress)
        if epoch_done or final or (updated and step % options["checkpoint_interval"] == 0):
            if dynamic:
                progress["elapsed_seconds"] = previous_seconds + time.perf_counter()-start_time
            save_state(work / "last.pt", model, optimizer, scheduler, cfg, immutable, progress)
            if monitor:
                monitor.flush()


def _main(args, cleanup):
    config_path = Path(args.config).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Training config file not found: {config_path}")
    config_text = config_path.read_text()
    cfg = json.loads(config_text) if config_path.suffix.lower() == ".json" else yaml.safe_load(config_text)
    if not isinstance(cfg, dict):
        raise ValueError(f"Training config must be a mapping: {config_path}")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = (args.distributed or world_size > 1 or args.precision != "auto"
                   or args.batch_size is not None or args.h5_data is not None)
    if distributed:
        check_single_node(world_size)
    if world_size > 1 and int(os.environ.get("RANK", "0")) == 0:
        print(f"[startup] Initializing {world_size} NCCL ranks for {config_path}", flush=True)
    runtime = init_distributed() if distributed else None
    control_group = cpu_control_group() if distributed else None
    primary = partial(primary_result, group=control_group)
    device = runtime["device"] if distributed else torch.device("cuda:0")
    if world_size > 1 and is_main_process():
        control_backend = "gloo" if control_group is not None else "nccl"
        print(f"[startup] Distributed groups initialized (object traffic: {control_backend})", flush=True)
    if distributed and device.type != "cuda" and (not args.preflight_only or get_world_size() > 1):
        raise RuntimeError("ENU distributed training requires a CUDA GPU on each rank")
    work = Path(args.work_dir)

    def prepare_work():
        work.mkdir(parents=True, exist_ok=True)
        if distributed:
            lock = cleanup.enter_context((work / ".training.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"another trainer owns {work}") from error
        last = work / "last.pt"
        if args.auto_resume and last.is_file():
            return str(last)
        if last.exists() and not (args.resume or args.eval_only or args.sanity_only):
            raise FileExistsError(f"{work} already contains a checkpoint. Use --auto-resume or a new directory.")
        return None

    auto_checkpoint = primary(prepare_work)
    if auto_checkpoint is not None:
        args.resume, args.init_from, args.fresh = Path(auto_checkpoint), None, False

    def record(event):
        if is_main_process():
            append_event(work / "events.jsonl", event, console=not distributed or event["event"] not in {
                "batch", "update", "skipped", "epoch",
            })

    enu = cfg.get("pipeline") == "enu"
    if (args.stage or args.views or args.init_from) and not enu:
        raise ValueError("stage, views and initialization overrides require the ENU config")
    if args.rgb_only:
        cfg["model"]["geometry"] = False
    if args.stage:
        cfg["training_stage"] = args.stage
    if args.views:
        cfg["data"]["views"] = args.views
    if args.merge_val_into_train:
        cfg["data"]["merge_val_into_train"] = True
    if args.all_scenes:
        cfg["data"]["all_scenes"] = True
    if args.crops_per_scene is not None:
        cfg["data"]["crops_per_scene"] = args.crops_per_scene
    online = enu and cfg["data"].get("min_footprint_iou") is not None
    if not online and (args.data_index_cache is not None or args.refresh_data_index):
        raise ValueError("--data-index-cache and --refresh-data-index require online ENU sampling")
    if cfg["data"].get("all_scenes"):
        cfg["data"].setdefault("crops_per_scene", 1)
        if not online or args.val_root or cfg["data"].get("merge_val_into_train"):
            raise ValueError("--all-scenes requires an online ENU dataset without a separate validation root")
        if args.eval_only:
            raise ValueError("--eval-only requires a validation split")
    if cfg["data"].get("crops_per_scene") is not None:
        count = cfg["data"]["crops_per_scene"]
        if not online or type(count) is not int or count <= 0:
            raise ValueError("crops_per_scene requires online ENU and a positive integer")
    if not distributed and (args.workers or args.dataset_fingerprint):
        raise ValueError("--workers and --dataset-fingerprint require the scene-level trainer (--distributed)")
    if distributed and (not online or (cfg["train"].get("max_epochs") is None and args.epochs is None)):
        raise ValueError("the scene-level trainer requires epoch-based online ENU sampling")
    if cfg["data"].get("merge_val_into_train"):
        if not enu or cfg["data"].get("min_footprint_iou") is None or not args.val_root:
            raise ValueError("--merge-val-into-train requires epoch-based ENU training and --val-root")
        if args.eval_only:
            raise ValueError("--eval-only requires a validation split")
    geometry_stage = enu and cfg["training_stage"] == "geometry"
    if (args.batch_size is not None or args.h5_data is not None) and not (online and stage3(cfg)):
        raise ValueError("--batch-size and --h5-data require online ENU stage-three training")
    if args.h5_data is not None and not cfg["data"].get("all_scenes"):
        raise ValueError("--h5-data requires --all-scenes")
    if args.fresh and not geometry_stage:
        raise ValueError("--fresh is for ENU geometry")
    if stage3(cfg) and args.fresh:
        raise ValueError("stage three requires trained stage-two or stage-three weights via --init-from")
    if geometry_stage and not (args.fresh or args.init_from or args.checkpoint or args.resume or args.preflight_only):
        raise ValueError("ENU geometry requires --fresh, --init-from, --resume or --checkpoint")
    if args.init_from and cfg["training_stage"] != "geometry":
        raise ValueError("--init-from is for ENU geometry")
    if args.epochs is not None:
        cfg["train"]["max_epochs"] = args.epochs
    batch_size = args.batch_size or 1
    if args.batch_size is not None:
        cfg["train"]["accumulate_steps"] = batch_size * (args.accumulate_steps or 1)
    elif args.accumulate_steps is not None:
        cfg["train"]["accumulate_steps"] = args.accumulate_steps
    validate_config(cfg)
    if args.max_updates is not None and args.max_updates < 1:
        raise ValueError("max updates must be positive")
    if world_size > 1:
        if is_main_process():
            print(f"[startup] Checking NCCL CUDA all-reduce across {world_size} ranks", flush=True)
        probe = torch.ones(1, device=device)
        dist.all_reduce(probe)
        if probe.item() != world_size:
            raise RuntimeError(f"NCCL CUDA all-reduce returned {probe.item()}, expected {world_size}")
        if is_main_process():
            print("[startup] NCCL CUDA all-reduce passed", flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed = int(cfg["seed"])
    if distributed:
        seed_everything(seed)
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    if distributed and is_main_process():
        print(f"[startup] Indexing training data at {args.h5_data or args.data_root}", flush=True)
    if enu:
        from dataset.enu_dataset import prepare_enu_samples

        data_cfg = enu_data_config(cfg)
        if data_cfg.get("min_footprint_iou") is not None:
            from dataset.enu_epoch_dataset import prepare_epoch_enu_samples
            from dataset.io import load_or_build_scene_index

            index_scenes = partial(load_or_build_scene_index,
                                   cache_dir=args.data_index_cache or Path("work_dirs/enu_data_index"),
                                   refresh=args.refresh_data_index)
            def prepare_online():
                archive = None
                if args.h5_data is not None:
                    from dataset.h5_data import H5Data

                    archive = H5Data(args.h5_data)
                    print(f"[startup][h5-data] Loaded packaged index for {len(archive.scenes)} scenes", flush=True)
                return prepare_epoch_enu_samples(
                    args.data_root, args.val_root, data_cfg, seed, index_scenes=index_scenes,
                    source_fingerprint=args.dataset_fingerprint or ("stat" if distributed else "sha256"),
                    archive=archive,
                )

            train_samples, val_samples, manifest = primary(prepare_online)
        else:
            train_samples, val_samples, manifest = prepare_enu_samples(
                args.data_root, args.val_root, data_cfg, seed, args.rpc_cache,
            )
    else:
        train_samples, val_samples, manifest = prepare_samples(args.data_root, args.val_root, cfg["data"], seed)
    if args.preflight_only:
        if is_main_process():
            if online and not distributed:
                first_epoch = train_samples.for_epoch(0)
                atomic_json(work / "epoch_000001_samples.json", [sample["metadata"] for sample in first_epoch])
            atomic_json(work / "data_manifest.json", manifest)
            atomic_json(work / "config.json", cfg)
            print(f"Prepared {len(train_samples)} training and {len(val_samples)} validation samples in {work}", flush=True)
        return

    if distributed and is_main_process():
        print(f"[startup] Indexed {len(manifest['train_scene_ids'])} training scenes, "
              f"{len(train_samples)} crops per epoch and {len(val_samples)} validation observations", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("training requires CUDA")
    precision = resolve_precision(device, args.precision, control_group=control_group) if distributed else "bf16"
    if not distributed and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use --distributed --precision auto on GPUs without BF16 support")
    execution = {"version": 1, "world_size": get_world_size(), "precision": precision} if distributed else None
    if batch_size > 1:
        execution["batch_size"] = batch_size
    weights = Path(args.omega_weights).expanduser().resolve(strict=True)
    if distributed and is_main_process():
        print(f"[startup] Verifying frozen Omega weights at {weights}", flush=True)
    metadata = primary(lambda: run_metadata(weights))
    manifest_key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    immutable = {"weight_sha256": metadata["weights_sha256"], "omega_commit": metadata["omega_commit"],
                 "data_manifest_sha256": manifest_key}
    state_path = args.checkpoint or args.resume or args.init_from
    state = torch.load(state_path, map_location="cpu", weights_only=False) if state_path else None
    if online and not args.eval_only and (args.affine_sampling or data_cfg.get("affine_augmentation") == "rpc_refit"):
        from geometry.full_frame_affine import configure_sampling
        configure_sampling(cfg, train_samples, args.affine_sampling, state if args.resume else None)
    stage3_finetune = bool(args.init_from and stage3(cfg) and state["phase"] == phase_name(cfg))
    if state is not None:
        reference = state["immutable"]
        base_matches = all(reference[key] == immutable[key] for key in ("weight_sha256", "omega_commit"))
        source_phase = "enu_match_affine_cross_view_v2" if stage3(cfg) else "enu_match_v1"
        expected_phase = source_phase if args.init_from and not stage3_finetune else phase_name(cfg)
        if state["phase"] != expected_phase or not base_matches or state["config"]["model"] != cfg["model"]:
            raise ValueError("checkpoint does not match the phase, model configuration, or frozen Omega")
        if stage3(cfg) and args.init_from:
            source = state["config"]["geometry"]
            if not stage3_finetune and source.get("paired_affine", True):
                raise ValueError("stage three expects the single-observation stage-two checkpoint")
            for key in ("ray_candidates", "ray_residual_gain", "ray_camera_gain", "affine_limit_px",
                        "lora_scope", "lora_targets"):
                if source.get(key) != cfg["geometry"].get(key):
                    raise ValueError(f"source geometry configuration differs in {key}")
        if stage3_finetune:
            source_data, source_geometry = state["config"]["data"], state["config"]["geometry"]
            if (any(source_geometry.get(key) != cfg["geometry"].get(key) for key in
                    ("dense_grid", "dense_xy_limit_m", "height_parameterization"))
                    or source_data["fit"]["up_range_m"] != cfg["data"]["fit"]["up_range_m"]
                    or source_data["ray_up_m"] != cfg["data"]["ray_up_m"]):
                raise ValueError("stage-three fine-tuning requires the original dense and ray height parameterization")
            if (cfg["geometry"].get("height_parameterization", "absolute") == "absolute"
                    and source_geometry.get("enu_similarity") != cfg["geometry"].get("enu_similarity")):
                raise ValueError("stage-three absolute height range depends on the original ENU similarity config")
        if args.resume and not args.eval_only:
            if reference != immutable or state["config"] != cfg:
                raise ValueError("training resume requires the original configuration and sample manifest")
            saved_execution = state.get("distributed", {}).get("execution")
            if saved_execution != execution:
                raise ValueError("resume requires the original trainer, world size, precision and batch size; "
                                 "use --init-from to start a new run")
    if distributed and is_main_process():
        print(f"[startup] Loading model with {precision} autocast", flush=True)
    if enu and stage3(cfg):
        from model.enu_stage3_reconstruction import ENUStage3Reconstructor

        model = ENUStage3Reconstructor(weights, cfg["model"], cfg["geometry"], cfg["data"]["fit"]["up_range_m"],
                                       ray_up_m=cfg["data"]["ray_up_m"])
    elif enu and affine_only_stage(cfg) and cfg["geometry"].get("cross_view_rays"):
        from model.enu_cross_view_calibrator import ENUCrossViewCalibrator

        model = ENUCrossViewCalibrator(weights, cfg["model"], cfg["geometry"])
    elif enu and affine_only_stage(cfg):
        from model.enu_calibrator import ENUCameraCalibrator

        model = ENUCameraCalibrator(weights, cfg["model"], cfg["geometry"])
    elif enu and cfg["training_stage"] == "geometry":
        from model.enu_reconstruction import ENUReconstructor

        model = ENUReconstructor(weights, cfg["model"], cfg["geometry"])
    elif enu:
        from model.enu_matcher import ENUMatcher

        model = ENUMatcher(weights, cfg["model"])
    else:
        model = Phase1Matcher(weights, cfg["model"])
    model = model.to(device)
    if state is not None:
        if stage3_finetune:
            model.load_trainable_state(state["model"])
            record({"event": "initialize_stage3_finetune", "path": str(args.init_from),
                    "source_update": state["progress"]["step"]})
        elif args.init_from:
            if stage3(cfg):
                model.load_stage2_state(state["model"])
            else:
                model.load_trainable_state(state["model"], initialize_geometry=True)
            record({"event": "initialize_geometry", "path": str(args.init_from),
                    "source_update": state["progress"]["step"]})
        else:
            model.load_trainable_state(state["model"])
    elif args.fresh:
        record({"event": "initialize_fresh", "source": "omega_pretrained"})
    if is_main_process():
        output_prefix = "evaluation_" if args.eval_only or args.sanity_only else ""
        atomic_json(work / f"{output_prefix}data_manifest.json", manifest)
        atomic_json(work / f"{output_prefix}config.json", cfg)
        atomic_json(work / f"{output_prefix}environment.json",
                    {**metadata, **immutable, "device": torch.cuda.get_device_name(device), "distributed": execution,
                     "h5_data": str(args.h5_data.resolve()) if args.h5_data else None})

    def equivalence_probe():
        if val_samples:
            probe_sample = val_samples[0]
        elif distributed:
            probe_sample = train_samples.training_sample(0, 0, 0)
        else:
            probe_sample = train_samples.for_epoch(0)[0]
        sample, _ = to_device(probe_sample, device)
        with amp_context(device, precision):
            errors = model.check_official_equivalence(sample["images"])
        record({"event": "omega_equivalence", "max_abs_error": errors,
                "state_tensors": len(model.omega.state_dict())})

    if (cfg["train"]["verify_omega_equivalence"] and state is None) or args.sanity_only:
        primary(equivalence_probe)
    if args.sanity_only or args.eval_only:
        if val_samples:
            primary(lambda: validate(model, val_samples, cfg, device, work,
                                            state["progress"]["step"] if state else 0, "evaluation",
                                            precision=precision))
        return

    options = cfg["train"]
    epochs = options.get("max_epochs")
    planned_updates = (epochs*math.ceil(len(train_samples)/(get_world_size()*options["accumulate_steps"]))
                       if epochs is not None else options["max_updates"])
    stop = planned_updates if args.max_updates is None else min(planned_updates, args.max_updates) if epochs else args.max_updates
    if stop < 1:
        raise ValueError("max updates must be positive")
    schedule = dict(options)
    if epochs is not None:
        schedule["schedule_updates"] = planned_updates
        schedule["warmup_updates"] = min(schedule["warmup_updates"], planned_updates)
    if options.get("reconstruction_only"):
        model.freeze_calibration()
    optimizer = stage_optimizer(model, options)
    scheduler = stage_scheduler(optimizer, schedule)
    scaler = grad_scaler(precision) if distributed else None
    progress = {"step": 0, "cursor": 0, "best_score": None}
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        progress = state["progress"]
        if distributed:
            scaler.load_state_dict(state["distributed"]["scaler"])
            restore_rng_state(state["distributed"]["rng_by_rank"][runtime["rank"]], device)
            primary(lambda: truncate_event_log(work / "events.jsonl", progress["cursor"], progress["step"],
                                                      byte_offset=state["distributed"].get("event_log_offset")))
        else:
            restore_rng_state(state["rng"])
        record({"event": "resume", **progress, "path": str(args.resume)})
    tb_config = cfg.get("tensorboard", {})
    monitor_context = nullcontext()
    if tb_config.get("enabled") and is_main_process():
        from engine.phase1_tensorboard import Phase1TensorBoard

        monitor_context = Phase1TensorBoard(work, tb_config, progress["cursor"])
        record({"event": "tensorboard", "log_dir": str(monitor_context.path)})
    with monitor_context as monitor:
        if distributed:
            if batch_size > 1 and is_main_process():
                print(f"[startup] Up to {batch_size} equal-view scenes per forward per GPU, "
                      f"{options['accumulate_steps']} scenes per update per GPU", flush=True)

            def validation():
                validate(model, val_samples, cfg, device, work, progress["step"], "validation",
                         monitor=monitor, cursor=progress["cursor"], precision=precision)

            def checkpoint(states):
                log_path = work / "events.jsonl"
                offset = 0
                if log_path.is_file():
                    with log_path.open("rb") as stream:
                        os.fsync(stream.fileno())
                        offset = os.fstat(stream.fileno()).st_size
                save_state(work / "last.pt", model, optimizer, scheduler, cfg, immutable, progress,
                           distributed_state={"execution": execution, "rng_by_rank": states,
                                              "scaler": scaler.state_dict(), "event_log_offset": offset})

            train_distributed(model, train_samples, optimizer, scheduler, cfg, device, progress, stop,
                              objective=run_objective, to_device=to_device, errors=_distributed_scene_errors,
                              checkpoint=checkpoint, record=record, precision=precision, scaler=scaler,
                              workers=args.workers, monitor=monitor, validation=validation if val_samples else None,
                              control_group=control_group, batch_size=batch_size,
                              loader_options={"backend": "process" if args.h5_data else "thread",
                                              "prefetch": max(2 * args.workers, batch_size)}
                              if args.workers and (args.h5_data or batch_size > 1) else None)
        else:
            if val_samples and not args.resume:
                validate(model, val_samples, cfg, device, work, 0, "validation", monitor=monitor)
            train(model, train_samples, val_samples, optimizer, scheduler, cfg, immutable, progress, work, device, stop,
                  monitor=monitor)


@elastic_record
def main():
    faulthandler.enable()
    try:
        with ExitStack() as cleanup:
            _main(parse_args(), cleanup)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
