"""Whole-scene inference from native-resolution multi-view satellite images."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from dataset.enu_full_frame import build_inputs, indexed_directories, plan_windows, read_views
from dataset.enu_epoch_dataset import _reference_origin
from dataset.full_frame_rpc_perturbation import prepare_test_rpcs
from dataset.phase1_dataset import UnusableCrop, cached_rpc
from engine.enu_ddp import amp_context, resolve_precision
from engine.full_frame_track_evaluation import (add_track_arguments, pooled_track_statistics,
                                               prepare_truth_tracks, validate_track_arguments)
from geometry.enu_bundle import pixel_affine
from geometry.phase1_geometry import SIZE
from geometry.enu_rpc import ENUFrame, fit_enu_rpc, RPCFitError
from scripts.evaluate_enu import checkpoint_kind, load_model
from scripts.phase1_match import atomic_json, run_metadata, stage3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    scene = p.add_mutually_exclusive_group(required=True)
    scene.add_argument("--scene-id", type=int)
    scene.add_argument("--all-scenes", action="store_true", help="Process every scene sequentially on one GPU")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--omega-weights", type=Path, default=Path("weights/vggt_omega_1b_512.pt"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-view", type=int)
    p.add_argument("--holdout", type=int, nargs="+", default=[])
    height = p.add_mutually_exclusive_group(required=True)
    height.add_argument("--height-mode", choices=["reference-p20"])
    height.add_argument("--height-m", type=float)
    height.add_argument("--height-dsm", type=Path)
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--overlap", type=float, default=.25)
    p.add_argument("--source-views", type=int, choices=[3, 4, 5], default=4)
    p.add_argument("--groups-per-window", type=int, default=2)
    p.add_argument("--max-supplements", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--correction", choices=["auto", "verified", "identity", "estimate", "translation", "center", "grid", "hybrid"],
                   default="auto", help="auto uses neural hybrid fitting for evaluation, and optical verification for deployment")
    p.add_argument("--render-tile", type=int, default=512)
    p.add_argument("--low-side", type=int, default=8192, help="Pixel side length of each native 45-degree render")
    p.add_argument("--render-satellites", action="store_true", help="Also render original satellite views and compute image metrics")
    p.add_argument("--dsm-resolution", type=float, default=.5)
    p.add_argument("--resume", action="store_true", help="Reuse complete neural predictions in this output")
    p.add_argument("--evaluate", action="store_true", help="Evaluate geometry with fixed truth tracks and truth heights")
    p.add_argument("--rpc-perturb-px", type=float, nargs="+", metavar="PX",
                   help="One fixed or two min/max full-image corner displacements; 0 is a clean control")
    p.add_argument("--rpc-perturb-mode", choices=("mixed", "translation", "affine"), default="mixed")
    p.add_argument("--rpc-perturb-seed", type=int, default=20261219)
    p.add_argument("--keep-reference-clean", action="store_true", help="Hold the selected reference RPC at its truth value")
    add_track_arguments(p)
    p.add_argument("--export-ply", action="store_true", help="Also export a standard 3DGS PLY")
    p.add_argument("--encode-only", action="store_true")
    a = p.parse_args()
    if (min(a.groups_per_window, a.batch_size, a.render_tile, a.low_side) < 1 or a.max_supplements < 0
            or not 0 <= a.overlap < 1 or not 0 < a.dsm_resolution < 100
            or (a.height_m is not None and not math.isfinite(a.height_m))):
        p.error("invalid height, size, overlap or window count")
    validate_track_arguments(p, a)
    if a.rpc_perturb_px is None:
        a.rpc_perturb_px = [3., 10.] if a.evaluate and a.track_truth_root is None else [0., 0.]
    if len(a.rpc_perturb_px) == 1:
        a.rpc_perturb_px *= 2
    if (len(a.rpc_perturb_px) != 2 or not all(math.isfinite(x) for x in a.rpc_perturb_px)
            or not 0 <= a.rpc_perturb_px[0] <= a.rpc_perturb_px[1] or a.rpc_perturb_seed < 0):
        p.error("--rpc-perturb-px needs one nonnegative magnitude or a nonnegative ordered range")
    if a.rpc_perturb_px[1] > 0 and a.track_truth_root is not None:
        p.error("integrated RPC perturbation expects clean --input RPCs; use --rpc-perturb-px 0 for an external truth root")
    a.correction_requested = a.correction
    if a.correction == "auto" and a.evaluate:
        a.correction = "hybrid"
    elif a.correction == "verified":
        a.correction = "auto"
    return a


def signature(args, views, groups, precision):
    sources = [args.checkpoint, args.omega_weights]
    for view in views.values():
        sources.append(Path(view.image_path))
        if args.height_mode and view.view_id not in args.holdout and min(view.full_hw) >= SIZE:
            sources.append(Path(view.height_path))
    if args.height_dsm:
        sources.append(args.height_dsm)
    paths = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in sources]
    rpcs = [Path(v.rpc_path).read_text() for v in views.values()]
    return hashlib.sha256(json.dumps([1, paths, rpcs, groups, precision]).encode()).hexdigest()


def encode(model, kind, groups, views, data, device, precision, batch_size, cache_dir):
    geometry = model.geometry if kind == "gaussians" else model
    previous, shared = None, {}
    for start in range(0, len(groups), batch_size):
        batches = {}
        for index in range(start, min(start+batch_size, len(groups))):
            group = groups[index]
            file = cache_dir/f"{index:06}.pt"
            if file.exists():
                continue
            if previous != group["origin"]:
                shared.clear()
                previous = group["origin"]
            try:
                x, cameras, reports = build_inputs(views, group, data, shared)
            except (UnusableCrop, RPCFitError) as exc:
                group["failure"] = str(exc)
                continue
            batches.setdefault(len(cameras), []).append((file, x, cameras, reports))
        for items in batches.values():
            x = {k: torch.stack([item[1][k] for item in items]).to(device) for k in items[0][1]}
            with amp_context(device, precision):
                if kind == "gaussians":
                    prepared = model.encode_surfaces(x)
                else:
                    enc = geometry.encode(x)
                    dec = geometry.decode_surface(enc[2], enc[1], ray_inputs=x)
                    prepared = [(tuple(t[j:j+1] for t in enc), tuple(t.unflatten(0, x["images"].shape[:2])[j]
                                  for t in dec)) for j in range(len(items))]
                for (file, raw, cameras, reports), (encoded, decoded) in zip(items, prepared, strict=True):
                    correction = pixel_affine(geometry.predict_affines(encoded[3][0]))
                    if not all(t.isfinite().all() for t in (correction, *decoded)):
                        raise ValueError("nonfinite neural predictions")
                    saved = dict(cameras=cameras, fits=reports, masks=raw["image_masks"],
                                 up=decoded[0].cpu(), offset=decoded[1].cpu(), correction=correction.cpu())
                    if kind == "gaussians":
                        saved["rgb"] = raw["images"]
                        if model.multiview_decoder is not None:
                            saved["multiview_tokens"] = encoded[2][0].cpu()
                        if model.needs_surface_features:
                            saved["features"] = decoded[2].cpu()
                        if model.local_decoder is not None:
                            saved["local_rgb_features"] = encoded[4][0].cpu()
                    torch.save(saved, file.with_suffix(".tmp"))
                    file.with_suffix(".tmp").replace(file)
        if batches:
            print(f"[encode] {min(start+batch_size, len(groups))}/{len(groups)}", flush=True)
    observations = {i: [] for i in views}
    for index, group in enumerate(groups):
        if "failure" in group:
            continue
        file = cache_dir/f"{index:06}.pt"
        item = torch.load(file, map_location="cpu", weights_only=False)
        group.update(fits=item["fits"], correction=item["correction"].tolist(), cache=file.name)
        for i, win, c in zip(group["ids"], group["windows"], item["correction"]):
            observations[i].append((win, c.numpy()))
    return observations


def infer_scene(args, model, cfg, kind, device, precision, checkpoint_step, *, scene_dir=None):
    start = time.monotonic()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    run_path = out/"run.json"
    if any(out.iterdir()) and not (args.resume and (run_path.exists() or (out/"rpc_perturbation.json").exists()
                                      or (out/"calibration_tracks"/"truth_tracks.npz").exists())):
        raise ValueError("use an empty directory or --resume with an existing run")
    if run_path.exists():
        old_args = json.loads(run_path.read_text())["args"]
        if old_args.get("rpc_perturb_px", [0., 0.]) != args.rpc_perturb_px:
            raise ValueError("RPC perturbation amplitude changed; use a new output directory")
    torch.cuda.reset_peak_memory_stats(device)
    clean_views = read_views(args.input, args.scene_id, out, scene_dir=scene_dir)
    if not set(args.holdout) <= clean_views.keys():
        raise ValueError("unknown heldout view")
    all_views, plan_args = clean_views, args
    truth_frame = truth_tracks = perturbation = None
    if args.rpc_perturb_px[1] > 0:
        if args.evaluate:
            truth_frame, truth_tracks = prepare_truth_tracks(clean_views, out/"calibration_tracks", args)
        keep_clean = None
        if args.keep_reference_clean:
            keep_clean = args.reference_view
            if keep_clean is None:
                candidates = {i: v for i, v in clean_views.items() if i not in args.holdout and min(v.full_hw) >= SIZE}
                keep_clean, _, _, _ = plan_windows(candidates, args, cfg["data"]["min_footprint_iou"])
            plan_args = argparse.Namespace(**{**vars(args), "reference_view": keep_clean})
        all_views, perturbation = prepare_test_rpcs(clean_views, out, args.scene_id, args.rpc_perturb_px,
                                                    args.rpc_perturb_seed, args.rpc_perturb_mode, clean_reference=keep_clean)
        print(f"[rpc] perturbation {args.rpc_perturb_px}px ({args.rpc_perturb_mode}), clean reference={keep_clean}", flush=True)
    views = {i: v for i, v in all_views.items() if i not in args.holdout and min(v.full_hw) >= SIZE}
    print("[plan] selecting source windows", flush=True)
    ref, groups, masks, plan = plan_windows(views, plan_args, cfg["data"]["min_footprint_iou"])
    print(f"[plan] reference={ref}, groups={len(groups)}, base={plan['base_groups']}", flush=True)
    digest = signature(args, all_views, groups, precision)
    if run_path.exists() and json.loads(run_path.read_text())["signature"] != digest:
        raise ValueError("input files, checkpoint, precision or window plan changed")
    global_h = float(np.median([g["origin"][2] for g in groups]))
    frame = ENUFrame.at(_reference_origin(views[ref], (0, 0, *views[ref].full_hw), global_h))
    rpcs, fits = {}, {}
    for i, v in all_views.items():
        rpcs[i], fits[i] = fit_enu_rpc(cached_rpc(v.rpc_path), frame, v.full_hw, cfg["data"]["fit"])
    atomic_json(run_path, {"args": json.loads(json.dumps(vars(args), default=str)), "reference": ref,
                "checkpoint_step": checkpoint_step, "kind": kind, "signature": digest,
                "scene_origin": frame.origin.tolist(), "full_rpc_fit": fits, "precision": precision, "plan": plan,
                "rpc_perturbation": "rpc_perturbation.json" if perturbation is not None else None,
                "track_enu_origin": truth_frame.origin.tolist() if truth_frame is not None else None})
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    for i, mask in masks.items():
        Image.fromarray(mask).save(out/f"coverage_{i}.png")
    observations = encode(model, kind, groups, views, cfg["data"], device, precision, args.batch_size, cache)
    (out/"windows.jsonl").write_text("".join(json.dumps(g)+"\n" for g in groups))
    if not observations[ref]:
        raise ValueError("all planned groups failed, see windows.jsonl")
    if args.encode_only:
        return {"groups": sum("failure" not in group for group in groups),
                "failed": sum("failure" in group for group in groups)}
    from engine.enu_full_frame import reconstruct
    return reconstruct(model, cfg, kind, device, precision, args, all_views, views, groups, observations,
                       frame, ref, rpcs, start, truth_views=clean_views if perturbation is not None else None,
                       truth_frame=truth_frame, truth_tracks=truth_tracks, perturbation=perturbation)


@torch.inference_mode()
def main():
    args = parse_args()
    import warnings
    from rasterio.errors import NotGeoreferencedWarning
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    torch.set_num_threads(2)

    scenes = indexed_directories(args.input, "scene")
    if not scenes or (not args.all_scenes and args.scene_id not in scenes):
        raise ValueError(f"requested scenes do not exist under {args.input}")
    if args.all_scenes:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()) and not args.resume:
            raise ValueError("use an empty dataset output directory or --resume")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    kind, weights = checkpoint_kind(state)
    cfg = state["config"]
    if not stage3(cfg):
        raise ValueError("full-frame inference needs a stage-three or stage-four checkpoint")
    if kind != "gaussians" and args.export_ply:
        raise ValueError("--export-ply requires Gaussian weights")
    device = torch.device("cuda:0")
    precision = resolve_precision(device, args.precision)
    provenance = run_metadata(args.omega_weights.resolve(strict=True))
    if (state["immutable"]["weight_sha256"] != provenance["weights_sha256"] or
            state["immutable"]["omega_commit"] != provenance["omega_commit"]):
        raise ValueError("checkpoint and Omega differ")
    checkpoint_step = state.get("progress", {}).get("step")
    if kind == "gaussians" and not args.encode_only:
        from render.enu_gaussians import prepare_gsplat_cuda

        print("[startup] Preparing gsplat CUDA extension", flush=True)
        prepare_gsplat_cuda()
        print("[startup] gsplat CUDA extension ready", flush=True)
    print(f"[model] loading {kind}, checkpoint update={checkpoint_step}, precision={precision}", flush=True)
    model = load_model(args, state, kind, weights, device)
    del state, weights
    if not args.all_scenes:
        infer_scene(args, model, cfg, kind, device, precision, checkpoint_step, scene_dir=scenes[args.scene_id])
        return

    rows = []
    failures = 0
    for scene, folder in scenes.items():
        scene_args = argparse.Namespace(**{**vars(args), "scene_id": scene, "output": args.output / f"scene_{scene}"})
        row = {"scene_id": scene, "output": scene_args.output.name}
        print(f"[dataset] {len(rows)+1}/{len(scenes)} scene={scene}", flush=True)
        try:
            row["summary"] = infer_scene(scene_args, model, cfg, kind, device, precision, checkpoint_step,
                                         scene_dir=folder)
            row["status"] = "encoded" if args.encode_only else "complete"
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            failures += 1
            print(f"[dataset] scene {scene} failed: {row['error']}", flush=True)
        rows.append(row)
        atomic_json(args.output / "dataset_summary.json", {"checkpoint_step": checkpoint_step, "kind": kind,
                    "precision": precision, "total": len(scenes), "processed": len(rows),
                    "failed": failures, "scenes": rows})
    if args.evaluate and not args.encode_only:
        completed = [row for row in rows if row["status"] == "complete"]
        pooled = pooled_track_statistics(args.output / row["output"] / "calibration_tracks" for row in completed)
        atomic_json(args.output / "dataset_track_summary.json", {"checkpoint_step": checkpoint_step,
                    "total": len(scenes), "completed_scenes": len(completed), **pooled,
                    "scenes": [{"scene_id": row["scene_id"], "status": row["status"],
                                **row.get("summary", {}).get("calibration_tracks", {})} for row in rows]})
    if failures:
        raise RuntimeError(f"{failures}/{len(scenes)} scenes failed; see {args.output / 'dataset_summary.json'}")


if __name__ == "__main__":
    main()
