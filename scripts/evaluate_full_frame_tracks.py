"""Re-evaluate saved full-frame camera corrections with DSM/RPC control tracks on CPU."""

import argparse
import json
from pathlib import Path
import warnings

import torch
from rasterio.errors import NotGeoreferencedWarning

from dataset.enu_full_frame import indexed_directories, read_views
from dataset.full_frame_rpc_perturbation import load_test_rpcs
from engine.full_frame_track_evaluation import (add_track_arguments, evaluate_calibration_tracks,
                                               load_truth_tracks, pooled_track_statistics, prepare_truth_tracks,
                                               validate_track_arguments)
from geometry.enu_rpc import ENUFrame
from scripts.phase1_match import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Prepared input dataset used for inference")
    parser.add_argument("--inference-dir", type=Path, required=True, help="Existing scene or batch full-frame output")
    scene = parser.add_mutually_exclusive_group(required=True)
    scene.add_argument("--scene-id", type=int)
    scene.add_argument("--all-scenes", action="store_true")
    parser.add_argument("--output", type=Path, help="Default is calibration_tracks inside each scene output")
    add_track_arguments(parser)
    args = parser.parse_args()
    validate_track_arguments(parser, args)
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    torch.set_num_threads(2)
    scenes = indexed_directories(args.input, "scene")
    if not scenes or (not args.all_scenes and args.scene_id not in scenes):
        raise ValueError(f"requested scenes do not exist under {args.input}")
    ids = list(scenes) if args.all_scenes else [args.scene_id]
    results = []
    for scene_id in ids:
        args.scene_id = scene_id
        source = args.inference_dir
        if args.all_scenes or not (source / "run.json").is_file():
            source = source / f"scene_{scene_id}"
        out = (args.output / f"scene_{scene_id}" if args.all_scenes else args.output) if args.output else source / "calibration_tracks"
        try:
            run = json.loads((source / "run.json").read_text())
            if int(run["args"]["scene_id"]) != scene_id:
                raise ValueError("saved inference results belong to another scene")
            saved = json.loads((source / "calibration.json").read_text())
            out.mkdir(parents=True, exist_ok=True)
            views = read_views(args.input, scene_id, out, scene_dir=scenes[scene_id])
            if not set(map(int, saved)) <= views.keys():
                raise ValueError("saved calibration references unknown input views")
            matrices = {int(i): row["applied"] for i, row in saved.items()}
            scene_args = argparse.Namespace(**vars(args))
            truth_views = truth_tracks = None
            frame = ENUFrame.at(run["scene_origin"])
            if run.get("rpc_perturbation"):
                if args.track_truth_root is not None:
                    raise ValueError("integrated perturbation runs use the original clean --input as truth")
                truth_views = views
                views = load_test_rpcs(truth_views, source)
                track_file = source / "calibration_tracks" / "truth_tracks.npz"
                if track_file.is_file():
                    frame, truth_tracks, options = load_truth_tracks(track_file)
                    for key, value in options.items():
                        setattr(scene_args, key, value)
                    print(f"[tracks] reusing {len(truth_tracks.truth)} saved truth tracks", flush=True)
                else:
                    for key in ("track_count", "track_min_views", "track_height_tolerance", "track_surface_relief"):
                        if key in run["args"]:
                            setattr(scene_args, key, run["args"][key])
                    frame, truth_tracks = prepare_truth_tracks(truth_views, out, scene_args)
            result = evaluate_calibration_tracks(views, frame, matrices, out, scene_args,
                                                 truth_views=truth_views, tracks=truth_tracks)
            results.append({"scene_id": scene_id, "output": str(out), **result})
        except Exception as exc:
            if not args.all_scenes:
                raise
            results.append({"scene_id": scene_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[tracks] scene {scene_id} failed: {exc}", flush=True)
        if args.all_scenes:
            root = args.output or args.inference_dir
            root.mkdir(parents=True, exist_ok=True)
            atomic_json(root / "dataset_track_summary.json", {"total": len(ids), "processed": len(results), "scenes": results})
    failed = any(row["status"] == "failed" for row in results)
    if args.all_scenes:
        root = args.output or args.inference_dir
        pooled = pooled_track_statistics(row["output"] for row in results if row["status"] != "failed")
        atomic_json(root / "dataset_track_summary.json", {"total": len(ids), "processed": len(results),
                                                          **pooled, "scenes": results})
    if failed:
        raise RuntimeError("one or more scene evaluations failed; see dataset_track_summary.json")


if __name__ == "__main__":
    main()
