"""Replay selected stage-four crops on CPU and report time spent in each preparation phase."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from dataset import enu_dataset, enu_epoch_dataset, enu_stage4_dataset, h5_data, phase1_dataset
from engine.enu_ddp import SceneSamples, _scene_loader
from geometry.rpc import RPCModelParameterTorch
from scripts.stage4_3dgs import _reuse_stage4_data


PHASES = (
    (h5_data, "read_window", "read_h5_window"),
    (h5_data, "read_rpc_text", "read_h5_rpc"),
    (enu_epoch_dataset, "_prepare_epoch_scene", "scene_footprint"),
    (enu_epoch_dataset.EpochENUSampler, "_sample_crop", "crop_search_other"),
    (enu_epoch_dataset.EpochENUSampler, "_guided_crop", "guided_search"),
    (enu_epoch_dataset, "_footprint", "footprint_projection"),
    (enu_epoch_dataset, "_sample_overlapping_windows", "overlap_check"),
    (phase1_dataset, "read_rpc_file", "read_rpc"),
    (RPCModelParameterTorch, "Calculate_Inverse_RPC", "legacy_inverse_rpc"),
    (enu_epoch_dataset, "read_height_tif", "read_reference_dsm"),
    (phase1_dataset, "read_image_tif", "read_rgb"),
    (enu_stage4_dataset, "read_image_tif", "read_heldout_rgb"),
    (phase1_dataset, "read_height_tif", "read_dsm"),
    (enu_epoch_dataset, "fit_enu_rpc", "fit_clean_rpc"),
    (enu_dataset, "fit_enu_rpc", "fit_perturbed_rpc"),
    (enu_dataset, "_crop_supervision", "match_labels"),
    (enu_dataset, "_dense_truth", "dense_truth"),
    (enu_dataset, "enu_ray_grid", "ray_grids"),
    (enu_stage4_dataset, "_coverage", "cpu_render_coverage"),
)


class PhaseTimes:
    """Record exclusive wall time so nested work is counted once."""

    def __init__(self):
        self.seconds = Counter()
        self.calls = Counter()
        self.child_times = []

    def measure(self, function, name):
        @wraps(function)
        def call(*args, **kwargs):
            self.child_times.append(0.)
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = perf_counter() - start
                self.seconds[name] += elapsed - self.child_times.pop()
                self.calls[name] += 1
                if self.child_times:
                    self.child_times[-1] += elapsed

        return call

    def reset(self):
        self.seconds.clear()
        self.calls.clear()


class TimedSamples:
    def __init__(self, samples):
        self.samples = samples

    def __getitem__(self, position):
        start = perf_counter()
        sample = self.samples[position]
        meta = sample["metadata"]
        row = {"cursor": position + 1, "scene": meta["scene"], "views": meta["view_ids"],
               "crop_search": meta.get("crop_search", "legacy"), "prepare_seconds": round(perf_counter() - start, 4)}
        if "crop_failure" in sample:
            row["crop_failure"] = sample["crop_failure"]
        return row, sample


def profile_loader(samples, cursors, workers, repeats, loader):
    """Reuse the same workers across replays, as during multiple training epochs."""
    positions = [cursor - 1 for cursor in cursors]
    start = perf_counter()
    with _scene_loader(TimedSamples(samples), positions * repeats, workers, **loader) as data:
        for replay in range(1, repeats + 1):
            rows = []
            for _ in positions:
                requested = perf_counter()
                row, sample = next(data)
                row["consumer_wait_seconds"] = round(perf_counter() - requested, 4)
                rows.append(row)
                del sample
            end = perf_counter()
            elapsed = end - start
            failures = sum("crop_failure" in row for row in rows)
            print(json.dumps({"replay": replay, "workers": workers, "backend": loader["backend"],
                              "prefetch_crops": loader["prefetch"] or workers,
                              "samples": len(rows), "failures": failures, "wall_seconds": round(elapsed, 4),
                              "valid_crops_per_second": round((len(rows) - failures) / elapsed, 4),
                              "crops": rows}, separators=(",", ":")), flush=True)
            start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="An existing stage-four all-scenes work directory")
    parser.add_argument("--cursor", type=int, nargs="+", required=True, help="One-based cursor values from batch logs")
    parser.add_argument("--repeats", type=int, default=2, help="Replays using the same sampler in this process")
    parser.add_argument("--guided-crops", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the run's training crop strategy for this replay")
    parser.add_argument("--gpu-render-coverage", action=argparse.BooleanOptionalAction, default=None,
                        help="Skip CPU coverage generation to replay a run using deferred GPU coverage")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads used during a replay")
    parser.add_argument("--workers", type=int, help="Benchmark the training prefetcher with N workers (0 is serial)")
    parser.add_argument("--loader-backend", choices=("thread", "process"), default="thread")
    parser.add_argument("--prefetch-crops", type=int)
    parser.add_argument("--worker-threads", type=int, default=1)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--local-data-root", type=Path)
    source.add_argument("--h5-data", type=Path, help="Replay the same crop sequence using an H5 archive")
    parser.add_argument("--data-index-cache", type=Path, default=Path("work_dirs/enu_data_index"))
    args = parser.parse_args()
    if min(*args.cursor, args.repeats, args.threads) < 1:
        parser.error("cursor, repeats and threads must be positive")

    if args.workers is not None and args.workers < 0:
        parser.error("workers must be nonnegative")

    if args.worker_threads < 1 or (args.prefetch_crops is not None and args.prefetch_crops < 1):
        parser.error("worker thread count and prefetch depth must be positive")
    if args.loader_backend == "process" and not args.workers:
        parser.error("--loader-backend process requires positive --workers")

    manifest_path = args.run / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    try:
        environment = json.loads((args.run / "environment.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        environment = {}  # A preflight directory has no training environment yet.
    stage4 = cfg["stage4"]
    request = SimpleNamespace(data_root=manifest["train_root"], data_index_cache=args.data_index_cache,
                              crops_per_scene=stage4["crops_per_scene"], source_views=stage4.get("source_views"),
                              dataset_fingerprint=None)
    torch.set_num_threads(args.threads)
    archive = h5_data.H5Data(args.h5_data) if args.h5_data else None
    sampler, _, manifest = _reuse_stage4_data(request, cfg, manifest_path, archive=archive, allow_index_superset=True)
    if args.local_data_root:
        from dataset.stage4_mirror import use_mirror
        use_mirror(sampler, manifest, args.local_data_root)
    guided = stage4.get("guided_crops", False) if args.guided_crops is None else args.guided_crops
    sampler.config = {**sampler.config, "guided_crops": guided}
    sampler.defer_coverage = (environment.get("performance", {}).get("gpu_render_coverage", False)
                              if args.gpu_render_coverage is None else args.gpu_render_coverage)
    samples = SceneSamples(sampler, cfg["seed"], paired=False)
    if args.workers is not None:
        depth = args.prefetch_crops
        if depth is None and args.loader_backend == "process":
            depth = 2 * args.workers
        loader = {"backend": args.loader_backend, "prefetch": depth, "cpu_threads": args.worker_threads}
        profile_loader(samples, args.cursor, args.workers, args.repeats, loader)
        return
    timing = PhaseTimes()

    with ExitStack() as stack:
        try:
            import rasterio
        except ImportError:
            pass
        else:
            stack.enter_context(patch.object(rasterio, "open", timing.measure(rasterio.open, "raster_open")))
        for module, name, label in PHASES:
            stack.enter_context(patch.object(module, name, timing.measure(getattr(module, name), label)))
        for turn in range(1, args.repeats + 1):
            for cursor in args.cursor:
                timing.reset()
                start = perf_counter()
                sample = samples[cursor - 1]
                elapsed = perf_counter() - start
                metadata = sample["metadata"]
                row = {
                    "cursor": cursor, "replay": turn, "scene": metadata["scene"],
                    "views": metadata["view_ids"], "crop_search": metadata.get("crop_search", "legacy"),
                    "footprint_iou": metadata.get("footprint_iou"), "iou_lower_bound": metadata.get("crop_iou_lower_bound"), "total_seconds": round(elapsed, 4),
                    "phase_seconds": {key: round(value, 4) for key, value in timing.seconds.most_common()},
                    "calls": dict(timing.calls), "other_seconds": round(elapsed - sum(timing.seconds.values()), 4),
                }
                if "crop_failure" in sample:
                    row["crop_failure"] = sample["crop_failure"]
                print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
