"""Summarize stage-four training telemetry as a short, shareable JSONL report."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import statistics
import time


UPDATE_EVENTS = {"update", "skipped"}
SESSION_EVENTS = {"initialize_stage4", "resume"}
TIMING_KEYS = (
    "wall_seconds", "seconds", "max_input_wait_seconds", "input_wait_seconds", "report_sync_seconds",
    "previous_checkpoint_seconds", "previous_tensorboard_seconds", "previous_jsonl_seconds",
    "previous_console_seconds", "max_peak_allocated_mib", "max_peak_reserved_mib",
    "peak_allocated_mib", "peak_reserved_mib",
)


def emit(kind, **fields):
    print(json.dumps({"diagnostic": kind, **fields}, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def pick(record, fields):
    return {name: record[name] for name in fields if record.get(name) is not None}


def read_config(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return record if isinstance(record, dict) else {}


def read_events(path, limit):
    recent = deque(maxlen=limit)
    profiled = deque(maxlen=24)
    pending_batches = []
    session = None
    last_event = None
    session_updates = 0
    malformed = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(event, dict):
                malformed += 1
                continue
            kind = event.get("event")
            last_event = pick(event, ("event", "cursor", "step", "epoch"))
            if kind in SESSION_EVENTS:
                session = pick(event, ("event", "cursor", "step", "source_update"))
                session_updates = 0
                recent.clear()
                profiled.clear()
                pending_batches = []
            elif kind == "batch":
                pending_batches.append(event)
            elif kind in UPDATE_EVENTS:
                session_updates += 1
                item = (session_updates, event, pending_batches)
                recent.append(item)
                if event.get("compute_profile_max_seconds"):
                    profiled.append(item)
                pending_batches = []
    return recent, profiled, session, last_event, session_updates, malformed


def summarize(records):
    result = {}
    for key in sorted({key for row in records for key in row}):
        values = sorted(row[key] for row in records if number(row.get(key)))
        if values:
            rank90 = math.ceil(.9 * len(values)) - 1
            result[key] = {
                "n": len(values), "mean": round(statistics.mean(values), 4),
                "median": round(statistics.median(values), 4),
                "p90": round(values[rank90], 4), "max": round(values[-1], 4),
            }
    return result


def duration(item):
    row = item[1]
    wall = row.get("wall_seconds")
    return wall if number(wall) else row.get("seconds") or 0.


def emit_update(kind, item):
    attempt, row, batches = item
    detail = pick(row, ("event", "step", "cursor", "epoch", "samples", *TIMING_KEYS,
                        "compute_profile_max_seconds"))
    gaussian = row.get("gaussians")
    if isinstance(gaussian, dict):
        detail.update(pick(gaussian, ("gaussians", "cross_view_gaussians", "render_side",
                                      "prediction_side", "render_valid")))
    elif number(gaussian):
        detail["gaussians"] = gaussian
    if batches:
        # At most one row per rank, selecting its most expensive input/compute interval.
        by_rank = {}
        for batch in batches:
            phases = batch.get("compute_profile_seconds", {})
            score = batch.get("input_wait_seconds", 0.) + phases.get("forward", 0.) + phases.get("backward_ddp", 0.)
            rank = batch.get("rank", 0)
            if rank not in by_rank or score > by_rank[rank][0]:
                by_rank[rank] = (score, batch)
        detail["ranks"] = [
            {**pick(batch, ("rank", "scene", "cursor", "input_wait_seconds", "encoder_batch_size", "compute_profile_seconds")),
             "views": len(batch.get("views", []))}
            for _, batch in by_rank.values()
        ]
    emit(kind, session_attempt=attempt, **detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Stage-four work directory or its events.jsonl")
    parser.add_argument("--last", type=int, default=50, help="Number of recent attempts to summarize")
    parser.add_argument("--workers", type=int, help="Worker count used to launch the training, if known")
    args = parser.parse_args()
    if args.last < 1 or (args.workers is not None and args.workers < 0):
        parser.error("--last must be positive and --workers must be nonnegative")

    log = args.run if args.run.suffix == ".jsonl" else args.run / "events.jsonl"
    if not log.is_file():
        parser.error(f"No event log at {log}")
    folder = log.parent
    config = read_config(folder / "config.json")
    environment = read_config(folder / "environment.json")
    recent, profiled, session, last_event, attempts, malformed = read_events(log, args.last)

    run = {
        **pick(environment, ("device", "torch", "cuda", "gsplat")),
        **pick(environment.get("distributed", {}), ("world_size", "precision")),
        **pick(environment.get("performance", {}), ("batch_size", "workers", "gpu_render_coverage", "activation_checkpointing", "profile_updates",
            "loader_backend", "prefetch_crops", "worker_threads", "frozen_diagnostics_every", "local_data_root", "h5_data")),
        **pick(config.get("train", {}), ("accumulate_steps", "max_epochs", "checkpoint_interval")),
        **{name: config["stage4"][name]
           for name in ("mode", "render_side", "prediction_side", "max_gaussians", "crops_per_scene", "guided_crops")
           if name in config.get("stage4", {})},
    }
    if "workers" not in run and args.workers is not None:
        run["workers"] = args.workers
    emit("run", **run, session=session, attempts_in_session=attempts,
         last_event=last_event, log_age_seconds=round(max(0., time.time() - log.stat().st_mtime), 1),
         malformed_lines=malformed)

    warm = [item for item in recent if item[0] > 2]
    examined = warm or list(recent)
    if examined:
        events = [row for _, row, _ in examined]
        wall = [row for row in events if number(row.get("wall_seconds")) and row["wall_seconds"] > 0]
        throughput = None
        if wall:
            throughput = round(sum(row.get("samples", 1) for row in wall) / sum(row["wall_seconds"] for row in wall), 4)
        emit("recent", attempts=len(events), skipped=sum(row["event"] == "skipped" for row in events),
             warmup_only=not warm, wall_crops_per_second=throughput,
             stats=summarize([pick(row, TIMING_KEYS) for row in events]))
        for item in sorted(examined, key=duration, reverse=True)[:4]:
            emit_update("slow", item)

    if profiled:
        steady = [item for item in profiled if item[0] > 2]
        selected = steady or list(profiled)
        emit("profile", attempts=len(selected), warmup_only=not steady,
             stats=summarize([item[1]["compute_profile_max_seconds"] for item in selected]))
        for item in sorted(selected, key=duration, reverse=True)[:3]:
            emit_update("profile_example", item)
    else:
        emit("profile", attempts=0, note="No phase timings in this launch. Use --profile-updates 12 on a later launch if needed.")


if __name__ == "__main__":
    main()
