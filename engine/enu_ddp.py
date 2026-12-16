"""Scene-level DDP updates and recovery for the online ENU training stages."""

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import signal
import tempfile
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from engine.checkpoint import capture_rng_state
from engine.distributed import get_rank, get_world_size, is_main_process
from engine.phase1_logging import format_batch_line


def check_single_node(world_size):
    """Validate one CUDA device per worker before starting the NCCL group."""
    if world_size <= 1:
        return
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    if local_size != world_size:
        raise ValueError("Sat2World supports single-node DDP. Launch with torchrun --standalone.")
    visible = torch.cuda.device_count()
    if world_size > visible:
        raise ValueError(f"Requested {world_size} workers but only {visible} CUDA devices are visible. "
                         "Check CUDA_VISIBLE_DEVICES and --nproc-per-node.")


def cpu_control_group(*, timeout=None):
    """Keep pickled sampler data, metrics and RNG state off CUDA when Gloo is present."""
    if get_world_size() > 1 and dist.get_backend() == "nccl" and dist.is_gloo_available():
        return dist.new_group(backend="gloo", timeout=timeout)
    return None


def primary_result(function, *, group=None):
    """Run local CPU or filesystem work once and broadcast its result or its error."""
    if get_world_size() == 1:
        return function()
    message = [None]
    if is_main_process():
        try:
            message[0] = (True, function())
        except Exception as error:
            message[0] = (False, f"{type(error).__name__}: {error}")
    dist.broadcast_object_list(message, src=0, group=group)
    success, value = message[0]
    if not success:
        raise RuntimeError(f"rank 0: {value}")
    return value


def resolve_precision(device, requested, *, control_group=None):
    if device.type != "cuda":
        if requested not in ("auto", "fp32"):
            raise ValueError("mixed precision ENU training requires CUDA")
        return "fp32"
    if requested in ("fp16", "fp32"):
        return requested
    native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    if get_world_size() > 1:
        flag_device = "cpu" if control_group is not None else device
        ranks = torch.tensor(int(native_bf16), device=flag_device)
        dist.all_reduce(ranks, op=dist.ReduceOp.MIN, group=control_group)
        native_bf16 = bool(ranks)
    if requested == "bf16" and not native_bf16:
        raise ValueError("BF16 requires native support on every rank. Use --precision auto or fp16.")
    if requested == "auto":
        return "bf16" if native_bf16 else "fp16"
    return requested


def amp_context(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def grad_scaler(precision):
    return torch.amp.GradScaler("cuda", enabled=precision == "fp16", init_scale=1024.)


class SceneCursors:
    """Identical microstep schedules on all ranks, with zero-weight tail padding."""

    def __init__(self, start, crops, epochs, world, rank):
        self.start, self.crops, self.limit, self.world, self.rank = start, crops, crops * epochs, world, rank
        if not 0 <= start <= self.limit or (start % crops) % world:
            raise ValueError("checkpoint cursor must be at a global microstep boundary")

    def __iter__(self):
        for base in self.microsteps():
            epoch_end = (base // self.crops + 1) * self.crops
            yield min(base + self.rank, epoch_end - 1)

    def microsteps(self):
        base = self.start
        while base < self.limit:
            yield base
            epoch_end = (base // self.crops + 1) * self.crops
            base = min(base + self.world, epoch_end)


class SceneSamples:
    """Deterministic crop and augmentation keyed by epoch and real global cursor."""

    def __init__(self, sampler, seed, paired):
        self.sampler, self.seed, self.paired = sampler, seed, paired

    @lru_cache(maxsize=2)
    def _order(self, epoch):
        generator = torch.Generator().manual_seed(self.seed + epoch)
        return torch.randperm(len(self.sampler), generator=generator).tolist()

    def __getitem__(self, cursor):
        epoch, index = divmod(cursor, len(self.sampler))
        return self.sampler.training_sample(epoch, self._order(epoch)[index], cursor, paired=self.paired)


def _init_crop_worker(samples, cpu_threads):
    global _worker_samples
    _worker_samples = samples
    torch.set_num_threads(cpu_threads)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _prepare_crop(cursor):
    # Pass preprocessed CPU tensors through the pipe. A large queue of Torch shared
    # tensor storages can exhaust the small /dev/shm provided by cluster containers.
    stream = io.BytesIO()
    pickler = pickle.Pickler(stream, protocol=5)
    pickler.dispatch_table = {torch.Tensor: lambda tensor: (torch.from_numpy, (tensor.detach().numpy(),))}
    pickler.dump(_worker_samples[cursor])
    return stream.getvalue()


@contextmanager
def _scene_loader(samples, positions, workers, *, prefetch=None, backend="thread", cpu_threads=1):
    """Prepare a bounded queue of CPU scenes in the original cursor order."""
    if not workers:
        yield (samples[cursor] for cursor in positions)
        return
    processes = backend == "process"
    if processes:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_crop_worker, initargs=(samples, cpu_threads))
        prepare = _prepare_crop
    else:
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="enu-crop")
        prepare = samples.__getitem__
    cursors = iter(positions)
    prepared = deque()

    def submit():
        cursor = next(cursors, None)
        if cursor is not None:
            prepared.append(pool.submit(prepare, cursor))

    def consume():
        while prepared:
            sample = prepared.popleft().result()
            submit()
            yield pickle.loads(sample) if processes else sample

    try:
        for _ in range(prefetch if prefetch is not None else workers):
            submit()
        yield consume()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class ObjectiveForward(torch.nn.Module):
    """DDP sees the loss graph, including encode/reconstruct calls inside the objective."""

    def __init__(self, model, objective, cfg):
        super().__init__()
        self.model, self.objective, self.cfg = model, objective, cfg

    def forward(self, inputs=None, labels=None, sample=None, generator=None, export=False, update=0, *, scenes=None):
        if scenes is not None:
            return self._forward_scenes(scenes, update)
        return self._forward_scene(inputs, labels, sample, generator, export, update)

    def _forward_scene(self, inputs, labels, sample, generator, export, update, *, prepared=None):
        self.profile = sample.get("compute_profile_seconds")
        device = next(self.model.parameters()).device if self.profile is not None else None
        batch = {} if prepared is None else {"prepared": prepared}
        with profile_phase(self.profile, "objective_forward", device):
            loss, components, supports, stats, examples, extra = self.objective(
                self.model, inputs, labels, sample, self.cfg, generator=generator, export=export, update=update, **batch,
            )
        self.report = ({key: value.detach() for key, value in components.items()}, supports, stats, examples, extra)
        return loss

    def _forward_scenes(self, scenes, update):
        groups = {}
        encoder_sizes = [0] * len(scenes)
        for index, (inputs, _, _, _, _, active) in enumerate(scenes):
            if active and inputs:
                groups.setdefault(inputs["images"].shape[1], []).append(index)
                encoder_sizes[index] = 1
        prepared = {}
        for indices in groups.values():
            if len(indices) < 2:
                continue
            first, _, sample, *_ = scenes[indices[0]]
            with profile_phase(sample.get("compute_profile_seconds"), "batched_encoder", first["images"].device):
                merged = {key: torch.cat([scenes[i][0][key] for i in indices]) if torch.is_tensor(value) else value
                          for key, value in first.items()}
                prepared.update(zip(indices, self.model.encode_surfaces(merged), strict=True))
            for i in indices:
                encoder_sizes[i] = len(indices)
        losses, reports = [], []
        preview_done = False
        for i, (inputs, labels, sample, generator, export, active) in enumerate(scenes):
            losses.append(self._forward_scene(inputs, labels, sample, generator, export and not preview_done,
                                              update, prepared=prepared.pop(i, None)))
            reports.append((self.report, self.profile, encoder_sizes[i]))
            preview_done |= active and self.report[-1].get("render_preview") is not None
        self.batch_reports = reports
        return torch.stack(losses)


def _wrap(forward, device):
    if get_world_size() == 1:
        return forward
    options = {"device_ids": [device.index], "output_device": device.index} if device.type == "cuda" else {}
    return DistributedDataParallel(forward, find_unused_parameters=True, broadcast_buffers=False,
                                   gradient_as_bucket_view=True, **options)


def _gather_primary(value, group):
    world = get_world_size()
    if world == 1:
        return [value]
    output = [None] * world if is_main_process() else None
    dist.gather_object(value, output, dst=0, group=group)
    return output


@contextmanager
def _stop_signals():
    requested = [False]

    def request(signum, frame):
        requested[0] = True

    previous = {sig: signal.signal(sig, request) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        yield requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def truncate_event_log(path, cursor, update, *, byte_offset=None):
    """Atomically remove records written after the last committed checkpoint."""
    path = Path(path)
    if not path.exists():
        return
    if type(byte_offset) is int and 0 <= byte_offset <= path.stat().st_size:
        with path.open("r+b") as stream:
            stream.truncate(byte_offset)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as out:
        temp = Path(out.name)
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("cursor", 0) <= cursor and event.get("step", 0) <= update:
                        out.write(line if line.endswith("\n") else line + "\n")
            out.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _finite_values(values):
    return {key: value for key, value in values.items()
            if isinstance(value, (int, float)) and math.isfinite(value)}


@contextmanager
def profile_phase(profile, name, device):
    """Time a completed phase only during explicitly requested profiling updates."""
    if profile is None:
        yield
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        yield
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        profile[name] = time.perf_counter() - start


def _scene_report(cursor, sample, finite, loss, report, errors, cfg, input_wait):
    components, support, stats, _, extra = report
    meta = sample["metadata"]
    unavailable = extra.get("no_loss", False)
    row = {
        "event": "batch", "cursor": cursor + 1, "rank": get_rank(), "scene": meta["scene"],
        "crop": meta["crop_index"], "views": meta["view_ids"],
        "status": "no_loss" if unavailable else "ok" if finite else "nonfinite_loss",
        "input_wait_seconds": input_wait,
        "loss": {} if unavailable else _finite_values(
            {"total": float(loss.detach()), **{key: float(value) for key, value in components.items()}}
        ),
        "supports": dict(support), "errors": {} if unavailable else _finite_values(errors(cfg, stats, extra)),
        **{key: meta[key] for key in ("windows", "input_height_m", "view_pixel_shifts_px", "encoder_batch_size") if key in meta},
    }
    if "compute_profile_seconds" in sample:
        row["compute_profile_seconds"] = sample["compute_profile_seconds"]
    if "gaussians" in extra:
        render = extra["gaussians"]
        row.update(gaussians=_finite_values(render), target_view=meta["render_target_view_id"])
        for key in ("render_failure", "cross_view_failure", "cross_view_pair"):
            if key in render:
                row[key] = render[key]
    return row


def _average(records, field):
    totals, counts = Counter(), Counter()
    for item in records:
        values = item[field]
        totals.update(values)
        counts.update(values.keys())
    return {key: total / counts[key] for key, total in totals.items()}


def _rank0_report(rows, valid, norm, rates, progress, crops, epochs, elapsed, monitor, record,
                  *, geometry_stage, report_sync_seconds, record_many=None, extra_runtime=None):
    active = sorted((row for reports, _, _ in rows for row in reports), key=lambda row: row["cursor"])
    peaks = [peak for _, peak, _ in rows if peak is not None]
    runtime = {"seconds": elapsed, "gradient_norm": norm, "report_sync_seconds": report_sync_seconds,
               "max_input_wait_seconds": max(input_wait for _, _, input_wait in rows), **(extra_runtime or {})}
    phase_maxima = {}
    for row in active:
        for phase, seconds in row.get("compute_profile_seconds", {}).items():
            phase_maxima[phase] = max(seconds, phase_maxima.get(phase, 0.))
    runtime["elapsed_seconds"] = progress.get("elapsed_seconds", 0.)
    runtime["eta_seconds"] = runtime["elapsed_seconds"] * (crops * epochs - progress["cursor"]) / progress["cursor"]
    if peaks:
        runtime["max_peak_allocated_mib"] = max(peak[0] for peak in peaks)
        runtime["max_peak_reserved_mib"] = max(peak[1] for peak in peaks)
    epoch = (progress["cursor"] - 1) // crops + 1
    for row in active:
        row["epoch"], row["batch"] = divmod(row["cursor"] - 1, crops)
        row["epoch"] += 1
        row["batch"] += 1
    loss, errors = _average(active, "loss"), _average(active, "errors")
    gaussian_rows = [row for row in active if "gaussians" in row]
    gaussian_metrics = {"gaussians": _average(gaussian_rows, "gaussians")} if gaussian_rows else {}
    fields = ("loss", "errors", *gaussian_metrics)
    support = Counter()
    for item in active:
        support.update(item["supports"])
    event = {"event": "update" if valid else "skipped", "step": progress["step"], "cursor": progress["cursor"],
             "epoch": epoch, "samples": len(active), "loss": loss, "errors": errors,
             "supports": dict(support), "learning_rates": rates, **runtime, **gaussian_metrics}
    if phase_maxima:
        event["compute_profile_max_seconds"] = phase_maxima
    records = [*active, event]

    if valid:
        for field in fields:
            sums = progress.setdefault(f"epoch_{field}", {})
            for row in active:
                for key, value in row.get(field, {}).items():
                    count, total = sums.get(key, (0, 0.))
                    sums[key] = (count + 1, total + value)

    summaries = {f"train/update/{name}": values
                 for name, values in (("loss", loss), ("error", errors), ("support", support), ("lr", rates),
                                      ("runtime", runtime))}
    if gaussian_metrics:
        summaries["train/update/3dgs"] = gaussian_metrics["gaussians"]
    if progress["cursor"] % crops == 0:
        epoch_report = {"event": "epoch", "epoch": epoch, "step": progress["step"], "cursor": progress["cursor"]}
        for field in fields:
            sums = progress.pop(f"epoch_{field}", {})
            epoch_report[field] = {key: total / count for key, (count, total) in sums.items()}
            name = "3dgs" if field == "gaussians" else field
            summaries[f"train/epoch/{name}"] = epoch_report[field]
        records.append(epoch_report)

    started = time.perf_counter()
    if record_many is None:
        for row in records:
            record(row)
    else:
        record_many(records)
    logged = time.perf_counter()
    console = {**event, "batch": active[-1]["batch"], "batches_per_epoch": crops,
               "status": "ok" if valid else "skipped"}
    print(format_batch_line(console, epochs, geometry_stage, first_batch=active[0]["batch"],
                            view_counts=[len(row["views"]) for row in active], update=event["step"]), flush=True)
    printed = time.perf_counter()
    if monitor:
        monitor.scalars_many(summaries, progress["cursor"])
    return {"previous_jsonl_seconds": logged - started, "previous_console_seconds": printed - logged,
            "previous_tensorboard_seconds": time.perf_counter() - printed}


def train_distributed(model, sampler, optimizer, scheduler, cfg, device, progress, stop,
                      *, objective, to_device, errors, checkpoint, record, precision, scaler,
                      workers=0, monitor=None, validation=None, control_group=None,
                      clip_gradients=None, render_preview=None, validation_interval=None, record_many=None,
                      profile_updates=0, batch_size=1, loader_options=None):
    options = cfg["train"]
    crops, epochs, world = len(sampler), options["max_epochs"], get_world_size()
    stage4 = cfg.get("stage4")
    paired = stage4 is None and cfg.get("geometry", {}).get("cross_view_rays") and cfg["geometry"].get("paired_affine", True)
    positions = SceneCursors(progress["cursor"], crops, epochs, world, get_rank())
    forward = ObjectiveForward(model, objective, cfg)
    if world > 1 and is_main_process():
        print("[startup] Synchronizing DDP model replicas", flush=True)
    ddp = _wrap(forward, device)
    if world > 1 and is_main_process():
        print("[startup] DDP replicas synchronized", flush=True)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_start = time.perf_counter()
    elapsed_before = progress.get("elapsed_seconds", 0.)
    previous_report_end = None
    previous_io = {}
    profiled = 0

    def save():
        states = _gather_primary(capture_rng_state(device), control_group)

        def commit():
            if monitor:
                monitor.flush()
            checkpoint(states)

        primary_result(commit, group=control_group)

    with _stop_signals() as stopping:
        if progress["step"] == progress["cursor"] == 0:
            save()
        loader_options = loader_options or {}
        if (world > 1 or loader_options) and is_main_process():
            backend = loader_options.get("backend", "thread")
            depth = loader_options.get("prefetch") or workers
            print(f"[startup] Crop loader per GPU: {workers} {backend} workers, prefetch depth {depth}", flush=True)
        samples = SceneSamples(sampler, cfg["seed"], paired)
        with _scene_loader(samples, positions, workers, **loader_options) as data:
            while progress["cursor"] < positions.limit and progress["step"] < stop:
                start = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                base = progress["cursor"]
                epoch, position = divmod(base, crops)
                count = min(crops - position, world * options["accumulate_steps"])
                rounds = math.ceil(count / world)
                reports = []
                invalid, local_support, local_usable, local_renders = False, 0, 0, 0
                input_wait = 0.
                rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
                optimizer.zero_grad(set_to_none=True)
                ddp.train()
                for start_micro in range(0, rounds, batch_size):
                    end_micro = min(start_micro + batch_size, rounds)
                    scenes, rows = [], []
                    for micro in range(start_micro, end_micro):
                        rank_offset = micro * world + get_rank()
                        active = rank_offset < count
                        cursor = base + min(rank_offset, count - 1)
                        input_start = time.perf_counter()
                        sample = next(data)
                        sample_wait = time.perf_counter() - input_start
                        input_wait += sample_wait
                        first_preview = (position == 0 and micro == 0 if stage4 is None
                                         else progress.get("preview_epoch") != epoch)
                        cross_preview = (stage4 is not None and stage4.get("cross_view_render_weight", 0.) > 0
                                         and progress.get("cross_preview_epoch") != epoch)
                        preview = bool(monitor and active and (first_preview or cross_preview))
                        if stage4 is not None:
                            sample["metadata"]["cursor"] = cursor
                        profile = None
                        if profiled < profile_updates:
                            profile = sample["compute_profile_seconds"] = {}
                        with profile_phase(profile, "transfer", device):
                            inputs, labels = ({}, []) if "crop_failure" in sample else to_device(sample, device)
                        generator = torch.Generator().manual_seed(cfg["seed"] + 25007 + cursor)
                        scenes.append((inputs, labels, sample, generator, preview, active))
                        rows.append((cursor, sample_wait, first_preview, cross_preview, profile))
                    batch_profile = rows[0][-1]
                    sync = ddp.no_sync() if world > 1 and end_micro < rounds else nullcontext()
                    with sync:
                        with profile_phase(batch_profile, "forward", device), amp_context(device, precision):
                            if len(scenes) == 1:
                                inputs, labels, sample, generator, preview, _ = scenes[0]
                                losses = (ddp(inputs, labels, sample, generator, preview, progress["step"]),)
                                results = [(forward.report, forward.profile, int(bool(inputs)))]
                            else:
                                losses = ddp(update=progress["step"], scenes=scenes)
                                results = forward.batch_reports
                                forward.batch_reports = None
                        for (_, observed, _), row in zip(results, rows, strict=True):
                            profile = row[-1]
                            if profile is not None:
                                # CUDA DDP can copy the profiling dict as part of routing arguments.
                                profile.update(observed)
                        with profile_phase(batch_profile, "backward_ddp", device):
                            if len(scenes) == 1:
                                scaled = torch.nan_to_num(losses[0], nan=0., posinf=0., neginf=0.)
                                scaled = scaled * (world / count if scenes[0][-1] else 0.)
                            else:
                                weights = losses.new_tensor([world / count if scene[-1] else 0. for scene in scenes])
                                scaled = (torch.nan_to_num(losses, nan=0., posinf=0., neginf=0.) * weights).sum()
                            scaler.scale(scaled).backward()
                    for scene, row, loss, result in zip(scenes, rows, losses, results, strict=True):
                        _, _, sample, _, preview, active = scene
                        cursor, sample_wait, first_preview, cross_preview, _ = row
                        report, _, encoder_size = result
                        if stage4 is not None or batch_size > 1:
                            sample["metadata"]["encoder_batch_size"] = encoder_size
                        if active:
                            finite = bool(torch.isfinite(loss.detach()))
                            invalid |= not finite
                            _, supports, _, examples, extra = report
                            local_usable += not extra.get("no_loss", False)
                            if stage4 is None or stage4.get("mode") != "frozen":
                                local_support += supports.get("coarse", 0)
                            if stage4 is not None:
                                local_support += supports.get("render_rgb", 0)
                                local_renders += bool(supports.get("render_rgb"))
                            reports.append(_scene_report(cursor, sample, finite, loss, report, errors, cfg,
                                                         sample_wait))
                            if preview and finite and (stage4 is None or extra.get("render_preview") is not None):
                                if first_preview:
                                    monitor.preview(sample, examples, epoch + 1, cursor + 1)
                                    if "export" in extra:
                                        monitor.geometry_preview(sample, extra["export"], "train/geometry", cursor + 1)
                                if render_preview is not None:
                                    artifact = extra["render_preview"]
                                    show_cross = cross_preview and "cross_view" in artifact
                                    render_preview(monitor, artifact, cursor + 1, fused=first_preview, cross=show_cross)
                                    progress["preview_epoch"] = epoch
                                    if show_cross:
                                        progress["cross_preview_epoch"] = epoch
                    forward.report = None
                if profiled < profile_updates:
                    profiled += 1
                scaler.unscale_(optimizer)
                if stage4 is not None:
                    observed = torch.tensor(local_usable, device=device)
                    if world > 1:
                        dist.all_reduce(observed)
                    usable = int(observed)
                    if 0 < usable < count:
                        # Dropped crops contribute zero. Average gradients over the remaining real samples.
                        for parameter in params:
                            if parameter.grad is not None:
                                parameter.grad.mul_(count / usable)
                norm = (clip_gradients() if clip_gradients is not None
                        else float(torch.nn.utils.clip_grad_norm_(params, options["gradient_clip"])))
                flags = torch.tensor([invalid or not math.isfinite(norm), local_support, stopping[0], local_renders],
                                     dtype=torch.int64, device=device)
                if world > 1:
                    dist.all_reduce(flags, op=dist.ReduceOp.SUM)
                bad, support, stop_requested, renders = flags.tolist()
                if stage4 is not None:
                    progress["failed_renders"] = 0 if renders else progress.get("failed_renders", 0) + 1
                valid = not bad and support > 0
                if valid:
                    scaler.step(optimizer)
                    scheduler.step()
                    progress["step"] += 1
                scaler.update()
                progress["cursor"] = base + count
                progress["elapsed_seconds"] = elapsed_before + time.perf_counter() - total_start
                progress["consecutive_skips"] = 0 if valid else progress.get("consecutive_skips", 0) + 1
                peak = None
                if device.type == "cuda":
                    peak = (torch.cuda.max_memory_allocated(device) / 2**20,
                            torch.cuda.max_memory_reserved(device) / 2**20)
                report_start = time.perf_counter()
                rows = _gather_primary((reports, peak, input_wait), control_group)
                if is_main_process():
                    report_end = time.perf_counter()
                    extra_runtime = None
                    if stage4 is not None and previous_report_end is not None:
                        extra_runtime = {**previous_io, "wall_seconds": report_end - previous_report_end}
                    previous_io = _rank0_report(
                        rows, valid, norm if math.isfinite(norm) else None, rates, progress, crops, epochs,
                        report_end - start, monitor, record, geometry_stage=cfg.get("training_stage") == "geometry",
                        report_sync_seconds=report_end - report_start, record_many=record_many,
                        extra_runtime=extra_runtime,
                    )
                    previous_report_end = report_end
                if stage4 is not None and progress["failed_renders"] >= stage4["max_consecutive_render_failures"]:
                    save()
                    raise RuntimeError("too many consecutive distributed updates without a valid rendering")
                if progress["consecutive_skips"] >= 16:
                    raise FloatingPointError("16 consecutive distributed updates had nonfinite gradients or no matching support")
                epoch_done = progress["cursor"] % crops == 0
                final = progress["step"] >= stop or progress["cursor"] >= positions.limit
                if validation_interval is None:
                    validation_due = validation and epoch_done and (epoch + 1) % options.get("val_every_epochs", 1) == 0
                else:
                    validation_due = validation and not stop_requested and (
                        final or (valid and progress["step"] % validation_interval == 0)
                    )
                if validation_due:
                    primary_result(validation, group=control_group)
                due = valid and progress["step"] % options["checkpoint_interval"] == 0
                if epoch_done or final or due or stop_requested or validation_due:
                    save_start = time.perf_counter()
                    save()
                    if stage4 is not None and is_main_process():
                        previous_io["previous_checkpoint_seconds"] = time.perf_counter() - save_start
                elif stage4 is not None and is_main_process():
                    previous_io["previous_checkpoint_seconds"] = 0.
                if stop_requested:
                    if is_main_process():
                        record({"event": "interrupted", "step": progress["step"], "cursor": progress["cursor"]})
                    return
