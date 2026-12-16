"""Actual two-process Gloo tests for the production DDP update and recovery loop."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from engine import enu_ddp
from engine.checkpoint import restore_rng_state
from engine.enu_ddp import (SceneCursors, check_single_node, grad_scaler, primary_result,
                            train_distributed, truncate_event_log)
from loss.enu_stage4_objective import distributed_stage4_objective
from scripts import phase1_match as trainer
from scripts.phase1_match import append_event, save_state


class _Scenes:
    def __len__(self):
        return 7

    def training_sample(self, epoch, slot, cursor, *, paired):
        return {"cursor": cursor, "metadata": {"scene": slot, "crop_index": slot, "view_ids": [1, 2, 3]}}


class _ProcessCrops(_Scenes):
    def training_sample(self, epoch, slot, cursor, *, paired):
        sample = super().training_sample(epoch, slot, cursor, paired=paired)
        value = torch.arange(12, dtype=torch.float64).view(3, 4)[:, ::2] + cursor
        sample.update(value=value, mask=value > 5, worker=os.getpid())
        return sample


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.main = torch.nn.Parameter(torch.tensor(.85))
        self.optional = torch.nn.Parameter(torch.tensor(.5))

    def trainable_state(self):
        return self.state_dict()


def _loss(model, x, noise):
    result = (model.main * (x + 1) / 5 - noise).square()
    # Used in the first unsynchronized round and absent in the synchronized round.
    if x % 4 < 2:
        result += (model.optional - (x + 2) / 10).square()
    return result


def _worker(rank, path):
    root = Path(path)
    dist.init_process_group("gloo", init_method=f"file://{root/'rendezvous'}", rank=rank, world_size=2)
    torch.set_num_threads(1)
    control_group = dist.new_group(backend="gloo")
    assert primary_result(lambda: {"rank": rank}, group=control_group) == {"rank": 0}
    device = torch.device("cpu")
    cfg = {"seed": 883, "train": {"max_epochs": 2, "accumulate_steps": 2, "gradient_clip": 100.,
                                 "checkpoint_interval": 1}}

    def experiment(name, stochastic=False, interrupt=False, resume=False, fault=False):
        random.seed(13 + rank)
        np.random.seed(17 + rank)
        torch.manual_seed(19 + rank)
        model = _Model()
        optimizer = torch.optim.SGD([{"name": "head", "params": model.parameters()}], lr=.08, momentum=.8)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (1.0 + .1 * step))
        scaler = grad_scaler("fp32")
        progress = {"step": 0, "cursor": 0}
        checkpoint, log = root / f"{name}.pt", root / f"{name}.jsonl"
        if resume:
            previous = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(previous["model"])
            optimizer.load_state_dict(previous["optimizer"])
            scheduler.load_state_dict(previous["scheduler"])
            restore_rng_state(previous["distributed"]["rng_by_rank"][rank], device)
            progress = previous["progress"]
            if rank == 0:
                truncate_event_log(log, progress["cursor"], progress["step"],
                                   byte_offset=previous["distributed"]["event_log_offset"])

        def objective(model, inputs, labels, sample, cfg, *, generator, export, update):
            x = sample["cursor"]
            if interrupt and rank == 1 and x == 1:
                os.kill(os.getpid(), signal.SIGUSR1)
            noise = .25
            if stochastic:
                noise = (noise + random.random() + float(np.random.random()) + float(torch.rand(()))) / 4.
            loss = _loss(model, x, noise)
            if fault and x == 0:
                loss = loss * float("nan")
            return loss, {"fit": loss}, {"coarse": 1}, None, [], {}

        train_distributed(
            model, _Scenes(), optimizer, scheduler, cfg, device, progress, 4,
            objective=objective, to_device=lambda sample, device: ({}, []), errors=lambda *args: {},
            checkpoint=lambda states: save_state(
                checkpoint, model, optimizer, scheduler, {}, {}, progress,
                distributed_state={"rng_by_rank": states, "scaler": scaler.state_dict(),
                                   "event_log_offset": log.stat().st_size if log.exists() else 0},
            ),
            record=lambda event: append_event(log, event, console=False), precision="fp32", scaler=scaler,
            workers=2 if stochastic else 0, control_group=control_group,
        )
        return progress

    try:
        assert experiment("numerical")["step"] == 4
        skipped = experiment("overflow", fault=True)
        assert (skipped["step"], skipped["cursor"]) == (3, 14)
        assert experiment("continuous", stochastic=True)["step"] == 4
        cut = experiment("restarted", stochastic=True, interrupt=True)
        assert (cut["step"], cut["cursor"]) == (1, 4)
        if rank == 0:
            with (root / "restarted.jsonl").open("a") as stream:
                stream.write('{"event":"batch","cursor":5,"stale":true}\n{"part')
        dist.barrier()
        resumed = experiment("restarted", stochastic=True, resume=True)
        assert (resumed["step"], resumed["cursor"]) == (4, 14)
    finally:
        dist.destroy_process_group()


_EMPTY_CROPS = {1, 4, 5, 7, 8, 9, 10, 12, 13}


class _Stage4Scenes(_Scenes):
    def training_sample(self, epoch, slot, cursor, *, paired):
        sample = super().training_sample(epoch, slot, cursor, paired=paired)
        sample["metadata"]["render_target_view_id"] = 7
        if cursor in _EMPTY_CROPS:
            sample["crop_failure"] = "no overlapping crop"
            sample["metadata"]["view_ids"] = []
        return sample


class _Stage4Model(_Model):
    def encode_surfaces(self, inputs):
        return (self.main * inputs["images"][:, 0] / 5).unbind()


def _stage4_worker(rank, location, batch_size=1):
    root = Path(location)
    dist.init_process_group("gloo", init_method=f"file://{root/'gs_rendezvous'}", rank=rank, world_size=2)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    cfg = {"seed": 33, "training_stage": "geometry",
           "train": {"max_epochs": 2, "accumulate_steps": 2, "gradient_clip": 100., "checkpoint_interval": 1},
           "stage4": {"max_consecutive_render_failures": 3}}
    model = _Stage4Model()
    optimizer = torch.optim.SGD([{"name": "head", "params": model.parameters()}], lr=.08)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (1 + .1 * step))
    progress, validation_steps, previews = {"step": 0, "cursor": 0}, [], []
    log = root / "gs.jsonl"

    class Monitor:
        def preview(self, sample, examples, epoch, cursor):
            previews.append(cursor)

        def scalars_many(self, groups, cursor):
            assert "render_valid" in groups["train/update/3dgs"]

        def flush(self):
            pass

    def synthetic(model, inputs, labels, sample, cfg, *, update, preview, generator, diagnostics, prepared=None):
        diagnostics["render_support"] = 512
        if sample is not None and "compute_profile_seconds" in sample:
            sample["compute_profile_seconds"]["geometry_forward"] = .125
        index = sample["metadata"]["cursor"]
        loss = _loss(model, index, .25)
        if prepared is not None:
            loss = (prepared - .25).square()
            if index % 4 < 2:
                loss = loss + (model.optional - (index + 2) / 10).square()
        return loss, {"render_valid": 1., "gaussians": 1048576, "psnr": 19+index,
                                         "render_loss": .1, "cross_view_psnr": 17.}, {} if preview else None

    wrap = enu_ddp._wrap

    def copy_profile(forward, args):
        if not args:
            return None
        inputs, labels, sample, *remaining = args
        if sample is not None and "compute_profile_seconds" in sample:
            sample = {**sample, "compute_profile_seconds": dict(sample["compute_profile_seconds"])}
        return inputs, labels, sample, *remaining

    def wrap_with_copied_input(forward, device):
        # CPU DDP does not move inputs. Emulate the CUDA DDP dictionary copy.
        forward.register_forward_pre_hook(copy_profile)
        return wrap(forward, device)

    try:
        with (patch("loss.enu_stage4_objective.stage4_objective", synthetic),
              patch.object(enu_ddp, "_wrap", wrap_with_copied_input)):
            train_distributed(
                model, _Stage4Scenes(), optimizer, scheduler, cfg, device, progress, 4,
                objective=distributed_stage4_objective, batch_size=batch_size,
                to_device=lambda sample, device: ({"images": torch.full((1, 3), float(sample["cursor"] + 1))}, []),
                errors=lambda *args: {}, checkpoint=lambda states: None,
                record=lambda event: append_event(log, event, console=False), precision="fp32",
                scaler=grad_scaler("fp32"), workers=1, monitor=Monitor() if rank == 0 else None,
                clip_gradients=lambda: float(torch.nn.utils.clip_grad_norm_(model.parameters(), 100.)),
                render_preview=lambda *unused, **kwargs: None, validation_interval=2,
                validation=lambda: validation_steps.append(progress["step"]), profile_updates=2,
            )
        assert (progress["step"], progress["cursor"]) == (3, 14)
        if rank == 0:
            assert validation_steps == [2, 3] and previews == [1, 12]
            torch.save(model.state_dict(), root / "gs.pt")
    finally:
        dist.destroy_process_group()


class DistributedENUTest(unittest.TestCase):
    def test_stage_four_mixed_crops_reduce_correctly_with_tail_and_validation(self):
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size), tempfile.TemporaryDirectory() as directory:
                self._check_stage_four_updates(directory, batch_size)

    def _check_stage_four_updates(self, directory, batch_size):
        mp.spawn(_stage4_worker, nprocs=2, args=(directory, batch_size), join=True)
        root = Path(directory)
        reference = _Model()
        optimizer = torch.optim.SGD(reference.parameters(), lr=.08)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (1 + .1 * step))
        for start, stop in ((0, 4), (4, 7), (7, 11), (11, 14)):
            eligible = [i for i in range(start, stop) if i not in _EMPTY_CROPS]
            if eligible:
                optimizer.zero_grad(set_to_none=True)
                (sum(_loss(reference, i, .25) for i in eligible) / len(eligible)).backward()
                optimizer.step()
                scheduler.step()
        torch.testing.assert_close(torch.load(root / "gs.pt", weights_only=True), reference.state_dict())
        records = [json.loads(line) for line in (root / "gs.jsonl").read_text().splitlines()]
        self.assertEqual([r["cursor"] for r in records if r["event"] == "batch"], list(range(1, 15)))
        self.assertEqual([r["cursor"] for r in records if r["event"] == "skipped"], [11])
        if batch_size == 2:
            self.assertEqual([r["cursor"] for r in records if r.get("encoder_batch_size") == 2], [1, 3])
        self.assertEqual(sum(r.get("status") == "no_loss" for r in records), len(_EMPTY_CROPS))
        self.assertEqual([r["gaussians"]["render_valid"] for r in records if r["event"] == "update"],
                         [.75, 1/3, 1/3])
        timed = [r for r in records if "compute_profile_max_seconds" in r]
        self.assertEqual([r["step"] for r in timed], [1, 2])
        for row in timed:
            profile = row["compute_profile_max_seconds"]
            self.assertEqual(profile["geometry_forward"], .125)
            self.assertIn("objective_forward", profile)
            self.assertIn("backward_ddp", profile)

    def test_process_prefetch_preserves_cursor_order_and_tensor_values(self):
        samples = enu_ddp.SceneSamples(_ProcessCrops(), 17, False)
        cursors = [9, 3, 3, 0, 16]
        with enu_ddp._scene_loader(samples, cursors, 2, prefetch=4, backend="process") as ready:
            actual = list(ready)
        self.assertEqual([row["cursor"] for row in actual], cursors)
        for row, cursor in zip(actual, cursors):
            expected = samples[cursor]
            self.assertNotEqual(row["worker"], os.getpid())
            self.assertEqual(row["metadata"], expected["metadata"])
            torch.testing.assert_close(row["value"], expected["value"], rtol=0, atol=0)
            torch.testing.assert_close(row["mask"], expected["mask"])

    def test_bad_config_is_reported_before_any_distributed_initialization(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as cleanup:
            path = Path(temp) / "enu_stages_normal_finetune_4090.yaml"
            with patch.dict(os.environ, {"WORLD_SIZE": "4"}), patch.object(trainer, "init_distributed") as init:
                with self.assertRaisesRegex(FileNotFoundError, "Training config file not found.*enu_stages"):
                    trainer._main(SimpleNamespace(config=str(path)), cleanup)
            init.assert_not_called()

    def test_single_node_launch_checks_visible_devices(self):
        with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "4"}), patch.object(torch.cuda, "device_count", return_value=4):
            check_single_node(4)
            with self.assertRaisesRegex(ValueError, "single-node DDP"):
                check_single_node(8)
        with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "4"}), patch.object(torch.cuda, "device_count", return_value=2):
            with self.assertRaisesRegex(ValueError, "only 2 CUDA devices"):
                check_single_node(4)
        with patch.object(torch.cuda, "device_count", return_value=0):
            check_single_node(1)

    def test_explicit_fp16_and_fp32_need_no_precision_collective(self):
        device = torch.device("cuda:0")
        with (patch.object(enu_ddp, "get_world_size", return_value=4),
              patch.object(torch.cuda, "get_device_capability") as capability,
              patch.object(dist, "all_reduce") as reduce):
            self.assertEqual(enu_ddp.resolve_precision(device, "fp16"), "fp16")
            self.assertEqual(enu_ddp.resolve_precision(device, "fp32"), "fp32")
            capability.assert_not_called()
            reduce.assert_not_called()

    def test_precision_negotiation_uses_cpu_control_group(self):
        device, control = torch.device("cuda:0"), object()

        def min_rank_flag(flag, *, op, group):
            self.assertEqual((flag.device.type, flag.item(), op), ("cpu", 1, dist.ReduceOp.MIN))
            self.assertIs(group, control)
            flag.zero_()

        with (patch.object(enu_ddp, "get_world_size", return_value=4),
              patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
              patch.object(torch.cuda, "is_bf16_supported", return_value=True),
              patch.object(dist, "all_reduce", side_effect=min_rank_flag)):
            self.assertEqual(enu_ddp.resolve_precision(device, "auto", control_group=control), "fp16")
            with self.assertRaisesRegex(ValueError, "every rank"):
                enu_ddp.resolve_precision(device, "bf16", control_group=control)

    def test_global_tail_and_restart_cursor(self):
        self.assertEqual(list(SceneCursors(0, 5, 2, 3, 0)), [0, 3, 5, 8])
        self.assertEqual(list(SceneCursors(0, 5, 2, 3, 2)), [2, 4, 7, 9])
        self.assertEqual(list(SceneCursors(3, 5, 2, 3, 1)), [4, 6, 9])
        with self.assertRaises(ValueError):
            SceneCursors(4, 5, 2, 3, 1)

    @unittest.skipUnless(dist.is_gloo_available(), "PyTorch Gloo unavailable")
    def test_cpu_ddp_true_gradients_signal_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            mp.spawn(_worker, args=(temp,), nprocs=2, join=True)
            root = Path(temp)
            load = lambda name: torch.load(root / f"{name}.pt", map_location="cpu", weights_only=False)
            restarted, continuous, numerical = load("restarted"), load("continuous"), load("numerical")
            reference = _Model()
            optimizer = torch.optim.SGD(reference.parameters(), lr=.08, momentum=.8)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (1.0 + .1 * step))
            for begin, end in ((0, 4), (4, 7), (7, 11), (11, 14)):
                optimizer.zero_grad(set_to_none=True)
                (sum(_loss(reference, x, .25) for x in range(begin, end)) / (end - begin)).backward()
                optimizer.step()
                scheduler.step()
            for key in restarted["model"]:
                torch.testing.assert_close(numerical["model"][key], reference.state_dict()[key], rtol=0, atol=1e-7)
                torch.testing.assert_close(restarted["model"][key], continuous["model"][key], rtol=0, atol=0)
            self.assertEqual(restarted["scheduler"], continuous["scheduler"])
            for key in restarted["optimizer"]["state"]:
                torch.testing.assert_close(restarted["optimizer"]["state"][key]["momentum_buffer"],
                                           continuous["optimizer"]["state"][key]["momentum_buffer"], rtol=0, atol=0)
            events = [json.loads(line) for line in (root / "restarted.jsonl").read_text().splitlines()]
            self.assertEqual([row["cursor"] for row in events if row["event"] == "batch"], list(range(1, 15)))
            self.assertEqual([row["samples"] for row in events if row["event"] == "update"], [4, 3, 4, 3])
            for row in events:
                if row["event"] == "batch":
                    self.assertGreaterEqual(row["input_wait_seconds"], 0.)
                if row["event"] == "update":
                    self.assertGreaterEqual(row["max_input_wait_seconds"], 0.)
                    self.assertGreaterEqual(row["report_sync_seconds"], 0.)
            self.assertEqual([row["cursor"] for row in events if row["event"] == "interrupted"], [])
            # The interruption record was written after the committed byte offset.
            overflow = [json.loads(line) for line in (root / "overflow.jsonl").read_text().splitlines()]
            self.assertEqual([row["cursor"] for row in overflow if row["event"] == "skipped"], [4])
