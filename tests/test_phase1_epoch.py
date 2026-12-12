"""Epoch boundaries and restart behavior without requiring a GPU or model weights."""

from functools import partial
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import tempfile

import torch

from dataset.enu_epoch_dataset import prepare_epoch_enu_samples
from dataset.io import load_or_build_scene_index
from engine.phase1_logging import format_batch_line
from scripts import phase1_match as trainer


def _write_source_view(root, scene, view):
    path = root / f"scene_{scene}" / f"view_{view}"
    path.mkdir(parents=True)
    for stem, extension in (("image", "tif"), ("height", "tif"), ("rpc", "txt")):
        (path / f"{stem}_{scene}_{view}.{extension}").touch()
    return path / f"image_{scene}_{view}.tif"


class TinyMatcher(torch.nn.Module):
    geometry_enabled = False

    def __init__(self):
        super().__init__()
        self.descriptor = torch.nn.Sequential(torch.nn.Linear(1, 1))


class PhaseOneEpochTest(unittest.TestCase):
    def test_console_format_preserves_geometry_metrics_in_single_and_ddp_training(self):
        event = {"epoch": 100, "batch": 24, "batches_per_epoch": 24, "views": [0, 1, 2],
                 "loss": {"total": 9.79}, "elapsed_seconds": 4534, "eta_seconds": 0,
                 "status": "ok", "errors": {"match_error_px": 6.38, "affine_error_px": 2.05,
                     "affine_identity_px": 3.14, "height_error_m": 2.05, "xy_error_m": .766,
                     "3d_error_m": 2.25, "cross_reprojection_px": 2.86}}
        metrics = "L=9.79 M=6.38px A=2.05px I=3.14px H=2.05m XY=0.766m 3D=2.25m R=2.86px"
        self.assertEqual(format_batch_line(event, 100, True),
                         f"E0100/100 B24/24 V3 {metrics} T=01:15:34 ETA=00:00:00")
        event.update(epoch=1, batch=8, batches_per_epoch=500, status="skipped", seconds=11.07)
        self.assertEqual(format_batch_line(event, 1000, True, first_batch=5, view_counts=[3, 4, 5], update=1),
                         f"E0001/1000 B005-008/500 V3-5 U1 {metrics} dt=11.07s T=01:15:34 ETA=00:00:00 [skipped]")

    def test_all_scenes_uses_persistent_index_and_budget_after_exclusions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "data"
            cache = Path(folder) / "index"
            for scene, count in ((7, 5), (200, 1), (203, 2), (207, 1)):
                for view in range(count):
                    _write_source_view(root, scene, view)
            config = {"all_scenes": True, "views": [3, 5], "train_crops": 100,
                      "crops_per_scene": 2, "min_footprint_iou": .8}
            index = partial(load_or_build_scene_index, cache_dir=cache)

            def prepare():
                return prepare_epoch_enu_samples(root, None, config, 13, source_fingerprint="stat",
                                                 index_scenes=index)

            with patch("dataset.io.inspect_raster_shape", return_value=(512, 512, 3, "uint8")) as inspect:
                with patch("dataset.enu_epoch_dataset._center_regions",
                           side_effect=lambda views: (0., {view.view_id: True for view in views})):
                    train, val, cold = prepare()
                    self.assertEqual(inspect.call_count, 9)
                    self.assertEqual((len(train), val, cold["train_scene_ids"]), (2, [], [7]))
                    self.assertEqual(cold["excluded_train_scenes"], [
                        {"scene": 200, "usable_views": 1, "required_views": 3},
                        {"scene": 203, "usable_views": 2, "required_views": 3},
                        {"scene": 207, "usable_views": 1, "required_views": 3},
                    ])
                    self.assertEqual(len(cold["source_stat"]), 15)
                    self.assertEqual(prepare()[2], cold)
                    self.assertEqual(inspect.call_count, 9)

                    _write_source_view(root, 203, 2)
                    new_train, _, changed = prepare()
                    self.assertEqual(inspect.call_count, 19)
                    self.assertEqual((len(new_train), changed["train_scene_ids"]), (4, [7, 203]))

    def test_raster_index_refreshes_modified_images_and_recovers_from_invalid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "data"
            cache = Path(folder) / "index"
            image = _write_source_view(root, 0, 0)
            with patch("dataset.io.inspect_raster_shape", side_effect=[
                (512, 512, 3, "uint8"), (640, 800, 3, "uint8"),
                (640, 800, 3, "uint8"), (640, 800, 3, "uint8"),
            ]) as inspect:
                self.assertEqual(load_or_build_scene_index(root, cache)[0].views[0].full_hw, (512, 512))
                image.write_bytes(b"replaced")
                expected = load_or_build_scene_index(root, cache)
                self.assertEqual(expected[0].views[0].full_hw, (640, 800))
                self.assertEqual(load_or_build_scene_index(root, cache, refresh=True), expected)
                next(cache.glob("*.json")).write_text("{")
                self.assertEqual(load_or_build_scene_index(root, cache), expected)
                with patch("fcntl.flock", side_effect=AssertionError("cache hits must not take the writer lock")):
                    self.assertEqual(load_or_build_scene_index(root, cache), expected)
                self.assertEqual(inspect.call_count, 4)

    def test_default_enu_phases_share_sampler_and_encoder_settings(self):
        import yaml

        config_root = Path(__file__).resolve().parents[1] / "default_configs"
        first, second = [
            yaml.safe_load((config_root / f"enu_stage{phase}_full_4090.yaml").read_text()) for phase in (1, 2)
        ]
        self.assertEqual(first["training_stage"], "match")
        self.assertEqual(second["training_stage"], "geometry")
        self.assertEqual(trainer.enu_data_config(first), trainer.enu_data_config(second))
        self.assertEqual(first["model"], second["model"])
        self.assertEqual(first["seed"], second["seed"])
        trainer.validate_config(first)
        trainer.validate_config(second)
        geometry = second["geometry"]
        self.assertFalse(geometry["paired_affine"])
        self.assertEqual(geometry["match_weight"], 1.0)
        geometry["loss_weights"]["affine_delta_px"] = 10.0
        with self.assertRaisesRegex(ValueError, "unknown geometry loss"):
            trainer.validate_config(second)
        # A paired run saved before the new switch is still a valid resume config.
        del geometry["paired_affine"]
        trainer.validate_config(second)

    def test_resume_mid_epoch_flushes_short_window_at_each_boundary(self):
        model = TinyMatcher()
        samples = [{"metadata": {"scene": i, "crop_index": i, "variant": "zero", "view_ids": [0, 1]}}
                   for i in range(5)]
        optimizer = torch.optim.SGD([{"params": model.parameters(), "name": "head"}], lr=.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        cfg = {"seed": 19, "train": {"max_epochs": 2, "accumulate_steps": 4, "gradient_clip": 1.,
                                     "checkpoint_interval": 10, "val_every_epochs": 2}}
        progress = {"step": 0, "cursor": 0, "best_score": None}
        events, preview_calls, visits = [], [], []
        monitor = Mock()
        monitor.preview.side_effect = lambda sample, examples, epoch, step: preview_calls.append(
            (sample["metadata"]["scene"], epoch, step, examples)
        )

        def objective(model, inputs, labels, sample, cfg, *, generator, export):
            visits.append((sample["metadata"]["scene"], export))
            loss = model.descriptor(torch.ones(1, 1)).square().sum()+1
            return loss, {"coarse": loss}, {"coarse": 1}, None, ([{"from_forward": True}] if export else []), {}

        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            with patch.multiple(trainer, to_device=lambda s, d: ({}, []), run_objective=objective,
                                append_event=lambda p, e: events.append(e), memory_report=lambda d: {},
                                validate=Mock(return_value={"all": {"accuracy_2px": .1, "coarse_candidate_recall": .2}}),
                                save_state=Mock()):
                with patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "synchronize"):
                    trainer.train(model, samples, [], optimizer, scheduler, cfg, {}, progress, work,
                                  torch.device("cpu"), 1, monitor=monitor)
                    self.assertEqual(progress["epoch_finite_batches"], 4)
                    trainer.train(model, samples, [], optimizer, scheduler, cfg, {}, progress, work,
                                  torch.device("cpu"), 4, monitor=monitor)

        self.assertEqual((progress["step"], progress["cursor"]), (4, 10))
        self.assertEqual([e["cursor"] for e in events if e["event"] == "update"], [4, 5, 9, 10])
        self.assertEqual([e["cursor"] for e in events if e["event"] == "batch"], list(range(1, 11)))
        self.assertEqual([e["finite_batches"] for e in events if e["event"] == "epoch"], [5, 5])
        self.assertEqual(sorted(scene for scene, _ in visits[:5]), list(range(5)))
        self.assertEqual(sorted(scene for scene, _ in visits[5:]), list(range(5)))
        self.assertEqual(preview_calls, [(visits[0][0], 1, 1, [{"from_forward": True}]),
                                         (visits[5][0], 2, 6, [{"from_forward": True}])])


if __name__ == "__main__":
    unittest.main()
