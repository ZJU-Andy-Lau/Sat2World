"""Epoch boundaries and restart behavior without requiring a GPU or model weights."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import tempfile

import torch

from scripts import phase1_match as trainer


class TinyMatcher(torch.nn.Module):
    geometry_enabled = False

    def __init__(self):
        super().__init__()
        self.descriptor = torch.nn.Sequential(torch.nn.Linear(1, 1))


class PhaseOneEpochTest(unittest.TestCase):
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
