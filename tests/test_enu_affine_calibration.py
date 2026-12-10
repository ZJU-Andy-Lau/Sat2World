import unittest
from unittest.mock import patch

import torch
from torch import nn

from geometry.enu_bundle import affine_displacements, pixel_affine
from geometry.phase1_geometry import GRID
from loss.enu_affine_objective import affine_supervision
from model.enu_calibrator import ENUCameraCalibrator
from model.enu_matcher import ENUMatcher, REGISTER_BLOCKS
from model.phase1_matcher import Phase1Matcher


class ENUAffineCalibrationTest(unittest.TestCase):
    def test_all_linear_preserves_stage_one_adapters_and_adds_zero_residuals(self):
        def block():
            return nn.ModuleDict({
                "attn": nn.ModuleDict({"qkv": nn.Linear(4, 12), "proj": nn.Linear(4, 4)}),
                "mlp": nn.ModuleDict({"fc1": nn.Linear(4, 8), "fc2": nn.Linear(8, 4)}),
            })

        def initialize_small_omega(model, _weights, _config):
            nn.Module.__init__(model)
            model.omega = nn.Module()
            model.omega.depth = 24
            model.omega.inter_frame_attention_types = [
                "register" if index in REGISTER_BLOCKS else "global" for index in range(model.omega.depth)
            ]
            model.omega.frame_blocks = nn.ModuleList(block() for _ in range(model.omega.depth))
            model.omega.inter_frame_blocks = nn.ModuleList(block() for _ in range(model.omega.depth))
            model.omega.requires_grad_(False)

        options = {"geometry": False, "activation_checkpointing": False,
                   "lora": {"enabled": True, "rank": 2, "alpha": 4, "dropout": 0.}}
        with patch.object(Phase1Matcher, "__init__", initialize_small_omega):
            stage_one = ENUMatcher(None, options)
            expanded = {**options, "lora": {**options["lora"], "scope": "register_and_last", "targets": "all-linear"}}
            stage_two = ENUMatcher(None, expanded)
            every_block = ENUMatcher(None, {**expanded, "lora": {**expanded["lora"], "scope": "all"}})
        previous = {key: torch.full_like(value, .125) for key, value in stage_one.trainable_state().items()}
        stage_two.load_trainable_state(previous, initialize_geometry=True)
        state = stage_two.trainable_state()
        projections = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
        expected = {f"omega.{family}.{index}.{projection}.lora_{suffix}"
                    for family in ("frame_blocks", "inter_frame_blocks") for index in (*REGISTER_BLOCKS, 23)
                    for projection in projections for suffix in ("a", "b")}
        self.assertEqual(set(state), expected)
        for key, value in previous.items():
            torch.testing.assert_close(state[key], value, rtol=0, atol=0)
        every_block.load_trainable_state(previous, initialize_geometry=True)
        expanded_state = every_block.trainable_state()
        self.assertEqual(len(every_block.lora_blocks), 48)
        self.assertEqual(len(expanded_state), 2 * 48 * 4)
        self.assertTrue(all(key.endswith(("lora_a", "lora_b")) for key in expanded_state))
        for key in expected - previous.keys():
            if key.endswith("lora_b"):
                self.assertEqual(torch.count_nonzero(state[key]).item(), 0)
        with self.assertRaises(ValueError):
            stage_two.load_trainable_state(previous)
        key = next(iter(previous))
        with self.assertRaisesRegex(ValueError, key):
            stage_two.load_trainable_state({k: v for k, v in previous.items() if k != key},
                                           initialize_geometry=True)

    def test_reference_identity_and_grid_gradients(self):
        model = ENUCameraCalibrator.__new__(ENUCameraCalibrator)
        nn.Module.__init__(model)
        model.affine_limit = 6.
        model.affine_head = nn.Linear(6, 6, bias=False)
        with torch.no_grad():
            model.affine_head.weight.copy_(torch.eye(6))
        tokens = torch.full((3, 6), .05, requires_grad=True)
        target_params = torch.tensor([[0., 0., 0., 0., 0., 0.],
                                      [1., -2., 0.4, -.6, -.9, .5],
                                      [1., -2., -.4, .6, .9, -.5]], dtype=torch.float64)
        correct = pixel_affine(target_params)
        losses, metrics = affine_supervision(model, tokens, correct, export=True)
        truth = affine_displacements(correct[1:])
        pred = affine_displacements(metrics["export"]["correction_crop"][1:])
        self.assertAlmostEqual(metrics["affine_final_grid_mae_px"],
                               float((pred - truth).norm(dim=-1).mean()))
        torch.testing.assert_close(metrics["export"]["correction_crop"][0], torch.eye(3, dtype=correct.dtype))
        losses["affine_direct_px"].backward(retain_graph=True)
        self.assertEqual(torch.count_nonzero(tokens.grad[0]).item(), 0)
        self.assertGreater(tokens.grad[1:].abs().sum().item(), 0.)
        losses["reference_identity_px"].backward()
        self.assertGreater(tokens.grad[0].abs().sum().item(), 0.)

    def test_center_features_are_reference_relative_and_ignore_invalid_rays(self):
        raymap = torch.zeros(1, 3, GRID, GRID, 7, 3)
        valid = torch.ones(1, 3, GRID, GRID, 7, dtype=torch.bool)
        inputs = {"raymap": raymap, "ray_valid": valid,
                  "patch_masks": torch.ones(1, 3, GRID * GRID, dtype=torch.bool)}
        raymap[:, 1, ..., :2] = .01
        raymap[:, 2, ..., :2] = -.02
        before = ENUCameraCalibrator.center_ray_features(inputs, include_axes=True)
        torch.testing.assert_close(before[0, :, 0], torch.tensor([0., .01, -.02]))
        row = GRID // 2
        valid[:, :, row, row] = False
        raymap[:, :, row, row] = 1000.
        changed = ENUCameraCalibrator.center_ray_features(inputs, include_axes=True)
        torch.testing.assert_close(changed, before)

    def test_row_angle_folds_quarter_turns_and_zeros_invalid_axes(self):
        raymap = torch.zeros(1, 3, GRID, GRID, 7, 3)
        valid = torch.ones(1, 3, GRID, GRID, 7, dtype=torch.bool)
        rows = torch.arange(GRID, dtype=raymap.dtype)[:, None, None]
        raymap[0, 0, ..., 0] = rows
        raymap[0, 0, ..., 1] = .004 * rows
        raymap[0, 1, ..., 0] = -.004 * rows
        raymap[0, 1, ..., 1] = rows
        valid[0, 2] = False
        inputs = {"raymap": raymap, "ray_valid": valid,
                  "patch_masks": torch.ones(1, 3, GRID * GRID, dtype=torch.bool)}
        features = ENUCameraCalibrator.center_ray_features(inputs, include_axes=True, include_row_angle=True)
        self.assertEqual(features.shape, (1, 3, 19))
        self.assertGreater(float(features[0, 0, -1]), .003)
        torch.testing.assert_close(features[0, 0, -1], features[0, 1, -1])
        self.assertEqual(float(features[0, 2, -1]), 0.)
