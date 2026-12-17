"""Regressions for the direct height shape and discontinuity supervision."""

import unittest

import torch

from loss.enu_height_structure import height_regions, height_structure
from loss.enu_surface_supervision import surface_shape


class HeightStructureTests(unittest.TestCase):
    def setUp(self):
        axis = torch.arange(24.)
        self.y, self.x = torch.meshgrid(axis, axis, indexing="ij")
        self.valid = torch.ones_like(self.x[None], dtype=torch.bool)
        self.options = dict(ground_window=17, anchor_window=17, plane_blocks=[4, 8],
                            plane_rms_m=.25, step_min_m=2.5, normal_balance=1.)

    def points(self, height):
        return torch.stack((self.x, self.y, height), -1)[None]

    def structure(self, prediction, truth, regions):
        return height_structure(prediction, truth, self.valid, self.valid, regions, self.options)

    def test_plane_terms_distinguish_height_offset_tilt_and_ripple(self):
        truth = self.points(.25 * self.x + .5 * self.y)
        regions = (~self.valid, self.valid, self.valid)
        correct, metrics, support = self.structure(truth[..., 2] + 2., truth, regions)
        self.assertGreater(support["raised_planes"], 0)
        self.assertAlmostEqual(metrics["raised_height_bias_m"], 2.)
        self.assertLess(float(correct["height_plane_m"] + correct["height_plane_slope"]), 1e-8)

        wrong_slope = truth[..., 2] + .2 * self.x
        losses, _, _ = self.structure(wrong_slope, truth, regions)
        self.assertLess(float(losses["height_plane_m"]), 1e-8)
        self.assertGreater(float(losses["height_plane_slope"]), .05)

        bumpy = (truth[..., 2] + .4 * (-1.) ** (self.x + self.y)).requires_grad_()
        losses, metrics, _ = self.structure(bumpy, truth, regions)
        self.assertGreater(metrics["raised_plane_ripple_m"], .35)
        losses["height_plane_m"].backward()
        self.assertGreater(float(bumpy.grad.abs().sum()), 0.)

    def test_step_shapes_height_on_opposite_sides_and_ignores_continuous_slopes(self):
        roof = (self.x >= 12)[None]
        truth = self.points(8. * roof[0])
        flat = torch.full_like(truth[..., 2], 4., requires_grad=True)
        losses, metrics, supports = self.structure(flat, truth, (~roof, roof, ~self.valid))
        self.assertGreater(supports["height_step_mae_m"], 0)
        self.assertAlmostEqual(metrics["height_step_mae_m"], 8.)
        grad, = torch.autograd.grad(losses["height_step_m"], flat, retain_graph=True)
        self.assertGreater(float(grad[~roof].sum()), 0.)
        self.assertLess(float(grad[roof].sum()), 0.)
        grad, = torch.autograd.grad(losses["height_object_relative_m"], flat)
        self.assertTrue(bool((grad[~roof] == 0).all()) and float(grad[roof].sum()) < 0.)
        slope = self.points(3. * self.x)
        _, metrics, supports = self.structure(flat.detach(), slope, (~roof, roof, ~self.valid))
        self.assertEqual(supports["height_step_mae_m"], 0)
        self.assertIsNone(metrics["height_step_mae_m"])

    def test_ground_proxy_and_empty_masks_have_stable_support(self):
        raised = ((self.x >= 8) & (self.x < 16) & (self.y >= 8) & (self.y < 16))[None]
        truth = self.points(8. * raised[0])
        ground, objects, high = height_regions(truth, self.valid, self.options["ground_window"])
        self.assertTrue(torch.equal(objects, raised))
        self.assertTrue(torch.equal(ground, ~raised))
        self.assertFalse(bool(high.any()))
        prediction = torch.full_like(truth[..., 2], float("nan"), requires_grad=True)
        losses, _, counts = self.structure(prediction, truth, (ground, raised, high))
        self.assertTrue(all(value == 0 for value in counts.values()))
        total = sum(losses.values())
        self.assertTrue(bool(total.isfinite()) and float(total) == 0.)
        total.backward()
        self.assertTrue(bool(prediction.grad.isfinite().all()))

    def test_balanced_normal_increases_raised_surface_gradient(self):
        truth = self.points(torch.zeros_like(self.x))
        raised = (self.x[None] < 8) & (self.y[None] < 8)
        up = (self.x[None] / 10.).requires_grad_()
        pred = torch.cat((truth[..., :2], up[..., None]), -1)
        settings = dict(normal_scales=[1], normal_max_jump_m=2., plane_block=8,
                        plane_max_truth_rms_m=.2, structure=self.options)
        old = surface_shape(pred, truth, self.valid, self.valid, settings)[0]
        new = surface_shape(pred, truth, self.valid, self.valid, settings, raised=raised)[0]
        old_grad, = torch.autograd.grad(old, up, retain_graph=True)
        new_grad, = torch.autograd.grad(new, up, retain_graph=True)
        self.assertGreater(float(new_grad[raised].norm()), float(old_grad[raised].norm()))
        empty = surface_shape(pred, truth, self.valid, self.valid, settings, raised=~self.valid)[0]
        torch.testing.assert_close(empty, old)
