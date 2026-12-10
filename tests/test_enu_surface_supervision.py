import math
import unittest

import torch

from geometry.enu_bundle import pixel_affine
from geometry.enu_rpc import CropCamera, dense_pixel_grid
from geometry.enu_similarity import ENUSimilarity, SimilarityCropCamera
from loss.enu_stage3_objective import residual_stats, rpc_cross_reprojection, target_affine_gain
from loss.enu_surface_supervision import surface_shape
from test_enu_pipeline import linear_rpc


class SurfaceSupervisionTest(unittest.TestCase):
    def setUp(self):
        self.options = {"normal_scales": [1, 2], "normal_max_jump_m": 1.5,
                        "plane_block": 8, "plane_max_truth_rms_m": 0.2}
        east, north = torch.meshgrid(torch.arange(8.), torch.arange(8.), indexing="ij")
        self.truth = torch.stack((east, north, 5. + .4 * east - .2 * north), dim=-1)[None]
        self.valid = torch.ones_like(self.truth[..., 2], dtype=torch.bool)

    def test_normal_preserves_plane_slope_and_detects_alternating_height(self):
        elevated = self.truth.clone()
        elevated[..., 2] += 3.
        value, support, metrics, _ = surface_shape(elevated, self.truth, self.valid, self.valid, self.options)
        self.assertLess(float(value), 1e-6)
        self.assertEqual(support["height_normal"], 2 * (7**2 + 6**2))
        self.assertAlmostEqual(metrics["plane_distance_rms_m"], 3. / math.sqrt(1.2), places=5)
        self.assertLess(metrics["plane_ripple_rms_m"], 1e-6)
        noisy = self.truth.clone()
        noisy[..., 2] += torch.tensor([-.3, .3] * 4)
        noisy.requires_grad_()
        value, _, metrics, _ = surface_shape(noisy, self.truth, self.valid, self.valid, self.options)
        value.backward()
        self.assertGreater(metrics["normal_angle_deg"], 10.)
        self.assertGreater(metrics["plane_ripple_rms_m"], .2)
        self.assertTrue(bool(torch.isfinite(noisy.grad).all()))
        self.assertGreater(float(noisy.grad[..., 2].abs().sum()), 0.)

    def test_metric_space_normal_and_plane_diagnostics_follow_similarity(self):
        similarity = ENUSimilarity(1.05, 11., torch.tensor([10., -5., 4.]))
        noisy = self.truth.clone()
        noisy[..., 2] += torch.tensor([-.3, .3] * 4)
        before = surface_shape(noisy, self.truth, self.valid, self.valid, self.options)
        after = surface_shape(similarity.inverse(similarity.forward(noisy)),
                              similarity.inverse(similarity.forward(self.truth)), self.valid, self.valid, self.options)
        torch.testing.assert_close(before[0], after[0], atol=1e-6, rtol=0)
        self.assertEqual(before[1], after[1])
        for key in before[2]:
            self.assertAlmostEqual(before[2][key], after[2][key], places=5)

    def test_truth_edge_hole_and_empty_support(self):
        stepped = self.truth.clone()
        stepped[:, :, 4:, 2] += 7.
        valid = self.valid.clone()
        valid[:, 3, 1] = False
        stepped[:, 3, 1] = torch.nan
        _, support, _, preview = surface_shape(self.truth, stepped, self.valid, valid, self.options, export=True)
        self.assertFalse(bool(preview["normal_valid"][:, :, 3].any()))
        self.assertFalse(bool(preview["normal_valid"][:, 2:4, :2].any()))
        self.assertEqual(support["plane_blocks"], 0)
        bad = self.truth.clone().requires_grad_()
        value, support, metrics, _ = surface_shape(bad, stepped, torch.zeros_like(valid), valid, self.options)
        value.backward()
        self.assertEqual(float(value), 0.)
        self.assertEqual(support["height_normal"], 0)
        self.assertIsNone(metrics["normal_angle_deg"])
        self.assertEqual(float(bad.grad.abs().sum()), 0.)

    def test_exact_rpc_height_and_only_target_affine_gradient(self):
        side = 8
        pixels = dense_pixel_grid(side, continuous=True)[[27, 28, 35, 36]]
        ident = torch.eye(3, dtype=torch.float64)
        cameras = [CropCamera(linear_rpc(.30, -.20), ident), CropCamera(linear_rpc(-.25, .20), ident)]
        affine = torch.zeros(2, 6, dtype=torch.float64, requires_grad=True)
        matrices = pixel_affine(affine)
        truth, _, _ = cameras[0].unproject_at_up(pixels, pixels.new_full((len(pixels),), 12.0), ident)
        matched, _ = cameras[1].project(truth, ident)
        up = torch.full((2, side, side), 12., requires_grad=True)
        valid = torch.ones_like(up, dtype=torch.bool)
        surface = {"up": up, "rpc_valid": valid, "cameras": cameras, "correction": matrices.detach()}
        correspondence = [(0, 1, pixels, matched)]
        value, mask, slope, _ = rpc_cross_reprojection(surface, correspondence, matrices.detach(), 1.)
        self.assertTrue(bool(mask.all()))
        self.assertLess(float(value.detach().abs().max()), 1e-9)
        torch.testing.assert_close(slope, slope.new_full(slope.shape, math.hypot(.55, .4)), rtol=0, atol=1e-9)

        sim = ENUSimilarity(1.05, 10., torch.tensor([6., -8., 4.]))
        augmented = {**surface, "up": sim.scale * up + sim.translation[2],
                     "cameras": [SimilarityCropCamera(camera, sim) for camera in cameras]}
        aug_value, aug_mask, aug_slope, _ = rpc_cross_reprojection(augmented, correspondence, matrices.detach(), sim.scale)
        self.assertTrue(torch.equal(aug_mask, mask))
        torch.testing.assert_close(aug_value, value, rtol=0, atol=2e-6)
        torch.testing.assert_close(aug_slope, slope, rtol=0, atol=1e-8)

        surface["up"] = up + 3.
        final_matrices = matrices.detach() + .1 * (matrices - matrices.detach())
        residuals, mask, _, _ = rpc_cross_reprojection(surface, correspondence, final_matrices, 1.)
        detached, _, _, _ = rpc_cross_reprojection(surface, correspondence, matrices.detach(), 1.)
        torch.testing.assert_close(residuals, detached, rtol=0, atol=0)
        self.assertIsNone(torch.autograd.grad(residual_stats(detached, mask)[0], affine, allow_unused=True)[0])
        penalty = residual_stats(residuals, mask)[0]
        full = rpc_cross_reprojection(surface, correspondence, matrices, 1.)[0]
        uh_grad, affine_grad = torch.autograd.grad(penalty, (up, affine), retain_graph=True)
        ideal = torch.autograd.grad(residual_stats(full, mask)[0], affine)[0]
        torch.testing.assert_close(affine_grad, .1 * ideal)
        self.assertGreater(float(affine_grad[1].abs().sum()), 0.)
        self.assertEqual(float(affine_grad[0].abs().sum()), 0.)
        self.assertGreater(float(uh_grad[0].sum()), 0.)
        self.assertEqual(float(uh_grad[1].abs().sum()), 0.)
        empty, mask, _, _ = rpc_cross_reprojection(surface, [], matrices.detach(), 1.)
        self.assertEqual(float(residual_stats(empty, mask)[0]), 0.)

    def test_warmup_delays_target_gradient(self):
        options = {"target_affine_grad": .1, "target_affine_warmup_updates": 100, "target_affine_ramp_updates": 100}
        self.assertEqual([target_affine_gain(options, update) for update in (0, 100, 150, 200, 500)],
                         [0., 0., .05, .1, .1])


if __name__ == "__main__":
    unittest.main()
