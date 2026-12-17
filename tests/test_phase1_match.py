"""Executable coordinate, supervision and matching contracts for stage one."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from dataset.io import read_height_tif, read_image_tif
from dataset.phase1_dataset import crop_transform, pixel_perturbation
from geometry.phase1_geometry import (
    apply_pixel_transform, patch_centers, project, raymaps, to_enu, unproject,
)
from geometry.rpc import RPCModelParameterTorch
from loss.phase1_labels import UNKNOWN, UNMATCHED, VISIBLE, directed_labels


def linear_rpc():
    data = torch.zeros(170, dtype=torch.float64)
    data[:10] = data.new_tensor([0, 0, 30, -81, 0, 1000, 1000, 0.01, 0.01, 100])
    data[30] = data[70] = data[110] = data[150] = 1.0
    data[12] = data[51] = data[91] = data[132] = 1.0
    data[13] = 0.01
    data[93] = -0.01
    return RPCModelParameterTorch(data)


class Phase1GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_rpc_existing_adjustment_and_crop_perturbation(self):
        rpc = linear_rpc()
        rpc.Update_Adjust(torch.tensor([[1.0, 0.002, 6.0], [0.001, 1.0, -8.0]], dtype=torch.float64))
        crop = crop_transform((21, 83, 512, 512))
        shift = torch.eye(3, dtype=torch.float64)
        shift[:2, 2] = shift.new_tensor((3, -2))
        geo = torch.tensor([[30.002, -80.996, 18.0], [30.004, -80.998, -7.0]], dtype=torch.float64)
        base, valid = project(rpc, geo, crop)
        perturbed, valid_shift = project(rpc, geo, shift @ crop)
        self.assertTrue(bool(valid.all() & valid_shift.all()))
        torch.testing.assert_close(perturbed - base, shift[:2, 2].expand_as(base), rtol=0, atol=1e-12)
        recovered, good, residual = unproject(rpc, perturbed, geo[:, 2], shift @ crop)
        torch.testing.assert_close(recovered, geo, rtol=0, atol=1e-11)
        self.assertTrue(bool(good.all()))
        self.assertLess(float(residual.max()), 1e-8)

    def test_seven_layers_and_pixel_shift_bound(self):
        rpc = linear_rpc()
        points = patch_centers()
        self.assertEqual(points[0].tolist(), [7.5, 7.5])
        self.assertEqual(points[-1].tolist(), [503.5, 503.5])
        frame = crop_transform((0, 0, 512, 512))
        delta, maximum = pixel_perturbation(np.random.default_rng(55), 5.0)
        offsets = frame.new_tensor([-60, -40, -20, 0, 20, 40, 60])
        features, geo, masks, origin, error = raymaps([rpc, rpc], [frame, delta @ frame], 0.0, offsets, 100.0)
        self.assertEqual(tuple(features.shape), (2, 1024, 7, 5))
        self.assertTrue(bool(torch.stack(masks).all()))
        self.assertLess(float(error.max()), 1e-8)
        self.assertAlmostEqual(maximum, 5.0)
        torch.testing.assert_close(geo[0][:, :, 2], offsets.expand(1024, -1))
        torch.testing.assert_close(geo[1][:, :, 2], offsets.expand(1024, -1))
        self.assertFalse(torch.allclose(features[0], features[1]))
        torch.testing.assert_close(to_enu(origin, origin), origin.new_zeros(3))
        torch.testing.assert_close(apply_pixel_transform(apply_pixel_transform(points, delta), delta.inverse()), points)

    @unittest.skipUnless(importlib.util.find_spec("tifffile"), "optional TIFF reader unavailable")
    def test_tiff_validity_and_supervision_masks_are_independent(self):
        import tifffile

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            rgb = np.full((8, 8, 3), 200, dtype=np.uint8)
            rgb[2, 3] = 0
            height = np.full((8, 8), 15, dtype=np.float32)
            height[3, 2] = -9999
            tifffile.imwrite(path / "image.tif", rgb, photometric="rgb", extratags=[(42113, "s", 2, "0", False)])
            tifffile.imwrite(path / "height.tif", height, extratags=[(42113, "s", 6, "-9999", False)])
            image, image_valid = read_image_tif(str(path / "image.tif"), return_valid_mask=True)
            _, height_valid = read_height_tif(str(path / "height.tif"))
            self.assertEqual(tuple(image.shape), (3, 8, 8))
            self.assertFalse(bool(image_valid[2, 3]))
            self.assertTrue(bool(height_valid[0, 2, 3]))
            self.assertTrue(bool(image_valid[3, 2]))
            self.assertFalse(bool(height_valid[0, 3, 2]))

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "optional TIFF reader unavailable")
    def test_native_rgb_window_and_dataset_mask_share_open(self):
        from unittest.mock import patch
        import rasterio

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "masked.tif"
            pixels = np.arange(3 * 24 * 32, dtype=np.uint16).reshape(3, 24, 32) + 1
            pixels[:, 6, 11] = 0
            mask = np.full((24, 32), 255, dtype=np.uint8)
            mask[7, 12] = 0
            with rasterio.open(path, "w", driver="GTiff", width=32, height=24, count=3,
                               dtype="uint16", nodata=0) as dst:
                dst.write(pixels)
                dst.write_mask(mask)
            for window, region in ((None, np.s_[:, :]), ((4, 9, 12, 16), np.s_[4:16, 9:25])):
                with patch.object(rasterio, "open", wraps=rasterio.open) as opened:
                    rgb, valid = read_image_tif(path, window=window, return_valid_mask=True)
                    opened.assert_called_once_with(path)
                expected = torch.from_numpy(pixels[:, region[0], region[1]].astype(np.float32)) / 65535
                usable = torch.from_numpy(mask[region] > 0) & expected.any(dim=0)
                torch.testing.assert_close(valid, usable)
                torch.testing.assert_close(rgb, expected * usable, rtol=0, atol=0)

    def test_three_state_truth(self):
        rpc = linear_rpc()
        source = crop_transform((0, 0, 512, 512))
        target = crop_transform((100, 0, 512, 512))
        heights = torch.zeros(2, 512, 512)
        heights[1, 199:201, 299:301] = 24.0
        valid = torch.ones_like(heights, dtype=torch.bool)
        valid[1, 219:221, 319:321] = False
        image = torch.ones_like(valid)
        patch = torch.ones(2, 1024, dtype=torch.bool)
        points = torch.tensor([[7.5, 7.5], [119.5, 119.5], [299.5, 299.5], [319.5, 319.5]], dtype=torch.float64)
        truth = directed_labels([rpc, rpc], [source, target], heights, valid, image, patch, points, 0, 1,
                                height_tolerance=3, surface_relief=6, boundary_margin=1, elevation_offset=0)
        self.assertEqual(truth["status"].tolist(), [UNMATCHED, VISIBLE, UNMATCHED, UNKNOWN])
        torch.testing.assert_close(truth["target_px"][1], torch.tensor([19.5, 119.5]))


class Phase1HeadTest(unittest.TestCase):
    def test_match_error_uses_network_prediction_before_confidence_and_teacher(self):
        from loss.phase1_objective import matching_objective

        class StubMatcher:
            geometry_enabled = False
            centers = torch.tensor([[0., 0.], [100., 100.]])

            def coarse(self, features, target, mask, rays):
                return features.new_tensor([[8., -8., -8.]]).expand(len(features), -1)

            def refine(self, features, source, target, query, candidates, valid, target_mask):
                points = self.centers[candidates]
                scores = points.new_full(candidates.shape, -10.)
                heatmap = (torch.zeros_like(scores)[..., None], points[..., None, :], valid[..., None])
                return points, scores, valid, heatmap

        inputs = {"edges": [(0, 1)], "patch_masks": torch.tensor([[[True, False], [True, True]]]),
                  "image_masks": torch.ones(1, 2, 2, 2, dtype=torch.bool)}
        labels = [{"status": torch.tensor([VISIBLE, UNKNOWN]), "target_patch": torch.tensor([1, 0]),
                   "target_px": torch.tensor([[100., 100.], [0., 0.]])}]
        config = {"query_chunk": 2, "top_k": 1, "train_queries": 1, "confidence_threshold": .3,
                  "fine_heatmap_sigma_px": 2.5, "fine_heatmap_weight": .25, "confidence_loss_weight": .25}
        encoded = (torch.zeros(1, 2, 2, 4), torch.zeros(1, 2, 1, 2, 2))
        _, losses, supports, stats, _ = matching_objective(
            StubMatcher(), inputs, labels, config, generator=torch.Generator(), encoded=encoded,
        )
        self.assertEqual(supports["teacher"], 1)
        self.assertEqual(float(losses["fine"]), 0.)
        self.assertEqual(stats.training_error_count, 1)
        self.assertAlmostEqual(stats.match_error_px(), 20000**.5, places=4)
        _, _, _, val_stats, _ = matching_objective(StubMatcher(), inputs, labels, config, encoded=encoded)
        self.assertEqual(val_stats.counts["accepted_visible"], 0)
        self.assertEqual(val_stats.report()["match_error_px"], stats.match_error_px())

        self.assertEqual(stats.candidate_window_recall(), 0.)
        self.assertEqual(val_stats.report()["candidate_window_recall"], 0.)
        _, _, supports, stats, _ = matching_objective(
            StubMatcher(), inputs, labels, {**config, "top_k": 2},
            generator=torch.Generator(), encoded=encoded,
        )
        self.assertEqual(supports["teacher"], 0)
        self.assertEqual(stats.candidate_window_recall(), 1.)

    def test_heatmap_supervision_supports_only_valid_bins(self):
        from loss.phase1_objective import local_heatmap_loss

        locations = torch.tensor([[[0.0, 0.0], [0.0, 4.0], [0.0, 8.0]]])
        valid = torch.tensor([[True, True, False]])
        target = torch.tensor([[0.0, 4.0]])
        good = torch.tensor([[0.0, 4.0, -1e4]], requires_grad=True)
        bad = torch.tensor([[4.0, 0.0, -1e4]])
        loss = local_heatmap_loss(good, locations, valid, target, 2.0)
        self.assertLess(float(loss.detach()), float(local_heatmap_loss(bad, locations, valid, target, 2.0)))
        loss.sum().backward()
        self.assertTrue(bool(good.grad.isfinite().all()))
        self.assertEqual(float(good.grad[0, 2]), 0.0)

    def test_ray_mask_and_spatial_top_k(self):
        from model.phase1_matcher import _projected_ray_bias, spatial_topk

        rays = torch.zeros(2, 7, 3)
        rays[0, :2] = torch.tensor(((0, 0, 1), (0, 16, 1)))
        targets = torch.tensor(((0, 7.5), (32, 7.5)))
        torch.testing.assert_close(_projected_ray_bias(rays, targets, 6, 2), torch.tensor([[0., -2.], [0., 0.]]))
        points = patch_centers().float()[:5]
        candidates, mask = spatial_topk(torch.tensor([[9., 8., 6., 7., -1e4]]), points, 2)
        self.assertEqual(candidates.tolist(), [[0, 3]])
        self.assertTrue(bool(mask.all()))


class Phase1ValidationTest(unittest.TestCase):
    def test_geometry_aggregates_metrics_with_observations_in_any_crop(self):
        from scripts import phase1_match

        geometry = [
            {"rpc_cross_medium_px": 2., "height_mae_m": 3., "unobserved": None},
            {"rpc_cross_high_px": 5., "height_mae_m": 5., "unobserved": float("nan")},
            {"rpc_cross_medium_px": 4., "height_mae_m": None},
        ]
        samples = [{"metadata": {"scene": index, "variant": "small", "max_pixel_shift": 3.}}
                   for index in range(len(geometry))]
        outputs = [(0., {}, {}, phase1_match.MatchStatistics(), [], row) for row in geometry]
        config = {"pipeline": "enu", "training_stage": "geometry", "matching": {},
                  "data": {"min_footprint_iou": 0.8}}
        monitor = Mock()
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(phase1_match, "to_device", return_value=(None, None)),
              patch.object(phase1_match, "run_objective", side_effect=outputs),
              patch.object(phase1_match, "memory_report", return_value={})):
            folder = Path(directory)
            metrics = phase1_match.validate(Mock(), samples, config, torch.device("cpu"),
                                            folder, 3, "validation", monitor=monitor,
                                            cursor=24, precision="fp32")
            report = json.loads((folder / "validation_000003.json").read_text())
        expected = {"rpc_cross_medium_px": 3., "rpc_cross_high_px": 5., "height_mae_m": 4.}
        self.assertEqual(metrics["geometry"], expected)
        self.assertEqual(report["geometry"], expected)
        self.assertIsNone(report["samples"][1]["geometry"]["unobserved"])
        monitor.scalars.assert_any_call("validation/geometry", expected, 24)


if __name__ == "__main__":
    unittest.main()
