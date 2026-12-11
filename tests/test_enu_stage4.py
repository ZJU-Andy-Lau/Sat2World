import tempfile
import unittest

import torch

from geometry.enu_rpc import CropCamera
from loss.enu_stage4_objective import photo_objective
from render.enu_gaussian_io import export_field, load_render_export
from render.enu_gaussians import fit_render_camera, given_pinhole, render_gaussians
from test_enu_pipeline import linear_rpc


class Stage4Test(unittest.TestCase):
    def test_camera_controls_and_masked_photometric_loss(self):
        camera = CropCamera(linear_rpc(.2, -.1), torch.eye(3, dtype=torch.float64))
        for mode in ("affine", "rpc"):
            fitted = fit_render_camera(camera, torch.eye(3), (-125., 125.), mode)
            self.assertLess(fitted.fit["fit_p95_px"], 1e-5)
            self.assertLess(float(fitted.depth_axis[2]), 0.)
        rgb = torch.ones(3, 8, 8)
        rgb[:, :, 4:] = 0.
        rendered = {"rgb": rgb, "alpha": torch.ones(8, 8)}
        target = torch.ones_like(rgb)
        mask = torch.ones((8, 8), dtype=torch.bool)
        coverage = mask.clone()
        coverage[:, 4:] = False
        scale = torch.ones(1, 3)
        options = {"min_support": .25, "alpha_floor": .7, "ssim_weight": .2,
                   "coverage_weight": .08, "scale_weight": .005}
        loss, metrics, _, _ = photo_objective(rendered, target, mask, coverage, scale, scale, options)
        self.assertLess(float(loss), 1e-6)
        self.assertEqual(metrics["alpha_coverage"], 1.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat")
    def test_rpc_gaussian_backward_occlusion_and_export(self):
        camera = CropCamera(linear_rpc(0., 0.), torch.eye(3, dtype=torch.float64))
        camera = fit_render_camera(camera, torch.eye(3), (-125., 125.), "rpc")
        field = {name: torch.tensor(value, device="cuda", requires_grad=True) for name, value in {
            "means": [[2., 1., 20.], [2., 1., 0.]], "scales": [[4., 2., 1.], [4., 2., 1.]],
            "quats": [[1., .1, .2, .1], [1., .2, .1, .1]], "alpha": [.9, .8], "rgb": [[1., 0., 0.], [0., 0., 1.]],
        }.items()}
        output = render_gaussians(field, camera, 128, with_surface=True)
        self.assertGreater(float(output["rgb"][0].max()), float(output["rgb"][2].max()))
        loss = output["rgb"][:, :65].square().sum() + output["up"][output["surface_valid"]].mean() * .01
        loss.backward()
        for name, tensor in field.items():
            self.assertTrue(bool(tensor.grad.isfinite().all()), name)
            self.assertGreater(float(tensor.grad.norm()), 0., name)
        with tempfile.TemporaryDirectory() as folder:
            export_field(folder, field, {"enu_origin": [0., 0., 0.]}, camera=camera, side=128)
            loaded, target, metadata = load_render_export(folder, "cuda")
            rt = render_gaussians(loaded, target, metadata["width"], with_surface=True)
            torch.testing.assert_close(rt["rgb"], output["rgb"], rtol=0, atol=0)
            torch.testing.assert_close(rt["up"], output["up"], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat")
    def test_external_pinhole_export_accepts_only_camera_matrices(self):
        K = [[80., 0., 255.5], [0., 80., 255.5], [0., 0., 1.]]
        camera = given_pinhole(K, torch.eye(4))
        field = {name: torch.tensor(data, device="cuda") for name, data in {
            "means": [[0., 0., 5.]], "scales": [[.2, .1, .1]], "quats": [[1., 0., 0., 0.]],
            "alpha": [.9], "rgb": [[.7, .1, .2]],
        }.items()}
        output = render_gaussians(field, camera, 128, with_surface=True)
        self.assertGreater(float(output["alpha"].max()), .3)
        with tempfile.TemporaryDirectory() as folder:
            export_field(folder, field, {}, camera=camera, side=128)
            loaded, reloaded, _ = load_render_export(folder, "cuda")
            again = render_gaussians(loaded, reloaded, 128, with_surface=True)
            torch.testing.assert_close(again["rgb"], output["rgb"], atol=0, rtol=0)
