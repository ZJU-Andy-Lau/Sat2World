"""Coordinate, camera and adapter regression checks for the ENU pipeline."""

import unittest
from unittest.mock import patch

import torch

from geometry.enu_bundle import (adjust_enu, affine_control_grid, affine_displacements, fit_pixel_affine, limit_affine,
                                 observation_terms, pixel_affine, points_in_reference_gauge)
from geometry.enu_rpc import CropCamera, ENUFrame, ENURPC, dense_pixel_grid
from geometry.phase1_geometry import GRID, apply_pixel_transform, patch_centers


def linear_rpc(row_slope, col_slope):
    world_scale = torch.tensor((300., 300., 125.), dtype=torch.float64)
    center = world_scale.new_full((2,), 255.5)
    scale = world_scale.new_full((2,), 200.0)
    fwd = world_scale.new_zeros((2, 2, 20))
    fwd[:, 1, 0] = 1.0
    fwd[0, 0, 1], fwd[1, 0, 2] = 1.5, 1.5
    fwd[:, 0, 3] = world_scale.new_tensor((row_slope, col_slope))*world_scale[2]/scale
    back = world_scale.new_zeros((2, 2, 20))
    back[:, 1, 0] = 1.0
    back[0, 0, 1], back[1, 0, 2] = 2/3, 2/3
    back[:, 0, 3] = -world_scale.new_tensor((row_slope, col_slope))*world_scale[2]/world_scale[:2]
    return ENURPC(torch.zeros_like(world_scale), world_scale, center, scale, fwd, back, -125., 125.)


class ENUGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_geodetic_enu_inverse(self):
        values = torch.tensor([[30.38, -81.62, 9.], [30.386, -81.618, 124.]], dtype=torch.float64)
        frame = ENUFrame.at(values[0])
        world = frame.from_geodetic(values)
        self.assertTrue(torch.equal(world[0], torch.zeros_like(world[0])))
        torch.testing.assert_close(frame.to_geodetic(world), values, atol=1e-8, rtol=0)
        torch.testing.assert_close(torch.linalg.det(frame.rotation), values.new_tensor(1.))

    def test_pixel_affine_commutes_with_crop_conjugation_and_inverts(self):
        points = torch.tensor([[12., 19., 6.], [-32., 41., 27.]], dtype=torch.float64)
        rpc = linear_rpc(.30, -.24)
        transform = points.new_tensor([[1, 0, -83], [0, 1, -127], [0, 0, 1]])
        correction = pixel_affine(points.new_tensor([3., -2., .25, .51, -.13, .45]))
        camera = CropCamera(rpc, transform)
        projected, good = camera.project(points, correction)
        native, _ = rpc.project(points)
        expected = apply_pixel_transform(
            apply_pixel_transform(native, torch.linalg.inv(transform) @ correction @ transform), transform
        )
        torch.testing.assert_close(projected, expected, atol=1e-10, rtol=0)
        initial, control_mask, errors = camera.unproject_at_up(projected, points[:, 2], correction)
        self.assertTrue(bool(good.all() & control_mask.all()))
        torch.testing.assert_close(points, initial, atol=1e-10, rtol=0)
        self.assertLess(float(errors.max()), 1e-9)

    def test_stage_three_rpc_inverse_uses_corrected_pixels_and_implicit_height_gradient(self):
        from model.enu_stage3_reconstruction import unproject_surface

        cam = CropCamera(linear_rpc(.5, -.3), torch.eye(3, dtype=torch.float64))
        matrix = pixel_affine(torch.tensor([3., -2., .1, .3, -.2, .1], dtype=torch.float64))
        point = torch.tensor([[12., 19., 6.], [-32., 41., 27.]], dtype=torch.float64)
        pixel, _ = cam.project(point, matrix)
        u = point[:, 2].clone().requires_grad_()
        actual, good = unproject_surface(cam, pixel, u, matrix)
        self.assertTrue(bool(good.all()))
        torch.testing.assert_close(actual, point[:, :2], atol=1e-8, rtol=0.)
        torch.autograd.gradcheck(lambda z: unproject_surface(cam, pixel, z, matrix)[0], (u,))

    def test_stage_three_multiview_plane_and_empty_support(self):
        from loss.enu_stage3_objective import cross_view_residuals, residual_stats, self_reprojection
        from loss.phase1_labels import UNKNOWN, VISIBLE

        side = 8
        lattice = dense_pixel_grid(side, continuous=True)
        identity = torch.eye(3, dtype=torch.float64)
        cameras = [CropCamera(linear_rpc(.3, -.2), identity),
                   CropCamera(linear_rpc(-.25, .2), identity)]
        corrections = torch.stack((identity, pixel_affine(torch.tensor([3., -2., 0., .2, .3, 0.]))))
        up = lattice.new_full((side**2,), 12.)
        world = torch.stack([cam.unproject_at_up(lattice, up, correction)[0]
                             for cam, correction in zip(cameras, corrections)]).reshape(2, side, side, 3)
        valid = torch.ones(2, side, side, dtype=torch.bool)
        surface = {"points": world, "up": world[..., 2], "valid": valid,
                   "pixels": lattice, "cameras": cameras, "correction": corrections}
        centers = lattice[[27, 28, 35, 36]]
        end, _ = cameras[1].project(world[0].reshape(-1, 3)[[27, 28, 35, 36]], corrections[1])
        labels = [{"target_px": end, "status": torch.full((4,), VISIBLE)}]
        xyz, xyz_ok, px, px_ok, _ = cross_view_residuals(surface, labels, [(0, 1)], centers, 4)
        self.assertTrue(bool(xyz_ok.all() & px_ok.all()))
        self.assertLess(float(xyz.norm(dim=-1).max()), 3e-5)
        self.assertLess(float(px.norm(dim=-1).max()), 3e-5)
        residual, support = self_reprojection(surface, 1)
        self.assertTrue(bool(support.all()))
        self.assertLess(float(residual.abs().max()), 1e-8)
        bad = world.clone()
        bad[0, ..., 2] += 3.
        bad.requires_grad_()
        surface["points"] = bad
        xyz, xyz_ok, px, px_ok, _ = cross_view_residuals(surface, labels, [(0, 1)], centers, 4)
        penalty = residual_stats(xyz, xyz_ok)[0] + residual_stats(px, px_ok)[0]
        penalty.backward()
        self.assertGreater(float(penalty), 0.)
        self.assertGreater(float(bad.grad.abs().sum()), 0.)
        labels[0]["status"].fill_(UNKNOWN)
        xyz, xyz_ok, px, px_ok, _ = cross_view_residuals(surface, labels, [(0, 1)], centers, 4)
        self.assertEqual(float(residual_stats(xyz, xyz_ok)[0] + residual_stats(px, px_ok)[0]), 0.)

    def test_ray_relative_height_uses_valid_layers_from_each_scene(self):
        from model.enu_stage3_reconstruction import ray_height_coordinates

        nominal = torch.tensor([-90., -60., -30., 0., 30., 60., 90.])
        shift, stretch = torch.tensor([4., -4., 1.75]), torch.tensor([1., 1., 1.045])
        up = shift[:, None] + stretch[:, None] * nominal
        rays = torch.zeros(3, 3, 2, 2, 7, 3)
        rays[..., 2] = (up / 200)[:, None, None, None]
        valid = torch.ones(3, 3, 2, 2, 7, dtype=torch.bool)
        valid[2, ..., [0, 3, 6]] = False
        rays[..., 2].masked_fill_(~valid, float("nan"))
        origin, scale = ray_height_coordinates(rays, valid, nominal)
        torch.testing.assert_close(origin, shift, atol=1e-5, rtol=0.)
        torch.testing.assert_close(scale, stretch, atol=1e-6, rtol=0.)
        height = torch.full((3,), 13., requires_grad=True)
        moved = origin + scale * height
        self.assertAlmostEqual(float((moved[0] - moved[1]).detach()), 8., places=5)
        torch.testing.assert_close((moved - shift)/stretch, height, atol=1e-5, rtol=0.)
        moved.sum().backward()
        torch.testing.assert_close(height.grad, stretch)
        valid[..., 1:] = False
        with self.assertRaisesRegex(ValueError, "two increasing valid"):
            ray_height_coordinates(rays, valid, nominal)

    def test_stage_three_batches_equal_view_counts_and_preserves_scene_gradients(self):
        from engine.enu_ddp import ObjectiveForward
        from model.enu_stage3_reconstruction import ENUStage3Reconstructor
        from scripts.phase1_match import run_objective

        class Model(torch.nn.Module):
            encode_surfaces = ENUStage3Reconstructor.encode_surfaces

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.25))
                self.calls = []

            def encode(self, inputs, *, return_local=False):
                images = inputs["images"]
                self.calls.append(tuple(images.shape[:2]))
                tokens = self.weight * images
                return (tokens,) * 4

            def decode_surface(self, _, fine, *, ray_inputs, return_features=False):
                up = (fine + ray_inputs["up_origin"][:, None, None]).flatten(0, 1)
                return up, fine.flatten(0, 1)

        def objective(model, inputs, labels, geometry, cfg, *, encoded, decoded, **kwargs):
            if decoded is None:
                encoded = model.encode(inputs)
                decoded = model.decode_surface(encoded[2], encoded[1], ray_inputs=inputs)
            self.assertEqual(encoded[0].shape[:2], inputs["images"].shape[:2])
            loss = (decoded[0] - geometry["target"]).square().mean()
            return loss, {}, {}, None, [], {}

        scenes = [({"images": torch.full((1, views, 1), 1. + i), "up_origin": torch.tensor([.5 + i])},
                   [], {"geometry": {"target": i}}, None, False, True)
                  for i, views in enumerate((3, 4, 3))]
        cfg = {"training_stage": "geometry", "geometry": {"reconstruct_enu": True}}
        model = Model()
        forward = ObjectiveForward(model, run_objective, cfg)
        with patch("loss.enu_stage3_objective.stage3_objective", side_effect=objective):
            batched = forward(scenes=scenes)
            self.assertEqual(model.calls, [(2, 3), (1, 4)])
            self.assertEqual([entry[-1] for entry in forward.batch_reports], [2, 1, 2])
            batched.mean().backward()
            grad = model.weight.grad.clone()
            model.zero_grad()
            separate = torch.stack([forward(*scene[:5]) for scene in scenes])
            separate.mean().backward()
        torch.testing.assert_close(batched, separate)
        torch.testing.assert_close(grad, model.weight.grad)

    def test_enu_similarity_preserves_projections_and_corrects_inverse_jacobians(self):
        from geometry.enu_similarity import ENUSimilarity, SimilarityCropCamera

        transform = ENUSimilarity(1.05, 12., torch.tensor([10., -8., 3.], dtype=torch.float64))
        identity = torch.eye(3, dtype=torch.float64)
        camera = CropCamera(linear_rpc(.4, -.2), identity)
        moved = SimilarityCropCamera(camera, transform)
        affine = pixel_affine(identity.new_tensor([3., -4., .1, -.2, .3, -.4]))
        xyz = identity.new_tensor([[10., 20., 5.], [-40., -30., -10.]])
        transformed = transform.forward(xyz)
        pixels, old_valid = camera.project(xyz, affine)
        result, new_valid = moved.project(transformed, affine)
        torch.testing.assert_close(pixels, result, atol=1e-9, rtol=0)
        self.assertTrue(bool(old_valid.all() & new_valid.all()))
        up = transformed[:, 2]
        world, valid, _, by_pixel, by_up = moved.unproject_at_up(pixels, up, affine, jacobian=True)
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(world, transformed, atol=1e-9, rtol=0)
        eps = 1e-4
        higher = moved.unproject_at_up(pixels, up+eps, affine)[0][..., :2]
        lower = moved.unproject_at_up(pixels, up-eps, affine)[0][..., :2]
        torch.testing.assert_close((higher-lower)/(2*eps), by_up, atol=1e-8, rtol=0)
        for axis in range(2):
            delta = torch.zeros_like(pixels)
            delta[:, axis] = eps
            higher = moved.unproject_at_up(pixels+delta, up, affine)[0][..., :2]
            lower = moved.unproject_at_up(pixels-delta, up, affine)[0][..., :2]
            torch.testing.assert_close((higher-lower)/(2*eps), by_pixel[..., axis], atol=1e-8, rtol=0)

    def test_enu_similarity_transforms_both_ray_grids_without_changing_pixel_labels(self):
        from dataset.enu_dataset import enu_ray_grid
        from geometry.enu_similarity import ENUSimilarity, augment_enu_coordinates

        identity = torch.eye(3, dtype=torch.float64)
        camera = CropCamera(linear_rpc(.3, -.2), identity)
        transform = ENUSimilarity(.96, -11., identity.new_tensor([12., -2., 4.]))
        levels = identity.new_tensor([-30., 0., 30.])
        ray, valid, _ = enu_ray_grid([camera], levels, 8)
        images = torch.zeros(1, 3, 512, 512)
        xyz = identity.new_tensor([[11., -9., 2.], [0., 0., 0.]])
        keep = torch.tensor([True, False])
        labels = [{"world_enu_m": xyz, "target_patch": torch.tensor([12, -1]),
                   "target_px": identity.new_tensor([[10., 15.], [0., 0.]])}]
        sample = {"inputs": {"images": images, "raymap": ray, "ray_valid": valid,
                             "fine_raymap": ray, "fine_ray_valid": valid}, "labels": labels, "metadata": {},
                  "geometry": {"dense": {"enu_m": xyz, "valid": keep}, "cameras": [camera],
                               "target_affines": identity[None]}}
        new = augment_enu_coordinates(sample, transform)
        u = levels*transform.scale + transform.translation[2]
        expected, expected_valid, _ = enu_ray_grid(new["geometry"]["cameras"], u, 8)
        for key, mask in (("raymap", "ray_valid"), ("fine_raymap", "fine_ray_valid")):
            torch.testing.assert_close(new["inputs"][key], expected, atol=2e-7, rtol=1e-6)
            torch.testing.assert_close(new["inputs"][mask], expected_valid)
        self.assertIs(new["inputs"]["images"], images)
        self.assertIs(new["labels"][0]["target_px"], labels[0]["target_px"])
        self.assertIs(new["geometry"]["target_affines"], sample["geometry"]["target_affines"])
        for points in (new["geometry"]["dense"]["enu_m"], new["labels"][0]["world_enu_m"]):
            torch.testing.assert_close(transform.inverse(points[keep]), xyz[keep], atol=1e-10, rtol=0)
            self.assertEqual(int(points[~keep].count_nonzero()), 0)

    def test_stage_two_dense_centers_and_affine_corner_limits(self):
        grid = dense_pixel_grid(128, continuous=True).reshape(128, 128, 2)
        torch.testing.assert_close(grid[0, 0], grid.new_tensor((1.5, 1.5)))
        torch.testing.assert_close(grid[-1, -1], grid.new_tensor((509.5, 509.5)))
        torch.testing.assert_close(grid[0, 1]-grid[0, 0], grid.new_tensor((0., 4.)))
        params = grid.new_tensor([[0., 0., 0., 0., 0., 0.], [7., -2., 4., 0., .2, -2.]], requires_grad=True)
        limited = limit_affine(params, 6.0)
        shift = affine_displacements(pixel_affine(limited), side=2).norm(dim=-1).amax(-1)
        torch.testing.assert_close(shift, grid.new_tensor((0., 6.)))
        check = pixel_affine(limited) @ torch.linalg.inv(pixel_affine(limited))
        torch.testing.assert_close(check, torch.eye(3, dtype=grid.dtype).expand_as(check))
        limited.sum().backward()
        self.assertTrue(bool(params.grad.isfinite().all()))

    def test_online_affines_redraw_all_views_and_keep_camera_ray_and_truth_aligned(self):
        from dataset.enu_dataset import augment_enu_training_sample

        identity = torch.eye(3, dtype=torch.float64)
        cameras = [CropCamera(linear_rpc(*slopes), identity) for slopes in ((.05, -.17), (.45, -.24), (-.48, .35))]
        images, labels, dense = torch.zeros(3, 3, 1, 1), [], torch.zeros(3, 1, 1, 3)
        base = {"metadata": {"scene": 3, "crop_index": 2}, "inputs": {"images": images}, "labels": labels,
                "geometry": {"cameras": cameras, "crop_transforms": [identity]*3, "dense": dense}}
        options = {"ray_up_m": [-90., -60., -30., 0., 30., 60., 90.], "min_ray_valid": .995}

        def draw(cursor):
            return augment_enu_training_sample(base, options, (2., 5.), seed=1473, cursor=cursor)

        first, repeat, later = draw(2), draw(2), draw(27)
        self.assertEqual(first["metadata"], repeat["metadata"])
        torch.testing.assert_close(first["inputs"]["raymap"], repeat["inputs"]["raymap"], rtol=0, atol=0)
        self.assertTrue(bool((first["inputs"]["raymap"]-later["inputs"]["raymap"]).flatten(1).abs().amax(-1).gt(0).all()))
        self.assertNotIn("raymap", base["inputs"])
        self.assertNotIn("target_affines", base["geometry"])
        for sample in (first, later):
            matrices = identity.new_tensor(sample["metadata"]["input_forward_affines"])
            extent = affine_displacements(matrices, side=2).norm(dim=-1).amax(-1)
            self.assertTrue(bool(((2 <= extent) & (extent <= 5)).all()))
            torch.testing.assert_close(extent, identity.new_tensor(sample["metadata"]["view_pixel_shifts_px"]))
            torch.testing.assert_close(sample["geometry"]["target_affines"] @ matrices, identity.expand_as(matrices))
            self.assertIs(sample["inputs"]["images"], images)
            self.assertIs(sample["labels"], labels)
            self.assertIs(sample["geometry"]["dense"], dense)
            for index, camera in enumerate(sample["geometry"]["cameras"]):
                torch.testing.assert_close(camera.full_to_crop, matrices[index])
                ray = sample["inputs"]["raymap"][index, 12, 15, 3].double()*200
                pixel, valid = camera.project(ray)
                self.assertTrue(bool(valid))
                torch.testing.assert_close(pixel, patch_centers()[12*GRID+15], atol=3e-5, rtol=0)

    def test_clean_reference_online_draws_preserve_reference_rays_and_enu_truth(self):
        from dataset.enu_dataset import augment_enu_training_sample

        identity = torch.eye(3, dtype=torch.float64)
        cameras = [CropCamera(linear_rpc(.05, -.17), identity)]*3
        truth = torch.tensor([12., -10., 4.], dtype=torch.float64)
        base = {"metadata": {"scene": 3, "crop_index": 2}, "inputs": {}, "labels": [],
                "geometry": {"cameras": cameras, "crop_transforms": [identity]*3, "dense": truth}}
        options = {"ray_up_m": [-90., -60., -30., 0., 30., 60., 90.], "min_ray_valid": .995}

        first, later = [augment_enu_training_sample(base, options, (2., 5.), seed=1473,
                                                   cursor=cursor, clean_reference=True)
                        for cursor in (2, 27)]
        torch.testing.assert_close(first["inputs"]["raymap"][0], later["inputs"]["raymap"][0], rtol=0, atol=0)
        self.assertTrue(bool((first["inputs"]["raymap"][1:]-later["inputs"]["raymap"][1:]).flatten(1).abs()
                             .amax(-1).gt(0).all()))
        for sample in (first, later):
            self.assertIs(sample["geometry"]["dense"], truth)
            matrices = identity.new_tensor(sample["metadata"]["input_forward_affines"])
            targets = sample["geometry"]["target_affines"]
            torch.testing.assert_close(matrices[0], identity, rtol=0, atol=0)
            torch.testing.assert_close(targets[0], identity, rtol=0, atol=0)
            shifts = affine_displacements(matrices, side=2).norm(dim=-1).amax(-1)
            self.assertEqual(float(shifts[0]), 0.)
            self.assertTrue(bool(((2 <= shifts[1:]) & (shifts[1:] <= 5)).all()))
            for i, camera in enumerate(sample["geometry"]["cameras"]):
                expected, _ = cameras[i].project(truth)
                corrected, _ = camera.project(truth, targets[i])
                torch.testing.assert_close(corrected, expected, rtol=0, atol=1e-9)

    def test_absolute_affine_supervision_equals_transformed_grid_point_error(self):
        vectors = torch.tensor([[1., -.2, .3, .12, -.4, .1], [.1, 2., .1, -.5, .15, .42]],
                               dtype=torch.float64)
        predicted, truth = pixel_affine(vectors)
        grid = affine_control_grid(predicted)
        self.assertEqual(grid.shape, (25, 2))
        expected = apply_pixel_transform(grid, predicted)-apply_pixel_transform(grid, truth)
        actual = affine_displacements(predicted)-affine_displacements(truth)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_stage_two_affine_preview_legend_and_arrows_agree(self):
        from PIL import ImageColor
        from engine.stage2_tensorboard import FINAL, HEAD, TRUTH, affine_panel

        images = torch.zeros(2, 3, 512, 512)
        sample = {"inputs": {"images": images}, "metadata": {"view_ids": [0, 1]}}
        matrices = {}
        for key, translation in (("correction_truth_crop", (0., 3.)), ("correction_head_crop", (3., 0.)),
                                 ("correction_crop", (0., -3.))):
            matrices[key] = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
            matrices[key][1, :2, 2] = matrices[key].new_tensor(translation)
        rgb = affine_panel(sample, matrices)
        self.assertEqual(tuple(rgb[179, 400]), ImageColor.getrgb(TRUTH))
        self.assertEqual(tuple(rgb[186, 393]), ImageColor.getrgb(HEAD))
        self.assertEqual(tuple(rgb[179, 386]), ImageColor.getrgb(FINAL))

    def test_stage_two_held_out_tracks_reject_a_biased_fit(self):
        axes = torch.linspace(-100, 100, 6, dtype=torch.float64)
        east, north = torch.meshgrid(axes, axes, indexing="ij")
        points = torch.stack((east.flatten(), north.flatten(), east.flatten()*north.flatten()/400.), -1)
        cameras = [CropCamera(linear_rpc(*slopes), torch.eye(3, dtype=torch.float64))
                   for slopes in ((.05, -.17), (.45, -.24), (-.48, .35))]
        initial = points.new_zeros((len(cameras), 6))
        biased = initial.clone()
        biased[1:, 0] = 2.
        stable = torch.stack([c.project(points)[0] for c in cameras])
        slipped = torch.stack([c.project(points, a)[0] for c, a in zip(cameras, pixel_affine(biased))])
        holdout = (torch.arange(len(points))%4 == 0).expand(len(cameras), -1)
        observed = torch.where(holdout[..., None], stable, slipped)
        config = {"damping": .05, "affine_prior": .02, "point_prior": .05, "max_step_px": 4.,
                  "max_step_m": 12., "bundle_delta_limit_px": .5}
        fitted, _, _, _, _, steps = adjust_enu(cameras, initial, points, observed, ~holdout, (~holdout).float(), config)
        self.assertTrue(any(step["accepted"] for step in steps))
        self.assertGreater(float(fitted.norm()), .5)
        safe, stable_points, _, _, _, steps = adjust_enu(
            cameras, initial, points, observed, ~holdout, (~holdout).float(), config, validation_observed=holdout,
        )
        self.assertEqual([step["reason"] for step in steps], ["holdout_rejected", "holdout_rejected"])
        torch.testing.assert_close(safe, initial)
        torch.testing.assert_close(stable_points, points)

    def test_relative_targets_follow_the_perturbed_reference_rpc(self):
        from dataclasses import replace

        identity = torch.eye(3, dtype=torch.float64)
        axes = torch.linspace(-100, 100, 6, dtype=torch.float64)
        east, north = torch.meshgrid(axes, axes, indexing="ij")
        world = torch.stack((east.flatten(), north.flatten(), (east*north/400.).flatten()), -1)
        reference_rpc = linear_rpc(.05, -.17)
        other_rpc = replace(linear_rpc(.45, -.24), image_scale=world.new_tensor([240., 160.]))
        clean_reference = CropCamera(reference_rpc, identity)
        clean_other = CropCamera(other_rpc, identity)
        f0 = pixel_affine(world.new_tensor([3., -2., 0., 0., 0., 0.]))
        f1 = pixel_affine(world.new_tensor([-2., 1., .2, -.1, .5, .1]))
        initial_reference = CropCamera(reference_rpc, f0)
        other = CropCamera(other_rpc, f1)
        gauge, usable = points_in_reference_gauge(clean_reference, initial_reference, world)
        self.assertTrue(bool(usable.all()))
        torch.testing.assert_close(gauge[:, 2], world[:, 2], rtol=0, atol=0)
        intended_reference, _ = clean_reference.project(world)
        seen_reference, _ = initial_reference.project(gauge)
        torch.testing.assert_close(seen_reference, intended_reference, rtol=0, atol=1e-9)
        raw, _ = other.project(gauge)
        observed, _ = clean_other.project(world)
        relative = fit_pixel_affine(raw, observed)
        corrected, _ = other.project(gauge, relative)
        torch.testing.assert_close(corrected, observed, rtol=0, atol=1e-9)
        for naive in (torch.linalg.inv(f1), f0 @ torch.linalg.inv(f1)):
            bad, _ = other.project(gauge, naive)
            self.assertGreater(float((bad-observed).norm(dim=-1).mean()), .1)
        degenerate = raw[:1].expand(4, 2)
        self.assertIsNone(fit_pixel_affine(degenerate, observed[:4]))

    def test_merging_scene_roots_preserves_both_colliding_scene_ids(self):
        from pathlib import Path
        from unittest.mock import patch

        from dataset.enu_epoch_dataset import _merge_training_scenes
        from dataset.io import SceneRecord, ViewRecord

        def scene(root, index):
            file = f"{root}/scene_{index}.tif"
            return SceneRecord(index, [ViewRecord(index, 0, file, file, file, (512, 512))])

        primary = [scene("/training", 0), scene("/training", 10)]
        extra = [scene("/validation", 0), scene("/validation", 1)]
        with patch("dataset.enu_epoch_dataset.scan_dataset_root", side_effect=(primary, extra)):
            merged, sources = _merge_training_scenes(Path("/training"), Path("/validation"))
        self.assertEqual(len(merged), 4)
        self.assertEqual(len({s.scene_id for s in merged}), 4)
        self.assertEqual([s["source_scene"] for s in sources], [0, 10, 0, 1])
        self.assertEqual([s["root"] for s in sources], ["/training"]*2+["/validation"]*2)
        self.assertTrue(all(s.scene_id == s.views[0].scene_id for s in merged))
        self.assertEqual(extra[0].scene_id, 0)

    def test_crop_ground_height_uses_valid_low_heights_and_applies_datum_offset(self):
        from dataset.enu_epoch_dataset import _ground_height
        from dataset.phase1_dataset import UnusableCrop

        surface = torch.tensor([[-9999., 12., 12., 12., 14., 30., 42., float("nan")]])
        valid = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1]])
        estimate, support = _ground_height(surface, valid, .20, elevation_offset=1.25)
        self.assertEqual(support, 6)
        self.assertEqual(estimate, 13.25)
        with self.assertRaises(UnusableCrop):
            _ground_height(surface, torch.zeros_like(valid), .20, elevation_offset=0.)

    def test_joint_footprint_iou_is_stricter_than_all_pairwise_checks(self):
        from itertools import combinations

        from shapely.geometry import box
        from dataset.enu_epoch_dataset import footprint_iou

        footprints = [box(0., 0., 10., 10.), box(.6, 0., 10.6, 10.), box(.3, .6, 10.3, 10.6)]
        self.assertTrue(all(footprint_iou(pair) > .8 for pair in combinations(footprints, 2)))
        self.assertAlmostEqual(footprint_iou(footprints), 9.4**2/112., places=12)
        self.assertLess(footprint_iou(footprints), .8)

    def test_reference_dsm_windows_reuse_raster_without_changing_values(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import numpy as np

        try:
            import rasterio
        except ImportError:
            self.skipTest("rasterio is unavailable")

        from dataset.io import height_tif_handles, read_height_tif

        with TemporaryDirectory() as folder:
            path = Path(folder) / "reference.tif"
            values = np.arange(24 * 24, dtype=np.float32).reshape(24, 24)
            values[2, 2], values[5, 9] = -9999., np.nan
            with rasterio.open(path, "w", driver="GTiff", width=24, height=24, count=1, dtype="float32",
                               transform=rasterio.transform.from_origin(5, 10, 1, 1), nodata=-9999.) as dataset:
                dataset.write(values, 1)
            windows = ((0, 0, 10, 10), (2, 3, 10, 10), (0, 0, 10, 10))
            expected = [read_height_tif(path, window=window) for window in windows]

            with patch.object(rasterio, "open", wraps=rasterio.open) as open_raster:
                with height_tif_handles() as open_height:
                    handle = open_height(path)
                    actual = [read_height_tif(path, window=window, raster=open_height(path)) for window in windows]
                    open_raster.assert_called_once_with(path)
                self.assertTrue(handle.closed)
            for reference, cached in zip(expected, actual, strict=True):
                for old, new in zip(reference, cached, strict=True):
                    torch.testing.assert_close(old, new, rtol=0, atol=0)

    def test_compact_cpu_rpc_jacobian_matches_explicit_cubic_derivatives(self):
        from geometry.enu_rpc import _basis, _evaluate

        generator = torch.Generator().manual_seed(194)
        xyz = torch.randn((13, 5, 3), dtype=torch.double, generator=generator)
        coef = .01 * torch.randn((2, 2, 20), dtype=torch.double, generator=generator)
        coef[:, 1, 0] += 1
        value, valid, jacobian = _evaluate(xyz, coef, derivatives=True)
        basis, gradient = _basis(xyz, derivatives=True)
        num, den = coef.unbind(1)
        divisor = basis @ den.T
        expected = (basis @ num.T) / divisor
        self.assertTrue(valid.all())
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(jacobian, (num @ gradient - expected[..., None] * (den @ gradient))
                                   / divisor[..., None], rtol=1e-12, atol=1e-12)

    def test_guided_crop_skips_incompatible_views_at_same_reference_height(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from shapely.geometry import box
        from dataset import enu_epoch_dataset as crops

        # Two families of incompatible footprints. Each has exactly four compatible views.
        candidates = [SimpleNamespace(view_id=i, full_hw=(800, 800)) for i in range(8)]
        regions = {v.view_id: box(0, 0, 1, 1) for v in candidates}
        sampler = crops.EpochENUSampler.__new__(crops.EpochENUSampler)
        sampler.config = {"min_footprint_iou": .8, "crop_jitter_px": 16}
        window = (144, 144, 512, 512)
        ground = Mock(return_value=(SimpleNamespace(origin=torch.zeros(3)), 42., 1000))

        def shape(view, crop, _frame):
            r, c, h, w = crop
            scale = 1 + (view.view_id % 2)
            return box(c * scale, r, (c + w) * scale, r + h)

        with patch.object(crops, "_window_at_anchor", return_value=window), patch.object(
            crops, "_footprint", side_effect=shape
        ), patch.object(sampler, "_finish_crop", side_effect=lambda *args: args):
            def draw():
                result = sampler._guided_crop(None, candidates, regions, 40., [4], 3, [42, 13], ground)
                views, windows, actual, radius, bound = result[6:11]
                self.assertEqual(windows[0], window)
                self.assertEqual(len({v.view_id for v in views}), 4)
                self.assertEqual(len({v.view_id % 2 for v in views}), 1)
                self.assertGreater(radius, 0)
                self.assertGreaterEqual(min(actual, bound), .8)
                return [v.view_id for v in views], windows
            self.assertEqual(draw(), draw())
            self.assertEqual(ground.call_count, 2)

    def test_crop_origin_ranges_guarantee_joint_overlap_for_every_integer_window(self):
        from itertools import product
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np
        from shapely.geometry import box

        from dataset.enu_epoch_dataset import _sample_overlapping_windows, footprint_iou

        views = [SimpleNamespace(full_hw=(600, 600)) for _ in range(3)]
        window = (32, 32, 512, 512)
        frame = SimpleNamespace(origin=torch.zeros(3))

        def footprint(_view, crop, _frame):
            top, left, height, width = crop
            return box(left, top, left + width, top + height)

        threshold = .96
        with patch("dataset.enu_epoch_dataset._window_at_anchor", return_value=window), patch(
                "dataset.enu_epoch_dataset._footprint", side_effect=footprint):
            selected, actual, radius, bound = _sample_overlapping_windows(
                views, window, frame, 32, threshold, np.random.default_rng(1473),
            )
        self.assertEqual(radius, 2)
        self.assertGreaterEqual(bound, threshold)
        self.assertGreaterEqual(actual, bound)
        self.assertEqual(selected[0], window)
        candidate_coords = range(32 - radius, 33 + radius)
        candidates = [footprint(None, (r, c, 512, 512), None) for r, c in product(candidate_coords, repeat=2)]
        reference = footprint(None, window, None)
        for a, b in product(candidates, repeat=2):
            self.assertGreaterEqual(footprint_iou([reference, a, b]), bound)

    def test_crop_rpc_matches_local_pixels_for_nonzero_original_window(self):
        from unittest.mock import patch

        from geometry.enu_rpc import fit_enu_rpc

        origin = (510, 623)
        config = {"grid": 9, "levels": 7, "up_range_m": [-125, 125],
                  "limits_px": {"p95_px": .05, "p99_px": .1, "max_px": .25}}

        def synthetic_at_up(rpc, frame, full, up):
            row, col = (full-full.new_tensor(origin)).unbind(-1)
            enu = torch.stack((.55*row-100+up*.09, .61*col-110-up*.12, up), -1)
            return enu, torch.ones_like(up, dtype=torch.bool)

        with patch("geometry.enu_rpc.legacy_at_up", side_effect=synthetic_at_up):
            camera, _ = fit_enu_rpc(None, None, (512, 512), config, pixel_origin=origin)
        pixels = torch.tensor([[10., 32.], [315., 153.]], dtype=torch.float64)
        up = pixels.new_tensor([1., 42.])
        truth, _ = synthetic_at_up(None, None, pixels+pixels.new_tensor(origin), up)
        estimated, valid = camera.project(truth)
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(estimated, pixels, rtol=0, atol=1e-6)

        perturbation = pixel_affine(pixels.new_tensor([5., -4., 1.2, -.6, .8, .2]))
        with patch("geometry.enu_rpc.legacy_at_up", side_effect=synthetic_at_up):
            observed, report = fit_enu_rpc(None, None, (512, 512), config, pixel_origin=origin,
                                           pixel_affine=perturbation)
        measured, valid = observed.project(truth)
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(measured, apply_pixel_transform(pixels, perturbation), rtol=0, atol=1e-6)
        self.assertLess(report["max_px"], 1e-6)

    def test_analytic_enu_bundle_jacobians(self):
        points = torch.tensor([[12., 19., 6.], [-32., 41., 27.]], dtype=torch.float64)
        params = points.new_tensor([[3., -2., .25, .51, -.13, .45]])
        camera = CropCamera(linear_rpc(.30, -.24), torch.eye(3, dtype=torch.float64))
        observation, _ = camera.project(points, pixel_affine(params[0]))
        obs = observation[None]
        valid = torch.ones(1, len(points), dtype=torch.bool)
        _, camera_j, point_j, _, _ = observation_terms([camera], params, points, obs, valid)
        step = 1e-4

        def residual(a, x):
            return observation_terms([camera], a, x, obs, valid)[0][0]

        for i, direction in enumerate(torch.eye(6, dtype=points.dtype)):
            approx = (residual(params+step*direction, points)-residual(params-step*direction, points))/(2*step)
            torch.testing.assert_close(camera_j[0, :, :, i], approx, atol=1e-8, rtol=0)
        for i, direction in enumerate(torch.eye(3, dtype=points.dtype)):
            approx = (residual(params, points+step*direction)-residual(params, points-step*direction))/(2*step)
            torch.testing.assert_close(point_j[0, :, :, i], approx, atol=1e-8, rtol=0)

    def test_missing_tracks_preserve_camera_and_point_initialization(self):
        points = torch.tensor([[10., 20., 5.]]*5, dtype=torch.float64)
        params = points.new_zeros((2, 6))
        observations = points.new_full((2, 5, 2), float("nan"))
        observed = torch.zeros(2, 5, dtype=torch.bool)
        cameras = [CropCamera(linear_rpc(*pair), torch.eye(3, dtype=torch.float64))
                   for pair in ((.05, -.17), (.45, -.24))]
        a, x, before, after, valid, events = adjust_enu(
            cameras, params, points, observations, observed, observed.float(), {},
        )
        self.assertTrue(torch.equal(a, params) and torch.equal(x, points))
        self.assertTrue(bool(before.isfinite().all() & after.isfinite().all()))
        self.assertFalse(bool(valid.any()))
        self.assertTrue(all(event["reason"] == "insufficient_parallax" for event in events))

    def test_known_correspondence_joint_update_and_gradients(self):
        axes = torch.linspace(-100, 100, 6, dtype=torch.float64)
        e, n = torch.meshgrid(axes, axes, indexing="ij")
        enu = torch.stack((e.flatten(), n.flatten(), (e*n/400).flatten()), -1)
        known = enu.new_tensor([[1.2, -.9, .1, -.2, .1, .1], [2, -2, 0, .4, -.2, .2], [-2, 1.2, -.3, .4, -.1, .1]])
        cameras = [CropCamera(linear_rpc(*slopes), torch.eye(3, dtype=torch.float64))
                   for slopes in ((.05, -.17), (.45, -.24), (-.48, .35))]
        observations = torch.stack([camera.project(enu, affine)[0]
                                    for camera, affine in zip(cameras, pixel_affine(known))])
        initial = (enu + enu.new_tensor((1.0, -0.8, 2.0))).requires_grad_()
        params = torch.cat((known[:1], torch.zeros_like(known[1:]))).requires_grad_()
        observed = torch.ones_like(observations[..., 0], dtype=torch.bool)
        result, points, before, after, _, steps = adjust_enu(
            cameras, params, initial, observations, observed, observed.float(),
            {"damping": .05, "affine_prior": .02, "point_prior": .05, "max_step_px": 4., "max_step_m": 12.},
        )
        self.assertEqual(sum(entry["accepted"] for entry in steps), 2)
        torch.testing.assert_close(result[0], params[0], rtol=0, atol=0)
        self.assertLess(float(after.detach().norm()), 0.2*float(before.detach().norm()))
        self.assertLess(float((enu-points.detach()).norm()), float((enu-initial.detach()).norm()))
        self.assertLess(float((known-result.detach()).norm()), float(known.norm()))
        (points.square().mean()+result.square().mean()).backward()
        for grad in (params.grad, initial.grad):
            self.assertTrue(bool(grad.isfinite().all()))
            self.assertGreater(float(grad.norm()), 0.0)


class ENUModelTest(unittest.TestCase):
    def test_lora_preserves_fused_k_bias_and_initial_output(self):
        from third_party.vggt_omega.models.layers.attention import LinearKMaskedBias
        from model.enu_matcher import LoRALinear

        torch.manual_seed(5)
        baseline = LinearKMaskedBias(16, 48).requires_grad_(False)
        adapted = LoRALinear(baseline, rank=8, alpha=16, dropout=0)
        value = torch.rand(5, 16)
        torch.testing.assert_close(adapted(value), baseline(value), atol=0, rtol=0)
        adapted(value).square().mean().backward()
        self.assertGreater(float(adapted.lora_b.grad.norm()), 0.0)
        self.assertIsNone(baseline.weight.grad)

    def test_reference_role_is_added_only_to_the_first_camera_token(self):
        from model.enu_matcher import ENUMatcher

        class FakeOmega(torch.nn.Module):
            patch_token_start = 1

            def forward(self, images, patch, camera):
                self.received = camera
                return {23: camera[:, :, None, :].expand(-1, -1, 2, -1)}

        matcher = ENUMatcher.__new__(ENUMatcher)
        torch.nn.Module.__init__(matcher)
        matcher.omega = FakeOmega()
        matcher.geometry_enabled = False
        matcher.reference_camera_embedding = torch.nn.Parameter(torch.tensor([.1, -.2]))
        matcher.descriptor = torch.nn.Identity()
        matcher.fine_rgb = torch.nn.Identity()
        cameras = matcher.encode({"images": torch.zeros(2, 3, 3, 1, 1)})[3]
        torch.testing.assert_close(cameras[:, 0], matcher.reference_camera_embedding.expand(2, 2))
        self.assertEqual(torch.count_nonzero(cameras[:, 1:]).item(), 0)
        cameras[:, 0].sum().backward()
        self.assertGreater(float(matcher.reference_camera_embedding.grad.norm()), 0.)

    def test_effective_reference_is_identity_and_raw_output_has_regularization_gradient(self):
        from model.enu_reconstruction import ENUReconstructor

        matcher = ENUReconstructor.__new__(ENUReconstructor)
        torch.nn.Module.__init__(matcher)
        matcher.affine_head = torch.nn.Linear(8, 6)
        matcher.affine_parameter_limit = 16.
        matcher.affine_limit = 16.
        matcher.correct_reference = False
        with torch.no_grad():
            matcher.affine_head.bias.fill_(.04)
        effective, reference_raw = matcher.predict_affines(torch.zeros(3, 3), torch.zeros(3, 5),
                                                           return_raw_reference=True)
        torch.testing.assert_close(pixel_affine(effective[0]), torch.eye(3, dtype=torch.float64), rtol=0, atol=0)
        offset = affine_displacements(pixel_affine(reference_raw))
        loss = torch.nn.functional.smooth_l1_loss(offset, torch.zeros_like(offset), beta=.5)
        loss.backward()
        self.assertGreater(float(matcher.affine_head.bias.grad.norm()), 0.)

    def test_masked_camera_pool_is_ordered_and_per_view(self):
        from model.enu_matcher import ENUMatcher

        matcher = ENUMatcher.__new__(ENUMatcher)
        torch.nn.Module.__init__(matcher)
        matcher.camera_pool = "regions"
        matcher.ray_encoder = torch.nn.Linear(21, 128, bias=False)
        matcher.patch_geometry = torch.nn.Linear(128, 1024, bias=False)
        matcher.camera_geometry = torch.nn.Identity()
        with torch.no_grad():
            matcher.ray_encoder.weight.fill_(1)
        ray = torch.zeros(1, 3, 32, 32, 7, 3)
        ray[0, 0, :8, :8] = 1
        ray[0, 1, :8, 8:16] = 2
        ray[0, 2] = float("nan")
        layers = torch.ones(1, 3, 32, 32, 7, dtype=torch.bool)
        layers[:, 2] = False
        mask = torch.ones(1, 3, 1024, dtype=torch.bool)
        patch, camera = matcher.geometry_residuals(ray, layers, mask)
        self.assertEqual(tuple(patch.shape), (1, 3, 1024, 1024))
        pooled = camera.view(1, 3, 16, 128)
        self.assertEqual(float(pooled[0, 0, 0, 0].detach()), 21.)
        self.assertEqual(float(pooled[0, 1, 1, 0].detach()), 42.)
        self.assertEqual(torch.count_nonzero(pooled[0, 2]).item(), 0)
        self.assertEqual(torch.count_nonzero(pooled[0, 1, 0]).item(), 0)


if __name__ == "__main__":
    unittest.main()
