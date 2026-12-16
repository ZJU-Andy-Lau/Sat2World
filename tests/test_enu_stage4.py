import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from shapely.geometry import box
import torch

from dataset.enu_stage4_dataset import Stage4Sampler, _coverage
from dataset.io import SceneRecord, ViewRecord, _scene_index_path, _scenes_to_manifest_dict
from engine.phase1_tensorboard import Stage4TensorBoard
from engine.stage4_selection import select_render_checkpoint
from geometry.enu_rpc import CropCamera
from geometry.enu_similarity import ENUSimilarity, SimilarityCropCamera
from geometry.phase1_geometry import GRID, SIZE
from loss.enu_stage4_objective import photo_objective, single_source_objective
from model.enu_stage4_gaussians import (ENUGaussianModel, LocalGaussianDecoder, MultiviewGaussianDecoder,
                                       gaussian_opacity, gaussian_rgb, scale_render_gradient)
from model.enu_gaussian_footprint import footprint_opacity_factor, rotate_about_up, source_footprints
from model.enu_stage3_reconstruction import ENUStage3Reconstructor
from render.enu_gaussian_io import export_field, load_render_export
from render.enu_gaussians import UnusableRender, fit_render_camera, given_pinhole, low_angle_camera, render_gaussians
from render.rpc_gaussian_renderer import cov3d_from_scale_rotation
from scripts.stage4_3dgs import _stage4_data, clip_training_gradients, load_config, parse_args
from test_enu_pipeline import linear_rpc


class Stage4Test(unittest.TestCase):
    def test_gaussian_head_only_uses_existing_frozen_mode(self):
        command = ["stage4_3dgs", "--data-root", "data", "--work-dir", "run"]
        with patch("sys.argv", command):
            self.assertIsNone(parse_args().mode)
        with patch("sys.argv", [*command, "--gaussian-head-only"]):
            self.assertEqual(parse_args().mode, "frozen")
        with patch("sys.argv", [*command, "--mode", "frozen"]):
            self.assertEqual(parse_args().mode, "frozen")

    def test_guided_resume_only_allows_the_explicit_sampler_change(self):
        from scripts.stage4_3dgs import _validate_training_source
        cfg = {"model": {}, "geometry": {}, "data": dict(fine_ray_grid=64, ray_up_m=[0], fit={}),
               "stage4": {"mode": "frozen"}, "train": {"accumulate_steps": 8}}
        identity = {"weight_sha256": "omega", "omega_commit": "revision", "data_manifest_sha256": "dataset"}
        state = {"phase": "enu_stage4_gaussians_v1", "config": deepcopy(cfg), "immutable": identity}
        cfg["stage4"]["guided_crops"] = True
        self.assertTrue(_validate_training_source(state, cfg, identity, True, True))
        with self.assertRaises(ValueError):
            _validate_training_source(state, cfg, {**identity, "data_manifest_sha256": "other"}, True, True)
        cfg["train"]["accumulate_steps"] = 4
        with self.assertRaises(ValueError):
            _validate_training_source(state, cfg, identity, True, True)
        cfg["train"]["accumulate_steps"] = 8
        state["config"]["stage4"]["guided_crops"] = True
        del cfg["stage4"]["guided_crops"]
        self.assertFalse(_validate_training_source(state, cfg, identity, True, False))
        self.assertTrue(cfg["stage4"]["guided_crops"])

    def test_tensorboard_keeps_only_primary_stage_four_scalars(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        with tempfile.TemporaryDirectory() as folder:
            with Stage4TensorBoard(Path(folder), {"max_visual_points": 4}, 0) as writer:
                metrics = dict(affine_error_px=1.2, height_error_m=2.1, xy_error_m=.5, match_error_px=4.1,
                               render_loss=.15, psnr=20., total_loss=10.)
                writer.scalars("train", metrics, 1)
                writer.scalars_many({"train/update/error": {**metrics, "match_error_px": 4.5},
                                     "train/update/3dgs": {"render_loss": .14, "psnr": 21.},
                                     "train/update/runtime": {"wall_seconds": 2.},
                                     "train/epoch/errors": metrics}, 2)
                writer.scalars("validation", metrics, 2)
                writer.scalars("validation/selection", {"accepted": 1}, 2)
                writer.scalars("matches", {"epoch": 1}, 2)
                writer.writer.add_image("train/render/rgb", torch.rand(3, 8, 8), 2)

            events = EventAccumulator(str(writer.path)).Reload()
            tags = events.Tags()
            expected = {"affine_error_px", "height_error_m", "xy_error_m", "match_error_px", "render_loss"}
            self.assertEqual(set(tags["scalars"]), {f"{split}/{key}" for split in ("train", "validation")
                                                     for key in expected})
            self.assertAlmostEqual(events.Scalars("train/match_error_px")[-1].value, 4.5)
            self.assertIn("train/render/rgb", tags["images"])

    def test_sparse_geometry_logging_uses_the_original_reference_and_height_support(self):
        from loss.enu_stage4_objective import geometry_metrics
        from scripts.stage4_3dgs import _distributed_errors

        correction = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
        truth = correction.clone()
        truth[1, 0, 2] = 4
        valid = torch.ones((2, 1, 1), dtype=torch.bool)
        surface = {"correction": correction, "points": torch.zeros(2, 1, 1, 3),
                   "up": torch.tensor([[[2.]], [[4.]]]), "image_valid": valid,
                   "valid": torch.tensor([[[True]], [[False]]])}
        sample = {"geometry": {"target_affines": truth,
                               "dense": {"enu_m": torch.zeros_like(surface["points"]), "valid": valid}}}
        metrics = geometry_metrics(surface, sample, training_metrics=True)
        errors = _distributed_errors({}, None, {"gaussians": metrics})
        self.assertEqual(errors["affine_error_px"], 4.)
        self.assertEqual(errors["affine_identity_px"], 4.)
        self.assertEqual(errors["height_error_m"], 3.)
        self.assertEqual(errors["3d_error_m"], 0.)

    def test_h5_snapshot_preserves_windowed_pixels_masks_and_rpc(self):
        import importlib.util
        import numpy as np

        if any(importlib.util.find_spec(name) is None for name in ("h5py", "rasterio")):
            self.skipTest("requires the optional H5 and TIFF readers")
        import rasterio
        from dataset.enu_epoch_dataset import prepare_epoch_enu_samples
        from dataset.h5_data import H5Data
        from dataset.io import read_height_tif, read_image_tif, read_rpc_file
        from scripts.pack_stage4_h5 import pack
        from test_phase1_match import linear_rpc as legacy_rpc

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "root"
            view_dir = root / "scene_7" / "view_2"
            view_dir.mkdir(parents=True)
            rgb = view_dir / "image_7_2.tif"
            dsm = view_dir / "height_7_2.tif"
            rpc = view_dir / "rpc_7_2.txt"
            image = np.arange(3 * 22 * 24, dtype=np.uint16).reshape(3, 22, 24) + 1
            image[:, 8, 7] = 0
            mask = np.full((22, 24), 255, dtype=np.uint8)
            mask[5, 8] = 0
            elevation = np.arange(22 * 24, dtype=np.float32).reshape(22, 24)
            elevation[6, 8], elevation[7, 8] = -9999., np.nan
            raster = dict(driver="GTiff", width=24, height=22, transform=rasterio.transform.from_origin(4, 5, 1, 1))
            with rasterio.open(rgb, "w", count=3, dtype="uint16", nodata=0, **raster) as dst:
                dst.write(image)
                dst.write_mask(mask)
            with rasterio.open(dsm, "w", count=1, dtype="float32", nodata=-9999, **raster) as dst:
                dst.write(elevation, 1)
            legacy_rpc().save_rpc_to_file(rpc)
            window = (4, 3, 12, 16)
            reference_rgb = read_image_tif(rgb, window=window, return_valid_mask=True)
            reference_dsm = read_height_tif(dsm, window=window)
            reference_rpc = read_rpc_file(rpc)
            archives = []
            for workers in (1, 3):
                output = Path(folder) / f"packed_{workers}.h5"
                pack(root, output, tile=7, workers=workers, include_sha256=True)
                archives.append(H5Data(output))
            streamed = Path(folder) / "streamed.h5"
            with patch("scripts.pack_stage4_h5._MAX_PREFETCH_BYTES", 1):
                pack(root, streamed, tile=7, workers=3, include_sha256=True)
            archives.append(H5Data(streamed))
            self.assertTrue(all(archive.fingerprints == archives[0].fingerprints for archive in archives))
            config = {"all_scenes": True, "views": 1, "train_crops": 1, "crops_per_scene": 2,
                      "min_footprint_iou": .8}
            with patch("dataset.enu_epoch_dataset.SIZE", 20):
                _, _, tiff_manifest = prepare_epoch_enu_samples(root, None, config, 13, source_fingerprint="stat")
            root.rename(Path(folder) / "offline")
            for archive in archives:
                with patch("dataset.enu_epoch_dataset.SIZE", 20):
                    train, val, manifest = prepare_epoch_enu_samples(None, None, config, 13,
                                                                     source_fingerprint="stat", archive=archive)
                self.assertEqual((len(train), val, manifest), (2, [], tiff_manifest))
                self.assertTrue(train.scenes[0][0].views[0].rpc_path.startswith("h5://"))
                self.assertEqual(archive.scenes[0].views[0].full_hw, (22, 24))
                view = archive.remap_scenes(archive.scenes)[0].views[0]
                torch.testing.assert_close(read_image_tif(view.image_path, window=window, return_valid_mask=True),
                                           reference_rgb, rtol=0, atol=0)
                torch.testing.assert_close(read_height_tif(view.height_path, window=window), reference_dsm,
                                           rtol=0, atol=0)
                observed = vars(read_rpc_file(view.rpc_path))
                for key, expected in vars(reference_rpc).items():
                    if torch.is_tensor(expected):
                        torch.testing.assert_close(observed[key], expected, rtol=0, atol=0)
                    else:
                        self.assertEqual(observed[key], expected)
                with self.assertRaisesRegex(ValueError, "out of bounds"):
                    read_image_tif(view.image_path, window=(15, 15, 12, 16))

    def test_local_mirror_preserves_fingerprints_and_raster_sidecars(self):
        from dataset.stage4_mirror import build_mirror, use_mirror

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "source"
            local = Path(folder) / "local"
            view_dir = root / "scene_0" / "view_0"
            view_dir.mkdir(parents=True)
            names = ("image.tif", "height.tif", "rpc.txt")
            paths = [view_dir / name for name in names]
            mask = view_dir / "image.tif.msk"
            for path in (*paths, mask):
                path.write_bytes(path.name.encode())
            entries = {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in paths}
            manifest = {"train_root": str(root), "source_stat": entries, "train_crops_per_epoch": 1}
            build_mirror(manifest, local, 2)
            build_mirror({**manifest, "train_crops_per_epoch": 2}, local, 2)
            view = ViewRecord(0, 0, *map(str, paths), (512, 512))
            scene = SceneRecord(0, [view])
            sampler = SimpleNamespace(scenes=[(scene, None, None, None, None)])
            use_mirror(sampler, manifest, local)
            actual = sampler.scenes[0][0].views[0]
            self.assertEqual(Path(actual.image_path).read_bytes(), paths[0].read_bytes())
            self.assertEqual(Path(actual.image_path + ".msk").read_bytes(), mask.read_bytes())
            self.assertEqual(manifest["source_stat"], entries)
            paths[0].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                build_mirror(manifest, Path(folder) / "incomplete", 2)
            self.assertFalse((Path(folder) / "incomplete").exists())

    def test_prepared_data_preserves_sampler_and_skips_source_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "unmounted"
            args = SimpleNamespace(prepared_data=Path(folder) / "prepared.json", preflight_only=True,
                                   data_root=str(root), val_root=None, dataset_fingerprint=None,
                                   source_views=None, crops_per_scene=2, val_crops=6, eval_only=False, camera_check=False)
            cfg = {"seed": 42, "data": {"views": [4, 5]},
                   "stage4": {"protocol": "heldout", "render_side": 512, "cross_view_render_weight": .15}}
            paths = [str(root / name) for name in ("rgb", "dsm", "rpc")]
            views = [ViewRecord(17, number, *paths, (512, 512)) for number in range(5)]
            regions = {view.view_id: box(view.view_id, 0, view.view_id + 2, 3) for view in views[:-1]}
            with patch("dataset.enu_epoch_dataset._center_regions", return_value=(23., regions)):
                sampler = Stage4Sampler([SceneRecord(17, views)], cfg["data"], 42, 2, "heldout", 512,
                                       single_source=True)
            manifest = {"train_root": str(root), "train_crops_per_epoch": 2, "train_scene_ids": [17],
                        "validation_enabled": False, "source_stat": {paths[0]: [13, 23]}}
            with patch("scripts.stage4_3dgs._distributed_manifest", return_value=(sampler, None, manifest)):
                _stage4_data(args, cfg)
            args.preflight_only = False
            with patch("scripts.stage4_3dgs._distributed_manifest", side_effect=AssertionError("unexpected source scan")):
                restored, validation, restored_manifest = _stage4_data(args, cfg)
                self.assertIsNone(validation)
                self.assertEqual(restored_manifest, manifest)
                self.assertEqual(restored.scenes, sampler.scenes)
                self.assertEqual(vars(restored), vars(sampler))
                args.crops_per_scene += 1
                with self.assertRaisesRegex(ValueError, "different data inputs or sampler options"):
                    _stage4_data(args, cfg)

    def test_reuse_run_manifest_skips_stats_and_defers_unchanged_footprints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = (Path(folder) / "data").resolve()
            root.mkdir()
            config = {"views": [4, 5], "min_footprint_iou": .8, "merge_val_into_train": False}
            cfg = {"seed": 42, "data": config, "stage4": {"protocol": "heldout", "render_side": 512}}
            paths = [str(root / name) for name in ("rgb", "dsm", "rpc")]
            scenes = [SceneRecord(17, [ViewRecord(17, i, *paths, (512, 512)) for i in range(5)]),
                      SceneRecord(23, [ViewRecord(23, 1, *paths, (512, 512))])]
            excluded = [{"scene": 23, "required_views": 4, "usable_views": 1}]
            manifest = {"train_root": str(root), "train_crops_per_epoch": 2, "train_scene_ids": [17],
                        "val_root": None, "validation_crops": 0, "val_scene_ids": [], "validation_enabled": False,
                        "source_stat": {p: [12, 45] for p in paths}, "excluded_train_scenes": excluded,
                        "seed": 42, "views": [4, 5], "protocol": "heldout", "min_footprint_iou": .8,
                        "rpc_pixel_space": "crop"}
            args = SimpleNamespace(reuse_data_manifest=Path(folder) / "data_manifest.json",
                                   data_root=str(root), data_index_cache=Path(folder), source_views=None,
                                   dataset_fingerprint=None, crops_per_scene=2)
            args.reuse_data_manifest.write_text(json.dumps(manifest))
            index = _scenes_to_manifest_dict(root, scenes)
            index["index_stamps"] = {}
            _scene_index_path(root, args.data_index_cache).write_text(json.dumps(index))
            regions = {i: box(i, 0, i + 2, 3) for i in range(4)}
            with (patch("dataset.io._scene_index_stamps", side_effect=AssertionError("unexpected path stat sweep")),
                  patch("scripts.stage4_3dgs._distributed_manifest", side_effect=AssertionError("unexpected fingerprinting")),
                  patch("dataset.enu_epoch_dataset._center_regions", return_value=(12., regions)) as footprint):
                sampler, val, installed = _stage4_data(args, cfg)
                footprint.assert_not_called()
                self.assertEqual(installed, manifest)
                self.assertEqual(sampler.excluded_scenes, excluded)
                self.assertIsNone(val)
                self.assertEqual(len(sampler), 2)
                first = sampler._scene_at(0)
                self.assertIs(sampler._scene_at(0), first)
                footprint.assert_called_once()
                eager = Stage4Sampler(scenes, config, 42, 2, "heldout", 512)
                self.assertEqual(first, eager.scenes[0])
                args.crops_per_scene = 1
                smaller, _, adjusted = _stage4_data(args, cfg)
                self.assertEqual(adjusted, {**manifest, "train_crops_per_epoch": 1})
                self.assertEqual(len(smaller), 1)
                self.assertEqual(json.loads(args.reuse_data_manifest.read_text()), manifest)
                self.assertEqual(_stage4_data(args, cfg)[2], adjusted)

                args.crops_per_scene = 2
                args.dataset_fingerprint = "sha256"
                with self.assertRaisesRegex(ValueError, "dataset_fingerprint: saved.*stat.*requested.*sha256"):
                    _stage4_data(args, cfg)
                args.dataset_fingerprint = None

                manifest["source_sha256"] = {path: "test-digest" for path in manifest.pop("source_stat")}
                args.reuse_data_manifest.write_text(json.dumps(manifest))
                (root / "scene_17" / "view_0").mkdir(parents=True)
                args.data_root = str(root.parent)
                fresh, _, installed = _stage4_data(args, cfg)
                self.assertEqual(installed, manifest)
                self.assertEqual(len(fresh), 2)
                self.assertEqual(fresh.excluded_scenes, excluded)
                missing_manifest = Path(folder) / "missing" / "data_manifest.json"
                args.reuse_data_manifest = missing_manifest
                with self.assertRaisesRegex(FileNotFoundError, "Point --reuse-data-manifest"):
                    _stage4_data(args, cfg)

    def test_raw_raster_index_is_rejected_without_rebuilding_or_overwriting_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raster-index.json"
            payload = '{"manifest_version":1,"index_stamps":{},"scenes":[]}'
            path.write_text(payload)
            args = SimpleNamespace(prepared_data=path, data_root=folder, val_root=None, dataset_fingerprint=None,
                                   source_views=None, crops_per_scene=2, val_crops=6, eval_only=False, camera_check=False)
            cfg = {"seed": 42, "data": {}, "stage4": {"protocol": "heldout", "render_side": 512}}
            with patch("scripts.stage4_3dgs._distributed_manifest", side_effect=AssertionError("unexpected source scan")):
                for args.preflight_only in (False, True):
                    with self.assertRaisesRegex(ValueError, "is a TIFF scene index"):
                        _stage4_data(args, cfg)
            self.assertEqual(path.read_text(), payload)

    def test_source_color_bounds_and_render_gradient_routing(self):
        rgb = torch.tensor([[0., .5, 1.]])
        residual = torch.tensor([[-10., 10., 10.]], requires_grad=True)
        neutral = gaussian_rgb(rgb, torch.zeros_like(residual), .04)
        torch.testing.assert_close(neutral, rgb, atol=0, rtol=0)
        color = gaussian_rgb(rgb, residual, .04)
        self.assertTrue(bool(((color >= 0) & (color <= 1)).all()))
        self.assertLessEqual(float((color - rgb).abs().max()), .040001)
        x = torch.tensor([2., 3.], requires_grad=True)
        routed = scale_render_gradient(x, .1)
        torch.testing.assert_close(routed, x)
        (2 * x + routed).sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([2.1, 2.1]))
        self.assertFalse(scale_render_gradient(x, 0.).requires_grad)

    def test_separate_clipping_preserves_the_render_head_update(self):
        geometry = torch.nn.Parameter(torch.ones(1))
        gaussian = torch.nn.Parameter(torch.ones(1))
        geometry.grad = torch.tensor([600.])
        gaussian.grad = torch.tensor([.1])
        metrics = clip_training_gradients([geometry], [gaussian], 1., 1.)
        self.assertEqual(metrics["geometry_gradient_norm"], 600.)
        self.assertAlmostEqual(metrics["gaussian_gradient_norm"], .1)
        torch.testing.assert_close(geometry.grad, torch.tensor([1.]))
        torch.testing.assert_close(gaussian.grad, torch.tensor([.1]))

    def test_opacity_limit_retains_prior_and_local_gradients(self):
        logits = torch.tensor([-100., -.5, 0., .5, 100.], requires_grad=True)
        limited = gaussian_opacity(logits, .04)
        torch.testing.assert_close(limited[[0, 2, 4]], torch.tensor([.36, .4, .44]))
        torch.testing.assert_close(gaussian_opacity(logits)[2], limited[2])
        limited.sum().backward()
        self.assertTrue(bool((logits.grad[1:4] > 0).all()))

    def test_coverage_penalty_includes_partially_transparent_supported_pixels(self):
        alpha = torch.full((8, 8), .8, requires_grad=True)
        target = torch.ones(3, 8, 8)
        mask = torch.ones((8, 8), dtype=torch.bool)
        coverage = mask.clone()
        coverage[:, 4:] = False
        scale = torch.ones(1, 3)
        options = dict(min_support=.25, alpha_floor=.9, ssim_weight=.2, coverage_weight=.3, scale_weight=.005)
        loss, metrics, _, _ = photo_objective({"rgb": target, "alpha": alpha}, target, mask, coverage,
                                               scale, scale, options)
        self.assertAlmostEqual(metrics["coverage_loss"], .01, places=6)
        self.assertEqual(metrics["alpha_coverage"], 1.)
        loss.backward()
        self.assertTrue(bool((alpha.grad[:, :4] < 0).all()))
        self.assertEqual(float(alpha.grad[:, 4:].abs().max()), 0.)

    def test_source_coverage_filters_each_sources_invalid_pixels(self):
        camera = CropCamera(linear_rpc(0., 0.), torch.eye(3, dtype=torch.float64))
        masks = torch.ones(2, SIZE, SIZE, dtype=torch.bool)
        masks[0, :, SIZE // 2:] = False
        masks[1, :, :SIZE // 2] = False
        plain, _ = _coverage(camera, [camera, camera], 8, (-100., 100.))
        joint, single = _coverage(camera, [camera, camera], 8, (-100., 100.), source_masks=masks)
        torch.testing.assert_close(plain, joint)
        self.assertTrue(bool(single[0, :, :4].all()))
        self.assertTrue(bool(single[1, :, 4:].all()))
        self.assertFalse(bool((single[0] & single[1]).any()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for rendering coverage")
    def test_cuda_render_coverage_matches_cpu(self):
        target = CropCamera(linear_rpc(0., 0.), torch.eye(3, dtype=torch.float64))
        sources = [CropCamera(linear_rpc(shift, 0.), target.full_to_crop) for shift in (-.10, .10)]
        masks = torch.ones(2, SIZE, SIZE, dtype=torch.bool)
        masks[0, :, SIZE // 2:] = False
        masks[1, :, :SIZE // 2] = False
        cpu = _coverage(target, sources, 256, (-100., 100.), source_masks=masks)
        gpu = _coverage(target.to("cuda"), [camera.to("cuda") for camera in sources],
                        256, (-100., 100.), source_masks=masks.cuda())
        for expected, actual in zip(cpu, gpu, strict=True):
            self.assertTrue(bool(expected.any()))
            self.assertTrue(bool((~expected).any()))
            torch.testing.assert_close(actual.cpu(), expected)

    def test_cross_view_objective_selects_one_source_and_supervises_fixed_support(self):
        prediction = torch.full((3, 8, 8), .25, requires_grad=True)
        target = torch.ones(3, 8, 8)
        masks = torch.ones((3, 8, 8), dtype=torch.bool)
        masks[0] = False
        masks[1, :, 4:] = False
        masks[2, :, :4] = False
        inputs = {"images": torch.zeros(1, 3, 3, 8, 8)}
        sample = {"render_target": {"mask": torch.ones(8, 8, dtype=torch.bool), "rgb": target,
                                    "source_coverage": masks},
                  "metadata": {"cursor": 1, "view_ids": [10, 11, 12], "render_target_view_id": 30},
                  "geometry": {}}
        scale = torch.ones(1, 3)
        model = SimpleNamespace(predict_field=Mock(return_value=({"scales": scale, "alpha": torch.ones(1)}, scale)))
        options = dict(render_side=8, packed=False, min_support=.25, alpha_floor=.9, ssim_weight=0.,
                       coverage_weight=.3, scale_weight=.005)
        with patch("loss.enu_stage4_objective.render_gaussians",
                   return_value={"rgb": prediction, "alpha": torch.ones(8, 8)}):
            loss, metrics, preview = single_source_objective(model, inputs, {}, sample, None, options,
                                                           baseline=False, preview=True)
        self.assertEqual(model.predict_field.call_args.args[2], [2])
        self.assertEqual(metrics["cross_view_pair"], "12 → 30")
        self.assertEqual(metrics["cross_view_image_support"], .5)
        self.assertAlmostEqual(float(loss.detach()), .75)
        torch.testing.assert_close(preview["target"], target)
        loss.backward()
        self.assertEqual(float(prediction.grad[:, :, :4].abs().max()), 0.)
        self.assertTrue(bool((prediction.grad[:, :, 4:] < 0).all()))
        masks.zero_()
        with self.assertRaisesRegex(UnusableRender, "no source"):
            single_source_objective(model, inputs, {}, sample, None, options, baseline=False, preview=False)
        self.assertEqual(model.predict_field.call_count, 1)

    def test_protected_rgb_is_independent_of_surface_features(self):
        model = ENUGaussianModel.__new__(ENUGaussianModel)
        torch.nn.Module.__init__(model)
        model.gaussian = torch.nn.Linear(52, 11, bias=False)
        model.appearance = torch.nn.Linear(3, 3, bias=False)
        model.local_decoder = None
        model.multiview_decoder = None
        with torch.no_grad():
            model.gaussian.weight.fill_(.05)
            model.appearance.weight.fill_(.2)
        row, col = torch.meshgrid(torch.arange(4.), torch.arange(4.), indexing="ij")
        points = torch.stack((col, row, torch.zeros_like(row)), dim=-1)[None]
        inputs = {"images": torch.full((1, 1, 3, 4, 4), .5)}
        features = torch.zeros((1, 48, 4, 4), requires_grad=True)
        surface = {"points": points, "valid": torch.ones((1, 4, 4), dtype=torch.bool), "features": features}
        options = dict(center="final", max_gaussians=16, color_limit=.04, feature_grad_gain=0.)
        original, _ = model.predict_field(inputs, surface, [0], options)
        shifted, _ = model.predict_field(inputs, {**surface, "features": features + 1.}, [0], options)
        torch.testing.assert_close(original["rgb"], shifted["rgb"], atol=0, rtol=0)
        self.assertFalse(torch.equal(original["scales"], shifted["scales"]))
        (original["rgb"].sum() + original["scales"].sum()).backward()
        self.assertIsNone(features.grad)
        self.assertGreater(float(model.appearance.weight.grad.norm()), 0.)
        self.assertGreater(float(model.gaussian.weight.grad.norm()), 0.)

    def test_checkpoint_rejects_regressed_geometry_or_changed_support(self):
        opts = dict(mean_error_tolerance=.02, target_error_tolerance=.12, geometry_support_drop=.005,
                    alpha_coverage_drop=.02, psnr_tolerance_db=0., ssim_tolerance=.002)
        a = dict(scene=0, target_view=2, source_views=[0, 1, 3], render_valid=1.,
                 psnr=19., ssim=.54, geometry_valid=.99, alpha_coverage=.99, image_support=.82,
                 geometry_mask_sha256="fixed",
                 affine_error_px=1.6, height_error_m=2.5, xy_error_m=.6, point_error_m=2.6)
        reference = {"targets": [a, dict(a, scene=1), dict(scene=2, render_valid=0.)]}
        candidate = deepcopy(reference)
        candidate["targets"][0]["psnr"] += .3
        candidate["targets"][1]["height_error_m"] *= .95
        self.assertTrue(select_render_checkpoint(reference, candidate, opts)["accepted"])
        changed = deepcopy(candidate)
        changed["targets"][1]["height_error_m"] *= 1.3
        self.assertFalse(select_render_checkpoint(reference, changed, opts)["accepted"])
        changed = deepcopy(candidate)
        changed["targets"][0]["render_valid"] = 0.
        self.assertFalse(select_render_checkpoint(reference, changed, opts)["accepted"])
        changed = deepcopy(candidate)
        changed["targets"][1]["image_support"] += .01
        self.assertFalse(select_render_checkpoint(reference, changed, opts)["accepted"])
        changed = deepcopy(candidate)
        changed["targets"][1]["geometry_mask_sha256"] = "same count, different pixels"
        self.assertFalse(select_render_checkpoint(reference, changed, opts)["accepted"])

    def test_fine_rgb_refines_colors_and_shapes_without_shallow_feature_gradients(self):
        torch.manual_seed(21)
        model = ENUGaussianModel.__new__(ENUGaussianModel)
        torch.nn.Module.__init__(model)
        model.gaussian = torch.nn.Linear(52, 11)
        model.appearance = torch.nn.Linear(3, 3)
        model.local_decoder = None
        model.multiview_decoder = None
        row, col = torch.meshgrid(torch.arange(4.), torch.arange(4.), indexing="ij")
        points = torch.stack((col, row, torch.zeros_like(row)), dim=-1)[None].requires_grad_()
        features = torch.zeros((1, 48, 4, 4), requires_grad=True)
        local = torch.randn((1, 64, 4, 4), requires_grad=True)
        inputs = {"images": torch.full((1, 1, 3, 4, 4), .5)}
        surface = {"points": points, "valid": torch.ones((1, 4, 4), dtype=torch.bool),
                   "features": features, "local_rgb_features": local}
        options = dict(center="final", max_gaussians=16, color_limit=.04, feature_grad_gain=0., center_grad_gain=.1)
        reference, _ = model.predict_field(inputs, surface, [0], options)
        model.local_decoder = LocalGaussianDecoder()
        initial, _ = model.predict_field(inputs, surface, [0], options)
        for name in reference:
            torch.testing.assert_close(initial[name], reference[name], atol=0, rtol=0)
        with torch.no_grad():
            model.local_decoder.color.weight.fill_(.1)
            model.local_decoder.shape[-1].weight.fill_(.1)
        output, _ = model.predict_field(inputs, surface, [0], options)
        swapped, _ = model.predict_field(inputs, {**surface, "local_rgb_features": -local}, [0], options)
        torch.testing.assert_close(output["means"], swapped["means"], atol=0, rtol=0)
        for name in ("rgb", "scales", "quats", "alpha"):
            self.assertFalse(torch.equal(output[name], swapped[name]), name)
        self.assertLessEqual(float((output["rgb"] - .5).abs().max()), .040001)
        (output["means"].sum() + output["scales"].sum() + output["rgb"].sum()).backward()
        torch.testing.assert_close(points.grad, torch.full_like(points, .1))
        self.assertIsNone(local.grad)
        self.assertIsNone(features.grad)
        for layer in (model.local_decoder.embedding[0], model.local_decoder.color, model.local_decoder.shape[-1]):
            self.assertGreater(float(layer.weight.grad.norm()), 0.)

    def test_dense_gaussian_centers_use_the_resampled_height_and_original_rpc(self):
        model = ENUGaussianModel.__new__(ENUGaussianModel)
        torch.nn.Module.__init__(model)
        model.geometry = SimpleNamespace(project_dense_surface=ENUStage3Reconstructor.project_dense_surface)
        correction = torch.eye(3, dtype=torch.float64).unsqueeze(0)
        correction[0, 0, 2] = 3.
        camera = CropCamera(linear_rpc(.3, -.2), torch.eye(3, dtype=torch.float64))
        up = torch.arange(4., requires_grad=True).reshape(1, 2, 2)
        offset = torch.ones(1, 2, 2, 2, requires_grad=True)
        mask = torch.ones((1, 1, SIZE, SIZE), dtype=torch.bool)
        mask[..., :SIZE // 4, :SIZE // 4] = False
        coarse = {"up": up, "xy_offset": offset, "cameras": [camera], "correction": correction,
                  "multiview_tokens": torch.empty(0)}
        fine = model.gaussian_surface({"image_masks": mask}, coarse, {"center": "rpc", "prediction_side": 4})
        torch.testing.assert_close(fine["up"], torch.nn.functional.interpolate(
            up[:, None], size=(4, 4), mode="bilinear", align_corners=False)[:, 0])
        self.assertFalse(bool(fine["valid"][0, 0, 0]))
        valid = fine["rpc_valid"][0]
        rpc_points = fine["rpc_points"][0][valid]
        rc, good = camera.project(rpc_points, correction[0])
        self.assertTrue(bool(good.all()))
        torch.testing.assert_close(rc, fine["pixels"][valid.flatten()], atol=2e-5, rtol=0.)
        torch.testing.assert_close(fine["points"][0][valid][:, :2], rpc_points[:, :2] + 1.)
        height_grad, offset_grad = torch.autograd.grad(fine["points"][0][valid].sum(), (up, offset))
        self.assertTrue(bool(height_grad.abs().sum() > 0 and offset_grad.abs().sum() > 0))

    def test_native_gaussian_surface_uses_pixel_rgb_and_keeps_rpc_consistent(self):
        from model.enu_stage4_gaussians import NativeGaussianSurface

        model = ENUGaussianModel.__new__(ENUGaussianModel)
        torch.nn.Module.__init__(model)
        model.geometry = SimpleNamespace(project_dense_surface=ENUStage3Reconstructor.project_dense_surface)
        model.native_surface = NativeGaussianSurface()
        mask = torch.ones((1, 1, SIZE, SIZE), dtype=torch.bool)
        mask[0, 0, 0, 0] = False
        rgb = torch.zeros(1, 1, 3, SIZE, SIZE)
        rgb[0, 0, 0, 256, 256] = 1.
        inputs = {"images": rgb, "image_masks": mask}
        camera = CropCamera(linear_rpc(.3, -.2), torch.eye(3, dtype=torch.float64))
        correction = torch.eye(3, dtype=torch.float64).unsqueeze(0)
        correction[0, 0, 2] = 3.
        up = torch.zeros(1, 128, 128)
        features = torch.zeros(1, 48, 128, 128, requires_grad=True)
        coarse = {"up": up, "xy_offset": torch.zeros(1, 128, 128, 2), "cameras": [camera],
                  "correction": correction, "features": features}
        options = {"center": "final", "prediction_side": SIZE,
                   "native_surface": {"max_up_m": 2., "max_xy_m": .35}}

        def coordinates(learned=True):
            return model.gaussian_coordinates(inputs, up, coarse["xy_offset"], options, side=SIZE,
                                              features=features, learned=learned)

        initial_up, _ = coordinates()
        torch.testing.assert_close(initial_up, coordinates(learned=False)[0], rtol=0, atol=0)
        with torch.no_grad():
            first, _, last = model.native_surface.pixel_head
            first.weight.zero_()
            first.bias.zero_()
            first.weight[0, 8, 1, 1] = 1.
            last.weight[0, 0, 0, 0] = 1.
        fine = model.gaussian_surface(inputs, coarse, options)
        self.assertEqual(fine["points"].shape, (1, SIZE, SIZE, 3))
        self.assertFalse(bool(fine["valid"][0, 0, 0]))
        self.assertGreater(float(fine["up"][0, 256, 256].detach()), 0.)
        self.assertEqual(int(torch.count_nonzero(fine["up"])), 1)
        rc, valid = camera.project(fine["points"][0, 256, 256].detach()[None], correction[0])
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(rc, torch.tensor([[256., 256.]], dtype=torch.float64), atol=5e-5, rtol=0.)
        fine["points"][0, 256, 256].sum().backward()
        self.assertIsNone(features.grad)
        self.assertGreater(float(model.native_surface.pixel_head[-1].weight.grad.abs().sum()), 0.)

    def test_uncapped_field_keeps_valid_pixels_and_compensates_density(self):
        model = ENUGaussianModel.__new__(ENUGaussianModel)
        torch.nn.Module.__init__(model)
        model.gaussian = model.appearance = model.local_decoder = None
        model.multiview_decoder = MultiviewGaussianDecoder()
        points = torch.arange(24.).reshape(2, 2, 2, 3)
        valid = torch.tensor([[[True, False], [True, True]], [[True, True], [False, True]]])
        rgb = torch.linspace(.1, .8, 8).reshape(2, 2, 2, 1).expand_as(points)
        options = dict(center="final", max_gaussians=None, opacity_reference_budget=3, opacity_reference_side=2)
        field, _ = model.predict_field({"images": rgb.permute(0, 3, 1, 2)[None]},
                                       {"points": points, "valid": valid}, [0, 1], options, learned=False)
        torch.testing.assert_close(field["means"], points[valid])
        torch.testing.assert_close(field["rgb"], rgb[valid])
        torch.testing.assert_close(field["alpha"], torch.full((6,), 1 - math.sqrt(.6)))

    def test_footprint_inverse_metric_uses_crop_and_affine(self):
        crop = torch.tensor([[.7, .2, 4.], [0., .8, 6.], [0., 0., 1.]], dtype=torch.float64)
        affine = torch.tensor([[1., .1, 1.], [-.05, 1., 2.], [0., 0., 1.]], dtype=torch.float64)
        camera = CropCamera(linear_rpc(0., 0.), crop)
        pixel = (torch.arange(4, dtype=torch.float64) + .5) * (SIZE / 4) - .5
        pixel = torch.cartesian_prod(pixel, pixel)
        # The footprint Jacobian uses physical centers; neighbors are exactly one nominal cell apart.
        linear = (affine @ crop)[:2, :2]
        xy = (pixel - SIZE / 2) @ torch.linalg.inv(linear).T
        grid = torch.cat((xy, torch.zeros_like(xy[:, :1])), -1).float().reshape(4, 4, 3)
        # Use one interior camera point and a 512-sample full crop lattice for a unit-stride footprint.
        ids = torch.tensor([5, 10])
        scales, yaw, jacobian, density = source_footprints(
            grid, torch.ones(4, 4, dtype=torch.bool), ids, camera, affine, 512, 1.2,
            torch.tensor([.6, .6, .36]),
        )
        torch.testing.assert_close(jacobian[:, :, :2], linear.float().expand(2, 2, 2))
        quats = rotate_about_up(torch.tensor([[1., 0., 0., 0.]]).expand(2, 4), yaw)
        covariance = jacobian @ cov3d_from_scale_rotation(scales, quats) @ jacobian.transpose(-1, -2)
        torch.testing.assert_close(covariance, (1.2**2 * torch.eye(2)).expand(2, 2, 2), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(density, torch.ones(2))
        neighbor_mask = torch.ones(4, 4, dtype=torch.bool)
        scaled, _, _, expanded_area = source_footprints(
            grid * 1.125, neighbor_mask, ids, camera, affine, 512, 1.2, torch.tensor([.6, .6, .36]),
        )
        torch.testing.assert_close(expanded_area, torch.full((2,), 1.125**2))
        torch.testing.assert_close(scaled, scales * 1.125)
        neighbor_mask.zero_()
        neighbor_mask.flatten()[ids] = True
        fallback, _, _, fallback_area = source_footprints(
            grid * 1.125, neighbor_mask, ids, camera, affine, 512, 1.2, torch.tensor([.6, .6, .36]),
        )
        torch.testing.assert_close(fallback_area, torch.ones(2))
        torch.testing.assert_close(fallback, scales)

    def test_adaptive_footprint_preserves_centers_rgb_and_enu_augmentation(self):
        model = ENUGaussianModel.__new__(ENUGaussianModel)
        torch.nn.Module.__init__(model)
        model.gaussian = model.appearance = model.local_decoder = None
        model.multiview_decoder = MultiviewGaussianDecoder()
        camera = CropCamera(linear_rpc(.2, -.15), torch.eye(3, dtype=torch.float64))
        affine = torch.eye(3, dtype=torch.float64)[None]
        affine[0, 0, 0] = 1.3
        side = 8
        rc = torch.cartesian_prod(torch.arange(side, dtype=torch.float64), torch.arange(side, dtype=torch.float64))
        rc = 255.5 + (rc - 3.5) * (SIZE / side)
        xyz, ok, _ = camera.unproject_at_up(rc, rc.new_zeros(len(rc)), affine[0])
        self.assertTrue(bool(ok.all()))
        points = xyz.float().reshape(1, side, side, 3)
        valid = torch.ones((1, side, side), dtype=torch.bool)
        valid[0, 0, 0] = False
        surface = dict(points=points, valid=valid, cameras=[camera], correction=affine,
                       multiview_tokens=torch.zeros(1, GRID**2, 2048))
        inputs = {"images": torch.full((1, 1, 3, side, side), .5)}
        options = dict(center="final", max_gaussians=None, opacity_reference_budget=30,
                       opacity_reference_side=128, scale_multiplier=.6, prediction_side=side)
        legacy, _ = model.predict_field(inputs, surface, [0], options, learned=False)
        options["footprint_sigma_px"] = 1.25
        adaptive, ref = model.predict_field(inputs, surface, [0], options, learned=False)
        for key in ("means", "rgb"):
            torch.testing.assert_close(legacy[key], adaptive[key], atol=0, rtol=0)
        self.assertFalse(torch.equal(legacy["alpha"], adaptive["alpha"]))
        torch.testing.assert_close(ref, adaptive["scales"])
        transform = ENUSimilarity(1.2, 25., torch.tensor([10., -9., 5.]))
        rotated = {**surface, "cameras": [SimilarityCropCamera(camera, transform)],
                   "points": transform.forward(points)}
        corrected, _ = model.predict_field(inputs, rotated, [0], options, learned=False, similarity=transform)
        for key in adaptive:
            torch.testing.assert_close(adaptive[key], corrected[key], atol=3e-5, rtol=3e-5)
        learned, _ = model.predict_field(inputs, surface, [0], options)
        (learned["scales"].mean() + learned["alpha"].mean() + learned["rgb"].mean()).backward()
        grad = model.multiview_decoder.attributes[-1].bias.grad
        self.assertTrue(bool(grad.isfinite().all()))
        self.assertGreater(float(grad[:3].abs().sum()), 0.)
        self.assertGreater(float(grad[7].abs()), 0.)

    def test_footprint_opacity_compensates_shrinking_and_sparse_cells(self):
        scales = torch.tensor([[.6, .6, .36], [.4, .4, .24], [.4, .4, .24]], requires_grad=True)
        quats = torch.tensor([[1., 0., 0., 0.]]).expand(3, 4)
        jacobian = torch.tensor([[2., 0., .1], [0., 3., .2]]).expand(3, 2, 3)
        factor = footprint_opacity_factor(scales, quats, jacobian, scales[0].detach(), torch.tensor([1., 1., 1.2]))
        torch.testing.assert_close(factor[0], torch.tensor(1.))
        self.assertGreater(float(factor[1]), 1.)
        torch.testing.assert_close(factor[2], factor[1] * 1.2)
        factor.sum().backward()
        self.assertTrue(bool(scales.grad.isfinite().all()))
        self.assertTrue(bool((scales.grad[:, :2] < 0).all()))

    def test_footprint_config_is_opt_in_and_validated(self):
        config = Path("default_configs/enu_stage4_3dgs_512_native_4090.yaml")
        self.assertNotIn("footprint_sigma_px", load_config(config)["stage4"])
        self.assertEqual(load_config(config, footprint_sigma_px=1.25)["stage4"]["footprint_sigma_px"], 1.25)
        with self.assertRaisesRegex(ValueError, "footprint_sigma_px"):
            load_config(config, footprint_sigma_px=float("nan"))

    def test_low_angle_camera_looks_down_at_45_degrees_and_frames_the_scene(self):
        points = torch.cartesian_prod(torch.linspace(-100., 100., 15),
                                      torch.linspace(-200., 200., 17), torch.tensor([10., 22.]))
        camera = low_angle_camera(points, 45.)
        self.assertAlmostEqual(float(camera.w2c[2, 2]), -math.sqrt(.5), places=6)
        projected = points.double() @ camera.w2c[:3, :3].T + camera.w2c[:3, 3]
        pixels = projected @ camera.K.T
        rc = pixels[:, :2] / pixels[:, 2:]
        self.assertTrue(bool((projected[:, 2] > 0).all() and ((rc > 0) & (rc < SIZE)).all()))
        center = points.mean(dim=0).double() @ camera.w2c[:3, :3].T + camera.w2c[:3, 3]
        torch.testing.assert_close(center[:2], torch.zeros(2, dtype=torch.float64), atol=1e-5, rtol=0.)

    def test_selected_multiview_features_match_dense_interpolation(self):
        torch.manual_seed(25)
        decoder = MultiviewGaussianDecoder()
        with torch.no_grad():
            decoder.attributes[-1].weight.normal_()
        patches = torch.randn((3, GRID**2, 2048), requires_grad=True)
        side = 64
        selected = [(2, torch.tensor([0, 12, 1200, 4095])), (0, torch.tensor([59, 2049]))]
        rgb = torch.rand(6, 3)
        dense = decoder.patch_grid(patches, side)
        reference = decoder(rgb, torch.cat([dense[view].flatten(0, 1)[idx] for view, idx in selected]))
        sparse = decoder.predict_samples(rgb, patches, side, selected)
        torch.testing.assert_close(sparse, reference, atol=2e-5, rtol=2e-5)
        sparse.square().sum().backward()
        self.assertGreater(float(patches.grad[2].abs().sum()), 0.)
        self.assertEqual(float(patches.grad[1].abs().sum()), 0.)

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

    def test_multiview_gaussian_uses_only_rgb_and_patch_tokens_for_attributes(self):
        torch.manual_seed(17)
        model = ENUGaussianModel.__new__(ENUGaussianModel)
        torch.nn.Module.__init__(model)
        model.gaussian = model.appearance = model.local_decoder = None
        model.multiview_decoder = MultiviewGaussianDecoder()
        decoder = model.multiview_decoder
        row, col = torch.meshgrid(torch.arange(4.), torch.arange(4.), indexing="ij")
        points = torch.stack((col, row, torch.zeros_like(row)), dim=-1)[None].requires_grad_()
        patches = torch.randn((1, GRID * GRID, 2048), requires_grad=True)
        images = torch.full((1, 1, 3, 4, 4), .5)
        surface = {"points": points, "valid": torch.ones((1, 4, 4), dtype=torch.bool), "multiview_tokens": patches}
        options = dict(center="final", max_gaussians=16, color_limit=.04, opacity_limit=.04,
                       shape_residual_limit=.15, feature_grad_gain=0., center_grad_gain=.1)

        reference, initial_scale = model.predict_field({"images": images}, surface, [0], options, learned=False)
        initial, _ = model.predict_field({"images": images}, surface, [0], options)
        for name in reference:
            torch.testing.assert_close(initial[name], reference[name], rtol=0, atol=0)
        with torch.no_grad():
            decoder.attributes[-1].weight.copy_(.15 * torch.randn_like(decoder.attributes[-1].weight))
        output, _ = model.predict_field({"images": images}, surface, [0], options)
        shifted_tokens, _ = model.predict_field({"images": images}, {**surface, "multiview_tokens": -patches}, [0],
                                                 options)
        shifted_rgb, _ = model.predict_field({"images": images + .1}, surface, [0], options)
        shifted_points, scale = model.predict_field({"images": images}, {**surface, "points": points * 10}, [0],
                                                     options)
        torch.testing.assert_close(initial_scale, scale)
        torch.testing.assert_close(shifted_points["means"], 10 * output["means"])
        for name in ("rgb", "scales", "quats", "alpha"):
            torch.testing.assert_close(output[name], shifted_points[name], rtol=0, atol=0)
            self.assertFalse(torch.equal(output[name], shifted_tokens[name]), name)
            self.assertFalse(torch.equal(output[name], shifted_rgb[name]), name)
        self.assertLessEqual(float((output["rgb"] - .5).abs().max()), .040001)
        self.assertLessEqual(float((output["alpha"] - .4).abs().max()), .040001)
        self.assertLessEqual(float((output["scales"] / initial_scale).log().abs().max()), .150001)
        sum(value.sum() for value in output.values()).backward()
        self.assertIsNone(patches.grad)
        torch.testing.assert_close(points.grad, torch.full_like(points, .1))
        self.assertGreater(float(decoder.patch_projection[1].weight.grad.norm()), 0.)
        self.assertTrue(bool((decoder.attributes[-1].weight.grad.abs().sum(dim=1) > 0).all()))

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
