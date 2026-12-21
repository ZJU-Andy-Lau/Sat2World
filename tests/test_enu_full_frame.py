"""Regression tests for whole-image augmentation, scene calibration and rendering."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dataset.enu_full_frame import starts, read_views, plan_windows
from geometry.enu_mosaic import frame_transform, rotate_quats, feather
from geometry.enu_rpc import ENUFrame
from geometry.full_frame_affine import draw_full_affine, extent, restrict, fit_scene, configure_sampling, grid
from render.rpc_gaussian_renderer import cov3d_from_scale_rotation


def test_anchored_lattice():
    assert starts(2048, .25) == [0, 384, 768, 1152, 1536]
    assert starts(512, .25) == [0]
    a = starts(1921, .25)
    assert a[-1] == 1921-512 and np.max(np.diff(a)) <= 384 and np.ptp(np.diff(a)) <= 1
    with pytest.raises(ValueError):
        starts(511, .25)
    assert feather((0, 0, 512, 512), (1024, 1024), "cpu")[0, 0] == 1


def test_whole_frame_and_inverse_exact():
    rng = np.random.default_rng(79)
    types = set()
    for _ in range(300):
        hw = (1900, 2048)
        name, d = draw_full_affine(rng, hw)
        types.add(name)
        assert extent(d, hw) <= 10
        assert extent(torch.linalg.inv(d), hw) <= 11
        origin = (1203, 943)
        local = restrict(d, origin)
        np.testing.assert_allclose(local[:2, :2], d[:2, :2], atol=1e-12)
        torch.testing.assert_close(restrict(d.inverse(), origin), local.inverse())
        points = torch.rand(50, 2, dtype=torch.double)*511
        offset = points.new_tensor(origin)
        torch.testing.assert_close((points+offset)@d[:2, :2].T+d[:2, 2]-offset,
                                   points@local[:2, :2].T+local[:2, 2])
    assert types == {"clean", "small", "translation", "affine", "linear"}


@pytest.mark.parametrize("method", ["center", "grid", "hybrid"])
def test_fit_scene_exact_and_degenerate(method):
    truth = torch.tensor([[1.001, -.002, 3.], [.0025, .999, -4.], [0., 0., 1.]], dtype=torch.double)
    observations = [(o, restrict(truth, o).numpy()) for o in grid((1537, 1281), 5).tolist()]
    result, info = fit_scene(observations+observations[:3], (2048, 1792), method)
    np.testing.assert_allclose(result, truth, atol=1e-10)
    assert not info["translation_only"]
    result, info = fit_scene(observations[:5], (2048, 1792), method)
    assert info["translation_only"]
    np.testing.assert_allclose(result[:2, :2], np.eye(2))


def test_resume_sampling():
    sampler = SimpleNamespace(config={"affine_augmentation": "rpc_refit", "clean_reference": True})
    cfg = {"train": {}, "geometry": {}}
    old = {"config": {"train": {}}}
    configure_sampling(cfg, sampler, None, old)
    assert "affine_sampling" not in cfg["train"]
    with pytest.raises(ValueError):
        configure_sampling(cfg, sampler, "full-frame", old)
    configure_sampling(cfg, sampler, None)
    assert sampler.config["affine_sampling"] == cfg["train"]["affine_sampling"] == "full-frame"
    new = SimpleNamespace(config={"affine_augmentation": "rpc_refit", "clean_reference": True})
    configure_sampling(cfg, new, None, {"config": cfg})
    assert new.config == sampler.config


def test_rigid_transform_and_covariance():
    f = ENUFrame.at([31., -81., 10.])
    g = ENUFrame.at([30.997, -81.003, -20.])
    q, t = frame_transform(f, g)
    p = torch.randn(20, 3, dtype=torch.double)
    torch.testing.assert_close(g.to_ecef(p@q.T+t), f.to_ecef(p), atol=1e-8, rtol=0)
    s = torch.rand(20, 3, dtype=torch.double)
    quat = torch.randn(20, 4, dtype=torch.double)
    expected = q @ cov3d_from_scale_rotation(s, quat) @ q.T
    torch.testing.assert_close(cov3d_from_scale_rotation(s, rotate_quats(q, quat)), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA gsplat")
def test_split_render_matches_single_tile():
    pytest.importorskip("gsplat")
    from render.full_frame_gaussians import render_scene
    from render.enu_gaussians import given_pinhole
    camera = given_pinhole([[128., 0., 255.5], [0., 128., 255.5], [0., 0., 1.]], np.eye(4))
    field = torch.tensor([[0., 0., 2., .3, .3, .3, 1., 0., 0., 0., .95, 1., 0., 0.],
                          [0., 0., 4., .4, .4, .4, 1., 0., 0., 0., .95, 0., 1., 0.]], device="cuda")
    full = render_scene(field, camera, (64, 64), 64)
    tiles = render_scene(field, camera, (64, 64), 32)
    assert tiles[32, 32, 0] > tiles[32, 32, 1]
    np.testing.assert_allclose(tiles, full, atol=1e-5)


def test_real_rpc_refit_if_available(tmp_path):
    from pathlib import Path
    import yaml
    from dataset.enu_epoch_dataset import EpochENUSampler
    from dataset.io import scan_dataset_root
    from scripts.phase1_match import enu_data_config

    root = Path("data/test_total_frame_sat2world")
    if not root.exists():
        pytest.skip("local JAX example unavailable")
    cfg = yaml.safe_load(Path("default_configs/enu_stage3_normal_finetune_4090.yaml").read_text())
    data = enu_data_config(cfg)
    data["guided_crops"] = True
    sampler = EpochENUSampler(scan_dataset_root(root), data, 1473, 1)
    configure_sampling(cfg, sampler, None)
    sample = sampler._sample_crop(0, 0)
    _, a = sampler.draw_affine_observation(sample, 0, 23, augment_coordinates=False)
    _, b = sampler.draw_affine_observation(sample, 0, 23, augment_coordinates=False)
    _, c = sampler.draw_affine_observation(sample, 0, 24, augment_coordinates=False)
    assert torch.equal(a["inputs"]["images"], sample["inputs"]["images"])
    assert torch.equal(a["inputs"]["raymap"], b["inputs"]["raymap"])
    assert not torch.equal(a["inputs"]["raymap"], c["inputs"]["raymap"])
    for i, rec in enumerate(a["metadata"]["full_frame_perturbations"]):
        local = restrict(torch.tensor(rec["forward"], dtype=torch.double), a["metadata"]["windows"][i])
        torch.testing.assert_close(a["geometry"]["target_affines"][i], local.inverse())
        pixels = torch.tensor([[20., 30.], [300., 260.], [480., 440.]], dtype=torch.double)
        world, ok, _ = sample["geometry"]["cameras"][i].unproject_at_up(pixels, pixels.new_zeros(()))
        corrected, valid = a["geometry"]["cameras"][i].project(world, a["geometry"]["target_affines"][i])
        assert (ok & valid).all()
        torch.testing.assert_close(corrected, pixels, atol=.05, rtol=0)
        if not i:
            torch.testing.assert_close(local, torch.eye(3, dtype=torch.double))
    args = SimpleNamespace(reference_view=3, overlap=.25, height_m=-22., height_dsm=None,
                           max_supplements=0, source_views=4, groups_per_window=2)
    views = read_views(root, 72, tmp_path)
    ref, groups, masks, _ = plan_windows(views, args, .8)
    assert ref == 3 and len(groups) == 50 and masks[3].all()
    assert all(g["iou"] >= .8 and g["ids"][0] == ref for g in groups)


def test_auto_without_evidence_keeps_identity(monkeypatch):
    from geometry import enu_scene_calibration as calibration
    monkeypatch.setattr(calibration, "tracks", lambda *args: {})
    views = {i: SimpleNamespace(full_hw=(1024, 2048), rpc_path="test") for i in range(3)}
    matrix = np.eye(3)
    matrix[0, 2] = 5.
    chosen, report = calibration.calibrate(views, 0, {i: [((0, 0), matrix)] for i in views}, {}, "auto")
    for i in views:
        np.testing.assert_array_equal(chosen[i], np.eye(3))
    assert report[1]["reason"] == "insufficient_evidence"
    assert report[0]["reason"] == "reference"


def test_evaluation_auto_applies_neural_prediction_without_optical_gate(monkeypatch):
    from geometry import enu_scene_calibration as calibration
    from scripts.infer_full_frame import parse_args
    import sys

    base = ["infer", "--input", "data", "--scene-id", "1", "--output", "out",
            "--checkpoint", "model.pt", "--height-m", "0"]
    for extra, expected in (([], "auto"), (["--evaluate", "--correction", "auto"], "hybrid"),
                            (["--evaluate", "--correction", "verified"], "auto"),
                            (["--evaluate", "--correction", "identity"], "identity")):
        monkeypatch.setattr(sys, "argv", base+extra)
        assert parse_args().correction == expected
    monkeypatch.setattr(calibration, "tracks", lambda *a: pytest.fail("evaluation must use the neural prediction"))
    views = {i: SimpleNamespace(full_hw=(1024, 2048), rpc_path="test") for i in range(3)}
    shift = np.eye(3)
    shift[:2, 2] = [5., -3.]
    chosen, report = calibration.calibrate(views, 0, {0: [], 1: [((0, 0), shift)], 2: []}, {}, "hybrid")
    np.testing.assert_allclose(chosen[1], shift)
    np.testing.assert_array_equal(chosen[0], np.eye(3))
    np.testing.assert_array_equal(chosen[2], np.eye(3))
    assert report[1]["applied_max_shift_px"] == pytest.approx(np.hypot(5., 3.))
    assert report[2]["reason"] == "no_windows"


def test_full_frame_elevation_uses_shared_prediction_range(tmp_path, monkeypatch):
    from PIL import Image
    from engine import enu_full_frame as full
    from engine.height_visualization import height_image, height_range

    frame = SimpleNamespace(origin=torch.tensor([30., -81., 0.]),
                            to_geodetic=lambda xyz: torch.stack((xyz[:, 0]+30, xyz[:, 1]-81, xyz[:, 2]), -1))
    monkeypatch.setattr(full, "read_image_tif", lambda _: torch.zeros((3, 12, 15)))
    monkeypatch.setattr(full, "truth_metrics", lambda *a: {})
    views, work = {}, {}
    truth = np.tile(np.array([[0., 5., 10.], [np.nan, 20., -5.]], dtype=np.float32), (6, 5))
    for i, values in enumerate(([[0., 2., 5.], [0., 4., 3.]], [[5., 7., 10.], [2., 8., 9.]])):
        path = tmp_path/f"truth_{i}.tif"
        full.write_map(path, truth)
        views[i] = SimpleNamespace(height_path=path, image_path="rgb")
        xyz = np.zeros((12, 15, 3), np.float32)
        xyz[..., 2] = np.tile(values, (6, 5))
        valid = np.ones((12, 15), bool)
        valid[1::2, ::3] = False
        empty = np.zeros((12, 15), np.float32)
        work[i] = dict(xyz=xyz, valid=valid, hits=empty, conflicts=empty, count=empty,
                       reprojection=empty, spread=empty)
    work[0]["xyz"][0, 0, 2] = -1000.
    work[1]["xyz"][0, 2, 2] = 1000.
    pooled = np.concatenate([v["xyz"][..., 2][v["valid"]] for v in work.values()])
    _, scene = full.export_geometry(tmp_path, work, views, frame, SimpleNamespace(evaluate=True), "cpu")
    np.testing.assert_allclose(scene["height_color_range_m"], np.percentile(pooled, [1, 99]))
    assert scene["height_color_range_m"] == (0., 10.) and scene["height_color_percentiles"] == (1, 99)
    directory = tmp_path/"geometry"
    pred = [np.array(Image.open(directory/f"view_{i}"/"height.png")) for i in views]
    gt = [np.array(Image.open(directory/f"view_{i}"/"height_truth.png")) for i in views]
    np.testing.assert_array_equal(gt[0], gt[1])
    np.testing.assert_array_equal(pred[0][0, 0], gt[0][0, 0])
    np.testing.assert_array_equal(pred[0][0, 2], pred[1][0, 0])
    np.testing.assert_array_equal(pred[1][0, 2], gt[0][1, 1])
    np.testing.assert_array_equal(gt[0][1, 0], [0, 0, 0])
    np.testing.assert_array_equal(gt[0][0, 0], [8, 25, 100])
    np.testing.assert_array_equal(gt[0][0, 2], [255, 236, 45])
    assert height_range(np.array([np.nan]), [True]) is None
    values = np.arange(101, dtype=float)
    assert height_range(values, np.ones_like(values, bool)) == (1., 99.)
    assert np.array(height_image(np.full((2, 2), 5.), np.ones((2, 2)), (5., 5.))).any()


def test_window_elevation_uses_unfused_predictions_and_source_crop(tmp_path):
    from PIL import Image
    from engine import enu_full_frame as full
    from engine.height_visualization import height_image

    root = tmp_path/"blocks"
    frame = SimpleNamespace(to_geodetic=lambda xyz: xyz)
    views = {}
    truth = np.arange(32*32, dtype=np.float32).reshape(32, 32)
    for i in (4, 17):
        path = tmp_path/f"truth_{i}.tif"
        full.write_map(path, truth + i)
        views[i] = SimpleNamespace(height_path=path)
    group = dict(cache="000007.pt", ids=[4, 17], windows=[(1, 2, 12, 12), (10, 11, 12, 12)])
    xyz = torch.zeros(2, 12, 12, 3)
    xyz[0, ..., 2] = torch.arange(144).reshape(12, 12)
    xyz[1, ..., 2] = xyz[0, ..., 2]+30.
    valid = torch.ones(2, 12, 12, dtype=torch.bool)
    valid[0, 0, 0] = False
    xyz[0, 0, 0, 2] = -9999.
    record = full.export_window_heights(root, group, xyz, valid, frame, views, evaluate=True, open_height=lambda _: None)
    bounds = np.percentile(xyz[..., 2][valid].numpy(), (1, 99))
    np.testing.assert_allclose(record["height_color_range_m"], bounds)
    assert record["height_color_percentiles"] == (1, 99) and record["included_in_fusion"]
    for j, row in enumerate(record["views"]):
        r, c, h, w = row["window_rc_hw"]
        directory = root/record["directory"]
        expected = height_image(truth[r:r+h, c:c+w]+row["view_id"], np.ones((h,w), bool), bounds)
        np.testing.assert_array_equal(np.asarray(Image.open(directory/row["truth"])), np.asarray(expected))
        predicted = height_image(xyz[j, ..., 2], valid[j], bounds)
        np.testing.assert_array_equal(np.asarray(Image.open(directory/row["prediction"])), np.asarray(predicted))
    group["cache"] = "000008.pt"
    group["failure"] = "corrected footprint below threshold"
    xyz[..., 2] += 1000.
    other = full.export_window_heights(root, group, xyz, valid, frame, views, evaluate=False, open_height=lambda _: None)
    np.testing.assert_allclose(other["height_color_range_m"], bounds+1000.)
    assert other["status"] == "rejected" and not other["included_in_fusion"]


def test_block_overviews_show_exact_windows_and_all_duplicate_ids(tmp_path, monkeypatch):
    import cv2
    from PIL import Image
    from engine import full_frame_block_index as index

    views = {4: SimpleNamespace(image_path="view4", full_hw=(1024, 1024)),
             77: SimpleNamespace(image_path="view77", full_hw=(1024, 1024))}
    monkeypatch.setattr(index, "read_image_tif", lambda *a, **kw: (torch.full((3, 1024, 1024), .4), None))
    blocks = [dict(block_id=f"block_{i:06d}", status=status, views=[dict(view_id=4, window_rc_hw=window)])
              for i, (status, window) in enumerate((
                  ("fused", [80, 90, 512, 512]), ("rejected", [80, 90, 512, 512]),
                  ("not_encoded", [200, 250, 512, 512]), ("fused", [80, 91, 512, 512])))]
    captions = []
    put_text = cv2.putText

    def capture(image, text, *args):
        captions.append(text)
        return put_text(image, text, *args)

    monkeypatch.setattr(cv2, "putText", capture)
    outputs = index.export_block_overviews(tmp_path, views, blocks)
    assert outputs["4"] == ["overviews/view_4_blocks.png"]
    assert outputs["77"] == ["overviews/view_77_blocks.png"]
    assert any("000000 / 000001 (R)" == text for text in captions)
    assert "000002 (X)" in captions and "000003" in captions
    assert "No planned blocks" in captions
    rgb = np.asarray(Image.open(tmp_path/outputs["4"][0]))
    assert rgb.shape == (1024, 1024, 3)
    # Independently check the lower edge of the unique window, and an untouched pixel.
    np.testing.assert_array_equal(rgb[711, 500], index._COLORS[2])
    np.testing.assert_array_equal(rgb[10, 10], [102,102,102])


def test_dense_window_index_keeps_every_label_without_overlap():
    from engine.full_frame_block_index import _layout

    windows = {(i, i, 64, 64): [(f"block_{i:06d}", "fused")] for i in range(20)}
    pages = _layout(windows, (128,128), .5, 1, 4)
    captions = [text for page in pages for item in page for text in item[3]]
    assert len(pages) > 1 and set(captions) == {f"{i:06d}" for i in range(20)}
    for page in pages:
        for i, item in enumerate(page):
            x, y, x1, y1 = item[2]
            assert all(x1 <= p[2][0] or x >= p[2][2] or y1 <= p[2][1] or y >= p[2][3] for p in page[:i])


def test_full_frame_default_render_policy(tmp_path, monkeypatch):
    import sys
    from engine import enu_full_frame as full
    from render import full_frame_gaussians as renderer
    from scripts.infer_full_frame import parse_args

    base = ["infer", "--input", "data", "--scene-id", "1", "--output", str(tmp_path),
            "--checkpoint", "model.pt", "--height-m", "0"]
    monkeypatch.setattr(sys, "argv", base)
    args = parse_args()
    assert args.low_side == 8192 and not args.render_satellites
    monkeypatch.setattr(sys, "argv", base+["--low-side", "32", "--render-satellites"])
    assert parse_args().render_satellites
    args.low_side = 32
    calls = []

    def render(field, camera, hw, tile):
        calls.append((hw, tile))
        return np.ones((*hw, 6), dtype=np.float32)

    monkeypatch.setattr(renderer, "render_scene", render)
    for name in ("e20_a0", "e90_a0", "satellite_1"):
        directory = tmp_path/"renders"/name
        directory.mkdir(parents=True)
        (directory/"rgb.png").touch()
    (tmp_path/"renders"/"satellite_1"/"notes.txt").write_text("user notes")
    field = torch.tensor([[0., 0., 0.], [1., 2., 3.]])
    result = full.render_all(tmp_path, field, {1: object()}, {}, {}, args)
    assert list(result) == ["e45_a0", "e45_a90", "e45_a180", "e45_a270"]
    assert all(row["resolution_hw"] == [32, 32] and row["elevation_deg"] == 45 for row in result.values())
    assert calls == [((32, 32), args.render_tile)] * 4
    assert not (tmp_path/"renders"/"e20_a0").exists()
    assert not (tmp_path/"renders"/"e90_a0").exists()
    assert not (tmp_path/"renders"/"satellite_1"/"rgb.png").exists()
    assert (tmp_path/"renders"/"satellite_1"/"notes.txt").is_file()


def test_duplicate_and_outlier_influence():
    observations = [(o, np.eye(3)) for o in grid((1537, 1537), 5).tolist()]
    bad = np.eye(3)
    bad[0, 2] = 50.
    result, info = fit_scene(observations + [((768, 768), bad)]*100, (2048, 2048))
    assert info["windows"] == 25
    assert abs(result[0, 2]) < .1


def test_clean_legacy_sampler():
    sampler = SimpleNamespace(config={})
    configure_sampling({"train": {}}, sampler, None)
    assert sampler.config == {}
    with pytest.raises(ValueError):
        configure_sampling({"train": {}}, sampler, "full-frame")


def test_corrected_overlap():
    from geometry.enu_mosaic import corrected_overlap
    class Camera:
        def unproject_at_up(self, rc, up, matrix):
            x = rc-matrix[:2, 2]
            return x, torch.ones(len(x), dtype=torch.bool), None
    group = {"ids": [0, 1], "windows": [(10, 20, 512, 512)]*2}
    corrections = {0: np.eye(3), 1: np.eye(3)}
    corrections[1][1, 2] = 5
    assert corrected_overlap([Camera()]*2, group, corrections) == pytest.approx(507/517)

def test_rpc_projection_jacobian():
    from render.full_frame_gaussians import project_chunk

    class Camera:
        def project(self, p, jacobian):
            x, y, z = p.double().T
            row, col = x + y*z, 3*y + x*z
            ones = torch.ones_like(x)
            j = torch.stack((ones, z, y, z, 3*ones, x), 1).reshape(-1, 2, 3)
            return torch.stack((row, col), -1), z.isfinite(), j

    a = torch.tensor([[1., .01, 1.], [-.02, 1., 2.], [0., 0., 1.]], dtype=torch.double)
    camera = Camera(), a
    x = torch.tensor([[.1, .2, 2.], [.1, .2, 4.]], dtype=torch.double)
    _, j, depth, good = project_chunk(x, camera, 512, 8.)
    assert good.all() and depth[0] > depth[1]
    for k, offset in enumerate(torch.eye(3, dtype=torch.double)*.01):
        plus = project_chunk(x+offset, camera, 512, 8.)[0]
        minus = project_chunk(x-offset, camera, 512, 8.)[0]
        torch.testing.assert_close((plus-minus)/.02, j[..., k], atol=3e-5, rtol=1e-5)


def test_duplicate_fusion_and_opacity(tmp_path, monkeypatch):
    from geometry import enu_mosaic as mosaic
    from engine.enu_full_frame import assemble_field

    def predict(*args):
        xyz = torch.ones(1, 512, 512, 3)
        valid = torch.zeros(1, 512, 512, dtype=torch.bool)
        valid[:, 200:205, 230:234] = True
        attr = torch.ones(1, 512, 512, 11)
        attr[..., 7] = .6
        return xyz, xyz, valid, attr
    monkeypatch.setattr(mosaic, "window_predictions", predict)
    monkeypatch.setattr(mosaic, "corrected_overlap", lambda *args: 1.)
    for k in range(2):
        torch.save({"cameras": []}, tmp_path/f"{k}.pt")
    groups = [dict(ids=[0], windows=[(0, 0, 512, 512)], cache=f"{k}.pt") for k in range(2)]
    fields = []
    for n in (1, 2):
        work = mosaic.merge_windows(None, {"data": {"min_footprint_iou": .8}}, True, groups[:n],
                                    {0: SimpleNamespace(full_hw=(512, 512))}, {}, None, "cpu", None, tmp_path)
        zeros = np.zeros((512, 512), np.int16)
        work[0].update(hits=zeros, conflicts=zeros, density=zeros+1)
        fields.append(assemble_field(work, dict(center="final", opacity_reference_side=256,
                                                opacity_reference_budget=96000), tmp_path, "cpu"))
    assert len(fields[0]) == 20
    torch.testing.assert_close(fields[0], fields[1])


def test_window_export_includes_rejected_prediction_without_fusing_it(tmp_path, monkeypatch):
    from geometry import enu_mosaic as mosaic

    groups = [dict(ids=[0], windows=[(0, 0, 512, 512)], cache=f"{i:06d}.pt") for i in range(3)]
    for g in groups:
        torch.save({"cameras": []}, tmp_path/g["cache"])

    def predict(model, cfg, gaussian, saved, group, *args, include_attributes=True):
        i = int(group["cache"].split(".")[0])
        assert include_attributes == (i != 2)
        xyz = torch.zeros(1, 512, 512, 3)
        xyz[..., 2] = (1., 1.5, 20.)[i]
        valid = torch.zeros(1, 512, 512, dtype=torch.bool)
        valid[0, 200, 200] = True
        return xyz, xyz, valid, None

    monkeypatch.setattr(mosaic, "window_predictions", predict)
    monkeypatch.setattr(mosaic, "corrected_overlap", lambda cameras, group, _: .7 if group is groups[2] else 1.)
    exported = {}

    def export(group, xyz, valid):
        exported[group["cache"]] = (float(xyz[..., 2][valid][0]), "failure" in group)

    work = mosaic.merge_windows(None, {"data": {"min_footprint_iou": .8}}, False, groups,
                                {0: SimpleNamespace(full_hw=(512, 512))}, {}, None, "cpu", None, tmp_path,
                                export_window=export)
    assert exported == {"000000.pt": (1., False), "000001.pt": (1.5, False), "000002.pt": (20., True)}
    assert 1. <= work[0]["xyz"][200, 200, 2] <= 1.5
