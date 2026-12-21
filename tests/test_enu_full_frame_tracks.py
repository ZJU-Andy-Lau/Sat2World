"""Control-track geometry, free intersection and report consistency."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from geometry.enu_rpc import ENUFrame
from geometry.full_frame_tracks import ControlTracks, build_tracks, triangulate_tracks
from geometry.phase1_geometry import apply_pixel_transform


class LinearRPC:
    HEIGHT_OFF = 0.

    def __init__(self, sensitivity, bias=None):
        self.sensitivity = torch.tensor(sensitivity, dtype=torch.double)
        self.bias = torch.eye(3, dtype=torch.double) if bias is None else torch.as_tensor(bias, dtype=torch.double)

    def project_with_denominators(self, lat, lon, height):
        rc = torch.stack(((lat-30.)*100000. + 128., (lon+81.)*100000. + 160.), -1)
        rc = apply_pixel_transform(rc + height[..., None]*self.sensitivity, self.bias)
        return rc[:, 1], rc[:, 0], torch.ones_like(lat), torch.ones_like(lat)

    def RPC_PHOTO2OBJ(self, samp, line, height):
        rc = apply_pixel_transform(torch.stack((line, samp), -1), self.bias.inverse()) - height[..., None]*self.sensitivity
        return (rc[:, 0]-128.)/100000.+30., (rc[:, 1]-160.)/100000.-81.


@pytest.fixture
def scene(tmp_path, monkeypatch):
    from geometry import full_frame_tracks as geometry
    from engine import full_frame_track_evaluation as evaluation

    ids, hw = (4, 23, 77, 912), (256, 320)
    clean, noisy, views, truth_views, matrices = {}, {}, {}, {}, {}
    for i, sensitivity in zip(ids, ((0., 0.), (.5, -.25), (-.35, .45), (.3, .55))):
        clean[i] = LinearRPC(sensitivity)
        d = np.eye(3)
        if i != ids[0]:
            d[:2, :2] += np.array(((i % 3 * .004, -.002), (.003, -.003)))
            d[:2, 2] = (6. if i % 2 else -4., -5. if i % 3 else 3.)
        noisy[i], matrices[i] = LinearRPC(sensitivity, d), np.linalg.inv(d)
        for name, collection in (("input", views), ("truth", truth_views)):
            rpc = tmp_path/f"{name}_{i}.txt"
            rpc.write_text(name)
            collection[i] = SimpleNamespace(view_id=i, full_hw=hw, rpc_path=str(rpc), image_path=f"rgb_{i}", height_path=f"h_{i}")

    def height(path):
        h = torch.full((1, *hw), 7.)
        if path == "h_912":
            h[:, :80, :110] = 25.  # Occlusion inconsistent with the other views.
        return h, torch.ones_like(h)

    def image(path, *, return_valid_mask=False):
        rgb = torch.full((3, *hw), .5)
        return (rgb, torch.ones(hw, dtype=torch.bool)) if return_valid_mask else rgb

    monkeypatch.setattr(geometry, "read_height_tif", height)
    monkeypatch.setattr(geometry, "read_image_tif", image)
    monkeypatch.setattr(evaluation, "read_image_tif", image)
    monkeypatch.setattr(evaluation, "read_views", lambda *a, **kw: truth_views)
    by_path = {v.rpc_path: noisy[i] for i, v in views.items()} | {v.rpc_path: clean[i] for i, v in truth_views.items()}
    monkeypatch.setattr(evaluation, "cached_rpc", by_path.__getitem__)
    return views, truth_views, noisy, clean, matrices, ENUFrame.at([30., -81., 0.])


def test_truth_tracks_and_unconstrained_intersection(scene):
    views, truth_views, noisy, clean, matrices, frame = scene
    tracks = build_tracks(truth_views, clean, frame, count=160)
    assert len(tracks.truth) == 160 and (tracks.visible.sum(1) >= 3).all()
    assert (~tracks.visible[:, -1]).any() and tracks.visible[:, -1].any()
    repeated = build_tracks(truth_views, clean, frame, count=160)
    torch.testing.assert_close(tracks.truth, repeated.truth)
    torch.testing.assert_close(tracks.pixels, repeated.pixels, equal_nan=True)
    baseline = triangulate_tracks(tracks, noisy, frame, {i: np.eye(3) for i in views})
    corrected = triangulate_tracks(tracks, noisy, frame, matrices)
    assert set(baseline.status) == set(corrected.status) == {"ok"}
    before = (baseline.projected - tracks.pixels).norm(dim=-1)[tracks.visible]
    after = (corrected.projected - tracks.pixels).norm(dim=-1)[tracks.visible]
    assert float(before.mean()) > 1. and float(after.max()) < 1e-4
    assert (corrected.points-tracks.truth).norm(dim=-1).max() < 1e-3
    assert torch.isnan(corrected.projected[~tracks.visible]).all()
    shifted = ControlTracks(tracks.view_ids, tracks.anchor, tracks.truth+1000., tracks.pixels, tracks.visible)
    torch.testing.assert_close(triangulate_tracks(shifted, noisy, frame, matrices).points, corrected.points)


def test_weak_geometry_is_reported():
    rpc = {i: LinearRPC((0., 0.)) for i in (8, 17, 19)}
    frame = ENUFrame.at([30., -81., 0.])
    obs = torch.tensor([[[100., 120.]]*3], dtype=torch.double)
    tracks = ControlTracks(tuple(rpc), torch.tensor([8]), torch.tensor([[100., 100., 75.]]), obs,
                           torch.ones((1, 3), dtype=torch.bool))
    result = triangulate_tracks(tracks, rpc, frame, {i: np.eye(3) for i in rpc})
    assert result.status == ("weak_geometry",)
    assert torch.isnan(result.points).all() and torch.isnan(result.projected).all()


def test_rpc_file_adjustment_preserves_double_precision():
    from geometry.rpc import RPCModelParameterTorch

    data = torch.zeros(170, dtype=torch.double)
    data[:10] = torch.tensor([0, 0, 30, -81, 0, 1000, 1000, .01, .01, 100], dtype=torch.double)
    data[[30, 70, 110, 150, 12, 51, 91, 132]] = 1.
    parameters = (2.4321532, .00131, -.00227, -3.7462351, .00315, .00443)
    text = "".join(f"P{i}: {float(v):.17g}\n" for i, v in enumerate(data))
    text += "\nRFM_CORRECTION_PARAMETERS:\n" + "".join(f"A{i}: {v:.17g}\n" for i, v in enumerate(parameters))
    rpc = RPCModelParameterTorch()
    rpc.load_from_text(text)
    a, b, c, d, e, f = parameters
    expected = torch.tensor([[1-c, -b, -a], [-f, 1-e, -d]], dtype=torch.double)
    torch.testing.assert_close(rpc.adjust_params, expected, atol=1e-12, rtol=0.)


def test_report_uses_one_shared_track_set_and_exports_every_view(scene, tmp_path):
    from engine.full_frame_track_evaluation import evaluate_calibration_tracks, pooled_track_statistics

    views, _, _, _, matrices, frame = scene
    args = SimpleNamespace(scene_id=917, track_truth_root=Path("clean"), track_count=140,
                           track_min_views=3, track_height_tolerance=3., track_surface_relief=6., track_arrow_scale=10.)
    output = tmp_path / "report"
    result = evaluate_calibration_tracks(views, frame, matrices, output, args)
    assert result["status"] == "complete" and result["paired_tracks"] == 140
    assert not result["truth_rpc_same_as_input"]
    assert result["overall"]["before"]["mean_px"] > 1.
    assert result["overall"]["after"]["mean_px"] < 1e-4
    assert result["correction_status"] == "applied"
    assert result["applied_correction_views"]
    with (output / "observations.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == result["paired_observations"] == result["observations"]
    for row in rows:
        for name in ("before", "after"):
            dr = float(row[f"{name}_row"])-float(row["truth_row"])
            dc = float(row[f"{name}_col"])-float(row["truth_col"])
            assert np.hypot(dr, dc) == pytest.approx(float(row[f"{name}_error_px"]))
    with (output / "tracks.csv").open() as file:
        track_rows = list(csv.DictReader(file))
    assert len(track_rows) == 140 and all(r["after_ellipsoid_m"] for r in track_rows)
    with (output / "views.csv").open() as file:
        assert [int(r["view_id"]) for r in csv.DictReader(file)] == list(views)
    for i in views:
        for name in ("corrected", "before_x10", "corrected_x10"):
            with Image.open(output / f"view_{i}_{name}.png") as image:
                assert image.size == (320, 256)
    assert (output / "track_view_errors_px.csv").is_file()
    pooled = pooled_track_statistics([output, output])
    assert pooled["paired_observations"] == 2*result["paired_observations"]
    assert pooled["overall"]["before"]["median_px"] == result["overall"]["before"]["median_px"]
    identity = {i: np.eye(3) for i in views}
    unchanged = evaluate_calibration_tracks(views, frame, identity, tmp_path/"identity", args)
    assert unchanged["correction_status"] == "identity_only"
    assert unchanged["applied_correction_views"] == []
    assert unchanged["overall"]["before"] == unchanged["overall"]["after"]


def test_residual_arrow_has_visible_shaft_and_outline(tmp_path):
    from engine.full_frame_track_evaluation import _arrows

    image = np.full((2048, 2048, 3), 180, dtype=np.uint8)
    truth = np.array([[1000., 1000.]])
    projected = np.array([[1000., 1005.]])
    path = tmp_path/"residual.png"
    _arrows(image, truth, projected, path, 10.)
    with Image.open(path) as saved:
        assert saved.size == (2048, 2048)
        rgb = np.asarray(saved)
    shaft = rgb[990:1011, 1025]
    assert (shaft == (255, 55, 75)).all(-1).sum() >= 6
    assert (shaft == (0, 0, 0)).all(-1).any()
    np.testing.assert_array_equal(rgb[1000, 1045], (255, 55, 75))
    np.testing.assert_array_equal(rgb[1000, 1062], (180, 180, 180))


def test_short_arrows_preserve_direction_and_color_without_labels(tmp_path, monkeypatch):
    import cv2
    from engine import full_frame_track_evaluation as evaluation

    captions, vectors = [], []
    put_text = cv2.putText
    draw_arrow = evaluation._draw_arrow

    def capture(image, text, pos, *args):
        captions.append((text, pos))
        return put_text(image, text, pos, *args)

    def capture_arrow(image, point, direction, length, width, color):
        if point[0] < 1000:
            vectors.append((length, direction.copy(), color))
        return draw_arrow(image, point, direction, length, width, color)

    monkeypatch.setattr(cv2, "putText", capture)
    monkeypatch.setattr(evaluation, "_draw_arrow", capture_arrow)
    image = np.full((2048, 2048, 3), 180, dtype=np.uint8)
    truth = np.array([[row, 500.] for row in (100, 200, 300, 400, 500, 600)])
    projected = truth + np.array([[0, .01], [0, 1.], [0, 3.], [0, 3.01], [0, 0], [np.nan, np.nan]])
    path = tmp_path/"short.png"
    evaluation._arrows(image, truth, projected, path, 1.)
    rgb = np.asarray(Image.open(path))
    np.testing.assert_allclose([v[0] for v in vectors], [.01, 1., 3., 3.01])
    np.testing.assert_allclose([v[1] for v in vectors], np.tile([0.,1.], (4,1)))
    assert [v[2] for v in vectors] == [(60,235,90), (255,235,0), (255,235,0), (255,55,75)]
    for row in (100, 200, 300, 400):
        np.testing.assert_array_equal(rgb[row, 512], (180,180,180))
        np.testing.assert_array_equal(rgb[row, 487], (180,180,180))
    np.testing.assert_array_equal(rgb[500, 512], (180,180,180))
    np.testing.assert_array_equal(rgb[600, 512], (180,180,180))
    assert captions and all(x > 1024 and y > 1024 for _, (x,y) in captions)
    assert {"< 1 px", "1 - 3 px", "> 3 px", "Zero residual", "No intersection"} <= {s for s,_ in captions}


def test_residual_legend_uses_requested_scale_and_proportional_lengths(tmp_path, monkeypatch):
    import argparse
    import cv2
    from engine.full_frame_track_evaluation import _arrows, _legend_scale, add_track_arguments

    parser = argparse.ArgumentParser()
    add_track_arguments(parser)
    assert parser.parse_args([]).track_arrow_scale == 20.
    assert parser.parse_args(["--track-arrow-scale", "35"]).track_arrow_scale == 35.
    assert _legend_scale(20., 106) == (5., 100)
    for scale in (1., 10., 20., 35., 100.):
        residual, length = _legend_scale(scale, 100)
        assert length == round(residual*scale) and 0 < length <= 100
    texts, bars = [], []
    put_text, line = cv2.putText, cv2.line

    def capture_text(image, value, pos, *args):
        texts.append((value, pos))
        return put_text(image, value, pos, *args)

    def capture_line(image, start, end, color, *args):
        if color == (255,255,255) and start[1] == end[1]:
            bars.append((start, end))
        return line(image, start, end, color, *args)

    monkeypatch.setattr(cv2, "putText", capture_text)
    monkeypatch.setattr(cv2, "line", capture_line)
    image = np.full((2048,2048,3), 180, dtype=np.uint8)
    truth = np.array([[500., 500.], [600., 500.]])
    path = tmp_path/"x20.png"
    _arrows(image, truth, truth+np.array([[0., .1], [0., 3.]]), path, 20.)
    rgb = np.asarray(Image.open(path))
    assert np.any(rgb[500, 500:503] != 180)
    np.testing.assert_array_equal(rgb[500, 510], (180,180,180))
    np.testing.assert_array_equal(rgb[600, 555], (255,235,0))
    np.testing.assert_array_equal(rgb[600, 570], (180,180,180))
    assert {"Residual arrows x20", "5 px residual", "Length = residual x scale"} <= {t for t,_ in texts}
    assert len(bars) == 1 and bars[0][1][0]-bars[0][0][0] == 100
    assert all(x > 1024 and y > 1024 for _, (x,y) in texts)


def test_arrow_geometry_has_exact_tail_and_tip_for_any_length():
    from engine.full_frame_track_evaluation import _arrow_polygon

    point = np.array([100.125, 200.375])
    for delta in (np.array([.01, 0.]), np.array([.25, -.4]), np.array([1., 2.]), np.array([-3., -4.])):
        error = np.linalg.norm(delta)
        direction = delta/error
        for scale in (1., 20., 35.5):
            length = scale*error
            for outline in (0, 2):
                vertices = _arrow_polygon(point, direction, length, 6, outline)
                np.testing.assert_allclose(vertices[3], point+scale*delta, atol=1e-12, rtol=0.)
                longitudinal = (vertices-point) @ direction
                assert longitudinal.min() == pytest.approx(0., abs=1e-12)
                assert longitudinal.max() == pytest.approx(length, abs=1e-12)


def test_truth_tracks_are_saved_before_noise_and_reused(scene, tmp_path, monkeypatch):
    from engine import full_frame_track_evaluation as evaluation

    _, truth_views, _, _, _, frame = scene
    monkeypatch.setattr(evaluation, "_reference_origin", lambda *a: frame.origin)
    args = SimpleNamespace(track_count=130, track_min_views=3, track_height_tolerance=3., track_surface_relief=6.)
    out = tmp_path / "fixed"
    original_frame, original = evaluation.prepare_truth_tracks(truth_views, out, args)
    assert len(original.truth) == 130 and (out / "truth_tracks.npz").is_file()
    monkeypatch.setattr(evaluation, "build_tracks", lambda *a: pytest.fail("fixed tracks must be reused"))
    reused_frame, reused = evaluation.prepare_truth_tracks(truth_views, out, args)
    torch.testing.assert_close(original_frame.origin, reused_frame.origin, atol=0, rtol=0)
    torch.testing.assert_close(original.pixels, reused.pixels, equal_nan=True, atol=0, rtol=0)
    torch.testing.assert_close(original.truth, reused.truth, atol=0, rtol=0)
    args.track_count = 140
    with pytest.raises(ValueError, match="settings"):
        evaluation.prepare_truth_tracks(truth_views, out, args)
