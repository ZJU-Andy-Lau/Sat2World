"""Raw JAX conversion and sparse-ID whole-scene evaluation contracts."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import rasterio

from dataset.enu_full_frame import embedded_rpc, read_views
from dataset.io import read_height_tif, scan_dataset_root
from scripts.prepare_full_frame_data import prepare_dataset


def raw_view(directory, suffix="013", *, xyz_suffix=None):
    directory.mkdir(parents=True)
    rgb_path = directory / f"JAX_Tile_123_RGB_{suffix}.tif"
    xyz_path = directory / f"JAX_Tile_123_XYZ_{xyz_suffix or suffix}.tif"
    height, width = 16, 17
    rgb = (np.arange(3 * height * width) % 255).astype(np.uint8).reshape(3, height, width) + 1
    tags = {key: str(value) for key, value in zip(
        ("LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF", "LINE_SCALE", "SAMP_SCALE",
         "LAT_SCALE", "LONG_SCALE", "HEIGHT_SCALE"), (4, 4, 30, -81, 0, 4, 4, .01, .01, 100))}
    for key, index in (("LINE_NUM_COEFF", 2), ("SAMP_NUM_COEFF", 1), ("LINE_DEN_COEFF", 0), ("SAMP_DEN_COEFF", 0)):
        tags[key] = " ".join("1" if i == index else "0" for i in range(20))
    with rasterio.open(rgb_path, "w", driver="GTiff", count=3, height=height, width=width, dtype="uint8") as dst:
        dst.write(rgb)
        dst.update_tags(ns="RPC", **tags)
    xyz = np.ones((3, height, width), dtype=np.float32)
    xyz[2] = np.arange(height * width).reshape(height, width) - 10
    xyz[0, 0, 0], xyz[1, 0, 1], xyz[2, 0, 2] = np.nan, -9999, np.nan
    with rasterio.open(xyz_path, "w", driver="GTiff", count=3, height=height, width=width,
                       dtype="float32", nodata=-9999) as dst:
        dst.write(xyz)
    return rgb_path, rgb, xyz


@pytest.mark.parametrize("rgb_mode", ["copy", "symlink"])
def test_conversion_preserves_sparse_ids_rgb_rpc_and_height(tmp_path, rgb_mode):
    root, out = tmp_path / "raw", tmp_path / "prepared"
    records = {}
    for scene, view in ((90, 27), (4, 20), (4, 3)):
        records[scene, view] = raw_view(root / f"scene_{scene:04d}" / f"view_{view:03d}")
    manifest = prepare_dataset(root, out, rgb_mode=rgb_mode, workers=2)
    assert (manifest["num_scenes"], manifest["num_views"]) == (2, 3)
    assert [(s.scene_id, [v.view_id for v in s.views]) for s in scan_dataset_root(out)] == [(4, [3, 20]), (90, [27])]
    for scene in (4, 90):
        views = read_views(out, scene, tmp_path)
        for view_id, view in views.items():
            rgb_path, rgb, xyz = records[scene, view_id]
            assert Path(view.image_path).is_symlink() == (rgb_mode == "symlink")
            assert Path(view.image_path).read_bytes() == rgb_path.read_bytes()
            with rasterio.open(rgb_path) as rgb_src, rasterio.open(view.image_path) as rgb_dst:
                np.testing.assert_array_equal(rgb_dst.read(), rgb)
                assert Path(view.rpc_path).read_text() == embedded_rpc(rgb_src.tags(ns="RPC"))
            height, valid = read_height_tif(view.height_path)
            expected = np.isfinite(xyz).all(0) & (xyz != -9999).all(0)
            np.testing.assert_array_equal(valid[0].numpy().astype(bool), expected)
            np.testing.assert_array_equal(height[0].numpy()[expected], xyz[2][expected])
    saved = out / "scene_4" / "view_20" / "height_4_20.tif"
    mtime = saved.stat().st_mtime_ns
    assert prepare_dataset(root, out, rgb_mode=rgb_mode, workers=2, resume=True) == manifest
    assert saved.stat().st_mtime_ns == mtime


def test_ambiguous_ids_and_mismatched_observations_are_rejected(tmp_path):
    data = tmp_path / "raw"
    raw_view(data / "scene_003" / "view_18", xyz_suffix="999")
    with pytest.raises(ValueError, match="same observation"):
        prepare_dataset(data, tmp_path / "bad", workers=1)
    assert not (tmp_path / "bad" / "scene_3" / "view_18").exists()
    (data / "scene_3").mkdir()
    with pytest.raises(ValueError, match="duplicate scene ID 3"):
        prepare_dataset(data, tmp_path / "duplicate", workers=1)


def test_dataset_inference_loads_model_once_and_reports_all_ids(tmp_path, monkeypatch):
    from scripts import infer_full_frame as inference

    root, output = tmp_path / "input", tmp_path / "results"
    for scene in (102, 8, 91):
        (root / f"scene_{scene:04d}").mkdir(parents=True)
    omega = tmp_path / "omega.pt"
    omega.touch()
    monkeypatch.setattr(sys, "argv", ["infer_full_frame", "--input", str(root), "--all-scenes",
                                      "--checkpoint", "model.pt", "--omega-weights", str(omega),
                                      "--output", str(output), "--height-mode", "reference-p20"])
    immutable = {"weight_sha256": "123", "omega_commit": "abc"}
    monkeypatch.setattr(inference.torch, "load", lambda *a, **k: {"config": {}, "immutable": immutable,
                                                                 "progress": {"step": 17}})
    monkeypatch.setattr(inference, "checkpoint_kind", lambda state: ("geometry", {}))
    monkeypatch.setattr(inference, "stage3", lambda cfg: True)
    monkeypatch.setattr(inference, "resolve_precision", lambda *a: "fp16")
    monkeypatch.setattr(inference, "run_metadata", lambda path: {"weights_sha256": "123", "omega_commit": "abc"})
    loaded, calls = [], []
    model = object()

    def load(*args):
        loaded.append(True)
        return model

    def infer(args, cached_model, cfg, kind, device, precision, checkpoint_step, *, scene_dir):
        assert cached_model is model and device.index == 0 and checkpoint_step == 17
        assert scene_dir.name == f"scene_{args.scene_id:04d}"
        assert args.output == output / f"scene_{args.scene_id}"
        calls.append(args.scene_id)
        if args.scene_id == 91:
            raise ValueError("no valid overlapping groups")
        return {"groups": 3}

    monkeypatch.setattr(inference, "load_model", load)
    monkeypatch.setattr(inference, "infer_scene", infer)
    with pytest.raises(RuntimeError, match="1/3 scenes failed"):
        inference.main()
    assert loaded == [True] and calls == [8, 91, 102]
    summary = json.loads((output / "dataset_summary.json").read_text())
    assert summary["processed"] == 3 and summary["failed"] == 1
    assert [s["status"] for s in summary["scenes"]] == ["complete", "failed", "complete"]
