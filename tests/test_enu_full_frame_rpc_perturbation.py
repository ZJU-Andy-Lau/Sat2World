"""Integrated clean-RPC test perturbation and immutable evaluation controls."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from dataset.full_frame_rpc_perturbation import draw_test_affine, load_test_rpcs, prepare_test_rpcs
from dataset.io import ViewRecord
from dataset.phase1_dataset import cached_rpc
from geometry.full_frame_affine import extent
from geometry.phase1_geometry import apply_pixel_transform, project, unproject


def truth_rpc(path):
    # Include an existing camera adjustment, so a wrong multiplication order
    # cannot pass a translation-only identity-gauge test.
    data = torch.zeros(170, dtype=torch.double)
    data[:10] = torch.tensor([512, 512, 30, -81, 0, 1000, 1000, .01, .01, 100], dtype=torch.double)
    data[[30, 70, 110, 150, 12, 51, 91, 132]] = 1.
    text = "".join(f"P{i}: {float(v):.17g}\n" for i, v in enumerate(data))
    offsets = (1.23, .0015, -.002, -2.1, -.0023, .001)
    text += "\nRFM_CORRECTION_PARAMETERS:\n"+"".join(f"A{i}: {v:.17g}\n" for i, v in enumerate(offsets))
    path.write_text(text)


@pytest.mark.parametrize("mode", ["mixed", "translation", "affine"])
def test_perturbation_magnitude_and_reproducibility(mode):
    for seed in range(8):
        a, kind = draw_test_affine(np.random.default_rng(seed), (2048, 1792), 7.5, mode)
        b, kind_b = draw_test_affine(np.random.default_rng(seed), (2048, 1792), 7.5, mode)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert kind == kind_b and extent(a, (2048, 1792)) == pytest.approx(7.5, abs=1e-10)
        assert torch.linalg.det(a[:2, :2]) > 0
        if mode == "translation":
            torch.testing.assert_close(a[:2, :2], torch.eye(2, dtype=torch.double))


def test_noisy_rpc_left_composition_and_resume(tmp_path):
    views = {}
    for i in (4, 77, 912):
        path = tmp_path / f"rpc_{i}.txt"
        truth_rpc(path)
        views[i] = ViewRecord(917, i, f"rgb_{i}", f"height_{i}", str(path), (2048, 1792))
    contents = {i: Path(v.rpc_path).read_bytes() for i, v in views.items()}
    out = tmp_path / "experiment"
    out.mkdir()
    noisy, record = prepare_test_rpcs(views, out, 917, (5., 5.), 19, "affine")
    assert all(row["max_corner_displacement_px"] == pytest.approx(5.) for row in record["views"].values())
    world = torch.tensor([[30.0012, -81.0023, 6.], [29.998, -80.997, -12.]], dtype=torch.double)
    eye = torch.eye(3, dtype=torch.double)
    for i, truth in views.items():
        assert Path(truth.rpc_path).read_bytes() == contents[i]
        D = torch.tensor(record["views"][str(i)]["forward"], dtype=torch.double)
        original, ok = project(cached_rpc(truth.rpc_path), world, eye)
        shifted, valid = project(cached_rpc(noisy[i].rpc_path), world, eye)
        assert (ok & valid).all()
        torch.testing.assert_close(shifted, apply_pixel_transform(original, D), atol=1e-8, rtol=0.)
        restored, valid = project(cached_rpc(noisy[i].rpc_path), world, D.inverse())
        torch.testing.assert_close(restored, original, atol=1e-8, rtol=0.)
        back, valid, _ = unproject(cached_rpc(noisy[i].rpc_path), shifted, world[:, 2], eye, tolerance=.003)
        assert valid.all()
        torch.testing.assert_close(back, world, atol=1e-8, rtol=0.)
        assert noisy[i].image_path == truth.image_path and noisy[i].height_path == truth.height_path
    _, repeated = prepare_test_rpcs(views, out, 917, (5., 5.), 19, "affine")
    assert repeated == record and load_test_rpcs(views, out) == noisy
    with pytest.raises(ValueError, match="changed"):
        prepare_test_rpcs(views, out, 917, (5., 5.), 20, "affine")
    anchor_out = tmp_path / "anchor"
    anchor_out.mkdir()
    _, anchored = prepare_test_rpcs(views, anchor_out, 917, (5., 5.), 19, "affine", clean_reference=77)
    assert anchored["views"]["77"]["max_corner_displacement_px"] == 0
    assert anchored["views"]["4"] == record["views"]["4"]


def test_rpc_test_defaults_and_clean_control(monkeypatch):
    from scripts.infer_full_frame import parse_args

    base = ["infer", "--input", "data", "--scene-id", "917", "--checkpoint", "model.pt", "--output", "out",
            "--height-m", "0"]
    for extra, expected in (([], [0., 0.]), (["--evaluate"], [3., 10.]),
                            (["--evaluate", "--rpc-perturb-px", "0"], [0., 0.]),
                            (["--evaluate", "--rpc-perturb-px", "6"], [6., 6.]),
                            (["--evaluate", "--track-truth-root", "truth"], [0., 0.])):
        monkeypatch.setattr(sys, "argv", base+extra)
        assert parse_args().rpc_perturb_px == expected
