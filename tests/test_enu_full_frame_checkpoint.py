"""Optional regression with real weights, a known image-space bias, and fresh window planning."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


@pytest.mark.skipif(not os.environ.get("SAT2WORLD_FULL_FRAME_CHECKPOINT"), reason="opt-in GPU scene 72 regression")
def test_injected_scene_72(tmp_path, monkeypatch):
    from dataset.enu_full_frame import read_views
    from dataset.phase1_dataset import cached_rpc
    from geometry.enu_rpc import ENUFrame, fit_enu_rpc
    from geometry.enu_scene_calibration import calibrate
    from geometry.full_frame_affine import apply, grid
    from scripts.infer_full_frame import main

    checkpoint = os.environ["SAT2WORLD_FULL_FRAME_CHECKPOINT"]
    root = Path("data/test_total_frame_sat2world")
    views = read_views(root, 72, tmp_path)
    perturb = np.repeat(np.eye(3)[None], 5, axis=0)
    perturb[0, :2, :2] += [[.0005, .0004], [-.0006, .0002]]
    perturb[[0, 1, 2, 4], :2, 2] = [[4., -5.], [-4., 3.], [5., 3.], [-3., -5.]]
    perturb[0, :2, 2] -= (perturb[0, :2, :2]-np.eye(2)) @ np.array([1023.5, 1023.5])
    monkeypatch.setattr(sys, "argv", ["infer_full_frame", "--input", str(root), "--scene-id", "72",
                         "--checkpoint", checkpoint, "--reference-view", "3", "--height-mode", "reference-p20",
                         "--output", str(tmp_path), "--encode-only", "--max-supplements", "0"])
    previous_threads = torch.get_num_threads()
    try:
        cached_rpc.cache_clear()
        for i, v in views.items():
            rpc = cached_rpc(v.rpc_path)
            rpc.Update_Adjust(np.linalg.inv(perturb[i])[:2])
            np.testing.assert_allclose(rpc.adjust_params_inv.numpy(), perturb[i, :2], atol=1e-9)
        main()
        obs = {i: [] for i in views}
        for line in (tmp_path/"windows.jsonl").read_text().splitlines():
            group = json.loads(line)
            assert "failure" not in group and group["iou"] >= .8
            for i, w, c in zip(group["ids"], group["windows"], group["correction"], strict=True):
                obs[i].append((w, np.array(c)))
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
        frame = ENUFrame.at(json.loads((tmp_path/"run.json").read_text())["scene_origin"])
        rpcs = {i: fit_enu_rpc(cached_rpc(v.rpc_path), frame, v.full_hw, cfg["data"]["fit"])[0]
                for i, v in views.items()}
        chosen, report = calibrate(views, 3, obs, rpcs, "auto")
        np.testing.assert_array_equal(chosen[3], np.eye(3))
        p = grid((2048, 2048), 41)
        errors = {}
        for method in ("identity", "translation", "center", "grid", "hybrid", "auto"):
            values = []
            for i in (0, 1, 2, 4):
                a = chosen[i] if method == "auto" else np.eye(3)
                if method not in ("identity", "auto"):
                    a = np.array(report[i]["candidates"][method]["matrix"])
                values.append(np.linalg.norm(apply(a, apply(perturb[i], p))-p, axis=1))
            errors[method] = np.mean(values)
            print(method, errors[method], "p95", np.quantile(values, .95), "views", np.mean(values, axis=1))
        assert errors["auto"] < errors["identity"]
    finally:
        cached_rpc.cache_clear()
        torch.set_num_threads(previous_threads)
