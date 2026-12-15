from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dataset.enu_epoch_dataset import EpochENUSampler
from dataset.phase1_dataset import UnusableCrop
from engine.enu_evaluation import EvaluationSamples, error_distribution
from engine.enu_evaluation_render import _gradient_error, _region_metrics
from scripts.evaluate_enu import _summary, checkpoint_kind
from loss.phase1_objective import MatchStatistics


def test_checkpoint_kind_uses_stored_head():
    config = {"pipeline": "enu", "training_stage": "geometry",
              "data": {"min_footprint_iou": .8}, "geometry": {"reconstruct_enu": True},
              "stage4": {"appearance": "multiview"}}
    state = {"phase": "enu_stage4_gaussians_v1", "config": config, "model": {"geometry": {"weight": 1}}}
    assert checkpoint_kind(state) == ("geometry", {"weight": 1})
    state["model"]["multiview_decoder"] = {"weight": 2}
    assert checkpoint_kind(state)[0] == "gaussians"
    state["model"]["gaussian"] = {"weight": 3}
    with pytest.raises(ValueError, match="inconsistent"):
        checkpoint_kind(state)


def test_heldout_views_and_retry_never_change_the_paired_sources(monkeypatch):
    def capture(self, scene, frame, views, windows, cameras, reports, slot, rng):
        return {"geometry": {"cameras": cameras}, "source_ids": [view.view_id for view in views]}

    monkeypatch.setattr(EpochENUSampler, "_assemble_crop", capture)
    sampler = EvaluationSamples.__new__(EvaluationSamples)
    sampler.source_views = 3
    views = [SimpleNamespace(view_id=i, image_path=str(i), rpc_path=str(i), height_path=str(i)) for i in range(5)]
    base = sampler._assemble_crop(None, None, views, list(range(5)), list(range(5)), list(range(5)), 0,
                                  np.random.default_rng(42))
    assert len(base["source_ids"]) == 3 and len(base["targets"]) == 2
    assert base["source_ids"][0] == 0
    assert set(base["source_ids"]).isdisjoint(target["view_id"] for target in base["targets"])
    assert base["geometry"]["cameras"] == base["source_ids"] == base["clean_cameras"]

    def invalid_draw(*args, **kwargs):
        raise UnusableCrop("refit failed")

    sampler.config, sampler.seed = {"online_train_affine_px": (3., 10.)}, 0
    monkeypatch.setattr("dataset.enu_epoch_dataset.augment_enu_training_sample", invalid_draw)
    with pytest.raises(UnusableCrop, match="refit failed"):
        sampler.draw_affine_observation({"metadata": {"crop_index": 0}}, 0, 0, retry_crops=False)


def test_masked_metrics_and_paired_summary():
    rgb = torch.zeros(3, 11, 11)
    render = rgb.clone()
    render[:, 0] = 1.
    valid = torch.ones(11, 11, dtype=torch.bool)
    valid[0] = False
    assert _gradient_error(render, rgb, valid) == 0.
    heights = torch.zeros(1, 11, 11)
    heights[:, 3:8, 3:8] = 15.
    regions = _region_metrics(render, rgb, valid, (heights, torch.ones_like(heights, dtype=torch.bool)))
    assert regions["high_relief_count"] > 0
    assert regions["high_relief_rgb_mae"] == 0.
    assert regions["textured_count"] == 0

    metrics = {}
    error_distribution(metrics, "height", "m", torch.tensor([-1., 3.]), (1.,), signed=True)
    assert metrics["height_bias_m"] == 1.
    assert metrics["height_mae_m"] == 2.
    assert metrics["height_within_1m"] == .5

    def row(condition, slot, views, value):
        return {"slot": slot, "scene": 0, "rpc_condition": condition, "status": "ok",
                "geometry": {"height_mae_m": value}, "matching": {},
                "targets": [{"view_id": i} for i in views],
                "render": {"targets": [{"status": "ok", "view_id": i, "metrics": {"psnr": value}} for i in views]}}

    rows = [row("clean", 0, [2, 3], 10.), row("perturbed", 0, [2, 4], 7.), row("clean", 1, [2], 5.)]
    result = _summary(rows, ("clean", "perturbed"), {"clean": MatchStatistics(), "perturbed": MatchStatistics()})
    paired = result["paired_perturbed_minus_clean"]
    assert paired["crops"] == paired["heldout_targets"] == 1
    assert paired["render"]["psnr"]["mean"] == -3.
