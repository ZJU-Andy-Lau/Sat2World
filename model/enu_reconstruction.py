"""Image-affine camera head and dense metric ENU point decoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from geometry.enu_bundle import limit_affine
from geometry.phase1_geometry import GRID
from model.enu_matcher import ENUMatcher


class ENUReconstructor(ENUMatcher):
    def __init__(self, weights, model_config, geometry_config):
        super().__init__(weights, model_config)
        self.dense_grid = int(geometry_config["dense_grid"])
        self.affine_limit = geometry_config.get("affine_limit_px")
        self.reference_relative = geometry_config.get("reference_relative_affine", False)
        fixed_reference = self.reference_relative or geometry_config.get("clean_reference", False)
        self.correct_reference = not fixed_reference and geometry_config.get("online_train_affine_px") is not None
        if self.reference_relative:
            self.reference_camera_embedding = nn.Parameter(torch.empty(self.omega.camera_token.shape[-1]))
            nn.init.normal_(self.reference_camera_embedding, std=1e-3)
        self.affine_parameter_limit = (self.affine_limit or 16.) if self.reference_relative else 5.5
        separate_height = geometry_config.get("separate_height_head", False)
        self.affine_head = nn.Sequential(nn.LayerNorm(2048+5), nn.Linear(2048+5, 256),
                                         nn.GELU(), nn.Linear(256, 6))
        self.point_decoder = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 64), nn.GELU())
        self.point_head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.GELU(),
                                        nn.Conv2d(64, 2 if separate_height else 3, 1))
        if separate_height:
            self.height_head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1))
            nn.init.zeros_(self.height_head[-1].weight)
            nn.init.zeros_(self.height_head[-1].bias)
        nn.init.zeros_(self.affine_head[-1].weight)
        nn.init.zeros_(self.affine_head[-1].bias)
        nn.init.zeros_(self.point_head[-1].weight)
        nn.init.zeros_(self.point_head[-1].bias)

    def predict_affines(self, camera_tokens, match_context, *, return_raw_reference=False):
        features = torch.cat((camera_tokens.float(), match_context.float()), -1)
        params = self.affine_parameter_limit*self.affine_head(features).float().tanh()
        reference_raw = params[0]
        if not self.correct_reference:
            # The reference participates in supervision through the unclamped output.
            params = torch.cat((torch.zeros_like(params[:1]), params[1:]), dim=0)
        if self.affine_limit is not None:
            params = limit_affine(params, self.affine_limit)
        return (params, reference_raw) if return_raw_reference else params

    def predict_dense(self, tokens, shallow):
        dim = (self.dense_grid, self.dense_grid)
        visual = self.point_decoder(tokens).transpose(-1, -2).reshape(-1, 64, GRID, GRID)
        vis = F.interpolate(visual, dim, mode="bilinear", align_corners=False)
        shallow = F.interpolate(shallow, dim, mode="bilinear", align_corners=False)
        features = torch.cat((vis, shallow), 1)
        residual = self.point_head(features)
        if hasattr(self, "height_head"):
            residual = torch.cat((residual, self.height_head(features)), 1)
        residual = residual.float().tanh().permute(0, 2, 3, 1)
        return residual * residual.new_tensor((12., 12., 100.))
