"""Image-plane calibration from the last VGGT-Omega camera token."""

from __future__ import annotations

import torch
from torch import nn

from geometry.enu_bundle import limit_affine
from geometry.phase1_geometry import GRID
from model.enu_matcher import ENUMatcher


class ENUCameraCalibrator(ENUMatcher):
    def __init__(self, weights, model_config, geometry_config):
        lora = {**model_config["lora"],
                "scope": geometry_config.get("lora_scope", "register"),
                "targets": geometry_config.get("lora_targets", "attention")}
        super().__init__(weights, {**model_config, "lora": lora})
        self.affine_limit = geometry_config.get("affine_limit_px")
        self.center_ray_gain = float(geometry_config.get("center_ray_gain", 0.0))
        self.late_camera_geometry = geometry_config.get("late_camera_geometry", False)
        self.camera_row_angle = geometry_config.get("camera_row_angle", False)
        use_refinement = geometry_config.get("camera_refinement", False)
        if use_refinement:
            self.camera_refinement = CameraTokenRefinement()
        elif self.center_ray_gain:
            width = 14 + (4 if self.late_camera_geometry else 0) + int(self.camera_row_angle)
            self.camera_center_geometry = nn.Linear(width, 1024, bias=False)
        token_width = 128 if use_refinement else 2048
        self.affine_head = nn.Sequential(
            nn.LayerNorm(token_width), nn.Linear(token_width, 256), nn.LayerNorm(256),
            nn.LeakyReLU(0.1), nn.Linear(256, 6, bias=False),
        )
        nn.init.normal_(self.affine_head[-1].weight, std=0.001)

    def camera_injections(self, inputs):
        patch, camera, _ = super().camera_injections(inputs)
        if not self.center_ray_gain or hasattr(self, "camera_refinement"):
            return patch, camera, None
        bands = self.center_ray_features(inputs, include_axes=self.late_camera_geometry,
                                         include_row_angle=self.camera_row_angle)
        center_features = self.camera_center_geometry(bands * self.center_ray_gain)
        if self.late_camera_geometry:
            return patch, camera, center_features
        return patch, center_features if camera is None else camera + center_features, None

    def read_camera_tokens(self, camera_tokens, inputs):
        if not hasattr(self, "camera_refinement"):
            return camera_tokens
        bands = self.center_ray_features(inputs, include_axes=True)
        return self.camera_refinement(camera_tokens, bands * self.center_ray_gain)

    @staticmethod
    def center_ray_features(inputs, *, include_axes, include_row_angle=False):
        raymap, ray_valid, patch_masks = (inputs[key] for key in ("raymap", "ray_valid", "patch_masks"))
        middle = slice(GRID // 2 - 1, GRID // 2 + 1)
        core = raymap[:, :, middle, middle, :, :2].float()
        valid_grid = ray_valid & patch_masks.reshape(*ray_valid.shape[:2], GRID, GRID, 1)
        support = valid_grid[:, :, middle, middle]
        center = torch.where(support[..., None], core, 0).sum((2, 3))
        center = center / support.sum((2, 3)).clamp_min(1)[..., None]
        # Remove the reference ray at each Up level to preserve sub-meter differences
        # on the locally defined ENU chart. These are sample inputs, including at inference.
        relative = center - center[:, :1]
        overlap = support.any(dim=(2, 3)) & support[:, :1].any(dim=(2, 3))
        relative = torch.where(overlap[..., None], relative, 0)
        at_ground = relative[..., 3:4, :]
        bands = torch.cat((at_ground, 0.05 * (relative[..., :3, :] - at_ground),
                           0.05 * (relative[..., 4:, :] - at_ground)), dim=-2)
        if include_axes:
            # Input pixel axes in ENU supply the local orientation and scale.
            # Estimate the derivative over a wide pixel baseline to reduce cancellation.
            a, b = GRID // 4, GRID - 1 - GRID // 4
            level = raymap[..., 3, :2].float()
            axis_r = (level[:, :, b, middle].mean(dim=2) - level[:, :, a, middle].mean(dim=2))
            axis_c = (level[:, :, middle, b].mean(dim=2) - level[:, :, middle, a].mean(dim=2))
            valid = valid_grid[..., 3]
            axis_r_valid = (valid[:, :, b, middle] & valid[:, :, a, middle]).all(dim=-1)
            axis_c_valid = (valid[:, :, middle, b] & valid[:, :, middle, a]).all(dim=-1)
            axes = torch.stack((axis_r, axis_c), dim=-2) / (b - a)
            axis_valid = torch.stack((axis_r_valid, axis_c_valid), dim=-1)
            axes = 0.25 * torch.where(axis_valid[..., None], axes, 0)
            bands = torch.cat((bands, axes), dim=-2)
        bands = bands.flatten(2)
        if include_row_angle:
            # sin(4 * heading) / 4 folds equivalent cardinal orientations.
            east, north = axes[..., 0, :].unbind(dim=-1)
            norm_squared = east.square() + north.square()
            angle = east * north * (east.square() - north.square()) / norm_squared.square().clamp_min(1e-16)
            bounded_angle = 0.009 * torch.tanh(angle / 0.009)
            bands = torch.cat((bands, bounded_angle[..., None]), dim=-1)
        return bands

    def predict_affines(self, camera_tokens, *, return_raw_reference=False):
        # Read small differences in camera tokens and evaluate pixel coordinates in FP32+.
        with torch.autocast(device_type=camera_tokens.device.type, enabled=False):
            raw = self.affine_head(camera_tokens.float())
            params = torch.cat((torch.zeros_like(raw[:1]), raw[1:]), dim=0).double()
            if self.affine_limit is not None:
                params = limit_affine(params, self.affine_limit)
        return (params, raw[0].double()) if return_raw_reference else params


class CameraTokenRefinement(nn.Module):
    """A camera-only cross-view block with separate input scales for image and ray features."""

    def __init__(self):
        super().__init__()
        width = 128
        self.visual = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, width, bias=False))
        self.rays = nn.Linear(18, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.visual_gain = nn.Parameter(torch.tensor(0.03))
        nn.init.normal_(self.attention.out_proj.weight, std=0.01)
        nn.init.zeros_(self.attention.out_proj.bias)

    def forward(self, camera_tokens, ray_features):
        tokens = self.rays(ray_features) + self.visual_gain * self.visual(camera_tokens.float())
        normalized = self.norm(tokens)
        context, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return tokens + context
