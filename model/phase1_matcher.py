"""VGGT-Omega patch features and directed coarse-to-fine Sat2World matching."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from geometry.phase1_geometry import GRID, PATCH, SIZE, patch_centers
from third_party.vggt_omega.models.aggregator import Aggregator, slice_expand_and_flatten


class MatchAggregator(Aggregator):
    """Extend the official token assembly with optional residuals."""

    def forward(self, images, patch_residual=None, camera_residual=None, *, capture_layers=(23,), late_camera_residual=None):
        tokens, rope = self.prepare_tokens(images, patch_residual, camera_residual)
        return self.run_pairs(tokens, rope, *images.shape[:2], 0, self.depth,
                              capture_layers, late_camera_residual=late_camera_residual)[1]

    def prepare_tokens(self, images, patch_residual=None, camera_residual=None):
        batch, views, channels, height, width = images.shape
        if channels != 3 or (height, width) != (SIZE, SIZE):
            raise ValueError(f"Omega matching requires three-channel {SIZE}×{SIZE} inputs")
        with torch.no_grad():
            normalized = (images - self._resnet_mean) / self._resnet_std
            patches = self.patch_embed(normalized.flatten(0, 1))["x_norm_patchtokens"]
            rope = tuple(t.to(device=patches.device, dtype=torch.float32) for t in self.rope_embed(H=GRID, W=GRID))
        camera = slice_expand_and_flatten(self.camera_token, batch, views)
        registers = slice_expand_and_flatten(self.register_token, batch, views)
        if patch_residual is not None:
            patches = patches + patch_residual.flatten(0, 1).to(patches)
        if camera_residual is not None:
            if camera_residual.ndim == 2:
                camera_residual = camera_residual[:, None, :].expand(-1, views, -1)
            camera = camera + camera_residual.reshape(batch * views, 1, -1).to(camera)
        tokens = torch.cat((camera, registers, patches), dim=1)
        return tokens, rope

    def run_pairs(self, tokens, rope, batch, views, start, stop, capture_layers=(), *,
                  late_camera_residual=None):
        count, width = tokens.shape[-2:]
        features = {}
        for idx in range(start, stop):
            if idx == self.depth - 1 and late_camera_residual is not None:
                tokens = tokens.reshape(batch * views, count, width)
                current_camera = tokens[:, :1]
                scale = current_camera.detach().float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1.)
                residual = late_camera_residual.reshape(batch * views, 1, width)
                updated_camera = current_camera + (scale * residual).to(current_camera)
                tokens = torch.cat((updated_camera, tokens[:, 1:]), dim=1)
            tokens, frame = self._run_frame_block(tokens, batch, views, count, width, idx, rope)
            tokens = self._run_inter_frame_attention_block(
                tokens, batch, views, count, width, idx, self.inter_frame_attention_types[idx]
            )
            if idx in capture_layers:
                features[idx] = torch.cat((frame, tokens), dim=-1)
        return tokens, features


def _residual_encoder(in_features):
    encoder = nn.Sequential(nn.Linear(in_features, 128), nn.GELU(), nn.Linear(128, 1024))
    nn.init.normal_(encoder[-1].weight, std=1e-4)
    nn.init.zeros_(encoder[-1].bias)
    return encoder


def _normalized_grid(points):
    """Pixel centers to grid_sample coordinates with align_corners=False."""
    return (2.0 * (points.flip(-1) + 0.5) / SIZE - 1.0).float()


def _projected_ray_bias(rays, target, sigma, cap):
    start = rays[:, :-1, None, :2].float()
    delta = rays[:, 1:, None, :2].float() - start
    relative = target.float()[None, None, :, :] - start
    t = ((relative * delta).sum(-1) / delta.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
    dist_sq = (relative - delta * t[..., None]).square().sum(-1)
    valid = (rays[:, :-1, 2] > 0) & (rays[:, 1:, 2] > 0)
    dist_sq = dist_sq.masked_fill(~valid[..., None], float("inf")).amin(1)
    penalty = (dist_sq / (2 * sigma**2)).clamp(max=cap)
    return torch.where(valid.any(1, keepdim=True), -penalty, 0.0)


def spatial_topk(logits, centers, k):
    """Keep a bounded number of distinct target neighborhoods with stable ties."""
    scores = logits.detach().clone()
    candidates, validity = [], []
    for _ in range(k):
        value, index = scores.max(dim=-1)
        candidates.append(index)
        validity.append(value > -1e3)
        neighborhood = (centers[None, :, :] - centers[index, None, :]).abs().amax(-1) <= PATCH
        scores = scores.masked_fill(neighborhood, -1e4)
    return torch.stack(candidates, dim=-1), torch.stack(validity, dim=-1)


class Phase1Matcher(nn.Module):
    def __init__(self, weights, config):
        super().__init__()
        self.geometry_enabled = bool(config["geometry"])
        self.sigma = float(config["ray_bias_sigma_px"])
        self.bias_cap = float(config["ray_bias_max"])
        self.omega = MatchAggregator(use_checkpoint=bool(config["activation_checkpointing"]))
        checkpoint = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
        omega_state = {key.removeprefix("aggregator."): value for key, value in checkpoint.items()
                       if key.startswith("aggregator.")}
        self.omega.load_state_dict(omega_state, strict=True)
        self.omega.requires_grad_(False)
        self.descriptor = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256))
        self.unmatched = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.constant_(self.unmatched[-1].bias, 4.0)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.10)))
        self.fine_rgb = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=2, stride=2), nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=2, stride=2), nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
        self.fine_query = nn.Linear(256, 64)
        self.subpixel = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.subpixel[-1].weight)
        nn.init.zeros_(self.subpixel[-1].bias)
        self.confidence = nn.Sequential(nn.Linear(129, 64), nn.GELU(), nn.Linear(64, 1))
        centers = patch_centers().float()
        offset = torch.arange(-16, 17, 4, dtype=torch.float32)
        row, col = torch.meshgrid(offset, offset, indexing="ij")
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("offsets", torch.stack((row, col), dim=-1).view(-1, 2), persistent=False)
        if self.geometry_enabled:
            self.ray_encoder = _residual_encoder(7 * 5)
            self.scene_encoder = _residual_encoder(7)

    def train(self, mode=True):
        super().train(mode)
        self.omega.patch_embed.eval()
        return self

    def forward(self, inputs):
        images = inputs["images"]
        patch_residual = camera_residual = None
        if self.geometry_enabled:
            rays = inputs["raymap"]
            patch_residual = self.ray_encoder(rays.flatten(-2))
            patch_residual = patch_residual * rays[..., -1].any(dim=-1, keepdim=True)
            camera_residual = self.scene_encoder(inputs["condition"])
        encoder = self.omega(images, patch_residual, camera_residual)
        tokens = encoder[23][:, :, self.omega.patch_token_start:]
        descriptors = F.normalize(self.descriptor(tokens).float(), dim=-1)
        local = self.fine_rgb(images.flatten(0, 1)).unflatten(0, images.shape[:2])
        return descriptors, local

    def coarse(self, src, tgt, tgt_mask, rays=None):
        temperature = self.log_temperature.exp().clamp(0.02, 0.5)
        scores = (src @ tgt.T).float() / temperature
        if self.geometry_enabled and rays is not None and self.bias_cap > 0:
            scores = scores + _projected_ray_bias(rays, self.centers, self.sigma, self.bias_cap)
        scores = scores.masked_fill(~tgt_mask, -1e4)
        return torch.cat((scores, self.unmatched(src).float()), dim=-1)

    def refine(self, src_desc, src_map, tgt_map, query, candidates, candidate_mask, image_mask):
        # float32 coordinates preserve subpixel information near the far edge of a 512 crop.
        with torch.autocast(device_type=src_desc.device.type, enabled=False):
            source_points = self.centers[query]
            src_grid = _normalized_grid(source_points)[None, :, None, :]
            samples = F.grid_sample(src_map[None].float(), src_grid, align_corners=False)[0, :, :, 0].T
            candidate_centers = self.centers[candidates]
            locations = candidate_centers[..., None, :] + self.offsets
            grid = _normalized_grid(locations).flatten(1, 2)[None]
            fine = F.grid_sample(tgt_map[None].float(), grid, align_corners=False)[0].permute(1, 2, 0)
            fine = fine.unflatten(1, (candidates.shape[1], len(self.offsets)))
        src = F.normalize((self.fine_query(src_desc).float() + samples), dim=-1)
        evidence = F.normalize(fine, dim=-1)
        scores = (evidence * src[:, None, None, :]).sum(-1) / 0.07
        within = ((locations >= 0) & (locations <= SIZE - 1)).all(-1)
        rc = locations.round().clamp(0, SIZE - 1).long()
        valid = within & image_mask[rc[..., 0], rc[..., 1]] & candidate_mask[..., None]
        heatmap_logits = scores.masked_fill(~valid, -1e4)
        probs = heatmap_logits.softmax(dim=-1) * valid
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-6)
        local_xy = (probs[..., None] * self.offsets[None, None]).sum(-2)
        context = (fine * probs[..., None]).sum(-2)
        features = torch.cat((src[:, None, :].expand_as(context), context), dim=-1)
        subpixel = 2.0 * self.subpixel(features).float().tanh()
        prediction = candidate_centers + local_xy + subpixel
        rounded = prediction.round().clamp(0, SIZE - 1).long()
        valid_candidate = valid.any(-1) & image_mask[rounded[..., 0], rounded[..., 1]]
        confidence = self.confidence(torch.cat((features, probs.amax(-1, keepdim=True)), dim=-1)).float()[..., 0]
        return prediction, confidence, valid_candidate, (heatmap_logits, locations, valid)

    @torch.no_grad()
    def check_official_equivalence(self, images):
        # Run the reference forward on the same frozen parameters and autocast context.
        previous = self.training
        self.eval()
        try:
            original, start = Aggregator.forward(self.omega, images)
            adapted = self.omega(images, capture_layers=(4, 11, 17, 23))
            if start != 17:
                raise AssertionError(f"unexpected special token count {start}")
            errors = {idx: float((original[idx].float() - value.float()).abs().max()) for idx, value in adapted.items()}
            for idx, value in adapted.items():
                torch.testing.assert_close(value, original[idx], rtol=0, atol=0)
            return errors
        finally:
            self.train(previous)

    def trainable_state(self):
        return {key: value for key, value in self.state_dict().items() if not key.startswith("omega.")}

    def load_trainable_state(self, state):
        expected = self.trainable_state()
        if state.keys() != expected.keys():
            raise ValueError(f"checkpoint module keys differ: {sorted(state.keys() ^ expected.keys())}")
        self.load_state_dict({**self.omega_state(), **state}, strict=True)

    def omega_state(self):
        return {f"omega.{key}": value for key, value in self.omega.state_dict().items()}
