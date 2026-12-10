"""Read observed ENU rays at locations selected by multiview RGB features."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from geometry.phase1_geometry import GRID


FINE_RAY_STRIDE = 4
FINE_RAY_GRID = GRID * FINE_RAY_STRIDE
RAY_INPUT_KEYS = ("raymap", "ray_valid", "fine_raymap", "fine_ray_valid")


def fine_patches(lattice):
    """Convert [B,V,128,128,C] to [B,V,1024,16,C] in row-major order."""
    batch, views, _, _, channels = lattice.shape
    stride = FINE_RAY_STRIDE
    return (lattice.reshape(batch, views, GRID, stride, GRID, stride, channels)
            .transpose(3, 4).reshape(batch, views, GRID**2, stride**2, channels))


class ENURayAttention(nn.Module):
    def __init__(self, *, candidates=4, chunk=64, activation_checkpointing=True):
        super().__init__()
        self.candidates = candidates
        self.chunk = chunk
        self.activation_checkpointing = activation_checkpointing
        width, pair_width = 64, 24
        self.coarse_q = nn.Linear(256, 256, bias=False)
        nn.init.eye_(self.coarse_q.weight)
        self.coarse_k = deepcopy(self.coarse_q)
        self.fine_context = nn.Linear(256, width, bias=False)
        self.fine_local_norm = nn.LayerNorm(width)
        self.fine_context_norm = nn.LayerNorm(width)
        self.fine_q = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.fine_q.weight)
        self.fine_k = deepcopy(self.fine_q)
        self.ray_encoder = nn.Sequential(nn.Linear(21, width), nn.GELU(), nn.Linear(width, width))
        self.coarse_pair = nn.Sequential(nn.Linear(width, pair_width, bias=False), nn.Tanh())
        self.fine_pair = nn.Sequential(nn.Linear(width, pair_width, bias=False), nn.Tanh())
        self.coarse_out = nn.Linear(pair_width * 2, 1024, bias=False)
        self.fine_out = nn.Linear(FINE_RAY_STRIDE**2 * pair_width * 2, 1024, bias=False)
        nn.init.normal_(self.coarse_out.weight, std=0.006)
        nn.init.normal_(self.fine_out.weight, std=0.003)
        self.coarse_null = nn.Parameter(torch.tensor(1.0))
        self.fine_null = nn.Parameter(torch.tensor(1.0))

    def appearance(self, descriptors, local):
        # Share RGB features with the supervised matching branch. Ray values and match
        # predictions are excluded from all four appearance projections.
        center = self.fine_context_norm(self.fine_context(descriptors)).unsqueeze(-2)
        fine = self.fine_local_norm(fine_patches(local.movedim(2, -1))) + .25 * center
        batch, views, _, _, width = fine.shape
        local = (fine.reshape(batch, views, GRID, GRID, FINE_RAY_STRIDE, FINE_RAY_STRIDE, width)
                 .transpose(3, 4).reshape(batch, views, FINE_RAY_GRID, FINE_RAY_GRID, width).movedim(-1, 2))
        attention = (F.normalize(self.coarse_q(descriptors), dim=-1),
                     F.normalize(self.coarse_k(descriptors), dim=-1),
                     F.normalize(self.fine_q(fine), dim=-1),
                     F.normalize(self.fine_k(fine), dim=-1))
        return attention, local

    def values(self, inputs):
        # Subpixel RPC changes are small relative to ENU coordinates. Preserve them through encoding.
        with torch.autocast(device_type=inputs["raymap"].device.type, enabled=False):
            coarse = inputs["raymap"].masked_fill(~inputs["ray_valid"][..., None], 0.).flatten(-2).float()
            fine = inputs["fine_raymap"].masked_fill(~inputs["fine_ray_valid"][..., None], 0.).flatten(-2).float()
            # Compare points on the same Up slices. Require the full set to avoid comparing a
            # zero-padded height in one observation to a valid height in another.
            return self.ray_encoder(coarse).flatten(2, 3), fine_patches(self.ray_encoder(fine))

    def _run(self, function, *args):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False, preserve_rng_state=False)
        return function(*args)

    @staticmethod
    def _weights(scores, support, null):
        masked = scores.float().masked_fill(~support, -torch.inf)
        return torch.cat((masked, null.expand(*masked.shape[:-1], 1)), dim=-1).softmax(dim=-1)[..., :-1]

    @staticmethod
    def _difference(weights, source, target, target_valid):
        # Unmatched or invalid target values contribute exactly zero. Do not subtract the
        # source ray from missing probability mass.
        with torch.autocast(device_type=source.device.type, enabled=False):
            weights = weights.float() * target_valid
            return weights @ target.float() - source.float() * weights.sum(-1, keepdim=True)

    def _coarse_pair(self, q, k, source, target, src_rgb, tgt_rgb, src_ray, tgt_ray):
        logits = 24. * (q @ k.transpose(-1, -2))
        support = tgt_rgb[:, None, :]
        weights = self._weights(logits, support, self.coarse_null)
        with torch.no_grad():
            route = logits.detach().masked_fill(~support, -torch.inf).topk(self.candidates, dim=-1).indices
        difference = self._difference(weights, source, target, tgt_ray[:, None])
        valid = (src_rgb & src_ray)[..., None]
        confidence = weights.amax(dim=-1, keepdim=True)
        return self.coarse_pair(24. * difference) * (confidence * valid).to(q.dtype), route

    def _fine_chunk(self, q, k, source, target, src_rgb, tgt_rgb, src_ray, tgt_ray, route):
        batch = torch.arange(q.shape[0], device=q.device)[:, None, None]
        keys = k[batch, route].flatten(2, 3)
        values = target[batch, route].flatten(2, 3)
        seen = tgt_rgb[batch, route].flatten(2, 3)
        valid = tgt_ray[batch, route].flatten(2, 3)
        scores = 20. * (q @ keys.transpose(-1, -2))
        weights = self._weights(scores, seen.unsqueeze(-2), self.fine_null)
        difference = self._difference(weights, source, values, valid.unsqueeze(-2))
        confidence = weights.amax(dim=-1, keepdim=True)
        return self.fine_pair(24. * difference) * (confidence * (src_rgb & src_ray)[..., None]).to(q.dtype)

    def _fine_pair(self, q, k, source, target, src_rgb, tgt_rgb, src_ray, tgt_ray, route):
        pieces = []
        for start in range(0, q.shape[1], self.chunk):
            rows = slice(start, start + self.chunk)
            pieces.append(self._run(self._fine_chunk, q[:, rows], k, source[:, rows], target,
                                    src_rgb[:, rows], tgt_rgb, src_ray[:, rows], tgt_ray, route[:, rows]))
        return torch.cat(pieces, dim=1)

    @staticmethod
    def _combine(results):
        """Keep the reference evidence alongside the mean of all target views."""
        mean = torch.stack(list(results.values()), dim=0).mean(dim=0)
        reference = results.get(0)
        if reference is None:
            reference = torch.zeros_like(mean)
        return torch.cat((mean, reference), dim=-1)

    def coarse(self, appearance, rays, rgb_valid, ray_valid):
        q, k = appearance[:2]
        views = q.shape[1]
        coarse_valid = ray_valid.all(-1).flatten(2, 3)
        residuals, routes = [], {}
        for i in range(views):
            results = {}
            for j in range(views):
                if i == j:
                    continue
                results[j], routes[i, j] = self._run(
                    self._coarse_pair, q[:, i], k[:, j], rays[:, i], rays[:, j],
                    rgb_valid[:, i], rgb_valid[:, j], coarse_valid[:, i], coarse_valid[:, j],
                )
            residuals.append(self.coarse_out(self._combine(results)))
        return torch.stack(residuals, dim=1), routes

    def fine(self, appearance, rays, image_masks, ray_valid, routes):
        q, k = appearance[2:]
        batch, views = q.shape[:2]
        pixel_mask = F.avg_pool2d(image_masks.float().reshape(batch*views, 1, *image_masks.shape[-2:]), 4, 4)
        rgb_valid = fine_patches((pixel_mask > .99).reshape(batch, views, FINE_RAY_GRID, FINE_RAY_GRID, 1))[..., 0]
        geometric_valid = fine_patches(ray_valid.all(-1, keepdim=True))[..., 0]
        residuals = []
        for i in range(views):
            results = {}
            for j in range(views):
                if i == j:
                    continue
                results[j] = self._fine_pair(
                    q[:, i], k[:, j], rays[:, i], rays[:, j], rgb_valid[:, i], rgb_valid[:, j],
                    geometric_valid[:, i], geometric_valid[:, j], routes[i, j],
                )
            residuals.append(self.fine_out(self._combine(results).flatten(-2)))
        return torch.stack(residuals, dim=1)
