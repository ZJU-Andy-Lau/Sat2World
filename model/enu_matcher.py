"""ENU ray injection and Transformer LoRA for VGGT-Omega matching."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from geometry.phase1_geometry import GRID, SIZE
from model.phase1_matcher import Phase1Matcher, spatial_topk


REGISTER_BLOCKS = (2, 6, 9, 14, 20)
ATTENTION_LORA_TARGETS = ("attn.qkv", "attn.proj")


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, self.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.multiplier = alpha/rank

    def forward(self, x):
        return self.base(x) + self.multiplier*F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)


class ENUMatcher(Phase1Matcher):
    def __init__(self, weights, config):
        super().__init__(weights, {"geometry": False, "ray_bias_sigma_px": 1.0, "ray_bias_max": 0.0,
                                   "activation_checkpointing": config["activation_checkpointing"]})
        self.geometry_enabled = bool(config.get("geometry", True))
        self.camera_pool = config.get("camera_pool", "regions")
        if self.geometry_enabled:
            self.ray_encoder = nn.Sequential(nn.Linear(21, 128), nn.GELU())
            self.patch_geometry = nn.Linear(128, 1024)
            if self.camera_pool != "off":
                regions = 4 if self.camera_pool == "regions" else 1
                self.camera_geometry = nn.Sequential(nn.Linear(regions**2*128, 256), nn.GELU(), nn.Linear(256, 1024))
                self._small_residual(self.camera_geometry[-1])
            self._small_residual(self.patch_geometry)
        self.lora_blocks = set()
        lora = config["lora"]
        scope = lora.get("scope", "register")
        if scope not in {"register", "register_and_last", "inter", "all"}:
            raise ValueError(f"unknown Omega LoRA scope {scope}")
        targets = lora.get("targets", "attention")
        if targets not in {"attention", "all-linear"}:
            raise ValueError(f"unknown Omega LoRA targets {targets}")
        if lora["enabled"]:
            actual = tuple(i for i, mode in enumerate(self.omega.inter_frame_attention_types) if mode == "register")
            if actual != REGISTER_BLOCKS:
                raise ValueError(f"unexpected Omega register block schedule {actual}")
            if scope == "register":
                indices = REGISTER_BLOCKS
            elif scope == "register_and_last":
                indices = tuple(dict.fromkeys((*REGISTER_BLOCKS, self.omega.depth - 1)))
            else:
                indices = range(self.omega.depth)
            groups = {"inter_frame_blocks": indices}
            if scope in {"register_and_last", "all"}:
                groups["frame_blocks"] = indices
            for group, indices in groups.items():
                for index in indices:
                    self.lora_blocks.add((group, index))
                    block = getattr(self.omega, group)[index]
                    linear_layers = [(name, layer) for name, layer in block.named_modules()
                                     if isinstance(layer, nn.Linear)
                                     and (targets == "all-linear" or name in ATTENTION_LORA_TARGETS)]
                    for name, layer in linear_layers:
                        adapter = LoRALinear(layer, lora["rank"], lora["alpha"], lora["dropout"])
                        block.set_submodule(name, adapter)

    @staticmethod
    def _small_residual(linear):
        nn.init.normal_(linear.weight, std=1e-4)
        nn.init.zeros_(linear.bias)

    def geometry_residuals(self, raymap, ray_valid, patch_masks):
        """Pool 8×8 patches per tile with a 4×4 row-major layout."""
        batch, views = raymap.shape[:2]
        finite_input = torch.where(ray_valid[..., None], raymap, 0.0)
        h = self.ray_encoder(finite_input.flatten(-2))
        patch_support = ray_valid.any(-1) & patch_masks.view(batch, views, GRID, GRID)
        patch = self.patch_geometry(h).flatten(2, 3)*patch_support.flatten(2)[..., None]
        if self.camera_pool == "off":
            return patch, None
        regions = 4 if self.camera_pool == "regions" else 1
        width = GRID//regions
        shape = (batch, views, regions, width, regions, width)
        weights = patch_support.reshape(shape)
        weighted = h.reshape(*shape, 128).float()*weights[..., None]
        pooled = weighted.sum(dim=(3, 5))/weights.sum(dim=(3, 5)).clamp_min(1)[..., None]
        camera = self.camera_geometry(pooled.flatten(2))
        camera = camera*patch_support.flatten(2).any(-1)[..., None]
        return patch, camera

    def camera_injections(self, inputs):
        if not self.geometry_enabled:
            return None, None, None
        patch, camera = self.geometry_residuals(inputs["raymap"], inputs["ray_valid"], inputs["patch_masks"])
        return patch, camera, None

    def read_camera_tokens(self, camera_tokens, inputs):
        return camera_tokens

    def encode_tokens(self, inputs):
        images = inputs["images"]
        patch, camera, late = self.camera_injections(inputs)
        reference = getattr(self, "reference_camera_embedding", None)
        if reference is not None:
            is_first = torch.arange(images.shape[1], device=images.device) == 0
            role = is_first[None, :, None]*reference[None, None, :]
            camera = role.expand(images.shape[0], -1, -1) if camera is None else camera+role
        injection = {"late_camera_residual": late} if late is not None else {}
        return self.omega(images, patch, camera, **injection)[23]

    def encode_camera_tokens(self, inputs):
        return self.read_camera_tokens(self.encode_tokens(inputs)[:, :, 0], inputs)

    def encode(self, inputs):
        images = inputs["images"]
        tokens = self.encode_tokens(inputs)
        dense_tokens = tokens[:, :, self.omega.patch_token_start:]
        descriptors = F.normalize(self.descriptor(dense_tokens).float(), dim=-1)
        local = self.fine_rgb(images.flatten(0, 1)).unflatten(0, images.shape[:2])
        return descriptors, local, dense_tokens, self.read_camera_tokens(tokens[:, :, 0], inputs)

    def forward(self, inputs):
        return self.encode(inputs)[:2]

    def match_chunk(self, inputs, encoded, source, target, query, candidates=4):
        descriptors, fine = encoded[:2]
        src, tgt = descriptors[0, source], descriptors[0, target]
        logits = self.coarse(src[query], tgt, inputs["patch_masks"][0, target])
        indices, coarse_valid = spatial_topk(logits[:, :-1], self.centers, candidates)
        coords, confidence, valid, _ = self.refine(
            src[query], fine[0, source], fine[0, target], query, indices, coarse_valid, inputs["image_masks"][0, target]
        )
        return logits, indices, coords, confidence, valid

    @torch.no_grad()
    def match_views(self, inputs, config, encoded=None):
        """Predict all directed edges without labels. Each result retains all candidate scores."""
        from loss.phase1_objective import choose_match

        if encoded is None:
            encoded = self(inputs)
        results = {}
        for source, target in inputs["edges"]:
            chunks = []
            queries = inputs["patch_masks"][0, source].nonzero().flatten()
            for query in queries.split(config["query_chunk"]):
                if not query.numel():
                    continue
                logits, indices, xy, scores, valid = self.match_chunk(inputs, encoded, source, target, query, config["top_k"])
                selected, usable, _, confidence = choose_match(logits, indices, valid, xy, scores)
                in_bounds = ((selected >= 0) & (selected < SIZE)).all(-1)
                chunks.append({
                    "source_patch": query, "source_px": self.centers[query], "target_px": selected,
                    "confidence": confidence, "accepted": usable & in_bounds & (confidence >= config["confidence_threshold"]),
                    "candidates": indices, "candidate_px": xy, "candidate_confidence": scores.sigmoid(),
                    "candidate_coarse_score": logits[:, :-1].gather(1, indices), "candidate_valid": valid,
                })
            results[source, target] = {key: torch.cat([chunk[key] for chunk in chunks])
                                       for key in chunks[0]} if chunks else {}
        return results

    def trainable_state(self):
        return {key: value.detach() for key, value in self.named_parameters() if value.requires_grad}

    @torch.no_grad()
    def load_trainable_state(self, state, *, initialize_geometry=False):
        expected = {key: value for key, value in self.named_parameters() if value.requires_grad}
        new_heads = {"affine_head", "point_decoder", "point_head", "height_head",
                     "reference_camera_embedding", "camera_center_geometry", "camera_refinement",
                     "ray_attention"} if initialize_geometry else set()
        required = {key for key in expected if key.split(".", 1)[0] not in new_heads}
        if initialize_geometry:
            for key in tuple(required):
                parts = key.split(".")
                if parts[0] == "omega" and parts[-1] in {"lora_a", "lora_b"}:
                    group, index = parts[1:3]
                    projection = ".".join(parts[3:-1])
                    inherited = (group == "inter_frame_blocks" and int(index) in REGISTER_BLOCKS
                                 and projection in ATTENTION_LORA_TARGETS)
                    if not inherited and key not in state:
                        required.remove(key)
        if required != state.keys():
            raise ValueError(f"checkpoint parameter names do not match: {sorted(required ^ state.keys())}")
        for key, value in state.items():
            if expected[key].shape != value.shape:
                raise ValueError(f"checkpoint parameter shape mismatch: {key}")
            expected[key].copy_(value)
