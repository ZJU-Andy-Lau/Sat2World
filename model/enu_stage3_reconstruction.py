"""Dense metric surface prediction on the cross-view stage-two backbone."""

import torch
from torch import nn
from torch.nn import functional as F

from geometry.enu_bundle import pixel_affine
from geometry.enu_rpc import dense_pixel_grid
from geometry.phase1_geometry import GRID, SIZE
from model.enu_cross_view_calibrator import ENUCrossViewCalibrator


def ray_height_coordinates(raymap, ray_valid, nominal_levels_m):
    """Recover scene-wise Up = origin + scale * nominal Up from supported ray layers."""
    with torch.autocast(device_type=raymap.device.type, enabled=False):
        up = raymap[..., 2].float().flatten(1, -2) * 200.
        valid = ray_valid.flatten(1, -2) & up.isfinite()
        count = valid.sum(dim=1)
        supported = count > 0
        scene_up = torch.where(valid, up, 0.).sum(dim=1) / count.clamp_min(1)
        levels = nominal_levels_m.to(scene_up)
        n = supported.sum(dim=-1).clamp_min(1)
        avg_nominal = (supported * levels).sum(dim=-1) / n
        avg_up = (supported * scene_up).sum(dim=-1) / n
        delta = (levels - avg_nominal[:, None]) * supported
        variance = delta.square().sum(dim=-1)
        scale = (delta * (scene_up - avg_up[:, None])).sum(dim=-1) / variance.clamp_min(1e-12)
        if not bool(((variance > 0) & scale.isfinite() & (scale > 0)).all()):
            raise ValueError("ray-relative height needs at least two increasing valid scene height levels")
        return avg_up - scale * avg_nominal, scale


def unproject_surface(camera, pixels, up, correction, *, return_up_derivative=False):
    """Use the exact RPC inverse and its local derivative with respect to Up."""
    up = up.double()
    with torch.no_grad():
        xyz, valid, _, _, derivative = camera.unproject_at_up(pixels, up, correction, jacobian=True)
        valid = valid & xyz.isfinite().all(-1) & derivative.isfinite().all(-1)
        xy = torch.where(valid[..., None], xyz[..., :2], 0.)
        derivative = torch.where(valid[..., None], derivative, 0.)
    xy = xy + derivative * (up - up.detach())[..., None]
    return (xy, valid, derivative) if return_up_derivative else (xy, valid)


class ENUStage3Reconstructor(ENUCrossViewCalibrator):
    def __init__(self, weights, model_config, geometry_config, up_range, *, ray_up_m=None):
        super().__init__(weights, model_config, geometry_config)
        self.dense_grid = geometry_config["dense_grid"]
        self.dense_backbone_grad = geometry_config["dense_backbone_grad"]
        self.xy_limit_m = geometry_config["dense_xy_limit_m"]
        self.height_parameterization = geometry_config.get("height_parameterization", "absolute")
        if self.height_parameterization == "ray_relative":
            if ray_up_m is None:
                raise ValueError("ray-relative height needs the nominal ray height levels")
            self.register_buffer("nominal_ray_up_m", torch.tensor(ray_up_m, dtype=torch.float32), persistent=False)
        elif self.height_parameterization != "absolute":
            raise ValueError(f"unknown height parameterization: {self.height_parameterization}")
        similarity = geometry_config.get("enu_similarity")
        if similarity and self.height_parameterization == "absolute":
            # A run-wide output range, independent of the per-sample transform.
            endpoints = [scale * up for scale in similarity["scale"] for up in up_range]
            margin = similarity["translation_m"][2]
            up_range = (min(min(endpoints)-margin, up_range[0]), max(max(endpoints)+margin, up_range[1]))
        self.up_center = (up_range[0] + up_range[1])/2
        self.up_half_span = (up_range[1] - up_range[0])/2
        self.point_decoder = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 64), nn.GELU())
        self.surface_fusion = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                            nn.Conv2d(64, 48, 3, padding=1), nn.GELU())
        self.height_head = nn.Conv2d(48, 1, 1)
        self.point_head = nn.Conv2d(48, 2, 1)
        for head in (self.height_head, self.point_head):
            nn.init.normal_(head.weight, std=1e-4)
            nn.init.zeros_(head.bias)

    def freeze_calibration(self):
        """Optimize the surface decoder while retaining all inherited deltas for export."""
        self._checkpoint_keys = frozenset(self.trainable_state())
        for name, parameter in self.named_parameters():
            if name in self._checkpoint_keys and not name.startswith((
                "point_decoder.", "surface_fusion.", "height_head.", "point_head."
            )):
                parameter.requires_grad_(False)

    def trainable_state(self):
        keys = getattr(self, "_checkpoint_keys", None)
        if keys is None:
            return super().trainable_state()
        return {name: param.detach() for name, param in self.named_parameters() if name in keys}

    def load_stage2_state(self, state):
        current = self.trainable_state()
        new = ("point_decoder.", "surface_fusion.", "height_head.", "point_head.")
        inherited = {key for key in current if not key.startswith(new)}
        if inherited != state.keys():
            raise ValueError(f"stage-two tensors do not match: {sorted(inherited ^ state.keys())}")
        self.load_trainable_state({**current, **state})

    def encode(self, inputs, *, return_local=False):
        return self._encode(inputs, None, dense_geometry=True, return_local=return_local)[0]

    def encode_surfaces(self, inputs, *, return_local=False, return_features=False):
        """Batch the shared neural layers of equal-view scenes before scene-local RPC projection."""
        encoded = self.encode(inputs, return_local=return_local)
        decoded = self.decode_surface(encoded[2], encoded[1], ray_inputs=inputs, return_features=return_features)
        batch, views = inputs["images"].shape[:2]
        decoded = tuple(value.unflatten(0, (batch, views)) for value in decoded)
        return [(tuple(value[i:i + 1] for value in encoded), tuple(value[i] for value in decoded))
                for i in range(batch)]

    def decode_surface(self, dense_tokens, fine, *, ray_inputs=None, return_features=False):
        # Preserve forward activations while reducing the new task's gradient into the warm-started backbone.
        scale = self.dense_backbone_grad
        dense_tokens = dense_tokens.detach() + scale * (dense_tokens-dense_tokens.detach())
        fine = fine.detach() + scale * (fine-fine.detach())
        visual = self.point_decoder(dense_tokens).movedim(-1, -2).reshape(-1, 64, GRID, GRID)
        side = self.dense_grid
        visual = F.interpolate(visual, (side, side), mode="bilinear", align_corners=False)
        features = self.surface_fusion(torch.cat((visual, fine.flatten(0, 1)), dim=1))
        height = self.height_head(features)[:, 0].float().tanh()
        up = self.up_center + self.up_half_span * height
        if self.height_parameterization == "ray_relative":
            origin, scale = ray_height_coordinates(
                ray_inputs["raymap"], ray_inputs["ray_valid"], self.nominal_ray_up_m,
            )
            up = (origin[:, None, None, None] + scale[:, None, None, None] *
                  up.unflatten(0, dense_tokens.shape[:2])).flatten(0, 1)
        offset = self.xy_limit_m * self.point_head(features).float().tanh().movedim(1, -1)
        return (up, offset, features) if return_features else (up, offset)

    def reconstruct(self, inputs, cameras, *, encoded=None, affine_prediction=None, return_rpc_surface=False,
                    return_features=False, decoded=None):
        """Return dense points and masks from observed cameras and image features."""
        if inputs["images"].shape[0] != 1 or len(cameras) != inputs["images"].shape[1]:
            raise ValueError("reconstruct expects one scene and one observed camera per view")
        if encoded is None:
            encoded = self.encode(inputs)
        if affine_prediction is None:
            affine_prediction = self.predict_affines(encoded[3][0], return_raw_reference=True)
        corrections = pixel_affine(affine_prediction[0]).detach()
        if decoded is None:
            decoded = self.decode_surface(encoded[2], encoded[1], ray_inputs=inputs, return_features=return_features)
        up, offset = decoded[:2]
        surface = self.project_dense_surface(inputs, cameras, up, offset, corrections,
                                             return_rpc_surface=return_rpc_surface)
        if return_features:
            surface["features"] = decoded[2]
        return surface

    @staticmethod
    def project_dense_surface(inputs, cameras, up, offset, corrections, *, return_rpc_surface):
        side, device = up.shape[-1], up.device
        pixels = dense_pixel_grid(side, device=device, continuous=True)
        stride = SIZE // side
        image_valid = F.avg_pool2d(inputs["image_masks"][0, :, None].float(), stride, stride)[:, 0] >= 1.
        points, validity = [], []
        rpc_points, rpc_validity = [], []
        with torch.autocast(device_type=device.type, enabled=False):
            cameras = [camera.to(device) for camera in cameras]
            for i, camera in enumerate(cameras):
                u = up[i].flatten()
                # Bound temporary RPC polynomial tensors when processing full-resolution crops.
                xy_chunks, valid_chunks = [], []
                for rc, heights in zip(pixels.split(32768), u.split(32768), strict=True):
                    xy, valid = unproject_surface(camera, rc, heights, corrections[i])
                    xy_chunks.append(xy)
                    valid_chunks.append(valid)
                xy, ok = torch.cat(xy_chunks), torch.cat(valid_chunks)
                world = torch.cat((xy.float() + offset[i].reshape(-1, 2), u.float()[:, None]), dim=-1)
                keep = ok.reshape(side, side) & image_valid[i] & world.isfinite().all(-1).reshape(side, side)
                if return_rpc_surface:
                    rpc = torch.cat((xy.float(), u.float()[:, None]), dim=-1).reshape(side, side, 3)
                    rpc_valid = ok.reshape(side, side) & image_valid[i] & rpc.isfinite().all(-1)
                    rpc_points.append(torch.where(rpc_valid[..., None], rpc, 0.))
                    rpc_validity.append(rpc_valid)
                points.append(torch.where(keep[..., None], world.reshape(side, side, 3), 0.))
                validity.append(keep)
        surface = {"up": up, "xy_offset": offset, "points": torch.stack(points), "valid": torch.stack(validity),
                   "image_valid": image_valid, "pixels": pixels, "cameras": cameras, "correction": corrections}
        if return_rpc_surface:
            surface.update(rpc_points=torch.stack(rpc_points), rpc_valid=torch.stack(rpc_validity))
        return surface

    @torch.no_grad()
    def predict_enu(self, inputs, cameras):
        """Inference from observed inputs, with an ENU point map and a merged cloud."""
        surface = self.reconstruct(inputs, cameras)
        return {"height_up_m": surface["up"], "point_enu_m": surface["points"], "valid": surface["valid"],
                "points_enu_m": surface["points"][surface["valid"]], "point_sampling_rc": surface["pixels"],
                "correction_crop": surface["correction"]}
