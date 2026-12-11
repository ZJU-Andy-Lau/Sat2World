"""Multiview calibration with a shared appearance trunk and two ray readers."""

import torch
from torch import nn
from torch.nn import functional as F

from geometry.phase1_geometry import GRID
from model.enu_calibrator import ENUCameraCalibrator
from model.enu_ray_attention import ENURayAttention


class RayCameraAffineHead(nn.Module):
    """Decode visual and geometric components of the updated camera token."""

    def __init__(self, visual_head):
        super().__init__()
        self.visual = visual_head
        self.visual_width = visual_head[0].normalized_shape[0]
        # Four regions at each of two scales, in the underlying 1024-D patch stream.
        self.geometry = nn.Linear(4 * self.visual_width, 6, bias=False)
        nn.init.normal_(self.geometry.weight, std=1e-5)

    def forward(self, token):
        visual = token[..., :self.visual_width]
        geometry = token[..., self.visual_width:]
        return self.visual(visual) + self.geometry(geometry)


class ENUCrossViewCalibrator(ENUCameraCalibrator):
    def __init__(self, weights, model_config, geometry_config):
        # The new path receives geometry only at the two cross-view readers.
        super().__init__(weights, {**model_config, "geometry": False}, geometry_config)
        self.ray_residual_gain = geometry_config["ray_residual_gain"]
        self.ray_attention = ENURayAttention(
            candidates=geometry_config["ray_candidates"],
            chunk=geometry_config["ray_query_chunk"],
            activation_checkpointing=model_config["activation_checkpointing"],
        )
        self.ray_camera_gain = geometry_config.get("ray_camera_gain", 0.)
        if self.ray_camera_gain:
            self.affine_head = RayCameraAffineHead(self.affine_head)

    def load_trainable_state(self, state, *, initialize_geometry=False):
        if initialize_geometry:
            obsolete = ("ray_encoder.", "patch_geometry.", "camera_geometry.")
            state = {key: value for key, value in state.items() if not key.startswith(obsolete)}
        super().load_trainable_state(state, initialize_geometry=initialize_geometry)

    def encode_appearance(self, images):
        batch, views = images.shape[:2]
        tokens, rope = self.omega.prepare_tokens(images)
        tokens, layers = self.omega.run_pairs(tokens, rope, batch, views, 0, 20, (19,))
        patch = layers[19][:, :, self.omega.patch_token_start:]
        fine = self.fine_rgb(images.flatten(0, 1)).unflatten(0, (batch, views))
        return tokens, rope, patch, fine

    def _inject(self, tokens, residual):
        start = self.omega.patch_token_start
        patches = tokens[:, :, start:]
        # Match the scale of the pretrained residual stream without changing RGB queries.
        rms = patches.detach().float().square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1.)
        update = self.ray_residual_gain * rms * residual.float()
        return torch.cat((tokens[:, :, :start], patches + update.to(patches.dtype)), dim=-2)

    @staticmethod
    def _regional_geometry(residual, masks):
        batch, views, _, width = residual.shape
        tile = GRID // 2
        shape = (batch, views, 2, tile, 2, tile)
        valid = masks.reshape(shape)
        grid = residual.reshape(*shape, width).float()
        return ((grid * valid[..., None]).sum((3, 5)) / valid.sum((3, 5)).clamp_min(1)[..., None]).flatten(2)

    def _read_camera(self, camera, first, second, masks):
        if not self.ray_camera_gain:
            return camera
        with torch.autocast(device_type=camera.device.type, enabled=False):
            regions = torch.cat((self._regional_geometry(first, masks), self._regional_geometry(second, masks)), dim=-1)
            return torch.cat((camera.float(), self.ray_camera_gain * regions), dim=-1)

    def _calibrate(self, tokens, rope, appearance, inputs, rays):
        batch, views = tokens.shape[:2]
        coarse, fine = self.ray_attention.values(rays)
        masks = inputs["patch_masks"]
        coarse_update, routes = self.ray_attention.coarse(appearance, coarse, masks, rays["ray_valid"])
        tokens = self._inject(tokens, coarse_update)
        tokens, _ = self.omega.run_pairs(tokens, rope, batch, views, 20, 22)
        fine_update = self.ray_attention.fine(appearance, fine, inputs["image_masks"], rays["fine_ray_valid"], routes)
        tokens = self._inject(tokens, fine_update)
        _, layers = self.omega.run_pairs(tokens, rope, batch, views, 22, 24, (23,))
        camera = self._read_camera(layers[23][:, :, 0], coarse_update, fine_update, masks)
        return layers[23], camera

    def _encode(self, inputs, paired_rays, *, dense_geometry=False, return_local=False):
        tokens, rope, patch, local = self.encode_appearance(inputs["images"])
        descriptors = F.normalize(self.descriptor(patch).float(), dim=-1)
        appearance, fine = self.ray_attention.appearance(descriptors, local)
        calibrated, camera = self._calibrate(tokens, rope, appearance, inputs, inputs)
        if dense_geometry:
            patch = calibrated[:, :, self.omega.patch_token_start:]
        paired = None
        if paired_rays is not None:
            paired = self._calibrate(tokens, rope, appearance, inputs, paired_rays)[1]
        encoded = (descriptors, fine, patch, camera)
        return ((*encoded, local) if return_local else encoded), paired

    def encode(self, inputs):
        return self._encode(inputs, None)[0]

    def encode_paired(self, inputs, paired_rays):
        return self._encode(inputs, paired_rays)

    def encode_camera_tokens(self, inputs):
        return self._encode_single(inputs)[1]

    def encode_tokens(self, inputs):
        return self._encode_single(inputs)[0]

    def _encode_single(self, inputs):
        tokens, rope, patch, fine = self.encode_appearance(inputs["images"])
        descriptors = F.normalize(self.descriptor(patch).float(), dim=-1)
        appearance, _ = self.ray_attention.appearance(descriptors, fine)
        return self._calibrate(tokens, rope, appearance, inputs, inputs)
