"""Up-preserving scene-coordinate augmentation for observed RPCs and point maps."""

import math
from dataclasses import dataclass

import torch

from geometry.enu_rpc import CropCamera


@dataclass(frozen=True)
class ENUSimilarity:
    scale: float
    yaw_deg: float
    translation: torch.Tensor

    def to(self, device):
        return ENUSimilarity(self.scale, self.yaw_deg, self.translation.to(device))

    def _rotation(self, like):
        theta = math.radians(self.yaw_deg)
        c, s = math.cos(theta), math.sin(theta)
        return like.new_tensor(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))

    def forward(self, points):
        return self.scale * (points @ self._rotation(points).T) + self.translation.to(points)

    def inverse_delta(self, delta):
        return (delta @ self._rotation(delta)) / self.scale

    def inverse(self, points):
        return self.inverse_delta(points - self.translation.to(points))

    def inverse_up(self, up):
        return (up - self.translation[2].to(up)) / self.scale

    def metadata(self):
        return {"scale": self.scale, "yaw_deg": self.yaw_deg, "translation": self.translation.tolist()}


@dataclass(frozen=True)
class SimilarityCropCamera:
    """Re-express a fitted camera as P(T^-1(X)) with the same image coordinates."""

    camera: CropCamera
    transform: ENUSimilarity

    def to(self, device):
        return SimilarityCropCamera(self.camera.to(device), self.transform.to(device))

    def project(self, xyz, correction=None):
        return self.camera.project(self.transform.inverse(xyz.double()), correction)

    def unproject_at_up(self, pixel, up, correction=None, *, jacobian=False):
        transform = self.transform
        result = self.camera.unproject_at_up(pixel, transform.inverse_up(up.double()), correction,
                                             jacobian=jacobian)
        xyz, valid, error = result[:3]
        xyz = transform.forward(xyz)
        if not jacobian:
            return xyz, valid, error
        rotation_xy = transform._rotation(xyz)[:2, :2]
        xy_by_px, xy_by_up = result[3:]
        return xyz, valid, error, transform.scale * (rotation_xy @ xy_by_px), xy_by_up @ rotation_xy.T


def sample_enu_similarity(rng, options):
    scale = float(rng.uniform(*options["scale"]))
    yaw = float(rng.uniform(-options["yaw_deg"], options["yaw_deg"]))
    bound = options["translation_m"]
    shift = rng.uniform([-x for x in bound], bound)
    return ENUSimilarity(scale, yaw, torch.as_tensor(shift, dtype=torch.float64))


def augment_enu_coordinates(sample, transform):
    """Transform the full sample once without changing any pixel-frame observation."""
    inputs = dict(sample["inputs"])
    for key, mask in (("raymap", "ray_valid"), ("fine_raymap", "fine_ray_valid")):
        xyz = inputs[key]
        offset = transform.translation.to(xyz) / 200.
        rotated = transform.scale * (xyz @ transform._rotation(xyz).T) + offset
        inputs[key] = torch.where(inputs[mask][..., None], rotated, 0.)
    geometry = dict(sample["geometry"])
    geometry["cameras"] = [SimilarityCropCamera(cam, transform) for cam in geometry["cameras"]]
    geometry["enu_similarity"] = transform
    dense = geometry["dense"]
    geometry["dense"] = {**dense, "enu_m": torch.where(
        dense["valid"][..., None], transform.forward(dense["enu_m"]), 0.,
    )}
    labels = []
    for direction in sample["labels"]:
        xyz = transform.forward(direction["world_enu_m"])
        valid = (direction["target_patch"] >= 0)[..., None]
        labels.append({**direction, "world_enu_m": torch.where(valid, xyz, 0.)})
    return {**sample, "inputs": inputs, "labels": labels, "geometry": geometry,
            "metadata": {**sample["metadata"], "enu_similarity": transform.metadata()}}
