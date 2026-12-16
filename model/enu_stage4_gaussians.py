"""A scene-level Gaussian field attached to the stage-three ENU surface."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from geometry.phase1_geometry import GRID, SIZE
from model.enu_gaussian_footprint import footprint_opacity_factor, rotate_about_up, source_footprints
from model.enu_stage3_reconstruction import ENUStage3Reconstructor


SURFACE_HEADS = ("point_decoder.", "surface_fusion.", "height_head.", "point_head.")
OPACITY_PRIOR = .4


def scale_render_gradient(value, gain):
    if gain == 1.:
        return value
    fixed = value.detach()
    return fixed + gain * (value - fixed) if gain else fixed


def gaussian_rgb(rgb, residual, limit=None):
    if limit is None:
        return (torch.logit(rgb.clamp(.002, .998)) + 2 * residual.tanh()).sigmoid()
    return (rgb + limit * residual.tanh()).clamp(0, 1)


def gaussian_opacity(residual, limit=None):
    if limit is None:
        return (residual + math.log(2 / 3)).sigmoid()
    return OPACITY_PRIOR + limit * residual.tanh()


class LocalGaussianDecoder(nn.Module):
    """Use a shared local image embedding to refine color and shape independently."""

    def __init__(self):
        super().__init__()
        self.fine_norm = nn.LayerNorm(64)
        self.embedding = nn.Sequential(nn.Linear(67, 32), nn.GELU())
        self.color = nn.Linear(32, 3)
        self.shape = nn.Sequential(nn.Linear(84, 64), nn.GELU(), nn.Linear(64, 8))
        for output in (self.color, self.shape[-1]):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def forward(self, rgb, local):
        return self.embedding(torch.cat((rgb, self.fine_norm(local.float())), dim=-1))


class MultiviewGaussianDecoder(nn.Module):
    """Decode Gaussian attributes from source color and final Omega patch tokens."""

    def __init__(self):
        super().__init__()
        self.patch_projection = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 64), nn.GELU())
        self.attributes = nn.Sequential(nn.Linear(67, 64), nn.GELU(), nn.Linear(64, 11))
        nn.init.zeros_(self.attributes[-1].weight)
        nn.init.zeros_(self.attributes[-1].bias)

    def patch_grid(self, patches, side):
        features = self.patch_projection(patches).transpose(1, 2).unflatten(-1, (GRID, GRID))
        return F.interpolate(features, (side, side), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)

    def predict_samples(self, rgb, patches, side, selected):
        views = [view for view, _ in selected]
        features = self.patch_projection(patches[views]).transpose(1, 2).unflatten(-1, (GRID, GRID))
        predictions = []
        rgb_by_view = rgb.split([len(indices) for _, indices in selected])
        for index, ((_, pixel_indices), colors) in enumerate(zip(selected, rgb_by_view, strict=True)):
            for indices, colors_chunk in zip(pixel_indices.split(32768), colors.split(32768), strict=True):
                row = indices.div(side, rounding_mode="floor")
                col = indices.remainder(side)
                grid = (torch.stack((col, row), dim=-1).float() + .5) * (2. / side) - 1.
                sampled = F.grid_sample(features[index:index + 1], grid[None, None],
                                        padding_mode="border", align_corners=False)
                predictions.append(self(colors_chunk, sampled[0, :, 0].T).float())
        return torch.cat(predictions)

    def forward(self, rgb, features):
        return self.attributes(torch.cat((rgb, features), dim=-1))


class NativeGaussianSurface(nn.Module):
    """Predict per-pixel ENU corrections from the inherited surface features and native RGB."""

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv2d(48, 16 * 8, 3, padding=1),
            nn.PixelShuffle(4),
            nn.GELU(),
        )
        self.pixel_head = nn.Sequential(
            nn.Conv2d(11, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 3, 1),
        )
        # A new head is exactly equivalent to the inherited geometry until trained.
        nn.init.zeros_(self.pixel_head[-1].weight)
        nn.init.zeros_(self.pixel_head[-1].bias)

    def forward(self, images, features):
        context = self.context(features.detach())
        return self.pixel_head(torch.cat((context, images.to(context)), dim=1)).float()


class ENUGaussianModel(nn.Module):
    def __init__(self, weights, config):
        super().__init__()
        data = config["data"]
        self.geometry = ENUStage3Reconstructor(weights, config["model"], config["geometry"],
                                               data["fit"]["up_range_m"], ray_up_m=data["ray_up_m"])
        self.geometry_keys = tuple(self.geometry.trainable_state())
        self.mode = config["stage4"]["mode"]
        appearance = config["stage4"].get("appearance")
        self.multiview_decoder = MultiviewGaussianDecoder() if appearance == "multiview" else None
        self.gaussian = None
        if self.multiview_decoder is None:
            self.gaussian = nn.Sequential(nn.Linear(52, 64), nn.GELU(), nn.Linear(64, 11))
            nn.init.normal_(self.gaussian[-1].weight, std=1e-3)
            nn.init.zeros_(self.gaussian[-1].bias)
        self.appearance = None
        if appearance in ("source", "fine_rgb"):
            self.appearance = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 3))
            nn.init.zeros_(self.appearance[-1].weight)
            nn.init.zeros_(self.appearance[-1].bias)
        self.local_decoder = LocalGaussianDecoder() if appearance == "fine_rgb" else None
        self.native_surface = NativeGaussianSurface() if config["stage4"].get("native_surface") else None

    def initialize(self, state):
        if state["phase"] == "enu_stage4_gaussians_v1":
            weights = state["model"]
            self.load_inherited_geometry(weights["geometry"])
            if self.multiview_decoder is not None:
                if "multiview_decoder" in weights:
                    self.multiview_decoder.load_state_dict(weights["multiview_decoder"])
            elif "multiview_decoder" in weights:
                raise ValueError("the checkpoint needs the multi-view Gaussian decoder")
            else:
                self.gaussian.load_state_dict(weights["gaussian"])
                if self.appearance is not None and "appearance" in weights:
                    self.appearance.load_state_dict(weights["appearance"])
                if "local_decoder" in weights:
                    if self.local_decoder is None:
                        raise ValueError("the checkpoint needs the fine_rgb Gaussian decoder")
                    self.local_decoder.load_state_dict(weights["local_decoder"])
            if "native_surface" in weights:
                if self.native_surface is None:
                    raise ValueError("the checkpoint needs the native Gaussian surface head")
                self.native_surface.load_state_dict(weights["native_surface"])
        else:
            self.load_inherited_geometry(state["model"])
        if self.mode != "shared":
            for name, parameter in self.geometry.named_parameters():
                trainable = self.mode == "joint" and name.startswith(SURFACE_HEADS)
                parameter.requires_grad_(trainable)

    @torch.no_grad()
    def load_inherited_geometry(self, state):
        weights = dict(self.geometry.named_parameters())
        if state.keys() != set(self.geometry_keys):
            raise ValueError("the inherited geometry tensor keys differ")
        for name in self.geometry_keys:
            if weights[name].shape != state[name].shape:
                raise ValueError(f"the inherited geometry tensor shape differs for {name}")
            weights[name].copy_(state[name])

    def gaussian_parameters(self):
        for module in (self.gaussian, self.appearance, self.local_decoder, self.multiview_decoder, self.native_surface):
            if module is not None:
                yield from module.parameters()

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "frozen":
            self.geometry.eval()
        return self

    def trainable_state(self):
        # Stage-four checkpoints carry every inherited delta, including frozen deltas.
        weights = dict(self.geometry.named_parameters())
        state = {"geometry": {name: weights[name].detach() for name in self.geometry_keys}}
        for name in ("gaussian", "appearance", "local_decoder", "multiview_decoder", "native_surface"):
            module = getattr(self, name)
            if module is not None:
                state[name] = module.state_dict()
        return state

    @property
    def needs_surface_features(self):
        return self.multiview_decoder is None or self.native_surface is not None

    def encode_surfaces(self, inputs):
        """Batch the shared image encoder and dense neural decoder before RPC projection."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.mode != "frozen"):
            return self.geometry.encode_surfaces(inputs, return_local=self.local_decoder is not None,
                                                 return_features=self.needs_surface_features)

    def prepare_surface(self, inputs, cameras, *, prepared=None):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.mode != "frozen"):
            if prepared is None:
                encoded = self.geometry.encode(inputs, return_local=self.local_decoder is not None)
                decoded = None
            else:
                encoded, decoded = prepared
            local = encoded[4].detach().flatten(0, 1) if self.local_decoder is not None else None
            encoded = encoded[:4]
            affine = self.geometry.predict_affines(encoded[3][0], return_raw_reference=True)
            multiview = self.multiview_decoder is not None
            surface = self.geometry.reconstruct(inputs, cameras, encoded=encoded, affine_prediction=affine,
                                                return_rpc_surface=True, return_features=self.needs_surface_features,
                                                decoded=decoded)
            if multiview:
                surface["multiview_tokens"] = encoded[2][0]
            if local is not None:
                surface["local_rgb_features"] = local
        return encoded, affine, surface

    def gaussian_coordinates(self, inputs, up, xy_offset, options, *, side, features=None, learned=True):
        """Decode the Up and XY fields used for the subsequent RPC inverse."""
        fields = torch.cat((up[:, None], xy_offset.movedim(-1, 1)), dim=1)
        if fields.shape[-2:] != (side, side):
            fields = F.interpolate(fields, (side, side), mode="bilinear", align_corners=False)
        native = options.get("native_surface")
        if native and side != SIZE:
            raise ValueError("the native Gaussian surface requires a 512 prediction grid")
        if native and learned:
            rgb = inputs["images"][0]
            rgb = rgb * inputs["image_masks"][0, :, None].to(rgb)
            residual = self.native_surface(rgb, features).tanh()
            limit = residual.new_tensor([native["max_up_m"], native["max_xy_m"], native["max_xy_m"]])
            fields = fields + residual * limit[None, :, None, None]
        return fields[:, 0], fields[:, 1:].movedim(1, -1)

    def gaussian_surface(self, inputs, surface, options, *, learned=True):
        side = options.get("prediction_side", surface["up"].shape[-1])
        if side == surface["up"].shape[-1] and not options.get("native_surface"):
            return surface
        up, offset = self.gaussian_coordinates(
            inputs, surface["up"], surface["xy_offset"], options, side=side,
            features=surface.get("features"), learned=learned,
        )
        sampled = self.geometry.project_dense_surface(
            inputs, surface["cameras"], up, offset, surface["correction"],
            return_rpc_surface=options["center"] == "rpc",
        )
        for name in ("multiview_tokens", "features", "local_rgb_features"):
            if name in surface:
                sampled[name] = surface[name]
        return sampled

    def predict_field(self, inputs, surface, source_indices, options, *, similarity=None, learned=True,
                      appearance_stats=None):
        centers = surface["points"] if options["center"] == "final" else surface["rpc_points"]
        validity = surface["valid"] if options["center"] == "final" else surface["rpc_valid"]
        if similarity is not None:
            centers = similarity.inverse(centers)
        centers = scale_render_gradient(centers, options.get("center_grad_gain", 1.))
        side = centers.shape[1]
        colors = inputs["images"][0].float()
        if colors.shape[-2:] != (side, side):
            colors = F.interpolate(colors, size=(side, side), mode="bilinear", align_corners=False)
        colors = colors.permute(0, 2, 3, 1)
        multiview = self.multiview_decoder is not None
        feature_gain = options.get("feature_grad_gain", 1.)
        local = None
        if self.local_decoder is not None and learned:
            local = surface["local_rgb_features"].detach()
            if local.shape[-2:] != (side, side):
                local = F.interpolate(local, size=(side, side), mode="bilinear", align_corners=False)
            local = local.permute(0, 2, 3, 1)
        sigma_px = options.get("footprint_sigma_px")
        selected, steps, footprints = [], [], []
        prior_scale = centers.new_tensor((1., 1., .6), dtype=torch.float32) * options.get("scale_multiplier", 1.)
        budget = options["max_gaussians"]
        per_view, extra = divmod(budget, len(source_indices)) if budget is not None else (None, 0)
        for position, view in enumerate(source_indices):
            with torch.no_grad():
                if per_view is None:
                    indices = validity[view].flatten().nonzero().flatten()
                else:
                    quota = per_view + (position < extra)
                    indices = _sample_grid(validity[view], quota)
                if not len(indices):
                    continue
                if sigma_px is not None:
                    count = side if per_view is None else _lattice_count(side, quota)
                    footprints.append(source_footprints(
                        centers[view].detach().float(), validity[view], indices, surface["cameras"][view],
                        surface["correction"][view], count, sigma_px, prior_scale,
                    ))
                if not multiview:
                    local_step = _neighbor_spacing(centers[view].detach(), validity[view])
                    sample_step = local_step * (side / math.sqrt(len(indices)))
                    steps.append(sample_step.expand(len(indices)))
            selected.append((view, indices))
        if not selected:
            from render.enu_gaussians import UnusableRender
            raise UnusableRender("no source surface with valid points")

        def take(tensor):
            return torch.cat([tensor[view].flatten(0, 1)[indices] for view, indices in selected])

        points = take(centers).float()
        keep = (_unique_voxels(points.detach(), options["voxel_m"])
                if options.get("voxel_m", 0.) > 0 else slice(None))
        sampled_rgb = take(colors)
        points, rgb = points[keep], sampled_rgb[keep]
        raw = points.new_zeros((len(points), 11))
        latent = None
        if multiview:
            scale_ref = prior_scale.expand_as(points)
            if footprints:
                scale_ref, yaw_half, source_jacobian, cell_area_ratio = (
                    torch.cat(parts)[keep] for parts in zip(*footprints, strict=True)
                )
            if learned:
                patches = scale_render_gradient(surface["multiview_tokens"], feature_gain)
                if "prediction_side" in options:
                    raw = self.multiview_decoder.predict_samples(sampled_rgb, patches, side, selected)[keep]
                else:
                    features = self.multiview_decoder.patch_grid(patches, side)
                    raw = self.multiview_decoder(rgb, take(features)[keep]).float()
        else:
            spacing = torch.cat(steps)[keep].float()
            scale_ref = (spacing[:, None] * points.new_tensor((.6, .6, .35))).clamp(.15, 8.)
            if learned:
                features = scale_render_gradient(surface["features"], feature_gain).permute(0, 2, 3, 1)
                attributes = torch.cat((take(features)[keep].float(), rgb, spacing.log()[:, None]), dim=-1)
                raw = self.gaussian(attributes).float()
            if local is not None:
                latent = self.local_decoder(rgb, take(local)[keep])
        shape_raw = raw[:, :8]
        if latent is not None:
            shape_raw = shape_raw + self.local_decoder.shape(torch.cat((attributes, latent), dim=-1)).float()
        shape_delta = options.get("shape_residual_limit", 1.) * shape_raw[:, :7].tanh()
        scales = (scale_ref * shape_delta[:, :3].exp()).clamp(.15, 8.)
        quats = F.normalize(shape_delta[:, 3:7] * .5 + points.new_tensor((1., 0., 0., 0.)), dim=-1)
        alpha = gaussian_opacity(shape_raw[:, 7], options.get("opacity_limit"))
        color_residual = raw[:, 8:]
        if self.appearance is not None and learned:
            color_residual = self.appearance(rgb).float()
            if latent is not None:
                color_residual = color_residual + self.local_decoder.color(latent).float()
        color = gaussian_rgb(rgb, color_residual, options.get("color_limit"))
        if appearance_stats is not None:
            delta = color - rgb
            mean = delta.detach().mean(dim=0)
            appearance_stats.update(color_deviation=delta.abs().mean(), rgb_delta_r=float(mean[0]),
                                    rgb_delta_g=float(mean[1]), rgb_delta_b=float(mean[2]),
                                    gaussian_opacity_mean=float(alpha.detach().mean()),
                                    opacity_deviation=(alpha - OPACITY_PRIOR).abs().mean())
        if footprints:
            quats = rotate_about_up(quats, yaw_half)
            area_factor = footprint_opacity_factor(scales, quats, source_jacobian, prior_scale, cell_area_ratio)
            if appearance_stats is not None:
                appearance_stats.update(footprint_opacity_factor=float(area_factor.detach().mean()),
                                        footprint_cell_area_ratio=float(cell_area_ratio.mean()))
        reference_budget = options.get("opacity_reference_budget")
        if reference_budget is not None:
            reference_count = min(reference_budget, len(source_indices) * options["opacity_reference_side"]**2)
            density_factor = min(1., reference_count / len(points))
            if appearance_stats is not None:
                appearance_stats["opacity_density_factor"] = density_factor
        else:
            density_factor = 1.
        if footprints or reference_budget is not None:
            # Apply global count and local projected area corrections in optical thickness.
            factor = density_factor * area_factor if footprints else density_factor
            alpha = -torch.expm1(factor * torch.log1p(-alpha.clamp(max=1. - 1e-6)))
            if appearance_stats is not None:
                appearance_stats["raster_opacity_mean"] = float(alpha.detach().mean())
        return {"means": points, "scales": scales, "quats": quats, "alpha": alpha, "rgb": color}, scale_ref


def _lattice_count(side, quota):
    return min(side, max(1, math.ceil(math.sqrt(quota))))


def _sample_grid(valid, quota):
    side = valid.shape[0]
    count = _lattice_count(side, quota)
    axis = ((torch.arange(count, device=valid.device) + .5) * side / count).long()
    row, col = torch.meshgrid(axis, axis, indexing="ij")
    index = (row * side + col)[valid[row, col]]
    if len(index) > quota:
        index = index[(torch.arange(quota, device=valid.device) * len(index) // quota).long()]
    return index


def _neighbor_spacing(points, valid):
    distances = torch.cat((
        (points[1:] - points[:-1]).norm(dim=-1)[valid[1:] & valid[:-1]],
        (points[:, 1:] - points[:, :-1]).norm(dim=-1)[valid[:, 1:] & valid[:, :-1]],
    ))
    distances = distances[(distances > 1e-4) & distances.isfinite()]
    return distances.median().clamp(.05, 20.) if len(distances) else points.new_tensor(1.)


def _unique_voxels(points, voxel):
    _, bins = torch.unique(torch.floor(points / voxel).to(torch.int64), dim=0, return_inverse=True)
    index = torch.arange(len(points), device=points.device)
    first = torch.full_like(index, len(points)).scatter_reduce_(0, bins, index, reduce="amin", include_self=True)
    return first[first < len(points)].sort().values
