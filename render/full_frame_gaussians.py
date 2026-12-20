"""Tiled rendering of one global ENU Gaussian field in native satellite pixels."""
import torch
from geometry.phase1_geometry import apply_pixel_transform
from render.enu_gaussians import prepare_gsplat_cuda
from render.rpc_gaussian_renderer import cov3d_from_scale_rotation


def project_chunk(points, camera, side, shift):
    if isinstance(camera, tuple):
        rpc, correction = camera
        rc, valid, jac = rpc.project(points, jacobian=True)
        xy = apply_pixel_transform(rc, correction).flip(-1).float()+.5
        jac = (correction[:2, :2] @ jac).flip(-2).float()
        depth = shift - points[:, 2]
    else:
        pose = camera.w2c.to(points)
        xyz = points @ pose[:3, :3].T + pose[:3, 3]
        depth = xyz[:, 2]
        valid = depth > .01
        f = camera.K.to(points)[0, 0] * (side/512)
        scale = f / depth.clamp_min(.01)
        xy = xyz[:, :2]*scale[:, None] + side/2
        jac = scale[:, None, None]*(pose[:2, :3] -
              (xyz[:, :2]/depth.clamp_min(.01)[:, None])[:, :, None]*pose[2, :3])
    return xy, jac, depth, valid & (depth > 0)


def render_scene(field, camera, hw, tile):
    """Bin by full ellipse extent, then sort all overlapping sources together in each tile."""
    prepare_gsplat_cuda()
    from gsplat.cuda._wrapper import isect_offset_encode, isect_tiles, rasterize_to_pixels

    height, width = hw
    shift = field[:, 2].max()+1
    if isinstance(camera, tuple):
        camera = camera[0].to(field.device), camera[1].to(field.device)
    chunks = []
    for part in field.split(131072):
        xy, J, depth, valid = project_chunk(part[:, :3], camera, width, shift)
        cov = J @ cov3d_from_scale_rotation(part[:, 3:6], part[:, 6:10]) @ J.transpose(1, 2)
        cov += .3*torch.eye(2, device=part.device)
        a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
        eigen = .5*(a+c+((a-c).square()+4*b.square()).sqrt())
        radius = (3.33*eigen.sqrt()).ceil()
        conic = torch.stack((c, -b, a), -1)/(a*c-b.square()).clamp_min(1e-8)[:, None]
        valid &= torch.isfinite(conic).all(-1) & torch.isfinite(radius)
        valid &= (xy+radius[:, None] > 0).all(-1) & (xy-radius[:, None] < xy.new_tensor([width, height])).all(-1)
        chunks.append(torch.cat((xy, conic, radius[:, None], depth[:, None], part[:, 10:14], part[:, 2:3]), -1)[valid])
    projected = torch.cat(chunks)
    del chunks
    if not len(projected):
        raise ValueError("no visible Gaussians in scene camera")
    xy, r = projected[:, :2], projected[:, 5:6]
    lo, hi = xy-r, xy+r
    # A large square output can consume gigabytes by itself. Keep the final
    # canvas on CPU and transfer completed tiles while retaining splats on GPU.
    image = torch.zeros((height, width, 6), dtype=field.dtype, device="cpu")
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            h, w = min(tile, height-top), min(tile, width-left)
            keep = (lo[:, 0] < left+w) & (hi[:, 0] > left) & (lo[:, 1] < top+h) & (hi[:, 1] > top)
            data = projected[keep]
            if not len(data):
                continue
            centers = (data[:, :2] - data.new_tensor([left, top]))[None]
            radii = data[None, :, 5:6].int().expand(-1, -1, 2).contiguous()
            depth = data[None, :, 6].contiguous()
            nx, ny = (w+15)//16, (h+15)//16
            _, hits, ids = isect_tiles(centers, radii, depth, 16, nx, ny)
            offsets = isect_offset_encode(hits, 1, nx, ny)
            colors = torch.cat((data[None, :, 8:12], depth[..., None]), -1)
            rgbud, alpha = rasterize_to_pixels(centers, data[None, :, 2:5].contiguous(),
                                               colors, data[None, :, 7].contiguous(), w, h, 16, offsets, ids)
            rgbud[..., 3:] /= alpha.clamp_min(1e-6)
            image[top:top+h, left:left+w] = torch.cat((rgbud, alpha), -1)[0].cpu()
    return image.numpy()
