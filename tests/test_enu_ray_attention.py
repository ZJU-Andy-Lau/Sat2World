import torch

from dataset.enu_dataset import enu_ray_grid
from geometry.enu_bundle import pixel_affine
from loss.enu_affine_objective import paired_grid_residual
from model.enu_cross_view_calibrator import RayCameraAffineHead
from model.enu_ray_attention import ENURayAttention, fine_patches


def test_fine_rpc_lattice_matches_cnn_centers_and_patch_layout():
    class Camera:
        @staticmethod
        def unproject_at_up(pixels, up):
            return torch.cat((pixels, up[:, None]), dim=-1), up.isfinite(), torch.zeros_like(up)

    levels = torch.arange(-90, 91, 30, dtype=torch.float64)
    rays, valid, error = enu_ray_grid([Camera()], levels, 128)
    assert rays.shape == (1, 128, 128, 7, 3)
    assert valid.all() and error == 0
    patch = fine_patches(rays[None, ..., 3, :])[0, 0, 0].reshape(4, 4, 3) * 200
    axis = torch.tensor([1.5, 5.5, 9.5, 13.5])
    torch.testing.assert_close(patch[..., 0], axis[:, None].expand(4, 4))
    torch.testing.assert_close(patch[..., 1], axis[None, :].expand(4, 4))
    torch.testing.assert_close(rays[0, 0, 0, :, 2] * 200, levels.float())


def test_paired_grid_loss_has_the_correct_sign_and_both_gradients():
    first = pixel_affine(torch.tensor([[2., -3., 0.15, .2, -.1, .4],
                                       [-1., .4, .2, -.3, .4, -.1]]))
    second = pixel_affine(torch.tensor([[-2., 1., -.3, .2, 0., .1],
                                        [1., -.4, -.2, .3, -.4, .1]]))
    exact, baseline = paired_grid_residual(first, second, first, second)
    torch.testing.assert_close(exact, torch.zeros_like(exact), atol=1e-10, rtol=0)
    start_a = torch.zeros(2, 6, requires_grad=True)
    start_b = torch.zeros(2, 6, requires_grad=True)
    residual, _ = paired_grid_residual(pixel_affine(start_a), pixel_affine(start_b), first, second)
    torch.testing.assert_close(residual, baseline)
    residual.square().mean().backward()
    assert start_a.grad.abs().sum() > 0 and start_b.grad.abs().sum() > 0
    with torch.no_grad():
        stepped, _ = paired_grid_residual(pixel_affine(start_a - .1 * start_a.grad),
                                          pixel_affine(start_b - .1 * start_b.grad), first, second)
    assert stepped.square().mean() < residual.square().mean()


def test_coarse_routes_depend_on_rgb_even_when_ray_values_change():
    torch.manual_seed(2)
    reader = ENURayAttention(candidates=2, activation_checkpointing=False)
    q = torch.randn(1, 3, 64)
    k = q.clone()
    src, tgt = torch.randn_like(q) * .1, torch.randn_like(k) * .1
    mask = torch.ones(1, 3, dtype=torch.bool)
    baseline, route = reader._coarse_pair(q, k, src, tgt, mask, mask, mask, mask)
    changed, other_route = reader._coarse_pair(q, k, src, tgt + .1, mask, mask, mask, mask)
    assert not torch.allclose(changed, baseline)
    torch.testing.assert_close(route, other_route)
    _, moved_route = reader._coarse_pair(q, k.roll(1, dims=1), src, tgt, mask, mask, mask, mask)
    assert not torch.equal(route, moved_route)
    unsupported, _ = reader._coarse_pair(q, k, src, tgt, mask, ~mask, mask, mask)
    assert torch.isfinite(unsupported).all()
    assert torch.count_nonzero(unsupported) == 0


def test_fine_attention_isolates_batches_and_masks_invalid_values():
    torch.manual_seed(3)
    reader = ENURayAttention(candidates=2, activation_checkpointing=False)
    shape = 2, 3, 16, 64
    q = torch.nn.functional.normalize(torch.randn(shape), dim=-1).requires_grad_(True)
    k = q.detach().clone().requires_grad_(True)
    source = torch.randn(shape) * .1
    target = (torch.randn(shape) * .1).requires_grad_(True)
    mask = torch.ones(shape[:-1], dtype=torch.bool)
    route = torch.tensor([[[0, 1], [1, 2], [2, 0]]] * 2)
    baseline = reader._fine_chunk(q, k, source, target, mask, mask, mask, mask, route)
    wrong_rgb = k.detach().clone()
    wrong_rgb[1] = wrong_rgb[1].roll(4, dims=1)
    changed = reader._fine_chunk(q, wrong_rgb, source, target, mask, mask, mask, mask, route)
    torch.testing.assert_close(changed[0], baseline[0])
    assert not torch.allclose(changed[1], baseline[1])
    unsupported = reader._fine_chunk(q, k, source, target, mask, mask, mask, ~mask, route)
    assert torch.count_nonzero(unsupported) == 0
    baseline.square().mean().backward()
    assert all(tensor.grad is not None and tensor.grad.norm() > 0 for tensor in (q, k, target))


def test_camera_head_preserves_differential_geometry_with_fixed_visual_token():
    visual = torch.nn.Sequential(torch.nn.LayerNorm(2), torch.nn.Linear(2, 6))
    head = RayCameraAffineHead(visual)
    camera = torch.ones(3, 2)
    geometry = torch.randn(3, 8, requires_grad=True)
    first = head(torch.cat((camera, geometry), dim=-1))
    second = head(torch.cat((camera, -geometry), dim=-1))
    torch.testing.assert_close(first - second, 2. * head.geometry(geometry), atol=1e-7, rtol=1e-4)
    (first - second).square().sum().backward()
    assert geometry.grad.norm() > 0
