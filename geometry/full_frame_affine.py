"""Pixel-centre row/column affines. All fitting and conjugation use float64."""
import numpy as np
import torch


def restrict(matrix, origin):
    """T @ matrix @ T^-1 where T subtracts the window's (top,left)."""
    out = matrix.clone()
    offset = matrix.new_tensor(origin[:2])
    out[:2, 2] += matrix[:2, :2] @ offset - offset
    return out


def extent(matrix, hw):
    h, w = hw
    corners = matrix.new_tensor([[0, 0], [0, w-1], [h-1, 0], [h-1, w-1]])
    return float((corners @ matrix[:2, :2].T + matrix[:2, 2] - corners).norm(dim=-1).max())


# Probability, centre translation norm in pixels, maximum linear displacement
# from the full image centre to its corners (independent of scene size).
MIX = {
    "clean": (.10, (0., 0.), (0., 0.)),
    "small": (.20, (0., 3.), (0., 1.)),
    "translation": (.50, (3., 8.), (0., 2.)),
    "affine": (.15, (2., 6.), (1., 4.)),
    "linear": (.05, (1., 4.), (3., 6.)),
}


def draw_full_affine(rng, hw, *, limit=11.):
    kind = rng.choice(list(MIX), p=[x[0] for x in MIX.values()]).item()
    if kind == "clean":
        return kind, torch.eye(3, dtype=torch.double)
    _, translation, slope = MIX[kind]
    center = (np.array(hw) - 1.) / 2
    corners = center * np.array([[1., 1.], [1., -1.]])
    for _ in range(64):
        angle = rng.uniform(0, 2*np.pi)
        shift = rng.uniform(*translation) * np.array([np.cos(angle), np.sin(angle)])
        linear = rng.normal(size=(2, 2))
        linear *= rng.uniform(*slope) / max(1e-12, np.linalg.norm(corners @ linear.T, axis=1).max())
        d = np.eye(3)
        d[:2, :2] += linear
        d[:2, 2] = shift - linear @ center
        matrix = torch.from_numpy(d)
        if (np.linalg.det(d[:2, :2]) > 0 and extent(matrix, hw) <= 10.
                and extent(torch.linalg.inv(matrix), hw) <= limit):
            return kind, matrix
    raise ValueError("affine output limit is incompatible with full-frame augmentation")


def configure_sampling(cfg, sampler, requested, resume_state=None):
    """Apply only to the live training sampler, never to validation or index caches."""
    if resume_state is not None:
        saved = resume_state["config"]["train"].get("affine_sampling", "legacy")
        if requested and requested != saved:
            raise ValueError("use --init-from in a new directory to change affine sampling")
        requested = saved
    default = "full-frame" if sampler.config.get("affine_augmentation") == "rpc_refit" else "legacy"
    mode = requested or cfg["train"].get("affine_sampling", default)
    if mode not in ("legacy", "full-frame"):
        raise ValueError("invalid affine_sampling")
    if mode == "full-frame":
        if sampler.config.get("affine_augmentation") != "rpc_refit" or not sampler.config.get("clean_reference"):
            raise ValueError("full-frame sampling requires rpc_refit and a clean reference")
        cfg["train"]["affine_sampling"] = mode
        sampler.config = {**sampler.config, "affine_sampling": mode,
                          "affine_output_limit": cfg["geometry"].get("affine_limit_px") or 11.}
    else:
        cfg["train"].pop("affine_sampling", None)
        sampler.config = {k: v for k, v in sampler.config.items() if k not in ("affine_sampling", "affine_output_limit")}


def apply(matrix, pixels):
    return pixels @ matrix[:2, :2].T + matrix[:2, 2]


def grid(hw, n):
    return np.stack(np.meshgrid(*(np.linspace(0, d-1, n) for d in hw), indexing="ij"), -1).reshape(-1, 2)


def fit_scene(observations, hw, method="hybrid", delta=1.5):
    """Fit a displacement field from (window origin, local correction) observations."""
    if method not in {"center", "grid", "hybrid", "translation"}:
        raise ValueError(method)
    origins = np.array([o[:2] for o, _ in observations], dtype=float)
    matrices = np.stack([c for _, c in observations])
    center = (np.array(hw)-1)/2
    scale = np.array(hw)/2
    local = grid((512, 512), 5)
    x = origins[:, None] + local
    d = np.stack([apply(c, local)-local for c in matrices])
    if not np.isfinite(d).all():
        raise ValueError("nonfinite affine prediction")
    unique, idx, counts = np.unique(origins, axis=0, return_inverse=True, return_counts=True)
    weight = 1. / counts[idx.reshape(-1)]
    basis = np.concatenate(((x-center)/scale, np.ones_like(x[..., :1])), axis=-1)
    cell = np.ones(25) / 25
    if method in ("center", "hybrid"):
        cell *= 0. if method == "center" else .25
        cell[12] += 1-cell.sum()
    cond = np.linalg.cond(np.c_[(unique+255.5-center)/scale, np.ones(len(unique))])
    quadrants = len(np.unique(unique+255.5 >= center, axis=0))
    supported = (len(unique) >= 6 and quadrants >= 3 and cond < 30
                 and np.all(np.ptp(unique, axis=0) >= scale))
    translation = method == "translation" or not supported
    if translation:
        basis = basis[..., -1:]
    robust = weight
    for _ in range(10):
        sw = np.sqrt(robust[:, None, None]*cell[None, :, None])
        coef = np.linalg.lstsq((basis*sw).reshape(-1, basis.shape[-1]), (d*sw).reshape(-1, 2), rcond=None)[0]
        residual = np.sqrt((np.square(basis @ coef-d).sum(-1)*cell).sum(-1))
        robust = weight * np.minimum(1., delta / np.maximum(residual, 1e-10))
    out = np.eye(3)
    linear = np.zeros((2, 2)) if translation else coef[:2].T/scale
    out[:2, :2] += linear
    out[:2, 2] = coef[-1] - linear @ center
    if np.linalg.det(out[:2, :2]) <= 0:
        raise ValueError("non-invertible scene affine")
    return out, {"windows": len(unique), "translation_only": bool(translation),
                 "condition": float(cond) if np.isfinite(cond) else None,
                 "p90_residual_px": float(np.quantile(residual, .9)),
                 "max_shift_px": extent(torch.from_numpy(out), hw)}
