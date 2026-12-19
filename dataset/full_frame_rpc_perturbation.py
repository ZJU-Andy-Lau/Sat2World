"""Reproducible full-image RPC perturbations for clean-camera evaluation."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dataset.phase1_dataset import cached_rpc
from geometry.full_frame_affine import draw_full_affine, extent
from scripts.phase1_match import atomic_json


def draw_test_affine(rng, hw, magnitude, mode):
    """Draw a full-frame affine with a prescribed maximum corner displacement."""
    identity = torch.eye(3, dtype=torch.double)
    if magnitude == 0:
        return identity, "identity"
    for _ in range(64):
        if mode == "mixed":
            kind, direction = draw_full_affine(rng, hw)
            if kind == "clean":
                continue
        else:
            angle = rng.uniform(0, 2*np.pi)
            shift = np.array((np.cos(angle), np.sin(angle)))
            linear = np.zeros((2, 2))
            if mode == "affine":
                linear = rng.normal(size=(2, 2))
                center = (np.asarray(hw)-1.)/2
                corners = center * np.array(((1., 1.), (1., -1.)))
                linear *= rng.uniform(.4, 1.6) / max(1e-12, np.linalg.norm(corners @ linear.T, axis=1).max())
            direction = identity.clone()
            direction[:2, :2] += torch.from_numpy(linear)
            direction[:2, 2] = torch.from_numpy(shift-linear @ ((np.asarray(hw)-1.)/2))
            kind = mode
        size = extent(direction, hw)
        if size < 1e-10:
            continue
        matrix = identity + (direction-identity) * (magnitude/size)
        if torch.linalg.det(matrix[:2, :2]) > 1e-6:
            return matrix, kind
    raise ValueError(f"unable to sample an invertible {mode} perturbation of {magnitude:g}px for {hw}")


def _text_with_perturbation(source, rpc, matrix):
    """Compose D on the true RPC projection, including any existing adjustment."""
    if np.array_equal(matrix, np.eye(3)):
        return source
    adjustment = np.eye(3)
    adjustment[:2] = rpc.adjust_params.detach().cpu().numpy()
    inverse = adjustment @ np.linalg.inv(matrix)
    a, b, c, d, e, f = (-inverse[0, 2], -inverse[0, 1], 1-inverse[0, 0],
                         -inverse[1, 2], 1-inverse[1, 1], -inverse[1, 0])
    text = source.decode("utf-8")
    base = text.split("RFM_CORRECTION_PARAMETERS", 1)[0].rstrip()
    labels = ("LINE_OFFSET", "LINE_SAMPLE", "LINE_LINE", "SAMP_OFFSET", "SAMP_SAMPLE", "SAMP_LINE")
    suffix = "".join(f"{key}: {value:.17g}\n" for key, value in zip(labels, (a, b, c, d, e, f)))
    return (base + "\n\nRFM_CORRECTION_PARAMETERS:\n" + suffix).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare_test_rpcs(views, output, scene_id, bounds, seed, mode, *, clean_reference=None):
    """Make an isolated noisy RPC directory, with immutable experiment provenance."""
    output = Path(output)
    path = output / "rpc_perturbation.json"
    rows, files = {}, {}
    for i, view in sorted(views.items()):
        rng = np.random.default_rng(np.random.SeedSequence([seed, scene_id, i]))
        magnitude = 0. if i == clean_reference else float(rng.uniform(*bounds))
        drawn, kind = draw_test_affine(rng, view.full_hw, magnitude, mode)
        matrix = drawn.numpy()
        source = Path(view.rpc_path).read_bytes()
        noisy = _text_with_perturbation(source, cached_rpc(view.rpc_path), matrix)
        relative = f"perturbed_rpcs/view_{i}.txt"
        files[i] = (relative, noisy)
        rows[str(i)] = dict(truth_rpc_sha256=_sha(source), input_rpc_sha256=_sha(noisy), input_rpc=relative,
                            kind=kind, forward=matrix.tolist(), inverse=np.linalg.inv(matrix).tolist(),
                            max_corner_displacement_px=extent(drawn, view.full_hw))
    manifest = dict(version=1, scene_id=int(scene_id), seed=int(seed), mode=mode, bounds_px=list(bounds),
                    clean_reference=clean_reference, views=rows)
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("RPC perturbation settings or truth RPCs changed; use a new output directory")
    if not path.exists():
        atomic_json(path, manifest)
    changed = False
    for relative, data in files.values():
        rpc_path = output / relative
        rpc_path.parent.mkdir(exist_ok=True)
        if not rpc_path.is_file() or rpc_path.read_bytes() != data:
            temporary = rpc_path.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(rpc_path)
            changed = True
    if changed:
        cached_rpc.cache_clear()
    noisy_views = load_test_rpcs(views, output, manifest)
    return noisy_views, manifest


def load_test_rpcs(truth_views, output, manifest=None):
    """Reload the exact perturbed cameras, checking both RPC versions."""
    output = Path(output)
    manifest = json.loads((output / "rpc_perturbation.json").read_text()) if manifest is None else manifest
    if set(map(int, manifest["views"])) != set(truth_views):
        raise ValueError("truth dataset view IDs differ from the perturbation manifest")
    noisy_views = {}
    for i, view in truth_views.items():
        row = manifest["views"][str(i)]
        path = output / row["input_rpc"]
        if (_sha(Path(view.rpc_path).read_bytes()) != row["truth_rpc_sha256"]
                or _sha(path.read_bytes()) != row["input_rpc_sha256"]):
            raise ValueError(f"truth or perturbed RPC changed for view {i}")
        truth = cached_rpc(view.rpc_path)
        noisy = cached_rpc(str(path))
        truth_forward = np.eye(3)
        truth_forward[:2] = truth.adjust_params_inv.detach().cpu().numpy()
        expected = np.asarray(row["forward"]) @ truth_forward
        if not np.allclose(noisy.adjust_params_inv.detach().cpu().numpy(), expected[:2], atol=1e-10, rtol=0):
            raise ValueError(f"incorrect RPC affine composition for view {i}")
        noisy_views[i] = replace(view, rpc_path=str(path))
    return noisy_views
