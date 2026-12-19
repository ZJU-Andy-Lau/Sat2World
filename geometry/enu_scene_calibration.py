"""Independent optical checks for accepting or rejecting neural camera proposals."""
from itertools import combinations

import cv2
import numpy as np
import torch

from dataset.io import read_image_tif
from geometry.full_frame_affine import apply, fit_scene, grid


def tracks(views, reference):
    """Mutual ratio matches to the same reference keypoint. No model features or heights."""
    detector = cv2.SIFT_create(nfeatures=4500)
    matcher = cv2.BFMatcher()
    cv2.setNumThreads(2)

    def features(view):
        rgb, mask = read_image_tif(view.image_path, return_valid_mask=True)
        gray = cv2.cvtColor((rgb.permute(1, 2, 0).numpy()*255).astype("uint8"), cv2.COLOR_RGB2GRAY)
        keys, desc = detector.detectAndCompute(gray, mask.numpy().astype("uint8"))
        return np.array([k.pt[::-1] for k in keys]), desc

    def pairs(first, second):
        return {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(first, second, k=2)
                if a.distance < .75 * b.distance}

    origin, base = features(views[reference])
    if base is None or len(base) < 2:
        return {}
    links = {}
    for i, view in views.items():
        if i == reference:
            continue
        pos, descriptors = features(view)
        if descriptors is None or len(descriptors) < 2:
            continue
        backward = pairs(descriptors, base)
        links[i] = {j: pos[k] for j, k in pairs(base, descriptors).items() if backward.get(k) == j}
    triples = {}
    for a, b in combinations(links, 2):
        shared = sorted(links[a].keys() & links[b].keys())
        if shared:
            triples[a, b] = (origin[shared], *[np.stack([links[i][j] for j in shared]) for i in (a, b)])
    return triples


def residuals(triples, rpcs, reference, matrices):
    """Triangulate two rays without the tested third view. Keep fixed track identities."""
    result = {i: [] for i in matrices}
    for (a, b), points in triples.items():
        for i, j, test, other in ((a, b, points[1], points[2]), (b, a, points[2], points[1])):
            p = torch.from_numpy(points[0])
            q = torch.from_numpy(apply(np.linalg.inv(matrices[j]), other))
            xyz, valid, _ = rpcs[reference].unproject_at_up(p, p.new_zeros(len(p)))
            for _ in range(4):
                px, ok, J = rpcs[reference].project(xyz, jacobian=True)
                qx, ok2, K = rpcs[j].project(xyz, jacobian=True)
                design = torch.cat((J, K), 1)
                valid &= ok & ok2 & torch.isfinite(design).all((1, 2))
                design = torch.where(valid[:, None, None], design, 0.)
                singular = torch.linalg.svdvals(design)
                valid &= singular[:, -1] > .01 * singular[:, 0]
                diff = torch.cat((p-px, q-qx), 1)
                step = (torch.linalg.pinv(design) @ diff[..., None]).squeeze(-1)
                xyz += torch.where(valid[:, None], step, 0.)
            predicted, ok = rpcs[i].project(xyz)
            error = np.linalg.norm(apply(matrices[i], predicted.numpy()) - test, axis=1)
            valid &= ok
            result[i].append((test, np.where(valid.numpy(), error, np.inf)))
    return {i: (np.concatenate([p for p, _ in parts]), np.concatenate([e for _, e in parts]))
            for i, parts in result.items() if parts}


def compare(baseline, candidate, hw):
    xy, first = baseline
    second = candidate[1]
    valid = np.isfinite(first) & (first < 40)
    blocks = np.floor(xy[valid]/np.array(hw)*4).astype(int)
    nblocks = len(np.unique(blocks, axis=0))
    row = dict(tracks=int(valid.sum()), blocks=nblocks)
    if valid.sum() < 24 or nblocks < 4 or not np.isfinite(second[valid]).all():
        return False, {**row, "reason": "insufficient_evidence"}
    m, p90 = np.quantile(first[valid], [.5, .9])
    m2, p902 = np.quantile(second[valid], [.5, .9])
    good = bool(m-m2 >= max(.2, .1*m) and p902 <= p90+.1)
    return good, dict(**row, baseline_median=m, median=m2, baseline_p90=p90, p90=p902, passed=good)


def calibrate(views, ref, observations, rpcs, mode):
    identity = {i: np.eye(3) for i in views}
    chosen = identity.copy()
    rows = {}
    triples = tracks(views, ref) if mode == "auto" else {}
    baseline = residuals(triples, rpcs, ref, identity)
    for i, v in views.items():
        info = rows[i] = dict(rpc=v.rpc_path, selected="identity", candidates={})
        if i == ref or not observations[i]:
            info["reason"] = "reference" if i == ref else "no_windows"
            continue
        best = np.inf
        for method in ("translation", "center", "grid", "hybrid"):
            matrix, diagnostic = fit_scene(observations[i], v.full_hw, method)
            item = info["candidates"][method] = dict(matrix=matrix.tolist(), **diagnostic)
            if mode == method:
                chosen[i], info["selected"] = matrix, method
            if mode == "auto" and i in baseline and diagnostic["max_shift_px"] <= 11:
                trial = {**identity, i: matrix}
                # The other two rays do not change when only the tested camera changes.
                ok, check = compare(baseline[i], residuals(triples, rpcs, ref, trial)[i], v.full_hw)
                item["check"] = check
                if ok and check["median"] < best-.05:
                    best = check["median"]
                    chosen[i], info["selected"] = matrix, method
        if info["selected"] == "identity":
            if mode == "auto":
                info["reason"] = "insufficient_evidence" if i not in baseline else "optical_check_rejected"
            else:
                info["reason"] = "estimate_only" if mode == "estimate" else "identity_requested"
    if mode == "auto" and any(row["selected"] != "identity" for row in rows.values()):
        joint = residuals(triples, rpcs, ref, chosen)
        accept = True
        for i in baseline:
            passed, check = compare(baseline[i], joint[i], views[i].full_hw)
            rows[i]["joint_check"] = check
            if rows[i]["selected"] != "identity":
                accept &= passed
            elif "median" in check:
                accept &= check["median"] <= check["baseline_median"]+.2 and check["p90"] <= check["baseline_p90"]+.2
        if not accept:
            chosen = identity.copy()
            for row in rows.values():
                if row["selected"] != "identity":
                    row.update(verified_candidate=row["selected"], reason="joint_check_rejected")
                row.update(selected="identity", joint_rejected=True)
    for i, row in rows.items():
        pts = grid(views[i].full_hw, 9)
        displacement = apply(chosen[i], pts)-pts
        row.update(applied=chosen[i].tolist(), inverse=np.linalg.inv(chosen[i]).tolist(),
                   displacement_rc=displacement.reshape(9, 9, 2).tolist(),
                   applied_max_shift_px=float(np.linalg.norm(displacement, axis=-1).max()))
    return chosen, rows
