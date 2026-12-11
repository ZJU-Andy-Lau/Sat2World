"""Select a rendering checkpoint subject to fixed-reference ENU accuracy."""

import math


GEOMETRY_ERRORS = ("affine_error_px", "height_error_m", "xy_error_m", "point_error_m")


def validate_selection_options(options):
    required = {"mean_error_tolerance", "target_error_tolerance", "geometry_support_drop",
                "alpha_coverage_drop", "psnr_tolerance_db", "ssim_tolerance"}
    if (not isinstance(options, dict) or options.keys() != required
            or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0
                                         for v in options.values())
            or options["target_error_tolerance"] < options["mean_error_tolerance"]
            or any(options[k] > 1 for k in ("geometry_support_drop", "alpha_coverage_drop", "ssim_tolerance"))):
        raise ValueError("invalid stage-four checkpoint selection tolerances")


def select_render_checkpoint(reference, candidate, options):
    """Score the same reference-valid targets and reject missing validation support."""
    anchor = reference["targets"]
    observed = candidate["targets"]
    reasons = []
    required = (*GEOMETRY_ERRORS, "psnr", "ssim", "geometry_valid", "alpha_coverage", "image_support")

    def complete(row):
        return all(type(row.get(k)) in (int, float) and math.isfinite(row[k]) for k in required)

    if not any(row.get("render_valid") == 1 for row in anchor):
        raise ValueError("the stage-three reference has no valid rendering targets")
    if len(anchor) != len(observed):
        return {"accepted": False, "reasons": ["validation target count changed"]}
    pairs = []
    for index, (base, row) in enumerate(zip(anchor, observed, strict=True)):
        if base.get("render_valid") != 1:
            continue
        if not complete(base):
            raise ValueError(f"stage-three reference target {index} lacks geometry or rendering metrics")
        same_target = all(base.get(key) == row.get(key) for key in ("scene", "target_view", "source_views"))
        if (row.get("render_valid") != 1 or not complete(row) or not same_target
                or abs(row["image_support"] - base["image_support"]) > 1e-7):
            reasons.append(f"fixed validation support changed at target {index}")
            continue
        pairs.append((base, row))
        if "geometry_mask_sha256" in base and row.get("geometry_mask_sha256") != base["geometry_mask_sha256"]:
            reasons.append(f"dense ENU evaluation mask changed at target {index}")
        if row["geometry_valid"] < base["geometry_valid"] - options["geometry_support_drop"]:
            reasons.append(f"geometry coverage at target {index}")
        if row["alpha_coverage"] < base["alpha_coverage"] - options["alpha_coverage_drop"]:
            reasons.append(f"alpha coverage at target {index}")
        for key in GEOMETRY_ERRORS:
            if row[key] > base[key] * (1 + options["target_error_tolerance"]) + 1e-6:
                reasons.append(f"{key} at target {index}")
    if not pairs:
        return {"accepted": False, "reasons": reasons}
    means = {key: sum(row[key] for _, row in pairs) / len(pairs) for key in required}
    initial = {key: sum(base[key] for base, _ in pairs) / len(pairs) for key in required}
    for key in GEOMETRY_ERRORS:
        if means[key] > initial[key] * (1 + options["mean_error_tolerance"]) + 1e-6:
            reasons.append(f"mean {key}")
    if means["psnr"] < initial["psnr"] - options["psnr_tolerance_db"]:
        reasons.append("mean PSNR")
    if means["ssim"] < initial["ssim"] - options["ssim_tolerance"]:
        reasons.append("mean SSIM")
    return {"accepted": not reasons, "reasons": reasons, "metrics": means, "targets": len(pairs)}
