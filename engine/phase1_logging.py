"""Console formatting shared by the single-device and DDP ENU trainers."""


def _duration(seconds):
    minutes, sec = divmod(round(seconds), 60)
    hours, minute = divmod(minutes, 60)
    days, hour = divmod(hours, 24)
    clock = f"{hour:02d}:{minute:02d}:{sec:02d}"
    return f"{days}d{clock}" if days else clock


def format_batch_line(event, epochs, geometry_stage, *, first_batch=None, view_counts=None, update=None):
    def metric(value, unit=""):
        return "-" if value is None else f"{value:.3g}{unit}"

    errors, loss = event["errors"], event["loss"]
    last_batch, batches = event["batch"], event["batches_per_epoch"]
    width = max(2, len(str(batches)))
    batch = f"{last_batch:0{width}d}"
    if first_batch is not None and first_batch != last_batch:
        batch = f"{first_batch:0{width}d}-{batch}"
    if view_counts is None:
        view_counts = [len(event["views"])]
    low, high = min(view_counts), max(view_counts)
    views = f"{low}-{high}" if low != high else str(low)

    geometry = ""
    if geometry_stage:
        geometry = f"A={metric(errors.get('affine_error_px'), 'px')} "
        if "affine_identity_px" in errors:
            geometry += f"I={metric(errors['affine_identity_px'], 'px')} "
            if "affine_delta_px" in errors:
                geometry += f"D={metric(errors['affine_delta_px'], 'px')} "
        if "height_error_m" in errors or "affine_identity_px" not in errors:
            geometry += (f"H={metric(errors.get('height_error_m'), 'm')} "
                         f"XY={metric(errors.get('xy_error_m'), 'm')} 3D={metric(errors.get('3d_error_m'), 'm')} ")
            if "cross_reprojection_px" in errors:
                geometry += f"R={metric(errors['cross_reprojection_px'], 'px')} "

    rendering = ""
    if "gaussians" in event:
        stats = event["gaussians"]
        rendering = (f"RL={metric(stats.get('render_loss'))} P={metric(stats.get('psnr'), 'dB')} "
                     f"XP={metric(stats.get('cross_view_psnr'), 'dB')} "
                     f"GS={metric(stats.get('gaussians'))} AC={metric(stats.get('alpha_coverage'))} ")
    update_label = f" U{update}" if update is not None else ""
    timing = f"dt={event['seconds']:.2f}s " if update is not None else ""
    return (f"E{event['epoch']:04d}/{epochs} B{batch}/{batches} V{views}{update_label} "
            f"L={metric(loss.get('total'))} M={metric(errors.get('match_error_px'), 'px')} "
            f"{geometry}{rendering}{timing}T={_duration(event['elapsed_seconds'])} ETA={_duration(event['eta_seconds'])}"
            + (f" [{event['status']}]" if event["status"] != "ok" else ""))
