"""Matching-only training objective and fixed-query validation statistics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from geometry.phase1_geometry import SIZE
from loss.phase1_labels import UNKNOWN, UNMATCHED, VISIBLE
from model.phase1_matcher import spatial_topk


@dataclass
class MatchStatistics:
    counts: Counter = field(default_factory=Counter)
    predicted_errors: list[torch.Tensor] = field(default_factory=list)
    accepted_errors: list[torch.Tensor] = field(default_factory=list)
    sample_accuracy: list[float] = field(default_factory=list)
    confidence_trials: list[torch.Tensor] = field(default_factory=list)
    training_error_sum: float = 0.
    training_error_count: int = 0

    def match_error_px(self):
        """Mean distance for visible, valid predictions before the confidence threshold."""
        if self.training_error_count:
            return self.training_error_sum / self.training_error_count
        if self.predicted_errors:
            return float(torch.cat(self.predicted_errors).mean())
        return None

    def candidate_window_recall(self):
        """Fraction of visible queries reached by predicted fine-search windows."""
        if self.counts["training_visible"]:
            return self.counts["training_window_reachable"] / self.counts["training_visible"]
        if self.counts["visible"]:
            return self.counts["window_reachable"] / self.counts["visible"]
        return None

    def merge(self, other):
        self.counts.update(other.counts)
        self.predicted_errors.extend(other.predicted_errors)
        self.accepted_errors.extend(other.accepted_errors)
        self.sample_accuracy.extend(other.sample_accuracy)
        self.confidence_trials.extend(other.confidence_trials)
        self.training_error_sum += other.training_error_sum
        self.training_error_count += other.training_error_count

    def report(self):
        c = self.counts
        ratios = {
            "coarse_recall_at_1": ("coarse_hit1", "visible"),
            "coarse_candidate_recall": ("coarse_hitk", "visible"),
            "oracle_candidate_2px": ("oracle_2px", "visible"),
            "pre_refine_2px": ("coarse_2px", "selected_visible"),
            "post_refine_2px": ("fine_2px", "selected_visible"),
            "accuracy_1px": ("correct_1px", "visible"),
            "accuracy_2px": ("correct_2px", "visible"),
            "accuracy_2px_before_rejection": ("fine_2px", "visible"),
            "visible_coverage": ("accepted_visible", "visible"),
            "known_coverage": ("accepted_known", "known"),
            "accepted_precision_2px": ("correct_2px", "accepted_known"),
            "negative_rejection": ("rejected_negative", "negative"),
        }
        values = {key: c[n] / c[d] if c[d] else None for key, (n, d) in ratios.items()}
        for key, errors in (("predicted", self.predicted_errors), ("accepted", self.accepted_errors)):
            quantiles = torch.cat(errors).quantile(torch.tensor([0.5, 0.95])).tolist() if errors else [None, None]
            values[f"{key}_error_px_p50"], values[f"{key}_error_px_p95"] = quantiles
        values["match_error_px"] = self.match_error_px()
        values["candidate_window_recall"] = self.candidate_window_recall()
        values["sample_mean_accuracy_2px"] = (sum(self.sample_accuracy) / len(self.sample_accuracy)
                                              if self.sample_accuracy else None)
        if self.confidence_trials:
            trials = torch.cat(self.confidence_trials)
            confidence, valid, visible, correct = trials.unbind(-1)
            values["confidence_sweep"] = []
            for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
                accepted = valid.bool() & (confidence >= threshold)
                n_accepted = int(accepted.sum())
                values["confidence_sweep"].append({
                    "threshold": threshold, "accepted": n_accepted,
                    "visible_coverage": float(visible[accepted].sum()) / c["visible"] if c["visible"] else None,
                    "precision_2px": float(correct[accepted].sum()) / n_accepted if n_accepted else None,
                })
        return {**values, "counts": dict(c)}


def _selected_queries(mask, budget, generator):
    ids = mask.nonzero(as_tuple=False).flatten()
    if generator is not None and budget < len(ids):
        ids = ids[torch.randperm(len(ids), generator=generator)[:budget].to(ids.device)]
    return ids


def choose_match(logits, candidates, valid, coords, confidences):
    candidate_scores = F.logsigmoid(confidences) + 0.25 * logits[:, :-1].gather(1, candidates)
    candidate_scores = candidate_scores.masked_fill(~valid, -1e4)
    chosen = candidate_scores.argmax(dim=-1)
    rows = torch.arange(len(logits), device=logits.device)
    selected = coords[rows, chosen]
    selected_valid = valid[rows, chosen]
    confidence = (1.0 - logits.softmax(-1)[:, -1]) * confidences[rows, chosen].sigmoid()
    return selected, selected_valid, candidates[rows, chosen], confidence


def _evaluate_chunk(model, query, labels, logits, candidates, coarse_valid, valid, coords, confidences, threshold, stats):
    visible = labels["status"][query] == VISIBLE
    negative = labels["status"][query] == UNMATCHED
    known = visible | negative
    gt_index = labels["target_patch"][query]
    gt_xy = labels["target_px"][query]
    selected, selected_valid, selected_idx, confidence = choose_match(logits, candidates, valid, coords, confidences)
    coarse_xy = model.centers[selected_idx]
    in_image = ((selected >= 0) & (selected <= SIZE - 1)).all(-1)
    accepted = selected_valid & in_image & (confidence >= threshold)
    errors = (selected - gt_xy).norm(dim=-1)
    fine_correct = visible & selected_valid & (errors <= 2.0)
    within_window = (model.centers[candidates] - gt_xy[:, None, :]).abs().amax(-1) <= 16
    candidate_correct = (coords - gt_xy[:, None, :]).norm(dim=-1) <= 2.0
    counts = {
        "evaluated_queries": len(query), "visible": visible.sum(), "negative": negative.sum(),
        "unknown": (~known).sum(), "known": known.sum(),
        "coarse_hit1": ((logits[:, :-1].argmax(-1) == gt_index) & visible).sum(),
        "coarse_hitk": (((candidates == gt_index[:, None]) & coarse_valid).any(-1) & visible).sum(),
        "window_reachable": (visible & (within_window & valid).any(-1)).sum(),
        "oracle_2px": (visible & (candidate_correct & valid).any(-1)).sum(),
        "selected_visible": (visible & selected_valid).sum(),
        "coarse_2px": (visible & selected_valid & ((coarse_xy - gt_xy).norm(dim=-1) <= 2.0)).sum(),
        "fine_2px": fine_correct.sum(),
        "correct_1px": (visible & accepted & (errors <= 1.0)).sum(),
        "correct_2px": (fine_correct & accepted).sum(),
        "accepted_visible": (accepted & visible).sum(), "accepted_known": (accepted & known).sum(),
        "rejected_negative": ((~accepted) & negative).sum(),
    }
    stats.counts.update({key: int(value) for key, value in counts.items()})
    for label_mask, records in ((visible & selected_valid, stats.predicted_errors),
                                (visible & accepted, stats.accepted_errors)):
        values = errors[label_mask & errors.isfinite()].detach().cpu()
        if values.numel():
            records.append(values)
    if bool(known.any()):
        trial = torch.stack((confidence, (selected_valid & in_image).float(), visible.float(), fine_correct.float()), -1)
        stats.confidence_trials.append(trial[known].detach().cpu())
    return selected, confidence, accepted, errors


def local_heatmap_loss(logits, locations, valid, target, sigma):
    """A supported pixel-centered heatmap gives the local correlation a direct target."""
    distance_squared = (locations.float() - target[..., None, :]).square().sum(-1)
    targets = torch.exp(-distance_squared / (2.0 * sigma**2)) * valid
    targets = targets / targets.sum(-1, keepdim=True).clamp_min(1e-9)
    return -(targets * logits.float().log_softmax(dim=-1)).sum(-1)


def matching_objective(model, inputs, labels, config, *, generator=None, collect_examples=False, encoded=None):
    """Use teacher windows only inside the training objective."""
    training = generator is not None
    descriptors, maps = model(inputs) if encoded is None else encoded
    descriptors, maps = descriptors[0], maps[0]
    stats = MatchStatistics()
    examples = []
    graph_zero = descriptors.sum() * 0.0
    totals = {name: graph_zero for name in ("coarse", "fine", "heatmap", "confidence")}
    supports = Counter()
    training_totals = descriptors.new_zeros(4, dtype=torch.float32)
    chunk_size = int(config["query_chunk"])
    k = int(config["top_k"])
    preview_direction = 0
    if training and collect_examples:
        preview_direction = max(range(len(labels)), key=lambda i: int((labels[i]["status"] == VISIBLE).sum()))
    for direction, (src, tgt) in enumerate(inputs["edges"]):
        labels_dir = labels[direction]
        src_desc, tgt_desc = descriptors[src], descriptors[tgt]
        source_mask, target_mask = inputs["patch_masks"][0, [src, tgt]]
        queries = _selected_queries(source_mask, int(config["train_queries"]), generator)
        for query in queries.split(chunk_size):
            if query.numel() == 0:
                continue
            rays = inputs["projected_rays"][0, direction, query] if model.geometry_enabled and "projected_rays" in inputs else None
            logits = model.coarse(src_desc[query], tgt_desc, target_mask, rays)
            candidates, candidate_masks = spatial_topk(logits[:, :-1], model.centers, k)
            coords, confidence, local_valid, heatmap = model.refine(
                src_desc[query], maps[src], maps[tgt], query, candidates, candidate_masks, inputs["image_masks"][0, tgt],
            )
            if not training:
                selected, selection_conf, accepted, errors = _evaluate_chunk(
                    model, query, labels_dir, logits, candidates, candidate_masks, local_valid, coords, confidence,
                    config["confidence_threshold"], stats,
                )
            if training:
                with torch.no_grad():
                    selected, usable, _, selection_conf = choose_match(logits, candidates, local_valid, coords, confidence)
                    errors = (selected-labels_dir["target_px"][query]).norm(dim=-1)
                    visible = labels_dir["status"][query] == VISIBLE
                    measured = visible & usable & errors.isfinite()
                    training_totals[:2] += torch.stack((errors.masked_fill(~measured, 0.).sum(), measured.sum()))
                    in_image = ((selected >= 0) & (selected <= SIZE-1)).all(-1)
                    accepted = usable & in_image & (selection_conf >= config["confidence_threshold"])
            if collect_examples and direction == preview_direction:
                with torch.no_grad():
                    visible = labels_dir["status"][query] == VISIBLE
                    for i in visible.nonzero(as_tuple=False).flatten().tolist():
                        examples.append({
                            "source_patch_index": int(query[i]),
                            "source_view_index": src,
                            "target_view_index": tgt,
                            "source_rc": model.centers[query[i]].tolist(),
                            "target_prediction_rc": selected[i].tolist(),
                            "target_gt_rc": labels_dir["target_px"][query[i]].tolist(),
                            "confidence": float(selection_conf[i]),
                            "accepted": bool(accepted[i]),
                            "error_px": float(errors[i]),
                        })
            status = labels_dir["status"][query]
            visible = status == VISIBLE
            known = status != UNKNOWN
            gt = labels_dir["target_patch"][query]
            target = torch.where(visible, gt, logits.shape[-1] - 1)
            coarse = F.cross_entropy(logits, target, reduction="none")
            totals["coarse"] = totals["coarse"] + (coarse * known).sum()
            supports["coarse"] += int(known.sum())

            gt_xy = labels_dir["target_px"][query]
            candidate_dist = (model.centers[candidates] - gt_xy[:, None, :]).abs().amax(-1)
            candidate_dist = candidate_dist.masked_fill(~local_valid, float("inf"))
            nearest_dist, nearest_idx = candidate_dist.min(-1)
            pos_rows = torch.arange(len(query), device=query.device)
            use_pred = visible & (nearest_dist <= 16)
            if training:
                training_totals[2:] += torch.stack((use_pred.sum(), visible.sum()))
            fine = F.smooth_l1_loss(coords[pos_rows, nearest_idx], gt_xy, beta=1.0, reduction="none").mean(-1)
            totals["fine"] = totals["fine"] + (fine * use_pred).sum()
            supports["fine"] += int(use_pred.sum())
            local_inputs = [value[pos_rows, nearest_idx] for value in heatmap]
            local_loss = local_heatmap_loss(*local_inputs, gt_xy, config["fine_heatmap_sigma_px"])
            totals["heatmap"] = totals["heatmap"] + (local_loss * use_pred).sum()
            needs_teacher = visible & ~use_pred
            if training and bool(needs_teacher.any()):
                teacher_query = query[needs_teacher]
                teacher_candidates = gt[needs_teacher, None]
                teacher, _, teacher_valid, teacher_heatmap = model.refine(
                    src_desc[teacher_query], maps[src], maps[tgt], teacher_query, teacher_candidates,
                    torch.ones_like(teacher_candidates, dtype=torch.bool), inputs["image_masks"][0, tgt],
                )
                fine = F.smooth_l1_loss(teacher[:, 0], gt_xy[needs_teacher], beta=1.0, reduction="none").mean(-1)
                totals["fine"] = totals["fine"] + (fine * teacher_valid[:, 0]).sum()
                teacher_local = local_heatmap_loss(
                    *(value[:, 0] for value in teacher_heatmap), gt_xy[needs_teacher], config["fine_heatmap_sigma_px"]
                )
                totals["heatmap"] = totals["heatmap"] + (teacher_local * teacher_valid[:, 0]).sum()
                supports["fine"] += int(teacher_valid.sum())
                supports["teacher"] += int(teacher_valid.sum())
            good = visible[:, None] & ((coords.detach() - gt_xy[:, None, :]).norm(dim=-1) <= 2)
            conf_mask = known[:, None] & local_valid
            conf = F.binary_cross_entropy_with_logits(confidence, good.float(), reduction="none")
            totals["confidence"] = totals["confidence"] + (conf * conf_mask).sum()
            supports["confidence"] += int(conf_mask.sum())
    supports["heatmap"] = supports["fine"]
    losses = {name: total / max(1, supports[name]) for name, total in totals.items()}
    loss = (losses["coarse"] + losses["fine"] + float(config["fine_heatmap_weight"]) * losses["heatmap"]
            + float(config["confidence_loss_weight"]) * losses["confidence"])
    if training:
        error_sum, count, reached, visible = training_totals.tolist()
        stats.training_error_sum, stats.training_error_count = error_sum, int(count)
        stats.counts.update(training_window_reachable=int(reached), training_visible=int(visible))
    if stats.counts["visible"]:
        stats.sample_accuracy.append(stats.counts["correct_2px"] / stats.counts["visible"])
    return loss, losses, supports, stats, examples
