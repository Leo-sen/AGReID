import torch
import torch.nn.functional as F


from model import fused_similarity
from triplet_loss import TripletLoss


def local_triplet(slots, support, ids, views, margin, epsilon, chunk, *, cross_view_only=False):
    def weighted_loss(gap, coverage):
        penalty = F.softplus(-gap) if margin is None else (margin - gap).relu()
        return coverage * penalty

    # Shape [anchor, candidate, slot]. Mine jointly without storing a cubic
    # autograd graph, then recompute only the winning scores with gradients.
    similarities = torch.einsum("akd,bkd->abk", slots, slots)
    support = support.detach()
    weights = support[:, None] * support[None, :]
    same = ids[:, None] == ids[None, :]
    positive = same & ~torch.eye(len(ids), device=ids.device, dtype=torch.bool)
    negative = ~same
    if cross_view_only:
        cross_view = views[:, None] != views[None, :]
        positive &= cross_view
        negative &= cross_view
    valid = positive.any(1) & negative.any(1)
    selected = []
    with torch.no_grad():
        for start in range(0, len(ids), chunk):
            stop = start + chunk
            w = weights[start:stop]
            scores = similarities[start:stop]
            q = torch.minimum(w[:, :, None], w[:, None, :])
            gap = (q * (scores[:, :, None] - scores[:, None, :])).sum(-1)
            gap = gap / (epsilon + q.sum(-1))
            violation = weighted_loss(gap, q.mean(-1))
            candidates = positive[start:stop, :, None] & negative[start:stop, None, :]
            selected.append(violation.masked_fill(~candidates, -torch.inf).flatten(1).argmax(1))
    indices = torch.cat(selected)
    anchor = torch.arange(len(ids), device=ids.device)
    pos, neg = indices // len(ids), indices % len(ids)
    q = torch.minimum(weights[anchor, pos], weights[anchor, neg])
    gap = (q * (similarities[anchor, pos] - similarities[anchor, neg])).sum(-1)
    gap = gap / (epsilon + q.sum(-1))
    loss = weighted_loss(gap, q.mean(-1))
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def fused_triplet(out, ids, views, margin, evidence):
    # The same pairwise score as retrieval, with support trained by calibration.
    inputs = {key: out[key].float() for key in ("features", "slots")}
    inputs["support"] = out["support"].detach().float()
    with torch.autocast(device_type=ids.device.type, enabled=False):
        distance = 1 - fused_similarity(
            inputs, inputs, evidence.MAX_LOCAL_WEIGHT, evidence.COVERAGE_BETA, evidence.EPSILON)
    cross_view = views[:, None] != views[None, :]
    same = ids[:, None] == ids[None, :]
    positive, negative = cross_view & same, cross_view & ~same
    valid = positive.any(1) & negative.any(1)
    hardest_positive = distance.masked_fill(~positive, -torch.inf).max(dim=1).values
    hardest_negative = distance.masked_fill(~negative, torch.inf).min(dim=1).values
    gap = hardest_positive - hardest_negative
    penalty = F.softplus(gap) if margin is None else (gap + margin).relu()
    return penalty.sum() / valid.sum().clamp_min(1)


def calibration_loss(logits, erased_patches, clean_attention):
    erased = erased_patches.any(dim=1)
    target = (clean_attention.detach().float() * (1 - erased_patches[:, None])).sum(-1)
    errors = F.binary_cross_entropy_with_logits(
        logits, target.clamp(0, 1), reduction="none").mean(1)
    return (errors * erased).sum() / erased.sum().clamp_min(1)


def compute_losses(cfg, out, ids, views, erased_patches, reference, *, separate_calibration=False):
    c = cfg.EVIDENCE
    losses = {"id": F.cross_entropy(out["logits"], ids)}
    margin = None if cfg.MODEL.NO_MARGIN else cfg.SOLVER.MARGIN
    evidence_active = c.ENABLED and "attention" in out
    use_fused = evidence_active and reference is not None and c.USE_FUSED_TRIPLET
    if use_fused:
        losses["fused_triplet"] = fused_triplet(out, ids, views, margin, c)
    else:
        losses["global_triplet"] = TripletLoss(margin)(out["features"], ids)[0]
    if not evidence_active:
        return losses
    attention = F.normalize(out["attention"].float(), dim=-1)
    overlap = attention @ attention.transpose(1, 2)
    rows, cols = torch.triu_indices(c.NUM_SLOTS, c.NUM_SLOTS, offset=1, device=ids.device)
    losses["diversity"] = c.DIVERSITY_WEIGHT * overlap[:, rows, cols].square().mean()
    if reference is None:
        return losses
    if not use_fused:
        losses["local_triplet"] = c.LOCAL_WEIGHT * local_triplet(
            out["slots"], out["support"], ids, views,
            None if c.LOCAL_NO_MARGIN else c.LOCAL_MARGIN, c.EPSILON, c.MINING_CHUNK,
            cross_view_only=c.LOCAL_CROSS_VIEW_ONLY)
    if not separate_calibration:
        losses["calibration"] = c.CALIBRATION_WEIGHT * calibration_loss(
            out["support_logits"], erased_patches, reference)
    return losses
