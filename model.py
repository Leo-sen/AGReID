import math

import torch
from torch import nn
import torch.nn.functional as F


class CommonEvidenceModel(nn.Module):
    def __init__(self, visual, num_classes, num_slots, slot_dim, evidence_enabled=True):
        super().__init__()
        self.visual = visual
        self.identity_norm = nn.LayerNorm(visual.width)
        self.neck = nn.BatchNorm1d(visual.width)
        self.neck.bias.requires_grad_(False)
        nn.init.ones_(self.neck.weight)
        nn.init.zeros_(self.neck.bias)
        self.classifier = nn.Linear(visual.width, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

        self.evidence_enabled = evidence_enabled
        if evidence_enabled:
            self.queries = nn.Parameter(torch.empty(num_slots, slot_dim))
            nn.init.trunc_normal_(self.queries, std=0.02)
            self.keys = nn.Linear(visual.width, slot_dim, bias=False)
            self.values = nn.Linear(visual.width, slot_dim, bias=False)
            self.slot_norm = nn.LayerNorm(slot_dim)
            self.descriptor = nn.Linear(slot_dim, slot_dim)
            self.support = nn.Sequential(nn.LayerNorm(slot_dim), nn.Linear(slot_dim, 1))

    def forward(self, images, reference=False, support_only=False, global_only=False):
        tokens = self.visual(images)
        if global_only or not self.evidence_enabled:
            features = self.identity_norm(tokens[:, 0])
            return {"features": features, "logits": self.classifier(self.neck(features))}
        patches = tokens[:, 1:]
        attention = (self.queries @ self.keys(patches).transpose(1, 2)
                     / math.sqrt(self.queries.shape[-1])).softmax(dim=-1)
        if reference:
            return attention
        pooled = attention @ self.values(patches)
        support_logits = self.support(pooled).squeeze(-1).float()
        if support_only:
            return support_logits
        support = support_logits.sigmoid()
        features = self.identity_norm(tokens[:, 0])
        return {
            "features": features,
            "logits": self.classifier(self.neck(features)),
            "attention": attention,
            "support": support,
            "support_logits": support_logits,
            "slots": F.normalize(self.descriptor(self.slot_norm(pooled)).float(), dim=-1),
        }


def fused_similarity(query, gallery, max_local_weight, beta, epsilon, *, return_details=False):
    global_score = F.normalize(query["features"]) @ F.normalize(gallery["features"]).T
    if "slots" not in query:
        return global_score
    similarities = torch.einsum("qkd,gkd->qgk", query["slots"], gallery["slots"])
    weights = query["support"][:, None, :] * gallery["support"][None, :, :]
    coverage = weights.mean(dim=-1)
    local_score = (weights * similarities).sum(dim=-1) / (epsilon + weights.sum(dim=-1))
    alpha = max_local_weight * coverage / (coverage + beta)
    score = (1 - alpha) * global_score + alpha * local_score
    if return_details:
        return score, alpha
    return score
