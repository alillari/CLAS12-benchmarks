"""Event-local GravNet with the potential and beta terms of Kieseler (2020)."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .distance_graphs import DistanceGraphClassifier, DistanceGraphConfig


class GravNetOC(nn.Module):
    def __init__(self, graph, dimensions=3, auxiliary=False):
        super().__init__()
        if dimensions < 2:
            raise ValueError("Condensation space needs at least two dimensions")
        self.dimensions = dimensions
        self.auxiliary = auxiliary
        self.network = DistanceGraphClassifier(4, DistanceGraphConfig(architecture="gravnet", **graph))
        width = self.network.config.width
        # Preserve the tagger's skip connections, canonical ordering and inverse permutation.
        self.network.head[-1] = nn.Linear(width, dimensions + 1 + int(auxiliary))

    def forward(self, features, mask):
        if features.shape[1] == 0:
            readout = self.network.head[-1]
            return readout(features.new_empty((*mask.shape, readout.in_features)))
        return self.network(features, mask)


def event_loss(output, labels, dimensions, q_min=0.5):
    """Eqs. 1, 4–7, one complete event. No property regression or truth multiplicity input."""
    if (
        output.ndim != 2
        or output.shape[1] not in (dimensions + 1, dimensions + 2)
        or labels.shape != (len(output),)
    ):
        raise ValueError("OC coordinates, scores and event labels must align")
    if not math.isfinite(q_min) or q_min <= 0:
        raise ValueError("q_min must be finite and positive")
    # Keep float64 for equation/gradient tests and at least float32 in training.
    if output.dtype in (torch.float16, torch.bfloat16):
        output = output.float()
    x, logits = output[:, :dimensions], output[:, dimensions]
    beta = logits.sigmoid()
    # atanh(sigmoid(l)) = 0.5 * log(1 + 2 * exp(l)), including the sigmoid saturation regime.
    q = (0.5 * F.softplus(logits + math.log(2))).square() + q_min
    zero = output.sum() * 0
    background = labels < 0
    background_beta = beta.masked_fill(~background, 0).sum() / background.sum().clamp_min(1)
    ids = labels[~background].unique()
    attraction = repulsion = seed = zero
    if ids.numel():
        own = ids[:, None] == labels[None, :]
        alpha = logits.detach().expand_as(own).masked_fill(~own, -torch.inf).argmax(dim=1)
        diff = x[alpha, None] - x[None]
        weight = q[alpha, None] * q[None]
        attraction = (weight * diff.square().sum(-1)).masked_fill(~own, 0).sum() / len(labels)
        hinge = (1 - torch.linalg.vector_norm(diff, dim=-1)).clamp_min(0)
        repulsion = (weight * hinge).masked_fill(own, 0).sum() / len(labels)
        seed = (1 - beta[alpha]).mean()
    auxiliary = zero
    if output.shape[-1] == dimensions + 2 and labels.numel():
        auxiliary = F.binary_cross_entropy_with_logits(output[:, -1], (~background).to(output.dtype))
    return torch.stack((attraction, repulsion, seed, background_beta, auxiliary))


def batch_loss(output, mask, labels, dimensions, q_min):
    return torch.stack(
        [event_loss(o[m], y[m], dimensions, q_min) for o, m, y in zip(output, mask, labels, strict=True)]
    ).mean(dim=0)


@dataclass(frozen=True)
class Cuts:
    beta: float = 0.2
    radius: float = 0.65
    signal: float = 0.0
    min_size: int = 4

    def __post_init__(self):
        if not (
            0 <= self.beta <= 1
            and 0 <= self.signal <= 1
            and math.isfinite(self.radius)
            and self.radius > 0
            and type(self.min_size) is int
            and self.min_size > 0
        ):
            raise ValueError("Invalid OC reconstruction cuts")


def reconstruct(x, beta, cuts, signal=None):
    """Greedy exclusive balls around descending-beta seeds. Ties follow original cluster row."""
    if x.ndim != 2 or beta.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(beta).all():
        raise ValueError("Need finite aligned event-local coordinates and scores")
    if cuts.signal > 0 and signal is None:
        raise ValueError("A signal cut requires the auxiliary head")
    available = np.ones(len(x), dtype=bool)
    if signal is not None:
        if signal.shape != beta.shape or not np.isfinite(signal).all():
            raise ValueError("Invalid auxiliary scores")
        available &= signal >= cuts.signal
    assignment = np.full(len(x), -1, dtype=np.int32)
    seeds = []
    for index in np.argsort(-beta, kind="stable"):
        if beta[index] < cuts.beta:
            break
        if available[index]:
            members = available & (np.square(x - x[index]).sum(axis=1) <= cuts.radius**2)
            if members.sum() >= cuts.min_size:
                assignment[members] = len(seeds)
                available[members] = False
                seeds.append(int(index))
    return assignment, seeds
