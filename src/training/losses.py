"""Masked losses for BFS-MPNN-GRU-64.

Only raw logits receive supervised gradients. The hard visited state threshold
and derived frontier are evaluation representations, not differentiable
targets. Positive class weights are computed from the authorized training
partition only.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional

from models.bfs_mpnn_gru import BFSRollout


@dataclass(frozen=True)
class LossBreakdown:
    total: Tensor
    visited: Tensor
    frontier: Tensor
    visited_positive_weight: float
    frontier_positive_weight: float


def masked_binary_cross_entropy(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    positive_weight: float | None = None,
) -> Tensor:
    if logits.shape != target.shape or logits.shape != mask.shape:
        raise ValueError("logits, target, and mask must have identical shapes")
    if not bool(mask.any()):
        return logits.sum() * 0.0
    weight = None
    if positive_weight is not None:
        weight = torch.where(target.bool(), torch.as_tensor(positive_weight, device=logits.device), torch.ones_like(logits))
    loss = functional.binary_cross_entropy_with_logits(
        logits, target.to(dtype=logits.dtype), weight=weight, reduction="none"
    )
    return (loss * mask.to(dtype=logits.dtype)).sum() / mask.sum()


def compute_positive_weights(
    visited_target: Tensor,
    frontier_target: Tensor,
    node_mask: Tensor,
    time_mask: Tensor,
    *,
    maximum: float = 100.0,
) -> tuple[float, float]:
    valid = node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    visited_positive = int((visited_target.bool() & valid).sum().item())
    visited_negative = int((~visited_target.bool() & valid).sum().item())
    frontier_positive = int((frontier_target.bool() & valid).sum().item())
    frontier_negative = int((~frontier_target.bool() & valid).sum().item())
    visited_weight = visited_negative / visited_positive if visited_positive else 1.0
    frontier_weight = frontier_negative / frontier_positive if frontier_positive else 1.0
    return min(max(visited_weight, 1.0), maximum), min(max(frontier_weight, 1.0), maximum)


def bfs_loss(
    output: BFSRollout,
    visited_target: Tensor,
    frontier_target: Tensor,
    node_mask: Tensor,
    time_mask: Tensor,
    *,
    visited_positive_weight: float,
    frontier_positive_weight: float,
    frontier_loss_weight: float = 1.0,
) -> LossBreakdown:
    """Supervise raw visited logits and the auxiliary frontier head.

    visited_target and frontier_target include the initial state; output has one
    prediction per transition, so targets at steps 1..T are used.
    """
    if visited_target.dim() != 3 or frontier_target.shape != visited_target.shape:
        raise ValueError("targets must have shape [B, T+1, N]")
    steps = output.raw_logits.size(1)
    if visited_target.size(1) != steps + 1:
        raise ValueError("target sequence must contain one more state than the rollout")
    if node_mask.shape != visited_target.shape[:1] + visited_target.shape[2:]:
        raise ValueError("node_mask has the wrong shape")
    if time_mask.shape != visited_target.shape[:2]:
        raise ValueError("time_mask has the wrong shape")
    target_visited = visited_target[:, 1:, :].to(dtype=output.raw_logits.dtype)
    target_frontier = frontier_target[:, 1:, :].to(dtype=output.raw_logits.dtype)
    valid = node_mask.unsqueeze(1) & time_mask[:, 1:].unsqueeze(-1)
    visited_loss = masked_binary_cross_entropy(
        output.raw_logits, target_visited, valid, positive_weight=visited_positive_weight
    )
    frontier_loss = masked_binary_cross_entropy(
        output.aux_frontier_logits,
        target_frontier,
        valid,
        positive_weight=frontier_positive_weight,
    )
    total = visited_loss + frontier_loss_weight * frontier_loss
    return LossBreakdown(
        total=total,
        visited=visited_loss,
        frontier=frontier_loss,
        visited_positive_weight=visited_positive_weight,
        frontier_positive_weight=frontier_positive_weight,
    )


__all__ = [
    "LossBreakdown",
    "bfs_loss",
    "compute_positive_weights",
    "masked_binary_cross_entropy",
]
