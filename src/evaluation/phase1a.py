"""Evaluation metrics for Phase 1A prediction representations.

Raw logits, raw thresholded visited predictions, monotonicity-corrected visited
predictions, derived frontiers, and auxiliary frontier predictions are kept
separate. No function silently substitutes a corrected prediction for a raw
neural transition prediction. Uncertainty is graph-level, not node- or
timestep-level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class ClassificationMetrics:
    balanced_accuracy: float
    true_positive_rate: float
    true_negative_rate: float
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int
    valid: bool


@dataclass(frozen=True)
class FrontierMetrics:
    precision: float
    recall: float
    f1: float
    true_positive: int
    false_positive: int
    false_negative: int
    valid: bool


@dataclass(frozen=True)
class ReachErrorMetrics:
    premature: int
    delayed: int
    missed: int
    exact: int
    reachable_nodes: int


@dataclass(frozen=True)
class ConvergenceMetrics:
    exact: int
    total: int
    agreement: float


def _masked_elements(
    prediction: Tensor, target: Tensor, node_mask: Tensor, time_mask: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    if prediction.dim() != 3:
        raise ValueError("predictions must have shape [B, T, N]")
    if node_mask.shape != prediction.shape[:1] + prediction.shape[2:]:
        raise ValueError("node_mask must have shape [B, N]")
    mask = node_mask.unsqueeze(1).expand_as(prediction)
    if time_mask is not None:
        if time_mask.shape != prediction.shape[:2]:
            raise ValueError("time_mask must have shape [B, T]")
        mask = mask & time_mask.unsqueeze(-1)
    return prediction[mask], target[mask], mask


def balanced_visited_accuracy(
    prediction: Tensor, target: Tensor, node_mask: Tensor, time_mask: Tensor | None = None
) -> ClassificationMetrics:
    pred, truth, _ = _masked_elements(prediction.bool(), target.bool(), node_mask, time_mask)
    if pred.numel() == 0:
        return ClassificationMetrics(float("nan"), float("nan"), float("nan"), 0, 0, 0, 0, False)
    tp = int((pred & truth).sum().item())
    tn = int((~pred & ~truth).sum().item())
    fp = int((pred & ~truth).sum().item())
    fn = int((~pred & truth).sum().item())
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    valid = bool(tp + fn) and bool(tn + fp)
    balanced = (tpr + tnr) / 2.0 if valid else float("nan")
    return ClassificationMetrics(balanced, tpr, tnr, tp, tn, fp, fn, valid)


def frontier_metrics(
    prediction: Tensor, target: Tensor, node_mask: Tensor, time_mask: Tensor | None = None
) -> FrontierMetrics:
    pred, truth, _ = _masked_elements(prediction.bool(), target.bool(), node_mask, time_mask)
    tp = int((pred & truth).sum().item())
    fp = int((pred & ~truth).sum().item())
    fn = int((~pred & truth).sum().item())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else float("nan")
    valid = bool(tp + fp) and bool(tp + fn)
    return FrontierMetrics(precision, recall, f1, tp, fp, fn, valid)


def first_reach_from_rollout(
    initial_visited: Tensor,
    corrected_steps: Tensor,
    num_nodes: Tensor | None = None,
) -> Tensor:
    """First step at which each node is visited; source is 0; never is -1.

    When ``num_nodes`` is supplied, each graph is observed only through its
    own budget ``T_max(g) = n_g``. Predictions in padded rounds after that
    budget cannot create a first reach.
    """
    if initial_visited.dim() != 2 or corrected_steps.dim() != 3:
        raise ValueError("expected [B, N] initial and [B, T, N] corrected states")
    batch, steps, nodes = corrected_steps.shape
    if initial_visited.shape != (batch, nodes):
        raise ValueError("initial_visited has the wrong shape")
    if num_nodes is not None and num_nodes.shape != (batch,):
        raise ValueError("num_nodes must have shape [B]")
    first = torch.full((batch, nodes), -1, dtype=torch.long, device=corrected_steps.device)
    first[initial_visited] = 0
    for step in range(steps):
        eligible = torch.ones(
            (batch, 1), dtype=torch.bool, device=corrected_steps.device
        )
        if num_nodes is not None:
            eligible = (step < num_nodes).unsqueeze(1)
        newly = corrected_steps[:, step, :] & (first < 0) & eligible
        first[newly] = step + 1
    return first


def graph_exact_first_reach(
    predicted_first_reach: Tensor, target_first_reach: Tensor, node_mask: Tensor
) -> Tensor:
    if predicted_first_reach.shape != target_first_reach.shape:
        raise ValueError("first-reach tensors have different shapes")
    if predicted_first_reach.shape != node_mask.shape:
        raise ValueError("node_mask has the wrong shape")
    equal = predicted_first_reach == target_first_reach
    return (equal | ~node_mask).all(dim=1)


def unreachable_false_positive_rate(
    corrected_steps: Tensor, reachable: Tensor, node_mask: Tensor
) -> float:
    if corrected_steps.dim() != 3 or reachable.shape != node_mask.shape:
        raise ValueError("invalid unreachable-node shapes")
    ever = corrected_steps.any(dim=1)
    unreachable = node_mask & ~reachable
    total = int(unreachable.sum().item())
    if total == 0:
        return float("nan")
    return int((ever & unreachable).sum().item()) / total


def reach_error_metrics(
    predicted_first_reach: Tensor, target_first_reach: Tensor, reachable: Tensor, node_mask: Tensor
) -> ReachErrorMetrics:
    valid = node_mask & reachable
    pred = predicted_first_reach[valid]
    target = target_first_reach[valid]
    exact = int((pred == target).sum().item())
    premature = int(((pred >= 0) & (pred < target)).sum().item())
    delayed = int(((pred > target) & (pred >= 0)).sum().item())
    missed = int((pred < 0).sum().item())
    return ReachErrorMetrics(premature, delayed, missed, exact, int(valid.sum().item()))


def first_error_step(
    corrected_steps: Tensor, target_steps: Tensor, node_mask: Tensor, time_mask: Tensor
) -> Tensor:
    """First step with any corrected node error; -1 when no error is present."""
    if corrected_steps.shape != target_steps.shape:
        raise ValueError("rollout and target shapes differ")
    mismatch = (corrected_steps != target_steps) & node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    has_error = mismatch.any(dim=2)
    steps = torch.arange(corrected_steps.size(1), device=corrected_steps.device).unsqueeze(0)
    sentinel = corrected_steps.size(1) + 1
    first = torch.where(has_error, steps + 1, torch.full_like(steps, sentinel))
    result = first.min(dim=1).values
    return torch.where(result == sentinel, torch.full_like(result, -1), result)


def monotonicity_intervention_metrics(
    interventions: Tensor, node_mask: Tensor, time_mask: Tensor
) -> dict[str, float]:
    valid = node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    count = int((interventions & valid).sum().item())
    eligible = int(valid.sum().item())
    return {
        "count": float(count),
        "rate": float(count / eligible) if eligible else float("nan"),
        "eligible_node_rounds": float(eligible),
    }


def predicted_convergence_agreement(
    derived_frontier: Tensor, target_convergence_step: Tensor, time_mask: Tensor
) -> ConvergenceMetrics:
    """Compare first empty derived frontier with oracle terminal no-change step."""
    if derived_frontier.dim() != 3:
        raise ValueError("derived_frontier must be [B, T, N]")
    active = derived_frontier.any(dim=2)
    predicted = torch.full(
        (derived_frontier.size(0),),
        derived_frontier.size(1) + 1,
        dtype=torch.long,
        device=derived_frontier.device,
    )
    for step in range(derived_frontier.size(1)):
        first_empty = (predicted == derived_frontier.size(1) + 1) & ~active[:, step] & time_mask[:, step]
        predicted[first_empty] = step + 1
    exact = int((predicted == target_convergence_step).sum().item())
    total = int(derived_frontier.size(0))
    return ConvergenceMetrics(exact, total, exact / total if total else float("nan"))


def permutation_equivariance_metrics(
    original_logits: Tensor,
    permuted_logits: Tensor,
    original_corrected: Tensor,
    permuted_corrected: Tensor,
    inverse_permutation: Tensor,
    node_mask: Tensor,
    *,
    tolerance: float = 1e-5,
    original_frontier: Tensor | None = None,
    permuted_frontier: Tensor | None = None,
) -> dict[str, float | int]:
    """Compare a permuted run after unpermuting node order.

    Derived frontiers can be compared when supplied. They are deterministic
    functions of corrected visited states, so this is an independent check of
    the derived representation rather than of an extra learned head.
    """
    if (original_frontier is None) != (permuted_frontier is None):
        raise ValueError("supply both original and permuted frontiers, or neither")
    unpermuted_logits = permuted_logits[:, :, inverse_permutation]
    unpermuted_states = permuted_corrected[:, :, inverse_permutation]
    valid = node_mask.unsqueeze(1).expand_as(original_logits)
    error = (original_logits - unpermuted_logits).abs()
    max_error = float(error[valid].max().item()) if valid.any() else 0.0
    mismatch = int(((original_corrected != unpermuted_states) & valid).sum().item())
    if original_frontier is not None and permuted_frontier is not None:
        if original_frontier.shape != original_logits.shape:
            raise ValueError("original_frontier must match the logit shape")
        if permuted_frontier.shape != permuted_logits.shape:
            raise ValueError("permuted_frontier must match the logit shape")
        unpermuted_frontier = permuted_frontier[:, :, inverse_permutation]
        mismatch += int(((original_frontier != unpermuted_frontier) & valid).sum().item())
    return {
        "max_abs_logit_error": max_error,
        "hard_state_mismatches": mismatch,
        "passed": int(max_error <= tolerance and mismatch == 0),
    }


def graph_mean(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    return float(array.mean()) if array.size else float("nan")


def graph_bootstrap_ci(
    values: np.ndarray, *, seed: int, resamples: int = 1000, alpha: float = 0.05
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sample = rng.integers(0, array.size, size=array.size)
        means[index] = float(array[sample].mean())
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


__all__ = [
    "ClassificationMetrics",
    "ConvergenceMetrics",
    "FrontierMetrics",
    "ReachErrorMetrics",
    "balanced_visited_accuracy",
    "first_error_step",
    "first_reach_from_rollout",
    "frontier_metrics",
    "graph_bootstrap_ci",
    "graph_exact_first_reach",
    "graph_mean",
    "monotonicity_intervention_metrics",
    "permutation_equivariance_metrics",
    "predicted_convergence_agreement",
    "reach_error_metrics",
    "unreachable_false_positive_rate",
]
