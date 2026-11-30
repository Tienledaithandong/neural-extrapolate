from __future__ import annotations

import numpy as np
import torch

from evaluation.phase1a import (
    balanced_visited_accuracy,
    first_error_step,
    first_reach_from_rollout,
    frontier_metrics,
    graph_bootstrap_ci,
    graph_exact_first_reach,
    monotonicity_intervention_metrics,
    permutation_equivariance_metrics,
    predicted_convergence_agreement,
    reach_error_metrics,
    unreachable_false_positive_rate,
)


def test_first_reach_does_not_count_padded_rounds() -> None:
    initial = torch.tensor([[True, False]])
    corrected = torch.tensor([[[True, False], [True, False], [True, True]]])
    unbounded = first_reach_from_rollout(initial, corrected)
    bounded = first_reach_from_rollout(initial, corrected, torch.tensor([2]))
    assert unbounded.tolist() == [[0, 3]]
    assert bounded.tolist() == [[0, -1]]


def test_balanced_accuracy_separates_raw_and_corrected_inputs() -> None:
    target = torch.tensor([[[False, True, True]]])
    raw = torch.tensor([[[False, True, False]]])
    corrected = torch.tensor([[[False, True, True]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    raw_metrics = balanced_visited_accuracy(raw, target, mask)
    corrected_metrics = balanced_visited_accuracy(corrected, target, mask)
    assert raw_metrics.balanced_accuracy == 0.75
    assert corrected_metrics.balanced_accuracy == 1.0
    assert raw_metrics.true_positive == 1
    assert raw_metrics.false_negative == 1


def test_frontier_metrics_report_precision_recall_and_f1() -> None:
    target = torch.tensor([[[False, True, False]]])
    prediction = torch.tensor([[[False, True, True]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    metrics = frontier_metrics(prediction, target, mask)
    assert metrics.true_positive == 1
    assert metrics.false_positive == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 1.0
    assert abs(metrics.f1 - 2 / 3) < 1e-12


def test_first_reach_and_reach_errors() -> None:
    initial = torch.tensor([[True, False, False]])
    corrected = torch.tensor([[[True, True, False], [True, True, True]]])
    first = first_reach_from_rollout(initial, corrected)
    assert first.tolist() == [[0, 1, 2]]
    target = torch.tensor([[0, 1, 2]])
    exact = graph_exact_first_reach(first, target, torch.ones(1, 3, dtype=torch.bool))
    assert bool(exact[0])
    errors = reach_error_metrics(
        torch.tensor([[0, -1, 1]]),
        target,
        torch.ones(1, 3, dtype=torch.bool),
        torch.ones(1, 3, dtype=torch.bool),
    )
    assert errors.missed == 1
    assert errors.premature == 1
    assert errors.exact == 1


def test_unreachable_false_positive_rate() -> None:
    corrected = torch.tensor([[[True, False, True], [True, False, False]]])
    reachable = torch.tensor([[True, False, False]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    rate = unreachable_false_positive_rate(corrected, reachable, mask)
    assert rate == 0.5


def test_first_error_step_and_convergence_agreement() -> None:
    target = torch.tensor([[[False, True, False], [False, True, True]]])
    corrected = torch.tensor([[[False, True, False], [False, False, True]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    time_mask = torch.ones(1, 2, dtype=torch.bool)
    first = first_error_step(corrected, target, mask, time_mask)
    assert first.tolist() == [2]
    frontier = torch.tensor([[[True, False, False], [False, False, False]]])
    convergence = predicted_convergence_agreement(frontier, torch.tensor([2]), time_mask)
    assert convergence.exact == 1
    assert convergence.agreement == 1.0


def test_intervention_metrics_and_permutation_equivariance() -> None:
    interventions = torch.tensor([[[False, True, False]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    summary = monotonicity_intervention_metrics(interventions, mask, torch.ones(1, 1, dtype=torch.bool))
    assert summary["count"] == 1.0
    assert abs(summary["rate"] - 1 / 3) < 1e-12
    original_logits = torch.tensor([[[0.1, 0.2, 0.3]]])
    permuted_logits = original_logits[:, :, [2, 0, 1]]
    original_states = torch.tensor([[[True, False, False]]])
    permuted_states = original_states[:, :, [2, 0, 1]]
    metrics = permutation_equivariance_metrics(
        original_logits,
        permuted_logits,
        original_states,
        permuted_states,
        torch.tensor([1, 2, 0]),
        mask,
    )
    assert metrics["hard_state_mismatches"] == 0
    assert metrics["passed"] == 1


def test_graph_bootstrap_is_deterministic() -> None:
    values = np.array([0.0, 0.5, 1.0])
    first = graph_bootstrap_ci(values, seed=7, resamples=50)
    second = graph_bootstrap_ci(values, seed=7, resamples=50)
    assert first == second
    assert first[0] <= first[1]
