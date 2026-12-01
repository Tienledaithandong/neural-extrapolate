"""Diagnostic recovery tests using saved synthetic arrays without model inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.phase1a_checkpoint import diagnostic_metrics

_WEIGHTS = (1.0, 23.155244225672092, 1.0)


def _add_rollout(
    record: dict[str, np.ndarray],
    mode: str,
    raw: np.ndarray,
    corrected: np.ndarray,
    frontier: np.ndarray,
    interventions: np.ndarray,
) -> None:
    record.update({
        f"{mode}_raw_logits": np.where(raw, 1.0, -1.0).astype(np.float32),
        f"{mode}_raw_visited": raw,
        f"{mode}_corrected_visited": corrected,
        f"{mode}_derived_frontier": frontier,
        f"{mode}_aux_frontier_logits": np.where(frontier, 1.0, -1.0).astype(np.float32),
        f"{mode}_aux_frontier_pred": frontier,
        f"{mode}_monotonicity_interventions": interventions,
    })


def test_diagnostic_metrics_recover_errors_and_ignore_padding(tmp_path: Path) -> None:
    visited = np.array([
        [[1, 1, 0], [1, 1, 0], [1, 1, 0]], [[1, 1, 0], [1, 1, 0], [0, 0, 0]],
    ], dtype=np.bool_)
    frontier = np.array([
        [[0, 1, 0], [0, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, 0, 0], [0, 0, 0]],
    ], dtype=np.bool_)
    predictions = {
        "graph_id": np.array(["graph-a", "graph-b"]),
        "family": np.array(["disconnected", "path"]),
        "num_nodes": np.array([3, 2]),
        "directed": np.array([False, False]),
        "source": np.array([0, 0]),
        "arc_ptr": np.array([0, 2, 4]),
        "edge_index": np.array([[0, 1, 0, 1], [1, 0, 1, 0]]),
        "node_mask": np.array([[1, 1, 1], [1, 1, 0]], dtype=np.bool_),
        "time_mask": np.array([[1, 1, 1], [1, 1, 0]], dtype=np.bool_),
        "initial_visited": np.array([[1, 0, 0], [1, 0, 0]], dtype=np.bool_),
        "target_visited": visited,
        "target_frontier": frontier,
        "target_first_reach": np.array([[0, 1, -1], [0, 1, -1]]),
        "reachable": np.array([[1, 1, 0], [1, 1, 0]], dtype=np.bool_),
        "depth": np.array([1, 1]),
        "convergence_step": np.array([2, 2]),
    }
    oracle_raw = visited.copy()
    oracle_raw[0, 0, 0] = False
    oracle_interventions = visited & ~oracle_raw
    _add_rollout(predictions, "oracle", oracle_raw, visited, frontier, oracle_interventions)
    autonomous_states = visited.copy()
    autonomous_states[0, 1:, 2] = True
    autonomous_states[1, 2, :] = True
    autonomous_frontier = frontier.copy()
    autonomous_frontier[0, 1, 2] = True
    autonomous_interventions = np.zeros_like(visited)
    autonomous_interventions[1, 2, :] = True
    _add_rollout(
        predictions, "autonomous", autonomous_states, autonomous_states,
        autonomous_frontier, autonomous_interventions,
    )

    saved = tmp_path / "predictions.npz"
    np.savez_compressed(saved, **predictions)  # type: ignore[arg-type]
    with np.load(saved, allow_pickle=False) as archive:
        recovered = diagnostic_metrics(dict(archive.items()), evaluation_weights=_WEIGHTS)
    direct = diagnostic_metrics(predictions, evaluation_weights=_WEIGHTS)
    assert json.dumps(recovered, sort_keys=True, allow_nan=False) == json.dumps(
        direct, sort_keys=True, allow_nan=False
    )
    assert recovered["eligible_node_rounds"] == 13
    oracle = recovered["modes"]["oracle"]
    autonomous = recovered["modes"]["autonomous"]
    assert oracle["raw_visited"]["balanced_accuracy"] == pytest.approx(0.95)
    assert oracle["raw_visited"]["positive_class_count"] == 10
    assert oracle["raw_visited"]["negative_class_count"] == 3
    assert oracle["corrected_visited"]["state_errors"] == 0
    assert oracle["monotonicity_interventions"]["errors_corrected"] == 1
    assert autonomous["raw_visited"]["state_errors"] == 2
    assert autonomous["monotonicity_interventions"]["numerator"] == 0
    assert autonomous["unreachable"]["ever_false_positive"] == {
        "numerator": 1, "denominator": 1, "rate": 1.0,
    }
    assert autonomous["unreachable"]["final_false_positive"]["numerator"] == 1
    assert autonomous["derived_frontier"]["terminal_empty_accuracy"] == {
        "numerator": 1, "denominator": 2, "rate": 0.5,
    }
    assert autonomous["graph_exact_first_reach"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert recovered["per_graph"][0]["autonomous"]["first_error_round"] == 2
    assert recovered["per_graph"][0]["autonomous"]["predicted_convergence_round"] == 3
    assert recovered["per_graph"][1]["autonomous"]["first_error_round"] is None
    assert recovered["autonomous_failure_labels"] == [
        {"graph_id": "graph-a", "label": 1}, {"graph_id": "graph-b", "label": 0},
    ]
    assert recovered["subgroups"]["family"]["path"]["graphs"] == 1


def test_diagnostic_metrics_preserve_undefined_denominators() -> None:
    visited = np.ones((1, 1, 1), dtype=np.bool_)
    frontier = np.zeros_like(visited)
    predictions = {
        "graph_id": np.array(["singleton"]),
        "family": np.array(["isolated"]),
        "num_nodes": np.array([1]),
        "directed": np.array([False]),
        "source": np.array([0]),
        "arc_ptr": np.array([0, 0]),
        "edge_index": np.empty((2, 0), dtype=np.int64),
        "node_mask": np.ones((1, 1), dtype=np.bool_),
        "time_mask": np.ones((1, 1), dtype=np.bool_),
        "initial_visited": np.ones((1, 1), dtype=np.bool_),
        "target_visited": visited,
        "target_frontier": frontier,
        "target_first_reach": np.array([[0]]),
        "reachable": np.ones((1, 1), dtype=np.bool_),
        "depth": np.array([0]),
        "convergence_step": np.array([1]),
    }
    for mode in ("oracle", "autonomous"):
        _add_rollout(predictions, mode, visited, visited, frontier, frontier)
    result = diagnostic_metrics(predictions, evaluation_weights=_WEIGHTS)
    json.dumps(result, allow_nan=False)
    for metrics in result["modes"].values():
        assert metrics["raw_visited"]["balanced_accuracy"] is None
        assert metrics["raw_visited"]["tnr"] == {"numerator": 0, "denominator": 0, "rate": None}
        assert metrics["derived_frontier"]["precision"]["rate"] is None
        assert metrics["derived_frontier"]["recall"]["rate"] is None
        assert metrics["derived_frontier"]["f1"] is None
        assert metrics["derived_frontier"]["empty_frontier_accuracy"]["rate"] == 1.0
        assert metrics["unreachable"]["ever_false_positive"]["rate"] is None
        assert metrics["first_corrected_error"]["median"] is None
        assert metrics["error_curve"]["mean_round_balanced_error"] is None
