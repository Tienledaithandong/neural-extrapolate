from __future__ import annotations

import numpy as np
import pytest

from algorithms.bfs import run_bfs
from algorithms.controls import control_oracle_mismatches, max_reach_control, min_plus_control
from algorithms.graph import SparseGraph


def _path(n: int) -> SparseGraph:
    return SparseGraph.from_edges(n, [(i, i + 1) for i in range(n - 1)])


def test_max_reach_first_reach_recovers_path_distances() -> None:
    result = max_reach_control(_path(4), 0)
    assert result.first_reach.tolist() == [0, 1, 2, 3]
    assert result.distances.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert result.terminal_step == 4
    assert result.productive_steps == 3
    assert result.converged


def test_min_plus_recovers_path_distances() -> None:
    result = min_plus_control(_path(4), 0)
    assert result.distances.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert result.first_reach.tolist() == [0, 1, 2, 3]
    assert result.terminal_step == 4
    assert result.converged


def test_controls_match_oracle_on_directed_graph() -> None:
    graph = SparseGraph.from_edges(
        5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)], directed=True
    )
    assert control_oracle_mismatches(graph, 0) == []
    max_result = max_reach_control(graph, 0)
    min_result = min_plus_control(graph, 0)
    oracle = run_bfs(graph, 0)
    assert max_result.first_reach.tolist() == [0, 1, 1, 2, 3]
    assert min_result.distances.tolist() == oracle.distances.tolist()


def test_isolated_and_unreachable_nodes_are_explicit() -> None:
    graph = SparseGraph.from_edges(4, [(0, 1), (2, 3)])
    max_result = max_reach_control(graph, 0)
    min_result = min_plus_control(graph, 0)
    assert max_result.first_reach.tolist() == [0, 1, -1, -1]
    assert np.isinf(min_result.distances[2:]).all()
    assert min_result.first_reach.tolist() == [0, 1, -1, -1]
    assert control_oracle_mismatches(graph, 0) == []


def test_truncated_control_is_not_marked_converged() -> None:
    result = max_reach_control(_path(6), 0, max_rounds=2)
    assert not result.converged
    assert result.terminal_step == 2
    assert result.first_reach.tolist() == [0, 1, 2, -1, -1, -1]


def test_control_mismatch_detector_rejects_bad_oracle_comparison() -> None:
    graph = SparseGraph.from_edges(4, [(0, 1), (1, 2), (2, 3)])
    assert control_oracle_mismatches(graph, 0) == []
    with pytest.raises(ValueError):
        max_reach_control(graph, 4)
