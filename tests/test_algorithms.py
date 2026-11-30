from __future__ import annotations

import numpy as np
import pytest

from algorithms.bellman_ford import run_bellman_ford
from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from algorithms.states import validate_predecessor_sets


def _path(n: int, weight: int = 1) -> SparseGraph:
    return SparseGraph.from_edges(
        n, [(i, i + 1) for i in range(n - 1)], weights=[weight] * (n - 1)
    )


def test_bfs_depth_and_terminal_expansion_are_separate() -> None:
    result = run_bfs(_path(4), 0)
    assert result.distances.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert result.convergence.depth == 3
    assert result.convergence.num_update_steps == 3
    assert result.convergence.num_steps == 4
    assert result.final_state.step == 4
    assert result.predecessors.tolist() == [-1, 0, 1, 2]


def test_bfs_star_has_one_productive_round_and_one_terminal_round() -> None:
    result = run_bfs(SparseGraph.from_edges(4, [(0, 1), (0, 2), (0, 3)]), 0)
    assert result.distances.tolist() == [0.0, 1.0, 1.0, 1.0]
    assert result.convergence.num_steps == 2
    assert result.convergence.depth == 1
    assert result.convergence.num_update_steps == 1


def test_bfs_unreachable_nodes_are_explicit() -> None:
    graph = SparseGraph.from_edges(4, [(0, 1), (2, 3)])
    result = run_bfs(graph, 0)
    assert np.isinf(result.distances[2:]).all()
    assert result.reachable.tolist() == [True, True, False, False]
    assert result.predecessors.tolist() == [-1, 0, -1, -1]
    assert all(v.size == 0 for v in result.valid_predecessors[2:])


def test_bellman_ford_is_synchronous_jacobi() -> None:
    result = run_bellman_ford(_path(4), 0)
    assert result.distances.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert result.convergence.depth == 3
    assert result.convergence.num_update_steps == 3
    assert result.convergence.num_steps == 4
    assert result.final_state.step == 4
    assert [s.distances.tolist() for s in result.intermediate_states] == [
        [0.0, 1.0, np.inf, np.inf],
        [0.0, 1.0, 2.0, np.inf],
        [0.0, 1.0, 2.0, 3.0],
    ]


def test_bellman_ford_source_only() -> None:
    result = run_bellman_ford(SparseGraph.from_edges(3, []), 0)
    assert result.distances.tolist() == [0.0, np.inf, np.inf]
    assert result.convergence.depth == 0
    assert result.convergence.num_update_steps == 0
    assert result.convergence.num_steps == 1
    assert result.final_state.step == 1


def test_bellman_ford_ties_keep_all_valid_predecessors() -> None:
    graph = SparseGraph.from_edges(
        4, [(0, 1), (0, 2), (1, 3), (2, 3)], weights=[1, 1, 1, 1]
    )
    result = run_bellman_ford(graph, 0)
    assert result.distances.tolist() == [0.0, 1.0, 1.0, 2.0]
    assert result.valid_predecessors[3].tolist() == [1, 2]
    assert result.predecessors[3] == 1
    assert result.predecessor_tie_nodes == 1
    assert validate_predecessor_sets(
        4, 0, result.distances, result.predecessors, result.valid_predecessors
    ) == []


def test_bellman_ford_uses_weights_and_rejects_non_monotone_idea() -> None:
    graph = SparseGraph.from_edges(
        3, [(0, 2), (0, 1), (1, 2)], weights=[5, 1, 1]
    )
    result = run_bellman_ford(graph, 0)
    assert result.distances.tolist() == [0.0, 1.0, 2.0]
    assert result.valid_predecessors[2].tolist() == [1]


def test_predecessor_validator_detects_wrong_choice() -> None:
    graph = SparseGraph.from_edges(
        4, [(0, 1), (0, 2), (1, 3), (2, 3)], weights=[1, 1, 1, 1]
    )
    result = run_bellman_ford(graph, 0)
    predecessors = result.predecessors.copy()
    predecessors[3] = 2
    assert validate_predecessor_sets(
        4, 0, result.distances, predecessors, result.valid_predecessors
    ) == ["selected predecessor of 3 is not the canonical minimum"]


def test_permutation_preserves_distances_and_set_valued_certificates() -> None:
    graph = SparseGraph.from_edges(
        6,
        [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (1, 5)],
        weights=[1, 1, 1, 1, 1, 1, 3],
    )
    permutation = np.array([3, 0, 5, 1, 4, 2], dtype=np.int64)
    inverse = np.argsort(permutation)
    for runner in (run_bfs, run_bellman_ford):
        base = runner(graph, 0)
        moved = runner(graph.permuted(permutation), int(permutation[0]))
        for old in range(graph.num_nodes):
            new = int(permutation[old])
            assert moved.distances[new] == base.distances[old]
            recovered = {int(inverse[x]) for x in moved.valid_predecessors[new]}
            assert recovered == {int(x) for x in base.valid_predecessors[old]}


def test_invalid_source_is_rejected() -> None:
    graph = _path(3)
    for runner in (run_bfs, run_bellman_ford):
        with pytest.raises(ValueError, match="source"):
            runner(graph, -1)
        with pytest.raises(ValueError, match="source"):
            runner(graph, 3)
