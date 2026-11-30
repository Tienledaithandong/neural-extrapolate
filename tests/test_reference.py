from __future__ import annotations

import numpy as np

from algorithms.bellman_ford import run_bellman_ford
from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from evaluation.reference import (
    compare_to_networkx,
    networkx_distances,
    permutation_equivariance,
)


def test_networkx_reference_handles_weights_direction_and_unreachable() -> None:
    directed = SparseGraph.from_edges(
        4, [(0, 1), (0, 2), (1, 3)], weights=[1, 5, 1], directed=True
    )
    assert networkx_distances(directed, 0, weighted=False).tolist() == [0, 1, 1, 2]
    assert networkx_distances(directed, 0, weighted=True).tolist() == [0, 1, 5, 2]
    assert compare_to_networkx(directed, 0, run_bfs(directed, 0), weighted=False) == []
    assert compare_to_networkx(directed, 0, run_bellman_ford(directed, 0), weighted=True) == []

    graph = SparseGraph.from_edges(4, [(0, 1), (2, 3)], weights=[1, 1])
    assert np.isinf(networkx_distances(graph, 0, weighted=True)[2:]).all()


def test_permutation_report_is_zero_for_exact_algorithms() -> None:
    graph = SparseGraph.from_edges(
        6,
        [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5)],
        weights=[1, 1, 1, 1, 1, 1],
    )
    report = permutation_equivariance(graph, 0, seed=17)
    assert report.distance_mismatches == 0
    assert report.predecessor_set_mismatches == 0
    assert report.checked_nodes == 6
