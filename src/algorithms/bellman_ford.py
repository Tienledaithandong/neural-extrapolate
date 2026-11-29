"""Synchronous Bellman-Ford for positive integer edge weights."""

from __future__ import annotations

import numpy as np

from .common import build_predecessor_certificate
from .graph import SparseGraph
from .states import AlgorithmState, ConvergenceInfo, ShortestPathResult


def run_bellman_ford(
    graph: SparseGraph,
    source: int,
    record_states: bool = True,
) -> ShortestPathResult:
    """Run synchronous Bellman-Ford from source.

    A round computes every candidate from the previous distance vector and
    only then applies all improvements (Jacobi-style synchrony). Weights must
    be strictly positive; the graph container enforces this. The terminal
    no-change round establishes convergence and is included in num_steps.
    """
    if not isinstance(graph, SparseGraph):
        raise TypeError("graph must be a SparseGraph")
    if not 0 <= int(source) < graph.num_nodes:
        raise ValueError("source must be in [0, num_nodes)")
    source = int(source)

    distances = np.full(graph.num_nodes, np.inf, dtype=np.float64)
    distances[source] = 0.0
    initial = AlgorithmState(
        step=0,
        distances=distances,
        frontier=np.asarray([source], dtype=np.int64),
        updated_nodes=np.asarray([source], dtype=np.int64),
    )
    states: list[AlgorithmState] = []
    frontier_sizes: list[int] = []
    update_counts: list[int] = []
    rounds = 0
    productive_rounds = 0
    distance_updates = 0
    final_distances = distances

    while True:
        rounds += 1
        previous = distances
        finite = np.isfinite(previous[graph.edge_index[0]])
        candidates = np.full(graph.num_arcs, np.inf, dtype=np.float64)
        candidates[finite] = (
            previous[graph.edge_index[0, finite]] + graph.edge_weight[finite]
        )
        updated = previous.copy()
        np.minimum.at(updated, graph.edge_index[1], candidates)

        if np.any(updated < previous):
            changed = np.flatnonzero(updated < previous).astype(np.int64)
            distances = updated
            final_distances = distances
            productive_rounds += 1
            distance_updates += int(changed.size)
            frontier_sizes.append(int(changed.size))
            update_counts.append(int(changed.size))
            if record_states:
                states.append(
                    AlgorithmState(
                        step=productive_rounds,
                        distances=distances,
                        frontier=changed,
                        updated_nodes=changed,
                    )
                )
            if productive_rounds > graph.num_nodes - 1:
                raise RuntimeError(
                    "Bellman-Ford exceeded the simple-path round bound; "
                    "check for non-positive weights or a convergence bug"
                )
            continue

        if np.any(updated > previous):
            raise RuntimeError("synchronous relaxation produced a non-monotone update")
        final_distances = previous
        break

    predecessors, valid = build_predecessor_certificate(
        graph, source, final_distances, use_weights=True
    )
    reachable = np.isfinite(final_distances)
    depth = productive_rounds
    final = AlgorithmState(
        step=productive_rounds,
        distances=final_distances,
        frontier=np.asarray([], dtype=np.int64),
        updated_nodes=np.asarray([], dtype=np.int64),
    )
    convergence = ConvergenceInfo(
        converged=True,
        num_steps=rounds,
        num_update_steps=productive_rounds,
        num_distance_updates=distance_updates,
        depth=depth,
        stop_reason="fixed_point",
        frontier_sizes=tuple(frontier_sizes),
        update_counts=tuple(update_counts),
    )
    return ShortestPathResult(
        algorithm="synchronous_bellman_ford",
        source=source,
        distances=final_distances,
        predecessors=predecessors,
        valid_predecessors=valid,
        reachable=reachable,
        initial_state=initial,
        intermediate_states=tuple(states),
        final_state=final,
        convergence=convergence,
    )
