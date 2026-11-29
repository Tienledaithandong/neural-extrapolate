"""Synchronous breadth-first search with full intermediate-state records."""

from __future__ import annotations

import numpy as np

from .common import build_predecessor_certificate
from .graph import SparseGraph
from .states import AlgorithmState, ConvergenceInfo, ShortestPathResult


def run_bfs(graph: SparseGraph, source: int, record_states: bool = True) -> ShortestPathResult:
    """Run unit-weight synchronous BFS from source.

    Each executed round expands the current frontier. The final round that
    finds no unvisited neighbour is counted in num_steps but is not a
    productive round. Distances are float64 and unreachable nodes remain
    positive infinity.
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
    frontier = np.asarray([source], dtype=np.int64)
    states: list[AlgorithmState] = []
    frontier_sizes: list[int] = []
    update_counts: list[int] = []
    rounds = 0

    while frontier.size:
        rounds += 1
        discovered: list[int] = []
        for u in frontier:
            for v in graph.out_csr.neighbors(int(u)):
                v = int(v)
                if np.isinf(distances[v]):
                    distances[v] = float(rounds)
                    discovered.append(v)
        next_frontier = np.asarray(sorted(set(discovered)), dtype=np.int64)
        if next_frontier.size:
            frontier_sizes.append(int(next_frontier.size))
            update_counts.append(int(next_frontier.size))
            if record_states:
                states.append(
                    AlgorithmState(
                        step=rounds,
                        distances=distances,
                        frontier=next_frontier,
                        updated_nodes=next_frontier,
                    )
                )
        frontier = next_frontier

    predecessors, valid = build_predecessor_certificate(
        graph, source, distances, use_weights=False
    )
    reachable = np.isfinite(distances)
    depth = int(np.max(np.where(reachable, distances, 0.0))) if graph.num_nodes else 0
    final = AlgorithmState(
        step=rounds,
        distances=distances,
        frontier=np.asarray([], dtype=np.int64),
        updated_nodes=np.asarray([], dtype=np.int64),
    )
    convergence = ConvergenceInfo(
        converged=True,
        num_steps=rounds,
        num_update_steps=len(frontier_sizes),
        num_distance_updates=int(max(0, reachable.sum() - 1)),
        depth=depth,
        stop_reason="frontier_exhausted",
        frontier_sizes=tuple(frontier_sizes),
        update_counts=tuple(update_counts),
    )
    return ShortestPathResult(
        algorithm="synchronous_bfs",
        source=source,
        distances=distances,
        predecessors=predecessors,
        valid_predecessors=valid,
        reachable=reachable,
        initial_state=initial,
        intermediate_states=tuple(states),
        final_state=final,
        convergence=convergence,
    )
