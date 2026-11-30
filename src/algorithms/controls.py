"""Exact synchronous MAX-REACH and MIN-PLUS controls for Phase 1A.

The controls are zero-parameter message-passing references. MAX-REACH
computes reachability at every round; its first-reach readout recovers exact
BFS distance. MIN-PLUS propagates exact integer distances directly. Neither
control establishes expressivity of a trained GRU baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bfs import run_bfs
from .graph import SparseGraph


@dataclass(frozen=True)
class ReachControlResult:
    """Synchronous MAX-REACH trajectory and first-reach readout."""

    source: int
    states: np.ndarray
    frontiers: np.ndarray
    first_reach: np.ndarray
    terminal_step: int
    productive_steps: int
    converged: bool

    @property
    def reachable(self) -> np.ndarray:
        return np.asarray(self.states[-1], dtype=bool)

    @property
    def distances(self) -> np.ndarray:
        return np.where(self.first_reach >= 0, self.first_reach.astype(float), np.inf)


@dataclass(frozen=True)
class DistanceControlResult:
    """Synchronous MIN-PLUS trajectory and exact distance readout."""

    source: int
    states: np.ndarray
    frontiers: np.ndarray
    first_reach: np.ndarray
    terminal_step: int
    productive_steps: int
    converged: bool

    @property
    def distances(self) -> np.ndarray:
        return np.asarray(self.states[-1], dtype=np.float64)

    @property
    def reachable(self) -> np.ndarray:
        return np.isfinite(self.distances)


def _validate(graph: SparseGraph, source: int) -> int:
    if not isinstance(graph, SparseGraph):
        raise TypeError("graph must be a SparseGraph")
    if graph.num_nodes <= 0:
        raise ValueError("graph must contain at least one node")
    if not 0 <= int(source) < graph.num_nodes:
        raise ValueError("source must be in [0, num_nodes)")
    return int(source)


def _frontiers(states: np.ndarray, source: int) -> np.ndarray:
    result = np.zeros_like(states, dtype=bool)
    result[0, source] = True
    if states.shape[0] > 1:
        result[1:] = states[1:] & ~states[:-1]
    return result


def _first_reach(states: np.ndarray) -> np.ndarray:
    reached = np.asarray(states, dtype=bool)
    first = np.full(reached.shape[1], -1, dtype=np.int64)
    for step in range(reached.shape[0]):
        newly = reached[step] & (first < 0)
        first[newly] = step
    return first


def _limit(graph: SparseGraph, max_rounds: int | None) -> int:
    if max_rounds is None:
        return graph.num_nodes
    if not isinstance(max_rounds, (int, np.integer)) or int(max_rounds) < 1:
        raise ValueError("max_rounds must be a positive integer")
    return int(max_rounds)


def max_reach_control(
    graph: SparseGraph, source: int, max_rounds: int | None = None
) -> ReachControlResult:
    """Run synchronous reachability propagation on incoming directed arcs.

    ``r_v(t) = 1`` iff the shortest source-to-v distance is at most ``t``.
    The trajectory, not only its terminal state, carries distance information.
    An isolated source remains reached; every other isolated node remains
    unreachable. The empty incoming maximum preserves the previous state.
    """
    source = _validate(graph, source)
    limit = _limit(graph, max_rounds)
    previous = np.zeros(graph.num_nodes, dtype=bool)
    previous[source] = True
    states = [previous.copy()]
    sizes: list[int] = []
    converged = False
    for step in range(1, limit + 1):
        current = previous.copy()
        for u, v in zip(graph.edge_index[0], graph.edge_index[1]):
            if previous[int(u)]:
                current[int(v)] = True
        discovered = current & ~previous
        sizes.append(int(discovered.sum()))
        states.append(current)
        if np.array_equal(current, previous):
            converged = True
            break
        previous = current
    state_array = np.asarray(states, dtype=bool)
    frontiers = _frontiers(state_array, source)
    return ReachControlResult(
        source=source,
        states=state_array,
        frontiers=frontiers,
        first_reach=_first_reach(state_array),
        terminal_step=len(states) - 1,
        productive_steps=sum(1 for size in sizes if size),
        converged=converged,
    )


def min_plus_control(
    graph: SparseGraph, source: int, max_rounds: int | None = None
) -> DistanceControlResult:
    """Run synchronous min-plus distance propagation on incoming arcs.

    Distances start at zero for the source and positive infinity elsewhere.
    Each round uses the previous distance vector only. An empty incoming
    minimum is positive infinity, so unreachable nodes and isolated nodes
    cannot become reachable by aggregation.
    """
    source = _validate(graph, source)
    limit = _limit(graph, max_rounds)
    previous = np.full(graph.num_nodes, np.inf, dtype=np.float64)
    previous[source] = 0.0
    states = [previous.copy()]
    sizes: list[int] = []
    converged = False
    for step in range(1, limit + 1):
        current = previous.copy()
        candidate = np.full(graph.num_nodes, np.inf, dtype=np.float64)
        for u, v in zip(graph.edge_index[0], graph.edge_index[1]):
            value = previous[int(u)]
            if np.isfinite(value):
                candidate[int(v)] = min(candidate[int(v)], value + 1.0)
        current = np.minimum(current, candidate)
        newly = np.isfinite(current) & ~np.isfinite(previous)
        sizes.append(int(newly.sum()))
        states.append(current)
        if np.array_equal(current, previous):
            converged = True
            break
        previous = current
    state_array = np.asarray(states, dtype=np.float64)
    reached = np.isfinite(state_array)
    frontiers = _frontiers(reached, source)
    return DistanceControlResult(
        source=source,
        states=state_array,
        frontiers=frontiers,
        first_reach=_first_reach(reached),
        terminal_step=len(states) - 1,
        productive_steps=sum(1 for size in sizes if size),
        converged=converged,
    )


def control_oracle_mismatches(graph: SparseGraph, source: int) -> list[str]:
    """Compare both controls with the symbolic BFS oracle without tolerance.

    MAX-REACH is checked at every round against ``distance <= t``, including
    the first-reach readout and terminal no-change step. MIN-PLUS is checked
    for exact distance and first-reach agreement, including infinity and -1
    unreachable sentinels.
    """
    source = _validate(graph, source)
    oracle = run_bfs(graph, source)
    reach = max_reach_control(graph, source)
    distance = min_plus_control(graph, source)
    problems: list[str] = []
    expected_first = np.where(np.isfinite(oracle.distances), oracle.distances, -1).astype(np.int64)
    if not np.array_equal(reach.first_reach, expected_first):
        problems.append("MAX first-reach disagrees with BFS")
    if not np.array_equal(distance.first_reach, expected_first):
        problems.append("MIN-PLUS first-reach disagrees with BFS")
    if not np.array_equal(distance.distances, oracle.distances):
        problems.append("MIN-PLUS final distances disagree with BFS")
    if not np.array_equal(reach.reachable, oracle.reachable):
        problems.append("MAX final reachability disagrees with BFS")
    if reach.terminal_step != oracle.convergence.num_steps:
        problems.append("MAX terminal step disagrees with BFS executed rounds")
    if distance.terminal_step != oracle.convergence.num_steps:
        problems.append("MIN-PLUS terminal step disagrees with BFS executed rounds")
    for step in range(reach.states.shape[0]):
        expected = np.isfinite(oracle.distances) & (oracle.distances <= step)
        if not np.array_equal(reach.states[step], expected):
            problems.append(f"MAX state disagrees at round {step}")
            break
    for step in range(reach.frontiers.shape[0]):
        expected_frontier = np.zeros(graph.num_nodes, dtype=bool)
        if step == 0:
            expected_frontier[source] = True
        else:
            expected_frontier = oracle.reachable & (oracle.distances == step)
        if not np.array_equal(reach.frontiers[step], expected_frontier):
            problems.append(f"MAX frontier disagrees at round {step}")
            break
        if not np.array_equal(distance.frontiers[step], expected_frontier):
            problems.append(f"MIN-PLUS frontier disagrees at round {step}")
            break
    return problems


__all__ = [
    "DistanceControlResult",
    "ReachControlResult",
    "control_oracle_mismatches",
    "max_reach_control",
    "min_plus_control",
]
