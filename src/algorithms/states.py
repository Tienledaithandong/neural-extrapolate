"""Immutable trajectory and convergence records for exact algorithms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _readonly(array: np.ndarray) -> np.ndarray:
    out = np.array(array, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class AlgorithmState:
    """One synchronous state of an algorithmic reference.

    frontier is the active set used to produce the next state (BFS) or the
    nodes whose distance changed when this state was produced
    (Bellman-Ford). updated_nodes records nodes updated to enter this state;
    it is the source node for the initial state.
    """

    step: int
    distances: np.ndarray
    frontier: np.ndarray
    updated_nodes: np.ndarray

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("step must be non-negative")
        distances = np.asarray(self.distances, dtype=np.float64)
        frontier = np.asarray(self.frontier, dtype=np.int64)
        updated = np.asarray(self.updated_nodes, dtype=np.int64)
        if frontier.ndim != 1 or updated.ndim != 1:
            raise ValueError("frontier and updated_nodes must be one-dimensional")
        object.__setattr__(self, "distances", _readonly(distances))
        object.__setattr__(self, "frontier", _readonly(frontier))
        object.__setattr__(self, "updated_nodes", _readonly(updated))


@dataclass(frozen=True)
class ConvergenceInfo:
    """Machine-readable convergence accounting.

    num_steps counts executed synchronous rounds. Bellman-Ford includes one
    final round that observes no changes; therefore it can have
    num_steps == num_update_steps + 1. depth is the number of productive
    rounds, i.e. the algorithmic convergence depth in edge traversals for the
    source.
    """

    converged: bool
    num_steps: int
    num_update_steps: int
    num_distance_updates: int
    depth: int
    stop_reason: str
    frontier_sizes: tuple[int, ...]
    update_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in (
            "num_steps",
            "num_update_steps",
            "num_distance_updates",
            "depth",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.num_update_steps > self.num_steps:
            raise ValueError("update rounds cannot exceed executed rounds")
        if len(self.frontier_sizes) != len(self.update_counts):
            raise ValueError("frontier_sizes and update_counts must align")


@dataclass(frozen=True)
class ShortestPathResult:
    """Final outputs plus the full audit trail of a synchronous run."""

    algorithm: str
    source: int
    distances: np.ndarray
    predecessors: np.ndarray
    valid_predecessors: tuple[np.ndarray, ...]
    reachable: np.ndarray
    initial_state: AlgorithmState
    intermediate_states: tuple[AlgorithmState, ...]
    final_state: AlgorithmState
    convergence: ConvergenceInfo

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", int(self.source))
        object.__setattr__(self, "distances", _readonly(np.asarray(self.distances, float)))
        object.__setattr__(
            self, "predecessors", _readonly(np.asarray(self.predecessors, np.int64))
        )
        object.__setattr__(self, "reachable", _readonly(np.asarray(self.reachable, bool)))
        valid = tuple(_readonly(np.asarray(v, dtype=np.int64)) for v in self.valid_predecessors)
        object.__setattr__(self, "valid_predecessors", valid)

    @property
    def num_steps(self) -> int:
        return self.convergence.num_steps

    @property
    def converged(self) -> bool:
        return self.convergence.converged

    @property
    def predecessor_tie_nodes(self) -> int:
        return sum(int(v.size > 1) for v in self.valid_predecessors)

    @property
    def predecessor_tie_total(self) -> int:
        return sum(max(0, int(v.size) - 1) for v in self.valid_predecessors)

    def summary(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "source": self.source,
            "converged": self.converged,
            "num_steps": self.num_steps,
            "num_update_steps": self.convergence.num_update_steps,
            "depth": self.convergence.depth,
            "reachable_nodes": int(self.reachable.sum()),
            "predecessor_tie_nodes": self.predecessor_tie_nodes,
            "stop_reason": self.convergence.stop_reason,
        }


def validate_predecessor_sets(
    num_nodes: int,
    source: int,
    distances: np.ndarray,
    predecessors: np.ndarray,
    valid_predecessors: Sequence[np.ndarray],
) -> list[str]:
    """Return human-readable violations of predecessor invariants."""
    errors: list[str] = []
    distances = np.asarray(distances)
    predecessors = np.asarray(predecessors)
    if predecessors.shape != (num_nodes,):
        return ["predecessor array has the wrong shape"]
    if len(valid_predecessors) != num_nodes:
        return ["valid_predecessors has the wrong length"]
    if not (0 <= source < num_nodes):
        return ["source is outside the graph"]
    reachable = np.isfinite(distances)
    if distances[source] != 0:
        errors.append("source distance is not zero")
    for v in range(num_nodes):
        valid = np.asarray(valid_predecessors[v], dtype=np.int64)
        if not reachable[v]:
            if valid.size:
                errors.append(f"unreachable node {v} has predecessors")
            if predecessors[v] != -1:
                errors.append(f"unreachable node {v} has a selected predecessor")
            continue
        if v == source:
            if valid.size:
                errors.append("source has a predecessor set")
            if predecessors[v] != -1:
                errors.append("source has a selected predecessor")
            continue
        if valid.size == 0:
            errors.append(f"reachable node {v} has no valid predecessor")
            continue
        if predecessors[v] not in {int(x) for x in valid}:
            errors.append(f"selected predecessor of {v} is not valid")
        if predecessors[v] != int(np.min(valid)):
            errors.append(f"selected predecessor of {v} is not the canonical minimum")
    return errors
