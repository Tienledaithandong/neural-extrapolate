"""Independent NetworkX references and permutation audits."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from algorithms.bellman_ford import run_bellman_ford
from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from algorithms.states import ShortestPathResult


def networkx_distances(graph: SparseGraph, source: int, *, weighted: bool) -> np.ndarray:
    """Reference distances from NetworkX, with infinity for unreachable nodes."""
    if not 0 <= source < graph.num_nodes:
        raise ValueError("source must be a node in the graph")
    nx_graph = graph.to_networkx()
    if weighted:
        raw = nx.single_source_bellman_ford_path_length(nx_graph, source, weight="weight")
    else:
        raw = nx.single_source_shortest_path_length(nx_graph, source)
    distances = np.full(graph.num_nodes, np.inf, dtype=np.float64)
    for node, distance in raw.items():
        distances[int(node)] = float(distance)
    return distances


def compare_to_networkx(
    graph: SparseGraph,
    source: int,
    result: ShortestPathResult,
    *,
    weighted: bool,
) -> list[str]:
    """Return exact disagreement messages; an empty list is a pass."""
    reference = networkx_distances(graph, source, weighted=weighted)
    problems: list[str] = []
    distances = np.asarray(result.distances, dtype=np.float64)
    if distances.shape != reference.shape:
        return [f"distance shape {distances.shape} != {reference.shape}"]
    distance_bad = np.flatnonzero(
        ~((distances == reference) | (np.isinf(distances) & np.isinf(reference)))
    )
    if distance_bad.size:
        problems.append(
            f"{distance_bad.size} distances disagree with NetworkX: "
            + ", ".join(
                f"{int(node)}:{distances[node]}!={reference[node]}"
                for node in distance_bad[:5]
            )
        )
    reference_reachable = np.isfinite(reference)
    reachable_bad = np.flatnonzero(result.reachable != reference_reachable)
    if reachable_bad.size:
        problems.append(
            f"{reachable_bad.size} reachability flags disagree with NetworkX"
        )
    return problems


@dataclass(frozen=True)
class PermutationReport:
    checked_nodes: int
    distance_mismatches: int
    predecessor_set_mismatches: int


def permutation_equivariance(
    graph: SparseGraph, source: int, *, seed: int
) -> PermutationReport:
    """Compare each algorithm after a relabelling, mapping certificates back."""
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(graph.num_nodes).astype(np.int64)
    inverse = np.argsort(permutation)
    moved_graph = graph.permuted(permutation)
    moved_source = int(permutation[source])
    distance_mismatches = 0
    predecessor_set_mismatches = 0
    for runner in (run_bfs, run_bellman_ford):
        base = runner(graph, source)
        moved = runner(moved_graph, moved_source)
        for old in range(graph.num_nodes):
            new = int(permutation[old])
            if moved.distances[new] != base.distances[old]:
                distance_mismatches += 1
            recovered = {int(inverse[item]) for item in moved.valid_predecessors[new]}
            if recovered != {int(item) for item in base.valid_predecessors[old]}:
                predecessor_set_mismatches += 1
    return PermutationReport(
        checked_nodes=graph.num_nodes,
        distance_mismatches=distance_mismatches,
        predecessor_set_mismatches=predecessor_set_mismatches,
    )
