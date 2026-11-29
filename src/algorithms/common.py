"""Shared construction of predecessor certificates."""

from __future__ import annotations

import numpy as np

from .graph import SparseGraph


def build_predecessor_certificate(
    graph: SparseGraph,
    source: int,
    distances: np.ndarray,
    use_weights: bool,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Enumerate every predecessor that realises a shortest prefix.

    The selected predecessor is the smallest node id in the valid set. That
    tie-break is deterministic but label-dependent; the full set-valued
    certificate is permutation-equivariant.
    """
    distances = np.asarray(distances, dtype=np.float64)
    valid: list[list[int]] = [[] for _ in range(graph.num_nodes)]
    sources = graph.edge_index[0]
    targets = graph.edge_index[1]
    weights = graph.edge_weight
    for u, v, w in zip(sources, targets, weights):
        u = int(u)
        v = int(v)
        if not np.isfinite(distances[u]):
            continue
        increment = float(w) if use_weights else 1.0
        if distances[u] + increment == distances[v]:
            valid[v].append(u)

    valid_arrays: list[np.ndarray] = []
    predecessors = np.full(graph.num_nodes, -1, dtype=np.int64)
    for v, candidates in enumerate(valid):
        unique = sorted(set(candidates))
        if v == source:
            unique = []
        array = np.asarray(unique, dtype=np.int64)
        valid_arrays.append(array)
        if array.size:
            predecessors[v] = int(array[0])
    predecessors[source] = -1
    return predecessors, tuple(valid_arrays)
