"""Sparse graph container and compressed adjacency structures.

Phase 0 deliberately keeps graph storage edge-list based. An undirected graph
is stored as two directed arcs, one per orientation, so the same exact
algorithms can operate on directed or undirected inputs without a dense
adjacency matrix. All arrays are canonicalised by source, then target.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

import networkx as nx
import numpy as np


def _as_readonly(array: np.ndarray) -> np.ndarray:
    out = np.array(array, copy=True)
    out.setflags(write=False)
    return out


def _positive_integer_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights)
    if np.issubdtype(weights.dtype, np.bool_):
        raise ValueError("edge weights must be positive integers, not booleans")
    if not np.issubdtype(weights.dtype, np.integer) and (
        not np.all(np.isfinite(weights)) or not np.all(weights == np.floor(weights))
    ):
        raise ValueError("edge weights must be positive integers")
    weights = weights.astype(np.int64, copy=False)
    if np.any(weights <= 0):
        raise ValueError("edge weights must be strictly positive")
    return weights


@dataclass(frozen=True)
class CSR:
    """Compressed sparse row adjacency for one orientation."""

    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "indptr", _as_readonly(self.indptr))
        object.__setattr__(self, "indices", _as_readonly(self.indices))
        object.__setattr__(self, "weights", _as_readonly(self.weights))

    @classmethod
    def from_sorted_arcs(
        cls,
        num_nodes: int,
        sources: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
    ) -> CSR:
        counts = np.bincount(sources, minlength=num_nodes).astype(np.int64)
        indptr = np.empty(num_nodes + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        return cls(indptr=indptr, indices=targets, weights=weights)

    def neighbors(self, node: int) -> np.ndarray:
        return self.indices[self.indptr[node] : self.indptr[node + 1]]

    def neighbor_weights(self, node: int) -> np.ndarray:
        return self.weights[self.indptr[node] : self.indptr[node + 1]]

    @property
    def num_arcs(self) -> int:
        return int(self.indices.size)


@dataclass(frozen=True, eq=False)
class SparseGraph:
    """Canonical sparse graph.

    Parameters
    ----------
    num_nodes:
        Number of nodes, labelled 0 .. num_nodes - 1.
    edge_index:
        int64 array with shape (2, num_arcs). Row 0 contains arc sources and
        row 1 contains arc targets.
    edge_weight:
        Strictly positive integer weight for every arc.
    directed:
        If False, every arc must have its reverse arc present with the same
        weight. The from_edges constructor builds this representation.
    """

    num_nodes: int
    edge_index: np.ndarray
    edge_weight: np.ndarray
    directed: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.num_nodes, (int, np.integer)) or int(self.num_nodes) < 0:
            raise ValueError("num_nodes must be a non-negative integer")
        object.__setattr__(self, "num_nodes", int(self.num_nodes))
        object.__setattr__(self, "directed", bool(self.directed))

        edge_index = np.asarray(self.edge_index, dtype=np.int64)
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, num_arcs)")
        weights = _positive_integer_weights(np.asarray(self.edge_weight))
        if weights.shape != (edge_index.shape[1],):
            raise ValueError("edge_weight must have one entry per arc")
        if np.any(edge_index < 0) or np.any(edge_index >= self.num_nodes):
            raise ValueError("edge endpoint outside [0, num_nodes)")

        order = np.lexsort((edge_index[1], edge_index[0]))
        edge_index = edge_index[:, order]
        weights = weights[order]
        if edge_index.shape[1]:
            if np.any(edge_index[0] == edge_index[1]):
                raise ValueError("self-loops are not supported")
            pairs = edge_index[0] * self.num_nodes + edge_index[1]
            if np.any(pairs[1:] == pairs[:-1]):
                raise ValueError("duplicate directed arcs are not supported")

        if not self.directed:
            if edge_index.shape[1] % 2:
                raise ValueError("undirected graphs require paired reverse arcs")
            arc_weights = {
                (int(u), int(v)): int(w)
                for (u, v), w in zip(edge_index.T, weights)
            }
            for (u, v), w in zip(edge_index.T, weights):
                reverse = (int(v), int(u))
                if reverse not in arc_weights:
                    raise ValueError("undirected graphs require a reverse arc for every arc")
                if int(w) != arc_weights[reverse]:
                    raise ValueError("undirected reverse arcs must have the same weight")

        object.__setattr__(self, "edge_index", _as_readonly(edge_index))
        object.__setattr__(self, "edge_weight", _as_readonly(weights))

    @classmethod
    def from_edges(
        cls,
        num_nodes: int,
        edges: Iterable[Sequence[int]],
        weights: float | Sequence[int] | np.ndarray | None = None,
        directed: bool = False,
    ) -> SparseGraph:
        """Build a graph from edges, adding reverse arcs when undirected."""
        edge_list = [(int(u), int(v)) for u, v in edges]
        if not edge_list:
            weight_values: list[int] = []
        elif weights is None:
            weight_values = [1] * len(edge_list)
        else:
            raw = np.asarray(weights)
            if raw.ndim == 0:
                raw = np.full(len(edge_list), raw.item())
            elif raw.shape != (len(edge_list),):
                raise ValueError("one weight is required per input edge")
            weight_values = _positive_integer_weights(raw).tolist()

        arcs: list[tuple[int, int, int]] = []
        for edge, weight in zip(edge_list, weight_values):
            u, v = edge
            arcs.append((u, v, weight))
            if not directed:
                arcs.append((v, u, weight))
        arcs.sort(key=lambda item: (item[0], item[1]))
        edge_index = np.asarray([[u, v] for u, v, _ in arcs], dtype=np.int64).reshape(-1, 2).T
        edge_weight = np.asarray([w for _, _, w in arcs])
        return cls(
            num_nodes=int(num_nodes),
            edge_index=edge_index,
            edge_weight=edge_weight,
            directed=directed,
        )

    @classmethod
    def from_networkx(cls, graph: nx.Graph, weight: str = "weight") -> SparseGraph:
        if set(graph.nodes) != set(range(graph.number_of_nodes())):
            raise ValueError("NetworkX nodes must be labelled 0 .. n-1")
        edges: list[tuple[int, int]] = []
        weights: list[int] = []
        for u, v, data in graph.edges(data=True):
            edges.append((int(u), int(v)))
            weights.append(int(data.get(weight, 1)))
        return cls.from_edges(
            graph.number_of_nodes(), edges, weights, directed=graph.is_directed()
        )

    @cached_property
    def out_csr(self) -> CSR:
        return CSR.from_sorted_arcs(
            self.num_nodes, self.edge_index[0], self.edge_index[1], self.edge_weight
        )

    @property
    def num_arcs(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def num_edges(self) -> int:
        """Unique undirected edges, or directed arcs for a directed graph."""
        return self.num_arcs if self.directed else self.num_arcs // 2

    @property
    def is_empty(self) -> bool:
        return self.num_arcs == 0

    def degree_sequence(self) -> np.ndarray:
        """Out-degree sequence (for undirected graphs, the usual degree)."""
        return np.diff(self.out_csr.indptr)

    def undirected_edge_list(self) -> list[tuple[int, int]]:
        """Structure-level edge list, one entry per undirected edge."""
        if self.directed:
            return [(int(u), int(v)) for u, v in self.edge_index.T]
        return [
            (int(u), int(v))
            for u, v in self.edge_index.T
            if int(u) < int(v)
        ]

    def structure_hash(self) -> str:
        """SHA-256 of node count, directedness, and unweighted structure."""
        payload = {
            "num_nodes": self.num_nodes,
            "directed": self.directed,
            "edges": self.undirected_edge_list(),
        }
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def instance_hash(self, source: int) -> str:
        """SHA-256 including weights and the designated source."""
        payload = {
            "structure_hash": self.structure_hash(),
            "weights": [int(w) for w in self.edge_weight],
            "source": int(source),
        }
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def permuted(self, permutation: Sequence[int] | np.ndarray) -> SparseGraph:
        """Relabel nodes by permutation[old] = new."""
        labels = np.asarray(permutation, dtype=np.int64)
        if labels.shape != (self.num_nodes,):
            raise ValueError("permutation must have one entry per node")
        if not np.array_equal(np.sort(labels), np.arange(self.num_nodes)):
            raise ValueError("permutation must be a bijection on [0, num_nodes)")
        new_edges = labels[self.edge_index]
        return SparseGraph(
            num_nodes=self.num_nodes,
            edge_index=new_edges,
            edge_weight=self.edge_weight,
            directed=self.directed,
        )

    def to_networkx(self, weight: str = "weight") -> nx.Graph:
        graph = nx.DiGraph() if self.directed else nx.Graph()
        graph.add_nodes_from(range(self.num_nodes))
        if self.directed:
            for (u, v), w in zip(self.edge_index.T, self.edge_weight):
                graph.add_edge(int(u), int(v), **{weight: int(w)})
        else:
            for (u, v), w in zip(self.edge_index.T, self.edge_weight):
                if int(u) < int(v):
                    graph.add_edge(int(u), int(v), **{weight: int(w)})
        return graph
