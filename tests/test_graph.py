from __future__ import annotations

import numpy as np
import pytest

from algorithms.graph import CSR, SparseGraph


def test_from_edges_undirected_roundtrip() -> None:
    graph = SparseGraph.from_edges(4, [(0, 1), (1, 2), (2, 3)], weights=[2, 3, 4])
    assert graph.num_nodes == 4
    assert graph.num_arcs == 6
    assert graph.num_edges == 3
    assert graph.directed is False
    assert graph.out_csr.neighbors(1).tolist() == [0, 2]
    assert graph.out_csr.neighbor_weights(1).tolist() == [2, 3]
    restored = graph.to_networkx()
    assert restored.number_of_nodes() == 4
    assert restored.number_of_edges() == 3
    assert all(restored[u][v]["weight"] > 0 for u, v in restored.edges)


def test_arrays_are_read_only() -> None:
    graph = SparseGraph.from_edges(3, [(0, 1), (1, 2)], weights=[1, 1])
    with pytest.raises(ValueError):
        graph.edge_index[0, 0] = 99
    with pytest.raises(ValueError):
        graph.out_csr.indptr[0] = 99


def test_directed_graph_does_not_add_reverse_arc() -> None:
    graph = SparseGraph.from_edges(3, [(0, 1), (1, 2)], weights=[1, 1], directed=True)
    assert graph.num_arcs == 2
    assert graph.out_csr.neighbors(1).tolist() == [2]
    assert graph.out_csr.neighbors(2).tolist() == []


def test_undirected_reverse_arc_must_have_same_weight() -> None:
    with pytest.raises(ValueError, match="same weight"):
        SparseGraph(
            num_nodes=2,
            edge_index=np.array([[0, 1], [1, 0]], dtype=np.int64),
            edge_weight=np.array([1, 2], dtype=np.int64),
            directed=False,
        )


def test_rejects_self_loops_duplicates_and_bad_weights() -> None:
    with pytest.raises(ValueError, match="self-loop"):
        SparseGraph.from_edges(2, [(0, 0)], weights=[1])
    with pytest.raises(ValueError, match="duplicate"):
        SparseGraph.from_edges(2, [(0, 1), (0, 1)], weights=[1, 2])
    with pytest.raises(ValueError, match="positive"):
        SparseGraph.from_edges(2, [(0, 1)], weights=[0])
    with pytest.raises(ValueError, match="integer"):
        SparseGraph.from_edges(2, [(0, 1)], weights=[1.5])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="booleans"):
        SparseGraph.from_edges(2, [(0, 1)], weights=[True])


def test_structure_and_instance_hash_are_stable_and_label_dependent() -> None:
    first = SparseGraph.from_edges(3, [(0, 1), (1, 2)], weights=[2, 3])
    permuted = first.permuted([2, 0, 1])
    # These hashes identify labelled instances. They are not an isomorphism
    # canonical form; structural-isomorphism audit is separate.
    assert first.structure_hash() == first.structure_hash()
    assert first.structure_hash() != permuted.structure_hash()
    assert first.instance_hash(0) == first.instance_hash(0)
    assert first.instance_hash(0) != first.instance_hash(1)


def test_csr_rejects_nothing_but_preserves_sorted_neighbours() -> None:
    csr = CSR.from_sorted_arcs(
        3,
        np.array([0, 0, 1], dtype=np.int64),
        np.array([1, 2, 2], dtype=np.int64),
        np.array([1, 2, 3], dtype=np.int64),
    )
    assert csr.indptr.tolist() == [0, 2, 3, 3]
    assert csr.neighbors(0).tolist() == [1, 2]
    assert csr.neighbor_weights(0).tolist() == [1, 2]
