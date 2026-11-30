from __future__ import annotations

from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

from data.generators import generate_pilot_instances, load_protocol

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs" / "phase0_protocol.json"


def test_pilot_spec_is_exactly_the_frozen_set() -> None:
    protocol = load_protocol(PROTOCOL)
    instances = generate_pilot_instances(protocol)
    assert len(instances) == protocol["pilot"]["expected_instances"] == 38
    counts = Counter(item.family for item in instances)
    assert counts == {
        "path": 4,
        "cycle": 4,
        "tree": 4,
        "grid": 4,
        "erdos_renyi": 4,
        "barabasi_albert": 4,
        "watts_strogatz": 4,
        "disconnected": 3,
        "isolated": 2,
        "tie": 2,
        "directed_dag": 3,
    }
    assert len({item.instance_id for item in instances}) == 38


def test_generated_graphs_are_sparse_valid_and_deterministic() -> None:
    protocol = load_protocol(PROTOCOL)
    first = generate_pilot_instances(protocol)
    second = generate_pilot_instances(protocol)
    for a, b in zip(first, second):
        assert a.instance_id == b.instance_id
        assert a.structure_hash == b.structure_hash
        assert a.instance_hash == b.instance_hash
        assert a.graph.num_nodes == b.graph.num_nodes
        assert np.array_equal(a.graph.edge_index, b.graph.edge_index)
        assert np.array_equal(a.graph.edge_weight, b.graph.edge_weight)
        assert 0 <= a.source < a.graph.num_nodes
        assert a.graph.num_nodes <= protocol["pilot"]["max_nodes"]
        assert a.graph.edge_weight.min() >= 1
        assert a.graph.edge_weight.max() <= protocol["pilot"]["max_weight"]
        if not a.graph.directed:
            assert a.graph.num_arcs % 2 == 0
            assert a.graph.to_networkx().number_of_edges() == a.graph.num_edges


def test_family_specific_invariants() -> None:
    protocol = load_protocol(PROTOCOL)
    instances = {item.instance_id: item for item in generate_pilot_instances(protocol)}
    for item in instances.values():
        if item.family == "path":
            assert nx.is_connected(item.graph.to_networkx())
            assert sorted(dict(item.graph.to_networkx().degree()).values()) == [1, 1] + [2] * (item.graph.num_nodes - 2)
        elif item.family == "tree":
            assert nx.is_tree(item.graph.to_networkx())
        elif item.family == "grid":
            assert nx.is_connected(item.graph.to_networkx())
        elif item.family == "disconnected":
            assert nx.number_connected_components(item.graph.to_networkx()) == 2
        elif item.family == "isolated":
            assert nx.number_connected_components(item.graph.to_networkx()) == 2
            assert item.graph.degree_sequence()[-1] == 0
        elif item.family == "directed_dag":
            nx_graph = item.graph.to_networkx()
            assert nx.is_directed_acyclic_graph(nx_graph)
            reachable = nx.single_source_shortest_path_length(nx_graph, item.source)
            assert len(reachable) == item.graph.num_nodes
        elif item.family == "tie":
            assert item.graph.num_nodes in (6, 8)
