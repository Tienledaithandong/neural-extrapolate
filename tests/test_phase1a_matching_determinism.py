from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import networkx as nx
import numpy as np

from data import phase1a_constructive as constructive

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs" / "phase1a" / "proposed_protocol_v0.4.0.json"


def _protocol() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")))


def _brute_force_cardinality(adjacency: list[list[int]], right_size: int) -> int:
    best = 0

    def search(left: int, used: frozenset[int], count: int) -> None:
        nonlocal best
        if left == len(adjacency):
            best = max(best, count)
            return
        search(left + 1, used, count)
        for right in adjacency[left]:
            if right not in used:
                search(left + 1, used | {right}, count + 1)

    search(0, frozenset(), 0)
    return best


def test_empty_and_incomplete_bipartite_graphs() -> None:
    assert constructive.maximum_bipartite_matching([], {}) == {}
    no_right = constructive.maximum_bipartite_matching(["a", "b"], {"a": [], "b": []})
    assert no_right == {}
    incomplete = constructive.maximum_bipartite_matching(
        ["a", "b"], {"a": ["r0"], "b": ["r0"]}
    )
    assert incomplete == {"a": "r0"}


def test_multiple_maximum_matchings_and_augmenting_path_reassignment() -> None:
    edges = {"b": ["r1", "r0"], "a": ["r0", "r1"]}
    expected = {"a": "r1", "b": "r0"}
    assert constructive.maximum_bipartite_matching(["a", "b"], edges) == expected
    assert constructive.maximum_bipartite_matching(["b", "a"], edges) == expected
    assert constructive.maximum_bipartite_matching(
        ["a", "b"], {"a": ["r1", "r0"], "b": ["r0"]}
    ) == {"a": "r1", "b": "r0"}
    assert constructive.maximum_bipartite_matching(
        ["a", "b", "c"], {"a": ["r0", "r1"], "b": ["r0"], "c": ["r0"]}
    ) == {"a": "r1", "b": "r0"}


def test_randomized_insertion_order_is_stable() -> None:
    left = [f"slot-{index}" for index in range(8)]
    base_edges = {
        slot: [f"class-{index}" for index in range(index % 4, 6)] for index, slot in enumerate(left)
    }
    expected = constructive.maximum_bipartite_matching(left, base_edges)
    rng = np.random.default_rng(7)
    for _ in range(20):
        order = [left[index] for index in rng.permutation(len(left))]
        shuffled: dict[str, list[str]] = {}
        for slot in order:
            rights = list(base_edges[slot])
            rng.shuffle(rights)
            shuffled[slot] = rights
        assert constructive.maximum_bipartite_matching(order, shuffled) == expected


def test_networkx_and_exhaustive_cardinality_oracles() -> None:
    rng = np.random.default_rng(11)
    for _ in range(30):
        left = [f"l{index}" for index in range(int(rng.integers(0, 6)))]
        right = [f"r{index}" for index in range(int(rng.integers(0, 6)))]
        edges = {
            slot: [node for node in right if rng.random() < 0.45] for slot in left
        }
        matched = constructive.maximum_bipartite_matching(left, edges)
        right_index = {node: index for index, node in enumerate(sorted(right))}
        adjacency = [
            [right_index[node] for node in sorted(set(edges[slot]))] for slot in sorted(left)
        ]
        assert len(matched) == _brute_force_cardinality(adjacency, len(right))
        graph = nx.Graph()
        graph.add_nodes_from(left)
        graph.add_nodes_from(right)
        graph.add_edges_from((slot, node) for slot in left for node in edges[slot])
        reference = nx.algorithms.bipartite.maximum_matching(graph, top_nodes=left)
        assert len(matched) == sum(1 for slot in left if slot in reference)


def test_complete_270_slot_matching_is_ordered_and_compatible() -> None:
    protocol = _protocol()
    result = constructive.match_dataset_slots(protocol)
    assert result.required == 270
    assert result.matched == 270
    assert result.complete
    class_keys = [
        (item.graph.directed, item.graph.num_nodes, item.structure_hash)
        for item in result.classes
    ]
    assert class_keys == sorted(class_keys)
    assert len({item.class_id for item in result.classes}) == len(result.classes)
    assert all(item.families == tuple(sorted(item.families)) for item in result.classes)
    assert len({witness.class_id for witness in result.assignments.values()}) == 270
    for slot in result.slots:
        if not slot.deterministic:
            continue
        witness = result.assignments[slot.slot_id]
        repeated = constructive._witness_for(slot, result.classes[witness.class_id])
        assert repeated is not None
        assert (
            repeated.class_id,
            repeated.structure_hash,
            repeated.source,
            repeated.actual_depth,
        ) == (
            witness.class_id,
            witness.structure_hash,
            witness.source,
            witness.actual_depth,
        )
        assert witness.structure_hash == result.classes[witness.class_id].structure_hash
        assert slot.family in result.classes[witness.class_id].families
    shared = [
        item.families for item in result.classes if len(item.families) > 1
    ]
    assert shared
    assert all(families == tuple(sorted(families)) for families in shared)
    assert any("cycle" in families and "tie" in families for families in shared)
