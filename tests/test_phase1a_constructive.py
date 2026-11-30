from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from data import phase1a
from data import phase1a_constructive as constructive

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs" / "phase1a" / "proposed_protocol_v0.4.0.json"


def _base_protocol() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")))


def _small_protocol(
    *,
    tiny_families: tuple[str, ...] = ("path",),
    tiny_alloc: dict[str, int] | None = None,
    tiny_count: int = 1,
    tiny_n: tuple[int, int] = (4, 8),
    tiny_depth: tuple[int, int] = (1, 4),
    tiny_zero: int = 0,
    exact: dict[str, dict[str, list[int]]] | None = None,
    train_families: tuple[str, ...] = (),
    train_alloc: dict[str, int] | None = None,
    train_count: int = 0,
    tune: int = 0,
) -> dict[str, Any]:
    protocol = _base_protocol()
    dataset = protocol["dataset"]
    counts = {
        "tiny": tiny_count,
        "train": train_count,
        "validation_iid": 0,
        "development_diagnostic": 0,
    }
    for split, count in counts.items():
        dataset[split]["count"] = count
    dataset["total_graphs"] = sum(counts.values())
    dataset["slot_depth_requirements"] = exact or {}
    dataset["internal_tune"]["count"] = tune
    tiny = dataset["tiny"]
    tiny["n_min"], tiny["n_max"] = tiny_n
    tiny["depth_min"], tiny["depth_max"] = tiny_depth
    tiny["depth_zero_exception"] = tiny_zero
    tiny["families"] = list(tiny_families)
    if train_families:
        dataset["train"]["families"] = list(train_families)
    allocations: dict[str, dict[str, int]] = {}
    for split in phase1a.SPLIT_NAMES:
        families = dataset[split].get("families", dataset["families"])
        allocations[split] = {name: 0 for name in dataset["families"]}
        if split == "tiny":
            selected = tiny_alloc or {name: 1 for name in tiny_families}
        elif split == "train":
            selected = train_alloc or {name: 1 for name in train_families}
        else:
            selected = {}
        for name, value in selected.items():
            if name not in families:
                raise AssertionError(f"{name} is not a {split} family")
            allocations[split][name] = int(value)
    dataset["family_allocations"] = allocations
    return protocol


def _paths(n: int) -> SparseGraph:
    return SparseGraph.from_edges(n, [(i, i + 1) for i in range(n - 1)])


def test_aggregate_matching_succeeds_but_exact_depth_fails() -> None:
    interval = _small_protocol(tiny_families=("path",), tiny_n=(4, 8), tiny_depth=(2, 4))
    interval_result = constructive.match_dataset_slots(interval, fixture=True)
    assert interval_result.complete
    exact = _small_protocol(
        tiny_families=("path",),
        tiny_n=(4, 8),
        tiny_depth=(1, 4),
        exact={"tiny": {"path": [1]}},
    )
    exact_result = constructive.match_dataset_slots(exact, fixture=True)
    assert not exact_result.complete
    assert exact_result.unmatched == ("phase1a-tiny-0000-path",)
    assert exact_result.candidate_counts["phase1a-tiny-0000-path"] == 0


def test_complete_target_specific_matching_and_grid_depth_12() -> None:
    protocol = _base_protocol()
    preflight = phase1a.capacity_preflight(protocol)
    assert preflight["status"] == "target_specific_matching_passed"
    assert preflight["matching"]["matched_slots"] == 270
    assert preflight["matching"]["required_slots"] == 270
    assert preflight["matching"]["unmatched_slots"] == []
    assert preflight["slot_counts"] == {
        "total": 492,
        "deterministic": 270,
        "stochastic": 222,
    }
    grid12 = [
        item for item in preflight["exact_slot_witnesses"] if item["required_depth"] == 12
    ]
    assert len(grid12) == 1
    assert grid12[0]["slot_id"].endswith("-grid")
    assert grid12[0]["num_nodes"] == 24
    assigned = [item["class_id"] for item in preflight["matching"]["assignments"]]
    assert len(assigned) == len(set(assigned)) == 270


def test_matching_materializes_recorded_witness(tmp_path: Path) -> None:
    protocol = _small_protocol(
        tiny_families=("path", "cycle", "grid"),
        tiny_count=3,
        tiny_depth=(1, 4),
    )
    matching = constructive.match_dataset_slots(protocol, fixture=True)
    assert matching.complete
    bundle = phase1a.generate_dataset(
        protocol,
        tmp_path / "d0",
        protocol_hash="0" * 64,
        fixture=True,
        milestone="D0",
    )
    by_id = {item.graph_id: item for item in bundle.instances}
    for slot_id, witness in matching.assignments.items():
        instance = by_id[slot_id]
        assert instance.structure_hash == witness.structure_hash
        assert instance.source == witness.source
        assert instance.actual_depth == witness.actual_depth
        assert instance.target_depth == instance.actual_depth


def test_cross_family_collisions_are_not_double_counted() -> None:
    protocol = _small_protocol(
        tiny_families=("cycle", "grid", "tie"),
        tiny_count=3,
        tiny_n=(4, 4),
        tiny_depth=(2, 2),
        exact={"tiny": {"cycle": [2], "grid": [2], "tie": [2]}},
    )
    result = constructive.match_dataset_slots(protocol, fixture=True)
    assert result.required == 3
    assert result.matched == 1
    assert len(result.unmatched) == 2
    assert len({witness.class_id for witness in result.assignments.values()}) == 1


def test_source_aware_slot_keeps_source_agnostic_uniqueness() -> None:
    protocol = _small_protocol(
        tiny_families=("disconnected",),
        tiny_count=1,
        tiny_n=(4, 8),
        tiny_depth=(1, 4),
        tiny_alloc={"disconnected": 1},
    )
    result = constructive.match_dataset_slots(protocol, fixture=True)
    assert result.complete
    witness = next(iter(result.assignments.values()))
    assert not bool(run_bfs(witness.graph, witness.source).reachable.all())
    assert len({item.class_id for item in result.assignments.values()}) == 1


def test_reserved_deterministic_structure_blocks_stochastic_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = _small_protocol(
        tiny_families=("path", "tree"),
        tiny_count=2,
        tiny_n=(4, 4),
        tiny_depth=(2, 4),
        tiny_alloc={"path": 1, "tree": 1},
    )
    matching = constructive.match_dataset_slots(protocol, fixture=True)
    assert matching.complete
    original = phase1a._make_graph
    tree_calls = {"count": 0}

    def fake_make_graph(
        family: str,
        n: int,
        target: int,
        rng: np.random.Generator,
        params: dict[str, Any] | None = None,
    ) -> SparseGraph | None:
        if family == "tree":
            tree_calls["count"] += 1
            if tree_calls["count"] == 1:
                return _paths(n)
            return SparseGraph.from_edges(n, [(0, node) for node in range(1, n)])
        return original(family, n, target, rng, params=params)

    monkeypatch.setattr(phase1a, "_make_graph", fake_make_graph)
    monkeypatch.setattr(phase1a, "_pick_n", lambda *args, **kwargs: 4)
    built = constructive.materialize_constructive_instances(
        protocol,
        milestone="D0",
        fixture=True,
        matching=matching,
    )
    tree = next(item for item in built.instances if item.family == "tree")
    assert tree.graph.num_nodes == 4
    assert built.rejections
    assert built.rejections[0]["reason_counts"]["exact_structure_duplicate"] == 1
    assert built.rejections[0]["reserved_collisions"] == 1


def test_deterministic_regeneration_is_byte_stable(tmp_path: Path) -> None:
    protocol = _small_protocol(
        tiny_families=("path", "cycle", "grid"),
        tiny_count=3,
    )
    timestamp = "2026-12-01T00:00:00Z"
    first = phase1a.generate_dataset(
        protocol,
        tmp_path / "first",
        protocol_hash="0" * 64,
        fixture=True,
        milestone="D0",
        generated_at=timestamp,
    )
    second = phase1a.generate_dataset(
        protocol,
        tmp_path / "second",
        protocol_hash="0" * 64,
        fixture=True,
        milestone="D0",
        generated_at=timestamp,
    )
    assert first.manifest["content_sha256"] == second.manifest["content_sha256"]
    assert first.manifest["slot_spec_sha256"] == second.manifest["slot_spec_sha256"]
    assert first.manifest["files"] == second.manifest["files"]
    for key in first.inputs:
        assert np.array_equal(first.inputs[key], second.inputs[key])
    for key in first.targets:
        assert np.array_equal(first.targets[key], second.targets[key])
    assert [item.instance_hash for item in first.instances] == [
        item.instance_hash for item in second.instances
    ]
    prior = constructive.load_prior_structures(tmp_path / "first" / "inputs.npz")
    assert len(prior) == len(first.instances)
    assert sorted(graph.structure_hash() for graph in prior) == sorted(
        item.structure_hash for item in first.instances
    )


def test_explicit_infeasibility_has_slot_diagnostics() -> None:
    protocol = _small_protocol(
        tiny_families=("path",),
        tiny_n=(4, 8),
        tiny_depth=(1, 4),
        exact={"tiny": {"path": [1]}},
    )
    result = constructive.match_dataset_slots(protocol, fixture=True)
    with pytest.raises(phase1a.DatasetGenerationError) as error:
        constructive.require_complete_matching(result)
    detail = json.loads(str(error.value))
    assert detail["status"] == "target_specific_matching_infeasible"
    assert detail["unmatched_detail"][0]["slot_id"] == "phase1a-tiny-0000-path"
    assert detail["unmatched_detail"][0]["candidate_count"] == 0
    assert detail["family_required"] == {"path": 1}
    assert detail["family_matched"] == {}


def test_staged_milestones_select_disjoint_slot_sets() -> None:
    protocol = _small_protocol(
        tiny_families=("path",),
        tiny_count=1,
        train_families=("path", "cycle"),
        train_alloc={"path": 1, "cycle": 1},
        train_count=2,
        tune=0,
    )
    d0 = constructive.materialize_constructive_instances(
        protocol, milestone="D0", fixture=True
    )
    d1 = constructive.materialize_constructive_instances(
        protocol, milestone="D1", fixture=True
    )
    assert {item.split for item in d0.instances} == {"tiny"}
    assert {item.split for item in d1.instances} == {"train"}
    assert len(d0.instances) == 1
    assert len(d1.instances) == 2
    assert constructive.milestone_splits("D2") == ("development_diagnostic",)
    assert constructive.milestone_splits("D3") == phase1a.SPLIT_NAMES
    assert constructive.MILESTONE_REQUIRES["D1"] == ("D0",)


def test_formal_authorization_and_ood_remain_closed(tmp_path: Path) -> None:
    protocol = _base_protocol()
    with pytest.raises(phase1a.DatasetAuthorizationError):
        phase1a.generate_dataset(
            protocol,
            tmp_path / "formal",
            protocol_hash="0" * 64,
        )
    with pytest.raises(ValueError):
        phase1a.derive_seed(20261131, "ood", 0)
    assert protocol["authorization"]["dataset_generation"] is False
    assert protocol["authorization"]["ood_generation"] is False


def test_exact_depth_slot_order_is_completed_by_matching() -> None:
    protocol = _small_protocol(
        tiny_families=("grid", "cycle"),
        tiny_count=2,
        tiny_n=(4, 6),
        tiny_depth=(2, 3),
        exact={"tiny": {"cycle": [3]}},
        tiny_alloc={"grid": 1, "cycle": 1},
    )
    result = constructive.match_dataset_slots(protocol, fixture=True)
    assert result.complete
    grid = result.assignments["phase1a-tiny-0000-grid"]
    cycle = result.assignments["phase1a-tiny-0001-cycle"]
    assert grid.class_id != cycle.class_id
    assert cycle.graph.num_nodes == 6
    assert grid.graph.num_nodes == 4
    assert grid.actual_depth == 2
    assert cycle.actual_depth == 3


def test_adversarial_greedy_order_is_solved_by_matching() -> None:
    left = ("s0", "s1", "s2")
    edges = {
        "s0": ("c0", "c1"),
        "s1": ("c0",),
        "s2": ("c1", "c2"),
    }
    greedy: dict[str, str] = {}
    for slot_id in left:
        for candidate in edges[slot_id]:
            if candidate not in greedy.values():
                greedy[slot_id] = candidate
                break
    assert len(greedy) == 2
    maximum = constructive.maximum_bipartite_matching(left, edges)
    assert len(maximum) == 3
    assert maximum["s1"] == "c0"
    assert maximum["s2"] == "c2"


def test_slot_spec_is_deterministic_and_ids_are_unique() -> None:
    protocol = _small_protocol(
        tiny_families=("path", "cycle", "grid"),
        tiny_count=3,
        exact={"tiny": {"grid": [2]}},
    )
    first = constructive.build_slot_spec(protocol, fixture=True)
    second = constructive.build_slot_spec(protocol, fixture=True)
    assert [slot.as_dict() for slot in first] == [slot.as_dict() for slot in second]
    assert len({slot.slot_id for slot in first}) == len(first)
    assert constructive.slot_spec_sha256(protocol, fixture=True) == constructive.slot_spec_sha256(
        protocol, fixture=True
    )
    grid = next(slot for slot in first if slot.family == "grid")
    assert grid.exact_depths == (2,)


def test_unmatched_families_do_not_fall_back_to_aggregate_intervals() -> None:
    protocol = _small_protocol(
        tiny_families=("path",),
        tiny_count=1,
        tiny_n=(4, 8),
        tiny_depth=(1, 4),
        exact={"tiny": {"path": [1]}},
    )
    with pytest.raises(phase1a.DatasetGenerationError) as error:
        phase1a.capacity_preflight(protocol, fixture=True)
    detail = json.loads(str(error.value))
    assert detail["status"] == "target_specific_matching_infeasible"
    assert detail["unmatched_detail"][0]["exact_depths"] == [1]

