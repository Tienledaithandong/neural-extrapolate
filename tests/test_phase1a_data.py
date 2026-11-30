from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from algorithms.bfs import run_bfs
from data.phase1a import (
    DatasetAuthorizationError,
    DatasetGenerationError,
    _family_allocation,
    derive_seed,
    generate_dataset,
    validate_authorization,
)


def fixture_protocol() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "configs" / "phase1a" / "proposed_protocol.json"
    protocol = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    dataset = protocol["dataset"]
    dataset["tiny"]["count"] = 3
    dataset["train"]["count"] = 6
    dataset["validation_iid"]["count"] = 2
    dataset["development_diagnostic"]["count"] = 2
    dataset["total_graphs"] = 13
    dataset["internal_tune"]["count"] = 2
    dataset["tiny"]["min_families"] = 1
    dataset["development_diagnostic"]["min_families"] = 1
    dataset["train"]["min_per_family"] = 0
    dataset["validation_iid"]["min_per_family"] = 0
    return protocol


def test_formal_tiny_family_allocation_meets_structural_quotas() -> None:
    path = Path(__file__).resolve().parents[1] / "configs" / "phase1a" / "proposed_protocol.json"
    protocol = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    allocation = _family_allocation(protocol, "tiny", 12)
    assert sum(allocation.values()) == 12
    assert allocation["directed_dag"] >= 2
    assert allocation["tie"] >= 2
    assert allocation["disconnected"] >= 2
    assert allocation["isolated"] >= 2


def test_fixture_dataset_contract_and_targets() -> None:
    protocol = fixture_protocol()
    bundle = generate_dataset(
        protocol, "unused", protocol_hash="fixture", fixture=True, write=False
    )
    assert len(bundle.instances) == 13
    assert sum(1 for item in bundle.instances if item.split == "tiny") == 3
    assert sum(1 for item in bundle.instances if item.role == "internal_tune") == 2
    assert bundle.manifest["audits"]["exact_duplicate_instance_count"] == 0
    assert bundle.manifest["audits"]["isomorphic_groups"] == []
    assert bundle.manifest["isolation"]["ood_generated"] is False
    assert bundle.manifest["isolation"]["ood_opened"] is False
    tiny_zero = [
        item
        for item in bundle.instances
        if item.split == "tiny" and item.actual_depth == 0
    ]
    assert len(tiny_zero) == 1
    assert tiny_zero[0].graph.degree_sequence()[tiny_zero[0].source] == 0
    for index, item in enumerate(bundle.instances):
        oracle = run_bfs(item.graph, item.source)
        n = item.graph.num_nodes
        expected_first = np.where(np.isfinite(oracle.distances), oracle.distances, -1).astype(np.int64)
        assert np.array_equal(bundle.targets["first_reach"][index, :n], expected_first)
        assert np.array_equal(bundle.targets["reachable"][index, :n], oracle.reachable)
        visited = bundle.targets["visited"][index, : n + 1, :n]
        for step in range(n + 1):
            expected = np.isfinite(oracle.distances) & (oracle.distances <= step)
            assert np.array_equal(visited[step], expected)


def test_fixture_generation_is_deterministic() -> None:
    protocol = fixture_protocol()
    first = generate_dataset(
        protocol, "unused", protocol_hash="fixture", fixture=True, write=False
    )
    second = generate_dataset(
        protocol, "unused", protocol_hash="fixture", fixture=True, write=False
    )
    assert first.manifest["content_sha256"] == second.manifest["content_sha256"]
    for key in first.targets:
        assert np.array_equal(first.targets[key], second.targets[key])


def test_fixture_artifact_writes_and_does_not_overwrite(tmp_path: Path) -> None:
    protocol = fixture_protocol()
    bundle = generate_dataset(
        protocol, tmp_path, protocol_hash="fixture", fixture=True, write=True
    )
    assert (tmp_path / "inputs.npz").exists()
    assert (tmp_path / "targets.npz").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["inputs.npz"]
    assert manifest["content_sha256"] == bundle.manifest["content_sha256"]
    with pytest.raises(FileExistsError):
        generate_dataset(protocol, tmp_path, protocol_hash="fixture", fixture=True, write=True)


def test_formal_build_without_authorization_is_refused() -> None:
    protocol = fixture_protocol()
    with pytest.raises(DatasetAuthorizationError):
        validate_authorization(protocol, "abc", None, fixture=False)
    authorization = {
        "protocol_sha256": "wrong",
        "human_approved": True,
        "execution_approval_recorded": True,
        "stages": ["dataset_generation"],
        "dataset_generation": True,
        "ood_generation": False,
        "approved_by": "test",
    }
    with pytest.raises(DatasetAuthorizationError):
        validate_authorization(protocol, "abc", authorization, fixture=False)


def test_ood_authorization_and_reserved_seed_are_refused() -> None:
    protocol = fixture_protocol()
    authorization = {
        "protocol_sha256": "abc",
        "human_approved": True,
        "execution_approval_recorded": True,
        "stages": ["dataset_generation"],
        "dataset_generation": True,
        "ood_generation": True,
        "approved_by": "test",
    }
    with pytest.raises(DatasetAuthorizationError):
        validate_authorization(protocol, "abc", authorization, fixture=False)
    with pytest.raises(ValueError):
        derive_seed(20261133, "train", 0)
    with pytest.raises(ValueError):
        derive_seed(20261131, "ood", 0)


def test_fixture_size_cap_is_enforced() -> None:
    protocol = fixture_protocol()
    protocol["dataset"]["tiny"]["count"] = 25
    protocol["dataset"]["total_graphs"] = 35
    with pytest.raises(DatasetGenerationError):
        generate_dataset(protocol, "unused", protocol_hash="fixture", fixture=True, write=False)
