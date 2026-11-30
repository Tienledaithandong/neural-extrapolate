from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from data.phase1a import (
    DatasetAuthorizationError,
    DatasetGenerationError,
    capacity_preflight,
)

PROTOCOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "phase1a"
    / "proposed_protocol_v0.3.0.json"
)


def _protocol() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")))


def _small_protocol() -> dict[str, Any]:
    protocol = _protocol()
    dataset = protocol["dataset"]
    counts = {"tiny": 1, "train": 1, "validation_iid": 1, "development_diagnostic": 1}
    allocations = {
        "tiny": {family: 0 for family in dataset["families"]},
        "train": {family: 0 for family in dataset["families"]},
        "validation_iid": {family: 0 for family in dataset["families"]},
        "development_diagnostic": {family: 0 for family in dataset["families"]},
    }
    for split, count in counts.items():
        dataset[split]["count"] = count
        allocations[split]["path"] = count
    dataset["total_graphs"] = sum(counts.values())
    dataset["family_allocations"] = allocations
    dataset["train"]["min_per_family"] = 0
    dataset["validation_iid"]["min_per_family"] = 0
    dataset["tiny"]["min_families"] = 1
    dataset["tiny"]["min_directed"] = 0
    dataset["tiny"]["min_tie"] = 0
    dataset["tiny"]["min_unreachable"] = 0
    dataset["development_diagnostic"]["min_families"] = 1
    return protocol


def _set_count(protocol: dict[str, Any], split: str, count: int) -> None:
    dataset = protocol["dataset"]
    dataset[split]["count"] = count
    dataset["total_graphs"] = sum(
        int(dataset[name]["count"])
        for name in ("tiny", "train", "validation_iid", "development_diagnostic")
    )


def _set_allocation(protocol: dict[str, Any], split: str, family: str, count: int) -> None:
    allocations = protocol["dataset"]["family_allocations"]
    for name in allocations[split]:
        allocations[split][name] = 0
    allocations[split][family] = count


def test_valid_small_allocation_passes_preflight() -> None:
    evidence = capacity_preflight(_small_protocol())
    assert evidence["status"] == "necessary_checks_passed"
    assert evidence["matching"]["matched_slots"] == evidence["matching"]["required_slots"]
    assert evidence["deterministic_capacity"]["path"]["required_structures"] == 4


def test_impossible_path_quota_is_rejected() -> None:
    protocol = _small_protocol()
    _set_count(protocol, "train", 11)
    _set_allocation(protocol, "train", "path", 11)
    with pytest.raises(DatasetGenerationError, match="train family path needs 11"):
        capacity_preflight(protocol)


def test_impossible_cycle_quota_is_rejected() -> None:
    protocol = _small_protocol()
    _set_count(protocol, "train", 11)
    _set_allocation(protocol, "train", "cycle", 11)
    with pytest.raises(DatasetGenerationError, match="train family cycle needs 11"):
        capacity_preflight(protocol)


def test_grid_tiny_capacity_is_rejected() -> None:
    protocol = _small_protocol()
    _set_count(protocol, "tiny", 4)
    _set_allocation(protocol, "tiny", "grid", 4)
    with pytest.raises(
        DatasetGenerationError, match="tiny family grid needs 4 unique structures"
    ):
        capacity_preflight(protocol)


def test_cross_split_path_over_allocation_is_rejected() -> None:
    protocol = _small_protocol()
    for split, count in (
        ("tiny", 1),
        ("train", 10),
        ("validation_iid", 10),
        ("development_diagnostic", 10),
    ):
        _set_count(protocol, split, count)
        _set_allocation(protocol, split, "path", count)
    with pytest.raises(DatasetGenerationError, match="simultaneous deterministic capacity"):
        capacity_preflight(protocol)


def test_shared_4_cycle_cannot_fill_three_family_slots() -> None:
    protocol = _small_protocol()
    dataset = protocol["dataset"]
    _set_count(protocol, "tiny", 3)
    for split in ("train", "validation_iid", "development_diagnostic"):
        _set_count(protocol, split, 0)
    for split in ("train", "validation_iid", "development_diagnostic"):
        _set_allocation(protocol, split, "path", 0)
    tiny = dataset["family_allocations"]["tiny"]
    for family in tiny:
        tiny[family] = 0
    tiny["cycle"] = 1
    tiny["grid"] = 1
    tiny["tie"] = 1
    dataset["tiny"]["min_families"] = 3
    dataset["tiny"]["n_min"] = 4
    dataset["tiny"]["n_max"] = 4
    dataset["development_diagnostic"]["min_families"] = 0
    with pytest.raises(DatasetGenerationError, match="simultaneous deterministic capacity"):
        capacity_preflight(protocol)


def test_source_depth_incompatibility_is_rejected() -> None:
    protocol = _small_protocol()
    protocol["dataset"]["tiny"]["n_min"] = 8
    protocol["dataset"]["tiny"]["n_max"] = 8
    protocol["dataset"]["tiny"]["depth_min"] = 9
    protocol["dataset"]["tiny"]["depth_max"] = 16
    with pytest.raises(
        DatasetGenerationError,
        match="tiny family path has no structure compatible",
    ):
        capacity_preflight(protocol)


def test_incorrect_allocation_total_is_rejected() -> None:
    protocol = _small_protocol()
    protocol["dataset"]["family_allocations"]["train"]["path"] = 0
    with pytest.raises(DatasetGenerationError, match=r"family_allocations\[train\] totals 0"):
        capacity_preflight(protocol)


def test_preflight_is_deterministic() -> None:
    first = capacity_preflight(_small_protocol())
    second = capacity_preflight(_small_protocol())
    assert first == second


def test_v020_protocol_is_infeasible_under_the_same_preflight() -> None:
    protocol = cast(
        dict[str, Any],
        json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "configs"
                / "phase1a"
                / "proposed_protocol.json"
            ).read_text(encoding="utf-8")
        ),
    )
    with pytest.raises(
        DatasetGenerationError, match="train family path needs 18 unique structures"
    ):
        capacity_preflight(protocol)


def test_v030_protocol_preflight_passes() -> None:
    protocol = _protocol()
    evidence = capacity_preflight(protocol)
    assert evidence["status"] == "necessary_checks_passed"
    assert evidence["counts"] == {
        "tiny": 12,
        "train": 240,
        "validation_iid": 120,
        "development_diagnostic": 120,
    }
    assert evidence["matching"]["required_slots"] == 270
    assert evidence["matching"]["matched_slots"] == 270
    assert evidence["shared_deterministic_structures"] == {
        "cycle|grid": 1,
        "cycle|tie": 1,
        "grid|tie": 1,
    }


def test_preflight_does_not_bypass_authorization() -> None:
    protocol = _protocol()
    with pytest.raises(DatasetAuthorizationError):
        from data.phase1a import validate_authorization

        validate_authorization(protocol, "not-the-protocol-hash", None, fixture=False)
