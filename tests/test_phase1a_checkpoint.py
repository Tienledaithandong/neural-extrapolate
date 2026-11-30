from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from data.phase1a import generate_dataset
from evaluation.phase1a_checkpoint import (
    EvaluationAuthorizationError,
    evaluate_split,
    load_model_checkpoint,
    run_evaluation,
    validate_evaluation_authorization,
)
from models.bfs_mpnn_gru import BFSMPNNGru
from training.phase1a import Phase1ADataset


def _fixture_protocol() -> dict[str, Any]:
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


def _fixture_dataset() -> tuple[dict[str, Any], Phase1ADataset]:
    protocol = _fixture_protocol()
    bundle = generate_dataset(
        protocol, "unused", protocol_hash="fixture", fixture=True, write=False
    )
    dataset = Phase1ADataset(inputs=bundle.inputs, targets=bundle.targets, manifest=bundle.manifest)
    return protocol, dataset


def _authorization(protocol_hash: str = "fixture") -> dict[str, Any]:
    return {
        "protocol_sha256": protocol_hash,
        "human_approved": True,
        "execution_approval_recorded": True,
        "dataset_access": True,
        "evaluation": True,
        "ood_evaluation": False,
        "gpu_authorized": False,
        "approved_splits": ["tiny", "validation_iid"],
        "approved_stages": ["evaluation"],
        "approved_seeds": [42, 43, 44],
        "dataset_content_sha256": "fixture",
    }


def test_evaluate_split_separates_raw_and_corrected_representations() -> None:
    _, dataset = _fixture_dataset()
    model = BFSMPNNGru()
    result = evaluate_split(
        model, dataset, "tiny", seed=42, checkpoint_step=17, device=torch.device("cpu")
    )
    assert result.graphs == 3
    assert result.seed == 42
    assert result.checkpoint_step == 17
    assert 0.0 <= result.g7_graph_exact_first_reach <= 1.0
    assert result.oracle_correction_count >= 0
    assert result.autonomous_correction_count >= 0
    payload = result.as_dict()
    assert isinstance(payload, dict)
    assert payload["g6_criterion_met"] is False
    assert payload["g7_criterion_met"] is False


def test_evaluation_authorization_requires_explicit_scope() -> None:
    protocol, _ = _fixture_dataset()
    validate_evaluation_authorization(
        protocol, "fixture", _authorization(), split="tiny", seed=42
    )
    bad = _authorization()
    bad["ood_evaluation"] = True
    with pytest.raises(EvaluationAuthorizationError):
        validate_evaluation_authorization(
            protocol, "fixture", bad, split="tiny", seed=42
        )
    with pytest.raises(EvaluationAuthorizationError):
        validate_evaluation_authorization(
            protocol, "fixture", _authorization(), split="development_diagnostic", seed=42
        )
    with pytest.raises(EvaluationAuthorizationError):
        validate_evaluation_authorization(
            protocol, "fixture", _authorization(), split="tiny", seed=99
        )
    missing_seeds = _authorization()
    missing_seeds.pop("approved_seeds")
    with pytest.raises(EvaluationAuthorizationError):
        validate_evaluation_authorization(
            protocol, "fixture", missing_seeds, split="tiny", seed=42
        )


def test_checkpoint_roundtrip_preserves_hard_states(tmp_path: Path) -> None:
    _, dataset = _fixture_dataset()
    model = BFSMPNNGru()
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "step": 23}, path)
    restored, step = load_model_checkpoint(path)
    assert step == 23
    original = evaluate_split(
        model, dataset, "tiny", seed=42, checkpoint_step=23, device=torch.device("cpu")
    )
    loaded = evaluate_split(
        restored, dataset, "tiny", seed=42, checkpoint_step=23, device=torch.device("cpu")
    )
    assert loaded.g7_graphs_exact == original.g7_graphs_exact
    assert loaded.g6_raw_balanced_accuracy == pytest.approx(original.g6_raw_balanced_accuracy)
    assert loaded.oracle_correction_count == original.oracle_correction_count


def test_run_evaluation_refuses_gpu_without_authorization(tmp_path: Path) -> None:
    protocol = _fixture_protocol()
    bundle = generate_dataset(
        protocol, tmp_path / "fixture-dataset", protocol_hash="fixture", fixture=True, write=True
    )
    model = BFSMPNNGru()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "step": 0,
            "protocol_sha256": "fixture",
            "dataset_manifest_sha256": bundle.manifest["content_sha256"],
        },
        checkpoint,
    )
    authorization = _authorization()
    authorization["dataset_content_sha256"] = bundle.manifest["content_sha256"]
    with pytest.raises(ValueError):
        load_model_checkpoint(checkpoint, expected_protocol_sha256="wrong")
    with pytest.raises(EvaluationAuthorizationError):
        run_evaluation(
            protocol,
            "fixture",
            authorization,
            dataset_dir=tmp_path / "fixture-dataset",
            checkpoint_path=checkpoint,
            split="tiny",
            seed=42,
            device_name="cuda",
        )
    result = run_evaluation(
        protocol,
        "fixture",
        authorization,
        dataset_dir=tmp_path / "fixture-dataset",
        checkpoint_path=checkpoint,
        split="tiny",
        seed=42,
        device_name="cpu",
    )
    assert result.graphs == 3
