from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from data.phase1a import generate_dataset
from training.phase1a import (
    Phase1ADataset,
    TrainingAuthorizationError,
    make_graph_batch,
    train,
    validate_training_authorization,
)


def _protocol() -> dict[str, Any]:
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


def _authorization(content_hash: str) -> dict[str, Any]:
    return {
        "protocol_sha256": "fixture-hash",
        "dataset_manifest_sha256": content_hash,
        "human_approved": True,
        "execution_approval_recorded": True,
        "training": True,
        "dataset_access": True,
        "ood_generation": False,
        "ood_evaluation": False,
        "gpu_authorized": False,
        "stages": ["training"],
        "approved_stages": ["tiny-overfit"],
        "approved_seeds": [42],
        "authorized_runs": 1,
    }


def test_training_authorization_is_fail_closed() -> None:
    protocol = _protocol()
    authorization = _authorization("dataset-hash")
    validate_training_authorization(
        protocol,
        "fixture-hash",
        authorization,
        stage="tiny-overfit",
        seed=42,
        dataset_manifest_sha256="dataset-hash",
    )
    with pytest.raises(TrainingAuthorizationError):
        validate_training_authorization(
            protocol, "fixture-hash", None, stage="tiny-overfit", seed=42
        )
    with pytest.raises(TrainingAuthorizationError):
        validate_training_authorization(
            protocol,
            "wrong",
            authorization,
            stage="tiny-overfit",
            seed=42,
        )
    with pytest.raises(TrainingAuthorizationError):
        validate_training_authorization(
            protocol,
            "fixture-hash",
            authorization,
            stage="tiny-overfit",
            seed=43,
        )
    bad_ood = dict(authorization)
    bad_ood["ood_evaluation"] = True
    with pytest.raises(TrainingAuthorizationError):
        validate_training_authorization(
            protocol,
            "fixture-hash",
            bad_ood,
            stage="tiny-overfit",
            seed=42,
        )


def test_dataset_load_and_batch_alignment(tmp_path: Path) -> None:
    protocol = _protocol()
    bundle = generate_dataset(
        protocol, tmp_path, protocol_hash="fixture-hash", fixture=True, write=True
    )
    dataset = Phase1ADataset.load(tmp_path, protocol_sha256="fixture-hash")
    assert dataset.manifest["content_sha256"] == bundle.manifest["content_sha256"]
    indices = dataset.indices("tiny")
    batch = make_graph_batch(dataset, indices, device=torch.device("cpu"))
    assert batch.visited.shape[1] == int(dataset.inputs["num_nodes"][indices].max()) + 1
    assert batch.node_mask.dtype == torch.bool
    with pytest.raises(ValueError):
        Phase1ADataset.load(tmp_path, protocol_sha256="wrong")


def test_train_refuses_before_creating_an_output_or_optimizer(tmp_path: Path) -> None:
    protocol = _protocol()
    bundle = generate_dataset(
        protocol, tmp_path, protocol_hash="fixture-hash", fixture=True, write=True
    )
    dataset = Phase1ADataset.load(tmp_path, protocol_sha256="fixture-hash")
    output = tmp_path / "run"
    with pytest.raises(TrainingAuthorizationError):
        train(
            protocol,
            "fixture-hash",
            dataset,
            None,
            stage="tiny-overfit",
            seed=42,
            device_name="cpu",
            output_dir=output,
        )
    assert not output.exists()
    wrong_hash = _authorization("not-the-dataset-hash")
    with pytest.raises(TrainingAuthorizationError):
        train(
            protocol,
            "fixture-hash",
            dataset,
            wrong_hash,
            stage="tiny-overfit",
            seed=42,
            device_name="cpu",
            output_dir=output,
        )
    assert not output.exists()
    assert bundle.targets["visited"].dtype == np.bool_
