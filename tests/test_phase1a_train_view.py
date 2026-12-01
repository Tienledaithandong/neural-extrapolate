from __future__ import annotations

import builtins
import json
import os
import runpy
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from algorithms.graph import SparseGraph
from data.dataset import content_hash, dataset_content_hash, file_sha256, load_npz
from data.phase1a import Phase1AInstance, _build_arrays
from data.phase1a_train_view import extract_train_view
from training import phase1a as training
from training.phase1a import Phase1ADataset, TrainingAuthorizationError

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/phase1a/proposed_protocol_v0.4.1.json"


@dataclass
class SyntheticD1:
    root: Path
    instances: list[Phase1AInstance]
    inputs: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    hashes: dict[str, str]
    protocol_hash: str

    def extract(self, output: Path) -> None:
        extract_train_view(
            self.root,
            output,
            protocol_sha256=self.protocol_hash,
            expected_parent_content_sha256=self.hashes["content_sha256"],
            expected_parent_manifest_sha256=self.hashes["manifest_sha256"],
            expected_train_content_sha256=self.hashes["train_content_sha256"],
        )


def _read_manifest(directory: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return data


def _write_manifest(directory: Path, fields: dict[str, Any]) -> None:
    (directory / "manifest.json").write_text(json.dumps(fields, sort_keys=True), encoding="utf-8")


def _instance(index: int, split: str, n: int) -> Phase1AInstance:
    graph = SparseGraph.from_edges(n, [(i, i + 1) for i in range(n - 1)], directed=False)
    source = index % n
    depth = max(source, n - 1 - source)
    return Phase1AInstance(
        graph_id=f"synthetic-{split}-{index:04d}",
        split=split,
        family="path",
        graph=graph,
        source=source,
        seed=index,
        target_depth=depth,
        actual_depth=depth,
        role="internal_tune" if split == "train" and index % 5 == 0 else "optimization",
    )


def _write_dataset(
    directory: Path, instances: list[Phase1AInstance], milestone: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    directory.mkdir()
    inputs, targets = _build_arrays(instances)
    np.savez_compressed(directory / "inputs.npz", **inputs)  # type: ignore[arg-type]
    np.savez_compressed(directory / "targets.npz", **targets)  # type: ignore[arg-type]
    splits, split_counts = np.unique(inputs["split"], return_counts=True)
    roles, role_counts = np.unique(inputs["role"], return_counts=True)
    records = [
        {
            "graph_id": item.graph_id,
            "split": item.split,
            "family": item.family,
            "role": item.role,
            "source": item.source,
            "num_nodes": item.graph.num_nodes,
            "num_arcs": item.graph.num_arcs,
            "structure_sha256": item.structure_hash,
            "instance_sha256": item.instance_hash,
        }
        for item in instances
    ]
    _write_manifest(
        directory,
        {
            "protocol_sha256": file_sha256(CONFIG),
            "protocol_version": "0.4.1",
            "milestone": milestone,
            "milestone_splits": splits.tolist(),
            "input_keys": sorted(inputs),
            "target_keys": sorted(targets),
            "counts": {
                "graphs": len(instances),
                "arcs": int(inputs["arc_ptr"][-1]),
                "nodes": int(inputs["node_ptr"][-1]),
                "splits": dict(zip(splits.tolist(), split_counts.tolist(), strict=True)),
                "roles": dict(zip(roles.tolist(), role_counts.tolist(), strict=True)),
            },
            "instances": records,
            "content_sha256": dataset_content_hash(inputs, targets),
            "input_content_sha256": content_hash(inputs),
            "target_content_sha256": content_hash(targets),
            "isolation": {
                "ood_generated": False, "ood_opened": False, "ood_master_seed_used": False,
            },
            "files": {name: file_sha256(directory / name) for name in ("inputs.npz", "targets.npz")},
        },
    )
    return inputs, targets


@pytest.fixture
def parent(tmp_path: Path) -> SyntheticD1:
    instances = []
    for index in range(240):
        if index % 2 == 0:
            # The synthetic IID row precedes the next training row and sets wider padding.
            instances.append(_instance(index // 2, "validation_iid", 12))
        instances.append(_instance(index, "train", 8 + index % 3))
    root = tmp_path / "synthetic-d1"
    inputs, targets = _write_dataset(root, instances, "D1")

    train = [item for item in instances if item.split == "train"]
    selected = np.flatnonzero(inputs["split"] == "train")
    train_inputs, _ = _build_arrays(train)
    for key in ("node_mask", "time_mask"):
        train_inputs[key] = inputs[key][selected]
    train_targets = {key: values[selected] for key, values in targets.items()}
    return SyntheticD1(
        root,
        instances,
        inputs,
        targets,
        {
            "content_sha256": dataset_content_hash(inputs, targets),
            "manifest_sha256": file_sha256(root / "manifest.json"),
            "train_content_sha256": dataset_content_hash(train_inputs, train_targets),
        },
        file_sha256(CONFIG),
    )


@pytest.fixture
def view(tmp_path: Path, parent: SyntheticD1) -> Path:
    output = tmp_path / "synthetic-training-view"
    parent.extract(output)
    return output


def _authorization(parent: SyntheticD1, view: Path) -> dict[str, Any]:
    return {
        "protocol_sha256": parent.protocol_hash,
        "dataset_manifest_sha256": parent.hashes["content_sha256"],
        "dataset_manifest_file_sha256": parent.hashes["manifest_sha256"],
        "training_view_content_sha256": _read_manifest(view)["content_sha256"],
        "training_view_manifest_sha256": file_sha256(view / "manifest.json"),
        "human_approved": True,
        "execution_approval_recorded": True,
        "training": True,
        "dataset_access": True,
        "ood_generation": False,
        "ood_evaluation": False,
        "gpu_authorized": False,
        "stages": ["training"],
        "approved_stages": ["main"],
        "approved_seeds": [42],
        "authorized_runs": 1,
    }


def _load(parent: SyntheticD1, directory: Path, auth: dict[str, Any] | None) -> Phase1ADataset:
    return Phase1ADataset.load_training_view(
        directory,
        protocol=json.loads(CONFIG.read_text(encoding="utf-8")),
        protocol_sha256=parent.protocol_hash,
        authorization=auth,
        seed=42,
    )


def _watch_reads(
    patch: pytest.MonkeyPatch, blocked: set[Path], watched: set[Path]
) -> list[Path]:
    reads: list[Path] = []

    def wrap(opener: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(path: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(path, (str, os.PathLike)):
                resolved = Path(path).resolve()
                if resolved in watched or resolved in blocked:
                    reads.append(resolved)
                assert resolved not in blocked, f"target archive was accessed: {resolved}"
            return opener(path, *args, **kwargs)

        return guarded

    patch.setattr(Path, "open", wrap(Path.open))
    patch.setattr(Path, "read_bytes", wrap(Path.read_bytes))
    patch.setattr(builtins, "open", wrap(builtins.open))
    return reads


def test_training_view_loads_only_its_archives_and_separates_roles(
    parent: SyntheticD1, view: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = _authorization(parent, view)
    view_target = (view / "targets.npz").resolve()
    view_input = (view / "inputs.npz").resolve()
    parent_files = {(parent.root / name).resolve() for name in ("inputs.npz", "targets.npz")}
    reads = _watch_reads(monkeypatch, parent_files, {view_input, view_target})
    dataset = _load(parent, view, auth)

    assert view_input in reads and view_target in reads
    assert reads.index(view_input) < reads.index(view_target)
    optimization = dataset.indices("train", role="optimization")
    tuning = dataset.indices("train", role="internal_tune")
    assert len(optimization) == 192 and len(tuning) == 48
    assert not np.intersect1d(optimization, tuning).size
    np.testing.assert_array_equal(np.sort(np.r_[optimization, tuning]), np.arange(240))
    assert not dataset.indices("validation_iid").size
    assert "target_depth" not in dataset.inputs
    assert set(dataset.inputs).isdisjoint(dataset.targets)


def test_recovery_protocol_binds_historical_generation_hash_separately(
    parent: SyntheticD1, view: Path
) -> None:
    protocol = json.loads(CONFIG.read_text(encoding="utf-8"))
    protocol["version"] = "0.5.0"
    protocol["dataset"]["generation_protocol_sha256"] = parent.protocol_hash
    recovery_hash = "a" * 64
    auth = _authorization(parent, view)
    auth["protocol_sha256"] = recovery_hash
    auth["dataset_generation_protocol_sha256"] = parent.protocol_hash
    dataset = Phase1ADataset.load_training_view(
        view,
        protocol=protocol,
        protocol_sha256=recovery_hash,
        authorization=auth,
        seed=42,
    )
    assert dataset.manifest["protocol_sha256"] == parent.protocol_hash

    bad = dict(auth)
    bad["dataset_generation_protocol_sha256"] = "b" * 64
    with pytest.raises(TrainingAuthorizationError, match="dataset-generation"):
        Phase1ADataset.load_training_view(
            view,
            protocol=protocol,
            protocol_sha256=recovery_hash,
            authorization=bad,
            seed=42,
        )


def _main_command(dataset: Path, authorization: Path, output: Path) -> list[str]:
    return [
        str(REPO / "experiments/phase1a/run_training.py"),
        "--config", str(CONFIG), "--stage", "main", "--seed", "42",
        "--device", "cpu", "--dataset", str(dataset), "--output", str(output),
        "--authorization", str(authorization),
    ]


def test_main_entrypoint_routes_verified_view_to_trainer(
    parent: SyntheticD1, view: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = _authorization(parent, view)
    auth_path = tmp_path / "synthetic-authorization.json"
    auth_path.write_text(json.dumps(auth), encoding="utf-8")
    output = tmp_path / "mocked-training-output"
    command = _main_command(view, auth_path, output)
    monkeypatch.setattr(sys, "argv", command)
    view_archives = {(view / name).resolve() for name in ("inputs.npz", "targets.npz")}
    blocked = {
        (parent.root / name).resolve() for name in ("manifest.json", "inputs.npz", "targets.npz")
    }
    reads = _watch_reads(monkeypatch, blocked, view_archives)
    observed = []

    def inspect_call(
        protocol: dict[str, Any],
        protocol_hash: str,
        dataset: Phase1ADataset,
        authorization: dict[str, Any],
        **settings: Any,
    ) -> SimpleNamespace:
        assert protocol["version"] == "0.4.1"
        assert protocol_hash == parent.protocol_hash
        assert authorization == auth
        assert dataset.training_view_manifest_sha256 == auth["training_view_manifest_sha256"]
        assert dataset.manifest["parent"]["content_sha256"] == auth["dataset_manifest_sha256"]
        assert len(dataset.indices("train", role="optimization")) == 192
        assert len(dataset.indices("train", role="internal_tune")) == 48
        assert not dataset.indices("validation_iid").size
        assert settings == {
            "stage": "main", "seed": 42, "device_name": "cpu", "output_dir": str(output)
        }
        observed.append(dataset)
        return SimpleNamespace(
            stage="main", seed=42, steps=0, best_internal_tune_first_reach=0.0,
            elapsed_seconds=0.0, max_cuda_allocated_bytes=0,
        )

    monkeypatch.setattr(training, "train", inspect_call)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(command[0], run_name="__main__")
    assert caught.value.code == 0
    assert len(observed) == 1
    assert set(reads) == view_archives
    assert not output.exists()


def test_main_trainer_rejects_generic_loaded_dataset_before_model_or_output(
    parent: SyntheticD1, view: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = Phase1ADataset.load(view, protocol_sha256=parent.protocol_hash)
    assert dataset.training_view_manifest_sha256 is None
    output = tmp_path / "no-training-output"

    def forbidden() -> None:
        pytest.fail("main training constructed a model from a generic-loaded dataset")

    monkeypatch.setattr(training, "BFSMPNNGru", forbidden)
    with pytest.raises(TrainingAuthorizationError):
        training.train(
            json.loads(CONFIG.read_text(encoding="utf-8")),
            parent.protocol_hash,
            dataset,
            _authorization(parent, view),
            stage="main",
            seed=42,
            device_name="cpu",
            output_dir=output,
        )
    assert not output.exists()


def test_main_rejects_wrong_target_bytes_before_numpy_decode(
    parent: SyntheticD1, view: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = _authorization(parent, view)
    (view / "targets.npz").write_bytes((parent.root / "targets.npz").read_bytes())
    original_load = np.load
    decodes = []

    def watch_decode(archive: Any, *args: Any, **kwargs: Any) -> Any:
        decodes.append(archive)
        return original_load(archive, *args, **kwargs)

    monkeypatch.setattr(np, "load", watch_decode)
    with pytest.raises(ValueError, match=r"hash mismatch: targets\.npz"):
        _load(parent, view, auth)
    assert len(decodes) == 1


def test_main_entrypoint_rejects_full_d1_before_target_access(
    parent: SyntheticD1, view: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "synthetic-authorization.json"
    auth_path.write_text(json.dumps(_authorization(parent, view)), encoding="utf-8")
    output = tmp_path / "no-training-output"
    command = _main_command(parent.root, auth_path, output)
    monkeypatch.setattr(sys, "argv", command)
    target = (parent.root / "targets.npz").resolve()
    assert _read_manifest(parent.root)["milestone"] == "D1"
    reads = _watch_reads(monkeypatch, {target}, set())
    with pytest.raises((TrainingAuthorizationError, ValueError)):
        runpy.run_path(command[0], run_name="__main__")
    assert reads == []
    assert not output.exists()


@pytest.mark.parametrize(
    "bad_field",
    [
        "human_approved",
        "dataset_manifest_sha256",
        "dataset_manifest_file_sha256",
        "training_view_content_sha256",
        "training_view_manifest_sha256",
        "ood_evaluation",
    ],
)
def test_main_authorization_and_identity_are_checked_before_any_target_access(
    parent: SyntheticD1, view: Path, monkeypatch: pytest.MonkeyPatch, bad_field: str
) -> None:
    auth = _authorization(parent, view)
    auth[bad_field] = not auth[bad_field] if isinstance(auth[bad_field], bool) else "0" * 64
    targets = {(path / "targets.npz").resolve() for path in (view, parent.root)}
    reads = _watch_reads(monkeypatch, targets, set())
    with pytest.raises(TrainingAuthorizationError):
        _load(parent, view, auth)
    assert reads == []


@pytest.mark.parametrize(
    ("field", "bad_value"), [("role", "validation_iid"), ("split", "ood_test")]
)
def test_main_checks_array_eligibility_before_any_target_access(
    parent: SyntheticD1, view: Path, monkeypatch: pytest.MonkeyPatch,
    field: str, bad_value: str,
) -> None:
    manifest = _read_manifest(view)
    inputs = load_npz(view / "inputs.npz")
    targets = load_npz(view / "targets.npz")
    inputs[field][0] = bad_value
    if field == "role":
        manifest["selected_graphs"][0]["role"] = bad_value
    np.savez_compressed(view / "inputs.npz", **inputs)  # type: ignore[arg-type]
    manifest["files"]["inputs.npz"] = file_sha256(view / "inputs.npz")
    manifest["input_content_sha256"] = content_hash(inputs)
    manifest["content_sha256"] = dataset_content_hash(inputs, targets)
    _write_manifest(view, manifest)
    auth = _authorization(parent, view)
    blocked = {(path / "targets.npz").resolve() for path in (view, parent.root)}
    reads = _watch_reads(monkeypatch, blocked, set())
    with pytest.raises((ValueError, TrainingAuthorizationError)):
        _load(parent, view, auth)
    assert reads == []


def test_projection_preserves_graphs_and_reproduces_all_artifact_hashes(
    parent: SyntheticD1, view: Path, tmp_path: Path
) -> None:
    independently_written = tmp_path / "second-training-view"
    parent.extract(independently_written)
    for name in ("manifest.json", "inputs.npz", "targets.npz"):
        assert file_sha256(view / name) == file_sha256(independently_written / name)

    manifest = _read_manifest(view)
    inputs = load_npz(view / "inputs.npz")
    targets = load_npz(view / "targets.npz")
    assert manifest["content_sha256"] == dataset_content_hash(inputs, targets)
    assert manifest["parent"]["content_sha256"] == parent.hashes["content_sha256"]
    assert manifest["parent"]["files"]["manifest.json"] == parent.hashes["manifest_sha256"]
    assert "target_depth" not in inputs
    verification = manifest["verification"]
    assert verification["status"] == "PASS"
    assert verification["graphs"] == 240
    assert verification["iid_selected"] == verification["diagnostic_selected"] == 0
    assert verification["ood_selected"] == 0
    assert verification["optimization_selected"] == 192
    assert verification["internal_tune_selected"] == 48
    assert len(manifest["selected_graphs"]) == 240
    selected = np.flatnonzero(parent.inputs["split"] == "train")
    for key in ("graph_id", "role", "source", "num_nodes", "node_mask", "time_mask"):
        np.testing.assert_array_equal(inputs[key], parent.inputs[key][selected])
    for key, values in targets.items():
        np.testing.assert_array_equal(values, parent.targets[key][selected])

    expected = [item for item in parent.instances if item.split == "train"]
    assert manifest["selected_graphs"] == [
        {"graph_id": item.graph_id, "role": item.role} for item in expected
    ]
    assert inputs["node_ptr"][0] == inputs["arc_ptr"][0] == 0
    for index, item in enumerate(expected):
        start, stop = inputs["arc_ptr"][index:index + 2]
        assert inputs["node_ptr"][index + 1] - inputs["node_ptr"][index] == item.graph.num_nodes
        actual = SparseGraph(
            int(inputs["num_nodes"][index]), inputs["edge_index"][:, start:stop],
            inputs["edge_weight"][start:stop], directed=False,
        )
        assert actual.instance_hash(int(inputs["source"][index])) == item.instance_hash
        np.testing.assert_array_equal(actual.edge_index, item.graph.edge_index)
        np.testing.assert_array_equal(actual.edge_weight, item.graph.edge_weight)
    assert inputs["arc_ptr"][-1] == inputs["edge_index"].shape[1]


def test_original_d0_loader_still_accepts_tiny_dataset(tmp_path: Path) -> None:
    tiny = tmp_path / "synthetic-d0"
    original, targets = _write_dataset(tiny, [_instance(42, "tiny", 5)], "D0")
    loaded = Phase1ADataset.load(tiny, protocol_sha256=file_sha256(CONFIG))
    np.testing.assert_array_equal(loaded.indices("tiny"), np.array([0]))
    np.testing.assert_array_equal(loaded.inputs["target_depth"], original["target_depth"])
    assert loaded.manifest["content_sha256"] == dataset_content_hash(original, targets)
