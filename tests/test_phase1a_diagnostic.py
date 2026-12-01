from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from algorithms.graph import SparseGraph
from data.dataset import file_sha256
from data.phase1a import Phase1AInstance, _build_arrays, _manifest
from evaluation import phase1a_checkpoint as diagnostic
from models.bfs_mpnn_gru import BFSMPNNGru

ROOT = Path(__file__).resolve().parents[1]
SPLIT = "development_diagnostic"
SEEDS = (42, 43, 44)
PARENT_CONTENT = "1" * 64


@dataclass(frozen=True)
class DiagnosticFixture:
    protocol: dict[str, Any]
    protocol_hash: str
    dataset_dir: Path
    checkpoints: dict[int, Path]
    authorization: dict[str, Any]
    output_dir: Path

    def run(self, *, device_name: str = "cpu") -> dict[str, Any]:
        return diagnostic.run_diagnostic_campaign(
            self.protocol,
            self.protocol_hash,
            self.authorization,
            dataset_dir=self.dataset_dir,
            checkpoints=self.checkpoints,
            output_dir=self.output_dir,
            device_name=device_name,
        )


def _fixture(tmp_path: Path, *, other_split: str | None = None) -> DiagnosticFixture:
    generation_path = ROOT / "configs/phase1a/proposed_protocol_v0.4.1.json"
    protocol_path = ROOT / "configs/phase1a/proposed_protocol_v0.5.0.json"
    generation_protocol = json.loads(generation_path.read_bytes())
    protocol = json.loads(protocol_path.read_bytes())
    generation_hash = file_sha256(generation_path)
    protocol_hash = file_sha256(protocol_path)
    graphs = (
        ("path", SparseGraph.from_edges(4, [(0, 1), (1, 2), (2, 3)]), 3),
        ("directed_dag", SparseGraph.from_edges(3, [(0, 1), (1, 2)], directed=True), 2),
        ("disconnected", SparseGraph.from_edges(4, [(0, 1), (2, 3)]), 1),
        ("isolated", SparseGraph.from_edges(1, []), 0),
    )
    instances = []
    for index in range(120):
        family, graph, depth = graphs[index % len(graphs)]
        instances.append(
            Phase1AInstance(
                graph_id=f"synthetic-diagnostic-{index:03d}",
                split=other_split if index == 119 and other_split is not None else SPLIT,
                family=family,
                graph=graph,
                source=0,
                seed=index + 1,
                target_depth=depth,
                actual_depth=depth,
            )
        )
    inputs, targets = _build_arrays(instances)
    manifest = _manifest(
        generation_protocol,
        generation_hash,
        instances,
        inputs,
        targets,
        [],
        "synthetic",
        milestone="D2",
    )
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    np.savez_compressed(dataset_dir / "inputs.npz", **inputs)  # type: ignore[arg-type]
    np.savez_compressed(dataset_dir / "targets.npz", **targets)  # type: ignore[arg-type]
    manifest["files"] = {
        name: file_sha256(dataset_dir / name) for name in ("inputs.npz", "targets.npz")
    }
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    checkpoints = {}
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            torch.manual_seed(seed)
            path = tmp_path / f"checkpoint-{seed}.pt"
            torch.save(
                {
                    "model": BFSMPNNGru().state_dict(),
                    "stage": "main",
                    "seed": seed,
                    "step": 2500,
                    "protocol_sha256": protocol_hash,
                    "dataset_manifest_sha256": PARENT_CONTENT,
                },
                path,
            )
            checkpoints[seed] = path

    output_dir = tmp_path / "evidence"
    graph_ids = [item.graph_id for item in instances]
    authorization = {
        "protocol_sha256": protocol_hash,
        "dataset_generation_protocol_sha256": generation_hash,
        "dataset_content_sha256": manifest["content_sha256"],
        "dataset_manifest_sha256": file_sha256(manifest_path),
        "checkpoint_parent_content_sha256": PARENT_CONTENT,
        "checkpoint_sha256_by_seed": {
            str(seed): file_sha256(path) for seed, path in checkpoints.items()
        },
        "human_approved": True,
        "execution_approval_recorded": True,
        "dataset_access": True,
        "evaluation": True,
        "training": False,
        "gpu_authorized": False,
        "ood_generation": False,
        "ood_evaluation": False,
        "stage": "diagnostic_evaluation",
        "approved_stages": ["diagnostic_evaluation"],
        "approved_seeds": list(SEEDS),
        "approved_splits": [SPLIT],
        "approved_modes": ["oracle_conditioned", "autonomous"],
        "permutation_mode": "oracle_conditioned",
        "required_checkpoint_step": 2500,
        "device": "cpu",
        "precision": "FP32",
        "cpu_math_threads": 8,
        "output_dir": str(output_dir),
        "graph_ids": graph_ids,
        "permutations": [{"graph_id": graph_id, "seed": 42} for graph_id in graph_ids[:20]],
        "budget": diagnostic.DIAGNOSTIC_BUDGET.copy(),
        "weights": {"visited": 1.0, "frontier": 23.155244225672092},
    }
    return DiagnosticFixture(
        protocol, protocol_hash, dataset_dir, checkpoints, authorization, output_dir
    )


@pytest.fixture
def diagnostic_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("MKL_NUM_THREADS", "8")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _deny_forward(*args: Any, **kwargs: Any) -> Any:
    pytest.fail("an unauthorized or resumed campaign attempted neural execution")


def _ledger(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (path / "execution.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def _forbid_nonfinite_json(value: str) -> Any:
    pytest.fail(f"NaN and infinity must be serialized as undefined JSON values, got {value}")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("human_approved", False),
        ("approved_stages", ["evaluation"]),
        ("approved_splits", ["validation_iid"]),
        ("approved_seeds", [42]),
        ("approved_modes", ["autonomous"]),
        ("permutation_mode", "autonomous"),
        ("budget", {"primary_pairs": 359}),
        ("permutations", []),
        ("ood_evaluation", True),
    ],
)
def test_diagnostic_rejects_out_of_scope_authorization_before_target_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    diagnostic_cpu: None,
    field: str,
    value: Any,
) -> None:
    case = _fixture(tmp_path)
    case.authorization[field] = value
    original_open = Path.open

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.name != "targets.npz", "authorization must precede target archive access"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(BFSMPNNGru, "forward", _deny_forward)
    with pytest.raises(diagnostic.EvaluationAuthorizationError):
        case.run()
    assert not case.output_dir.exists()


@pytest.mark.parametrize("other_split", ["validation_iid", "ood_test"])
def test_diagnostic_rejects_nondiagnostic_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostic_cpu: None, other_split: str
) -> None:
    case = _fixture(tmp_path, other_split=other_split)
    monkeypatch.setattr(BFSMPNNGru, "forward", _deny_forward)
    with pytest.raises((ValueError, diagnostic.EvaluationAuthorizationError)):
        case.run()


def test_diagnostic_refuses_gpu_and_unapproved_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostic_cpu: None
) -> None:
    case = _fixture(tmp_path)
    monkeypatch.setattr(BFSMPNNGru, "forward", _deny_forward)
    with pytest.raises(diagnostic.EvaluationAuthorizationError):
        case.run(device_name="cuda")
    case.authorization["checkpoint_sha256_by_seed"]["42"] = "0" * 64
    with pytest.raises((ValueError, diagnostic.EvaluationAuthorizationError)):
        case.run()


def test_diagnostic_preserves_predictions_and_reassembles_without_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostic_cpu: None
) -> None:
    case = _fixture(tmp_path)
    inputs = [
        *(case.dataset_dir / name for name in ("manifest.json", "inputs.npz", "targets.npz")),
        *case.checkpoints.values(),
    ]
    before = {path: file_sha256(path) for path in inputs}
    forwards: list[tuple[str, int]] = []
    original_forward = BFSMPNNGru.forward
    original_assemble = diagnostic.assemble_diagnostic_campaign

    def observe_forward(model: BFSMPNNGru, *args: Any, **kwargs: Any) -> Any:
        assert _ledger(case.output_dir)
        assert not model.training
        assert not torch.is_grad_enabled()
        node_mask = kwargs["node_mask"] if "node_mask" in kwargs else args[2]
        assert node_mask.device.type == "cpu"
        assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}
        forwards.append((kwargs["mode"], int(node_mask.shape[0])))
        return original_forward(model, *args, **kwargs)

    def fail_assembly(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("synthetic report assembly failure")

    monkeypatch.setattr(BFSMPNNGru, "forward", observe_forward)
    monkeypatch.setattr(diagnostic, "assemble_diagnostic_campaign", fail_assembly)
    with pytest.raises(RuntimeError, match="synthetic report assembly failure"):
        case.run()

    assert Counter(forwards) == {
        ("oracle_conditioned", 20): 6,
        ("oracle_conditioned", 100): 3,
        ("autonomous", 20): 3,
        ("autonomous", 100): 3,
    }
    records = _ledger(case.output_dir)
    persisted = [event for event in records if event["event"] == "persisted"]
    assert len(persisted) == diagnostic.DIAGNOSTIC_BUDGET["model_forward_calls"]
    assert all((case.output_dir / event["prediction_file"]).is_file() for event in persisted)
    assert (case.output_dir / "execution_failure.json").is_file()

    monkeypatch.setattr(BFSMPNNGru, "forward", _deny_forward)
    original_open = Path.open

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path not in before, "assembly must use persisted predictions and references"
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as assembly:
        assembly.setattr(Path, "open", guarded_open)
        summary = original_assemble(case.output_dir)
    assert summary["status"] == "COMPLETE"
    assert summary["attempted"] == summary["completed"] == diagnostic.DIAGNOSTIC_BUDGET
    assert summary["registered_permutation_reference_reuse"] == 60
    for seed in SEEDS:
        assert summary["seeds"][str(seed)] == {
            "primary": "COMPLETE", "permutation": True, "g4_d2": True,
        }
        assert (case.output_dir / f"raw_seed{seed}.npz").is_file()
    assert {path: file_sha256(path) for path in inputs} == before
    for path in case.output_dir.glob("*.json"):
        json.loads(path.read_bytes(), parse_constant=_forbid_nonfinite_json)


def test_diagnostic_durably_counts_failed_forward_and_refuses_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostic_cpu: None
) -> None:
    case = _fixture(tmp_path)
    reservations: list[list[dict[str, Any]]] = []

    def fail_forward(*args: Any, **kwargs: Any) -> Any:
        reservations.append(_ledger(case.output_dir))
        raise RuntimeError("synthetic forward interruption")

    monkeypatch.setattr(BFSMPNNGru, "forward", fail_forward)
    with pytest.raises(RuntimeError, match="synthetic forward interruption"):
        case.run()
    assert len(reservations) == 1 and reservations[0]
    records = _ledger(case.output_dir)
    assert records[: len(reservations[0])] == reservations[0]
    assert not any(event["event"] == "persisted" for event in records)
    summary = diagnostic.assemble_diagnostic_campaign(case.output_dir)
    assert summary["status"] == "INCOMPLETE"
    assert summary["attempted"]["model_forward_calls"] == 1
    assert summary["completed"]["model_forward_calls"] == 0
    assert not list(case.output_dir.glob("raw_seed*.npz"))

    monkeypatch.setattr(BFSMPNNGru, "forward", _deny_forward)
    with pytest.raises((FileExistsError, diagnostic.EvaluationAuthorizationError)):
        case.run()
    assert _ledger(case.output_dir) == records


def test_diagnostic_reservation_refuses_budget_exhaustion(tmp_path: Path) -> None:
    budget = diagnostic.DIAGNOSTIC_BUDGET["model_forward_calls"]
    spent = Counter({"model_forward_calls": budget})
    with pytest.raises(diagnostic.EvaluationAuthorizationError, match="budget exhausted"):
        diagnostic._reserve_rollouts(
            tmp_path, spent, {"model_forward_calls": 1}, seed=42, filename="excess.npz",
            graph_ids=["synthetic-diagnostic-000"], kind="primary_oracle_rollouts", rounds=4,
        )
    assert spent["model_forward_calls"] == budget
    assert not (tmp_path / "execution.jsonl").exists()
