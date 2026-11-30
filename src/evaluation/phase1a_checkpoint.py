from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from evaluation.phase1a import (
    balanced_visited_accuracy,
    first_reach_from_rollout,
    frontier_metrics,
    graph_exact_first_reach,
    monotonicity_intervention_metrics,
    unreachable_false_positive_rate,
)
from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters
from training.phase1a import Phase1ADataset, make_graph_batch


class EvaluationAuthorizationError(PermissionError):
    """Raised when evaluation lacks an exact, matching authorization."""


def validate_evaluation_authorization(
    protocol: dict[str, Any],
    protocol_hash: str,
    authorization: dict[str, Any] | None,
    *,
    split: str,
    seed: int,
) -> None:
    if authorization is None:
        raise EvaluationAuthorizationError("evaluation requires an authorization file")
    if split not in {"tiny", "validation_iid"}:
        raise EvaluationAuthorizationError("only tiny and validation_iid are evaluable here")
    if authorization.get("protocol_sha256") != protocol_hash:
        raise EvaluationAuthorizationError("authorization protocol hash does not match")
    if authorization.get("human_approved") is not True:
        raise EvaluationAuthorizationError("human approval is not recorded")
    if authorization.get("execution_approval_recorded") is not True:
        raise EvaluationAuthorizationError("execution approval is not recorded")
    if authorization.get("dataset_access") is not True:
        raise EvaluationAuthorizationError("dataset access is not authorized")
    if authorization.get("evaluation") is not True:
        raise EvaluationAuthorizationError("evaluation is not authorized")
    if authorization.get("ood_evaluation") is not False:
        raise EvaluationAuthorizationError("ood_evaluation must be explicitly false")
    if seed not in [int(value) for value in protocol["seeds"]["model"]]:
        raise EvaluationAuthorizationError("seed is not a frozen model seed")
    approved_seeds = authorization.get("approved_seeds")
    if not isinstance(approved_seeds, list) or not approved_seeds:
        raise EvaluationAuthorizationError("authorization does not name approved seeds")
    if seed not in [int(value) for value in approved_seeds]:
        raise EvaluationAuthorizationError("seed is not approved by the authorization")
    if split not in [str(value) for value in authorization.get("approved_splits", [])]:
        raise EvaluationAuthorizationError("split is not approved")
    if "evaluation" not in [str(value) for value in authorization.get("approved_stages", [])]:
        raise EvaluationAuthorizationError("evaluation stage is not approved")
    if not authorization.get("dataset_content_sha256"):
        raise EvaluationAuthorizationError("authorization is missing the dataset content hash")


@dataclass(frozen=True)
class EvaluationResult:
    split: str
    seed: int
    checkpoint_step: int
    g6_raw_balanced_accuracy: float
    g6_valid: bool
    g7_graph_exact_first_reach: float
    g7_graphs_exact: int
    graphs: int
    oracle_frontier_f1: float
    autonomous_frontier_f1: float
    unreachable_false_positive_rate: float
    oracle_correction_count: int
    oracle_correction_rate: float
    autonomous_correction_count: int
    autonomous_correction_rate: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "seed": self.seed,
            "checkpoint_step": self.checkpoint_step,
            "g6_raw_balanced_accuracy": self.g6_raw_balanced_accuracy,
            "g6_valid": self.g6_valid,
            "g6_criterion_met": bool(
                self.split == "validation_iid"
                and self.g6_valid
                and self.g6_raw_balanced_accuracy >= 0.98
            ),
            "g7_graph_exact_first_reach": self.g7_graph_exact_first_reach,
            "g7_graphs_exact": self.g7_graphs_exact,
            "g7_criterion_met": bool(
                self.split == "validation_iid"
                and self.g7_graph_exact_first_reach >= 0.90
            ),
            "graphs": self.graphs,
            "oracle_frontier_f1": self.oracle_frontier_f1,
            "autonomous_frontier_f1": self.autonomous_frontier_f1,
            "unreachable_false_positive_rate": self.unreachable_false_positive_rate,
            "oracle_correction_count": self.oracle_correction_count,
            "oracle_correction_rate": self.oracle_correction_rate,
            "autonomous_correction_count": self.autonomous_correction_count,
            "autonomous_correction_rate": self.autonomous_correction_rate,
        }


def evaluate_split(
    model: BFSMPNNGru,
    dataset: Phase1ADataset,
    split: str,
    *,
    seed: int,
    checkpoint_step: int,
    device: torch.device,
) -> EvaluationResult:
    indices = dataset.indices(split)
    if indices.size == 0:
        raise ValueError(f"split has no graphs: {split}")
    batch = make_graph_batch(dataset, indices, device=device)
    steps = batch.visited.size(1) - 1
    model.eval()
    with torch.no_grad():
        oracle = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="oracle_conditioned",
            visited_sequence=batch.visited[:, :-1, :],
            frontier_sequence=batch.frontier[:, :-1, :],
        )
        autonomous = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="autonomous",
            steps=steps,
        )
    visited_target = batch.visited[:, 1:, :]
    frontier_target = batch.frontier[:, 1:, :]
    time_mask = batch.time_mask[:, 1:]
    raw = balanced_visited_accuracy(
        oracle.raw_visited, visited_target, batch.node_mask, time_mask
    )
    predicted = first_reach_from_rollout(
        autonomous.initial_visited, autonomous.corrected_visited, batch.num_nodes
    )
    exact = graph_exact_first_reach(predicted, batch.first_reach, batch.node_mask)
    oracle_frontier = frontier_metrics(
        oracle.derived_frontier, frontier_target, batch.node_mask, time_mask
    )
    autonomous_frontier = frontier_metrics(
        autonomous.derived_frontier, frontier_target, batch.node_mask, time_mask
    )
    oracle_correction = monotonicity_intervention_metrics(
        oracle.monotonicity_interventions, batch.node_mask, time_mask
    )
    autonomous_correction = monotonicity_intervention_metrics(
        autonomous.monotonicity_interventions, batch.node_mask, time_mask
    )
    return EvaluationResult(
        split=split,
        seed=seed,
        checkpoint_step=checkpoint_step,
        g6_raw_balanced_accuracy=raw.balanced_accuracy,
        g6_valid=raw.valid,
        g7_graph_exact_first_reach=float(exact.float().mean().item()),
        g7_graphs_exact=int(exact.sum().item()),
        graphs=int(exact.numel()),
        oracle_frontier_f1=oracle_frontier.f1,
        autonomous_frontier_f1=autonomous_frontier.f1,
        unreachable_false_positive_rate=unreachable_false_positive_rate(
            autonomous.corrected_visited & time_mask.unsqueeze(-1),
            batch.reachable,
            batch.node_mask,
        ),
        oracle_correction_count=int(oracle_correction["count"]),
        oracle_correction_rate=oracle_correction["rate"],
        autonomous_correction_count=int(autonomous_correction["count"]),
        autonomous_correction_rate=autonomous_correction["rate"],
    )


def load_model_checkpoint(
    path: str | Path,
    *,
    expected_protocol_sha256: str | None = None,
    expected_dataset_sha256: str | None = None,
) -> tuple[BFSMPNNGru, int]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("checkpoint is missing the model state")
    if expected_protocol_sha256 is not None and payload.get("protocol_sha256") != expected_protocol_sha256:
        raise ValueError("checkpoint protocol hash does not match")
    if expected_dataset_sha256 is not None and payload.get("dataset_manifest_sha256") != expected_dataset_sha256:
        raise ValueError("checkpoint dataset hash does not match")
    model = BFSMPNNGru()
    if count_trainable_parameters(model) != 42_498:
        raise RuntimeError("runtime parameter count changed")
    model.load_state_dict(payload["model"])
    model.eval()
    step = payload.get("step", 0)
    if not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint step is invalid")
    return model, step


def run_evaluation(
    protocol: dict[str, Any],
    protocol_hash: str,
    authorization: dict[str, Any] | None,
    *,
    dataset_dir: str | Path,
    checkpoint_path: str | Path,
    split: str,
    seed: int,
    device_name: str = "cpu",
) -> EvaluationResult:
    validate_evaluation_authorization(
        protocol, protocol_hash, authorization, split=split, seed=seed
    )
    assert authorization is not None
    device = torch.device(device_name)
    if device.type == "cuda" and not bool(authorization.get("gpu_authorized")):
        raise EvaluationAuthorizationError("GPU use is not authorized")
    dataset = Phase1ADataset.load(dataset_dir, protocol_sha256=protocol_hash)
    expected_hash = str(authorization["dataset_content_sha256"])
    if dataset.manifest.get("content_sha256") != expected_hash:
        raise EvaluationAuthorizationError("authorization dataset hash does not match")
    model, step = load_model_checkpoint(
        checkpoint_path,
        expected_protocol_sha256=protocol_hash,
        expected_dataset_sha256=str(dataset.manifest["content_sha256"]),
    )
    model = model.to(device)
    return evaluate_split(model, dataset, split, seed=seed, checkpoint_step=step, device=device)


def write_result(result: EvaluationResult, path: str | Path) -> None:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"evaluation result already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "EvaluationAuthorizationError",
    "EvaluationResult",
    "evaluate_split",
    "load_model_checkpoint",
    "run_evaluation",
    "validate_evaluation_authorization",
    "write_result",
]