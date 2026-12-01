from __future__ import annotations

import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from torch import Tensor

from algorithms.graph import SparseGraph
from data.dataset import dataset_content_hash
from evaluation.phase1a import (
    balanced_visited_accuracy,
    first_error_step,
    first_reach_from_rollout,
    frontier_metrics,
    graph_exact_first_reach,
    monotonicity_intervention_metrics,
    reach_error_metrics,
    unreachable_false_positive_rate,
)
from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters
from training.losses import masked_binary_cross_entropy
from training.phase1a import GraphBatch, Phase1ADataset, make_graph_batch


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
    "DIAGNOSTIC_BUDGET",
    "EvaluationAuthorizationError",
    "EvaluationResult",
    "assemble_diagnostic_campaign",
    "evaluate_split",
    "load_model_checkpoint",
    "run_diagnostic_campaign",
    "run_evaluation",
    "validate_evaluation_authorization",
    "write_result",
]


DIAGNOSTIC_SPLIT = "development_diagnostic"
DIAGNOSTIC_BUDGET = {
    "primary_pairs": 360,
    "primary_oracle_rollouts": 360,
    "primary_autonomous_rollouts": 360,
    "permutation_pairs": 60,
    "permutation_reference_rollouts": 0,
    "permutation_oracle_rollouts": 60,
    "model_forward_calls": 15,
}
_DIAGNOSTIC_SEEDS = (42, 43, 44)
_ROLLOUT_FIELDS = (
    "raw_logits", "raw_visited", "corrected_visited", "derived_frontier",
    "aux_frontier_logits", "aux_frontier_pred", "monotonicity_interventions",
)


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _diagnostic_authorization(
    protocol: dict[str, Any],
    protocol_hash: str,
    authorization: dict[str, Any] | None,
    checkpoints: dict[int, Path],
    output: Path,
    device_name: str,
) -> dict[str, Any]:
    if not isinstance(authorization, dict):
        raise EvaluationAuthorizationError("diagnostic evaluation requires a separate authorization")
    enabled = ("human_approved", "execution_approval_recorded", "dataset_access", "evaluation")
    disabled = ("training", "gpu_authorized", "ood_evaluation", "ood_generation")
    if any(authorization.get(key) is not True for key in enabled) or any(
        authorization.get(key) is not False for key in disabled
    ):
        raise EvaluationAuthorizationError("diagnostic authorization flags do not match")
    if (
        authorization.get("approved_stages") != ["diagnostic_evaluation"]
        or authorization.get("approved_splits") != [DIAGNOSTIC_SPLIT]
        or authorization.get("approved_modes") != ["oracle_conditioned", "autonomous"]
        or authorization.get("permutation_mode") != "oracle_conditioned"
        or authorization.get("approved_seeds") != list(_DIAGNOSTIC_SEEDS)
        or sorted(checkpoints) != list(_DIAGNOSTIC_SEEDS)
        or authorization.get("required_checkpoint_step") != 2500
        or authorization.get("protocol_sha256") != protocol_hash
        or protocol.get("seeds", {}).get("model") != list(_DIAGNOSTIC_SEEDS)
        or protocol.get("evaluation", {}).get("failure_split") != DIAGNOSTIC_SPLIT
        or protocol.get("evaluation", {}).get("permutation_graphs_per_split") != 20
        or protocol.get("evaluation", {}).get("float_tolerance") != 1e-5
    ):
        raise EvaluationAuthorizationError("diagnostic checkpoint, protocol, or split scope does not match")
    if (
        device_name != "cpu" or torch.get_num_threads() != 8 or torch.get_default_dtype() != torch.float32
        or authorization.get("device") != "cpu"
        or authorization.get("precision") != "FP32"
        or authorization.get("cpu_math_threads") != 8
    ):
        raise EvaluationAuthorizationError("diagnostic evaluation requires CPU FP32 and eight math threads")
    if authorization.get("budget") != DIAGNOSTIC_BUDGET:
        raise EvaluationAuthorizationError("diagnostic execution budget does not match")
    if Path(str(authorization.get("output_dir", ""))).resolve() != output or output.exists():
        raise EvaluationAuthorizationError("diagnostic output must be a fresh, authorized campaign directory")
    hashes = authorization.get("checkpoint_sha256_by_seed")
    if (
        not isinstance(hashes, dict) or set(hashes) != {str(seed) for seed in _DIAGNOSTIC_SEEDS}
        or len({str(value) for value in hashes.values()}) != 3
        or not all(_valid_sha256(value) for value in hashes.values())
        or not all(_valid_sha256(authorization.get(key)) for key in (
            "dataset_generation_protocol_sha256", "dataset_content_sha256",
            "dataset_manifest_sha256", "checkpoint_parent_content_sha256",
        ))
    ):
        raise EvaluationAuthorizationError("diagnostic dataset or checkpoint identities are incomplete")
    graph_ids = authorization.get("graph_ids")
    permutations = authorization.get("permutations")
    if (
        not isinstance(graph_ids, list) or len(graph_ids) != 120
        or not all(isinstance(item, str) and item for item in graph_ids)
        or len(set(graph_ids)) != 120
        or not isinstance(permutations, list) or len(permutations) != 20
        or any(
            not isinstance(item, dict) or set(item) != {"graph_id", "seed"}
            or item["graph_id"] not in graph_ids
            or type(item["seed"]) is not int or not 0 <= item["seed"] < 2**64
            for item in permutations
        )
        or len({item["graph_id"] for item in permutations}) != 20
    ):
        raise EvaluationAuthorizationError("diagnostic graph order or permutation preselection does not match")
    weights = authorization.get("weights")
    if not isinstance(weights, dict) or set(weights) != {"visited", "frontier"} or any(
        type(value) not in {float, int} or not math.isfinite(value) or not 1 <= value <= 100
        for value in weights.values()
    ):
        raise EvaluationAuthorizationError("diagnostic loss requires the frozen training weights")
    return authorization


def _verified_bytes(path: Path, expected: str) -> bytes:
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest() != expected:
        raise EvaluationAuthorizationError(f"diagnostic identity mismatch: {path.name}")
    return value


def _diagnostic_checkpoint(payload: bytes, protocol_hash: str, parent_hash: str, seed: int) -> BFSMPNNGru:
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (
        not isinstance(saved, dict) or saved.get("protocol_sha256") != protocol_hash
        or saved.get("dataset_manifest_sha256") != parent_hash
        or saved.get("stage") != "main" or saved.get("seed") != seed or saved.get("step") != 2500
    ):
        raise EvaluationAuthorizationError("diagnostic checkpoint metadata does not match")
    state = saved.get("model")
    if not isinstance(state, dict) or not all(
        isinstance(value, Tensor) and value.dtype == torch.float32
        and value.device.type == "cpu" and bool(torch.isfinite(value).all())
        for value in state.values()
    ):
        raise EvaluationAuthorizationError("diagnostic checkpoint must contain finite CPU FP32 tensors")
    model = BFSMPNNGru()
    if count_trainable_parameters(model) != 42_498:
        raise RuntimeError("runtime parameter count changed")
    model.load_state_dict(state)
    return model.eval()


def _read_npz(source: Path | io.BytesIO) -> dict[str, np.ndarray]:
    with np.load(source, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _diagnostic_inputs(dataset_dir: Path, auth: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    manifest = json.loads(_verified_bytes(dataset_dir / "manifest.json", auth["dataset_manifest_sha256"]))
    if (
        manifest.get("protocol_sha256") != auth["dataset_generation_protocol_sha256"]
        or manifest.get("content_sha256") != auth["dataset_content_sha256"]
        or manifest.get("milestone") != "D2" or manifest.get("milestone_splits") != [DIAGNOSTIC_SPLIT]
        or manifest.get("counts", {}).get("graphs") != 120
        or manifest.get("isolation", {}).get("ood_generated") is not False
        or manifest.get("isolation", {}).get("ood_opened") is not False
        or set(manifest.get("files", ())) != {"inputs.npz", "targets.npz"}
        or not isinstance(manifest.get("instances"), list)
    ):
        raise EvaluationAuthorizationError("dataset is not the frozen D2 diagnostic split")
    inputs = _read_npz(io.BytesIO(_verified_bytes(dataset_dir / "inputs.npz", manifest["files"]["inputs.npz"])))
    graph_ids = inputs["graph_id"].tolist()
    if (
        graph_ids != auth["graph_ids"]
        or set(inputs["split"]) != {DIAGNOSTIC_SPLIT}
        or [row["graph_id"] for row in manifest["instances"]] != graph_ids
        or [row["family"] for row in manifest["instances"]] != inputs["family"].tolist()
        or any("ood" in value.lower() for key in ("graph_id", "split", "family") for value in inputs[key].tolist())
    ):
        raise EvaluationAuthorizationError("diagnostic input labels or graph order do not match authorization")
    selected = {item["graph_id"] for item in auth["permutations"]}
    rows = [row for row in manifest["instances"] if row["graph_id"] in selected]
    if not any(row["directed"] for row in rows) or not any(row["family"] == "disconnected" for row in rows):
        raise EvaluationAuthorizationError("permutation selection must include directed and disconnected graphs")
    return manifest, inputs


def _write_diagnostic_json(path: Path, value: Any) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"persisted diagnostic report differs: {path.name}")
        return
    with path.with_suffix(path.suffix + ".tmp").open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    path.with_suffix(path.suffix + ".tmp").replace(path)


def _write_diagnostic_npz(path: Path, values: dict[str, np.ndarray]) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **values)  # type: ignore[arg-type]
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _ledger_event(directory: Path, event: dict[str, Any]) -> None:
    with (directory / "execution.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _reserve_rollouts(
    directory: Path, spent: Counter[str], counts: dict[str, int], *, seed: int, filename: str,
    graph_ids: list[str], kind: str, rounds: int,
) -> None:
    if any(spent[key] + value > DIAGNOSTIC_BUDGET[key] for key, value in counts.items()):
        raise EvaluationAuthorizationError("diagnostic execution budget exhausted")
    _ledger_event(directory, {"event": "started", "seed": seed, "kind": kind, "counts": counts,
                              "graph_ids": graph_ids, "prediction_file": filename, "padded_rounds": rounds})
    spent.update(counts)


def _forward_diagnostic(
    directory: Path, spent: Counter[str], model: BFSMPNNGru, batch: GraphBatch, *,
    seed: int, filename: str, graph_ids: list[str], kind: str, counts: dict[str, int],
    permutations: Tensor | None = None,
) -> None:
    rounds = batch.visited.size(1) - 1
    _reserve_rollouts(directory, spent, counts, seed=seed, filename=filename,
                      graph_ids=graph_ids, kind=kind, rounds=rounds)
    oracle = kind != "primary_autonomous_rollouts"
    with torch.inference_mode():
        output = model(
            batch.edge_index, batch.edge_batch, batch.node_mask, batch.source,
            mode="oracle_conditioned" if oracle else "autonomous",
            steps=rounds,
            visited_sequence=batch.visited[:, :-1] if oracle else None,
            frontier_sequence=batch.frontier[:, :-1] if oracle else None,
        )
    arrays = {name: getattr(output, name).numpy() for name in _ROLLOUT_FIELDS}
    if permutations is not None:
        arrays["old_to_new"] = permutations.numpy()
    _write_diagnostic_npz(directory / filename, arrays)
    _ledger_event(directory, {"event": "persisted", "seed": seed, "kind": kind,
                              "prediction_file": filename, "recurrent_rounds": rounds})


def _permute_diagnostic_batch(
    batch: GraphBatch, permutation_seeds: list[int]
) -> tuple[GraphBatch, Tensor]:
    labels = torch.arange(batch.node_mask.size(1)).expand(batch.node_mask.size(0), -1).clone()
    for index, (nodes, seed) in enumerate(zip(batch.num_nodes.tolist(), permutation_seeds, strict=True)):
        labels[index, :nodes] = torch.from_numpy(np.random.default_rng(seed).permutation(nodes))
    old_by_new = labels.argsort(dim=1)
    target_indices = old_by_new[:, None, :].expand_as(batch.visited)
    return replace(
        batch,
        edge_index=labels[batch.edge_batch.unsqueeze(0), batch.edge_index],
        source=labels.gather(1, batch.source[:, None]).squeeze(1),
        visited=batch.visited.gather(2, target_indices), frontier=batch.frontier.gather(2, target_indices),
    ), labels


def _prediction_groups(auth: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    lookup = {name: index for index, name in enumerate(auth["graph_ids"])}
    chosen = np.array([lookup[row["graph_id"]] for row in auth["permutations"]], dtype=np.int64)
    remainder = np.setdiff1d(np.arange(120), chosen)
    return chosen, remainder


def _capture_diagnostic_seed(
    dataset: Phase1ADataset, directory: Path, spent: Counter[str], model: BFSMPNNGru,
    seed: int, auth: dict[str, Any],
) -> None:
    for partition, indices in zip(("selected", "remainder"), _prediction_groups(auth), strict=True):
        batch = make_graph_batch(dataset, indices, device=torch.device("cpu"))
        graph_ids = dataset.inputs["graph_id"][indices].tolist()
        count = len(graph_ids)
        for mode in ("oracle", "autonomous"):
            kind = f"primary_{mode}_rollouts"
            counts = {kind: count, "model_forward_calls": 1}
            if mode == "oracle":
                counts["primary_pairs"] = count
            _forward_diagnostic(
                directory, spent, model, batch, seed=seed, filename=f"{seed}_{partition}_{mode}.npz",
                graph_ids=graph_ids, kind=kind, counts=counts,
            )
        if partition == "selected":
            permuted, labels = _permute_diagnostic_batch(batch, [row["seed"] for row in auth["permutations"]])
            _forward_diagnostic(
                directory, spent, model, permuted, seed=seed, filename=f"{seed}_permuted.npz",
                graph_ids=graph_ids, kind="permutation_oracle_rollouts",
                counts={"permutation_pairs": count, "permutation_oracle_rollouts": count, "model_forward_calls": 1},
                permutations=labels,
            )


def _primary_predictions(directory: Path, seed: int, auth: dict[str, Any]) -> dict[str, np.ndarray] | None:
    final = directory / f"raw_seed{seed}.npz"
    if final.exists():
        return _read_npz(final)
    parts = {
        (partition, mode): directory / f"{seed}_{partition}_{mode}.npz"
        for partition in ("selected", "remainder") for mode in ("oracle", "autonomous")
    }
    if not all(path.is_file() for path in parts.values()):
        return None
    arrays = _read_npz(directory / "graphs.npz")
    _, steps, nodes = arrays["target_visited"].shape
    padded = (120, steps, nodes)
    for partition, indices in zip(("selected", "remainder"), _prediction_groups(auth), strict=True):
        for mode in ("oracle", "autonomous"):
            for name, data in _read_npz(parts[partition, mode]).items():
                key = f"{mode}_{name}"
                if key not in arrays:
                    arrays[key] = np.zeros(padded, dtype=data.dtype)
                arrays[key][indices, :data.shape[1], :data.shape[2]] = data
    _write_diagnostic_npz(final, arrays)
    return arrays


def _diagnostic_permutation_result(
    directory: Path, seed: int, predictions: dict[str, np.ndarray], auth: dict[str, Any],
) -> dict[str, Any] | None:
    permuted_path = directory / f"{seed}_permuted.npz"
    if not permuted_path.is_file():
        return None
    permuted = _read_npz(permuted_path)
    selected, _ = _prediction_groups(auth)
    rows = []
    for ordinal, i in enumerate(selected):
        n = int(predictions["num_nodes"][i])
        original = np.s_[i, :n, :n]
        moved = np.s_[ordinal, :n, :n]
        old_to_new = permuted["old_to_new"][ordinal, :n]
        hard_bad = (
            predictions["oracle_corrected_visited"][original]
            != permuted["corrected_visited"][moved][:, old_to_new]
        ) | (
            predictions["oracle_derived_frontier"][original]
            != permuted["derived_frontier"][moved][:, old_to_new]
        )
        error = np.abs(
            predictions["oracle_raw_logits"][original] - permuted["raw_logits"][moved][:, old_to_new]
        )
        delta = float(error.max())
        affected = np.flatnonzero((hard_bad | (error > 1e-5)).any(axis=1)) + 1
        rows.append({"graph_id": str(predictions["graph_id"][i]), "permutation_seed": auth["permutations"][ordinal]["seed"],
                     "hard_state_mismatches": int(hard_bad.sum()), "max_abs_visited_logit_error": delta,
                     "affected_rounds": affected.tolist()})
    total = sum(row["hard_state_mismatches"] for row in rows)
    maximum = max(row["max_abs_visited_logit_error"] for row in rows)
    return {"mode": "oracle_conditioned", "primary_reference_reused": True, "graphs": len(rows),
            "hard_state_mismatches": total, "max_abs_visited_logit_error": maximum,
            "pass": total == 0 and maximum <= 1e-5, "per_graph": rows}


def assemble_diagnostic_campaign(output_dir: str | Path) -> dict[str, Any]:
    """Rebuild reports from persisted arrays and reservations, with no model execution."""
    directory = Path(output_dir)
    contract = json.loads((directory / "contract.json").read_text(encoding="utf-8"))
    auth = contract["authorization"]
    ledger_path = directory / "execution.jsonl"
    entries = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()] if ledger_path.exists() else []
    started = [event for event in entries if event["event"] == "started"]
    persisted = {event["prediction_file"]: event for event in entries if event["event"] == "persisted"}
    totals: Counter[str] = Counter()
    completed: Counter[str] = Counter()
    for event in started:
        totals.update(event["counts"])
        if event["prediction_file"] in persisted:
            completed.update(event["counts"])
    if any(value > DIAGNOSTIC_BUDGET.get(key, -1) for key, value in totals.items()):
        raise EvaluationAuthorizationError("persisted diagnostic ledger exceeds authorization")
    reports = {}
    labels = {}
    for seed in _DIAGNOSTIC_SEEDS:
        primary = _primary_predictions(directory, seed, auth)
        if primary is None:
            continue
        metrics = diagnostic_metrics(primary, evaluation_weights=tuple(contract["loss_weights"]))
        features, failure_labels = diagnostic_features(primary)
        permutation = _diagnostic_permutation_result(directory, seed, primary, auth)
        _write_diagnostic_json(directory / f"metrics_seed{seed}.json", metrics)
        _write_diagnostic_json(directory / f"features_seed{seed}.json", features)
        _write_diagnostic_json(directory / f"failure_labels_seed{seed}.json", failure_labels)
        if permutation is not None:
            _write_diagnostic_json(directory / f"permutation_seed{seed}.json", permutation)
        reports[str(seed)] = {"primary": "COMPLETE", "permutation": permutation is not None,
                              "g4_d2": permutation["pass"] if permutation else None}
        labels[seed] = failure_labels
    overlap = diagnostic_failure_overlap(labels) if len(labels) == 3 else None
    if overlap is not None:
        _write_diagnostic_json(directory / "failure_overlap.json", overlap)
    is_complete = (
        len(reports) == 3 and all(value["permutation"] for value in reports.values())
        and all(completed[key] == budget for key, budget in DIAGNOSTIC_BUDGET.items())
    )
    result = {"status": "COMPLETE" if is_complete else "INCOMPLETE", "seeds": reports,
              "attempted": {key: totals[key] for key in DIAGNOSTIC_BUDGET},
              "completed": {key: completed[key] for key in DIAGNOSTIC_BUDGET},
              "unpersisted_forward_attempts": [event for event in started if event["prediction_file"] not in persisted],
              "registered_permutation_reference_reuse": 60 if is_complete else sum(
                  len(event["graph_ids"]) for event in started if event["kind"] == "permutation_oracle_rollouts"
              ),
              "completed_recurrent_rounds_across_model_calls": sum(event["recurrent_rounds"] for event in persisted.values())}
    _write_diagnostic_json(directory / "summary.json", result)
    return result


def run_diagnostic_campaign(
    protocol: dict[str, Any], protocol_hash: str, authorization: dict[str, Any] | None, *,
    dataset_dir: str | Path, checkpoints: dict[int, Path], output_dir: str | Path, device_name: str = "cpu",
) -> dict[str, Any]:
    directory = Path(output_dir).resolve()
    auth = _diagnostic_authorization(protocol, protocol_hash, authorization, checkpoints, directory, device_name)
    store = Path(dataset_dir)
    manifest, inputs = _diagnostic_inputs(store, auth)
    models = {}
    for seed in _DIAGNOSTIC_SEEDS:
        payload = _verified_bytes(checkpoints[seed], auth["checkpoint_sha256_by_seed"][str(seed)])
        models[seed] = _diagnostic_checkpoint(payload, protocol_hash, auth["checkpoint_parent_content_sha256"], seed)
    directory.mkdir(parents=True)
    loss = [auth["weights"]["visited"], auth["weights"]["frontier"], protocol["training"]["loss_weights"]["frontier_aux"]]
    _write_diagnostic_json(directory / "contract.json", {"authorization": auth, "loss_weights": loss})
    spent: Counter[str] = Counter()
    try:
        targets = _read_npz(io.BytesIO(_verified_bytes(store / "targets.npz", manifest["files"]["targets.npz"])))
        if dataset_content_hash(inputs, targets) != auth["dataset_content_sha256"]:
            raise EvaluationAuthorizationError("diagnostic dataset content hash does not match")
        features = {key: inputs[key] for key in ("graph_id", "family", "num_nodes", "source", "arc_ptr", "edge_index", "node_mask")}
        features.update({
            "directed": np.array([row["directed"] for row in manifest["instances"]], dtype=bool),
            "time_mask": inputs["time_mask"][:, 1:], "target_visited": targets["visited"][:, 1:],
            "target_frontier": targets["frontier"][:, 1:], "target_first_reach": targets["first_reach"],
            "reachable": targets["reachable"], "depth": targets["depth"], "convergence_step": targets["convergence_step"],
            "initial_visited": targets["visited"][:, 0],
        })
        _write_diagnostic_npz(directory / "graphs.npz", features)
        dataset = Phase1ADataset(inputs, targets, manifest)
        for seed in _DIAGNOSTIC_SEEDS:
            _capture_diagnostic_seed(dataset, directory, spent, models[seed], seed, auth)
        return assemble_diagnostic_campaign(directory)
    except Exception as error:
        _write_diagnostic_json(directory / "execution_failure.json", {
            "exception": type(error).__name__, "message": str(error), "started_counts": dict(spent),
        })
        raise


def _diagnostic_ratio(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def _diagnostic_finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _diagnostic_visited(
    predicted: torch.Tensor, target: torch.Tensor, nodes: torch.Tensor, rounds: torch.Tensor,
) -> dict[str, Any]:
    result = balanced_visited_accuracy(predicted, target, nodes, rounds)
    tp, tn = result.true_positive, result.true_negative
    fp, fn = result.false_positive, result.false_negative
    return {
        "balanced_accuracy": _diagnostic_finite(result.balanced_accuracy),
        "tpr": _diagnostic_ratio(tp, tp + fn),
        "tnr": _diagnostic_ratio(tn, tn + fp),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "positive_class_count": tp + fn,
        "negative_class_count": tn + fp,
        "state_accuracy": _diagnostic_ratio(tp + tn, tp + tn + fp + fn),
        "state_errors": fp + fn,
    }


def _diagnostic_frontier(
    predicted: torch.Tensor, target: torch.Tensor, nodes: torch.Tensor,
    rounds: torch.Tensor, terminal: torch.Tensor,
) -> dict[str, Any]:
    result = frontier_metrics(predicted, target, nodes, rounds)
    target_nonempty = (target & nodes[:, None, :]).any(dim=2) & rounds
    predicted_nonempty = (predicted & nodes[:, None, :]).any(dim=2) & rounds
    eligible_empty = rounds & ~target_nonempty
    empty_correct = eligible_empty & ~predicted_nonempty
    row = torch.arange(len(terminal))
    terminal_valid = rounds[row, terminal - 1] & ~target_nonempty[row, terminal - 1]
    return {
        "true_positive": result.true_positive,
        "false_positive": result.false_positive,
        "false_negative": result.false_negative,
        "precision": _diagnostic_ratio(result.true_positive, result.true_positive + result.false_positive),
        "recall": _diagnostic_ratio(result.true_positive, result.true_positive + result.false_negative),
        "f1": _diagnostic_finite(result.f1),
        "f1_confusion_numerator": 2 * result.true_positive,
        "f1_confusion_denominator": 2 * result.true_positive + result.false_positive + result.false_negative,
        "nonempty_target_rounds": int(target_nonempty.sum()),
        "nonempty_predicted_rounds": int(predicted_nonempty.sum()),
        "eligible_graph_rounds": int(rounds.sum()),
        "empty_frontier_accuracy": _diagnostic_ratio(int(empty_correct.sum()), int(eligible_empty.sum())),
        "terminal_empty_accuracy": _diagnostic_ratio(
            int((terminal_valid & ~predicted_nonempty[row, terminal - 1]).sum()), int(terminal_valid.sum())
        ),
    }


def _diagnostic_unreachable(
    predicted: torch.Tensor, reachable: torch.Tensor, nodes: torch.Tensor, rounds: torch.Tensor,
) -> dict[str, Any]:
    unreachable = nodes & ~reachable
    denominator = int(unreachable.sum())
    ever = ((predicted & rounds[:, :, None]).any(dim=1) & unreachable).sum()
    final = (predicted[torch.arange(len(rounds)), rounds.sum(dim=1) - 1] & unreachable).sum()
    return {
        "ever_false_positive": _diagnostic_ratio(int(ever), denominator),
        "final_false_positive": _diagnostic_ratio(int(final), denominator),
    }


def _diagnostic_reach(
    predicted: torch.Tensor, target: torch.Tensor, reachable: torch.Tensor, nodes: torch.Tensor,
) -> dict[str, Any]:
    metrics = reach_error_metrics(predicted, target, reachable, nodes)
    observed = nodes & reachable & (predicted >= 0)
    signed = predicted[observed] - target[observed]
    return {
        **asdict(metrics),
        "rates": {
            label: _diagnostic_ratio(getattr(metrics, label), metrics.reachable_nodes)
            for label in ("premature", "delayed", "missed", "exact")
        },
        "signed_step_error_sum": int(signed.sum()),
        "signed_step_error_count": int(signed.numel()),
        "mean_signed_step_error": float(signed.double().mean()) if signed.numel() else None,
        "absolute_step_error_histogram": dict(sorted(Counter(signed.abs().tolist()).items())),
    }


def _diagnostic_first_error_summary(values: torch.Tensor) -> dict[str, Any]:
    errors = [value for value in values.tolist() if value >= 1]
    quantiles = np.quantile(errors, [0.25, 0.5, 0.75]).tolist() if errors else [None] * 3
    return {
        "error_free_graphs": _diagnostic_ratio(len(values) - len(errors), len(values)),
        "graphs_with_error": len(errors),
        "round_histogram": dict(sorted(Counter(errors).items())),
        "q25": quantiles[0],
        "median": quantiles[1],
        "q75": quantiles[2],
    }


def _diagnostic_error_curve(
    predicted: torch.Tensor, target: torch.Tensor, nodes: torch.Tensor, rounds: torch.Tensor,
) -> dict[str, Any]:
    curve: list[dict[str, Any]] = []
    for step in range(rounds.shape[1]):
        sl = slice(step, step + 1)
        counts = _diagnostic_visited(predicted[:, sl], target[:, sl], nodes, rounds[:, sl])
        state = counts["state_accuracy"]
        balanced = counts["balanced_accuracy"]
        curve.append({
            "round": step + 1,
            "hamming_error": _diagnostic_ratio(counts["state_errors"], state["denominator"]),
            "balanced_error": None if balanced is None else 1 - balanced,
            "positive_class_errors": _diagnostic_ratio(
                counts["false_negative"], counts["positive_class_count"]
            ),
            "negative_class_errors": _diagnostic_ratio(
                counts["false_positive"], counts["negative_class_count"]
            ),
        })
    curve = [point for point in curve if point["hamming_error"]["denominator"]]
    balanced_points = [float(point["balanced_error"]) for point in curve if point["balanced_error"] is not None]
    hamming_points = [float(point["hamming_error"]["rate"]) for point in curve]

    lengths = rounds.sum(dim=1)
    positions = torch.arange(len(nodes))
    mismatch = (predicted != target) & nodes[:, None, :]
    endpoint_errors = int(mismatch[positions, lengths - 1].sum())
    hamming_by_graph_round = mismatch.sum(dim=2).double() / nodes.sum(dim=1)[:, None]
    hamming_by_graph_round *= rounds
    # Trapezoidal area over rounds 0..n_g. The provided source-only state is exact at t=0.
    area = (hamming_by_graph_round.sum(dim=1) - hamming_by_graph_round[
        positions, lengths - 1
    ] / 2.0) / lengths
    return {
        "rounds": curve,
        "mean_round_hamming_error": float(np.mean(hamming_points)),
        "mean_round_balanced_error": float(np.mean(balanced_points)) if balanced_points else None,
        "rounds_with_both_classes": len(balanced_points),
        "first_round": curve[0],
        "middle_round": curve[(len(curve) - 1) // 2],
        "last_pooled_round": curve[-1],
        "final_node_count_horizon_error": _diagnostic_ratio(endpoint_errors, int(nodes.sum())),
        "graph_mean_error_auc": float(area.mean()),
    }


def _diagnostic_subgroups(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        key: defaultdict(list) for key in (
            "family", "bfs_depth", "size", "density", "directedness", "reachability", "first_error_round",
        )
    }
    for row in rows:
        n = row["num_nodes"]
        size = "<8" if n < 8 else "8-15" if n <= 15 else "16-23" if n <= 23 else "24-31" if n <= 31 else str(n)
        d = row["density"]
        density = "<0.10" if d < 0.10 else "0.10-<0.20" if d < 0.20 else "0.20-<0.30" if d < 0.30 else ">=0.30"
        fraction = row["reachable_nodes"] / n
        reach = "all" if fraction == 1 else "0.75-<1.00" if fraction >= 0.75 else "0.50-<0.75" if fraction >= 0.50 else "<0.50"
        round_ = row["autonomous"]["first_error_round"]
        for key, label in (
            ("family", row["family"]), ("bfs_depth", str(row["bfs_depth"])),
            ("size", size), ("density", density),
            ("directedness", "directed" if row["directed"] else "undirected"),
            ("reachability", reach), ("first_error_round", str(round_) if round_ is not None else "none"),
        ):
            groups[key][label].append(row)

    output: dict[str, dict[str, Any]] = {}
    for axis, groups_by_label in groups.items():
        output[axis] = {}
        for label, members in sorted(groups_by_label.items()):
            n = len(members)
            exact = sum(item["autonomous"]["graph_exact"] for item in members)
            output[axis][label] = {
                "graphs": n,
                "autonomous_graph_exact_first_reach": _diagnostic_ratio(exact, n),
                "autonomous_graph_failures": n - exact,
                "oracle_raw_state_errors": sum(item["oracle"]["raw_state_errors"] for item in members),
                "autonomous_raw_state_errors": sum(item["autonomous"]["raw_state_errors"] for item in members),
                "autonomous_corrected_state_errors": sum(
                    item["autonomous"]["corrected_state_errors"] for item in members
                ),
                "eligible_node_rounds": sum(item["num_nodes"] ** 2 for item in members),
            }
    return output


def diagnostic_metrics(
    predictions: dict[str, np.ndarray], *, evaluation_weights: tuple[float, float, float],
) -> dict[str, Any]:
    """Recover one seed's primary metrics solely from persisted D2 arrays."""
    if any(not math.isfinite(weight) or weight <= 0 for weight in evaluation_weights):
        raise ValueError("evaluation loss weights must be finite and positive")
    visited_weight, frontier_weight, frontier_scale = evaluation_weights
    nodes = torch.as_tensor(predictions["node_mask"], dtype=torch.bool)
    rounds = torch.as_tensor(predictions["time_mask"], dtype=torch.bool)
    lengths = torch.as_tensor(predictions["num_nodes"], dtype=torch.long)
    initial = torch.as_tensor(predictions["initial_visited"], dtype=torch.bool)
    terminal = torch.as_tensor(predictions["convergence_step"], dtype=torch.long)
    target_first = torch.as_tensor(predictions["target_first_reach"], dtype=torch.long)
    reachable = torch.as_tensor(predictions["reachable"], dtype=torch.bool)
    target_visited = torch.as_tensor(predictions["target_visited"], dtype=torch.bool)
    target_frontier = torch.as_tensor(predictions["target_frontier"], dtype=torch.bool)
    if nodes.ndim != 2 or rounds.ndim != 2 or not len(nodes):
        raise ValueError("diagnostic predictions need nonempty graph, node, and round axes")
    batch, width = nodes.shape
    steps = rounds.shape[1]
    if (
        lengths.shape != (batch,) or not bool(((lengths >= 1) & (lengths <= min(width, steps))).all())
        or initial.shape != nodes.shape or reachable.shape != nodes.shape or target_first.shape != nodes.shape
        or terminal.shape != (batch,) or not bool(((terminal >= 1) & (terminal <= lengths)).all())
        or not torch.equal(nodes, torch.arange(width)[None, :] < lengths[:, None])
        or not torch.equal(rounds, torch.arange(steps)[None, :] < lengths[:, None])
        or target_visited.shape != (batch, steps, width) or target_frontier.shape != target_visited.shape
    ):
        raise ValueError("diagnostic prediction shapes or graph-size masks do not match")
    if any(predictions[key].shape != (batch,) for key in ("graph_id", "family", "source", "directed", "depth")):
        raise ValueError("diagnostic graph metadata does not match prediction order")
    graph_ids = predictions["graph_id"].tolist()
    if len(set(graph_ids)) != batch:
        raise ValueError("diagnostic graph IDs must be unique")
    ptr = predictions["arc_ptr"]
    edge_index = predictions["edge_index"]
    if (
        ptr.shape != (batch + 1,) or ptr[0] != 0 or np.any(np.diff(ptr) < 0)
        or edge_index.shape != (2, int(ptr[-1]))
    ):
        raise ValueError("diagnostic edge pointer inventory is invalid")

    eligible = nodes[:, None, :] & rounds[:, :, None]
    rows: list[dict[str, Any]] = []
    for index, graph_id in enumerate(graph_ids):
        n = int(lengths[index])
        arcs = int(ptr[index + 1] - ptr[index])
        directed = bool(predictions["directed"][index])
        rows.append({
            "graph_id": str(graph_id),
            "family": str(predictions["family"][index]),
            "num_nodes": n,
            "source": int(predictions["source"][index]),
            "bfs_depth": int(predictions["depth"][index]),
            "directed": directed,
            "num_edges": arcs if directed else arcs // 2,
            "density": arcs / (n * (n - 1)) if n > 1 else 0.0,
            "reachable_nodes": int((reachable[index] & nodes[index]).sum()),
            "true_first_reach": target_first[index, :n].tolist(),
            "true_terminal_round": int(terminal[index]),
        })

    modes: dict[str, Any] = {}
    for mode in ("oracle", "autonomous"):
        names = (
            "raw_logits", "raw_visited", "corrected_visited", "derived_frontier",
            "aux_frontier_logits", "aux_frontier_pred", "monotonicity_interventions",
        )
        tensors = {key: torch.as_tensor(predictions[f"{mode}_{key}"]) for key in names}
        if any(value.shape != target_visited.shape for value in tensors.values()):
            raise ValueError(f"{mode} prediction arrays have inconsistent shapes")
        raw_logits, aux_logits = tensors["raw_logits"], tensors["aux_frontier_logits"]
        if not all(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all())
                   for tensor in (raw_logits, aux_logits)):
            raise ValueError(f"{mode} persisted logits must be finite FP32")
        raw, corrected = tensors["raw_visited"].bool(), tensors["corrected_visited"].bool()
        derived, auxiliary = tensors["derived_frontier"].bool(), tensors["aux_frontier_pred"].bool()
        interventions = tensors["monotonicity_interventions"].bool()
        if not torch.equal(raw[eligible], raw_logits[eligible] > 0) or not torch.equal(
            auxiliary[eligible], aux_logits[eligible] > 0
        ):
            raise ValueError(f"{mode} saved thresholded states disagree with logits")

        predicted = first_reach_from_rollout(initial, corrected, lengths)
        raw_predicted = first_reach_from_rollout(initial, raw, lengths)
        exact = graph_exact_first_reach(predicted, target_first, nodes)
        raw_exact = graph_exact_first_reach(raw_predicted, target_first, nodes)
        errors = first_error_step(corrected, target_visited, nodes, rounds)
        raw_errors = first_error_step(raw, target_visited, nodes, rounds)
        empty = ~((derived & nodes[:, None, :]).any(dim=2)) & rounds
        convergence = torch.where(
            empty, torch.arange(1, steps + 1)[None, :], steps + 1
        ).min(dim=1).values
        correction_counts = monotonicity_intervention_metrics(interventions, nodes, rounds)
        benefit = (raw != target_visited) & (corrected == target_visited) & eligible
        harm = (raw == target_visited) & (corrected != target_visited) & eligible

        visited_loss = masked_binary_cross_entropy(
            raw_logits, target_visited, eligible, positive_weight=visited_weight
        )
        frontier_loss = masked_binary_cross_entropy(
            aux_logits, target_frontier, eligible, positive_weight=frontier_weight
        )
        modes[mode] = {
            "raw_visited": _diagnostic_visited(raw, target_visited, nodes, rounds),
            "corrected_visited": _diagnostic_visited(corrected, target_visited, nodes, rounds),
            "derived_frontier": _diagnostic_frontier(derived, target_frontier, nodes, rounds, terminal),
            "auxiliary_frontier": _diagnostic_frontier(auxiliary, target_frontier, nodes, rounds, terminal),
            "graph_exact_first_reach": _diagnostic_ratio(int(exact.sum()), batch),
            "raw_graph_exact_first_reach": _diagnostic_ratio(int(raw_exact.sum()), batch),
            "reach_errors": _diagnostic_reach(predicted, target_first, reachable, nodes),
            "unreachable": _diagnostic_unreachable(corrected, reachable, nodes, rounds),
            "raw_unreachable": _diagnostic_unreachable(raw, reachable, nodes, rounds),
            "monotonicity_interventions": {
                **_diagnostic_ratio(int(correction_counts["count"]), int(correction_counts["eligible_node_rounds"])),
                "errors_corrected": int(benefit.sum()),
                "errors_introduced": int(harm.sum()),
            },
            "first_corrected_error": _diagnostic_first_error_summary(errors),
            "first_raw_error": _diagnostic_first_error_summary(raw_errors),
            "convergence_agreement": _diagnostic_ratio(int((convergence == terminal).sum()), batch),
            "error_curve": _diagnostic_error_curve(
                raw if mode == "oracle" else corrected, target_visited, nodes, rounds
            ),
            "evaluation_loss": {
                "total": float(visited_loss + frontier_scale * frontier_loss), "visited": float(visited_loss),
                "auxiliary_frontier": float(frontier_loss), "eligible_node_rounds": int(eligible.sum()),
            },
        }
        for i, row in enumerate(rows):
            n = row["num_nodes"]
            real = slice(0, n)
            unreachable = ~reachable[i, real]
            row[mode] = {
                "graph_exact": bool(exact[i]),
                "raw_graph_exact": bool(raw_exact[i]),
                "first_reach": predicted[i, real].tolist(),
                "raw_first_reach": raw_predicted[i, real].tolist(),
                "first_reach_mismatch_nodes": (
                    (predicted[i, real] != target_first[i, real]).nonzero(as_tuple=True)[0].tolist()
                ),
                "raw_state_errors": int((raw[i, real, real] != target_visited[i, real, real]).sum()),
                "corrected_state_errors": int((corrected[i, real, real] != target_visited[i, real, real]).sum()),
                "first_error_round": int(errors[i]) if int(errors[i]) >= 1 else None,
                "first_raw_error_round": int(raw_errors[i]) if int(raw_errors[i]) >= 1 else None,
                "predicted_convergence_round": int(convergence[i]) if int(convergence[i]) <= n else None,
                "reach_errors": asdict(reach_error_metrics(
                    predicted[i : i + 1], target_first[i : i + 1], reachable[i : i + 1], nodes[i : i + 1]
                )),
                "unreachable_false_positive_nodes": (
                    (corrected[i, real, real].any(dim=0) & unreachable).nonzero(as_tuple=True)[0].tolist()
                ),
                "monotonicity_interventions": int((interventions[i] & eligible[i]).sum()),
                "errors_corrected_by_monotonicity": int(benefit[i].sum()),
                "errors_introduced_by_monotonicity": int(harm[i].sum()),
            }

    labels = [{"graph_id": row["graph_id"], "label": int(not row["autonomous"]["graph_exact"])} for row in rows]
    return {
        "graphs": batch,
        "eligible_node_rounds": int(eligible.sum()),
        "modes": modes,
        "per_graph": rows,
        "subgroups": _diagnostic_subgroups(rows),
        "autonomous_failure_labels": labels,
        "autonomous_failures": sum(label["label"] for label in labels),
        "evaluation_loss_weights": {
            "visited_positive": visited_weight, "frontier_positive": frontier_weight,
            "frontier_auxiliary_scale": frontier_scale,
            "provenance": "frozen optimization-derived positive weights",
        },
    }


def _diagnostic_predictor_availability(
    rows: list[dict[str, Any]], labels: list[dict[str, Any]],
    feature_names: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Check the frozen insufficient-variation conditions without assigning any folds."""
    failures_by_graph = {row["graph_id"]: row["failure"] for row in labels}
    sets: dict[str, Any] = {}
    for name, columns in feature_names.items():
        undefined = {
            column: sum(row["features"][column] is None for row in rows) for column in columns
        }
        eligible = [
            row for row in rows if all(row["features"][column] is not None for column in columns)
        ]
        positives = sum(failures_by_graph[row["graph_id"]] for row in eligible)
        negatives = len(eligible) - positives
        prevalence = positives / len(eligible) if eligible else None
        groups = {row["structure_group"] for row in eligible}
        family_groups: dict[str, set[str]] = {}
        stratification: dict[str, dict[str, int]] = {}
        for row in eligible:
            family = row["family"]
            family_groups.setdefault(family, set()).add(row["structure_group"])
            cell = stratification.setdefault(family, {"failures": 0, "successes": 0})
            cell["failures" if failures_by_graph[row["graph_id"]] else "successes"] += 1
        reasons = []
        if positives == 0 or negatives == 0:
            reasons.append("degenerate_single_class" if eligible else "no_eligible_graphs")
        if positives < 10 or negatives < 10:
            reasons.append("fewer_than_10_failures_or_successes")
        if prevalence is not None and not 0.10 <= prevalence <= 0.90:
            reasons.append("failure_prevalence_outside_registered_interval")
        if len(groups) < 25:
            reasons.append("fewer_than_five_graph_groups_per_fold_on_average")
        sets[name] = {
            "feature_names": list(columns),
            "eligible_graphs": len(eligible),
            "excluded_graphs": len(rows) - len(eligible),
            "undefined_feature_counts": undefined,
            "failure_labels": {"positive": positives, "negative": negatives},
            "failure_prevalence": prevalence,
            "graph_groups": len(groups),
            "registered_folds": 5,
            "family_graph_groups": {family: len(values) for family, values in family_groups.items()},
            "family_label_counts": stratification,
            "families_too_small_for_each_fold": sorted(
                family for family, values in family_groups.items() if len(values) < 5
            ),
            "family_label_cells_too_small_for_each_fold": {
                family: sorted(label for label, count in counts.items() if count < 5)
                for family, counts in stratification.items()
                if min(counts.values()) < 5
            },
            "cv_status": "INCONCLUSIVE" if reasons else "NO_REGISTERED_FEASIBILITY_BLOCKER",
            "inconclusive_reasons": reasons,
        }
    return sets


def diagnostic_features(
    predictions: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract registered graph features and separate autonomous failure labels for one seed."""
    feature_names = {
        "P0_basic_structural": ("n", "m", "density"),
        "P1_oracle_depth": ("depth", "log1p_depth"),
        "P2_observable_topology": (
            "log1p_n", "log1p_m", "density", "mean_degree", "max_degree", "degree_variance",
            "weak_components", "clustering", "directed", "source_out_degree",
        ),
        "P3_oracle_local_error": (
            "mean_balanced_oracle_conditioned_error", "max_balanced_oracle_conditioned_error",
            "first_round_oracle_conditioned_error", "final_round_oracle_conditioned_error",
            "monotonicity_correction_rate",
        ),
    }
    feature_names["P4_combined_oracle_assisted"] = tuple(
        key for name in ("P1_oracle_depth", "P2_observable_topology", "P3_oracle_local_error")
        for key in feature_names[name]
    )

    rows: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    graph_ids = [str(value) for value in predictions["graph_id"]]
    if not graph_ids or len(graph_ids) != len(set(graph_ids)):
        raise ValueError("diagnostic features require one record per unique graph")
    for index, graph_id in enumerate(graph_ids):
        graph_size = int(predictions["num_nodes"][index])
        source = int(predictions["source"][index])
        directed = bool(predictions["directed"][index])
        start, end = predictions["arc_ptr"][index:index + 2]
        edges = predictions["edge_index"][:, int(start):int(end)]
        graph = SparseGraph(graph_size, edges, np.ones(edges.shape[1], dtype=np.int64), directed)
        graph_nx = graph.to_networkx()
        degree = graph.degree_sequence()
        projection = graph_nx.to_undirected()
        active_nodes = np.flatnonzero(predictions["node_mask"][index])
        active_rounds = np.flatnonzero(predictions["time_mask"][index])
        if not np.array_equal(active_nodes, np.arange(graph_size)) or not np.array_equal(
            active_rounds, np.arange(graph_size),
        ):
            raise ValueError(f"diagnostic graph {graph_id} masks do not preserve rounds 1 through n_g")
        valid = np.ix_(active_rounds, active_nodes)
        target = predictions["target_visited"][index][valid].astype(bool)
        raw = predictions["oracle_raw_visited"][index][valid].astype(bool)
        interventions = predictions["oracle_monotonicity_interventions"][index][valid]
        mismatch = raw != target
        positives = target.sum(axis=1)
        negatives = (~target).sum(axis=1)
        both_classes = (positives > 0) & (negatives > 0)
        false_negative = (mismatch & target).sum(axis=1)
        false_positive = (mismatch & ~target).sum(axis=1)
        balanced = 0.5 * (
            false_negative[both_classes] / positives[both_classes]
            + false_positive[both_classes] / negatives[both_classes]
        )
        depth = int(predictions["depth"][index])
        features = {
            "n": graph_size,
            "m": graph.num_edges,
            "density": float(nx.density(graph_nx)),
            "depth": depth,
            "log1p_depth": float(np.log1p(depth)),
            "log1p_n": float(np.log1p(graph_size)),
            "log1p_m": float(np.log1p(graph.num_edges)),
            "mean_degree": float(degree.mean()),
            "max_degree": int(degree.max()),
            "degree_variance": float(degree.var()),
            "weak_components": nx.number_connected_components(projection),
            "clustering": float(nx.average_clustering(projection)),
            "directed": int(directed),
            "source_out_degree": int(degree[source]),
            "mean_balanced_oracle_conditioned_error": float(balanced.mean()) if balanced.size else None,
            "max_balanced_oracle_conditioned_error": float(balanced.max()) if balanced.size else None,
            "first_round_oracle_conditioned_error": float(mismatch[0].mean()),
            "final_round_oracle_conditioned_error": float(mismatch[-1].mean()),
            "monotonicity_correction_rate": float(np.count_nonzero(interventions) / target.size),
        }
        rows.append({
            "graph_id": graph_id,
            "structure_group": graph.structure_hash(),
            "family": str(predictions["family"][index]),
            "p3_rounds_with_both_classes": int(balanced.size),
            "features": features,
        })

        corrected = predictions["autonomous_corrected_visited"][index][valid].astype(bool)
        initial = predictions["initial_visited"][index, active_nodes].astype(bool)
        visited = np.concatenate((initial[None, :], corrected), axis=0)
        first_reach = np.where(visited.any(axis=0), visited.argmax(axis=0), -1)
        truth = predictions["target_first_reach"][index, active_nodes]
        errors = int(np.count_nonzero(first_reach != truth))
        labels.append({
            "graph_id": graph_id,
            "failure": int(errors > 0),
            "normalized_first_reach_error": errors / graph_size,
            "first_reach_error_nodes": errors,
            "node_denominator": graph_size,
        })

    return {
        "feature_rows": rows,
        "availability": {
            "P0_basic_structural": "observable",
            "P1_oracle_depth": "oracle_assisted",
            "P2_observable_topology": "observable_deployable_only",
            "P3_oracle_local_error": "oracle_assisted",
            "P4_combined_oracle_assisted": "mixed_not_deployable",
        },
        "protocol_definitions": {
            "degree": "usual undirected degree or directed out-degree (SparseGraph degree_sequence)",
            "clustering": "mean local clustering on the undirected projection",
            "first_and_final_round_error": "raw Hamming error at rounds 1 and n_g with oracle inputs and latent carryover",
            "balanced_error": "raw error averaged over positive and negative classes; only rounds containing both",
            "monotonicity": "oracle-conditioned interventions divided by eligible node-rounds",
            "label": "corrected autonomous first-reach mismatch through n_g, including -1 unreachable sentinel",
            "grouping": "structure hash because accepted D2 has no isomorphic duplicates; family stratification with class balance where possible",
            "seed_policy": "seed 42 primary exploratory; 43 and 44 descriptive robustness; no row pooling",
        },
        "feasibility": _diagnostic_predictor_availability(rows, labels, feature_names),
        "folds_assigned": False,
        "predictors_fitted": 0,
    }, labels


def diagnostic_failure_overlap(labels_by_seed: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    """Describe cross-seed failure at shared graph identities without pooling rows."""
    seeds = sorted(labels_by_seed)
    if not seeds:
        raise ValueError("cross-seed overlap requires labels")
    assignments: dict[int, dict[str, bool]] = {}
    for seed, labels in labels_by_seed.items():
        by_id = {str(row["graph_id"]): bool(row["failure"]) for row in labels}
        if len(by_id) != len(labels):
            raise ValueError("cross-seed overlap requires unique graph identities")
        assignments[seed] = by_id
    ids = sorted(assignments[seeds[0]])
    if not ids or any(set(assignments[seed]) != set(ids) for seed in seeds):
        raise ValueError("cross-seed overlap requires the same graphs for each seed")
    failure_sets = {seed: {key for key, failure in assignments[seed].items() if failure}
                    for seed in seeds}
    patterns: dict[str, list[str]] = {}
    for graph_id in ids:
        pattern = "".join("1" if graph_id in failure_sets[seed] else "0" for seed in seeds)
        patterns.setdefault(pattern, []).append(graph_id)
    pairs = []
    for index, seed in enumerate(seeds):
        for other in seeds[index + 1:]:
            intersection = failure_sets[seed] & failure_sets[other]
            union = failure_sets[seed] | failure_sets[other]
            pairs.append({
                "seeds": [seed, other], "failures_in_both": len(intersection),
                "failures_in_either": len(union), "jaccard": len(intersection) / len(union) if union else None,
                "shared_failed_graph_ids": sorted(intersection),
            })
    return {
        "graph_count": len(ids),
        "seed_order_for_patterns": seeds,
        "failures_by_seed": {str(seed): len(failure_sets[seed]) for seed in seeds},
        "pattern_counts": {pattern: len(group) for pattern, group in patterns.items()},
        "pattern_graph_ids": patterns,
        "pairwise": pairs,
    }
