"""Fail-closed Phase 1A training infrastructure.

No training is executed by importing this module. The runner validates a
matching authorization before it loads dataset targets or constructs an
optimizer. Full training replication is outside the current authorization.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from data.dataset import content_hash, dataset_content_hash, file_sha256
from data.phase1a_train_view import (
    TRAIN_VIEW_EXTRACTION_VERSION,
    TRAIN_VIEW_INPUT_KEYS,
    TRAIN_VIEW_KIND,
    TRAIN_VIEW_ROLES,
    TRAIN_VIEW_TARGET_KEYS,
)
from evaluation.phase1a import (
    balanced_visited_accuracy,
    first_reach_from_rollout,
    graph_exact_first_reach,
)
from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters
from training.losses import bfs_loss, compute_positive_weights


class TrainingAuthorizationError(PermissionError):
    """Raised when training lacks an exact, matching authorization."""


@dataclass(frozen=True)
class Phase1ADataset:
    inputs: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    manifest: dict[str, Any]
    training_view_manifest_sha256: str | None = None

    @classmethod
    def load(cls, dataset_dir: str | Path, *, protocol_sha256: str) -> Phase1ADataset:
        directory = Path(dataset_dir)
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_sha256") != protocol_sha256:
            raise ValueError("dataset manifest protocol hash does not match")
        for name, expected in manifest.get("files", {}).items():
            path = directory / name
            if not path.exists() or file_sha256(path) != expected:
                raise ValueError(f"dataset artifact hash mismatch: {name}")
        with np.load(directory / "inputs.npz", allow_pickle=False) as archive:
            inputs = {key: np.array(archive[key]) for key in archive.files}
        with np.load(directory / "targets.npz", allow_pickle=False) as archive:
            targets = {key: np.array(archive[key]) for key in archive.files}
        if manifest.get("content_sha256") != dataset_content_hash(inputs, targets):
            raise ValueError("dataset content hash does not match the manifest")
        return cls(inputs=inputs, targets=targets, manifest=manifest)

    @classmethod
    def load_training_view(
        cls,
        dataset_dir: str | Path,
        *,
        protocol: dict[str, Any],
        protocol_sha256: str,
        authorization: dict[str, Any] | None,
        seed: int,
    ) -> Phase1ADataset:
        """Open only the authorized training view, validating inputs before targets."""
        validate_training_authorization(
            protocol, protocol_sha256, authorization, stage="main", seed=seed
        )
        assert authorization is not None
        generation_protocol_sha256 = _dataset_generation_protocol_sha256(
            protocol, protocol_sha256
        )
        if generation_protocol_sha256 != protocol_sha256 and authorization.get(
            "dataset_generation_protocol_sha256"
        ) != generation_protocol_sha256:
            raise TrainingAuthorizationError(
                "authorization dataset-generation protocol hash does not match"
            )
        directory = Path(dataset_dir).resolve()
        manifest_bytes = _read_view_file(directory, "manifest.json")
        manifest_sha256 = sha256(manifest_bytes).hexdigest()
        if manifest_sha256 != authorization["training_view_manifest_sha256"]:
            raise TrainingAuthorizationError("authorization training-view manifest hash does not match")
        manifest = json.loads(manifest_bytes)
        _validate_view_manifest(manifest, generation_protocol_sha256, authorization)

        inputs = _load_view_archive(
            directory, "inputs.npz", manifest["files"]["inputs.npz"], TRAIN_VIEW_INPUT_KEYS
        )
        _validate_view_inputs(inputs, manifest)
        targets = _load_view_archive(
            directory, "targets.npz", manifest["files"]["targets.npz"], TRAIN_VIEW_TARGET_KEYS
        )
        _validate_view_targets(inputs, targets, manifest)
        return cls(inputs, targets, manifest, manifest_sha256)

    def indices(self, split: str, *, role: str | None = None) -> np.ndarray:
        mask = self.inputs["split"] == split
        if role is not None:
            mask &= self.inputs["role"] == role
        return np.flatnonzero(mask)

    def validate_no_ood(self) -> None:
        for key in ("split", "family"):
            values = [str(value) for value in self.inputs[key].tolist()]
            if any("ood" in value.lower() for value in values):
                raise ValueError("dataset contains a forbidden OOD label")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _dataset_generation_protocol_sha256(
    protocol: dict[str, Any], training_protocol_sha256: str
) -> str:
    generation = protocol.get("dataset", {}).get("generation_protocol_sha256")
    if generation is None:
        return training_protocol_sha256
    if not _is_sha256(generation):
        raise ValueError("dataset generation protocol hash is invalid")
    return str(generation)


def _read_view_file(directory: Path, name: str) -> bytes:
    path = directory / name
    if path.resolve() != path:
        raise TrainingAuthorizationError(f"training-view artifact is an alias: {name}")
    return path.read_bytes()


def _load_view_archive(
    directory: Path, name: str, expected_sha256: str, expected_keys: frozenset[str]
) -> dict[str, np.ndarray]:
    payload = _read_view_file(directory, name)
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"training-view artifact hash mismatch: {name}")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        if set(archive.files) != expected_keys or len(archive.files) != len(expected_keys):
            raise ValueError(f"training-view archive schema mismatch: {name}")
        return {key: archive[key] for key in archive.files}


def _validate_view_manifest(
    manifest: dict[str, Any], protocol_sha256: str, authorization: dict[str, Any]
) -> None:
    if (
        not isinstance(manifest, dict)
        or manifest.get("dataset_kind") != TRAIN_VIEW_KIND
        or manifest.get("extraction_version") != TRAIN_VIEW_EXTRACTION_VERSION
    ):
        raise TrainingAuthorizationError("main training requires a verified training-only view")
    if manifest.get("protocol_sha256") != protocol_sha256:
        raise TrainingAuthorizationError("training-view protocol hash does not match")
    parent = manifest.get("parent")
    if not isinstance(parent, dict) or parent.get("content_sha256") != authorization[
        "dataset_manifest_sha256"
    ]:
        raise TrainingAuthorizationError("authorization parent dataset hash does not match")
    if manifest.get("content_sha256") != authorization["training_view_content_sha256"]:
        raise TrainingAuthorizationError("authorization training-view content hash does not match")
    parent_files = parent.get("files")
    if not isinstance(parent_files, dict) or parent_files.get("manifest.json") != authorization.get(
        "dataset_manifest_file_sha256"
    ):
        raise TrainingAuthorizationError("authorization parent manifest hash does not match")

    files = manifest.get("files")
    if (
        not isinstance(files, dict)
        or set(files) != {"inputs.npz", "targets.npz"}
        or not all(_is_sha256(value) for value in files.values())
        or not isinstance(parent_files, dict)
        or set(parent_files) != {"inputs.npz", "targets.npz", "manifest.json"}
        or not all(_is_sha256(value) for value in parent_files.values())
        or not _is_sha256(parent.get("train_content_sha256"))
    ):
        raise ValueError("training-view artifact provenance is invalid")
    if (
        manifest.get("input_keys") != sorted(TRAIN_VIEW_INPUT_KEYS)
        or manifest.get("target_keys") != sorted(TRAIN_VIEW_TARGET_KEYS)
        or manifest.get("role_counts") != TRAIN_VIEW_ROLES
    ):
        raise ValueError("training-view manifest schema or roles are invalid")


def _validate_view_inputs(inputs: dict[str, np.ndarray], manifest: dict[str, Any]) -> None:
    if set(inputs) != TRAIN_VIEW_INPUT_KEYS:
        raise ValueError("training-view input schema is invalid")
    count = sum(TRAIN_VIEW_ROLES.values())
    for key in ("graph_id", "split", "family", "role"):
        if inputs[key].shape != (count,) or inputs[key].dtype.kind != "U":
            raise ValueError(f"training-view input shape or dtype is invalid: {key}")
    graph_ids = inputs["graph_id"].tolist()
    roles = inputs["role"].tolist()
    if (
        set(inputs["split"]) != {"train"}
        or Counter(roles) != TRAIN_VIEW_ROLES
        or len(set(graph_ids)) != count
        or any("ood" in value.lower() for value in (*graph_ids, *inputs["family"]))
    ):
        raise ValueError("training view contains ineligible graphs or roles")
    selection = [{"graph_id": graph_id, "role": role} for graph_id, role in zip(graph_ids, roles)]
    if manifest.get("selected_graphs") != selection:
        raise ValueError("training-view graph identities or roles do not match the manifest")
    if content_hash(inputs) != manifest.get("input_content_sha256"):
        raise ValueError("training-view input content hash does not match the manifest")


def _validate_view_targets(
    inputs: dict[str, np.ndarray], targets: dict[str, np.ndarray], manifest: dict[str, Any]
) -> None:
    if set(targets) != TRAIN_VIEW_TARGET_KEYS or any(
        array.ndim == 0 or array.shape[0] != len(inputs["graph_id"]) for array in targets.values()
    ):
        raise ValueError("training-view target schema or graph count is invalid")
    if (
        content_hash(targets) != manifest.get("target_content_sha256")
        or dataset_content_hash(inputs, targets) != manifest.get("content_sha256")
    ):
        raise ValueError("training-view target or dataset content hash does not match the manifest")


@dataclass(frozen=True)
class GraphBatch:
    edge_index: Tensor
    edge_batch: Tensor
    node_mask: Tensor
    source: Tensor
    visited: Tensor
    frontier: Tensor
    first_reach: Tensor
    reachable: Tensor
    time_mask: Tensor
    convergence_step: Tensor
    num_nodes: Tensor


def make_graph_batch(
    dataset: Phase1ADataset, indices: np.ndarray, *, device: torch.device
) -> GraphBatch:
    if indices.size == 0:
        raise ValueError("cannot build an empty graph batch")
    num_nodes = dataset.inputs["num_nodes"][indices]
    max_nodes = int(num_nodes.max())
    max_steps = int(num_nodes.max())
    batch = len(indices)
    node_mask = torch.zeros((batch, max_nodes), dtype=torch.bool, device=device)
    source = torch.as_tensor(dataset.inputs["source"][indices], dtype=torch.long, device=device)
    visited = torch.zeros((batch, max_steps + 1, max_nodes), dtype=torch.bool, device=device)
    frontier = torch.zeros_like(visited)
    first_reach = torch.full((batch, max_nodes), -1, dtype=torch.long, device=device)
    reachable = torch.zeros((batch, max_nodes), dtype=torch.bool, device=device)
    time_mask = torch.zeros((batch, max_steps + 1), dtype=torch.bool, device=device)
    convergence_step = torch.as_tensor(
        dataset.targets["convergence_step"][indices], dtype=torch.long, device=device
    )
    edge_indices: list[Tensor] = []
    edge_batches: list[Tensor] = []
    arc_ptr = dataset.inputs["arc_ptr"]
    all_edges = dataset.inputs["edge_index"]
    for position, index in enumerate(indices):
        n = int(dataset.inputs["num_nodes"][index])
        node_mask[position, :n] = True
        visited[position, : min(n + 1, max_steps + 1), :n] = torch.as_tensor(
            dataset.targets["visited"][index, : n + 1, :n], dtype=torch.bool, device=device
        )
        frontier[position, : min(n + 1, max_steps + 1), :n] = torch.as_tensor(
            dataset.targets["frontier"][index, : n + 1, :n], dtype=torch.bool, device=device
        )
        if n < max_steps:
            visited[position, n + 1 :, :n] = visited[position, n, :n]
            frontier[position, n + 1 :, :n] = False
        first_reach[position, :n] = torch.as_tensor(
            dataset.targets["first_reach"][index, :n], dtype=torch.long, device=device
        )
        reachable[position, :n] = torch.as_tensor(
            dataset.targets["reachable"][index, :n], dtype=torch.bool, device=device
        )
        time_mask[position, : min(n + 1, max_steps + 1)] = True
        start = int(arc_ptr[index])
        stop = int(arc_ptr[index + 1])
        edges = torch.as_tensor(all_edges[:, start:stop], dtype=torch.long, device=device)
        edge_indices.append(edges)
        edge_batches.append(torch.full((edges.size(1),), position, dtype=torch.long, device=device))
    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1)
        edge_batch = torch.cat(edge_batches)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        edge_batch = torch.empty((0,), dtype=torch.long, device=device)
    return GraphBatch(
        edge_index=edge_index,
        edge_batch=edge_batch,
        node_mask=node_mask,
        source=source,
        visited=visited,
        frontier=frontier,
        first_reach=first_reach,
        reachable=reachable,
        time_mask=time_mask,
        convergence_step=convergence_step,
        num_nodes=torch.as_tensor(num_nodes, dtype=torch.long, device=device),
    )


def validate_training_authorization(
    protocol: dict[str, Any],
    protocol_sha256: str,
    authorization: dict[str, Any] | None,
    *,
    stage: str,
    seed: int,
    dataset_manifest_sha256: str | None = None,
) -> None:
    if authorization is None:
        raise TrainingAuthorizationError("training requires an authorization file")
    if authorization.get("protocol_sha256") != protocol_sha256:
        raise TrainingAuthorizationError("authorization protocol hash does not match")
    if authorization.get("human_approved") is not True:
        raise TrainingAuthorizationError("human approval is not recorded")
    if authorization.get("execution_approval_recorded") is not True:
        raise TrainingAuthorizationError("execution approval is not recorded")
    if authorization.get("training") is not True:
        raise TrainingAuthorizationError("training is not authorized")
    if authorization.get("dataset_access") is not True:
        raise TrainingAuthorizationError("dataset access is not authorized")
    if not str(authorization.get("dataset_manifest_sha256", "")).strip():
        raise TrainingAuthorizationError("authorization is missing the dataset hash")
    generation_protocol_sha256 = _dataset_generation_protocol_sha256(
        protocol, protocol_sha256
    )
    if generation_protocol_sha256 != protocol_sha256 and authorization.get(
        "dataset_generation_protocol_sha256"
    ) != generation_protocol_sha256:
        raise TrainingAuthorizationError(
            "authorization dataset-generation protocol hash does not match"
        )
    if stage == "main" and bool(protocol["training"].get("fixed_budget", False)):
        required_steps = int(protocol["training"].get("required_completion_steps", 0))
        if authorization.get("max_optimizer_steps") != required_steps:
            raise TrainingAuthorizationError(
                "authorization optimizer-step budget does not match the fixed budget"
            )
        if authorization.get("cpu_math_threads") != protocol["training"].get("cpu_math_threads"):
            raise TrainingAuthorizationError("authorization CPU thread count does not match")
        if authorization.get("device") != "cpu" or authorization.get("precision") != "FP32":
            raise TrainingAuthorizationError("authorization is not CPU FP32")
        if authorization.get("max_training_command_seconds") != protocol["resources"].get(
            "wall_clock_seconds_per_run_max"
        ):
            raise TrainingAuthorizationError("authorization wall-time budget does not match")
    if (
        authorization.get("ood_generation") is not False
        or authorization.get("ood_evaluation") is not False
    ):
        raise TrainingAuthorizationError("OOD generation and evaluation must be explicitly disabled")
    stages = authorization.get("stages")
    if not isinstance(stages, list) or "training" not in stages:
        raise TrainingAuthorizationError("authorization stage list does not permit training")
    approved_stages = authorization.get("approved_stages")
    if not isinstance(approved_stages, list) or stage not in approved_stages:
        raise TrainingAuthorizationError("stage is not approved")
    if stage not in {"tiny-overfit", "main"}:
        raise TrainingAuthorizationError("unknown stage")
    if stage == "main" and not all(
        _is_sha256(authorization.get(key)) for key in (
            "dataset_manifest_sha256",
            "dataset_manifest_file_sha256",
            "training_view_content_sha256",
            "training_view_manifest_sha256",
        )
    ):
        raise TrainingAuthorizationError("main training requires parent and training-view hashes")
    approved_seeds = authorization.get("approved_seeds")
    if not isinstance(approved_seeds, list) or int(seed) not in [int(value) for value in approved_seeds]:
        raise TrainingAuthorizationError("seed is not approved")
    configured_seeds = [int(value) for value in protocol["training"]["seeds"]]
    if int(seed) not in configured_seeds:
        raise TrainingAuthorizationError("seed is not registered in the protocol")
    runs = authorization.get("authorized_runs")
    if not isinstance(runs, int) or runs < 1:
        raise TrainingAuthorizationError("authorized run count is not positive")
    budget = int(protocol["training"].get("runs_proposed", 0))
    if budget > 0 and runs > budget:
        raise TrainingAuthorizationError("authorized run count exceeds the protocol budget")
    if dataset_manifest_sha256 is not None:
        expected = authorization.get("dataset_manifest_sha256")
        if expected is not None and expected != dataset_manifest_sha256:
            raise TrainingAuthorizationError("authorization dataset hash does not match")


@dataclass(frozen=True)
class TrainingResult:
    stage: str
    seed: int
    steps: int
    checkpoint_step: int
    best_internal_tune_first_reach: float
    checkpoint: str
    elapsed_seconds: float
    max_cuda_allocated_bytes: int


def _checkpoint_metric(
    model: BFSMPNNGru,
    dataset: Phase1ADataset,
    indices: np.ndarray,
    device: torch.device,
    *,
    visited_positive_weight: float,
    frontier_positive_weight: float,
    frontier_loss_weight: float,
) -> tuple[float, float, float]:
    batch = make_graph_batch(dataset, indices, device=device)
    steps = batch.visited.size(1) - 1
    model.eval()
    with torch.no_grad():
        autonomous = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="autonomous",
            steps=steps,
        )
        oracle = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="oracle_conditioned",
            visited_sequence=batch.visited[:, :-1, :],
            frontier_sequence=batch.frontier[:, :-1, :],
        )
        predicted = first_reach_from_rollout(
            autonomous.initial_visited,
            autonomous.corrected_visited,
            batch.num_nodes,
        )
        exact = graph_exact_first_reach(predicted, batch.first_reach, batch.node_mask)
        raw = balanced_visited_accuracy(
            oracle.raw_visited,
            batch.visited[:, 1:, :],
            batch.node_mask,
            batch.time_mask[:, 1:],
        )
        tune_loss = bfs_loss(
            oracle,
            batch.visited,
            batch.frontier,
            batch.node_mask,
            batch.time_mask,
            visited_positive_weight=visited_positive_weight,
            frontier_positive_weight=frontier_positive_weight,
            frontier_loss_weight=frontier_loss_weight,
        )
    model.train()
    return float(exact.float().mean().item()), raw.balanced_accuracy, float(tune_loss.total.item())


def train(
    protocol: dict[str, Any],
    protocol_sha256: str,
    dataset: Phase1ADataset,
    authorization: dict[str, Any] | None,
    *,
    stage: str,
    seed: int,
    device_name: str,
    output_dir: str | Path,
    maximum_steps: int | None = None,
    execution_environment: dict[str, Any] | None = None,
) -> TrainingResult:
    dataset_identity = {"dataset_manifest_sha256": str(dataset.manifest.get("content_sha256", ""))}
    validate_training_authorization(
        protocol,
        protocol_sha256,
        authorization,
        stage=stage,
        seed=seed,
        dataset_manifest_sha256=dataset_identity["dataset_manifest_sha256"] if stage != "main" else None,
    )
    assert authorization is not None
    if stage == "main":
        if dataset.training_view_manifest_sha256 != authorization["training_view_manifest_sha256"]:
            raise TrainingAuthorizationError("main training requires a verified training-only view")
        _validate_view_manifest(
            dataset.manifest,
            _dataset_generation_protocol_sha256(protocol, protocol_sha256),
            authorization,
        )
        _validate_view_inputs(dataset.inputs, dataset.manifest)
        _validate_view_targets(dataset.inputs, dataset.targets, dataset.manifest)
        dataset_identity = {
            "dataset_manifest_sha256": dataset.manifest["parent"]["content_sha256"],
            "training_view_content_sha256": dataset.manifest["content_sha256"],
            "training_view_manifest_sha256": authorization["training_view_manifest_sha256"],
        }
    dataset.validate_no_ood()
    stage_budget = int(
        protocol["training"]["tiny_steps"]
        if stage == "tiny-overfit"
        else protocol["training"]["main_steps"]
    )
    fixed_budget = bool(protocol["training"].get("fixed_budget", False))
    expected_evaluation_points: list[int] = []
    if fixed_budget:
        required_steps = int(protocol["training"].get("required_completion_steps", stage_budget))
        if required_steps != stage_budget:
            raise ValueError("fixed-budget required steps do not match the stage budget")
        if maximum_steps is not None and maximum_steps != required_steps:
            raise ValueError("fixed-budget runs cannot lower or raise the required step count")
        eval_every = int(protocol["training"]["eval_every"])
        if eval_every <= 0 or required_steps % eval_every:
            raise ValueError("fixed-budget evaluation interval must divide the budget exactly")
        expected_evaluation_points = list(range(eval_every, required_steps + 1, eval_every))
        declared_points = protocol["training"].get("evaluation_points")
        if (
            declared_points is not None
            and [int(value) for value in declared_points] != expected_evaluation_points
        ):
            raise ValueError("fixed-budget evaluation points do not match the protocol")
        if stage == "main":
            if execution_environment is None:
                raise ValueError("fixed-budget main training must record its execution environment")
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                if execution_environment.get(name) != str(
                    protocol["training"].get("cpu_math_threads")
                ):
                    raise ValueError(f"fixed-budget main training requires {name} to match")
            if execution_environment.get("CUDA_VISIBLE_DEVICES") != "-1":
                raise ValueError("fixed-budget main training requires CUDA to be hidden")
    if maximum_steps is not None and maximum_steps > stage_budget:
        raise ValueError("requested steps exceed the frozen stage budget")
    if maximum_steps is not None and maximum_steps <= 0:
        raise ValueError("maximum_steps must be positive")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda" and not bool(authorization.get("gpu_authorized")):
        raise TrainingAuthorizationError("GPU use is not authorized")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = BFSMPNNGru().to(device)
    parameters = count_trainable_parameters(model)
    if parameters != 42_498:
        raise RuntimeError(f"runtime parameter count changed: {parameters}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
        betas=(
            float(protocol["training"]["betas"][0]),
            float(protocol["training"]["betas"][1]),
        ),
        eps=float(protocol["training"]["epsilon"]),
    )
    train_indices = dataset.indices("train", role="optimization")
    if stage == "tiny-overfit":
        train_indices = dataset.indices("tiny")
        tune_indices = train_indices
    else:
        tune_indices = dataset.indices("train", role="internal_tune")
    if train_indices.size == 0 or tune_indices.size == 0:
        raise ValueError("training or internal-tune partition is empty")
    visited_weight, frontier_weight = compute_positive_weights(
        torch.as_tensor(
            dataset.targets["visited"][train_indices, 1:, :], dtype=torch.bool
        ),
        torch.as_tensor(dataset.targets["frontier"][train_indices, 1:, :], dtype=torch.bool),
        torch.as_tensor(dataset.inputs["node_mask"][train_indices], dtype=torch.bool),
        torch.as_tensor(dataset.inputs["time_mask"][train_indices, 1:], dtype=torch.bool),
    )
    steps = int(protocol["training"]["tiny_steps"] if stage == "tiny-overfit" else protocol["training"]["main_steps"])
    if maximum_steps is not None and not fixed_budget:
        steps = min(steps, maximum_steps)
    batch_size = int(protocol["training"]["batch_graphs"])
    logger = (output / "events.jsonl").open("a", encoding="utf-8")
    started = time.perf_counter()
    best_metric = -1.0
    best_balanced = -1.0
    best_loss = float("inf")
    best_step = 0
    checkpoint_step = 0
    checkpoint_path = output / "checkpoint.pt"
    completed = 0
    max_cuda = 0
    stale_evaluations = 0
    patience = 0 if fixed_budget else int(protocol["training"].get("early_stop_patience_evals", 10))
    early_stopped = False
    evaluation_history: list[dict[str, Any]] = []
    try:
        order = np.random.default_rng(seed).permutation(train_indices)
        cursor = 0
        for step in range(1, steps + 1):
            if cursor + batch_size > len(order):
                order = np.random.default_rng(seed + step).permutation(train_indices)
                cursor = 0
            selected = order[cursor : cursor + batch_size]
            cursor += batch_size
            batch = make_graph_batch(dataset, selected, device=device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            predictions = model(
                batch.edge_index,
                batch.edge_batch,
                batch.node_mask,
                batch.source,
                mode="oracle_conditioned",
                visited_sequence=batch.visited[:, :-1, :],
                frontier_sequence=batch.frontier[:, :-1, :],
            )
            losses = bfs_loss(
                predictions,
                batch.visited,
                batch.frontier,
                batch.node_mask,
                batch.time_mask,
                visited_positive_weight=visited_weight,
                frontier_positive_weight=frontier_weight,
                frontier_loss_weight=float(protocol["training"]["loss_weights"]["frontier_aux"]),
            )
            torch.autograd.backward(losses.total)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(protocol["training"]["gradient_clip_norm"])
            )
            optimizer.step()
            completed = step
            if device.type == "cuda":
                max_cuda = max(max_cuda, int(torch.cuda.max_memory_allocated(device)))
            if step % int(protocol["training"]["eval_every"]) == 0 or step == steps:
                metric, raw_balanced, eval_loss = _checkpoint_metric(
                    model,
                    dataset,
                    tune_indices,
                    device,
                    visited_positive_weight=visited_weight,
                    frontier_positive_weight=frontier_weight,
                    frontier_loss_weight=float(protocol["training"]["loss_weights"]["frontier_aux"]),
                )
                record = {
                    "event": "internal_tune",
                    "step": step,
                    "graph_exact_first_reach": metric,
                    "raw_balanced_visited_accuracy": raw_balanced,
                    "train_loss": float(losses.total.detach().item()),
                    "internal_tune_loss": eval_loss,
                }
                logger.write(json.dumps(record, sort_keys=True) + "\n")
                logger.flush()
                evaluation_history.append(record)
                balanced = raw_balanced if not math.isnan(raw_balanced) else -1.0
                improved = (metric, balanced, -eval_loss) > (
                    best_metric,
                    best_balanced,
                    -best_loss,
                )
                if improved:
                    best_metric = metric
                    best_balanced = balanced
                    best_loss = eval_loss
                    best_step = step
                    stale_evaluations = 0
                    if not fixed_budget:
                        torch.save(
                            {
                                "protocol_sha256": protocol_sha256,
                                **dataset_identity,
                                "stage": stage,
                                "seed": seed,
                                "step": step,
                                "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(),
                                "internal_tune_graph_exact_first_reach": metric,
                                "raw_balanced_visited_accuracy": raw_balanced,
                                "internal_tune_loss": eval_loss,
                            },
                            checkpoint_path,
                        )
                else:
                    stale_evaluations += 1
                if fixed_budget and step == steps:
                    torch.save(
                        {
                            "protocol_sha256": protocol_sha256,
                            **dataset_identity,
                            "stage": stage,
                            "seed": seed,
                            "step": step,
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "internal_tune_graph_exact_first_reach": metric,
                            "raw_balanced_visited_accuracy": raw_balanced,
                            "internal_tune_loss": eval_loss,
                        },
                        checkpoint_path,
                    )
                if stage == "tiny-overfit" and metric >= 1.0 and not fixed_budget:
                    early_stopped = True
                    break
                if stage == "main" and not fixed_budget and stale_evaluations >= patience:
                    early_stopped = True
                    break
        elapsed = time.perf_counter() - started
        if fixed_budget:
            if completed != steps:
                raise RuntimeError("fixed-budget run did not complete the required optimizer steps")
            if [int(record["step"]) for record in evaluation_history] != expected_evaluation_points:
                raise RuntimeError("fixed-budget run did not preserve all registered evaluation points")
            if not checkpoint_path.is_file():
                raise RuntimeError("fixed-budget run did not preserve its final checkpoint")
            checkpoint_step = steps
            selection = {
                "policy": str(protocol["training"].get("checkpoint_policy", "final_fixed_budget")),
                "selected_checkpoint": "checkpoint.pt",
                "selected_checkpoint_step": steps,
                "required_completion_steps": steps,
                "ranking_best_step": best_step,
                "ranking_best_internal_tune_graph_exact_first_reach": best_metric,
                "evaluation_points": evaluation_history,
                "validation_targets_used": False,
                "note": "Ranking is descriptive only; the final fixed-budget checkpoint was defined before training.",
            }
            (output / "checkpoint_selection.json").write_text(
                json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        else:
            checkpoint_step = best_step
        result = TrainingResult(
            stage=stage,
            seed=seed,
            steps=completed,
            checkpoint_step=checkpoint_step,
            best_internal_tune_first_reach=best_metric,
            checkpoint=str(checkpoint_path),
            elapsed_seconds=elapsed,
            max_cuda_allocated_bytes=max_cuda,
        )
        (output / "run_manifest.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "protocol_sha256": protocol_sha256,
                    **dataset_identity,
                    "stage": stage,
                    "seed": seed,
                    "steps": completed,
                    "required_completion_steps": steps if fixed_budget else None,
                    "checkpoint_step": checkpoint_step,
                    "parameter_count": parameters,
                    "device": str(device),
                    "best_internal_tune_first_reach": best_metric,
                    "ranking_best_step": best_step,
                    "checkpoint": str(checkpoint_path),
                    "elapsed_seconds": elapsed,
                    "max_cuda_allocated_bytes": max_cuda,
                    "early_stopped": early_stopped,
                    "fixed_budget": fixed_budget,
                    "checkpoint_policy": str(protocol["training"].get("checkpoint_policy", ""))
                    if fixed_budget
                    else "internal_tune_ranked_best",
                    "evaluation_points": [int(record["step"]) for record in evaluation_history],
                    "execution_environment": execution_environment or {},
                    "ood_accessed": False,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return result
    except KeyboardInterrupt:
        (output / "run_manifest.json").write_text(
            json.dumps(
                {
                    "status": "interrupted",
                    "protocol_sha256": protocol_sha256,
                    **dataset_identity,
                    "stage": stage,
                    "seed": seed,
                    "steps_completed": completed,
                    "ood_accessed": False,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        raise
    finally:
        logger.close()


__all__ = [
    "GraphBatch",
    "Phase1ADataset",
    "TrainingAuthorizationError",
    "TrainingResult",
    "make_graph_batch",
    "train",
    "validate_training_authorization",
]
