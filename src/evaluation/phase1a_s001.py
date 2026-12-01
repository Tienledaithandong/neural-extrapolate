"""Fail-closed execution support for the standalone S001 development stress test."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

from data.dataset import file_sha256
from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters
from training.phase1a import Phase1ADataset, make_graph_batch

SPLIT = "development_stress_s001"
SEEDS = (42, 43, 44)
MODES = ("oracle", "autonomous")
BUDGET = {
    "primary_pairs": 144,
    "primary_oracle_rollouts": 144,
    "primary_autonomous_rollouts": 144,
    "model_forward_calls": 6,
    "extra_permutation_rollouts": 0,
    "repeat_inference": 0,
    "optimizer_steps": 0,
}
RESOURCE_LIMITS = {
    "max_inference_command_seconds": 600,
    "max_monitored_process_working_set_bytes": 4_294_967_296,
    "monitor_interval_milliseconds": 50,
}
ROLLOUT_FIELDS = (
    "raw_logits",
    "raw_visited",
    "corrected_visited",
    "derived_frontier",
    "aux_frontier_logits",
    "aux_frontier_pred",
    "monotonicity_interventions",
)


class S001AuthorizationError(PermissionError):
    """Raised when S001 lacks an exact, matching authorization."""


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _valid_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def _validate_authorization(
    protocol: dict[str, Any],
    protocol_hash: str,
    authorization: dict[str, Any] | None,
    checkpoints: dict[int, Path],
    output: Path,
    device_name: str,
) -> dict[str, Any]:
    if not isinstance(authorization, dict):
        raise S001AuthorizationError("S001 requires a separate authorization")
    enabled = ("human_approved", "execution_approval_recorded", "dataset_access", "evaluation")
    disabled = ("training", "gpu_authorized", "ood_evaluation", "ood_generation")
    if any(authorization.get(key) is not True for key in enabled) or any(
        authorization.get(key) is not False for key in disabled
    ):
        raise S001AuthorizationError("S001 authorization flags do not match")
    if (
        authorization.get("approved_stages") != ["development_stress_evaluation"]
        or authorization.get("approved_splits") != [SPLIT]
        or authorization.get("approved_modes") != ["oracle_conditioned", "autonomous"]
        or authorization.get("approved_seeds") != list(SEEDS)
        or sorted(checkpoints) != list(SEEDS)
        or authorization.get("required_checkpoint_step") != 2500
        or authorization.get("protocol_sha256") != protocol_hash
        or protocol.get("seeds", {}).get("model") != list(SEEDS)
        or protocol.get("evaluation", {}).get("failure_split") != SPLIT
        or protocol.get("evaluation", {}).get("float_tolerance") != 1e-5
    ):
        raise S001AuthorizationError("S001 checkpoint, protocol, or split scope does not match")
    if (
        device_name != "cpu"
        or torch.get_num_threads() != 8
        or torch.get_default_dtype() != torch.float32
        or authorization.get("device") != "cpu"
        or authorization.get("precision") != "FP32"
        or authorization.get("cpu_math_threads") != 8
    ):
        raise S001AuthorizationError("S001 requires CPU FP32 and eight math threads")
    if authorization.get("budget") != BUDGET:
        raise S001AuthorizationError("S001 execution budget does not match")
    if authorization.get("resource_limits") != RESOURCE_LIMITS:
        raise S001AuthorizationError("S001 resource limits do not match")
    if Path(str(authorization.get("output_dir", ""))).resolve() != output or output.exists():
        raise S001AuthorizationError("S001 output must be a fresh, authorized directory")
    hashes = authorization.get("checkpoint_sha256_by_seed")
    if (
        not isinstance(hashes, dict)
        or set(hashes) != {str(seed) for seed in SEEDS}
        or len({str(value) for value in hashes.values()}) != 3
        or not all(_valid_sha(value) for value in hashes.values())
        or not all(_valid_sha(authorization.get(key)) for key in (
            "dataset_content_sha256",
            "dataset_inputs_sha256",
            "dataset_targets_sha256",
            "dataset_manifest_sha256",
            "rooted_order_sha256",
            "checkpoint_parent_content_sha256",
        ))
    ):
        raise S001AuthorizationError("S001 dataset or checkpoint identity is malformed")
    graph_ids = authorization.get("graph_ids")
    if not isinstance(graph_ids, list) or len(graph_ids) != 48 or len(set(graph_ids)) != 48:
        raise S001AuthorizationError("S001 ordered rooted identities are not 48 unique entries")
    if not isinstance(authorization.get("source_commit"), str) or len(authorization["source_commit"]) != 40:
        raise S001AuthorizationError("S001 source commit is malformed")
    return authorization


def _load_checkpoint(payload: bytes, authorization: dict[str, Any], seed: int) -> BFSMPNNGru:
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (
        not isinstance(saved, dict)
        or saved.get("protocol_sha256") != authorization["recovery_protocol_sha256"]
        or saved.get("dataset_manifest_sha256") != authorization["checkpoint_parent_content_sha256"]
        or saved.get("stage") != "main"
        or saved.get("seed") != seed
        or saved.get("step") != 2500
    ):
        raise S001AuthorizationError("S001 checkpoint metadata does not match")
    state = saved.get("model")
    if not isinstance(state, dict) or not all(
        isinstance(value, Tensor) and value.dtype == torch.float32
        and value.device.type == "cpu" and bool(torch.isfinite(value).all())
        for value in state.values()
    ):
        raise S001AuthorizationError("S001 checkpoint must contain finite CPU FP32 tensors")
    model = BFSMPNNGru()
    if count_trainable_parameters(model) != 42_498:
        raise RuntimeError("runtime parameter count changed")
    model.load_state_dict(state)
    return model.eval()


def _load_dataset(
    dataset_dir: Path, protocol_hash: str, authorization: dict[str, Any]
) -> Phase1ADataset:
    manifest_bytes = (dataset_dir / "manifest.json").read_bytes()
    if _sha256(manifest_bytes) != authorization["dataset_manifest_sha256"]:
        raise S001AuthorizationError("S001 dataset manifest hash does not match")
    manifest = cast(dict[str, Any], json.loads(manifest_bytes))
    if (
        manifest.get("protocol_sha256") != protocol_hash
        or manifest.get("content_sha256") != authorization["dataset_content_sha256"]
        or manifest.get("milestone") != "S001"
        or manifest.get("milestone_splits") != [SPLIT]
        or manifest.get("counts", {}).get("graphs") != 48
        or manifest.get("counts", {}).get("graph_constructions") != 22
        or manifest.get("rooted_order_sha256") != authorization["rooted_order_sha256"]
        or manifest.get("isolation", {}).get("ood_opened") is not False
        or set(manifest.get("files", ())) != {"inputs.npz", "targets.npz"}
        or not isinstance(manifest.get("instances"), list)
    ):
        raise S001AuthorizationError("S001 dataset is not the frozen standalone set")
    if file_sha256(dataset_dir / "inputs.npz") != authorization["dataset_inputs_sha256"]:
        raise S001AuthorizationError("S001 input bytes do not match")
    if file_sha256(dataset_dir / "targets.npz") != authorization["dataset_targets_sha256"]:
        raise S001AuthorizationError("S001 target bytes do not match")
    dataset = Phase1ADataset.load(dataset_dir, protocol_sha256=protocol_hash)
    inputs = dataset.inputs
    if (
        inputs["graph_id"].tolist() != authorization["graph_ids"]
        or [row["graph_id"] for row in manifest["instances"]] != authorization["graph_ids"]
        or set(inputs["split"].tolist()) != {SPLIT}
        or set(inputs["role"].tolist()) != {"development_stress"}
        or any("ood" in value.lower() for key in ("graph_id", "split", "family") for value in inputs[key].tolist())
    ):
        raise S001AuthorizationError("S001 graph order or labels do not match authorization")
    return dataset


def _ledger(directory: Path, event: dict[str, Any]) -> None:
    payload = {"at_utc": _now(), **event}
    with (directory / "execution.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _reserve(directory: Path, spent: Counter[str], counts: dict[str, int], **metadata: Any) -> None:
    for key, value in counts.items():
        if spent[key] + value > BUDGET[key]:
            raise S001AuthorizationError(f"S001 hard limit would be exceeded: {key}")
    for key, value in counts.items():
        spent[key] += value
    _ledger(directory, {"event": "reserved", "counts": counts, **metadata})


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name]) for name in archive.files}


def _write_npz(path: Path, values: dict[str, np.ndarray]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **values)  # type: ignore[arg-type]
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _graph_archive(dataset: Phase1ADataset) -> dict[str, np.ndarray]:
    inputs, targets, manifest = dataset.inputs, dataset.targets, dataset.manifest
    rows = manifest["instances"]
    return {
        "graph_id": inputs["graph_id"],
        "family": inputs["family"],
        "structure_id": np.asarray([row["structure_id"] for row in rows], dtype="<U64"),
        "source_label": np.asarray([row["source_label"] for row in rows], dtype="<U32"),
        "num_nodes": inputs["num_nodes"],
        "source": inputs["source"],
        "directed": np.asarray([bool(row["directed"]) for row in rows], dtype=bool),
        "arc_ptr": inputs["arc_ptr"],
        "edge_index": inputs["edge_index"],
        "node_mask": inputs["node_mask"],
        "time_mask": inputs["time_mask"][:, 1:],
        "target_visited": targets["visited"][:, 1:, :],
        "target_frontier": targets["frontier"][:, 1:, :],
        "target_first_reach": targets["first_reach"],
        "reachable": targets["reachable"],
        "depth": targets["depth"],
        "convergence_step": targets["convergence_step"],
        "initial_visited": targets["visited"][:, 0, :],
    }


def _rollout_arrays(mode: str, output: Any) -> dict[str, np.ndarray]:
    arrays = {f"{mode}_{name}": getattr(output, name).detach().cpu().numpy() for name in ROLLOUT_FIELDS}
    arrays[f"{mode}_initial_visited"] = output.initial_visited.detach().cpu().numpy()
    return arrays


def _validate_rollout(mode: str, output: Any, batch: Any) -> None:
    expected = (batch.node_mask.size(0), batch.visited.size(1) - 1, batch.node_mask.size(1))
    for name in ROLLOUT_FIELDS:
        value = getattr(output, name)
        if not isinstance(value, Tensor) or tuple(value.shape) != expected:
            raise RuntimeError(f"{mode} {name} shape is not the frozen batch shape")
    if output.raw_logits.dtype != torch.float32 or not bool(torch.isfinite(output.raw_logits).all()):
        raise RuntimeError(f"{mode} raw logits are not finite FP32")
    if not bool(torch.isfinite(output.aux_frontier_logits).all()):
        raise RuntimeError(f"{mode} auxiliary frontier logits are not finite")
    if not torch.equal(output.raw_visited, output.raw_logits > 0):
        raise RuntimeError(f"{mode} raw visited threshold is inconsistent")
    if not torch.equal(output.aux_frontier_pred, output.aux_frontier_logits > 0):
        raise RuntimeError(f"{mode} auxiliary frontier threshold is inconsistent")
    if not torch.equal(output.initial_visited, batch.visited[:, 0, :]):
        raise RuntimeError(f"{mode} initial visited state is inconsistent")
    if bool(output.monotonicity_interventions.sum()) > int(batch.node_mask.sum() * expected[1]):
        raise RuntimeError(f"{mode} monotonicity count exceeds eligible node-rounds")


def _forward(
    directory: Path,
    spent: Counter[str],
    model: BFSMPNNGru,
    batch: Any,
    graphs: dict[str, np.ndarray],
    seed: int,
    mode: str,
    graph_ids: list[str],
) -> None:
    oracle = mode == "oracle"
    kind = "primary_oracle_rollouts" if oracle else "primary_autonomous_rollouts"
    counts = {kind: len(graph_ids), "model_forward_calls": 1}
    if oracle:
        counts["primary_pairs"] = len(graph_ids)
    _reserve(directory, spent, counts, seed=seed, mode=mode, graph_ids=graph_ids)
    steps = batch.visited.size(1) - 1
    started = time.perf_counter()
    with torch.inference_mode():
        output = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="oracle_conditioned" if oracle else "autonomous",
            steps=steps,
            visited_sequence=batch.visited[:, :-1] if oracle else None,
            frontier_sequence=batch.frontier[:, :-1] if oracle else None,
        )
    elapsed = time.perf_counter() - started
    _validate_rollout(mode, output, batch)
    payload = {**graphs, **_rollout_arrays(mode, output)}
    filename = f"seed{seed}_{mode}.npz"
    _write_npz(directory / filename, payload)
    completed = {key: value for key, value in counts.items()}
    _ledger(directory, {
        "event": "persisted",
        "seed": seed,
        "mode": mode,
        "prediction_file": filename,
        "recurrent_rounds": steps,
        "completed_counts": completed,
        "forward_seconds": round(elapsed, 6),
    })


def run_s001_campaign(
    protocol: dict[str, Any],
    protocol_hash: str,
    authorization: dict[str, Any] | None,
    *,
    dataset_dir: str | Path,
    checkpoints: dict[int, Path],
    output_dir: str | Path,
    device_name: str = "cpu",
) -> dict[str, Any]:
    output = Path(output_dir).resolve()
    auth = _validate_authorization(protocol, protocol_hash, authorization, checkpoints, output, device_name)
    source_paths = (
        "src",
        "experiments",
        "tests",
        "configs/phase1a/s001_stress_v0.1.0.json",
        "data/phase1a/s001-stress-v0.1.0",
    )
    head = _git_head()
    if (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", cast(str, auth["source_commit"]), head],
            check=False,
        ).returncode
        != 0
        or subprocess.run(
            ["git", "diff", "--quiet", cast(str, auth["source_commit"]), head, "--", *source_paths],
            check=False,
        ).returncode
        != 0
        or subprocess.run(
            ["git", "status", "--porcelain", "--", *source_paths],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        != ""
    ):
        raise S001AuthorizationError("S001 frozen source tree differs from the authorized commit")
    dataset = _load_dataset(Path(dataset_dir), protocol_hash, auth)
    if torch.get_num_threads() != 8:
        raise S001AuthorizationError("S001 requires eight PyTorch math threads")
    models: dict[int, BFSMPNNGru] = {}
    for seed, path in checkpoints.items():
        payload = path.read_bytes()
        if _sha256(payload) != auth["checkpoint_sha256_by_seed"][str(seed)]:
            raise S001AuthorizationError(f"checkpoint hash mismatch for seed {seed}")
        models[seed] = _load_checkpoint(payload, auth, seed)
    output.mkdir(parents=True)
    graphs = _graph_archive(dataset)
    _write_npz(output / "graphs.npz", graphs)
    graph_ids = cast(list[str], dataset.inputs["graph_id"].tolist())
    preflight = {
        "status": "PASS",
        "checked_at_utc": _now(),
        "source_commit": auth["source_commit"],
        "protocol_sha256": protocol_hash,
        "dataset": {
            "content_sha256": auth["dataset_content_sha256"],
            "inputs_sha256": auth["dataset_inputs_sha256"],
            "targets_sha256": auth["dataset_targets_sha256"],
            "manifest_sha256": auth["dataset_manifest_sha256"],
            "rooted_order_sha256": auth["rooted_order_sha256"],
        },
        "checkpoint_sha256_by_seed": auth["checkpoint_sha256_by_seed"],
        "checkpoint_step": 2500,
        "rooted_instances": len(graph_ids),
        "checkpoints": len(models),
        "device": "cpu",
        "precision": "FP32",
        "cpu_math_threads": 8,
        "authorization_budget": BUDGET,
        "resource_limits": RESOURCE_LIMITS,
        "budget_semantics": "Each batch is charged before its model call; a failed batch remains charged.",
    }
    _write_json(output / "preflight.json", preflight)
    _write_json(output / "contract.json", {
        "protocol_sha256": protocol_hash,
        "authorization": auth,
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "checkpoint_paths": {str(seed): str(path.resolve()) for seed, path in checkpoints.items()},
        "graph_ids": graph_ids,
        "batch_plan": protocol["execution"]["batch_plan"],
        "resource_limits": RESOURCE_LIMITS,
        "loss_weights": protocol["evaluation"]["loss_weights"],
    })
    _write_json(output / "environment.json", {
        "python": sys_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
    })
    spent: Counter[str] = Counter()
    _ledger(output, {
        "event": "started",
        "pid": os.getpid(),
        "source_commit": auth["source_commit"],
        "graph_count": len(graph_ids),
        "batch_count": 6,
    })
    try:
        indices = np.arange(len(graph_ids), dtype=np.int64)
        for seed in SEEDS:
            batch = make_graph_batch(dataset, indices, device=torch.device("cpu"))
            for mode in MODES:
                _forward(output, spent, models[seed], batch, graphs, seed, mode, graph_ids)
        _ledger(output, {"event": "inference_complete", "completed": dict(spent)})
        summary = {
            "status": "COMPLETE",
            "started": dict(spent),
            "completed": dict(spent),
            "batches": 6,
            "rooted_instances_per_checkpoint": len(graph_ids),
            "primary_checkpoint_instance_pairs": 144,
            "oracle_graph_rollouts": 144,
            "autonomous_graph_rollouts": 144,
            "model_forward_calls": 6,
            "extra_permutation_rollouts": 0,
            "repeat_inference": 0,
            "optimizer_steps": 0,
        }
        _write_json(output / "inference_summary.json", summary)
        from evaluation.s001_assembly import assemble_s001_campaign

        assembly = assemble_s001_campaign(output, protocol, protocol_hash, auth, dataset_dir=Path(dataset_dir))
        return {**summary, "assembly": assembly["status"]}
    except Exception as error:
        _write_json(output / "execution_failure.json", {
            "exception": type(error).__name__,
            "message": str(error),
            "started_counts": dict(spent),
            "at_utc": _now(),
        })
        raise


def sys_version() -> str:
    import platform

    return platform.python_version()
