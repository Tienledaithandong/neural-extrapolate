"""Project the accepted D1 train split into a standalone training-only archive."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np

from data.dataset import content_hash, dataset_content_hash, file_sha256

TRAIN_VIEW_KIND = "phase1a_train_view"
TRAIN_VIEW_EXTRACTION_VERSION = "1"
TRAIN_VIEW_INPUT_KEYS = frozenset(
    {
        "graph_id", "split", "family", "role", "num_nodes", "source", "node_ptr",
        "arc_ptr", "edge_index", "edge_weight", "node_mask", "time_mask",
    }
)
TRAIN_VIEW_TARGET_KEYS = frozenset(
    {"visited", "frontier", "first_reach", "distance", "reachable", "depth", "convergence_step"}
)
TRAIN_VIEW_ROLES = {"optimization": 192, "internal_tune": 48}

_PARENT_INPUT_KEYS = TRAIN_VIEW_INPUT_KEYS | {"target_depth"}
_ARCHIVE_FILES = frozenset({"inputs.npz", "targets.npz"})
_POINTER_KEYS = frozenset({"node_ptr", "arc_ptr"})
_EDGE_KEYS = frozenset({"edge_index", "edge_weight"})


def _read_verified_arrays(
    path: Path, expected_hash: str, expected_keys: frozenset[str]
) -> dict[str, np.ndarray]:
    # Bind NumPy to the same bytes that were hashed.
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"parent artifact hash mismatch: {path.name}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        if set(archive.files) != expected_keys or len(archive.files) != len(expected_keys):
            raise ValueError(f"unexpected parent array keys: {path.name}")
        return {name: archive[name] for name in sorted(expected_keys)}


def _selected_graphs(
    inputs: dict[str, np.ndarray], manifest: dict[str, Any]
) -> tuple[np.ndarray, list[dict[str, str]]]:
    splits = inputs["split"]
    roles = inputs["role"]
    graph_ids = inputs["graph_id"]
    if not (
        splits.ndim == 1
        and roles.shape == graph_ids.shape == splits.shape
        and set(splits.tolist()) <= {"train", "validation_iid"}
    ):
        raise ValueError("unexpected parent split or graph identity inventory")
    if len(set(graph_ids.tolist())) != len(graph_ids):
        raise ValueError("parent contains duplicate graph IDs")

    indices = np.flatnonzero(splits == "train")
    if Counter(roles[indices].tolist()) != TRAIN_VIEW_ROLES:
        raise ValueError("training view requires 192 optimization and 48 internal-tune graphs")

    instances = manifest.get("instances")
    if not isinstance(instances, list) or len(instances) != len(graph_ids):
        raise ValueError("parent graph manifest does not align with its input arrays")

    selected_graphs = []
    for index in indices:
        graph_id = str(graph_ids[index])
        role = str(roles[index])
        instance = instances[index]
        if (
            instance["graph_id"] != graph_id
            or instance["role"] != role
            or instance["split"] != "train"
        ):
            raise ValueError(f"parent training metadata mismatch: {graph_id}")
        selected_graphs.append({"graph_id": graph_id, "role": role})
    return indices, selected_graphs


def _project_inputs(
    inputs: dict[str, np.ndarray], indices: np.ndarray
) -> dict[str, np.ndarray]:
    projected = {
        name: inputs[name][indices]
        for name in sorted(_PARENT_INPUT_KEYS - _POINTER_KEYS - _EDGE_KEYS)
    }
    for name in sorted(_POINTER_KEYS):
        ptr = inputs[name]
        relative = np.zeros(len(indices) + 1, dtype=ptr.dtype)
        np.cumsum(ptr[indices + 1] - ptr[indices], out=relative[1:])
        projected[name] = relative

    arc_ptr = inputs["arc_ptr"]
    arc_slices = [slice(int(arc_ptr[i]), int(arc_ptr[i + 1])) for i in indices]
    # Serialized edge IDs are local to each graph; only the archive pointers move.
    projected["edge_index"] = np.concatenate(
        [inputs["edge_index"][:, segment] for segment in arc_slices], axis=1
    )
    projected["edge_weight"] = np.concatenate(
        [inputs["edge_weight"][segment] for segment in arc_slices]
    )
    return projected


def _verify_projection(
    parent_inputs: dict[str, np.ndarray],
    parent_targets: dict[str, np.ndarray],
    indices: np.ndarray,
    inputs: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare every projected graph with its canonical D1 source row."""
    if "target_depth" in inputs:
        raise ValueError("training view must exclude audit-only target depth")
    expected = len(indices)
    checks: dict[str, Any] = {
        "graphs": expected,
        "identity_matches": 0,
        "node_structure_matches": 0,
        "edge_structure_matches": 0,
        "mask_matches": 0,
        "target_array_matches": 0,
        "first_reach_matches": 0,
        "visited_matches": 0,
        "frontier_matches": 0,
        "rollout_mask_matches": 0,
        "iid_selected": int(np.sum(parent_inputs["split"][indices] == "validation_iid")),
        "diagnostic_selected": int(np.sum(parent_inputs["split"][indices] == "development_diagnostic")),
        "ood_selected": int(
            sum(
                "ood" in str(value).lower()
                for value in (*parent_inputs["split"][indices], *parent_inputs["family"][indices])
            )
        ),
        "optimization_selected": int(np.sum(parent_inputs["role"][indices] == "optimization")),
        "internal_tune_selected": int(np.sum(parent_inputs["role"][indices] == "internal_tune")),
        "target_depth_excluded": int("target_depth" not in inputs),
    }
    for position, parent_index in enumerate(indices):
        parent_start = int(parent_inputs["arc_ptr"][parent_index])
        parent_stop = int(parent_inputs["arc_ptr"][parent_index + 1])
        start = int(inputs["arc_ptr"][position])
        stop = int(inputs["arc_ptr"][position + 1])
        identity = all(
            str(inputs[key][position]) == str(parent_inputs[key][parent_index])
            for key in ("graph_id", "split", "family", "role", "num_nodes", "source")
        )
        node_structure = (
            int(inputs["node_ptr"][position + 1] - inputs["node_ptr"][position])
            == int(parent_inputs["node_ptr"][parent_index + 1] - parent_inputs["node_ptr"][parent_index])
        )
        edge_structure = (
            int(stop - start) == int(parent_stop - parent_start)
            and np.array_equal(
                inputs["edge_index"][:, start:stop],
                parent_inputs["edge_index"][:, parent_start:parent_stop],
            )
            and np.array_equal(
                inputs["edge_weight"][start:stop],
                parent_inputs["edge_weight"][parent_start:parent_stop],
            )
        )
        input_arrays = all(
            np.array_equal(inputs[key][position], parent_inputs[key][parent_index])
            for key in ("node_mask", "time_mask")
        )
        target_arrays = all(
            np.array_equal(targets[key][position], parent_targets[key][parent_index])
            for key in TRAIN_VIEW_TARGET_KEYS
        )
        checks["identity_matches"] += int(identity)
        checks["node_structure_matches"] += int(node_structure)
        checks["edge_structure_matches"] += int(edge_structure)
        checks["mask_matches"] += int(input_arrays)
        checks["target_array_matches"] += int(target_arrays)
        checks["first_reach_matches"] += int(
            np.array_equal(targets["first_reach"][position], parent_targets["first_reach"][parent_index])
        )
        checks["visited_matches"] += int(
            np.array_equal(targets["visited"][position], parent_targets["visited"][parent_index])
        )
        checks["frontier_matches"] += int(
            np.array_equal(targets["frontier"][position], parent_targets["frontier"][parent_index])
        )
        checks["rollout_mask_matches"] += int(input_arrays)
    for key in (
        "identity_matches",
        "node_structure_matches",
        "edge_structure_matches",
        "mask_matches",
        "target_array_matches",
        "first_reach_matches",
        "visited_matches",
        "frontier_matches",
        "rollout_mask_matches",
    ):
        if checks[key] != expected:
            raise ValueError(f"projection verification failed: {key}")
    if checks["iid_selected"] or checks["diagnostic_selected"] or checks["ood_selected"]:
        raise ValueError("projection contains a forbidden split")
    if checks["target_depth_excluded"] != 1:
        raise ValueError("training view retains audit-only target depth")
    if checks["optimization_selected"] != TRAIN_VIEW_ROLES["optimization"]:
        raise ValueError("unexpected optimization graph count")
    if checks["internal_tune_selected"] != TRAIN_VIEW_ROLES["internal_tune"]:
        raise ValueError("unexpected internal-tune graph count")
    checks["status"] = "PASS"
    return checks


def _publish_view(
    output: Path,
    manifest: dict[str, Any],
    inputs: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".train-view-", dir=output.parent) as scratch:
        staged = Path(scratch) / "view"
        staged.mkdir()
        np.savez_compressed(staged / "inputs.npz", **inputs)  # type: ignore[arg-type]
        np.savez_compressed(staged / "targets.npz", **targets)  # type: ignore[arg-type]
        manifest["files"] = {name: file_sha256(staged / name) for name in sorted(_ARCHIVE_FILES)}
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"refusing to overwrite training view: {output}")
        staged.rename(output)


def extract_train_view(
    parent_dir: str | Path,
    output_dir: str | Path,
    *,
    protocol_sha256: str,
    expected_parent_content_sha256: str,
    expected_parent_manifest_sha256: str,
    expected_train_content_sha256: str,
) -> dict[str, Any]:
    """Write an exact D1 training projection after checking its registered identities."""
    parent = Path(parent_dir).resolve()
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite training view: {output}")
    if output.resolve().is_relative_to(parent):
        raise ValueError("training view must be outside the parent dataset directory")

    parent_manifest_bytes = (parent / "manifest.json").read_bytes()
    manifest_hash = hashlib.sha256(parent_manifest_bytes).hexdigest()
    if manifest_hash != expected_parent_manifest_sha256:
        raise ValueError("parent manifest file hash mismatch")
    parent_manifest = cast(dict[str, Any], json.loads(parent_manifest_bytes))
    if parent_manifest.get("milestone") != "D1":
        raise ValueError("training view requires a D1 parent")
    if parent_manifest.get("protocol_sha256") != protocol_sha256:
        raise ValueError("parent protocol hash mismatch")
    if parent_manifest.get("content_sha256") != expected_parent_content_sha256:
        raise ValueError("parent content hash mismatch")
    artifact_hashes = parent_manifest.get("files")
    if not isinstance(artifact_hashes, dict) or set(artifact_hashes) != _ARCHIVE_FILES:
        raise ValueError("unexpected parent artifact inventory")

    parent_inputs = _read_verified_arrays(
        parent / "inputs.npz", artifact_hashes["inputs.npz"], _PARENT_INPUT_KEYS
    )
    indices, selected_graphs = _selected_graphs(parent_inputs, parent_manifest)
    parent_targets = _read_verified_arrays(
        parent / "targets.npz", artifact_hashes["targets.npz"], TRAIN_VIEW_TARGET_KEYS
    )
    if dataset_content_hash(parent_inputs, parent_targets) != expected_parent_content_sha256:
        raise ValueError("parent archive content hash mismatch")

    inputs = _project_inputs(parent_inputs, indices)
    targets = {name: parent_targets[name][indices] for name in sorted(TRAIN_VIEW_TARGET_KEYS)}
    if dataset_content_hash(inputs, targets) != expected_train_content_sha256:
        raise ValueError("accepted training-pool content hash mismatch")
    del inputs["target_depth"]
    verification = _verify_projection(parent_inputs, parent_targets, indices, inputs, targets)
    if verification["graphs"] != 240:
        raise ValueError("unexpected training-pool graph count")

    manifest: dict[str, Any] = {
        "dataset_kind": TRAIN_VIEW_KIND,
        "extraction_version": TRAIN_VIEW_EXTRACTION_VERSION,
        "protocol_sha256": protocol_sha256,
        "content_sha256": dataset_content_hash(inputs, targets),
        "input_content_sha256": content_hash(inputs),
        "target_content_sha256": content_hash(targets),
        "input_keys": sorted(TRAIN_VIEW_INPUT_KEYS),
        "target_keys": sorted(TRAIN_VIEW_TARGET_KEYS),
        "parent": {
            "content_sha256": expected_parent_content_sha256,
            "train_content_sha256": expected_train_content_sha256,
            "files": {**artifact_hashes, "manifest.json": manifest_hash},
        },
        "selected_graphs": selected_graphs,
        "role_counts": TRAIN_VIEW_ROLES.copy(),
        "hash_definitions": {
            "parent_train_content_sha256": (
                "dataset content hash over the projected parent train arrays before removal of "
                "audit-only target_depth, preserving original D1 padding and dtypes with rebased pointers"
            ),
            "content_sha256": (
                "dataset content hash over the written training-view arrays after removal of "
                "audit-only target_depth"
            ),
        },
        "verification": verification,
    }
    _publish_view(output, manifest, inputs, targets)
    return manifest
