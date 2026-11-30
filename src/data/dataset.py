"""Leakage-separated NPZ dataset serialization and audit metadata."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from algorithms.bellman_ford import run_bellman_ford
from algorithms.bfs import run_bfs
from algorithms.states import ShortestPathResult
from data.generators import PilotInstance

INPUT_KEYS = frozenset(
    {
        "instance_ids",
        "num_nodes",
        "source",
        "directed",
        "node_ptr",
        "arc_ptr",
        "edge_index",
        "edge_weight",
    }
)
TARGET_KEYS = frozenset(
    {
        "bfs_distances",
        "bfs_reachable",
        "bfs_predecessors",
        "bfs_valid_ptr",
        "bfs_valid_values",
        "bfs_num_steps",
        "bfs_num_update_steps",
        "bfs_depth",
        "bfs_num_distance_updates",
        "bfs_predecessor_tie_nodes",
        "bfs_converged",
        "bfs_stop_reason",
        "bellman_ford_distances",
        "bellman_ford_reachable",
        "bellman_ford_predecessors",
        "bellman_ford_valid_ptr",
        "bellman_ford_valid_values",
        "bellman_ford_num_steps",
        "bellman_ford_num_update_steps",
        "bellman_ford_depth",
        "bellman_ford_num_distance_updates",
        "bellman_ford_predecessor_tie_nodes",
        "bellman_ford_converged",
        "bellman_ford_stop_reason",
    }
)


def _flatten_certificates(
    results: Iterable[ShortestPathResult], total_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    values: list[int] = []
    pointer = np.empty(total_nodes + 1, dtype=np.int64)
    pointer[0] = 0
    node = 0
    for result in results:
        for predecessors in result.valid_predecessors:
            values.extend(int(item) for item in predecessors)
            node += 1
            pointer[node] = len(values)
    return pointer, np.asarray(values, dtype=np.int64)


def _summary(result: ShortestPathResult) -> dict[str, Any]:
    return {
        "depth": int(result.convergence.depth),
        "num_steps": int(result.convergence.num_steps),
        "num_update_steps": int(result.convergence.num_update_steps),
        "num_distance_updates": int(result.convergence.num_distance_updates),
        "reachable_nodes": int(np.count_nonzero(result.reachable)),
        "predecessor_tie_nodes": int(
            sum(1 for item in result.valid_predecessors if item.size > 1)
        ),
        "converged": bool(result.convergence.converged),
        "stop_reason": result.convergence.stop_reason,
    }


def build_dataset_arrays(
    instances: Iterable[PilotInstance],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Return graph inputs, exact targets, and per-instance audit records."""
    items = list(instances)
    if not items:
        raise ValueError("at least one instance is required")
    total_nodes = sum(item.graph.num_nodes for item in items)

    node_ptr = np.empty(len(items) + 1, dtype=np.int64)
    arc_ptr = np.empty(len(items) + 1, dtype=np.int64)
    node_ptr[0] = 0
    arc_ptr[0] = 0
    for index, item in enumerate(items):
        node_ptr[index + 1] = node_ptr[index] + item.graph.num_nodes
        arc_ptr[index + 1] = arc_ptr[index] + item.graph.num_arcs

    edge_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    bfs_results: list[ShortestPathResult] = []
    bellman_results: list[ShortestPathResult] = []
    for item in items:
        bfs_results.append(run_bfs(item.graph, item.source))
        bellman_results.append(run_bellman_ford(item.graph, item.source))
        edge_parts.append(item.graph.edge_index)
        weight_parts.append(item.graph.edge_weight)
    edge_index = (
        np.concatenate(edge_parts, axis=1)
        if edge_parts
        else np.empty((2, 0), dtype=np.int64)
    )
    edge_weight = (
        np.concatenate(weight_parts) if weight_parts else np.empty(0, dtype=np.int64)
    )

    inputs = {
        "instance_ids": np.asarray(
            [item.instance_id for item in items], dtype="<U64"
        ),
        "num_nodes": np.asarray([item.graph.num_nodes for item in items], dtype=np.int64),
        "source": np.asarray([item.source for item in items], dtype=np.int64),
        "directed": np.asarray([item.graph.directed for item in items], dtype=bool),
        "node_ptr": node_ptr,
        "arc_ptr": arc_ptr,
        "edge_index": edge_index.astype(np.int64, copy=False),
        "edge_weight": edge_weight.astype(np.int64, copy=False),
    }

    targets: dict[str, np.ndarray] = {}
    for prefix, results in (
        ("bfs", bfs_results),
        ("bellman_ford", bellman_results),
    ):
        targets[f"{prefix}_distances"] = np.concatenate(
            [result.distances for result in results]
        ).astype(np.float64, copy=False)
        targets[f"{prefix}_reachable"] = np.concatenate(
            [result.reachable for result in results]
        ).astype(bool, copy=False)
        targets[f"{prefix}_predecessors"] = np.concatenate(
            [result.predecessors for result in results]
        ).astype(np.int64, copy=False)
        pointer, values = _flatten_certificates(results, total_nodes)
        targets[f"{prefix}_valid_ptr"] = pointer
        targets[f"{prefix}_valid_values"] = values
        targets[f"{prefix}_num_steps"] = np.asarray(
            [result.convergence.num_steps for result in results], dtype=np.int64
        )
        targets[f"{prefix}_num_update_steps"] = np.asarray(
            [result.convergence.num_update_steps for result in results], dtype=np.int64
        )
        targets[f"{prefix}_depth"] = np.asarray(
            [result.convergence.depth for result in results], dtype=np.int64
        )
        targets[f"{prefix}_num_distance_updates"] = np.asarray(
            [result.convergence.num_distance_updates for result in results],
            dtype=np.int64,
        )
        targets[f"{prefix}_predecessor_tie_nodes"] = np.asarray(
            [sum(1 for item in result.valid_predecessors if item.size > 1) for result in results],
            dtype=np.int64,
        )
        targets[f"{prefix}_converged"] = np.asarray(
            [result.convergence.converged for result in results], dtype=bool
        )
        reasons = [result.convergence.stop_reason for result in results]
        width = max(len(reason) for reason in reasons)
        targets[f"{prefix}_stop_reason"] = np.asarray(reasons, dtype=f"<U{width}")

    records: list[dict[str, Any]] = []
    for index, (item, bfs, bellman) in enumerate(zip(items, bfs_results, bellman_results)):
        records.append(
            {
                "instance_id": item.instance_id,
                "family": item.family,
                "params": item.params,
                "seed": item.seed,
                "source": item.source,
                "num_nodes": item.graph.num_nodes,
                "num_arcs": item.graph.num_arcs,
                "num_edges": item.graph.num_edges,
                "directed": item.graph.directed,
                "node_offset": int(node_ptr[index]),
                "arc_offset": int(arc_ptr[index]),
                "structure_sha256": item.structure_hash,
                "instance_sha256": item.instance_hash,
                "bfs": _summary(bfs),
                "bellman_ford": _summary(bellman),
            }
        )

    if set(inputs) != INPUT_KEYS or set(targets) != TARGET_KEYS:
        raise AssertionError("dataset key inventory drifted from the frozen contract")
    return inputs, targets, records


def content_hash(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(arrays[key])
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(array.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def dataset_content_hash(
    inputs: Mapping[str, np.ndarray], targets: Mapping[str, np.ndarray]
) -> str:
    combined = content_hash(inputs) + content_hash(targets)
    return hashlib.sha256(combined.encode("ascii")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_instances(instances: Iterable[PilotInstance]) -> dict[str, Any]:
    items = list(instances)
    by_structure: dict[str, list[str]] = defaultdict(list)
    for item in items:
        by_structure[item.structure_hash].append(item.instance_id)
    exact_groups = sorted(
        (sorted(group) for group in by_structure.values() if len(group) > 1),
        key=lambda group: group[0],
    )
    duplicate_count = sum(len(group) - 1 for group in exact_groups)

    buckets: dict[tuple[bool, int], list[PilotInstance]] = defaultdict(list)
    for item in items:
        buckets[(item.graph.directed, item.graph.num_nodes)].append(item)
    isomorphic_groups: list[list[str]] = []
    for bucket in buckets.values():
        representatives: list[PilotInstance] = []
        groups: list[list[str]] = []
        for item in bucket:
            for index, representative in enumerate(representatives):
                if nx.is_isomorphic(
                    item.graph.to_networkx(), representative.graph.to_networkx()
                ):
                    groups[index].append(item.instance_id)
                    break
            else:
                representatives.append(item)
                groups.append([item.instance_id])
        isomorphic_groups.extend(
            sorted(group) for group in groups if len(group) > 1
        )
    isomorphic_groups.sort(key=lambda group: group[0])

    return {
        "exact_duplicate_instance_count": duplicate_count,
        "exact_duplicate_groups": exact_groups,
        "isomorphic_groups": isomorphic_groups,
        "isomorphism_audit_complete": True,
        "isomorphism_method": "NetworkX is_isomorphic on unweighted structure within equal node count and directedness",
        "isomorphism_caveat": "Greedy grouping is an audit, not a proof that future split boundaries are leakage-free.",
    }


def _write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]


def write_pilot_dataset(
    instances: Iterable[PilotInstance],
    output_dir: str | Path,
    *,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Write immutable NPZ artifacts plus a JSON manifest."""
    items = list(instances)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    names = ("inputs.npz", "targets.npz", "manifest.json")
    existing = [name for name in names if (destination / name).exists()]
    if existing:
        raise FileExistsError(f"artifact already exists: {', '.join(existing)}")

    inputs, targets, records = build_dataset_arrays(items)
    input_path = destination / "inputs.npz"
    target_path = destination / "targets.npz"
    _write_npz(input_path, inputs)
    _write_npz(target_path, targets)

    counts = {
        "instances": len(items),
        "nodes": int(sum(item.graph.num_nodes for item in items)),
        "arcs": int(sum(item.graph.num_arcs for item in items)),
    }
    manifest: dict[str, Any] = {
        "dataset_id": protocol["pilot"]["dataset_id"],
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["version"],
        "protocol_sha256": protocol_sha256,
        "generated_at": generated_at
        or datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "master_seed": int(protocol["master_seed"]),
        "counts": counts,
        "family_counts": dict(sorted(Counter(item.family for item in items).items())),
        "content_sha256": dataset_content_hash(inputs, targets),
        "input_content_sha256": content_hash(inputs),
        "target_content_sha256": content_hash(targets),
        "files": {
            "inputs.npz": file_sha256(input_path),
            "targets.npz": file_sha256(target_path),
        },
        "input_keys": sorted(INPUT_KEYS),
        "target_keys": sorted(TARGET_KEYS),
        "instances": records,
        "audits": audit_instances(items),
        "splits": protocol["split_policy"],
        "claim_boundary": protocol["phase0_claim_boundary"],
    }
    manifest_path = destination / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as loaded:
        return {key: loaded[key].copy() for key in loaded.files}
