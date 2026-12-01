"""Deterministic builder for the separately scoped S001 development stress set.

This module constructs only the 48 preregistered rooted instances in
``configs/phase1a/s001_stress_v0.1.0.json``. It is not a Phase 1A split and
never touches reserved OOD data.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from data.dataset import content_hash, dataset_content_hash, file_sha256
from data.phase1a import Phase1AInstance, _build_arrays

SPLIT = "development_stress_s001"
ROLE = "development_stress"
PATH_SIZES = (32, 64, 128, 256)
TREE_SIZES = (32, 64, 128, 256)
TREE_DEPTHS = (8, 16, 24, 48, 96, 192)


def _path_sources(n: int) -> tuple[int, int, int]:
    return 0, (n - 1) // 4, (n - 1) // 2


def _tree_edges(n: int, d: int) -> list[tuple[int, int]]:
    if not 1 <= d <= n - 2:
        raise ValueError("tree cell requires 1 <= d <= n - 2")
    edges = [(index, index + 1) for index in range(d)]
    padding = n - d - 1
    offset = d + 1
    for index in range(1, padding):
        parent = (index - 1) // 2
        edges.append((offset + parent, offset + index))
    edges.append((0, offset))
    return edges


def _instance(
    graph_id: str,
    structure_id: str,
    family: str,
    graph: SparseGraph,
    source: int,
    target_depth: int,
    source_label: str,
) -> tuple[Phase1AInstance, dict[str, Any]]:
    result = run_bfs(graph, source)
    actual = result.convergence.depth
    instance = Phase1AInstance(
        graph_id=graph_id,
        split=SPLIT,
        family=family,
        graph=graph,
        source=source,
        seed=0,
        target_depth=target_depth,
        actual_depth=actual,
        role=ROLE,
    )
    row = {
        "graph_id": graph_id,
        "structure_id": structure_id,
        "family": family,
        "directed": False,
        "source": source,
        "source_label": source_label,
        "actual_depth": actual,
        "convergence_step": result.convergence.num_steps,
        "reachable_nodes": int(result.reachable.sum()),
        "instance_sha256": instance.instance_hash,
        "structure_sha256": instance.structure_hash,
    }
    return instance, row


def build_instances() -> tuple[list[Phase1AInstance], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the fixed 48 instances plus construction and instance metadata."""
    instances: list[Phase1AInstance] = []
    structures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for n in PATH_SIZES:
        graph = SparseGraph.from_edges(n, [(i, i + 1) for i in range(n - 1)])
        structure_id = f"s001-path-{n:03d}"
        sources = _path_sources(n)
        structure_rows: list[dict[str, Any]] = []
        for source in sources:
            depth = max(source, n - 1 - source)
            graph_id = f"{structure_id}-s{source:03d}"
            item, row = _instance(graph_id, structure_id, "path", graph, source, depth, "path")
            instances.append(item)
            rows.append(row)
            structure_rows.append(row)
        structures.append({
            "structure_id": structure_id,
            "family": "path",
            "directed": False,
            "num_nodes": n,
            "source_kind": "matched_path_positions",
            "structure_sha256": graph.structure_hash(),
            "instances": structure_rows,
        })

    for n in TREE_SIZES:
        for d in TREE_DEPTHS:
            if d > n - 2:
                continue
            graph = SparseGraph.from_edges(n, _tree_edges(n, d))
            structure_id = f"s001-tree-{n:03d}-d{d:03d}"
            structure_rows = []
            for source, label in ((0, "backbone_root"), (d, "backbone_endpoint")):
                result = run_bfs(graph, source)
                graph_id = f"{structure_id}-{label}"
                item, row = _instance(
                    graph_id, structure_id, "tree", graph, source, result.convergence.depth, label
                )
                instances.append(item)
                rows.append(row)
                structure_rows.append(row)
            structures.append({
                "structure_id": structure_id,
                "family": "tree",
                "directed": False,
                "num_nodes": n,
                "backbone_depth": d,
                "source_kind": "backbone_root_and_opposite_endpoint",
                "structure_sha256": graph.structure_hash(),
                "instances": structure_rows,
            })
    if len(instances) != 48 or len(structures) != 22:
        raise AssertionError("S001 design counts drifted")
    return instances, structures, rows


def rooted_order_sha256(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_bundle() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    instances, structures, rows = build_instances()
    inputs, targets = _build_arrays(instances)
    if inputs["graph_id"].tolist() != [item.graph_id for item in instances]:
        raise AssertionError("instance order drifted")
    graphs = len(instances)
    nodes = int(inputs["num_nodes"].sum())
    arcs = int(inputs["arc_ptr"][-1])
    family_counts = Counter(inputs["family"].tolist())
    depth_counts = Counter(int(value) for value in targets["depth"])
    split_counts = Counter(inputs["split"].tolist())
    role_counts = Counter(inputs["role"].tolist())
    manifest: dict[str, Any] = {
        "dataset_id": "phase1a-s001-stress-v0.1.0",
        "protocol_id": "phase1a-s001-stress-v0.1.0",
        "protocol_version": "0.1.0",
        "protocol_sha256": None,
        "milestone": "S001",
        "milestone_splits": [SPLIT],
        "claim_boundary": (
            "Prospective development-only computational stress test; not reserved "
            "confirmatory OOD evidence and not a Phase 1A campaign result."
        ),
        "counts": {
            "graphs": graphs,
            "graph_constructions": len(structures),
            "nodes": nodes,
            "arcs": arcs,
            "families": dict(sorted(family_counts.items())),
            "splits": dict(sorted(split_counts.items())),
            "roles": dict(sorted(role_counts.items())),
            "depth": {str(key): value for key, value in sorted(depth_counts.items())},
        },
        "structures": structures,
        "instances": rows,
        "rooted_order_sha256": rooted_order_sha256(rows),
        "input_keys": sorted(inputs),
        "target_keys": sorted(targets),
        "input_content_sha256": content_hash(inputs),
        "target_content_sha256": content_hash(targets),
        "content_sha256": dataset_content_hash(inputs, targets),
        "files": {},
        "isolation": {
            "ood_generated": False,
            "ood_opened": False,
            "reserved_ood_accessed": False,
            "historical_neural_evaluation_rerun": False,
        },
    }
    return inputs, targets, manifest


def write_dataset(output: str | Path, protocol_sha256: str) -> dict[str, Any]:
    directory = Path(output)
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite {directory}")
    directory.mkdir(parents=True)
    inputs, targets, manifest = build_bundle()
    manifest["protocol_sha256"] = protocol_sha256
    np.savez(directory / "inputs.npz", **inputs)  # type: ignore[arg-type]
    np.savez(directory / "targets.npz", **targets)  # type: ignore[arg-type]
    manifest["files"] = {
        "inputs.npz": file_sha256(directory / "inputs.npz"),
        "targets.npz": file_sha256(directory / "targets.npz"),
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "PATH_SIZES",
    "ROLE",
    "SPLIT",
    "TREE_DEPTHS",
    "TREE_SIZES",
    "build_bundle",
    "build_instances",
    "rooted_order_sha256",
    "write_dataset",
]
