"""Independent symbolic verification and historical-overlap audit for S001."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from algorithms.bfs import run_bfs
from algorithms.controls import max_reach_control, min_plus_control
from algorithms.graph import SparseGraph
from data.dataset import file_sha256

SPLIT = "development_stress_s001"
PATH_SIZES = (32, 64, 128, 256)
TREE_SIZES = (32, 64, 128, 256)
TREE_DEPTHS = (8, 16, 24, 48, 96, 192)


def _path_sources(n: int) -> tuple[int, int, int]:
    return 0, (n - 1) // 4, (n - 1) // 2


def _tree_edges(n: int, d: int) -> list[tuple[int, int]]:
    edges = [(index, index + 1) for index in range(d)]
    padding = n - d - 1
    offset = d + 1
    for index in range(1, padding):
        edges.append((offset + (index - 1) // 2, offset + index))
    edges.append((0, offset))
    return edges


def _canonical_edges(edge_index: np.ndarray) -> list[tuple[int, int]]:
    return sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in edge_index.T})


def _nx_distances(n: int, edges: list[tuple[int, int]], source: int) -> np.ndarray:
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    lengths = nx.single_source_shortest_path_length(graph, source)
    return np.asarray([lengths.get(node, -1) for node in range(n)], dtype=np.int64)


def _deque_distances(n: int, edges: list[tuple[int, int]], source: int) -> np.ndarray:
    adjacency: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    distances = [-1] * n
    distances[source] = 0
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if distances[neighbor] < 0:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return np.asarray(distances, dtype=np.int64)


def _expected_instances() -> dict[str, dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {}
    for n in PATH_SIZES:
        for source in _path_sources(n):
            expected[f"s001-path-{n:03d}-s{source:03d}"] = {
                "family": "path",
                "num_nodes": n,
                "source": source,
                "depth": max(source, n - 1 - source),
                "source_label": "path",
                "backbone_depth": None,
            }
    for n in TREE_SIZES:
        for d in TREE_DEPTHS:
            if d > n - 2:
                continue
            for source, label in ((0, "backbone_root"), (d, "backbone_endpoint")):
                expected[f"s001-tree-{n:03d}-d{d:03d}-{label}"] = {
                    "family": "tree",
                    "num_nodes": n,
                    "source": source,
                    "depth": d if label == "backbone_root" else None,
                    "source_label": label,
                    "backbone_depth": d,
                }
    return expected


def _historical_inventory(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    with np.load(path / "inputs.npz", allow_pickle=False) as archive:
        inputs = {name: archive[name] for name in archive.files}
    structures: dict[str, str] = {}
    instances: dict[str, str] = {}
    by_node: dict[int, list[tuple[str, SparseGraph]]] = {}
    directed_by_id = {
        str(row["graph_id"]): bool(row["directed"]) for row in manifest["instances"]
    }
    for index, graph_id in enumerate(inputs["graph_id"].tolist()):
        start, stop = int(inputs["arc_ptr"][index]), int(inputs["arc_ptr"][index + 1])
        graph = SparseGraph(
            int(inputs["num_nodes"][index]),
            inputs["edge_index"][:, start:stop],
            inputs["edge_weight"][start:stop],
            directed=directed_by_id[str(graph_id)],
        )
        structure = graph.structure_hash()
        structures[structure] = str(graph_id)
        instances[graph.instance_hash(int(inputs["source"][index]))] = str(graph_id)
        if not graph.directed:
            by_node.setdefault(graph.num_nodes, []).append((str(graph_id), graph))
    return {
        "manifest": manifest,
        "structures": structures,
        "instances": instances,
        "by_node": by_node,
        "content_sha256": manifest["content_sha256"],
        "manifest_file_sha256": file_sha256(path / "manifest.json"),
    }


def verify_dataset(dataset_dir: str | Path, historical_dirs: list[Path]) -> dict[str, Any]:
    directory = Path(dataset_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    with np.load(directory / "inputs.npz", allow_pickle=False) as archive:
        inputs = {name: archive[name] for name in archive.files}
    with np.load(directory / "targets.npz", allow_pickle=False) as archive:
        targets = {name: archive[name] for name in archive.files}
    errors: list[str] = []
    expected = _expected_instances()
    graph_ids = inputs["graph_id"].tolist()
    if graph_ids != [row["graph_id"] for row in manifest.get("instances", [])]:
        errors.append("manifest instance order does not match inputs")
    if set(graph_ids) != set(expected) or len(graph_ids) != 48:
        errors.append("rooted-instance set is not the frozen 48")
    if len(manifest.get("structures", [])) != 22:
        errors.append("structure count is not 22")
    if manifest.get("counts", {}).get("graphs") != 48:
        errors.append("manifest rooted graph count is not 48")
    if set(inputs["split"].tolist()) != {SPLIT} or set(inputs["role"].tolist()) != {"development_stress"}:
        errors.append("split or role labels drifted")

    by_structure: dict[str, list[str]] = {}
    size_checks = 0
    edge_checks = 0
    degree_checks = 0
    connectivity_checks = 0
    construction_checks = 0
    bfs_mismatch = 0
    max_reach_mismatch = 0
    min_plus_mismatch = 0
    target_mismatch = 0
    mask_mismatch = 0
    all_structures: dict[str, SparseGraph] = {}
    for index, graph_id in enumerate(graph_ids):
        if graph_id not in expected:
            continue
        spec = expected[graph_id]
        n = int(inputs["num_nodes"][index])
        source = int(inputs["source"][index])
        start, stop = int(inputs["arc_ptr"][index]), int(inputs["arc_ptr"][index + 1])
        graph = SparseGraph(n, inputs["edge_index"][:, start:stop], inputs["edge_weight"][start:stop], directed=False)
        edges = _canonical_edges(graph.edge_index)
        all_structures[graph_id] = graph
        by_structure.setdefault(graph.structure_hash(), []).append(graph_id)
        if n != spec["num_nodes"] or source != spec["source"]:
            errors.append(f"{graph_id}: size or source mismatch")
        size_checks += 1
        if len(edges) != n - 1:
            errors.append(f"{graph_id}: undirected edge count is not n-1")
        edge_checks += 1
        if spec["family"] == "path":
            wanted = [(node, node + 1) for node in range(n - 1)]
        else:
            wanted = _canonical_edges(np.asarray(_tree_edges(n, int(spec["backbone_depth"]))).T)
        if edges != wanted:
            errors.append(f"{graph_id}: construction edges differ from the registered recipe")
        construction_checks += 1
        nx_graph = nx.Graph()
        nx_graph.add_nodes_from(range(n))
        nx_graph.add_edges_from(edges)
        if nx.number_connected_components(nx_graph) != 1:
            errors.append(f"{graph_id}: not connected")
        connectivity_checks += 1
        degree = max(dict(nx_graph.degree()).values())
        if degree > 3:
            errors.append(f"{graph_id}: maximum degree {degree} exceeds 3")
        degree_checks += 1
        if spec["family"] == "tree":
            d = int(spec["backbone_depth"])
            root_dist = nx.single_source_shortest_path_length(nx_graph, 0)
            if root_dist.get(d) != d:
                errors.append(f"{graph_id}: backbone root depth is not d")
            padding = [node for node in range(d + 1, n)]
            if any(root_dist.get(node, n + 1) > d for node in padding):
                errors.append(f"{graph_id}: padding vertex farther than d from backbone root")

        nx_dist = _nx_distances(n, edges, source)
        deque_dist = _deque_distances(n, edges, source)
        if not np.array_equal(nx_dist, deque_dist):
            errors.append(f"{graph_id}: NetworkX and deque BFS disagree")
            bfs_mismatch += 1
        reference = run_bfs(graph, source)
        expected_first = np.where(nx_dist >= 0, nx_dist, -1).astype(np.int64)
        if not np.array_equal(expected_first[:n], targets["first_reach"][index, :n]):
            errors.append(f"{graph_id}: first_reach target differs from BFS")
            target_mismatch += 1
        expected_reachable = nx_dist >= 0
        if not np.array_equal(expected_reachable[:n], targets["reachable"][index, :n]):
            errors.append(f"{graph_id}: reachable mask differs from BFS")
            target_mismatch += 1
        expected_depth = int(nx_dist.max()) if expected_reachable.any() else 0
        if int(targets["depth"][index]) != expected_depth:
            errors.append(f"{graph_id}: depth target differs from BFS")
            target_mismatch += 1
        if spec["depth"] is not None and expected_depth != spec["depth"]:
            errors.append(f"{graph_id}: analytical depth expectation failed")
        if int(targets["convergence_step"][index]) != reference.convergence.num_steps:
            errors.append(f"{graph_id}: convergence_step differs from BFS")
            target_mismatch += 1

        reach = max_reach_control(graph, source)
        plus = min_plus_control(graph, source)
        for step in range(n + 1):
            reach_state = reach.states[min(step, reach.states.shape[0] - 1)]
            if not np.array_equal(reach_state[:n], targets["visited"][index, step, :n]):
                errors.append(f"{graph_id}: MAX-REACH visited mismatch at round {step}")
                max_reach_mismatch += 1
                break
            if not np.array_equal(reach.frontiers[min(step, reach.frontiers.shape[0] - 1), :n], targets["frontier"][index, step, :n]):
                errors.append(f"{graph_id}: MAX-REACH frontier mismatch at round {step}")
                max_reach_mismatch += 1
                break
        finite = np.isfinite(plus.states[-1, :n])
        if not np.array_equal(finite, np.isfinite(targets["distance"][index, :n])):
            errors.append(f"{graph_id}: MIN-PLUS reach mismatch")
            min_plus_mismatch += 1
        if not np.array_equal(plus.states[-1, :n][finite], targets["distance"][index, :n][finite]):
            errors.append(f"{graph_id}: MIN-PLUS distance mismatch")
            min_plus_mismatch += 1
        if not np.array_equal(reach.first_reach[:n], expected_first[:n]):
            errors.append(f"{graph_id}: MAX-REACH first-reach differs from BFS")
            max_reach_mismatch += 1
        if not np.array_equal(plus.first_reach[:n], expected_first[:n]):
            errors.append(f"{graph_id}: MIN-PLUS first-reach differs from BFS")
            min_plus_mismatch += 1

        if not bool(inputs["node_mask"][index, :n].all()) or bool(inputs["node_mask"][index, n:].any()):
            errors.append(f"{graph_id}: node mask drifted")
            mask_mismatch += 1
        if not bool(inputs["time_mask"][index, : n + 1].all()) or bool(inputs["time_mask"][index, n + 1 :].any()):
            errors.append(f"{graph_id}: time mask drifted")
            mask_mismatch += 1
        if bool(targets["visited"][index, n + 1 :, :].any()) or bool(targets["frontier"][index, n + 1 :, :].any()):
            errors.append(f"{graph_id}: target padding contains values")
            mask_mismatch += 1
        if bool(targets["visited"][index, :, n:].any()) or bool(targets["frontier"][index, :, n:].any()):
            errors.append(f"{graph_id}: node padding contains values")
            mask_mismatch += 1

    for structure, members in by_structure.items():
        if len(members) not in (2, 3):
            errors.append(f"{structure}: unexpected matched-source group size {len(members)}")
    path_groups = [members for members in by_structure.values() if all("path" in item for item in members)]
    if len(path_groups) != 4 or any(len(members) != 3 for members in path_groups):
        errors.append("path matched-source groups are not four groups of three")
    tree_groups = [members for members in by_structure.values() if all("tree" in item for item in members)]
    if len(tree_groups) != 18 or any(len(members) != 2 for members in tree_groups):
        errors.append("tree source pairs are not eighteen pairs")

    overlap: dict[str, Any] = {"historical": {}, "exact_structure": [], "exact_instance": [], "isomorphic": []}
    s001_structures = {graph.structure_hash(): graph for graph in all_structures.values()}
    s001_instances = {
        graph.instance_hash(int(inputs["source"][index])): graph_id
        for index, graph_id in enumerate(graph_ids)
        for graph in [all_structures[graph_id]]
    }
    for path in historical_dirs:
        inventory = _historical_inventory(path)
        overlap["historical"][path.name] = {
            "content_sha256": inventory["content_sha256"],
            "manifest_file_sha256": inventory["manifest_file_sha256"],
            "structures": len(inventory["structures"]),
            "instances": len(inventory["instances"]),
        }
        for structure, graph_id in inventory["structures"].items():
            if structure in s001_structures:
                overlap["exact_structure"].append({"s001_structure_sha256": structure, "historical": graph_id, "dataset": path.name})
        for instance, graph_id in inventory["instances"].items():
            if instance in s001_instances:
                overlap["exact_instance"].append({"s001": s001_instances[instance], "historical": graph_id, "dataset": path.name})
        for s001_graph in s001_structures.values():
            if s001_graph.num_nodes != 32:
                continue
            for historical_id, historical_graph in inventory["by_node"].get(32, []):
                if s001_graph.structure_hash() == historical_graph.structure_hash():
                    continue
                if nx.is_isomorphic(nx.Graph(_canonical_edges(s001_graph.edge_index)), nx.Graph(_canonical_edges(historical_graph.edge_index))):
                    overlap["isomorphic"].append({"s001": s001_graph.structure_hash(), "historical": historical_id, "dataset": path.name})

    overlap["exact_structure_count"] = len(overlap["exact_structure"])
    overlap["exact_instance_count"] = len(overlap["exact_instance"])
    overlap["isomorphic_count"] = len(overlap["isomorphic"])
    checks = {
        "rooted_instances": len(graph_ids),
        "graph_constructions": len(by_structure),
        "size_checks": size_checks,
        "edge_checks": edge_checks,
        "degree_checks": degree_checks,
        "connectivity_checks": connectivity_checks,
        "construction_checks": construction_checks,
        "bfs_mismatch": bfs_mismatch,
        "max_reach_mismatch": max_reach_mismatch,
        "min_plus_mismatch": min_plus_mismatch,
        "target_mismatch": target_mismatch,
        "mask_mismatch": mask_mismatch,
    }
    return {
        "status": "S001_CHECKS_PASSED" if not errors else "S001_CHECKS_FAILED",
        "checks": checks,
        "mismatch_total": len(errors),
        "mismatches": errors,
        "overlap": overlap,
        "hashes": {
            "inputs_sha256": file_sha256(directory / "inputs.npz"),
            "targets_sha256": file_sha256(directory / "targets.npz"),
            "manifest_sha256": file_sha256(directory / "manifest.json"),
            "content_sha256": manifest["content_sha256"],
            "rooted_order_sha256": manifest["rooted_order_sha256"],
        },
    }
