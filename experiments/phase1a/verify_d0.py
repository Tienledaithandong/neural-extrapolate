"""Independent acceptance verification for the formal Phase 1A D0 dataset.

This script reads only the frozen NPZ artifacts and manifest. It rebuilds each
graph, checks the symbolic BFS, MAX-REACH, and MIN-PLUS references against
NetworkX, and checks allocation, reservations, and leakage separation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from algorithms.bfs import run_bfs
from algorithms.controls import control_oracle_mismatches, max_reach_control, min_plus_control
from algorithms.graph import SparseGraph
from data import phase1a_constructive as constructive
from data.dataset import content_hash, dataset_content_hash, file_sha256


def _load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as arrays:
        return {key: np.array(arrays[key], copy=True) for key in arrays.files}


def _problem(problems: list[str], counts: dict[str, int], category: str, detail: str) -> None:
    counts[category] = counts.get(category, 0) + 1
    problems.append(f"{category}: {detail}")


def _reconstruct(
    inputs: dict[str, np.ndarray], manifest: dict[str, Any], index: int
) -> SparseGraph:
    arc_start = int(inputs["arc_ptr"][index])
    arc_stop = int(inputs["arc_ptr"][index + 1])
    edges = inputs["edge_index"][:, arc_start:arc_stop].copy()
    return SparseGraph(
        int(inputs["num_nodes"][index]),
        edges,
        inputs["edge_weight"][arc_start:arc_stop].copy(),
        directed=bool(manifest["instances"][index]["directed"]),
    )


def verify(dataset_dir: Path, protocol_path: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    inputs = _load_arrays(dataset_dir / "inputs.npz")
    targets = _load_arrays(dataset_dir / "targets.npz")
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    counts: dict[str, int] = {}
    expected_inputs = set(manifest["input_keys"])
    expected_targets = set(manifest["target_keys"])
    if set(inputs) != expected_inputs:
        _problem(problems, counts, "input_target_separation", "input key inventory mismatch")
    if set(targets) != expected_targets:
        _problem(problems, counts, "input_target_separation", "target key inventory mismatch")
    if set(inputs) & set(targets):
        _problem(problems, counts, "input_target_separation", "input and target keys overlap")
    for forbidden in ("visited", "frontier", "first_reach", "distance", "reachable", "depth", "convergence_step"):
        if forbidden in inputs:
            _problem(problems, counts, "input_target_separation", f"target field {forbidden} in inputs")
    n_graphs = int(manifest["counts"]["graphs"])
    if n_graphs != 12 or len(inputs["num_nodes"]) != 12:
        _problem(problems, counts, "allocation", f"expected 12 graphs, got {n_graphs}")
    if dataset_content_hash(inputs, targets) != manifest["content_sha256"]:
        _problem(problems, counts, "artifact_integrity", "content hash mismatch")
    if content_hash(inputs) != manifest["input_content_sha256"]:
        _problem(problems, counts, "artifact_integrity", "input content hash mismatch")
    if content_hash(targets) != manifest["target_content_sha256"]:
        _problem(problems, counts, "artifact_integrity", "target content hash mismatch")
    for name, arrays in (("inputs.npz", inputs), ("targets.npz", targets)):
        if file_sha256(dataset_dir / name) != manifest["files"].get(name):
            _problem(problems, counts, "artifact_integrity", f"{name} file hash mismatch")

    spec = protocol["dataset"]["tiny"]
    allocation = {
        family: value
        for family, value in protocol["dataset"]["family_allocations"]["tiny"].items()
        if value > 0
    }
    family_counts = Counter(str(value) for value in inputs["family"])
    if dict(family_counts) != allocation:
        _problem(problems, counts, "allocation", f"family counts {dict(family_counts)} != {allocation}")
    if {str(value) for value in inputs["split"]} != {"tiny"}:
        _problem(problems, counts, "allocation", "non-tiny split in D0")
    if {str(value) for value in inputs["role"]} != {"optimization"}:
        _problem(problems, counts, "allocation", "non-optimization role in D0")
    if int(manifest["counts"]["nodes"]) != int(np.sum(inputs["num_nodes"])):
        _problem(problems, counts, "allocation", "node count mismatch")
    if int(manifest["counts"]["arcs"]) != int(inputs["edge_index"].shape[1]):
        _problem(problems, counts, "allocation", "arc count mismatch")

    graphs: list[SparseGraph] = []
    exact_hashes: list[str] = []
    exact_deterministic = 0
    zero_count = 0
    unreachable_count = 0
    nx_pairs = 0
    for index in range(n_graphs):
        try:
            graph = _reconstruct(inputs, manifest, index)
        except Exception as exc:  # noqa: BLE001 - record every reconstruction failure
            _problem(problems, counts, "graph_source", f"graph {index} reconstruction failed: {exc}")
            continue
        graphs.append(graph)
        n = graph.num_nodes
        source = int(inputs["source"][index])
        record = manifest["instances"][index]
        if not 0 <= source < n:
            _problem(problems, counts, "graph_source", f"graph {index} source out of range")
        if n != int(record["num_nodes"]) or graph.num_arcs != int(record["num_arcs"]):
            _problem(problems, counts, "graph_source", f"graph {index} shape mismatch")
        if str(inputs["graph_id"][index]) != record["graph_id"]:
            _problem(problems, counts, "graph_source", f"graph {index} id mismatch")
        if str(inputs["family"][index]) != record["family"]:
            _problem(problems, counts, "allocation", f"graph {index} family mismatch")
        if str(inputs["split"][index]) != record["split"]:
            _problem(problems, counts, "allocation", f"graph {index} split mismatch")
        if np.any(graph.edge_index < 0) or np.any(graph.edge_index >= n):
            _problem(problems, counts, "graph_source", f"graph {index} endpoint out of range")
        if np.any(graph.edge_weight <= 0):
            _problem(problems, counts, "graph_source", f"graph {index} nonpositive weight")
        if not bool(inputs["node_mask"][index, :n].all()) or bool(inputs["node_mask"][index, n:].any()):
            _problem(problems, counts, "input_target_separation", f"graph {index} node mask invalid")
        if not bool(inputs["time_mask"][index, : n + 1].all()) or bool(inputs["time_mask"][index, n + 1 :].any()):
            _problem(problems, counts, "input_target_separation", f"graph {index} time mask invalid")

        bfs = run_bfs(graph, source)
        nx_graph = graph.to_networkx()
        nx_lengths = nx.single_source_shortest_path_length(nx_graph, source)
        nx_distances = np.full(n, np.inf, dtype=np.float64)
        for node, value in nx_lengths.items():
            nx_distances[int(node)] = float(value)
        if not np.array_equal(bfs.distances, nx_distances):
            _problem(problems, counts, "bfs_networkx", f"graph {index} BFS/NetworkX distance mismatch")
        if bool(np.any(bfs.reachable != np.isfinite(nx_distances))):
            _problem(problems, counts, "bfs_networkx", f"graph {index} BFS/NetworkX reachability mismatch")

        max_control = max_reach_control(graph, source)
        min_control = min_plus_control(graph, source)
        control_problems = control_oracle_mismatches(graph, source)
        if control_problems:
            _problem(problems, counts, "max_reach_trajectory", f"graph {index}: {control_problems}")
        if not np.array_equal(max_control.reachable, bfs.reachable):
            _problem(problems, counts, "max_reach_trajectory", f"graph {index} MAX reachability mismatch")
        if max_control.terminal_step != bfs.convergence.num_steps:
            _problem(problems, counts, "terminal_no_change", f"graph {index} MAX terminal step mismatch")
        if not max_control.converged:
            _problem(problems, counts, "terminal_no_change", f"graph {index} MAX did not converge")
        if len(max_control.states) > 1 and not np.array_equal(max_control.states[-1], max_control.states[-2]):
            _problem(problems, counts, "terminal_no_change", f"graph {index} MAX terminal state changed")
        if min_control.terminal_step != bfs.convergence.num_steps:
            _problem(problems, counts, "min_plus_distance", f"graph {index} MIN-PLUS terminal step mismatch")
        if not np.array_equal(min_control.distances, bfs.distances):
            _problem(problems, counts, "min_plus_distance", f"graph {index} MIN-PLUS distance mismatch")
        dijkstra = nx.single_source_dijkstra_path_length(nx_graph, source, weight="weight")
        weighted = np.full(n, np.inf, dtype=np.float64)
        for node, value in dijkstra.items():
            weighted[int(node)] = float(value)
        if not np.array_equal(min_control.distances, weighted):
            _problem(problems, counts, "min_plus_distance", f"graph {index} MIN-PLUS/Dijkstra mismatch")

        target_distance = np.asarray(targets["distance"][index, :n], dtype=np.float64)
        target_first = np.asarray(targets["first_reach"][index, :n], dtype=np.int64)
        expected_first = np.where(np.isfinite(bfs.distances), bfs.distances, -1).astype(np.int64)
        if not np.array_equal(target_distance, bfs.distances):
            _problem(problems, counts, "first_reach", f"graph {index} distance target mismatch")
        if not np.array_equal(target_first, expected_first):
            _problem(problems, counts, "first_reach", f"graph {index} first-reach target mismatch")
        if not np.array_equal(targets["reachable"][index, :n], bfs.reachable):
            _problem(problems, counts, "unreachable", f"graph {index} reachable target mismatch")
        if int(targets["depth"][index]) != bfs.convergence.depth:
            _problem(problems, counts, "first_reach", f"graph {index} depth mismatch")
        if int(targets["convergence_step"][index]) != bfs.convergence.num_steps:
            _problem(problems, counts, "terminal_no_change", f"graph {index} convergence step mismatch")
        if int(inputs["target_depth"][index]) != int(bfs.convergence.depth):
            _problem(problems, counts, "depth_constraints", f"graph {index} target depth mismatch")
        if int(record["actual_depth"]) != int(bfs.convergence.depth):
            _problem(problems, counts, "depth_constraints", f"graph {index} actual depth mismatch")
        if int(record["target_depth"]) != int(bfs.convergence.depth):
            _problem(problems, counts, "depth_constraints", f"graph {index} manifest target depth mismatch")
        if not (int(spec["n_min"]) <= n <= int(spec["n_max"])):
            _problem(problems, counts, "depth_constraints", f"graph {index} node count outside tiny range")
        depth = int(bfs.convergence.depth)
        if depth == 0:
            zero_count += 1
            if graph.degree_sequence()[source] != 0:
                _problem(problems, counts, "depth_constraints", f"graph {index} depth zero source not isolated")
        if depth > int(spec["depth_max"]):
            _problem(problems, counts, "depth_constraints", f"graph {index} depth outside tiny range")
        if not bfs.reachable.all():
            unreachable_count += 1
        for step in range(n + 1):
            terminal_index = min(step, max_control.terminal_step)
            if not np.array_equal(targets["visited"][index, step, :n], max_control.states[terminal_index]):
                _problem(problems, counts, "frontier_visited_timing", f"graph {index} visited step {step}")
            if not np.array_equal(targets["frontier"][index, step, :n], max_control.frontiers[terminal_index]):
                _problem(problems, counts, "frontier_visited_timing", f"graph {index} frontier step {step}")
        if not np.array_equal(targets["visited"][index, max_control.terminal_step, :n], max_control.reachable):
            _problem(problems, counts, "frontier_visited_timing", f"graph {index} terminal visited")
        if np.any(targets["visited"][index, :, n:]) or np.any(targets["frontier"][index, :, n:]):
            _problem(problems, counts, "input_target_separation", f"graph {index} target outside node mask")
        if np.any(target_first < -1) or np.any(target_first >= n):
            _problem(problems, counts, "unreachable", f"graph {index} invalid first-reach sentinel")
        if np.any(np.isfinite(target_distance) & (target_distance < 0)):
            _problem(problems, counts, "unreachable", f"graph {index} negative finite distance")
        if not np.array_equal(np.isfinite(target_distance), targets["reachable"][index, :n]):
            _problem(problems, counts, "unreachable", f"graph {index} distance/reachable disagreement")
        if not np.array_equal((target_first >= 0), targets["reachable"][index, :n]):
            _problem(problems, counts, "unreachable", f"graph {index} first-reach/reachable disagreement")

        digest = graph.structure_hash()
        exact_hashes.append(digest)
        if str(record["structure_sha256"]) != digest:
            _problem(problems, counts, "artifact_integrity", f"graph {index} structure hash mismatch")
        if str(record["family"]) != "tree":
            exact_deterministic += 1
    if len(set(exact_hashes)) != len(exact_hashes):
        _problem(problems, counts, "global_uniqueness", "duplicate exact structure hash")
    for left in range(len(graphs)):
        for right in range(left + 1, len(graphs)):
            a, b = graphs[left], graphs[right]
            if a.num_nodes == b.num_nodes and a.directed == b.directed:
                nx_pairs += 1
                if nx.is_isomorphic(a.to_networkx(), b.to_networkx()):
                    _problem(problems, counts, "global_uniqueness", f"isomorphic pair {left},{right}")
    if int(manifest["audits"]["exact_duplicate_instance_count"]) != 0:
        _problem(problems, counts, "global_uniqueness", "manifest reports exact duplicates")
    if manifest["audits"]["isomorphic_groups"]:
        _problem(problems, counts, "global_uniqueness", "manifest reports isomorphic groups")
    if zero_count != int(spec["depth_zero_exception"]):
        _problem(problems, counts, "depth_constraints", f"zero-depth count {zero_count}")
    if exact_deterministic != 11:
        _problem(problems, counts, "allocation", f"expected 11 deterministic graphs, got {exact_deterministic}")
    if unreachable_count < int(spec["min_unreachable"]):
        _problem(problems, counts, "unreachable", f"unreachable graphs {unreachable_count}")

    preflight = constructive.constructive_preflight(protocol, fixture=False)
    matching = preflight["matching"]
    if matching["matched_slots"] != 270 or matching["required_slots"] != 270:
        _problem(problems, counts, "reservations", "matching is not 270/270")
    if matching["unmatched_slots"]:
        _problem(problems, counts, "reservations", "unmatched deterministic slots")
    if preflight["reservations"]["class_count"] != 270:
        _problem(problems, counts, "reservations", "reservation count is not 270")
    if not preflight["reservations"]["before_stochastic_sampling"]:
        _problem(problems, counts, "reservations", "reservations are not before stochastic sampling")
    reserved_hashes = {assignment["structure_sha256"] for assignment in matching["assignments"]}
    deterministic_hashes = {
        exact_hashes[index]
        for index in range(len(exact_hashes))
        if str(inputs["family"][index]) != "tree"
    }
    if not deterministic_hashes.issubset(reserved_hashes):
        _problem(problems, counts, "reservations", "D0 deterministic graph is not reserved")
    for path in ("data/phase1a/v0.4.0-d1", "data/phase1a/v0.4.0-d2", "data/phase1a/v0.4.0-d3"):
        if Path(path).exists():
            _problem(problems, counts, "authorization", f"unauthorized artifact present: {path}")
    if manifest.get("milestone") != "D0":
        _problem(problems, counts, "authorization", "manifest milestone is not D0")
    if manifest.get("milestone_splits") != ["tiny"]:
        _problem(problems, counts, "authorization", "manifest includes non-tiny splits")
    if manifest.get("isolation", {}).get("ood_generated") is not False:
        _problem(problems, counts, "ood_isolation", "OOD generation flag is not false")
    if manifest.get("isolation", {}).get("ood_opened") is not False:
        _problem(problems, counts, "ood_isolation", "OOD opened flag is not false")

    result: dict[str, Any] = {
        "status": "D0_CHECKS_PASSED" if not problems else "D0_CHECKS_FAILED",
        "dataset_dir": str(dataset_dir),
        "protocol_sha256": file_sha256(protocol_path),
        "manifest_sha256": file_sha256(dataset_dir / "manifest.json"),
        "inputs_sha256": file_sha256(dataset_dir / "inputs.npz"),
        "targets_sha256": file_sha256(dataset_dir / "targets.npz"),
        "content_sha256": manifest["content_sha256"],
        "graphs": n_graphs,
        "nodes": int(np.sum(inputs["num_nodes"])),
        "arcs": int(inputs["edge_index"].shape[1]),
        "families": dict(sorted(family_counts.items())),
        "depth_counts": dict(sorted(Counter(int(v) for v in targets["depth"]).items())),
        "zero_depth_count": zero_count,
        "unreachable_count": unreachable_count,
        "deterministic_graphs": exact_deterministic,
        "isomorphism_pairs_checked": nx_pairs,
        "reservations": {
            "matched_slots": matching["matched_slots"],
            "required_slots": matching["required_slots"],
            "class_count": preflight["reservations"]["class_count"],
            "before_stochastic_sampling": preflight["reservations"]["before_stochastic_sampling"],
        },
        "checks": {
            category: counts.get(category, 0)
            for category in (
                "graph_source",
                "bfs_networkx",
                "max_reach_trajectory",
                "min_plus_distance",
                "first_reach",
                "frontier_visited_timing",
                "terminal_no_change",
                "unreachable",
                "global_uniqueness",
                "reservations",
                "input_target_separation",
                "depth_constraints",
                "allocation",
                "artifact_integrity",
                "authorization",
                "ood_isolation",
            )
        },
        "mismatch_total": sum(counts.values()),
        "problems": problems,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/phase1a/v0.4.0-d0")
    parser.add_argument("--protocol", default="configs/phase1a/proposed_protocol_v0.4.0.json")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = verify(Path(args.dataset), Path(args.protocol))
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0 if result["status"] == "D0_CHECKS_PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
