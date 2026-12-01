"""Independent symbolic acceptance verification for the canonical D2 dataset."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, cast

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from algorithms.bfs import run_bfs
from algorithms.controls import control_oracle_mismatches
from algorithms.graph import SparseGraph
from data import phase1a
from data import phase1a_constructive as constructive
from data.dataset import content_hash, dataset_content_hash, file_sha256

PROTOCOL = ROOT / "configs" / "phase1a" / "proposed_protocol_v0.4.1.json"
AUTH = ROOT / "authorization" / "phase1a_dataset_generation_v0.4.1_d2.json"
D0 = ROOT / "data" / "phase1a" / "v0.4.1-d0"
D1 = ROOT / "data" / "phase1a" / "v0.4.1-d1"
D2 = ROOT / "data" / "phase1a" / "v0.4.1-d2"
OUTDIR = ROOT / "results" / "phase1a" / "v0.4.1_d2"

EXPECTED = {
    "protocol_sha256": "4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09",
    "matching_sha256": "73352540b90aca326188ab24058b10b8001ad48fd7a9be789fa25e6623ca378b",
    "reservation_sha256": "11f9439c4cb21eb897efe15999ef2b9f298a7e0633b2d5eb27af940c40b9dfe3",
    "slot_spec_sha256": "93f3ef2b788bd60231acd6025cf0def8dfc6f76b9872a0bef3e88cbcf716f537",
    "d0_content_sha256": "b40fcab1ce27c1f0124b17896ef12c1234eb8418f0f7f88b76f107f268c08c2d",
    "d1_content_sha256": "eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c",
    "d2_content_sha256": "b75f4f07f163cd3e8304fb294702c6ef2529eb0519cf7d026431b91eb58a5e1f",
    "d2_inputs_sha256": "e3c54055f292b003dcb5bc624849823064ed3fb37f7292fcb9531cb76672dbb6",
    "d2_targets_sha256": "01a6190992e294ea32e46328970fdbf7ec2d6f5ca8956be1ad7e12cd02aba903",
}
EXPECTED_FAMILIES = {
    "path": 8,
    "cycle": 6,
    "tree": 24,
    "grid": 8,
    "disconnected": 22,
    "isolated": 8,
    "tie": 22,
    "directed_dag": 22,
}


def _load(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {key: np.array(loaded[key], copy=True) for key in loaded.files}


def _canonical_sha(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reconstruct(inputs: dict[str, np.ndarray], manifest: dict[str, Any], index: int) -> SparseGraph:
    start = int(inputs["arc_ptr"][index])
    stop = int(inputs["arc_ptr"][index + 1])
    return SparseGraph(
        int(inputs["num_nodes"][index]),
        inputs["edge_index"][:, start:stop].copy(),
        inputs["edge_weight"][start:stop].copy(),
        directed=bool(manifest["instances"][index]["directed"]),
    )


def _problem(problems: list[str], counts: dict[str, int], category: str, detail: str) -> None:
    counts[category] = counts.get(category, 0) + 1
    problems.append(f"{category}: {detail}")


def _load_dataset(label: str, directory: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    inputs = _arrays(directory / "inputs.npz")
    targets = _arrays(directory / "targets.npz")
    manifest = _load(directory / "manifest.json")
    if dataset_content_hash(inputs, targets) != manifest["content_sha256"]:
        raise SystemExit(f"{label} content hash mismatch")
    if content_hash(inputs) != manifest["input_content_sha256"]:
        raise SystemExit(f"{label} input content hash mismatch")
    if content_hash(targets) != manifest["target_content_sha256"]:
        raise SystemExit(f"{label} target content hash mismatch")
    for name in ("inputs.npz", "targets.npz"):
        if file_sha256(directory / name) != manifest["files"].get(name):
            raise SystemExit(f"{label} {name} file hash mismatch")
    if manifest["protocol_sha256"] != EXPECTED["protocol_sha256"]:
        raise SystemExit(f"{label} protocol hash mismatch")
    return inputs, targets, manifest


def _check_targets(
    index: int,
    graph: SparseGraph,
    source: int,
    inputs: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    problems: list[str],
    counts: dict[str, int],
) -> tuple[int, int]:
    n = graph.num_nodes
    nx_graph = graph.to_networkx()
    nx_lengths = nx.single_source_shortest_path_length(nx_graph, source)
    expected_distance = np.full(n, np.inf, dtype=np.float64)
    for node, value in nx_lengths.items():
        expected_distance[int(node)] = float(value)
    finite = np.isfinite(expected_distance)
    expected_first = np.where(finite, expected_distance, -1).astype(np.int64)
    expected_depth = int(np.max(np.where(finite, expected_distance, 0.0)))
    expected_convergence = expected_depth + 1
    expected_reachable = finite
    steps = np.arange(n + 1, dtype=np.int64)
    expected_visited = (expected_distance[None, :] <= steps[:, None]) & finite[None, :]
    expected_frontier = expected_distance[None, :] == steps[:, None]
    expected_frontier[0, :] = False
    expected_frontier[0, source] = True

    bfs = run_bfs(graph, source)
    if not np.array_equal(bfs.distances, expected_distance):
        _problem(problems, counts, "bfs_networkx", f"graph {index} BFS/NetworkX distance mismatch")
    if not np.array_equal(bfs.reachable, expected_reachable):
        _problem(problems, counts, "bfs_networkx", f"graph {index} BFS/NetworkX reachability mismatch")
    if bfs.convergence.num_steps != expected_convergence:
        _problem(problems, counts, "terminal_no_change", f"graph {index} convergence mismatch")
    if bfs.convergence.depth != expected_depth:
        _problem(problems, counts, "depth_constraints", f"graph {index} depth mismatch")
    control_problems = control_oracle_mismatches(graph, source)
    if control_problems:
        _problem(problems, counts, "max_reach_trajectory", f"graph {index}: {control_problems[0]}")
    if not np.array_equal(targets["distance"][index, :n], expected_distance):
        _problem(problems, counts, "min_plus_distance", f"graph {index} distance target mismatch")
    if not np.array_equal(targets["first_reach"][index, :n], expected_first):
        _problem(problems, counts, "first_reach", f"graph {index} first_reach target mismatch")
    if not np.array_equal(targets["reachable"][index, :n], expected_reachable):
        _problem(problems, counts, "unreachable", f"graph {index} reachable target mismatch")
    if not np.array_equal(targets["visited"][index, : n + 1, :n], expected_visited):
        _problem(problems, counts, "frontier_visited_timing", f"graph {index} visited target mismatch")
    if not np.array_equal(targets["frontier"][index, : n + 1, :n], expected_frontier):
        _problem(problems, counts, "frontier_visited_timing", f"graph {index} frontier target mismatch")
    if int(targets["depth"][index]) != expected_depth:
        _problem(problems, counts, "depth_constraints", f"graph {index} stored depth mismatch")
    if int(targets["convergence_step"][index]) != expected_convergence:
        _problem(problems, counts, "terminal_no_change", f"graph {index} stored convergence mismatch")
    if np.any(targets["visited"][index, n + 1 :, :]):
        _problem(problems, counts, "input_target_separation", f"graph {index} visited padding")
    if np.any(targets["visited"][index, : n + 1, n:]) or np.any(targets["frontier"][index, : n + 1, n:]):
        _problem(problems, counts, "input_target_separation", f"graph {index} padded node activity")
    if np.any(targets["first_reach"][index, n:] != -1) or np.any(targets["reachable"][index, n:]):
        _problem(problems, counts, "input_target_separation", f"graph {index} padded target activity")
    if not np.array_equal(inputs["node_mask"][index, :n], np.ones(n, dtype=bool)):
        _problem(problems, counts, "input_target_separation", f"graph {index} node mask")
    if np.any(inputs["node_mask"][index, n:]) or np.any(inputs["time_mask"][index, n + 1 :]):
        _problem(problems, counts, "input_target_separation", f"graph {index} mask padding")
    if not np.array_equal(inputs["time_mask"][index, : n + 1], np.ones(n + 1, dtype=bool)):
        _problem(problems, counts, "input_target_separation", f"graph {index} time mask")
    if int(inputs["target_depth"][index]) != expected_depth:
        _problem(problems, counts, "depth_constraints", f"graph {index} target depth mismatch")
    return expected_depth, expected_convergence


def main() -> int:
    problems: list[str] = []
    counts: dict[str, int] = {}
    protocol = _load(PROTOCOL)
    auth = _load(AUTH)
    if file_sha256(PROTOCOL) != EXPECTED["protocol_sha256"]:
        raise SystemExit("protocol hash mismatch")
    if not D2.exists():
        raise SystemExit("D2 dataset is absent")

    d0_inputs, d0_targets, d0_manifest = _load_dataset("D0", D0)
    d1_inputs, d1_targets, d1_manifest = _load_dataset("D1", D1)
    d2_inputs, d2_targets, d2_manifest = _load_dataset("D2", D2)
    if dataset_content_hash(d0_inputs, d0_targets) != EXPECTED["d0_content_sha256"]:
        _problem(problems, counts, "artifact_integrity", "D0 content constant mismatch")
    if dataset_content_hash(d1_inputs, d1_targets) != EXPECTED["d1_content_sha256"]:
        _problem(problems, counts, "artifact_integrity", "D1 content constant mismatch")
    if dataset_content_hash(d2_inputs, d2_targets) != EXPECTED["d2_content_sha256"]:
        _problem(problems, counts, "artifact_integrity", "D2 content constant mismatch")
    if file_sha256(D2 / "inputs.npz") != EXPECTED["d2_inputs_sha256"]:
        _problem(problems, counts, "artifact_integrity", "D2 inputs file hash mismatch")
    if file_sha256(D2 / "targets.npz") != EXPECTED["d2_targets_sha256"]:
        _problem(problems, counts, "artifact_integrity", "D2 targets file hash mismatch")
    if set(d2_inputs) != set(d2_manifest["input_keys"]) or set(d2_targets) != set(d2_manifest["target_keys"]):
        _problem(problems, counts, "input_target_separation", "D2 key inventory mismatch")
    if set(d2_inputs) & set(d2_targets):
        _problem(problems, counts, "input_target_separation", "D2 input/target overlap")
    for forbidden in ("visited", "frontier", "first_reach", "distance", "reachable", "depth", "convergence_step"):
        if forbidden in d2_inputs:
            _problem(problems, counts, "input_target_separation", f"target field {forbidden} in inputs")

    # Authorization is re-read from bytes; no prior result is trusted as authorization.
    try:
        phase1a.validate_authorization(
            protocol, EXPECTED["protocol_sha256"], auth, fixture=False, expected_graphs=120
        )
    except Exception as exc:  # noqa: BLE001
        _problem(problems, counts, "authorization", str(exc))
    if auth.get("milestone") != "D2" or int(auth.get("dataset_total_graphs", -1)) != 120:
        _problem(problems, counts, "authorization", "milestone or graph count mismatch")
    if auth.get("prior_inputs") != [
        "data/phase1a/v0.4.1-d0/inputs.npz",
        "data/phase1a/v0.4.1-d1/inputs.npz",
    ]:
        _problem(problems, counts, "authorization", "prior input list mismatch")
    if auth.get("ood_generation") is not False or auth.get("ood_evaluation") is not False:
        _problem(problems, counts, "ood_isolation", "authorization permits OOD")

    if int(d2_manifest["counts"]["graphs"]) != 120 or len(d2_inputs["num_nodes"]) != 120:
        _problem(problems, counts, "allocation", "D2 graph count is not 120")
    if {str(value) for value in d2_inputs["split"]} != {"development_diagnostic"}:
        _problem(problems, counts, "allocation", "D2 contains another split")
    if {str(value) for value in d2_inputs["role"]} != {"optimization"}:
        _problem(problems, counts, "allocation", "D2 contains another role")
    family_counts = dict(sorted(Counter(str(value) for value in d2_inputs["family"]).items()))
    if family_counts != EXPECTED_FAMILIES:
        _problem(problems, counts, "allocation", f"family counts {family_counts}")
    if int(d2_manifest["counts"]["nodes"]) != int(np.sum(d2_inputs["num_nodes"])):
        _problem(problems, counts, "allocation", "node count mismatch")
    if int(d2_manifest["counts"]["arcs"]) != int(d2_inputs["edge_index"].shape[1]):
        _problem(problems, counts, "allocation", "arc count mismatch")

    all_graphs: list[tuple[str, SparseGraph, int, dict[str, Any]]] = []
    all_ids: list[str] = []
    all_structure_hashes: list[str] = []
    all_instance_hashes: list[str] = []
    d2_depths: list[int] = []
    d2_sizes: list[int] = []
    d2_records: list[dict[str, Any]] = []
    instances: list[dict[str, Any]] = []
    for label, inputs, targets, manifest in (
        ("D0", d0_inputs, d0_targets, d0_manifest),
        ("D1", d1_inputs, d1_targets, d1_manifest),
        ("D2", d2_inputs, d2_targets, d2_manifest),
    ):
        for index in range(len(inputs["num_nodes"])):
            try:
                graph = _reconstruct(inputs, manifest, index)
            except Exception as exc:  # noqa: BLE001
                _problem(problems, counts, "graph_source", f"{label} graph {index} reconstruction: {exc}")
                continue
            record = cast(dict[str, Any], manifest["instances"][index])
            graph_id = str(inputs["graph_id"][index])
            if graph_id != record["graph_id"]:
                _problem(problems, counts, "graph_source", f"{label} graph {index} id mismatch")
            if str(inputs["family"][index]) != record["family"]:
                _problem(problems, counts, "allocation", f"{label} graph {index} family mismatch")
            if str(inputs["split"][index]) != record["split"]:
                _problem(problems, counts, "allocation", f"{label} graph {index} split mismatch")
            if str(inputs["role"][index]) != record["role"]:
                _problem(problems, counts, "allocation", f"{label} graph {index} role mismatch")
            n = graph.num_nodes
            source = int(inputs["source"][index])
            if n != int(record["num_nodes"]) or graph.num_arcs != int(record["num_arcs"]):
                _problem(problems, counts, "graph_source", f"{label} graph {index} shape mismatch")
            if not 0 <= source < n:
                _problem(problems, counts, "graph_source", f"{label} graph {index} source out of range")
            if np.any(graph.edge_index < 0) or np.any(graph.edge_index >= n):
                _problem(problems, counts, "graph_source", f"{label} graph {index} endpoint out of range")
            if np.any(graph.edge_weight <= 0):
                _problem(problems, counts, "graph_source", f"{label} graph {index} nonpositive weight")
            expected_depth, _ = _check_targets(index, graph, source, inputs, targets, problems, counts)
            if graph.structure_hash() != record["structure_sha256"]:
                _problem(problems, counts, "graph_source", f"{label} graph {index} structure hash")
            if graph.instance_hash(source) != record["instance_sha256"]:
                _problem(problems, counts, "graph_source", f"{label} graph {index} instance hash")
            if label == "D2":
                d2_depths.append(expected_depth)
                d2_sizes.append(n)
                if not (8 <= n <= 32):
                    _problem(problems, counts, "depth_constraints", f"D2 graph {index} n={n}")
                if not (9 <= expected_depth <= 16):
                    _problem(problems, counts, "depth_constraints", f"D2 graph {index} depth={expected_depth}")
                if int(inputs["target_depth"][index]) != expected_depth:
                    _problem(problems, counts, "depth_constraints", f"D2 graph {index} target depth")
                d2_records.append(record)
            all_graphs.append((graph_id, graph, source, record))
            all_ids.append(graph_id)
            all_structure_hashes.append(graph.structure_hash())
            all_instance_hashes.append(graph.instance_hash(source))
            instances.append(record)

    if len(all_graphs) != 492:
        _problem(problems, counts, "global_uniqueness", f"reconstructed {len(all_graphs)} of 492 graphs")
    if len(set(all_ids)) != len(all_ids):
        _problem(problems, counts, "global_uniqueness", "duplicate graph ids")
    if len(set(all_structure_hashes)) != len(all_structure_hashes):
        _problem(problems, counts, "global_uniqueness", "duplicate structure hashes")
    if len(set(all_instance_hashes)) != len(all_instance_hashes):
        _problem(problems, counts, "global_uniqueness", "duplicate source-agnostic instance hashes")

    # Exact global isomorphism audit, with a WL prefilter that is invariant under isomorphism.
    buckets: dict[tuple[bool, int, str], list[tuple[str, nx.Graph]]] = {}
    for graph_id, graph, _, _ in all_graphs:
        nx_graph = graph.to_networkx()
        key = (graph.directed, graph.num_nodes, nx.weisfeiler_lehman_graph_hash(nx_graph))
        buckets.setdefault(key, []).append((graph_id, nx_graph))
    iso_groups: list[list[str]] = []
    for bucket in buckets.values():
        representatives: list[tuple[str, nx.Graph]] = []
        groups: list[list[str]] = []
        for graph_id, nx_graph in bucket:
            for rep_index, (_, representative) in enumerate(representatives):
                if nx.is_isomorphic(nx_graph, representative):
                    groups[rep_index].append(graph_id)
                    break
            else:
                representatives.append((graph_id, nx_graph))
                groups.append([graph_id])
        iso_groups.extend(sorted(group) for group in groups if len(group) > 1)
    if iso_groups:
        _problem(problems, counts, "global_uniqueness", f"isomorphic groups: {iso_groups[:3]}")

    matching = constructive.match_dataset_slots(protocol)
    constructive.require_complete_matching(matching)
    matching_sha = _canonical_sha(matching.evidence())
    if matching_sha != EXPECTED["matching_sha256"]:
        _problem(problems, counts, "reservations", "matching hash mismatch")
    assigned = sorted({witness.class_id for witness in matching.assignments.values()})
    reservation_sha = _canonical_sha({
        "class_count": len(assigned),
        "classes": assigned,
        "before_stochastic_sampling": True,
    })
    if reservation_sha != EXPECTED["reservation_sha256"]:
        _problem(problems, counts, "reservations", "reservation hash mismatch")
    if len(assigned) != 270 or matching.matched != 270 or matching.required != 270:
        _problem(problems, counts, "reservations", "matching cardinality mismatch")
    if constructive.slot_spec_sha256(protocol) != EXPECTED["slot_spec_sha256"]:
        _problem(problems, counts, "reservations", "slot spec hash mismatch")

    d2_by_id = {str(d2_inputs["graph_id"][i]): i for i in range(len(d2_inputs["graph_id"]))}
    d2_deterministic = [slot for slot in matching.slots if slot.split == "development_diagnostic" and slot.deterministic]
    d2_stochastic = [slot for slot in matching.slots if slot.split == "development_diagnostic" and not slot.deterministic]
    if len(d2_deterministic) != 96 or len(d2_stochastic) != 24:
        _problem(problems, counts, "reservations", "D2 deterministic/stochastic slot counts")
    for slot in d2_deterministic:
        witness = matching.assignments[slot.slot_id]
        if slot.slot_id not in d2_by_id:
            _problem(problems, counts, "reservations", f"missing deterministic slot {slot.slot_id}")
            continue
        index = d2_by_id[slot.slot_id]
        graph = _reconstruct(d2_inputs, d2_manifest, index)
        if graph.structure_hash() != witness.structure_hash:
            _problem(problems, counts, "reservations", f"witness structure mismatch {slot.slot_id}")
        if int(d2_inputs["source"][index]) != witness.source:
            _problem(problems, counts, "reservations", f"witness source mismatch {slot.slot_id}")
        if int(d2_inputs["target_depth"][index]) != witness.actual_depth:
            _problem(problems, counts, "reservations", f"witness depth mismatch {slot.slot_id}")
        if str(d2_inputs["family"][index]) != slot.family:
            _problem(problems, counts, "reservations", f"slot family mismatch {slot.slot_id}")
        if bool(d2_manifest["instances"][index]["directed"]) != slot.directed:
            _problem(problems, counts, "reservations", f"slot directedness mismatch {slot.slot_id}")

    reserved_classes = [matching.classes[witness.class_id] for witness in matching.assignments.values()]
    reserved_by_key: dict[tuple[bool, int, str], list[nx.Graph]] = {}
    for item in reserved_classes:
        nx_graph = item.graph.to_networkx()
        key = (item.graph.directed, item.graph.num_nodes, nx.weisfeiler_lehman_graph_hash(nx_graph))
        reserved_by_key.setdefault(key, []).append(nx_graph)
    for slot in d2_stochastic:
        if slot.slot_id not in d2_by_id:
            _problem(problems, counts, "reservations", f"missing stochastic slot {slot.slot_id}")
            continue
        index = d2_by_id[slot.slot_id]
        graph = _reconstruct(d2_inputs, d2_manifest, index)
        nx_graph = graph.to_networkx()
        key = (graph.directed, graph.num_nodes, nx.weisfeiler_lehman_graph_hash(nx_graph))
        for reserved in reserved_by_key.get(key, []):
            if nx.is_isomorphic(nx_graph, reserved):
                _problem(problems, counts, "reservations", f"stochastic graph collides with reservation {slot.slot_id}")
                break

    if not (8 <= min(d2_sizes) <= max(d2_sizes) <= 32):
        _problem(problems, counts, "depth_constraints", "D2 size bounds")
    if not (9 <= min(d2_depths) <= max(d2_depths) <= 16):
        _problem(problems, counts, "depth_constraints", "D2 depth bounds")
    if len([item for item in d2_records if str(item["split"]) == "development_diagnostic"]) != 120:
        _problem(problems, counts, "allocation", "manifest D2 instance count")
    grid_depths = sorted(
        int(d2_inputs["target_depth"][d2_by_id[slot.slot_id]])
        for slot in d2_deterministic
        if slot.family == "grid"
    )
    if grid_depths != list(range(9, 17)):
        _problem(problems, counts, "depth_constraints", f"grid exact depths {grid_depths}")

    ood_flag = bool(protocol["isolation"].get("ood_generated", True)) or bool(protocol["isolation"].get("ood_opened", True))
    if ood_flag or "ood" in d2_manifest.get("isolation", {}):
        _problem(problems, counts, "ood_isolation", "OOD isolation declaration is not closed")
    if "20261133" in (AUTH.read_text(encoding="utf-8") + (D2 / "manifest.json").read_text(encoding="utf-8")):
        _problem(problems, counts, "ood_isolation", "reserved OOD seed appears in D2 artifacts")

    status = "D2_CHECKS_PASSED" if not problems else "D2_CHECKS_FAILED"
    result = {
        "status": status,
        "dataset_dir": "data/phase1a/v0.4.1-d2",
        "graphs": len(d2_inputs["num_nodes"]),
        "nodes": int(np.sum(d2_inputs["num_nodes"])),
        "arcs": int(d2_inputs["edge_index"].shape[1]),
        "families": family_counts,
        "depth_counts": {str(k): v for k, v in sorted(Counter(int(x) for x in d2_inputs["target_depth"]).items())},
        "size_min": int(min(d2_sizes)),
        "size_max": int(max(d2_sizes)),
        "unreachable_count": int(sum(1 for graph_id, graph, source, _ in all_graphs if graph_id in d2_by_id and not run_bfs(graph, source).reachable.all())),
        "zero_depth_count": int(sum(1 for value in d2_inputs["target_depth"] if int(value) == 0)),
        "deterministic_graphs": len(d2_deterministic),
        "stochastic_graphs": len(d2_stochastic),
        "matching": {
            "sha256": matching_sha,
            "reservation_sha256": reservation_sha,
            "slot_spec_sha256": constructive.slot_spec_sha256(protocol),
            "matched_slots": matching.matched,
            "required_slots": matching.required,
            "reserved_classes": len(assigned),
            "d2_deterministic_reservations": len(d2_deterministic),
        },
        "global_uniqueness": {
            "graphs": len(all_graphs),
            "unique_graph_ids": len(set(all_ids)),
            "unique_structure_hashes": len(set(all_structure_hashes)),
            "unique_instance_hashes": len(set(all_instance_hashes)),
            "isomorphic_groups": iso_groups,
        },
        "content_sha256": dataset_content_hash(d2_inputs, d2_targets),
        "inputs_sha256": file_sha256(D2 / "inputs.npz"),
        "targets_sha256": file_sha256(D2 / "targets.npz"),
        "manifest_sha256": file_sha256(D2 / "manifest.json"),
        "checks": {
            category: counts.get(category, 0)
            for category in (
                "authorization",
                "allocation",
                "artifact_integrity",
                "graph_source",
                "bfs_networkx",
                "max_reach_trajectory",
                "min_plus_distance",
                "first_reach",
                "frontier_visited_timing",
                "terminal_no_change",
                "unreachable",
                "depth_constraints",
                "input_target_separation",
                "global_uniqueness",
                "reservations",
                "ood_isolation",
            )
        },
        "mismatch_total": sum(counts.values()),
        "problems": problems,
    }
    (OUTDIR / "symbolic.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if status == "D2_CHECKS_PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())