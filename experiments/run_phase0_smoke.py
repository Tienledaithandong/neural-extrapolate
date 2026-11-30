"""Apply the frozen Phase 0 gates to the CPU-only pilot dataset."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algorithms.bellman_ford import run_bellman_ford
from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from algorithms.states import validate_predecessor_sets
from data.dataset import (
    INPUT_KEYS,
    TARGET_KEYS,
    dataset_content_hash,
    file_sha256,
    load_npz,
    write_pilot_dataset,
)
from data.generators import generate_pilot_instances, load_protocol
from evaluation.reference import (
    networkx_distances,
    permutation_equivariance,
)

EXPECTED_PROTOCOL_SHA256 = "049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def _distance_mismatches(actual: np.ndarray, expected: np.ndarray) -> int:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    equal = (a == b) | (np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b)))
    return int(np.count_nonzero(~equal))


def _gate(passed: bool, **detail: Any) -> dict[str, Any]:
    return {"passed": bool(passed), **detail}


def _array_set_mismatches(
    left: dict[str, np.ndarray], right: dict[str, np.ndarray]
) -> int:
    mismatches = 0
    for key in sorted(set(left) | set(right)):
        if (
            key not in left
            or key not in right
            or not np.array_equal(left[key], right[key])
        ):
            mismatches += 1
    return mismatches


def _convergence_matches(
    prefix: str, index: int, result: Any, targets: dict[str, np.ndarray]
) -> tuple[bool, list[str]]:
    fields = {
        "num_steps": int(targets[f"{prefix}_num_steps"][index]),
        "num_update_steps": int(targets[f"{prefix}_num_update_steps"][index]),
        "depth": int(targets[f"{prefix}_depth"][index]),
        "num_distance_updates": int(
            targets[f"{prefix}_num_distance_updates"][index]
        ),
        "stop_reason": str(targets[f"{prefix}_stop_reason"][index]),
    }
    expected = {
        "num_steps": result.convergence.num_steps,
        "num_update_steps": result.convergence.num_update_steps,
        "depth": result.convergence.depth,
        "num_distance_updates": result.convergence.num_distance_updates,
        "stop_reason": result.convergence.stop_reason,
    }
    mismatches = [
        f"{name}:{expected[name]}!={fields[name]}"
        for name in fields
        if expected[name] != fields[name]
    ]
    return not mismatches, mismatches


def _validate_dataset(
    instances: list[Any],
    inputs: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    counters: dict[str, Any] = {
        "stored_distance_mismatches": 0,
        "networkx_distance_mismatches": 0,
        "stored_reachability_mismatches": 0,
        "networkx_reachability_mismatches": 0,
        "predecessor_violations": 0,
        "convergence_failures": 0,
        "permutation_distance_mismatches": 0,
        "permutation_predecessor_set_mismatches": 0,
        "metadata_mismatches": 0,
        "structure_hash_mismatches": 0,
        "nodes_checked": 0,
        "unreachable_nodes": 0,
        "predecessor_tie_nodes": 0,
        "max_bfs_depth": 0,
        "max_bellman_ford_depth": 0,
        "max_num_steps": 0,
        "error_samples": [],
    }
    node_ptr = inputs["node_ptr"]
    arc_ptr = inputs["arc_ptr"]
    for index, item in enumerate(instances):
        start, end = int(node_ptr[index]), int(node_ptr[index + 1])
        arc_start, arc_end = int(arc_ptr[index]), int(arc_ptr[index + 1])
        if str(inputs["instance_ids"][index]) != item.instance_id:
            counters["metadata_mismatches"] += 1
        graph = SparseGraph(
            num_nodes=int(inputs["num_nodes"][index]),
            edge_index=inputs["edge_index"][:, arc_start:arc_end],
            edge_weight=inputs["edge_weight"][arc_start:arc_end],
            directed=bool(inputs["directed"][index]),
        )
        if graph.structure_hash() != item.structure_hash:
            counters["structure_hash_mismatches"] += 1
        if int(inputs["source"][index]) != item.source:
            counters["metadata_mismatches"] += 1

        for prefix, result, weighted in (
            ("bfs", run_bfs(graph, item.source), False),
            ("bellman_ford", run_bellman_ford(graph, item.source), True),
        ):
            stored_distances = targets[f"{prefix}_distances"][start:end]
            distance_bad = _distance_mismatches(stored_distances, result.distances)
            counters["stored_distance_mismatches"] += distance_bad
            if not np.array_equal(targets[f"{prefix}_reachable"][start:end], result.reachable):
                counters["stored_reachability_mismatches"] += 1
            if not np.array_equal(
                targets[f"{prefix}_predecessors"][start:end], result.predecessors
            ):
                counters["predecessor_violations"] += 1
            errors = validate_predecessor_sets(
                graph.num_nodes,
                item.source,
                result.distances,
                result.predecessors,
                result.valid_predecessors,
            )
            counters["predecessor_violations"] += len(errors)
            if errors and len(counters["error_samples"]) < 10:
                counters["error_samples"].append(f"{item.instance_id}: {errors[0]}")

            reference = networkx_distances(graph, item.source, weighted=weighted)
            counters["networkx_distance_mismatches"] += _distance_mismatches(
                reference, result.distances
            )
            if not np.array_equal(np.isfinite(reference), result.reachable):
                counters["networkx_reachability_mismatches"] += 1

            convergence_ok, convergence_problems = _convergence_matches(
                prefix, index, result, targets
            )
            if not result.converged or not convergence_ok:
                counters["convergence_failures"] += 1
                counters["metadata_mismatches"] += len(convergence_problems)
                if convergence_problems and len(counters["error_samples"]) < 10:
                    counters["error_samples"].append(
                        f"{item.instance_id} {prefix}: {convergence_problems[0]}"
                    )

            for local in range(graph.num_nodes):
                global_node = start + local
                stored = targets[f"{prefix}_valid_values"][
                    int(targets[f"{prefix}_valid_ptr"][global_node]) :
                    int(targets[f"{prefix}_valid_ptr"][global_node + 1])
                ]
                if stored.tolist() != result.valid_predecessors[local].tolist():
                    counters["predecessor_violations"] += 1
                if len(stored) > 1:
                    counters["predecessor_tie_nodes"] += 1
                if np.isinf(result.distances[local]):
                    counters["unreachable_nodes"] += 1

            counters["max_num_steps"] = max(
                counters["max_num_steps"], result.convergence.num_steps
            )
            if prefix == "bfs":
                counters["max_bfs_depth"] = max(
                    counters["max_bfs_depth"], result.convergence.depth
                )
            else:
                counters["max_bellman_ford_depth"] = max(
                    counters["max_bellman_ford_depth"], result.convergence.depth
                )

        report = permutation_equivariance(graph, item.source, seed=item.seed)
        counters["permutation_distance_mismatches"] += report.distance_mismatches
        counters["permutation_predecessor_set_mismatches"] += (
            report.predecessor_set_mismatches
        )
        counters["nodes_checked"] += report.checked_nodes

    counters["dataset_manifest_counts"] = manifest["counts"]
    return counters


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase0_protocol.json")
    parser.add_argument("--output", default="results/phase0/pilot")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output

    protocol_sha256 = file_sha256(config_path)
    if protocol_sha256 != EXPECTED_PROTOCOL_SHA256:
        parser.error(
            f"protocol hash {protocol_sha256} does not match frozen hash "
            f"{EXPECTED_PROTOCOL_SHA256}"
        )
    protocol = load_protocol(config_path)
    if protocol["status"] != "frozen-before-execution":
        parser.error("protocol is not frozen")
    if protocol["authorization"]["training_authorized"]:
        parser.error("Phase 0 run cannot authorize training")
    if output.exists() and any(output.iterdir()):
        parser.error(f"output directory is not empty: {output}")

    source_commit = _git("rev-parse", "HEAD")
    source_dirty = bool(_git("status", "--porcelain"))
    started_at = _utc_now()
    wall_start = time.perf_counter()
    tracemalloc.start()
    instances = generate_pilot_instances(protocol)
    generated_at = _utc_now()
    manifest = write_pilot_dataset(
        instances,
        output,
        protocol=protocol,
        protocol_sha256=protocol_sha256,
        generated_at=generated_at,
    )
    inputs = load_npz(output / "inputs.npz")
    targets = load_npz(output / "targets.npz")
    counters = _validate_dataset(instances, inputs, targets, manifest)

    rebuild_array_mismatches = 0
    with tempfile.TemporaryDirectory() as temporary:
        rebuilt = write_pilot_dataset(
            instances,
            temporary,
            protocol=protocol,
            protocol_sha256=protocol_sha256,
            generated_at=generated_at,
        )
        rebuilt_inputs = load_npz(Path(temporary) / "inputs.npz")
        rebuilt_targets = load_npz(Path(temporary) / "targets.npz")
        rebuild_array_mismatches = _array_set_mismatches(inputs, rebuilt_inputs)
        rebuild_array_mismatches += _array_set_mismatches(targets, rebuilt_targets)
        rebuild_content_hash = rebuilt["content_sha256"]

    wall_seconds = time.perf_counter() - wall_start
    peak_traced_bytes = int(tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()

    input_keys_exact = set(inputs) == INPUT_KEYS
    target_keys_exact = set(targets) == TARGET_KEYS
    key_overlap = sorted(set(inputs) & set(targets))
    forbidden_input_keys = sorted(
        key
        for key in inputs
        if key.startswith(("bfs_", "bellman_ford_"))
        or "distance" in key
        or "reachable" in key
        or "predecessor" in key
    )
    expected_instances = int(protocol["pilot"]["expected_instances"])
    duplicate_count = int(manifest["audits"]["exact_duplicate_instance_count"])
    isomorphism_complete = bool(manifest["audits"]["isomorphism_audit_complete"])
    dataset_count_ok = manifest["counts"]["instances"] == expected_instances

    deterministic = (
        rebuild_array_mismatches == 0
        and rebuild_content_hash == manifest["content_sha256"]
        and dataset_content_hash(inputs, targets) == manifest["content_sha256"]
    )
    exactness_ok = (
        counters["stored_distance_mismatches"] == 0
        and counters["networkx_distance_mismatches"] == 0
        and counters["stored_reachability_mismatches"] == 0
        and counters["networkx_reachability_mismatches"] == 0
        and counters["convergence_failures"] == 0
        and counters["metadata_mismatches"] == 0
        and counters["structure_hash_mismatches"] == 0
    )
    predecessor_ok = counters["predecessor_violations"] == 0
    permutation_ok = (
        counters["permutation_distance_mismatches"] == 0
        and counters["permutation_predecessor_set_mismatches"] == 0
    )
    dataset_ok = (
        dataset_count_ok
        and duplicate_count == 0
        and isomorphism_complete
        and input_keys_exact
        and target_keys_exact
        and not key_overlap
        and not forbidden_input_keys
    )
    resources_ok = (
        wall_seconds <= float(protocol["gates"]["resources"]["max_wall_seconds"])
        and peak_traced_bytes
        <= int(protocol["gates"]["resources"]["max_python_trace_peak_bytes"])
    )
    claim_boundary_ok = (
        not protocol["authorization"]["training_authorized"]
        and "torch" not in sys.modules
    )

    gates = {
        "algorithm_exactness": _gate(
            exactness_ok,
            stored_distance_mismatches=counters["stored_distance_mismatches"],
            networkx_distance_mismatches=counters["networkx_distance_mismatches"],
            stored_reachability_mismatches=counters[
                "stored_reachability_mismatches"
            ],
            networkx_reachability_mismatches=counters[
                "networkx_reachability_mismatches"
            ],
            convergence_failures=counters["convergence_failures"],
            metadata_mismatches=counters["metadata_mismatches"],
            structure_hash_mismatches=counters["structure_hash_mismatches"],
        ),
        "predecessor_integrity": _gate(
            predecessor_ok,
            violations=counters["predecessor_violations"],
        ),
        "permutation_equivariance": _gate(
            permutation_ok,
            distance_mismatches=counters["permutation_distance_mismatches"],
            predecessor_set_mismatches=counters[
                "permutation_predecessor_set_mismatches"
            ],
            checked_nodes=counters["nodes_checked"],
        ),
        "determinism": _gate(
            deterministic,
            rebuild_array_mismatches=rebuild_array_mismatches,
            content_hash_match=rebuild_content_hash == manifest["content_sha256"],
        ),
        "dataset_integrity": _gate(
            dataset_ok,
            instances=manifest["counts"]["instances"],
            expected_instances=expected_instances,
            exact_duplicate_instances=duplicate_count,
            isomorphism_audit_complete=isomorphism_complete,
            input_keys_exact=input_keys_exact,
            target_keys_exact=target_keys_exact,
            key_overlap=key_overlap,
            forbidden_input_keys=forbidden_input_keys,
        ),
        "resources": _gate(
            resources_ok,
            wall_seconds=round(wall_seconds, 6),
            max_wall_seconds=protocol["gates"]["resources"]["max_wall_seconds"],
            peak_traced_bytes=peak_traced_bytes,
            max_python_trace_peak_bytes=protocol["gates"]["resources"][
                "max_python_trace_peak_bytes"
            ],
        ),
        "claim_boundary": _gate(
            claim_boundary_ok,
            training_authorized=protocol["authorization"]["training_authorized"],
            torch_imported="torch" in sys.modules,
        ),
    }
    all_passed = all(gate["passed"] for gate in gates.values())
    decision = "GO" if all_passed else "NO-GO"
    metrics: dict[str, Any] = {
        "status": "pass" if all_passed else "fail",
        "decision": decision,
        "decision_scope": "Phase 0 infrastructure only; GO does not confirm the research hypothesis or authorize training.",
        "protocol": {
            "protocol_id": protocol["protocol_id"],
            "version": protocol["version"],
            "frozen_at": protocol["frozen_at"],
            "sha256": protocol_sha256,
        },
        "run": {
            "started_at": started_at,
            "finished_at": _utc_now(),
            "source_commit": source_commit,
            "source_worktree_dirty": source_dirty,
            "cpu_only": True,
            "training_executed": False,
        },
        "dataset": {
            "dataset_id": manifest["dataset_id"],
            "counts": manifest["counts"],
            "family_counts": manifest["family_counts"],
            "content_sha256": manifest["content_sha256"],
            "input_content_sha256": manifest["input_content_sha256"],
            "target_content_sha256": manifest["target_content_sha256"],
            "manifest_sha256": file_sha256(output / "manifest.json"),
            "files": manifest["files"],
        },
        "gates": gates,
        "all_gates_passed": all_passed,
        "failed_gates": [name for name, gate in gates.items() if not gate["passed"]],
        "measurements": {
            **counters,
            "wall_seconds": round(wall_seconds, 6),
            "peak_traced_bytes": peak_traced_bytes,
            "rebuild_array_mismatches": rebuild_array_mismatches,
            "rebuild_content_sha256": rebuild_content_hash,
            "instance_count": len(instances),
            "algorithm_instance_runs": 2 * len(instances),
        },
        "limitations": [
            "This pilot validates infrastructure and exact references; it contains no neural model and no extrapolation outcome.",
            "The 38-instance pilot is not a representative benchmark and supports no population-level inference.",
            "Structural isomorphism is audited greedily and is not a proof that future split boundaries are leakage-free.",
            "NPZ container bytes can differ across rebuilds because ZIP timestamps are not canonical; determinism is asserted over array content hashes.",
        ],
    }
    metrics_path = output / "metrics.json"
    with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")

    run_manifest = {
        "run_id": "phase0-pilot-smoke-v1",
        "started_at": started_at,
        "finished_at": _utc_now(),
        "decision": decision,
        "source_commit": source_commit,
        "source_worktree_dirty": source_dirty,
        "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "networkx": nx.__version__,
            "gpu_used": False,
            "torch_imported": "torch" in sys.modules,
        },
        "protocol_sha256": protocol_sha256,
        "status": metrics["status"],
        "dataset": metrics["dataset"],
        "metrics_sha256": file_sha256(metrics_path),
        "files": {
            "inputs.npz": metrics["dataset"]["files"]["inputs.npz"],
            "targets.npz": metrics["dataset"]["files"]["targets.npz"],
            "dataset_manifest": metrics["dataset"]["manifest_sha256"],
            "metrics": file_sha256(metrics_path),
        },
    }
    with (output / "run_manifest.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        json.dump(run_manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(
        json.dumps(
            {
                "decision": decision,
                "status": metrics["status"],
                "failed_gates": metrics["failed_gates"],
                "wall_seconds": round(wall_seconds, 6),
                "peak_traced_bytes": peak_traced_bytes,
                "content_sha256": manifest["content_sha256"],
                "output": str(output),
            },
            indent=2,
        )
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
