from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from algorithms.bellman_ford import run_bellman_ford
from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from data.dataset import (
    INPUT_KEYS,
    TARGET_KEYS,
    audit_instances,
    dataset_content_hash,
    load_npz,
    write_pilot_dataset,
)
from data.generators import PilotInstance, generate_pilot_instances, load_protocol

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs" / "phase0_protocol.json"


def _three_instances() -> tuple[dict[str, Any], list[PilotInstance]]:
    protocol = load_protocol(PROTOCOL_PATH)
    all_instances = generate_pilot_instances(protocol)
    return protocol, [
        next(item for item in all_instances if item.family == "path"),
        next(item for item in all_instances if item.family == "tie"),
        next(item for item in all_instances if item.family == "directed_dag"),
    ]


def test_dataset_writes_separate_inputs_and_targets_and_reloads_exactly() -> None:
    protocol, instances = _three_instances()
    with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
        manifest = write_pilot_dataset(
            instances,
            first_dir,
            protocol=protocol,
            protocol_sha256="a" * 64,
            generated_at="2026-11-30T00:00:00Z",
        )
        inputs = load_npz(Path(first_dir) / "inputs.npz")
        targets = load_npz(Path(first_dir) / "targets.npz")
        assert set(inputs) == INPUT_KEYS
        assert set(targets) == TARGET_KEYS
        assert not (set(inputs) & set(targets))
        assert not any("distance" in key or "reachable" in key for key in inputs)
        assert "instance_ids" in inputs

        node_ptr = inputs["node_ptr"]
        arc_ptr = inputs["arc_ptr"]
        assert node_ptr.shape == (len(instances) + 1,)
        assert arc_ptr.shape == (len(instances) + 1,)
        offset = 0
        for index, instance in enumerate(instances):
            start, end = int(node_ptr[index]), int(node_ptr[index + 1])
            arc_start, arc_end = int(arc_ptr[index]), int(arc_ptr[index + 1])
            assert end - start == instance.graph.num_nodes
            assert arc_end - arc_start == instance.graph.num_arcs
            graph = SparseGraph(
                num_nodes=int(inputs["num_nodes"][index]),
                edge_index=inputs["edge_index"][:, arc_start:arc_end],
                edge_weight=inputs["edge_weight"][arc_start:arc_end],
                directed=bool(inputs["directed"][index]),
            )
            assert graph.structure_hash() == instance.structure_hash

            bfs = run_bfs(graph, int(inputs["source"][index]))
            bellman = run_bellman_ford(graph, int(inputs["source"][index]))
            assert np.array_equal(targets["bfs_distances"][start:end], bfs.distances)
            assert np.array_equal(
                targets["bellman_ford_distances"][start:end], bellman.distances
            )
            for local in range(graph.num_nodes):
                global_node = start + local
                v0 = int(targets["bfs_valid_ptr"][global_node])
                v1 = int(targets["bfs_valid_ptr"][global_node + 1])
                assert targets["bfs_valid_values"][v0:v1].tolist() == (
                    bfs.valid_predecessors[local].tolist()
                )
                b0 = int(targets["bellman_ford_valid_ptr"][global_node])
                b1 = int(targets["bellman_ford_valid_ptr"][global_node + 1])
                assert targets["bellman_ford_valid_values"][b0:b1].tolist() == (
                    bellman.valid_predecessors[local].tolist()
                )
            offset += graph.num_nodes

        assert manifest["counts"]["instances"] == 3
        assert manifest["counts"]["nodes"] == offset
        assert manifest["protocol_sha256"] == "a" * 64
        assert manifest["audits"]["isomorphism_audit_complete"] is True
        assert manifest["audits"]["exact_duplicate_instance_count"] == 0
        assert manifest["splits"]["reserved_future_splits"]["ood_test"]["generated"] is False
        assert manifest["content_sha256"] == dataset_content_hash(inputs, targets)
        assert len(manifest["files"]["inputs.npz"]) == 64
        assert len(manifest["files"]["targets.npz"]) == 64
        assert json.loads((Path(first_dir) / "manifest.json").read_text(encoding="utf-8"))

        write_pilot_dataset(
            instances,
            second_dir,
            protocol=protocol,
            protocol_sha256="a" * 64,
            generated_at="2026-11-30T00:00:00Z",
        )
        second_inputs = load_npz(Path(second_dir) / "inputs.npz")
        second_targets = load_npz(Path(second_dir) / "targets.npz")
        assert dataset_content_hash(inputs, targets) == dataset_content_hash(
            second_inputs, second_targets
        )


def test_writer_refuses_to_overwrite_an_existing_artifact() -> None:
    protocol, instances = _three_instances()
    with tempfile.TemporaryDirectory() as directory:
        write_pilot_dataset(
            instances,
            directory,
            protocol=protocol,
            protocol_sha256="b" * 64,
            generated_at="2026-11-30T00:00:00Z",
        )
        try:
            write_pilot_dataset(
                instances,
                directory,
                protocol=protocol,
                protocol_sha256="b" * 64,
                generated_at="2026-11-30T00:00:00Z",
            )
        except FileExistsError:
            pass
        else:
            raise AssertionError("writer overwrote an existing artifact")


def test_audit_detects_duplicate_and_isomorphic_structures() -> None:
    _, instances = _three_instances()
    base = next(item for item in instances if item.family == "tie")
    duplicate = replace(base, instance_id="duplicate-copy")
    relabelled_graph = base.graph.permuted(np.arange(base.graph.num_nodes)[::-1])
    relabelled = replace(
        base,
        instance_id="relabelled-copy",
        graph=relabelled_graph,
        source=int(base.graph.num_nodes - 1 - base.source),
    )
    audit = audit_instances([base, duplicate, relabelled])
    assert audit["exact_duplicate_instance_count"] == 1
    assert any(len(group) == 2 for group in audit["exact_duplicate_groups"])
    assert any(len(group) >= 2 for group in audit["isomorphic_groups"])
    assert audit["isomorphism_audit_complete"] is True
