"""Synthetic and contract tests for the standalone S001 development stress test."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch

from analysis.s001_verify import _deque_distances, _nx_distances, _tree_edges
from data.phase1a import protocol_sha256
from data.s001_stress import TREE_DEPTHS, TREE_SIZES, build_bundle
from evaluation.phase1a_s001 import (
    BUDGET,
    MODES,
    RESOURCE_LIMITS,
    SEEDS,
    _graph_archive,
    _reserve,
    _validate_authorization,
    _write_npz,
)
from evaluation.s001_assembly import assemble_s001_campaign
from models.bfs_mpnn_gru import BFSMPNNGru
from training.phase1a import Phase1ADataset, make_graph_batch

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/phase1a/s001-stress-v0.1.0"
PROTOCOL = ROOT / "configs/phase1a/s001_stress_v0.1.0.json"


def test_s001_bundle_has_frozen_counts_and_analytical_tree_properties() -> None:
    _inputs, _targets, manifest = build_bundle()
    assert manifest["counts"]["graphs"] == 48
    assert manifest["counts"]["graph_constructions"] == 22
    assert max(row["actual_depth"] for row in manifest["instances"]) == 255
    assert {row["family"] for row in manifest["instances"]} == {"path", "tree"}
    path_groups = [
        structure for structure in manifest["structures"] if structure["family"] == "path"
    ]
    assert len(path_groups) == 4
    assert all(len(structure["instances"]) == 3 for structure in path_groups)
    assert all(
        len({row["structure_sha256"] for row in structure["instances"]}) == 1
        for structure in path_groups
    )
    tree_cells = [
        structure for structure in manifest["structures"] if structure["family"] == "tree"
    ]
    assert len(tree_cells) == 18
    assert all(len(structure["instances"]) == 2 for structure in tree_cells)
    for n in TREE_SIZES:
        for d in TREE_DEPTHS:
            if d > n - 2:
                continue
            edges = _tree_edges(n, d)
            graph = nx.Graph()
            graph.add_nodes_from(range(n))
            graph.add_edges_from(edges)
            assert graph.number_of_nodes() == n
            assert graph.number_of_edges() == n - 1
            assert nx.is_connected(graph)
            assert max(dict(graph.degree()).values()) <= 3
            assert nx.single_source_shortest_path_length(graph, 0)[d] == d
            assert all(
                nx.single_source_shortest_path_length(graph, 0)[node] <= d
                for node in range(d + 1, n)
            )


def test_s001_networkx_and_deque_references_agree() -> None:
    edges = [(0, 1), (1, 2), (2, 3), (1, 3), (4, 5)]
    nx_distance = _nx_distances(6, edges, 0)
    deque_distance = _deque_distances(6, edges, 0)
    assert np.array_equal(nx_distance, deque_distance)
    assert nx_distance.tolist() == [0, 1, 2, 2, -1, -1]


def _authorization(tmp_path: Path) -> tuple[dict[str, object], dict[int, Path], Path]:
    output = tmp_path / "output"
    graph_ids = [f"g{index:03d}" for index in range(48)]
    authorization: dict[str, object] = {
        "human_approved": True,
        "execution_approval_recorded": True,
        "dataset_access": True,
        "evaluation": True,
        "training": False,
        "gpu_authorized": False,
        "ood_evaluation": False,
        "ood_generation": False,
        "approved_stages": ["development_stress_evaluation"],
        "approved_splits": ["development_stress_s001"],
        "approved_modes": ["oracle_conditioned", "autonomous"],
        "approved_seeds": [42, 43, 44],
        "required_checkpoint_step": 2500,
        "protocol_sha256": "a" * 64,
        "dataset_content_sha256": "b" * 64,
        "dataset_inputs_sha256": "c" * 64,
        "dataset_targets_sha256": "d" * 64,
        "dataset_manifest_sha256": "e" * 64,
        "rooted_order_sha256": "f" * 64,
        "checkpoint_parent_content_sha256": "1" * 64,
        "recovery_protocol_sha256": "2" * 64,
        "checkpoint_sha256_by_seed": {"42": "3" * 64, "43": "4" * 64, "44": "5" * 64},
        "source_commit": "6" * 40,
        "device": "cpu",
        "precision": "FP32",
        "cpu_math_threads": 8,
        "budget": dict(BUDGET),
        "resource_limits": dict(RESOURCE_LIMITS),
        "output_dir": str(output.resolve()),
        "graph_ids": graph_ids,
    }
    checkpoints = {42: tmp_path / "42.pt", 43: tmp_path / "43.pt", 44: tmp_path / "44.pt"}
    return authorization, checkpoints, output


def test_s001_authorization_is_exact_and_fail_closed(tmp_path: Path) -> None:
    torch.set_num_threads(8)
    torch.set_default_dtype(torch.float32)
    authorization, checkpoints, output = _authorization(tmp_path)
    protocol = {
        "seeds": {"model": [42, 43, 44]},
        "evaluation": {"failure_split": "development_stress_s001", "float_tolerance": 1e-5},
    }
    _validate_authorization(protocol, "a" * 64, authorization, checkpoints, output.resolve(), "cpu")
    with pytest.raises(PermissionError):
        _validate_authorization(protocol, "a" * 64, None, checkpoints, output.resolve(), "cpu")
    wrong = dict(authorization)
    wrong["gpu_authorized"] = True
    with pytest.raises(PermissionError):
        _validate_authorization(protocol, "a" * 64, wrong, checkpoints, output.resolve(), "cpu")
    wrong = dict(authorization)
    wrong["budget"] = {**BUDGET, "primary_pairs": 143}
    with pytest.raises(PermissionError):
        _validate_authorization(protocol, "a" * 64, wrong, checkpoints, output.resolve(), "cpu")
    with pytest.raises(PermissionError):
        _validate_authorization(protocol, "a" * 64, authorization, checkpoints, output.resolve(), "cuda")
    output.mkdir()
    with pytest.raises(PermissionError):
        _validate_authorization(protocol, "a" * 64, authorization, checkpoints, output.resolve(), "cpu")


def test_s001_resource_reservation_charges_started_batches(tmp_path: Path) -> None:
    spent: Counter[str] = Counter()
    counts = {"primary_pairs": 48, "primary_oracle_rollouts": 48, "model_forward_calls": 1}
    _reserve(tmp_path, spent, counts)
    _reserve(
        tmp_path,
        spent,
        {"primary_autonomous_rollouts": 48, "model_forward_calls": 1},
    )
    assert spent["primary_pairs"] == 48
    assert spent["model_forward_calls"] == 2
    with pytest.raises(PermissionError):
        _reserve(tmp_path, spent, {"model_forward_calls": 5})
    assert (tmp_path / "execution.jsonl").read_text(encoding="utf-8").count("reserved") == 2


def test_s001_larger_horizon_rollouts_are_finite(tmp_path: Path) -> None:
    torch.set_num_threads(8)
    protocol_hash = protocol_sha256(PROTOCOL)
    dataset = Phase1ADataset.load(DATASET, protocol_sha256=protocol_hash)
    indices = np.asarray([0, 3, 6, 9], dtype=np.int64)
    batch = make_graph_batch(dataset, indices, device=torch.device("cpu"))
    model = BFSMPNNGru().eval()
    steps = batch.visited.size(1) - 1
    assert steps == 256
    with torch.inference_mode():
        oracle = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="oracle_conditioned",
            steps=steps,
            visited_sequence=batch.visited[:, :-1],
            frontier_sequence=batch.frontier[:, :-1],
        )
        autonomous = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="autonomous",
            steps=steps,
        )
    for output in (oracle, autonomous):
        assert output.raw_logits.shape == (4, 256, 256)
        assert output.raw_logits.dtype == torch.float32
        assert bool(torch.isfinite(output.raw_logits).all())
        assert torch.equal(output.raw_visited, output.raw_logits > 0)


def test_s001_assembly_reconstructs_from_saved_predictions(tmp_path: Path) -> None:
    protocol_hash = protocol_sha256(PROTOCOL)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    dataset = Phase1ADataset.load(DATASET, protocol_sha256=protocol_hash)
    output = tmp_path / "assembly"
    output.mkdir()
    graphs = _graph_archive(dataset)
    _write_npz(output / "graphs.npz", graphs)
    for seed in SEEDS:
        for mode in MODES:
            payload = dict(graphs)
            payload[f"{mode}_raw_logits"] = (
                2.0 * graphs["target_visited"].astype(np.float32) - 1.0
            )
            payload[f"{mode}_raw_visited"] = graphs["target_visited"].astype(bool)
            payload[f"{mode}_corrected_visited"] = graphs["target_visited"].astype(bool)
            payload[f"{mode}_derived_frontier"] = graphs["target_frontier"].astype(bool)
            payload[f"{mode}_aux_frontier_logits"] = (
                2.0 * graphs["target_frontier"].astype(np.float32) - 1.0
            )
            payload[f"{mode}_aux_frontier_pred"] = graphs["target_frontier"].astype(bool)
            payload[f"{mode}_monotonicity_interventions"] = np.zeros_like(
                graphs["target_visited"], dtype=bool
            )
            payload[f"{mode}_initial_visited"] = graphs["initial_visited"]
            _write_npz(output / f"seed{seed}_{mode}.npz", payload)
    first = assemble_s001_campaign(
        output, protocol, protocol_hash, {"authorization_sha256": "0" * 64},
        dataset_dir=DATASET,
    )
    assert first["status"] == "COMPLETE"
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["pooled"]["oracle"]["exact"] == 144
    assert summary["pooled"]["autonomous"]["exact"] == 144
    assert json.loads((output / "failure_taxonomy.json").read_text())["status"] == "NO_OBSERVED_FAILURE"
    assert len(json.loads((output / "margins_seed42.json").read_text())["oracle"]["per_round"]) == 256
    first_metrics = (output / "metrics_seed42.json").read_bytes()
    second = assemble_s001_campaign(
        output, protocol, protocol_hash, {"authorization_sha256": "0" * 64},
        dataset_dir=DATASET,
    )
    assert second["status"] == "COMPLETE"
    assert (output / "metrics_seed42.json").read_bytes() == first_metrics
