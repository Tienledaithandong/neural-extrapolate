"""Read-only M001 mechanistic tracing for frozen BFS-MPNN-GRU checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters
from training.phase1a import GraphBatch

M001_SELECTED = (
    "s001-path-032-s000",
    "s001-path-032-s015",
    "s001-path-256-s000",
    "s001-tree-128-d016-backbone_root",
    "phase1a-development_diagnostic-0098-directed_dag",
    "phase1a-development_diagnostic-0068-isolated",
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name]) for name in archive.files}


@dataclass(frozen=True)
class SelectedGraph:
    graph_id: str
    dataset: str
    source: int
    num_nodes: int
    convergence_step: int
    family: str
    directed: bool
    instance_sha256: str
    structure_sha256: str
    source_label: str


def _manifest_row(rows: list[dict[str, Any]], graph_id: str) -> dict[str, Any]:
    for row in rows:
        if row["graph_id"] == graph_id:
            return row
    raise KeyError(f"selected graph is absent: {graph_id}")


def _read_dataset(
    dataset_dir: Path,
    expected: dict[str, str],
    protocol_sha256: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    for name, expected_hash in expected.items():
        if sha256_file(dataset_dir / name) != expected_hash:
            raise RuntimeError(f"{dataset_dir.name}/{name} hash does not match M001 protocol")
    manifest = load_json(dataset_dir / "manifest.json")
    if manifest.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError(f"{dataset_dir.name} protocol does not match M001 protocol")
    return (
        _npz(dataset_dir / "inputs.npz"),
        _npz(dataset_dir / "targets.npz"),
        manifest,
    )


def build_selected_batch(
    root: Path, protocol: dict[str, Any]
) -> tuple[GraphBatch, list[SelectedGraph], dict[str, Any]]:
    """Build one six-graph autonomous batch from the two frozen datasets."""
    identities = protocol["frozen_identities"]
    s001 = identities["s001"]
    d2 = identities["d2"]
    s001_inputs, s001_targets, s001_manifest = _read_dataset(
        root / "data/phase1a/s001-stress-v0.1.0",
        {
            "inputs.npz": s001["inputs_sha256"],
            "targets.npz": s001["targets_sha256"],
            "manifest.json": s001["manifest_sha256"],
        },
        s001["protocol_sha256"],
    )
    d2_inputs, d2_targets, d2_manifest = _read_dataset(
        root / "data/phase1a/v0.4.1-d2",
        {
            "inputs.npz": d2["inputs_sha256"],
            "targets.npz": d2["targets_sha256"],
            "manifest.json": d2["manifest_sha256"],
        },
        d2["protocol_sha256"],
    )
    s001_ids = [str(value) for value in s001_inputs["graph_id"].tolist()]
    d2_ids = [str(value) for value in d2_inputs["graph_id"].tolist()]
    selected: list[SelectedGraph] = []
    for rank, graph_id in enumerate(M001_SELECTED, start=1):
        if graph_id in s001_ids:
            index = s001_ids.index(graph_id)
            inputs, targets, rows, dataset = s001_inputs, s001_targets, s001_manifest["instances"], "s001"
        elif graph_id in d2_ids:
            index = d2_ids.index(graph_id)
            inputs, targets, rows, dataset = d2_inputs, d2_targets, d2_manifest["instances"], "d2"
        else:
            raise RuntimeError(f"selected graph is absent: {graph_id}")
        row = _manifest_row(rows, graph_id)
        expected = protocol["instances"][rank - 1]
        if expected["graph_id"] != graph_id:
            raise RuntimeError("M001 selected order differs from protocol")
        graph = SelectedGraph(
            graph_id=graph_id,
            dataset=dataset,
            source=int(inputs["source"][index]),
            num_nodes=int(inputs["num_nodes"][index]),
            convergence_step=int(targets["convergence_step"][index]),
            family=str(inputs["family"][index]),
            directed=bool(row["directed"]),
            instance_sha256=str(row["instance_sha256"]),
            structure_sha256=str(row["structure_sha256"]),
            source_label=str(row.get("source_label", "")),
        )
        if graph.source != int(expected["source"]) or graph.num_nodes != int(expected["num_nodes"]):
            raise RuntimeError(f"{graph_id} source or node count differs from protocol")
        selected.append(graph)
    batch_size = len(selected)
    max_nodes = max(graph.num_nodes for graph in selected)
    steps = max_nodes
    node_mask = np.zeros((batch_size, max_nodes), dtype=bool)
    source = np.asarray([graph.source for graph in selected], dtype=np.int64)
    visited = np.zeros((batch_size, steps + 1, max_nodes), dtype=bool)
    frontier = np.zeros_like(visited)
    first_reach = np.full((batch_size, max_nodes), -1, dtype=np.int64)
    reachable = np.zeros((batch_size, max_nodes), dtype=bool)
    distance = np.full((batch_size, max_nodes), np.inf, dtype=np.float64)
    time_mask = np.zeros((batch_size, steps + 1), dtype=bool)
    convergence = np.asarray([graph.convergence_step for graph in selected], dtype=np.int64)
    edge_indices: list[np.ndarray] = []
    edge_batches: list[np.ndarray] = []
    for position, graph in enumerate(selected):
        if graph.dataset == "s001":
            inputs, targets = s001_inputs, s001_targets
        else:
            inputs, targets = d2_inputs, d2_targets
        dataset_ids = [str(value) for value in inputs["graph_id"].tolist()]
        index = dataset_ids.index(graph.graph_id)
        n = graph.num_nodes
        node_mask[position, :n] = True
        visited[position, : n + 1, :n] = targets["visited"][index, : n + 1, :n]
        frontier[position, : n + 1, :n] = targets["frontier"][index, : n + 1, :n]
        if n < steps:
            visited[position, n + 1 :, :n] = visited[position, n, :n]
            frontier[position, n + 1 :, :n] = False
        first_reach[position, :n] = targets["first_reach"][index, :n]
        reachable[position, :n] = targets["reachable"][index, :n]
        distance[position, :n] = targets["distance"][index, :n]
        time_mask[position, : n + 1] = True
        start = int(inputs["arc_ptr"][index])
        stop = int(inputs["arc_ptr"][index + 1])
        edge_indices.append(np.asarray(inputs["edge_index"][:, start:stop], dtype=np.int64))
        edge_batches.append(np.full(stop - start, position, dtype=np.int64))
    edge_index = np.concatenate(edge_indices, axis=1) if edge_indices else np.zeros((2, 0), dtype=np.int64)
    edge_batch = np.concatenate(edge_batches) if edge_batches else np.zeros(0, dtype=np.int64)
    batch = GraphBatch(
        edge_index=torch.as_tensor(edge_index, dtype=torch.long),
        edge_batch=torch.as_tensor(edge_batch, dtype=torch.long),
        node_mask=torch.as_tensor(node_mask, dtype=torch.bool),
        source=torch.as_tensor(source, dtype=torch.long),
        visited=torch.as_tensor(visited, dtype=torch.bool),
        frontier=torch.as_tensor(frontier, dtype=torch.bool),
        first_reach=torch.as_tensor(first_reach, dtype=torch.long),
        reachable=torch.as_tensor(reachable, dtype=torch.bool),
        time_mask=torch.as_tensor(time_mask, dtype=torch.bool),
        convergence_step=torch.as_tensor(convergence, dtype=torch.long),
        num_nodes=torch.as_tensor([graph.num_nodes for graph in selected], dtype=torch.long),
    )
    graph_spec = {
        "graph_ids": list(M001_SELECTED),
        "selected": [graph.__dict__ for graph in selected],
        "batch": {
            "batch_size": batch_size,
            "max_nodes": max_nodes,
            "steps": steps,
            "edges": int(edge_index.shape[1]),
            "nodes": int(sum(graph.num_nodes for graph in selected)),
        },
        "hashes": {
            "s001_manifest": s001["manifest_sha256"],
            "d2_manifest": d2["manifest_sha256"],
        },
    }
    return batch, selected, graph_spec


def load_frozen_checkpoint(path: Path, seed: int, recovery_protocol_sha256: str, parent_content_sha256: str) -> BFSMPNNGru:
    payload = path.read_bytes()
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (
        not isinstance(saved, dict)
        or saved.get("protocol_sha256") != recovery_protocol_sha256
        or saved.get("dataset_manifest_sha256") != parent_content_sha256
        or saved.get("stage") != "main"
        or saved.get("seed") != seed
        or saved.get("step") != 2500
    ):
        raise RuntimeError(f"checkpoint metadata mismatch for seed {seed}")
    state = saved.get("model")
    if not isinstance(state, dict) or not all(
        isinstance(value, Tensor)
        and value.dtype == torch.float32
        and value.device.type == "cpu"
        and bool(torch.isfinite(value).all())
        for value in state.values()
    ):
        raise RuntimeError(f"checkpoint tensors are not finite CPU FP32 for seed {seed}")
    model = BFSMPNNGru()
    if count_trainable_parameters(model) != 42_498:
        raise RuntimeError("model parameter count changed")
    model.load_state_dict(state)
    model.eval()
    return model

def _pool_stats() -> dict[str, Any]:
    return {
        "count": 0,
        "min": None,
        "max": None,
        "sum": np.zeros(64, dtype=np.float64),
        "sumsq": np.zeros(64, dtype=np.float64),
        "norm_sum": 0.0,
        "norm_sq_sum": 0.0,
        "norm_min": float("inf"),
        "norm_max": -float("inf"),
        "delta_sum": 0.0,
        "delta_sq_sum": 0.0,
        "delta_max": 0.0,
        "logit_sum": 0.0,
        "logit_sq_sum": 0.0,
        "logit_min": float("inf"),
        "logit_max": -float("inf"),
        "aux_sum": 0.0,
        "aux_sq_sum": 0.0,
        "aux_min": float("inf"),
        "aux_max": -float("inf"),
        "margin_sum": 0.0,
        "margin_sq_sum": 0.0,
        "margin_min": float("inf"),
        "margin_max": -float("inf"),
    }


def _update_pool(pool: dict[str, Any], hidden: np.ndarray, delta: float, logit: float, aux: float, margin: float) -> None:
    value = np.asarray(hidden, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    pool["count"] += 1
    pool["sum"] += value
    pool["sumsq"] += value * value
    if pool["min"] is None:
        pool["min"] = value.copy()
        pool["max"] = value.copy()
    else:
        pool["min"] = np.minimum(pool["min"], value)
        pool["max"] = np.maximum(pool["max"], value)
    pool["norm_sum"] += norm
    pool["norm_sq_sum"] += norm * norm
    pool["norm_min"] = min(pool["norm_min"], norm)
    pool["norm_max"] = max(pool["norm_max"], norm)
    pool["delta_sum"] += delta
    pool["delta_sq_sum"] += delta * delta
    pool["delta_max"] = max(pool["delta_max"], delta)
    pool["logit_sum"] += logit
    pool["logit_sq_sum"] += logit * logit
    pool["logit_min"] = min(pool["logit_min"], logit)
    pool["logit_max"] = max(pool["logit_max"], logit)
    pool["aux_sum"] += aux
    pool["aux_sq_sum"] += aux * aux
    pool["aux_min"] = min(pool["aux_min"], aux)
    pool["aux_max"] = max(pool["aux_max"], aux)
    pool["margin_sum"] += margin
    pool["margin_sq_sum"] += margin * margin
    pool["margin_min"] = min(pool["margin_min"], margin)
    pool["margin_max"] = max(pool["margin_max"], margin)


def _finish_pool(pool: dict[str, Any]) -> dict[str, Any]:
    count = int(pool["count"])
    if count == 0:
        return {"count": 0}
    mean = pool["sum"] / count
    variance = np.maximum(pool["sumsq"] / count - mean * mean, 0.0)
    norm_mean = pool["norm_sum"] / count
    norm_var = max(pool["norm_sq_sum"] / count - norm_mean * norm_mean, 0.0)
    logit_mean = pool["logit_sum"] / count
    margin_mean = pool["margin_sum"] / count
    return {
        "count": count,
        "coordinate_min": pool["min"].tolist(),
        "coordinate_max": pool["max"].tolist(),
        "coordinate_mean": mean.tolist(),
        "coordinate_std": np.sqrt(variance).tolist(),
        "hidden_norm_mean": norm_mean,
        "hidden_norm_min": pool["norm_min"],
        "hidden_norm_max": pool["norm_max"],
        "within_class_rms_radius": float(np.sqrt(norm_var)),
        "delta_norm_mean": pool["delta_sum"] / count,
        "delta_norm_max": pool["delta_max"],
        "visited_logit_mean": logit_mean,
        "visited_logit_min": pool["logit_min"],
        "visited_logit_max": pool["logit_max"],
        "visited_logit_std": float(np.sqrt(max(pool["logit_sq_sum"] / count - logit_mean * logit_mean, 0.0))),
        "aux_logit_mean": pool["aux_sum"] / count,
        "aux_logit_min": pool["aux_min"],
        "aux_logit_max": pool["aux_max"],
        "margin_mean": margin_mean,
        "margin_min": pool["margin_min"],
        "margin_max": pool["margin_max"],
        "margin_std": float(np.sqrt(max(pool["margin_sq_sum"] / count - margin_mean * margin_mean, 0.0))),
        "centroid": mean.tolist(),
    }


class TraceAccumulator:
    """Streaming hidden-state and message statistics for one seed."""

    def __init__(self, batch: GraphBatch, graph_ids: list[str], selected_nodes: np.ndarray, selected_mask: np.ndarray) -> None:
        self.batch = batch
        self.graph_ids = graph_ids
        self.batch_size = int(batch.node_mask.size(0))
        self.num_nodes = int(batch.node_mask.size(1))
        self.steps = int(batch.visited.size(1) - 1)
        self.node_mask = batch.node_mask.numpy()
        self.num_nodes_per_graph = batch.num_nodes.numpy()
        self.time_mask = batch.time_mask.numpy()
        self.reachable = batch.reachable.numpy()
        self.convergence = batch.convergence_step.numpy()
        self.selected_nodes = selected_nodes
        self.selected_mask = selected_mask
        self.k = int(selected_nodes.shape[1])
        self.class_pools: dict[str, dict[str, Any]] = {}
        self.phase_pools: dict[str, dict[str, Any]] = {}
        self.round_rows: list[dict[str, Any]] = []
        self.message_groups: dict[str, dict[str, Any]] = {}
        self.selected_hidden_before = np.zeros((self.batch_size, self.k, self.steps, 64), dtype=np.float32)
        self.selected_hidden_after = np.zeros_like(self.selected_hidden_before)
        self.selected_encoded = np.zeros_like(self.selected_hidden_before)
        self.selected_aggregate = np.zeros_like(self.selected_hidden_before)
        self.selected_gates = np.zeros((self.batch_size, self.k, self.steps, 3, 64), dtype=np.float32)
        self.selected_logits = np.zeros((self.batch_size, self.k, self.steps, 2), dtype=np.float32)
        self.selected_delta = np.zeros((self.batch_size, self.k, self.steps), dtype=np.float32)
        self.selected_labels = np.full((self.batch_size, self.k, self.steps), -1, dtype=np.int8)
        self.selected_valid = np.zeros((self.batch_size, self.k, self.steps), dtype=bool)
        self.previous_hidden = np.zeros((self.batch_size, self.num_nodes, 64), dtype=np.float32)
        self.previous_visited = np.zeros((self.batch_size, self.num_nodes), dtype=bool)
        self.last_round: dict[str, Any] | None = None

    def consume(
        self,
        round_index: int,
        features: np.ndarray,
        encoded: np.ndarray,
        hidden_before: np.ndarray,
        hidden_after: np.ndarray,
        aggregate: np.ndarray,
        gates: np.ndarray,
        visited_logits: np.ndarray,
        aux_logits: np.ndarray,
        messages: np.ndarray,
        edge_index: np.ndarray,
        edge_batch: np.ndarray,
    ) -> None:
        valid_nodes = self.node_mask & (round_index < (self.num_nodes_per_graph + 1))[:, None]
        phase = np.where(round_index >= self.convergence, "post", "pre")
        delta = np.linalg.norm(hidden_after - self.previous_hidden, axis=2)
        visited = features[:, :, 0] > 0.5
        frontier = features[:, :, 1] > 0.5
        source = features[:, :, 2] > 0.5
        margins = np.where(visited, visited_logits, -visited_logits)
        for b in range(self.batch_size):
            n = int(self.num_nodes_per_graph[b])
            for node in range(n):
                if not bool(valid_nodes[b, node]):
                    continue
                key = f"{phase[b]}|v{int(visited[b, node])}f{int(frontier[b, node])}s{int(source[b, node])}|r{int(self.reachable[b, node])}"
                pool = self.class_pools.setdefault(key, _pool_stats())
                _update_pool(
                    pool,
                    hidden_after[b, node],
                    float(delta[b, node]),
                    float(visited_logits[b, node]),
                    float(aux_logits[b, node]),
                    float(margins[b, node]),
                )
                ppool = self.phase_pools.setdefault(str(phase[b]), _pool_stats())
                _update_pool(
                    ppool,
                    hidden_after[b, node],
                    float(delta[b, node]),
                    float(visited_logits[b, node]),
                    float(aux_logits[b, node]),
                    float(margins[b, node]),
                )
            for k in range(self.k):
                node = int(self.selected_nodes[b, k])
                if node < 0 or not bool(self.selected_mask[b, k]):
                    continue
                self.selected_hidden_before[b, k, round_index] = hidden_before[b, node]
                self.selected_hidden_after[b, k, round_index] = hidden_after[b, node]
                self.selected_encoded[b, k, round_index] = encoded[b, node]
                self.selected_aggregate[b, k, round_index] = aggregate[b, node]
                self.selected_gates[b, k, round_index] = gates[b, node]
                self.selected_logits[b, k, round_index, 0] = visited_logits[b, node]
                self.selected_logits[b, k, round_index, 1] = aux_logits[b, node]
                self.selected_delta[b, k, round_index] = delta[b, node]
                self.selected_valid[b, k, round_index] = bool(valid_nodes[b, node])
                self.selected_labels[b, k, round_index] = int(visited[b, node]) | (int(frontier[b, node]) << 1) | (int(source[b, node]) << 2)
        active = valid_nodes.copy()
        active_delta = delta[active] if active.any() else np.zeros(1)
        active_norm = np.linalg.norm(hidden_after, axis=2)[active] if active.any() else np.zeros(1)
        active_margin = margins[active] if active.any() else np.zeros(1)
        active_gate = gates[active] if active.any() else np.zeros((1, 3, 64))
        unvisited = active & ~visited
        unreachable = active & ~self.reachable
        row = {
            "round": round_index,
            "active_nodes": int(active.sum()),
            "visited_nodes": int((active & visited).sum()),
            "frontier_nodes": int((active & frontier).sum()),
            "unvisited_nodes": int(unvisited.sum()),
            "unreachable_unvisited_nodes": int(unreachable.sum()),
            "hidden_change_mean": float(active_delta.mean()),
            "hidden_change_max": float(active_delta.max()),
            "hidden_norm_mean": float(active_norm.mean()),
            "gate_reset_mean": float(active_gate[:, 0, :].mean()),
            "gate_update_mean": float(active_gate[:, 1, :].mean()),
            "gate_candidate_mean": float(active_gate[:, 2, :].mean()),
            "visited_margin_min": float(active_margin.min()),
            "visited_margin_median": float(np.median(active_margin)),
            "visited_margin_mean": float(active_margin.mean()),
        }
        self.round_rows.append(row)
        self._message_round(round_index, features, aggregate, messages, edge_index, edge_batch, valid_nodes, visited, frontier, source, phase)
        self.previous_hidden = hidden_after.astype(np.float32, copy=True)
        self.previous_visited = visited.copy()
        self.last_round = row

    def _message_round(
        self,
        round_index: int,
        features: np.ndarray,
        aggregate: np.ndarray,
        messages: np.ndarray,
        edge_index: np.ndarray,
        edge_batch: np.ndarray,
        valid_nodes: np.ndarray,
        visited: np.ndarray,
        frontier: np.ndarray,
        source: np.ndarray,
        phase: np.ndarray,
    ) -> None:
        adjacency: list[list[list[int]]] = [[[] for _ in range(self.num_nodes)] for _ in range(self.batch_size)]
        edge_positions: list[list[list[int]]] = [[[] for _ in range(self.num_nodes)] for _ in range(self.batch_size)]
        for edge in range(edge_index.shape[1]):
            b = int(edge_batch[edge])
            dst = int(edge_index[1, edge])
            src = int(edge_index[0, edge])
            adjacency[b][dst].append(src)
            edge_positions[b][dst].append(edge)
        for b in range(self.batch_size):
            n = int(self.num_nodes_per_graph[b])
            for node in range(n):
                if not bool(valid_nodes[b, node]):
                    continue
                incoming = adjacency[b][node]
                nv = sum(int(visited[b, pred]) for pred in incoming)
                nf = sum(int(frontier[b, pred]) for pred in incoming)
                ns = sum(int(source[b, pred]) for pred in incoming)
                n_total = len(incoming)
                key = (
                    f"{phase[b]}|v{int(visited[b, node])}f{int(frontier[b, node])}s{int(source[b, node])}"
                    f"|r{int(self.reachable[b, node])}|in{int(n_total > 0)}"
                    f"|pv{int(nv > 0)}|pf{int(nf > 0)}|ps{int(ns > 0)}"
                    f"|nv{min(nv, 2)}|nf{min(nf, 2)}"
                )
                group = self.message_groups.setdefault(
                    key,
                    {"count": 0, "agg_norm_sum": 0.0, "agg_norm_min": float("inf"), "agg_norm_max": -float("inf"), "msg_norm_sum": 0.0, "zero_count": 0},
                )
                agg_norm = float(np.linalg.norm(aggregate[b, node]))
                positions = edge_positions[b][node]
                msg_norm = float(np.linalg.norm(messages[positions], axis=1).mean()) if positions and messages.size else 0.0
                group["count"] += 1
                group["agg_norm_sum"] += agg_norm
                group["agg_norm_min"] = min(group["agg_norm_min"], agg_norm)
                group["agg_norm_max"] = max(group["agg_norm_max"], agg_norm)
                group["msg_norm_sum"] += msg_norm
                if agg_norm == 0.0:
                    group["zero_count"] += 1

    def result(self) -> dict[str, Any]:
        classes = {key: _finish_pool(pool) for key, pool in sorted(self.class_pools.items())}
        phases = {key: _finish_pool(pool) for key, pool in sorted(self.phase_pools.items())}
        centroids = {key: np.asarray(value["centroid"]) for key, value in classes.items() if value.get("count", 0)}
        centroid_distances = []
        keys = sorted(centroids)
        for i, left in enumerate(keys):
            for right in keys[i + 1 :]:
                centroid_distances.append({"left": left, "right": right, "distance": float(np.linalg.norm(centroids[left] - centroids[right]))})
        messages = {}
        for key, group in sorted(self.message_groups.items()):
            count = int(group["count"])
            messages[key] = {
                "count": count,
                "aggregate_norm_mean": group["agg_norm_sum"] / count,
                "aggregate_norm_min": group["agg_norm_min"],
                "aggregate_norm_max": group["agg_norm_max"],
                "message_norm_mean": group["msg_norm_sum"] / count,
                "zero_fraction": group["zero_count"] / count,
            }
        return {
            "classes": classes,
            "phases": phases,
            "centroid_distances": centroid_distances,
            "rounds": self.round_rows,
            "message_conditions": messages,
        }

def _select_nodes(batch: GraphBatch, k: int = 12) -> tuple[np.ndarray, np.ndarray]:
    selected = np.full((int(batch.node_mask.size(0)), k), -1, dtype=np.int64)
    mask = np.zeros_like(selected, dtype=bool)
    reachable = batch.reachable.numpy()
    distance = np.where(reachable, batch.first_reach.numpy(), -1)
    edge_index = batch.edge_index.numpy()
    edge_batch = batch.edge_batch.numpy()
    for b in range(selected.shape[0]):
        n = int(batch.num_nodes[b])
        source = int(batch.source[b])
        degree = np.zeros(n, dtype=np.int64)
        for edge in range(edge_index.shape[1]):
            if int(edge_batch[edge]) == b:
                degree[int(edge_index[0, edge])] += 1
                degree[int(edge_index[1, edge])] += 1
        candidates: list[int] = [source, 0, n - 1, n // 2]
        reachable_ids = np.nonzero(reachable[b, :n])[0]
        if reachable_ids.size:
            candidates.append(int(reachable_ids[np.argmax(distance[b, reachable_ids])]))
            candidates.append(int(reachable_ids[np.argmin(distance[b, reachable_ids])]))
        if np.any(~reachable[b, :n]):
            candidates.append(int(np.nonzero(~reachable[b, :n])[0][0]))
        candidates.extend(int(x) for x in np.argsort(-degree)[:4])
        candidates.extend(int(x) for x in np.argsort(degree)[:2])
        seen: set[int] = set()
        slot = 0
        for node in candidates:
            if node < 0 or node >= n or node in seen:
                continue
            selected[b, slot] = node
            mask[b, slot] = True
            seen.add(node)
            slot += 1
            if slot == k:
                break
    return selected, mask


def _manual_gates(gru: nn.GRU, gru_input: Tensor, hidden: Tensor) -> Tensor:
    weight_ih = gru.weight_ih_l0
    weight_hh = gru.weight_hh_l0
    bias_ih = gru.bias_ih_l0
    bias_hh = gru.bias_hh_l0
    gi = gru_input @ weight_ih.t() + bias_ih
    gh = hidden @ weight_hh.t() + bias_hh
    i_r, i_z, i_n = gi.chunk(3, dim=-1)
    h_r, h_z, h_n = gh.chunk(3, dim=-1)
    reset = torch.sigmoid(i_r + h_r)
    update = torch.sigmoid(i_z + h_z)
    candidate = torch.tanh(i_n + reset * h_n)
    return torch.stack((reset, update, candidate), dim=1)


class HookTracer:
    """Streaming hooks that never change the forward computation."""

    def __init__(self, model: BFSMPNNGru, batch: GraphBatch, graph_ids: list[str]) -> None:
        self.model = model
        self.batch = batch
        self.graph_ids = graph_ids
        self.batch_size = int(batch.node_mask.size(0))
        self.num_nodes = int(batch.node_mask.size(1))
        self.steps = int(batch.visited.size(1) - 1)
        self.hidden_dim = model.hidden_dim
        self.selected_nodes, self.selected_mask = _select_nodes(batch)
        self.accumulator = TraceAccumulator(batch, graph_ids, self.selected_nodes, self.selected_mask)
        self.handles: list[Any] = []
        self.current: dict[str, Any] = {}
        self.visited_logits: list[Tensor] = []
        self.aux_logits: list[Tensor] = []
        self.gate_errors: list[float] = []
        self.round_index = 0
        self._install()

    def _install(self) -> None:
        self.handles = [
            self.model.encoder.register_forward_pre_hook(self._encoder_pre),
            self.model.encoder.register_forward_hook(self._encoder_post),
            self.model.message.register_forward_pre_hook(self._message_pre),
            self.model.message.register_forward_hook(self._message_post),
            self.model.gru.register_forward_pre_hook(self._gru_pre),
            self.model.gru.register_forward_hook(self._gru_post),
            self.model.visited_head.register_forward_hook(self._visited_post),
            self.model.frontier_head.register_forward_hook(self._frontier_post),
        ]

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _encoder_pre(self, _module: nn.Module, args: tuple[Tensor, ...]) -> None:
        self.current["features"] = args[0].detach().clone()

    def _encoder_post(self, _module: nn.Module, _args: tuple[Tensor, ...], output: Tensor) -> None:
        self.current["encoded"] = output.detach().clone()

    def _message_pre(self, _module: nn.Module, args: tuple[Tensor, ...]) -> None:
        self.current["message_input"] = args[0].detach().clone()

    def _message_post(self, _module: nn.Module, _args: tuple[Tensor, ...], output: Tensor) -> None:
        self.current["messages"] = output.detach().clone()

    def _gru_pre(self, _module: nn.Module, args: tuple[Tensor, ...]) -> None:
        self.current["gru_input"] = args[0].detach().clone()
        self.current["hidden_before"] = args[1].detach().clone()

    def _gru_post(self, _module: nn.Module, _args: tuple[Tensor, ...], output: tuple[Tensor, Tensor]) -> None:
        self.current["hidden_after"] = output[0].detach().clone()

    def _visited_post(self, _module: nn.Module, _args: tuple[Tensor, ...], output: Tensor) -> None:
        reshaped = output.detach().reshape(self.batch_size, self.num_nodes)
        self.current["visited_logits"] = reshaped
        self.visited_logits.append(reshaped.clone())

    def _frontier_post(self, _module: nn.Module, _args: tuple[Tensor, ...], output: Tensor) -> None:
        reshaped = output.detach().reshape(self.batch_size, self.num_nodes)
        self.current["aux_logits"] = reshaped
        self.aux_logits.append(reshaped.clone())
        self._consume_current()
        self.current = {}
        self.round_index += 1

    def _consume_current(self) -> None:
        required = ("features", "encoded", "hidden_before", "hidden_after", "gru_input", "visited_logits", "aux_logits")
        if any(key not in self.current for key in required):
            raise RuntimeError("tracing hook order changed")
        features = self.current["features"].view(self.batch_size, self.num_nodes, 3)
        encoded = self.current["encoded"].view(self.batch_size, self.num_nodes, self.hidden_dim)
        hidden_before = self.current["hidden_before"].reshape(self.batch_size, self.num_nodes, self.hidden_dim)
        hidden_after = self.current["hidden_after"].reshape(self.batch_size, self.num_nodes, self.hidden_dim)
        visited_logits = self.current["visited_logits"].reshape(self.batch_size, self.num_nodes)
        aux_logits = self.current["aux_logits"].reshape(self.batch_size, self.num_nodes)
        gru_input = self.current["gru_input"].reshape(self.batch_size, self.num_nodes, 3 + self.hidden_dim)
        messages = self.current.get("messages")
        if messages is None:
            messages = torch.zeros((0, self.hidden_dim), dtype=torch.float32)
        gates = _manual_gates(self.model.gru, gru_input.reshape(-1, 3 + self.hidden_dim), hidden_before.reshape(-1, self.hidden_dim))
        gates = gates.reshape(self.batch_size, self.num_nodes, 3, self.hidden_dim)
        expected = (1.0 - gates[..., 1, :]) * gates[..., 2, :] + gates[..., 1, :] * hidden_before
        error = float((expected - hidden_after).abs().max())
        self.gate_errors.append(error)
        if messages.numel():
            edge_index = self.batch.edge_index
            edge_batch = self.batch.edge_batch
            dst = edge_batch * self.num_nodes + edge_index[1]
            aggregate = torch.zeros((self.batch_size * self.num_nodes, self.hidden_dim), dtype=torch.float32)
            aggregate.scatter_reduce_(0, dst.unsqueeze(1).expand(-1, self.hidden_dim), messages, reduce="amax", include_self=False)
            aggregate = aggregate.view(self.batch_size, self.num_nodes, self.hidden_dim)
        else:
            aggregate = torch.zeros((self.batch_size, self.num_nodes, self.hidden_dim), dtype=torch.float32)
        self.accumulator.consume(
            self.round_index,
            features.detach().cpu().numpy(),
            encoded.detach().cpu().numpy(),
            hidden_before.detach().cpu().numpy(),
            hidden_after.detach().cpu().numpy(),
            aggregate.detach().cpu().numpy(),
            gates.detach().cpu().numpy(),
            visited_logits.detach().cpu().numpy(),
            aux_logits.detach().cpu().numpy(),
            messages.detach().cpu().numpy(),
            self.batch.edge_index.numpy(),
            self.batch.edge_batch.numpy(),
        )

    def result(self) -> dict[str, Any]:
        if len(self.visited_logits) != self.steps:
            raise RuntimeError(f"expected {self.steps} traced rounds, got {len(self.visited_logits)}")
        visited_stack = torch.stack(self.visited_logits, dim=1)
        aux_stack = torch.stack(self.aux_logits, dim=1)
        return {
            "visited_logits": visited_stack,
            "aux_logits": aux_stack,
            "gate_error_max": max(self.gate_errors) if self.gate_errors else 0.0,
            "selected_nodes": self.selected_nodes,
            "selected_mask": self.selected_mask,
            "accumulator": self.accumulator,
        }


def trace_autonomous(
    model: BFSMPNNGru, batch: GraphBatch, graph_ids: list[str]
) -> tuple[Any, HookTracer]:
    """Run exactly one autonomous forward and collect streamed trace summaries."""
    tracer = HookTracer(model, batch, graph_ids)
    try:
        with torch.inference_mode():
            output = model(
                batch.edge_index,
                batch.edge_batch,
                batch.node_mask,
                batch.source,
                mode="autonomous",
                steps=batch.visited.size(1) - 1,
            )
    finally:
        tracer.close()
    trace = tracer.result()
    if not torch.equal(trace["visited_logits"], output.raw_logits):
        difference = float((trace["visited_logits"] - output.raw_logits).abs().max())
        raise RuntimeError(f"visited-head trace differs from rollout by {difference}")
    if not torch.equal(trace["aux_logits"], output.aux_frontier_logits):
        raise RuntimeError("frontier-head trace differs from rollout")
    gate_error = float(trace["gate_error_max"])
    if gate_error > 1e-6:
        raise RuntimeError(f"manual GRU gate reconstruction error {gate_error}")
    return output, tracer


def trace_arrays(
    output: Any,
    tracer: HookTracer,
    batch: GraphBatch,
    selected: list[SelectedGraph],
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "graph_id": np.asarray([graph.graph_id for graph in selected]),
        "dataset": np.asarray([graph.dataset for graph in selected]),
        "family": np.asarray([graph.family for graph in selected]),
        "source": np.asarray([graph.source for graph in selected], dtype=np.int64),
        "num_nodes": np.asarray([graph.num_nodes for graph in selected], dtype=np.int64),
        "convergence_step": np.asarray([graph.convergence_step for graph in selected], dtype=np.int64),
        "node_mask": batch.node_mask.numpy(),
        "time_mask": batch.time_mask.numpy(),
        "target_visited": batch.visited.numpy(),
        "target_frontier": batch.frontier.numpy(),
        "reachable": batch.reachable.numpy(),
        "first_reach": batch.first_reach.numpy(),
        "selected_nodes": tracer.selected_nodes,
        "selected_mask": tracer.selected_mask,
        "selected_hidden_before": tracer.accumulator.selected_hidden_before,
        "selected_hidden_after": tracer.accumulator.selected_hidden_after,
        "selected_encoded": tracer.accumulator.selected_encoded,
        "selected_aggregate": tracer.accumulator.selected_aggregate,
        "selected_gates": tracer.accumulator.selected_gates,
        "selected_logits": tracer.accumulator.selected_logits,
        "selected_delta": tracer.accumulator.selected_delta,
        "selected_labels": tracer.accumulator.selected_labels,
        "selected_valid": tracer.accumulator.selected_valid,
    }
    for name in (
        "raw_logits",
        "raw_visited",
        "corrected_visited",
        "derived_frontier",
        "aux_frontier_logits",
        "aux_frontier_pred",
        "monotonicity_interventions",
    ):
        arrays[name] = getattr(output, name).detach().cpu().numpy()
    arrays["initial_visited"] = output.initial_visited.detach().cpu().numpy()
    return arrays


def weight_report(model: BFSMPNNGru) -> dict[str, Any]:
    modules = {
        "encoder.0": model.encoder[0],
        "encoder.2": model.encoder[2],
        "message.0": model.message[0],
        "message.2": model.message[2],
        "visited_head": model.visited_head,
        "frontier_head": model.frontier_head,
    }
    report: dict[str, Any] = {}
    for name, module in modules.items():
        weight = module.weight.detach().cpu().numpy()
        bias = module.bias.detach().cpu().numpy()
        singular = np.linalg.svd(weight, compute_uv=False)
        report[name] = {
            "shape": list(weight.shape),
            "parameters": int(weight.size + bias.size),
            "weight_min": float(weight.min()),
            "weight_max": float(weight.max()),
            "weight_mean": float(weight.mean()),
            "weight_std": float(weight.std()),
            "weight_l2": float(np.linalg.norm(weight)),
            "weight_zero_fraction": float(np.mean(weight == 0.0)),
            "spectral_norm": float(singular[0]),
            "rank": int(np.linalg.matrix_rank(weight)),
            "bias_min": float(bias.min()),
            "bias_max": float(bias.max()),
            "bias_mean": float(bias.mean()),
        }
    gru = model.gru
    gru_tensors = (
        ("weight_ih_l0", gru.weight_ih_l0),
        ("weight_hh_l0", gru.weight_hh_l0),
        ("bias_ih_l0", gru.bias_ih_l0),
        ("bias_hh_l0", gru.bias_hh_l0),
    )
    for name, tensor in gru_tensors:
        value = tensor.detach().cpu().numpy()
        entry: dict[str, Any] = {
            "shape": list(value.shape),
            "parameters": int(value.size),
            "min": float(value.min()),
            "max": float(value.max()),
            "mean": float(value.mean()),
            "std": float(value.std()),
            "l2": float(np.linalg.norm(value)),
            "zero_fraction": float(np.mean(value == 0.0)),
        }
        if value.ndim == 2:
            singular = np.linalg.svd(value, compute_uv=False)
            entry["spectral_norm"] = float(singular[0])
            entry["rank"] = int(np.linalg.matrix_rank(value))
        report[f"gru.{name}"] = entry
    report["trainable_parameters"] = int(sum(parameter.numel() for parameter in model.parameters()))
    report["expected_parameters"] = 42_498
    return report
