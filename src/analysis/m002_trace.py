"""M002 read-only trace production and offline exactness validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from analysis.m001_trace import (
    M001_SELECTED,
    HookTracer,
    SelectedGraph,
    _manual_gates,
    trace_arrays,
)
from models.bfs_mpnn_gru import BFSMPNNGru
from training.phase1a import GraphBatch


def valid_position_mask(node_mask: Tensor | np.ndarray, time_mask: Tensor | np.ndarray, steps: int) -> np.ndarray:
    """Return the exact [B,T,N] node-and-round validity mask used by validation."""
    nodes = node_mask.detach().cpu().numpy() if isinstance(node_mask, Tensor) else np.asarray(node_mask)
    rounds = time_mask.detach().cpu().numpy() if isinstance(time_mask, Tensor) else np.asarray(time_mask)
    if nodes.ndim != 2 or nodes.dtype != np.bool_:
        raise ValueError("node_mask must be a boolean [B,N] array")
    if rounds.ndim != 2 or rounds.dtype != np.bool_:
        raise ValueError("time_mask must be a boolean [B,T] array")
    batch_size, num_nodes = nodes.shape
    if rounds.shape[0] != batch_size or rounds.shape[1] < steps:
        raise ValueError("time_mask does not cover the requested rounds")
    mask = nodes[:, None, :] & rounds[:, :steps, None]
    expected = (batch_size, int(steps), num_nodes)
    if mask.shape != expected:
        raise ValueError(f"valid mask shape {mask.shape} differs from {expected}")
    return mask


def _flat_layout(node_mask: Tensor, time_mask: Tensor, steps: int) -> tuple[np.ndarray, np.ndarray, int]:
    mask = valid_position_mask(node_mask, time_mask, steps)
    index = np.argwhere(mask).astype(np.int32)
    lookup = np.full(mask.shape, -1, dtype=np.int64)
    if index.size:
        lookup[index[:, 0], index[:, 1], index[:, 2]] = np.arange(index.shape[0], dtype=np.int64)
    return index, lookup, int(index.shape[0])


class M002Tracer(HookTracer):
    """Hook tracer that additionally retains complete valid node-round tensors."""

    def __init__(self, model: BFSMPNNGru, batch: GraphBatch, graph_ids: list[str]) -> None:
        super().__init__(model, batch, graph_ids)
        self.flat_index, self.flat_lookup, self.flat_count = _flat_layout(batch.node_mask, batch.time_mask, self.steps)
        self.flat_hidden_before = np.zeros((self.flat_count, self.hidden_dim), dtype=np.float32)
        self.flat_hidden_after = np.zeros((self.flat_count, self.hidden_dim), dtype=np.float32)
        self.flat_aggregate = np.zeros((self.flat_count, self.hidden_dim), dtype=np.float32)
        self.flat_gates = np.zeros((self.flat_count, 3, self.hidden_dim), dtype=np.float32)
        self.flat_features = np.zeros((self.flat_count, 3), dtype=np.float32)
        self.flat_logits = np.zeros((self.flat_count, 2), dtype=np.float32)

    def _consume_current(self) -> None:
        round_index = self.round_index
        current = self.current
        super()._consume_current()
        features = current["features"].view(self.batch_size, self.num_nodes, 3).detach().cpu().numpy()
        hidden_before = current["hidden_before"].reshape(self.batch_size, self.num_nodes, self.hidden_dim).detach().cpu().numpy()
        hidden_after = current["hidden_after"].reshape(self.batch_size, self.num_nodes, self.hidden_dim).detach().cpu().numpy()
        visited_logits = current["visited_logits"].reshape(self.batch_size, self.num_nodes).detach().cpu().numpy()
        aux_logits = current["aux_logits"].reshape(self.batch_size, self.num_nodes).detach().cpu().numpy()
        gru_input = current["gru_input"].reshape(self.batch_size, self.num_nodes, 3 + self.hidden_dim)
        gates = _manual_gates(self.model.gru, gru_input.reshape(-1, 3 + self.hidden_dim), current["hidden_before"]).reshape(self.batch_size, self.num_nodes, 3, self.hidden_dim)
        gates = gates.detach().cpu().numpy()
        messages = current.get("messages")
        if messages is not None and messages.numel():
            dst = self.batch.edge_batch * self.num_nodes + self.batch.edge_index[1]
            aggregate = torch.zeros((self.batch_size * self.num_nodes, self.hidden_dim), dtype=torch.float32)
            aggregate.scatter_reduce_(0, dst.unsqueeze(1).expand(-1, self.hidden_dim), messages, reduce="amax", include_self=False)
            aggregate = aggregate.view(self.batch_size, self.num_nodes, self.hidden_dim).detach().cpu().numpy()
        else:
            aggregate = np.zeros((self.batch_size, self.num_nodes, self.hidden_dim), dtype=np.float32)
        for b in range(self.batch_size):
            n = int(self.batch.num_nodes[b])
            if round_index >= self.steps or round_index > n:
                continue
            positions = self.flat_lookup[b, round_index, :n]
            if np.any(positions < 0):
                raise RuntimeError("valid flat layout is incomplete")
            self.flat_hidden_before[positions] = hidden_before[b, :n]
            self.flat_hidden_after[positions] = hidden_after[b, :n]
            self.flat_aggregate[positions] = aggregate[b, :n]
            self.flat_gates[positions] = gates[b, :n]
            self.flat_features[positions] = features[b, :n]
            self.flat_logits[positions, 0] = visited_logits[b, :n]
            self.flat_logits[positions, 1] = aux_logits[b, :n]


def trace_autonomous_m002(model: BFSMPNNGru, batch: GraphBatch, graph_ids: list[str]) -> tuple[Any, M002Tracer]:
    tracer = M002Tracer(model, batch, graph_ids)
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
        raise RuntimeError("visited-head trace differs from rollout")
    if not torch.equal(trace["aux_logits"], output.aux_frontier_logits):
        raise RuntimeError("frontier-head trace differs from rollout")
    if float(trace["gate_error_max"]) > 1e-6:
        raise RuntimeError("manual GRU reconstruction exceeds tolerance")
    return output, tracer


def trace_arrays_m002(output: Any, tracer: M002Tracer, batch: GraphBatch, selected: list[SelectedGraph]) -> dict[str, np.ndarray]:
    arrays = trace_arrays(output, tracer, batch, selected)
    if arrays["graph_id"].size == 0:
        arrays["graph_id"] = np.asarray(tracer.graph_ids)
        arrays["dataset"] = np.asarray(["synthetic"] * len(tracer.graph_ids))
        arrays["family"] = np.asarray(["synthetic"] * len(tracer.graph_ids))
    arrays.update({
        "flat_index": tracer.flat_index,
        "flat_hidden_before": tracer.flat_hidden_before,
        "flat_hidden_after": tracer.flat_hidden_after,
        "flat_aggregate": tracer.flat_aggregate,
        "flat_gates": tracer.flat_gates,
        "flat_features": tracer.flat_features,
        "flat_logits": tracer.flat_logits,
        "time_index_note": np.asarray("rounds 0..T-1; t=0 uses initial feedback; labels are features at t"),
    })
    return arrays


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_trace_bundle(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name]) for name in archive.files}


def exactness_from_arrays(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    logits = np.asarray(arrays["raw_logits"])
    if logits.ndim != 3:
        raise ValueError("raw_logits must be [B,T,N]")
    steps = int(logits.shape[1])
    mask = valid_position_mask(arrays["node_mask"], arrays["time_mask"], steps)
    target_v = np.asarray(arrays["target_visited"])[:, :steps]
    target_f = np.asarray(arrays["target_frontier"])[:, :steps]
    raw = np.asarray(arrays["raw_visited"])[:, :steps]
    corrected = np.asarray(arrays["corrected_visited"])[:, :steps]
    derived = np.asarray(arrays["derived_frontier"])[:, :steps]
    aux = np.asarray(arrays["aux_frontier_pred"])[:, :steps]
    interventions = np.asarray(arrays["monotonicity_interventions"])[:, :steps]
    expected = (logits.shape[0], steps, logits.shape[2])
    for name, value in (("target_visited", target_v), ("target_frontier", target_f), ("raw_visited", raw), ("corrected_visited", corrected), ("derived_frontier", derived), ("aux_frontier_pred", aux), ("monotonicity_interventions", interventions)):
        if value.shape != expected:
            raise ValueError(f"{name} shape {value.shape} differs from {expected}")
    per_graph = []
    for index in range(logits.shape[0]):
        graph_mask = mask[index]
        per_graph.append({
            "graph_id": str(arrays["graph_id"][index]),
            "raw_mismatches": int(np.count_nonzero(raw[index][graph_mask] != target_v[index][graph_mask])),
            "corrected_mismatches": int(np.count_nonzero(corrected[index][graph_mask] != target_v[index][graph_mask])),
            "derived_frontier_mismatches": int(np.count_nonzero(derived[index][graph_mask] != target_f[index][graph_mask])),
            "auxiliary_mismatches": int(np.count_nonzero(aux[index][graph_mask] != target_f[index][graph_mask])),
            "monotonicity_interventions": int(np.count_nonzero(interventions[index][graph_mask])),
            "valid_positions": int(np.count_nonzero(graph_mask)),
        })
    return {
        "valid_positions": int(mask.sum()),
        "raw_mismatches": int(np.count_nonzero(raw[mask] != target_v[mask])),
        "corrected_mismatches": int(np.count_nonzero(corrected[mask] != target_v[mask])),
        "derived_frontier_mismatches": int(np.count_nonzero(derived[mask] != target_f[mask])),
        "auxiliary_mismatches": int(np.count_nonzero(aux[mask] != target_f[mask])),
        "monotonicity_interventions": int(np.count_nonzero(interventions[mask])),
        "per_graph": per_graph,
    }


def validate_trace_bundle(path: Path) -> dict[str, Any]:
    arrays = load_trace_bundle(path)
    required = ("graph_id", "node_mask", "time_mask", "raw_logits", "raw_visited", "corrected_visited", "derived_frontier", "aux_frontier_pred", "monotonicity_interventions", "target_visited", "target_frontier", "flat_index", "flat_hidden_after", "flat_gates")
    missing = [name for name in required if name not in arrays]
    if missing:
        raise ValueError(f"trace bundle is missing {missing}")
    if arrays["flat_index"].shape[0] != arrays["flat_hidden_after"].shape[0]:
        raise ValueError("flat trace lengths differ")
    return exactness_from_arrays(arrays)


__all__ = [
    "M001_SELECTED",
    "M002Tracer",
    "exactness_from_arrays",
    "load_trace_bundle",
    "save_npz_atomic",
    "trace_arrays_m002",
    "trace_autonomous_m002",
    "valid_position_mask",
    "validate_trace_bundle",
]
