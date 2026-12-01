from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from analysis.m002_trace import (
    exactness_from_arrays,
    load_trace_bundle,
    save_npz_atomic,
    trace_arrays_m002,
    trace_autonomous_m002,
    valid_position_mask,
)
from models.bfs_mpnn_gru import BFSMPNNGru
from training.phase1a import GraphBatch


def _synthetic_batch() -> GraphBatch:
    batch_size, num_nodes, steps = 2, 5, 5
    edge_index = torch.tensor([[0, 1, 0, 1, 2], [1, 2, 1, 2, 3]], dtype=torch.long)
    edge_batch = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    node_mask = torch.zeros((batch_size, num_nodes), dtype=torch.bool)
    node_mask[0, :3] = True
    node_mask[1, :5] = True
    source = torch.tensor([0, 0])
    visited = torch.zeros((batch_size, steps + 1, num_nodes), dtype=torch.bool)
    frontier = torch.zeros_like(visited)
    first_reach = torch.full((batch_size, num_nodes), -1, dtype=torch.long)
    reachable = torch.zeros((batch_size, num_nodes), dtype=torch.bool)
    time_mask = torch.zeros((batch_size, steps + 1), dtype=torch.bool)
    for b, n in enumerate((3, 5)):
        for t in range(n + 1):
            visited[b, t, : min(t + 1, n)] = True
            if t < n:
                frontier[b, t, t] = True
            first_reach[b, : min(t + 1, n)] = torch.arange(min(t + 1, n))
        reachable[b, : n - (1 if b == 1 else 0)] = True
        time_mask[b, : n + 1] = True
    frontier[:, 0, :] = visited[:, 0, :]
    for b, n in enumerate((3, 5)):
        for t in range(1, n + 1):
            frontier[b, t, :n] = visited[b, t, :n] & ~visited[b, t - 1, :n]
    return GraphBatch(
        edge_index=edge_index,
        edge_batch=edge_batch,
        node_mask=node_mask,
        source=source,
        visited=visited,
        frontier=frontier,
        first_reach=first_reach,
        reachable=reachable,
        time_mask=time_mask,
        convergence_step=torch.tensor([2, 3]),
        num_nodes=torch.tensor([3, 5]),
    )


def _arrays(batch: GraphBatch) -> dict[str, np.ndarray]:
    steps = batch.visited.size(1) - 1
    target_v = batch.visited[:, :steps].numpy()
    target_f = batch.frontier[:, :steps].numpy()
    zeros = np.zeros_like(target_v)
    return {
        "graph_id": np.asarray(["g0", "g1"]),
        "node_mask": batch.node_mask.numpy(),
        "time_mask": batch.time_mask.numpy(),
        "target_visited": batch.visited.numpy(),
        "target_frontier": batch.frontier.numpy(),
        "raw_logits": np.zeros((2, steps, 5), dtype=np.float32),
        "raw_visited": target_v.copy(),
        "corrected_visited": target_v.copy(),
        "derived_frontier": target_f.copy(),
        "aux_frontier_pred": target_f.copy(),
        "monotonicity_interventions": zeros,
    }


def test_valid_mask_multigraph_variable_horizon_and_padding() -> None:
    batch = _synthetic_batch()
    mask = valid_position_mask(batch.node_mask, batch.time_mask, 5)
    assert mask.shape == (2, 5, 5)
    assert int(mask.sum()) == 12 + 25
    assert not mask[0, 4, :].any()
    assert not mask[:, :, 0].all()
    assert not mask[0, :, 3].any()
    assert mask[1, 0, 4] is np.True_
    assert mask[0, 0, 3] is np.False_


def test_exactness_detects_deliberate_incorrect_prediction() -> None:
    batch = _synthetic_batch()
    arrays = _arrays(batch)
    report = exactness_from_arrays(arrays)
    assert report["valid_positions"] == 37
    assert report["raw_mismatches"] == 0
    broken = {name: value.copy() for name, value in arrays.items()}
    broken["raw_visited"][0, 1, 1] = False
    report = exactness_from_arrays(broken)
    assert report["raw_mismatches"] == 1
    assert report["per_graph"][0]["raw_mismatches"] == 1


def test_trace_persists_before_analysis_and_recovers_without_model_call(tmp_path: Path) -> None:
    torch.manual_seed(3)
    model = BFSMPNNGru().eval()
    batch = _synthetic_batch()
    output, tracer = trace_autonomous_m002(model, batch, ["g0", "g1"])
    arrays = trace_arrays_m002(output, tracer, batch, [])
    path = tmp_path / "trace.npz"
    digest = save_npz_atomic(path, arrays)
    assert len(digest) == 64
    loaded = load_trace_bundle(path)
    assert loaded["flat_index"].shape == (37, 3)
    assert loaded["flat_hidden_after"].shape == (37, 64)
    assert loaded["flat_gates"].shape == (37, 3, 64)
    assert loaded["selected_hidden_after"].shape == (2, 12, 5, 64)
    assert int(valid_position_mask(loaded["node_mask"], loaded["time_mask"], 5).sum()) == 37

    fault = True
    try:
        if fault:
            raise RuntimeError("injected offline analysis failure")
    except RuntimeError:
        recovered = load_trace_bundle(path)
    assert recovered["flat_index"].shape == (37, 3)
    assert np.isfinite(recovered["flat_hidden_after"]).all()


def test_saved_model_trace_is_finite_and_has_valid_flat_alignment() -> None:
    torch.manual_seed(4)
    model = BFSMPNNGru().eval()
    batch = _synthetic_batch()
    output, tracer = trace_autonomous_m002(model, batch, ["g0", "g1"])
    arrays = trace_arrays_m002(output, tracer, batch, [])
    assert np.isfinite(arrays["flat_hidden_after"]).all()
    assert np.array_equal(arrays["flat_features"][:, 2] > 0.5, arrays["flat_features"][:, 2].astype(bool))
    assert len(tracer.accumulator.round_rows) == 5
    assert tracer.gate_errors and max(tracer.gate_errors) < 1e-6
