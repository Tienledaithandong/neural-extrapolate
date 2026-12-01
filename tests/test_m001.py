from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from analysis.m001_monitor import MonitorSettings, run_monitored
from analysis.m001_trace import trace_autonomous
from models.bfs_mpnn_gru import BFSMPNNGru
from training.phase1a import GraphBatch


def _synthetic_batch() -> GraphBatch:
    batch_size, num_nodes, steps = 1, 4, 4
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long)
    edge_batch = torch.zeros(6, dtype=torch.long)
    node_mask = torch.ones(batch_size, num_nodes, dtype=torch.bool)
    source = torch.tensor([0])
    visited = torch.zeros(batch_size, steps + 1, num_nodes, dtype=torch.bool)
    for round_index in range(steps + 1):
        visited[:, round_index, : min(round_index + 1, num_nodes)] = True
    frontier = torch.zeros_like(visited)
    frontier[:, 0, :] = visited[:, 0, :]
    frontier[:, 1 :, :] = visited[:, 1 :, :] & ~visited[:, :-1, :]
    first_reach = torch.tensor([[0, 1, 2, 3]])
    reachable = torch.ones(batch_size, num_nodes, dtype=torch.bool)
    time_mask = torch.ones(batch_size, steps + 1, dtype=torch.bool)
    convergence_step = torch.tensor([3])
    num_nodes_tensor = torch.tensor([num_nodes])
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
        convergence_step=convergence_step,
        num_nodes=num_nodes_tensor,
    )


def test_synthetic_trace_is_read_only_and_reconstructs_gates() -> None:
    torch.manual_seed(0)
    model = BFSMPNNGru().eval()
    batch = _synthetic_batch()
    traced, tracer = trace_autonomous(model, batch, ["synthetic"])
    with torch.inference_mode():
        reference = model(
            batch.edge_index,
            batch.edge_batch,
            batch.node_mask,
            batch.source,
            mode="autonomous",
            steps=4,
        )
    assert torch.equal(traced.raw_logits, reference.raw_logits)
    assert torch.equal(traced.aux_frontier_logits, reference.aux_frontier_logits)
    assert tracer.result()["gate_error_max"] < 1e-6
    assert tracer.accumulator.selected_hidden_after.shape == (1, 12, 4, 64)
    assert tracer.accumulator.selected_gates.shape == (1, 12, 4, 3, 64)
    assert len(tracer.accumulator.round_rows) == 4
    assert tracer.accumulator.result()["classes"]


def test_monitor_detects_working_set_and_enforces_limit(tmp_path: Path) -> None:
    code = (
        "import time\n"
        "payload = bytearray(64 * 1024 * 1024)\n"
        "for index in range(0, len(payload), 4096):\n"
        "    payload[index] = 1\n"
        "time.sleep(0.6)\n"
    )
    normal = MonitorSettings(
        max_wall_seconds=10.0,
        max_working_set_bytes=2 * 1024**3,
        interval_seconds=0.02,
        output_path=tmp_path / "normal.json",
    )
    assert run_monitored([sys.executable, "-c", code], normal, Path.cwd()) == 0
    normal_report = json.loads(normal.output_path.read_text(encoding="utf-8"))
    assert normal_report["status"] == "completed"
    assert normal_report["peak_process_tree_working_set_bytes"] > 48 * 1024**2
    limited = MonitorSettings(
        max_wall_seconds=10.0,
        max_working_set_bytes=32 * 1024**2,
        interval_seconds=0.02,
        output_path=tmp_path / "limited.json",
    )
    assert run_monitored([sys.executable, "-c", code], limited, Path.cwd()) != 0
    limited_report = json.loads(limited.output_path.read_text(encoding="utf-8"))
    assert limited_report["status"] == "memory_limit_exceeded"
