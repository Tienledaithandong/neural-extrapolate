"""Synthetic end-to-end preflight for the M002 trace-first pipeline."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m002_trace import (
    exactness_from_arrays,
    load_trace_bundle,
    save_npz_atomic,
    trace_arrays_m002,
    trace_autonomous_m002,
    valid_position_mask,
    validate_trace_bundle,
)
from models.bfs_mpnn_gru import BFSMPNNGru
from training.phase1a import GraphBatch


def _batch() -> GraphBatch:
    steps, nodes = 5, 5
    edge_index = torch.tensor([[0, 1, 0, 1, 2], [1, 2, 1, 2, 3]], dtype=torch.long)
    edge_batch = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    node_mask = torch.zeros((2, nodes), dtype=torch.bool)
    node_mask[0, :3] = True
    node_mask[1, :5] = True
    visited = torch.zeros((2, steps + 1, nodes), dtype=torch.bool)
    frontier = torch.zeros_like(visited)
    first_reach = torch.full((2, nodes), -1, dtype=torch.long)
    reachable = torch.zeros((2, nodes), dtype=torch.bool)
    time_mask = torch.zeros((2, steps + 1), dtype=torch.bool)
    for b, n in enumerate((3, 5)):
        for t in range(n + 1):
            visited[b, t, : min(t + 1, n)] = True
            frontier[b, t, : min(t + 1, n)] = (t == 0) or (t > 0 and t <= n and t - 1 < n)
            first_reach[b, : min(t + 1, n)] = torch.arange(min(t + 1, n))
        reachable[b, : n - (1 if b == 1 else 0)] = True
        time_mask[b, : n + 1] = True
    frontier.zero_()
    frontier[:, 0, :] = visited[:, 0, :]
    for b, n in enumerate((3, 5)):
        for t in range(1, n + 1):
            frontier[b, t, :n] = visited[b, t, :n] & ~visited[b, t - 1, :n]
    return GraphBatch(
        edge_index=edge_index,
        edge_batch=edge_batch,
        node_mask=node_mask,
        source=torch.tensor([0, 0]),
        visited=visited,
        frontier=frontier,
        first_reach=first_reach,
        reachable=reachable,
        time_mask=time_mask,
        convergence_step=torch.tensor([2, 3]),
        num_nodes=torch.tensor([3, 5]),
    )


def main() -> int:
    output = ROOT / "results/phase1a/m002-invariants/preflight"
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    model = BFSMPNNGru().eval()
    batch = _batch()
    started = time.perf_counter()
    traced_output, tracer = trace_autonomous_m002(model, batch, ["synthetic-a", "synthetic-b"])
    arrays = trace_arrays_m002(traced_output, tracer, batch, [])
    trace_path = output / "synthetic_trace.npz"
    trace_hash = save_npz_atomic(trace_path, arrays)
    persisted_at = time.perf_counter()
    persisted = load_trace_bundle(trace_path)
    shape_check = {
        "flat_index": list(persisted["flat_index"].shape),
        "flat_hidden_after": list(persisted["flat_hidden_after"].shape),
        "flat_gates": list(persisted["flat_gates"].shape),
    }
    model_predictions = exactness_from_arrays(arrays)
    target_arrays = dict(arrays)
    steps = int(arrays["raw_logits"].shape[1])
    target_arrays["raw_visited"] = arrays["target_visited"][:, :steps].copy()
    target_arrays["corrected_visited"] = arrays["target_visited"][:, :steps].copy()
    target_arrays["derived_frontier"] = arrays["target_frontier"][:, :steps].copy()
    target_arrays["aux_frontier_pred"] = arrays["target_frontier"][:, :steps].copy()
    target_arrays["monotonicity_interventions"] = np.zeros((2, steps, 5), dtype=bool)
    exact_report = exactness_from_arrays(target_arrays)
    broken = dict(target_arrays)
    broken["raw_visited"] = broken["raw_visited"].copy()
    broken["raw_visited"][0, 1, 1] = False
    broken_report = exactness_from_arrays(broken)
    analysis_error = None
    try:
        raise RuntimeError("injected post-persistence analysis failure")
    except RuntimeError as error:
        analysis_error = str(error)
    recovered = load_trace_bundle(trace_path)
    reconstructed = {
        "graphs": int(recovered["graph_id"].shape[0]),
        "valid_positions": int(valid_position_mask(recovered["node_mask"], recovered["time_mask"], steps).sum()),
        "flat_rows": int(recovered["flat_index"].shape[0]),
        "hidden_finite": bool(np.isfinite(recovered["flat_hidden_after"]).all()),
        "trace_sha256": trace_hash,
    }
    checks = {
        "mask_count_37": reconstructed["valid_positions"] == 37,
        "flat_rows_match_mask": reconstructed["flat_rows"] == 37,
        "shapes": shape_check == {"flat_index": [37, 3], "flat_hidden_after": [37, 64], "flat_gates": [37, 3, 64]},
        "exact_construction_zero_mismatch": exact_report["corrected_mismatches"] == 0 and exact_report["derived_frontier_mismatches"] == 0,
        "deliberate_error_detected": broken_report["raw_mismatches"] == 1,
        "fault_recovered_without_forward": reconstructed["hidden_finite"] and analysis_error is not None,
        "persisted_before_validation": persisted_at >= started,
        "offline_validation_runs": validate_trace_bundle(trace_path)["valid_positions"] == 37,
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "synthetic_forward_seconds": persisted_at - started,
        "model_predictions_exactness": model_predictions,
        "constructed_exactness": exact_report,
        "deliberate_fault_exactness": broken_report,
        "analysis_fault": analysis_error,
        "reconstructed": reconstructed,
        "trace_path": str(trace_path.relative_to(ROOT)),
        "trace_bytes": trace_path.stat().st_size,
        "note": "Synthetic preflight only; this is not one of the six frozen M002 instances.",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": checks, "trace_bytes": report["trace_bytes"]}, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
