"""Execute one authorized M001 trace seed without training or oracle access."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m001_trace import (
    M001_SELECTED,
    build_selected_batch,
    load_frozen_checkpoint,
    load_json,
    sha256_file,
    trace_arrays,
    trace_autonomous,
    weight_report,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)


def _require_clean_frozen_source(auth: dict[str, Any]) -> None:
    source = str(auth["source_commit"])
    head = _git("rev-parse", "HEAD").stdout.strip()
    if not head:
        raise RuntimeError("cannot resolve HEAD")
    ancestor = _git("merge-base", "--is-ancestor", source, head)
    if ancestor.returncode != 0:
        raise RuntimeError("M001 authorization source commit is not an ancestor of HEAD")
    guard_paths = ["src", "experiments", "tests", "configs/phase1a/m001_invariants_v0.1.0.json"]
    diff = _git("diff", "--quiet", source, head, "--", *guard_paths)
    if diff.returncode != 0:
        raise RuntimeError("M001 guarded source differs from the authorized source commit")
    status = _git("status", "--porcelain", "--untracked-files=all")
    if status.stdout.strip():
        raise RuntimeError("working tree is not clean before M001 execution")


def _validate_authorization(root: Path, auth_path: Path, protocol_path: Path, seed: int, output: Path) -> tuple[dict[str, Any], str]:
    auth = load_json(auth_path)
    protocol = load_json(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if auth.get("protocol_sha256") != protocol_hash:
        raise RuntimeError("authorization does not bind the frozen M001 protocol")
    if auth.get("authorization_id") != "phase1a-m001-invariants-v0.1.0":
        raise RuntimeError("wrong authorization id")
    if not auth.get("human_approved") or not auth.get("execution_approval_recorded"):
        raise RuntimeError("explicit human execution approval is absent")
    if auth.get("scientific_status") != "development_only_mechanistic_investigation":
        raise RuntimeError("authorization has wrong scientific status")
    if auth.get("prohibited_actions") is None:
        raise RuntimeError("authorization does not record prohibited actions")
    execution = auth["execution"]
    if execution["seeds"] != [42, 43, 44] or int(execution["instances_per_seed"]) != 6:
        raise RuntimeError("authorization execution plan differs from M001")
    if seed not in execution["seeds"]:
        raise RuntimeError("seed is not authorized")
    budget = auth["budget"]
    if int(budget["new_autonomous_graph_rollouts"]) != 18 or int(budget["model_forward_calls"]) != 3:
        raise RuntimeError("authorization budget differs from M001")
    for key in ("oracle_graph_rollouts", "permutation_rollouts", "repeat_inference", "optimizer_steps", "new_graphs", "predictor_fits", "learned_probe_fits", "gpu_experiments", "ood_accesses"):
        if int(budget[key]) != 0:
            raise RuntimeError(f"authorization allows prohibited {key}")
    if auth["checkpoints"].get(str(seed)) != protocol["frozen_identities"]["checkpoints"][str(seed)]:
        raise RuntimeError("authorization checkpoint identity differs from protocol")
    if auth["instances"] != protocol["instances"]:
        raise RuntimeError("authorization instances differ from protocol")
    if auth["dataset"] != protocol["frozen_identities"]:
        raise RuntimeError("authorization dataset identities differ from protocol")
    resources = auth["resource_limits"]
    protocol_resources = protocol["resource_limits"]
    if int(resources["max_command_wall_seconds"]) != int(protocol_resources["max_command_wall_seconds"]):
        raise RuntimeError("authorization wall limit differs from protocol")
    if int(resources["max_monitored_process_tree_working_set_bytes"]) != int(protocol_resources["max_monitored_process_tree_working_set_bytes"]):
        raise RuntimeError("authorization memory limit differs from protocol")
    if int(resources["monitor_interval_milliseconds"]) != int(protocol_resources["monitor_interval_milliseconds"]):
        raise RuntimeError("authorization monitor interval differs from protocol")
    if auth.get("output_directory") != "results/phase1a/m001-invariants/primary":
        raise RuntimeError("authorization output directory differs from protocol")
    if output.exists():
        raise RuntimeError("M001 output directory already exists; no rerun is permitted")
    _require_clean_frozen_source(auth)
    return auth, sha256_file(auth_path)


def _exactness(output: Any, batch: Any, graph_ids: list[str]) -> dict[str, Any]:
    steps = int(output.raw_logits.size(1))
    valid = (batch.node_mask[:, None, :] & batch.time_mask[:, None, :steps]).numpy()
    target_v = batch.visited[:, :steps].numpy()
    target_f = batch.frontier[:, :steps].numpy()
    raw = output.raw_visited.numpy()
    corrected = output.corrected_visited.numpy()
    derived = output.derived_frontier.numpy()
    aux = output.aux_frontier_pred.numpy()
    interventions = output.monotonicity_interventions.numpy()
    per_graph = []
    for index, graph_id in enumerate(graph_ids):
        mask = valid[index]
        per_graph.append({
            "graph_id": graph_id,
            "raw_mismatches": int(np.count_nonzero(raw[index][mask] != target_v[index][mask])),
            "corrected_mismatches": int(np.count_nonzero(corrected[index][mask] != target_v[index][mask])),
            "derived_frontier_mismatches": int(np.count_nonzero(derived[index][mask] != target_f[index][mask])),
            "auxiliary_mismatches": int(np.count_nonzero(aux[index][mask] != target_f[index][mask])),
            "monotonicity_interventions": int(np.count_nonzero(interventions[index][mask])),
            "valid_positions": int(np.count_nonzero(mask)),
        })
    return {
        "valid_positions": int(valid.sum()),
        "raw_mismatches": int(np.count_nonzero(raw[valid] != target_v[valid])),
        "corrected_mismatches": int(np.count_nonzero(corrected[valid] != target_v[valid])),
        "derived_frontier_mismatches": int(np.count_nonzero(derived[valid] != target_f[valid])),
        "auxiliary_mismatches": int(np.count_nonzero(aux[valid] != target_f[valid])),
        "monotonicity_interventions": int(np.count_nonzero(interventions[valid])),
        "per_graph": per_graph,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/phase1a/m001_invariants_v0.1.0.json")
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase1a/m001-invariants/primary")
    args = parser.parse_args()
    seed = int(args.seed)
    output_root = args.output_dir.resolve()
    output = output_root / f"seed-{seed}"
    auth, auth_hash = _validate_authorization(ROOT, args.authorization, args.protocol, seed, output)
    protocol = load_json(args.protocol)
    output.mkdir(parents=True)
    status_path = output / "status.json"
    started = _utc_now()
    _write_json(status_path, {
        "status": "RUNNING",
        "seed": seed,
        "started_at_utc": started,
        "authorization_sha256": auth_hash,
        "protocol_sha256": sha256_file(args.protocol),
        "counters": {"new_autonomous_graph_rollouts": 0, "model_forward_calls": 0, "oracle_graph_rollouts": 0, "optimizer_steps": 0},
    })
    torch.set_num_threads(int(auth["execution"]["cpu_math_threads"]))
    torch.set_num_interop_threads(1)
    batch, selected, graph_spec = build_selected_batch(ROOT, protocol)
    checkpoint_path = ROOT / f"results/phase1a/recovery-r00{seed - 41}/checkpoint.pt"
    checkpoint_hash = sha256_file(checkpoint_path)
    if checkpoint_hash != auth["checkpoints"][str(seed)]:
        raise RuntimeError("checkpoint file hash differs from authorization")
    model = load_frozen_checkpoint(
        checkpoint_path,
        seed,
        str(protocol["frozen_identities"]["recovery_protocol_sha256"]),
        str(protocol["frozen_identities"]["training_view_manifest_sha256"]),
    )
    model.requires_grad_(False)
    forward_started = time.monotonic()
    output_t, tracer = trace_autonomous(model, batch, list(M001_SELECTED))
    forward_seconds = time.monotonic() - forward_started
    exactness = _exactness(output_t, batch, list(M001_SELECTED))
    if exactness["corrected_mismatches"] or exactness["raw_mismatches"] or exactness["derived_frontier_mismatches"] or exactness["monotonicity_interventions"]:
        raise RuntimeError(f"formal trace is not graph-exact: {json.dumps(exactness, sort_keys=True)}")
    if tracer.result()["gate_error_max"] > 1e-6:
        raise RuntimeError("manual GRU reconstruction exceeds tolerance")
    arrays = trace_arrays(output_t, tracer, batch, selected)
    np.savez_compressed(output / "trace.npz", **arrays)
    stats = tracer.accumulator.result()
    _write_json(output / "hidden_stats.json", stats)
    weights = weight_report(model)
    _write_json(output / "weights.json", weights)
    summary = {
        "status": "COMPLETE",
        "seed": seed,
        "started_at_utc": started,
        "finished_at_utc": _utc_now(),
        "authorization_sha256": auth_hash,
        "protocol_sha256": sha256_file(args.protocol),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_step": 2500,
        "graph_spec": graph_spec,
        "model_parameters": 42_498,
        "forward_seconds": forward_seconds,
        "gate_reconstruction_max_abs_error": float(tracer.result()["gate_error_max"]),
        "selected_nodes": tracer.selected_nodes.tolist(),
        "selected_mask": tracer.selected_mask.tolist(),
        "exactness": exactness,
        "counters": {
            "new_autonomous_graph_rollouts": 6,
            "model_forward_calls": 1,
            "oracle_graph_rollouts": 0,
            "permutation_rollouts": 0,
            "repeat_inference": 0,
            "optimizer_steps": 0,
            "new_graphs": 0,
            "predictor_fits": 0,
            "learned_probe_fits": 0,
            "gpu_experiments": 0,
            "ood_accesses": 0,
        },
        "outputs": {"trace_npz": sha256_file(output / "trace.npz"), "hidden_stats_json": sha256_file(output / "hidden_stats.json"), "weights_json": sha256_file(output / "weights.json")},
    }
    _write_json(output / "summary.json", summary)
    _write_json(status_path, {"status": "COMPLETE", "seed": seed, "finished_at_utc": summary["finished_at_utc"], "summary": str(output / "summary.json")})
    print(json.dumps({"status": "COMPLETE", "seed": seed, "summary": str(output / "summary.json")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
