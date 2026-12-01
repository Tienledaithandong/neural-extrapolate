"""Execute one authorized M002 trace seed: persist first, validate offline."""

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
    build_selected_batch,
    load_frozen_checkpoint,
    load_json,
    sha256_file,
    weight_report,
)
from analysis.m002_trace import (
    M001_SELECTED,
    save_npz_atomic,
    trace_arrays_m002,
    trace_autonomous_m002,
    validate_trace_bundle,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)


def _require_clean_frozen_source(auth: dict[str, Any], protocol_path: Path) -> None:
    source = str(auth["source_commit"])
    head = _git("rev-parse", "HEAD").stdout.strip()
    if not head:
        raise RuntimeError("cannot resolve HEAD")
    if _git("merge-base", "--is-ancestor", source, head).returncode != 0:
        raise RuntimeError("M002 authorization source commit is not an ancestor of HEAD")
    guard_paths = ["src", "experiments", "tests", str(protocol_path.relative_to(ROOT))]
    if _git("diff", "--quiet", source, head, "--", *guard_paths).returncode != 0:
        raise RuntimeError("M002 guarded source differs from the authorized source commit")
    if _git("status", "--porcelain", "--untracked-files=all").stdout.strip():
        raise RuntimeError("working tree is not clean before M002 execution")


def _validate_authorization(auth_path: Path, protocol_path: Path, seed: int, output: Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    auth = load_json(auth_path)
    protocol = load_json(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if auth.get("protocol_sha256") != protocol_hash:
        raise RuntimeError("authorization does not bind the M002 protocol")
    if auth.get("authorization_id") != protocol.get("authorization_id"):
        raise RuntimeError("wrong authorization id")
    if not auth.get("human_approved") or not auth.get("execution_approval_recorded"):
        raise RuntimeError("explicit human execution approval is absent")
    if auth.get("scientific_status") != "development_only_mechanistic_investigation":
        raise RuntimeError("authorization has wrong scientific status")
    execution = auth["execution"]
    if execution.get("seeds") != [43, 44] or int(execution["instances_per_seed"]) != 6:
        raise RuntimeError("authorization does not target exactly M002 seeds 43 and 44")
    if seed not in execution["seeds"]:
        raise RuntimeError("seed is not authorized")
    budget = auth["budget"]
    if int(budget["new_autonomous_graph_rollouts"]) != 12 or int(budget["model_forward_calls"]) != 2:
        raise RuntimeError("authorization budget differs from M002")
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
    for key in ("max_command_wall_seconds", "max_monitored_process_tree_working_set_bytes", "monitor_interval_milliseconds"):
        if int(resources[key]) != int(protocol_resources[key]):
            raise RuntimeError(f"authorization resource limit differs: {key}")
    if auth.get("output_directory") != "results/phase1a/m002-invariants/primary":
        raise RuntimeError("authorization output directory differs from protocol")
    if output.exists():
        raise RuntimeError("M002 output directory already exists; no rerun is permitted")
    _require_clean_frozen_source(auth, protocol_path)
    return auth, protocol, sha256_file(auth_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/phase1a/m002_invariants_v0.1.0.json")
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase1a/m002-invariants/primary")
    args = parser.parse_args()
    seed = int(args.seed)
    output_root = args.output_dir.resolve()
    output = output_root / f"seed-{seed}"
    auth, protocol, auth_hash = _validate_authorization(args.authorization, args.protocol, seed, output)
    protocol_hash = sha256_file(args.protocol)
    output.mkdir(parents=True)
    status_path = output / "status.json"
    started = _utc_now()
    counters = {
        "new_autonomous_graph_rollouts": 6,
        "batched_rollout_calls": 1,
        "recurrent_model_forward_rounds": 256,
        "instance_rounds": 6 * 256,
        "oracle_graph_rollouts": 0,
        "permutation_rollouts": 0,
        "repeat_inference": 0,
        "optimizer_steps": 0,
        "new_graphs": 0,
        "predictor_fits": 0,
        "learned_probe_fits": 0,
        "gpu_experiments": 0,
        "ood_accesses": 0,
    }
    _write_json(status_path, {
        "status": "CHARGED_BEFORE_INFERENCE",
        "seed": seed,
        "started_at_utc": started,
        "authorization_sha256": auth_hash,
        "protocol_sha256": protocol_hash,
        "counters": counters,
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
    output_t, tracer = trace_autonomous_m002(model, batch, list(M001_SELECTED))
    forward_seconds = time.monotonic() - forward_started
    arrays = trace_arrays_m002(output_t, tracer, batch, selected)
    trace_path = output / "trace.npz"
    trace_hash = save_npz_atomic(trace_path, arrays)
    meta = {
        "status": "RAW_PERSISTED_BEFORE_VALIDATION",
        "seed": seed,
        "forward_seconds": forward_seconds,
        "checkpoint_sha256": checkpoint_hash,
        "protocol_sha256": protocol_hash,
        "authorization_sha256": auth_hash,
        "trace_sha256": trace_hash,
        "trace_bytes": trace_path.stat().st_size,
        "array_shapes": {name: list(value.shape) for name, value in arrays.items() if isinstance(value, np.ndarray) and value.dtype != object},
        "array_dtypes": {name: str(value.dtype) for name, value in arrays.items() if isinstance(value, np.ndarray) and value.dtype != object},
        "valid_positions": int(arrays["flat_index"].shape[0]),
        "time_index": "round index 0..T-1; t=0 is initial feedback; labels are features at t; flat_index columns are (graph, round, local_node)",
        "counters": counters,
    }
    _write_json(output / "trace_meta.json", meta)
    _write_json(status_path, {
        "status": "RAW_PERSISTED",
        "seed": seed,
        "trace_sha256": trace_hash,
        "counters": counters,
    })
    exactness = validate_trace_bundle(trace_path)
    _write_json(output / "exactness.json", exactness)
    if any(int(exactness[key]) for key in ("raw_mismatches", "corrected_mismatches", "derived_frontier_mismatches", "monotonicity_interventions")):
        _write_json(status_path, {"status": "EXACTNESS_FAILED", "seed": seed, "exactness": exactness})
        return 2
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
        "protocol_sha256": protocol_hash,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_step": 2500,
        "graph_spec": graph_spec,
        "model_parameters": 42_498,
        "forward_seconds": forward_seconds,
        "gate_reconstruction_max_abs_error": float(tracer.result()["gate_error_max"]),
        "selected_nodes": tracer.selected_nodes.tolist(),
        "selected_mask": tracer.selected_mask.tolist(),
        "exactness": exactness,
        "raw_trace": {"path": "trace.npz", "sha256": trace_hash, "bytes": trace_path.stat().st_size},
        "counters": counters,
    }
    _write_json(output / "summary.json", summary)
    _write_json(status_path, {"status": "COMPLETE", "seed": seed, "finished_at_utc": summary["finished_at_utc"], "summary": str(output / "summary.json")})
    print(json.dumps({"status": "COMPLETE", "seed": seed, "trace": str(trace_path), "exactness": exactness}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
