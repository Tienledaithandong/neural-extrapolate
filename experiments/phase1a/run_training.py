"""Run one authorized Phase 1A training stage.

The runner validates the authorization and protocol hash before loading target
arrays or constructing an optimizer. No run is performed by importing this
module.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.dataset import file_sha256
from training.phase1a import (
    Phase1ADataset,
    TrainingAuthorizationError,
    train,
    validate_training_authorization,
)


def _configure_recovery_cpu(
    protocol: dict[str, object], device: str
) -> dict[str, object] | None:
    training = protocol["training"]
    assert isinstance(training, dict)
    if not bool(training.get("fixed_budget", False)):
        return None
    if device != "cpu":
        raise RuntimeError("fixed-budget recovery runs must use CPU")
    expected = int(training["cpu_math_threads"])
    environment = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if environment[name] != str(expected):
            raise RuntimeError(f"{name} must be exactly {expected} for recovery runs")
    if environment["CUDA_VISIBLE_DEVICES"] != "-1":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be -1 for recovery runs")
    if torch.get_num_threads() != expected:
        torch.set_num_threads(expected)
    if torch.get_num_interop_threads() != expected:
        torch.set_num_interop_threads(expected)
    if torch.get_num_threads() != expected or torch.get_num_interop_threads() != expected:
        raise RuntimeError("effective PyTorch CPU thread settings are not exactly eight")
    return {
        **environment,
        "torch_intra_op_threads": torch.get_num_threads(),
        "torch_inter_op_threads": torch.get_num_interop_threads(),
        "torch_version": torch.__version__,
        "python_version": sys.version,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=("tiny-overfit", "main"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    protocol_path = Path(args.config)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_hash = file_sha256(protocol_path)
    authorization = json.loads(Path(args.authorization).read_text(encoding="utf-8"))
    execution_environment = _configure_recovery_cpu(protocol, args.device)
    if args.stage == "main":
        if args.device.split(":", 1)[0] == "cuda" and authorization.get("gpu_authorized") is not True:
            raise TrainingAuthorizationError("GPU use is not authorized")
        dataset = Phase1ADataset.load_training_view(
            args.dataset, protocol=protocol, protocol_sha256=protocol_hash,
            authorization=authorization, seed=args.seed,
        )
    else:
        validate_training_authorization(
            protocol, protocol_hash, authorization, stage=args.stage, seed=args.seed
        )
        manifest_path = Path(args.dataset) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_dataset_hash = authorization.get("dataset_manifest_sha256")
        if expected_dataset_hash is not None and manifest.get("content_sha256") != expected_dataset_hash:
            raise TrainingAuthorizationError("authorization dataset hash does not match")
        dataset = Phase1ADataset.load(args.dataset, protocol_sha256=protocol_hash)
    if execution_environment is None:
        result = train(
            protocol,
            protocol_hash,
            dataset,
            authorization,
            stage=args.stage,
            seed=args.seed,
            device_name=args.device,
            output_dir=args.output,
        )
    else:
        result = train(
            protocol,
            protocol_hash,
            dataset,
            authorization,
            stage=args.stage,
            seed=args.seed,
            device_name=args.device,
            output_dir=args.output,
            execution_environment=execution_environment,
        )
    if execution_environment is not None:
        run_manifest = json.loads(
            (Path(args.output) / "run_manifest.json").read_text(encoding="utf-8")
        )
        if (
            run_manifest.get("status") != "completed"
            or int(run_manifest.get("steps", -1)) != result.steps
            or run_manifest.get("checkpoint_step") != result.checkpoint_step
        ):
            raise RuntimeError("training did not record a successful fixed-budget completion")
    print(
        json.dumps(
            {
                "stage": result.stage,
                "seed": result.seed,
                "steps": result.steps,
                "checkpoint_step": getattr(result, "checkpoint_step", result.steps),
                "best_internal_tune_first_reach": result.best_internal_tune_first_reach,
                "elapsed_seconds": result.elapsed_seconds,
                "max_cuda_allocated_bytes": result.max_cuda_allocated_bytes,
                "execution_environment": execution_environment or {},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
