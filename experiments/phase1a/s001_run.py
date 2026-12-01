"""Evaluate the frozen S001 development stress dataset without training."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.phase1a import protocol_sha256
from evaluation.phase1a_s001 import run_s001_campaign


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_default_dtype(torch.float32)
    protocol = json.loads(args.config.read_text(encoding="utf-8"))
    authorization = json.loads(args.authorization.read_text(encoding="utf-8"))
    checkpoints = {
        42: Path("results/phase1a/recovery-r001/checkpoint.pt"),
        43: Path("results/phase1a/recovery-r002/checkpoint.pt"),
        44: Path("results/phase1a/recovery-r003/checkpoint.pt"),
    }
    result = run_s001_campaign(
        protocol,
        protocol_sha256(args.config),
        authorization,
        dataset_dir=args.dataset,
        checkpoints=checkpoints,
        output_dir=args.output,
        device_name=args.device,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
