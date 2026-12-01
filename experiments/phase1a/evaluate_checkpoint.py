from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.phase1a import protocol_sha256
from evaluation.phase1a_checkpoint import (
    DIAGNOSTIC_SPLIT,
    assemble_diagnostic_campaign,
    run_diagnostic_campaign,
    run_evaluation,
    write_result,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, action="append")
    parser.add_argument("--seed", required=True, type=int, action="append")
    parser.add_argument(
        "--split", default="validation_iid", choices=("tiny", "validation_iid", DIAGNOSTIC_SPLIT)
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--assemble-diagnostic":
        print(json.dumps(assemble_diagnostic_campaign(sys.argv[2]), sort_keys=True))
        return
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    protocol = cast(dict[str, Any], json.loads(args.config.read_text(encoding="utf-8")))
    authorization = cast(
        dict[str, Any], json.loads(args.authorization.read_text(encoding="utf-8"))
    )
    if args.split == DIAGNOSTIC_SPLIT:
        if len(args.seed) != 3 or len(set(args.seed)) != 3 or len(args.checkpoint) != 3:
            raise ValueError("diagnostic evaluation requires three distinct seed/checkpoint pairs")
        result = run_diagnostic_campaign(
            protocol, protocol_sha256(args.config), authorization,
            dataset_dir=args.dataset, checkpoints=dict(zip(args.seed, args.checkpoint, strict=True)),
            output_dir=args.output, device_name=args.device,
        )
        print(json.dumps(result, sort_keys=True))
        return
    if len(args.seed) != 1 or len(args.checkpoint) != 1:
        raise ValueError("this split requires one seed/checkpoint pair")
    evaluation = run_evaluation(
        protocol,
        protocol_sha256(args.config),
        authorization,
        dataset_dir=args.dataset,
        checkpoint_path=args.checkpoint[0],
        split=args.split,
        seed=args.seed[0],
        device_name=args.device,
    )
    write_result(evaluation, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
