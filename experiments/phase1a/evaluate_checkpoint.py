from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from data.phase1a import protocol_sha256
from evaluation.phase1a_checkpoint import run_evaluation, write_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--split", default="validation_iid", choices=("tiny", "validation_iid")
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    protocol = cast(dict[str, Any], json.loads(args.config.read_text(encoding="utf-8")))
    authorization = cast(
        dict[str, Any], json.loads(args.authorization.read_text(encoding="utf-8"))
    )
    result = run_evaluation(
        protocol,
        protocol_sha256(args.config),
        authorization,
        dataset_dir=args.dataset,
        checkpoint_path=args.checkpoint,
        split=args.split,
        seed=args.seed,
        device_name=args.device,
    )
    write_result(result, args.output)
    print(args.output)


if __name__ == "__main__":
    main()