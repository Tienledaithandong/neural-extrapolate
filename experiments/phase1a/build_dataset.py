"""Build a frozen Phase 1A dataset only with matching human authorization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.dataset import file_sha256
from data.phase1a import generate_dataset
from data.phase1a_constructive import MILESTONES, load_prior_structures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--milestone", choices=tuple(MILESTONES), default="D3")
    parser.add_argument(
        "--prior-input",
        action="append",
        default=[],
        help="accepted inputs.npz whose structures must remain globally unique",
    )
    parser.add_argument("--generated-at", default="2026-11-30T00:00:00Z")
    args = parser.parse_args()
    protocol_path = Path(args.config)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    authorization = json.loads(Path(args.authorization).read_text(encoding="utf-8"))
    prior = tuple(
        graph
        for path in args.prior_input
        for graph in load_prior_structures(path)
    )
    bundle = generate_dataset(
        protocol,
        args.output,
        protocol_hash=file_sha256(protocol_path),
        authorization=authorization,
        generated_at=args.generated_at,
        write=True,
        milestone=args.milestone,
        prior_structures=prior,
    )
    print(
        json.dumps(
            {
                "status": "built",
                "milestone": bundle.manifest.get("milestone", args.milestone),
                "graphs": len(bundle.instances),
                "content_sha256": bundle.manifest["content_sha256"],
                "ood_generated": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
