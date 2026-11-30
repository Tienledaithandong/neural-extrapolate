"""Build a frozen Phase 1A dataset only with matching human authorization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.dataset import file_sha256
from data.phase1a import generate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--generated-at", default="2026-11-30T00:00:00Z")
    args = parser.parse_args()
    protocol_path = Path(args.config)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    authorization = json.loads(Path(args.authorization).read_text(encoding="utf-8"))
    bundle = generate_dataset(
        protocol,
        args.output,
        protocol_hash=file_sha256(protocol_path),
        authorization=authorization,
        generated_at=args.generated_at,
        write=True,
    )
    print(
        json.dumps(
            {
                "status": "built",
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
