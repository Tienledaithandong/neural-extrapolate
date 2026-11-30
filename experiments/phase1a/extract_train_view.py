"""Extract a verified D1 training-only view without loading neural code."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.dataset import file_sha256
from data.phase1a_train_view import extract_train_view


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-parent-content-sha256", required=True)
    parser.add_argument("--expected-parent-manifest-sha256", required=True)
    parser.add_argument("--expected-train-content-sha256", required=True)
    args = parser.parse_args()
    manifest = extract_train_view(
        args.parent,
        args.output,
        protocol_sha256=file_sha256(args.config),
        expected_parent_content_sha256=args.expected_parent_content_sha256,
        expected_parent_manifest_sha256=args.expected_parent_manifest_sha256,
        expected_train_content_sha256=args.expected_train_content_sha256,
    )
    print(
        json.dumps(
            {
                "content_sha256": manifest["content_sha256"],
                "manifest_file_sha256": file_sha256(args.output / "manifest.json"),
                "output": str(args.output),
                "role_counts": manifest["role_counts"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
