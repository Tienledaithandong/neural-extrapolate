"""Build the frozen S001 development stress dataset once."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.phase1a import protocol_sha256
from data.s001_stress import write_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = write_dataset(args.output, protocol_sha256(args.config))
    print(json.dumps({
        "content_sha256": manifest["content_sha256"],
        "counts": manifest["counts"],
        "files": manifest["files"],
        "rooted_order_sha256": manifest["rooted_order_sha256"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
