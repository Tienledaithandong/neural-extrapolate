"""Run independent symbolic verification for the frozen S001 dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from analysis.s001_verify import verify_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    historical = [
        Path("data/phase1a/v0.4.1-d0"),
        Path("data/phase1a/v0.4.1-d1"),
        Path("data/phase1a/v0.4.1-d2"),
    ]
    report = verify_dataset(args.dataset, historical)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "mismatch_total": report["mismatch_total"],
        "overlap": {
            "structures": report["overlap"]["exact_structure_count"],
            "instances": report["overlap"]["exact_instance_count"],
            "isomorphic": report["overlap"]["isomorphic_count"],
        },
    }, sort_keys=True))
    if report["status"] != "S001_CHECKS_PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
