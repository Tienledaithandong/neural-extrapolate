"""Build the frozen Phase 0 pilot dataset without running the smoke gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import file_sha256, write_pilot_dataset
from data.generators import generate_pilot_instances, load_protocol

EXPECTED_PROTOCOL_SHA256 = "049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase0_protocol.json")
    parser.add_argument("--output", default="results/phase0/pilot")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output

    digest = file_sha256(config_path)
    if digest != EXPECTED_PROTOCOL_SHA256:
        parser.error(
            f"protocol hash {digest} does not match frozen hash "
            f"{EXPECTED_PROTOCOL_SHA256}"
        )
    protocol = load_protocol(config_path)
    if protocol["status"] != "frozen-before-execution":
        parser.error("protocol is not frozen")
    if protocol["authorization"]["training_authorized"]:
        parser.error("Phase 0 protocol unexpectedly authorizes training")

    instances = generate_pilot_instances(protocol)
    manifest = write_pilot_dataset(
        instances,
        output,
        protocol=protocol,
        protocol_sha256=digest,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "instances": manifest["counts"]["instances"],
                "content_sha256": manifest["content_sha256"],
                "files": manifest["files"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
