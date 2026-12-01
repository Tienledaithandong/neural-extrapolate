"""Run one M001 child command under the verified process-tree monitor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m001_monitor import MonitorSettings, run_monitored


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor-out", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=float, default=300.0)
    parser.add_argument("--max-working-set-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--interval-seconds", type=float, default=0.05)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a child command is required")
    settings = MonitorSettings(
        max_wall_seconds=args.max_wall_seconds,
        max_working_set_bytes=args.max_working_set_bytes,
        interval_seconds=args.interval_seconds,
        output_path=args.monitor_out,
    )
    return run_monitored(command, settings, ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
