"""Run M004 under the fail-closed M001 resource monitor.

The preflight proves the monitor can measure a child process before the real
offline audit starts.  The real audit is CPU-only and reads persisted artifacts.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m001_monitor import MonitorSettings, run_monitored

OUT = ROOT / "results/phase1a/m004-invariants/monitor"
MAX_WALL_SECONDS = 1800.0
MAX_WORKING_SET_BYTES = 4 * 1024**3


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    preflight = MonitorSettings(
        max_wall_seconds=60.0,
        max_working_set_bytes=512 * 1024**2,
        interval_seconds=0.05,
        output_path=OUT / "preflight.json",
    )
    preflight_status = run_monitored(
        [sys.executable, "-c", "import numpy; print('monitor-preflight-ok')"],
        preflight,
        ROOT,
    )
    if preflight_status != 0:
        print("monitor preflight failed; refusing M004 compute", file=sys.stderr)
        return 1
    actual = MonitorSettings(
        max_wall_seconds=MAX_WALL_SECONDS,
        max_working_set_bytes=MAX_WORKING_SET_BYTES,
        interval_seconds=0.25,
        output_path=OUT / "run.json",
    )
    status = run_monitored(
        [sys.executable, "-B", "experiments/phase1a/m004_refine.py"],
        actual,
        ROOT,
    )
    if status != 0:
        print("M004 monitored compute failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
