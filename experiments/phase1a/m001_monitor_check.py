"""Synthetic verification of the M001 resource monitor before formal tracing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m001_monitor import MonitorSettings, run_monitored


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    output = root / "results/phase1a/m001-invariants/monitor_check"
    output.mkdir(parents=True, exist_ok=True)
    allocate = (
        "import time\n"
        "payload = bytearray(256 * 1024 * 1024)\n"
        "for index in range(0, len(payload), 4096):\n"
        "    payload[index] = 1\n"
        "print(len(payload), flush=True)\n"
        "time.sleep(1.2)\n"
    )
    normal = MonitorSettings(
        max_wall_seconds=10.0,
        max_working_set_bytes=4 * 1024**3,
        interval_seconds=0.05,
        output_path=output / "normal.json",
    )
    normal_code = run_monitored([sys.executable, "-c", allocate], normal, root)
    normal_report = json.loads(normal.output_path.read_text(encoding="utf-8"))
    normal_ok = (
        normal_code == 0
        and normal_report["status"] == "completed"
        and normal_report["samples"] >= 5
        and normal_report["peak_process_tree_working_set_bytes"] >= 200 * 1024**2
        and normal_report["wall_seconds"] < 10.0
    )
    limited = MonitorSettings(
        max_wall_seconds=10.0,
        max_working_set_bytes=128 * 1024**2,
        interval_seconds=0.05,
        output_path=output / "memory_limit.json",
    )
    limited_code = run_monitored([sys.executable, "-c", allocate], limited, root)
    limited_report = json.loads(limited.output_path.read_text(encoding="utf-8"))
    limited_ok = limited_code != 0 and limited_report["status"] == "memory_limit_exceeded"
    summary = {
        "status": "PASS" if normal_ok and limited_ok else "FAIL",
        "normal_monitor_verified": normal_ok,
        "memory_limit_enforced": limited_ok,
        "normal": normal_report,
        "memory_limit": limited_report,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if normal_ok and limited_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
