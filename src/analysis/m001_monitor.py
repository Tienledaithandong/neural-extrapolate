"""Fail-closed process-tree resource monitor for M001 execution."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass(frozen=True)
class MonitorSettings:
    max_wall_seconds: float
    max_working_set_bytes: int
    interval_seconds: float
    output_path: Path


def _tree(pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def _working_set(pid: int) -> int:
    total = 0
    for process in _tree(pid):
        try:
            total += int(process.memory_info().rss)
        except psutil.Error:
            continue
    return total


def _terminate(pid: int) -> None:
    for process in reversed(_tree(pid)):
        try:
            process.terminate()
        except psutil.Error:
            pass
    try:
        psutil.Process(pid).wait(timeout=5.0)
    except psutil.Error:
        for process in reversed(_tree(pid)):
            try:
                process.kill()
            except psutil.Error:
                pass


def run_monitored(command: Sequence[str], settings: MonitorSettings, cwd: Path) -> int:
    """Run a child command and enforce wall and process-tree working-set limits."""
    settings.output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    peak = 0
    samples = 0
    status = "monitor_error"
    detail = ""
    exit_code: int | None = None
    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(list(command), cwd=cwd)
        while True:
            current = _working_set(process.pid)
            peak = max(peak, current)
            samples += 1
            elapsed = time.monotonic() - started
            if current > settings.max_working_set_bytes:
                status = "memory_limit_exceeded"
                detail = f"working set {current} exceeded {settings.max_working_set_bytes}"
                _terminate(process.pid)
                break
            if elapsed > settings.max_wall_seconds:
                status = "wall_limit_exceeded"
                detail = f"wall {elapsed:.3f}s exceeded {settings.max_wall_seconds:.3f}s"
                _terminate(process.pid)
                break
            if process.poll() is not None:
                status = "completed" if process.returncode == 0 else "child_failed"
                detail = f"child exit code {process.returncode}"
                break
            time.sleep(settings.interval_seconds)
        if process.poll() is None:
            try:
                exit_code = process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _terminate(process.pid)
                exit_code = process.wait(timeout=5.0)
        else:
            exit_code = process.returncode
    except Exception as error:  # noqa: BLE001 - monitor must report any failure as fail closed
        status = "monitor_error"
        detail = f"{type(error).__name__}: {error}"
        if process is not None:
            _terminate(process.pid)
    finally:
        elapsed = time.monotonic() - started
        final_peak = max(peak, _working_set(process.pid) if process is not None else 0)
        report: dict[str, Any] = {
            "status": status,
            "exit_code": exit_code,
            "wall_seconds": elapsed,
            "peak_process_tree_working_set_bytes": final_peak,
            "max_wall_seconds": settings.max_wall_seconds,
            "max_working_set_bytes": settings.max_working_set_bytes,
            "sample_interval_seconds": settings.interval_seconds,
            "samples": samples,
            "detail": detail,
            "command": list(command),
        }
        settings.output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if status != "completed":
        return 1
    return 0 if exit_code == 0 else 1

# === PART2 ===
