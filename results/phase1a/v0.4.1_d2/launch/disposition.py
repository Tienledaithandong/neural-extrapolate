"""Dispose the preserved held-out execution deviation without rewriting it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[4]
EVAL = ROOT / "results" / "phase1a" / "recovery_evaluation"
AUTH = ROOT / "authorization" / "phase1a_recovery_heldout_v0.5.0.json"
OUT = ROOT / "results" / "phase1a" / "v0.4.1_d2" / "execution_deviation_disposition.json"


def _load(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    auth = _load(AUTH)
    attempts = _load(EVAL / "failed_attempts.json")["attempts"]
    summary = _load(EVAL / "heldout_summary.json")
    counters = summary["counters"]
    limit = int(auth["max_checkpoint_graph_evaluations"])
    primary = int(counters["primary_checkpoint_graph_evaluations"])
    failed = int(counters["failed_attempt_checkpoint_graph_passes"])
    total = int(counters["total_checkpoint_graph_forward_passes_including_failed_attempt"])
    if (primary, failed, total) != (360, 120, 480):
        raise SystemExit("unexpected held-out evaluation counters")
    if len(attempts) != 1 or attempts[0]["attempt"] != 1:
        raise SystemExit("unexpected failed-attempt record")
    if attempts[0]["metrics_observed"] or attempts[0]["result_written"] or attempts[0]["arrays_written"]:
        raise SystemExit("failed attempt unexpectedly exposed metrics or artifacts")
    if attempts[0]["used_for_selection"]:
        raise SystemExit("failed attempt was used for selection")
    payload = {
        "status": "EXECUTION_AUTHORIZATION_LIMIT_EXCEEDED_PRESERVED",
        "authorization": {
            "path": "authorization/phase1a_recovery_heldout_v0.5.0.json",
            "sha256": _sha(AUTH),
            "authorization_id": auth["authorization_id"],
            "max_checkpoint_graph_evaluations": limit,
            "authorized_evaluation_runs": int(auth["authorized_evaluation_runs"]),
            "approved_seeds": auth["approved_seeds"],
            "approved_split": auth["approved_splits"],
        },
        "accounting": {
            "primary_successful_evaluations": primary,
            "failed_attempt_physical_passes": failed,
            "total_physical_checkpoint_graph_passes": total,
            "hard_limit": limit,
            "hard_limit_exceeded_by": total - limit,
            "hard_limit_met": total <= limit,
            "successful_evaluation_runs": 3,
            "failed_engineering_attempts": 1,
        },
        "failed_attempt": {
            "experiment": attempts[0]["experiment"],
            "seed": attempts[0]["seed"],
            "split": attempts[0]["split"],
            "graphs": attempts[0]["graphs"],
            "stage": attempts[0]["stage"],
            "error_type": attempts[0]["error_type"],
            "error_message": attempts[0]["error_message"],
            "metrics_observed": False,
            "result_written": False,
            "arrays_written": False,
            "used_for_selection": False,
            "optimizer_steps": 0,
            "checkpoint_bytes_changed": False,
        },
        "scientific_effect": {
            "measured_recovery_G6": "PASS 3/3 seeds; each 1.000000 balanced accuracy",
            "measured_recovery_G7": "PASS 3/3 seeds; each 120/120 graph-exact",
            "primary_results_dependent_on_failed_attempt": False,
            "reason": (
                "The failed R001 attempt performed one 120-graph forward pass and then "
                "raised during intervention-mask assembly, before any metric was observed, "
                "serialized, or used for checkpoint/seed/threshold/split selection. Attempt 2 "
                "is the sole primary R001 result. The 1.0 values are therefore reported as "
                "measured, not as execution-compliant."
            ),
        },
        "compliance_verdict": {
            "held_out_execution": "FAIL",
            "reason": (
                "The literal authorization cap was 360 checkpoint-graph evaluations. ",
                "The preserved failed attempt added 120 physical passes, for 480 total. ",
                "No provision in the authorization permitted a retry or additional budget."
            ),
            "concealment": "none; the overrun is disclosed here and in HELDOUT_REPORT.md",
            "historical_authorization_rewritten": False,
            "additional_heldout_evaluation_authorized": False,
        },
        "d2_progression": {
            "blocks_d2": False,
            "basis": (
                "The overrun is a disclosed execution-compliance defect in a completed, "
                "non-training held-out evaluation. It does not alter D0/D1 bytes, the frozen "
                "v0.4.1 protocol, the D2 construction inputs, or the separately granted D2 "
                "conditional GO. D2 proceeds under a fresh authorization and does not declare "
                "Phase 1A campaign PASS."
            ),
        },
        "evidence": {
            "failed_attempts_sha256": _sha(EVAL / "failed_attempts.json"),
            "heldout_summary_sha256": _sha(EVAL / "heldout_summary.json"),
            "heldout_report_sha256": _sha(EVAL / "HELDOUT_REPORT.md"),
        },
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())