"""Audit S001 evidence without any new inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    source = ROOT / "results/phase1a/s001-stress/primary"
    output = ROOT / "results/phase1a/m001-invariants/preflight"
    output.mkdir(parents=True, exist_ok=True)
    summary = _json(source / "summary.json")
    independent = _json(source / "independent_check.json")
    quality = _json(source / "quality.json")
    seed_reports: dict[str, Any] = {}
    totals = {"graphs": 0, "valid_positions": 0, "raw_mismatches": 0, "corrected_mismatches": 0, "frontier_mismatches": 0, "aux_mismatches": 0, "interventions": 0}
    for seed in (42, 43, 44):
        z = np.load(source / f"seed{seed}_autonomous.npz", allow_pickle=False)
        node_mask = z["node_mask"]
        time_mask = z["time_mask"]
        target_visited = z["target_visited"]
        target_frontier = z["target_frontier"]
        raw = z["autonomous_raw_visited"]
        corrected = z["autonomous_corrected_visited"]
        frontier = z["autonomous_derived_frontier"]
        aux = z["autonomous_aux_frontier_pred"]
        interventions = z["autonomous_monotonicity_interventions"]
        raw_logits = z["autonomous_raw_logits"]
        steps = int(raw.shape[1])
        valid = node_mask[:, None, :] & time_mask[:, :steps, None]
        raw_mismatches = int(np.count_nonzero(raw[valid] != target_visited[valid]))
        corrected_mismatches = int(np.count_nonzero(corrected[valid] != target_visited[valid]))
        frontier_mismatches = int(np.count_nonzero(frontier[valid] != target_frontier[valid]))
        aux_mismatches = int(np.count_nonzero(aux[valid] != target_frontier[valid]))
        intervention_count = int(np.count_nonzero(interventions[valid]))
        sign_mismatches = int(np.count_nonzero((raw[valid]) != ((raw_logits > 0.0)[valid])))
        margins = np.where(target_visited[valid], raw_logits[valid], -raw_logits[valid])
        margin_report = _json(source / f"margins_seed{seed}.json")["autonomous"]
        margin_min = float(margins.min())
        margin_median = float(np.median(margins))
        margins_match = abs(margin_min - float(margin_report["all"]["min"])) <= 1e-6 and abs(margin_median - float(margin_report["all"]["median"])) <= 1e-6
        graphs = int(raw.shape[0])
        seed_reports[str(seed)] = {
            "graphs": graphs,
            "valid_positions": int(valid.sum()),
            "raw_mismatches": raw_mismatches,
            "corrected_mismatches": corrected_mismatches,
            "frontier_mismatches": frontier_mismatches,
            "aux_mismatches": aux_mismatches,
            "interventions": intervention_count,
            "raw_logit_sign_mismatches": sign_mismatches,
            "visited_margin_min": margin_min,
            "visited_margin_median": margin_median,
            "margins_match_artifact": margins_match,
            "max_nodes": int(z["num_nodes"].max()),
            "max_depth": int(z["depth"].max()),
            "recurrent_rounds": steps,
            "graph_exact": corrected_mismatches == 0 and frontier_mismatches == 0 and intervention_count == 0,
        }
        totals["graphs"] += graphs
        totals["valid_positions"] += int(valid.sum())
        totals["raw_mismatches"] += raw_mismatches
        totals["corrected_mismatches"] += corrected_mismatches
        totals["frontier_mismatches"] += frontier_mismatches
        totals["aux_mismatches"] += aux_mismatches
        totals["interventions"] += intervention_count
    expected_independent = independent["per_seed"]
    independent_match = all(
        seed_reports[str(seed)]["raw_mismatches"] == int(expected_independent[str(seed)]["autonomous_raw_mismatches"])
        and seed_reports[str(seed)]["corrected_mismatches"] == int(expected_independent[str(seed)]["autonomous_corrected_mismatches"])
        and seed_reports[str(seed)]["frontier_mismatches"] == int(expected_independent[str(seed)]["autonomous_frontier_mismatches"])
        and seed_reports[str(seed)]["interventions"] == int(expected_independent[str(seed)]["autonomous_interventions"])
        for seed in (42, 43, 44)
    )
    resource = quality["runtime"]
    report = {
        "audit": "S001 existing artifacts only; no inference performed",
        "status": "PASS" if totals["corrected_mismatches"] == 0 and totals["frontier_mismatches"] == 0 and totals["interventions"] == 0 and independent_match else "FAIL",
        "s001_source": str(source.relative_to(ROOT)),
        "totals": totals,
        "per_seed": seed_reports,
        "summary_graph_exact": summary["pooled"]["autonomous"]["exact"],
        "summary_pairs": summary["primary_pairs"],
        "independent_check_matches_recomputation": independent_match,
        "quality_claims": {
            "exactness": quality["exactness"],
            "inference": quality["inference"],
            "line_endings": quality["line_endings"],
        },
        "resource_deviation_preserved": {
            "status": quality["status"],
            "resource_monitor_present": resource["resource_monitor_present"],
            "peak_working_set_bytes": resource["peak_working_set_bytes"],
            "memory_limit_enforced_or_demonstrated": resource["memory_limit_enforced_or_demonstrated"],
            "wall_limit_satisfied": resource["wall_limit_satisfied"],
            "command_wall_seconds_from_harness": resource["command_wall_seconds_from_harness"],
        },
    }
    (output / "artifact_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "totals": totals, "independent_match": independent_match, "resource_deviation_preserved": report["resource_deviation_preserved"]}, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
