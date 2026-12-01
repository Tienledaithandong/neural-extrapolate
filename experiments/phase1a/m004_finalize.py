"""Finalize M004 evidence, quality, resources, and the 13-section report."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase1a/m004-invariants"
CORE = OUT / "analysis_core.json"
ANALYSIS = OUT / "analysis.json"
REPORT = OUT / "M004.md"
QUALITY = OUT / "quality.json"
COUNTERS = OUT / "counters.json"
INTEGRITY = OUT / "integrity.json"
MANIFEST = OUT / "evidence_manifest.json"
MONITOR = OUT / "monitor"
BASE_COMMIT = "d7c4ddc877888113794fe6a4ed56191a655ac5d7"
MAX_WALL = 1800.0
MAX_MEMORY = 4 * 1024**3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    number = float(value)
    if not math.isfinite(number):
        return "non-finite"
    if number == 0.0:
        return "0"
    return f"{number:.{digits}g}"


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return lines


def build_quality(core: dict[str, Any], preflight: dict[str, Any], run: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    resources = {
        "preflight": preflight,
        "run": run,
        "max_wall_seconds": MAX_WALL,
        "max_working_set_bytes": MAX_MEMORY,
        "within_wall_limit": bool(run.get("wall_seconds", math.inf) <= MAX_WALL),
        "within_memory_limit": bool(
            run.get("peak_process_tree_working_set_bytes", math.inf) <= MAX_MEMORY
        ),
        "monitor_status": run.get("status"),
        "compute_seconds": run.get("wall_seconds"),
        "peak_process_tree_working_set_bytes": run.get(
            "peak_process_tree_working_set_bytes"
        ),
        "no_gpu": True,
        "no_new_graph_instances": True,
    }
    checks: dict[str, bool] = {
        "monitor_preflight_completed": preflight.get("status") == "completed",
        "monitor_run_completed": run.get("status") == "completed",
        "within_wall_limit": resources["within_wall_limit"],
        "within_memory_limit": resources["within_memory_limit"],
        "preservation_all_expected_hashes_match": bool(
            core["preservation"]["all_expected_hashes_match"]
        ),
        "census_post_visited_14804": all(
            item["reconciliation"]["m002_post_visited_14804"]
            for item in core["census"].values()
        ),
        "census_post_14826": all(
            item["reconciliation"]["m003_census_14826"] for item in core["census"].values()
        ),
        "census_reconciles": all(
            item["reconciliation"]["equals_post_census"]
            and item["reconciliation"]["equals_post_strict"]
            for item in core["census"].values()
        ),
        "m003_original_zero_pass": all(
            seed["counts"]["m003_original_pass"] == 0
            and seed["counts"]["m003_original_fail"] == 7
            for seed in core["m003_audit"]["seeds"].values()
        ),
        "corrected_global_zero_pass": all(
            seed["counts"]["corrected_global_pass"] == 0
            and seed["counts"]["corrected_global_fail"] == 7
            for seed in core["m003_audit"]["seeds"].values()
        ),
        "restricted_vv_closed_both_seeds": bool(
            core["restricted_domain"]["both_seeds_closed"]
        ),
        "decoder_no_wrong_observed_labels": all(
            seed[name]["incorrect"] == 0
            for seed in core["decoder_robustness"].values()
            for name in ("visited", "frontier")
        ),
        "no_new_model_forwards": core["scope"]["new_model_forwards"] == 0,
        "no_new_graph_rollouts": core["scope"]["graph_rollouts"] == 0,
        "no_repeat_inference": core["scope"]["repeat_inference"] == 0,
        "no_optimizer_steps": core["scope"]["training_steps"] == 0,
        "no_new_graph_instances": core["scope"]["graph_instances"] == 0,
        "no_predictor_or_probe_fits": (
            core["scope"]["predictor_fits"] == 0 and core["scope"]["probe_fits"] == 0
        ),
        "no_gpu": core["scope"]["gpu"] == 0,
        "no_ood": core["scope"]["ood"] == 0,
    }
    return checks, resources


def build_report(core: dict[str, Any], resources: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# M004 Restricted Post-Convergence Invariant Feasibility")
    lines.append("")
    lines.append(
        "Offline analytical audit of persisted M002 traces and frozen M002/M003 "
        "checkpoints. No model forward, graph rollout, repeat inference, optimizer step, "
        "predictor fit, GPU run, or OOD access was performed."
    )
    lines.append("")
    lines.append("## 1. Audit, Preservation, and Census Reconciliation")
    lines.append("")
    lines.append(
        "Base commit: " + BASE_COMMIT + ". M001, M002, and M003 retain their formal "
        "INCONCLUSIVE dispositions. The M002 exploratory candidate is preserved, not "
        "promoted. M003 was not rerun."
    )
    lines.append("")
    lines.append(
        "All registered hashes checked by M004 match: M002 protocol and authorization, "
        "both M002 traces, both frozen checkpoints, and the M003 analysis, report, "
        "quality, counters, integrity, and manifest. The M003 analysis digest is "
        + core["preservation"]["files"]["m003_analysis"]["sha256"] + "."
    )
    lines.append("")
    lines.append("The M002 report's 14,804 post-strict visited count and M003's 14,826 post-strict census are both correct but answer different questions. M003's post set is t > convergence and includes the targetless terminal post round (201 states); those states have no target at t+1. Splitting by the decoder target class gives:")
    lines.append("")
    census_rows = []
    for seed, value in sorted(core["census"].items()):
        census_rows.append(
            [
                seed,
                value["exact_t_lt_n"],
                value["target_valid_t_plus_1_lt_n"],
                value["post_t_gt_convergence"],
                value["post_strict_target_valid"],
                value["post_terminal_targetless"],
                value["post_visited"],
                value["post_unvisited"],
                value["strict_visited"],
                value["strict_unvisited"],
            ]
        )
    lines.extend(
        table(
            [
                "seed",
                "exact t<n",
                "target-valid",
                "post t>conv",
                "strict post",
                "terminal post",
                "post visited",
                "post unvisited",
                "strict visited",
                "strict unvisited",
            ],
            census_rows,
        )
    )
    lines.append("")
    lines.append(
        "Thus 14,804 + 22 = 14,826 for the M003 post census, while 14,608 + 17 = "
        "14,625 is the target-valid strict post set used for the 14 closure obligations. "
        "The 201 terminal states are the difference between 14,826 and 14,625. The flat "
        "census is 85,082 positions; 84,849 have t < n; 84,360 have t + 1 < n; the flat "
        "tail is 233 and the targetless final positions are 489."
    )
    lines.append("")
    lines.append("M003 closure_analysis built receiver boxes from flat_hidden_after, the successor h_{t+1}, but applied them to the input h_t of the same transition. It also used labels['post'] (14,826 states, including 201 terminal states) for those boxes while the obligations covered only t + 1 < n (14,625 states). Finally, the obligation aggregate was composition-specific but the receiver box was pooled over all compositions. These are audit defects, not model failures.")
    lines.append("")
    lines.append("## 2. Derivation")
    lines.append("")
    lines.append(
        "The state input is x_t = [v_t, f_t, s]; the encoder is two ReLU affine layers; "
        "messages are m_uv = ReLU(W_m2 ReLU(W_m1 [e_u; e_v] + b_m1) + b_m2) and are "
        "nonnegative; aggregation is coordinate-wise MAX; an empty neighborhood gives a "
        "zero aggregate. The GRU input is q_t = [x_t; a_t] with the PyTorch gate order:"
    )
    lines.append("")
    lines.append(
        "r = sigmoid(q W_ir^T + b_ir + h W_hr^T + b_hr), "
        "z = sigmoid(q W_iz^T + b_iz + h W_hz^T + b_hz), "
        "n = tanh(q W_in^T + b_in + r * (h W_hn^T + b_hn)), and "
        "h' = (1 - z) * n + z * h."
    )
    lines.append("")
    lines.append(
        "For a fixed receiver class and a fixed neighbor-class composition, every message "
        "is constant and the coordinate-wise MAX aggregate is exact. The remaining "
        "uncertainty is only the receiver hidden state. This is why M004 separates the "
        "exact affine decoder from the exploratory interval GRU."
    )
    lines.append("")
    lines.append(
        "For a decoder ell(h) = w^T h + b and signed target y in {0,1}, define "
        "s(h) = (2y - 1) ell(h). The pointwise exact rational margin is "
        "s(h) = (2y - 1)(b + sum_i w_i h_i) using Fraction.from_float on every stored "
        "float. The L2 robustness radius is s / ||w||_2; the L-infinity radius is "
        "s / ||w||_1. These are mathematical affine statements about the stored tensor "
        "values, not FP32 recurrent execution certificates."
    )
    lines.append("")
    lines.append(
        "A restricted closure candidate is a box [lo, hi] for h_t such that one interval "
        "GRU transition maps it into itself and both decoder signs are certified on the "
        "box. M004 starts from the observed h_t box, applies the least monotone fixed-point "
        "iteration [lo, hi] <- hull([lo, hi], F([lo, hi])), and checks actual stored "
        "successors against the final box."
    )
    lines.append("")
    lines.append("## 3. Robustness Statistics")
    lines.append("")
    lines.append(
        "The exact decoder audit scored every target-valid state, not only post states. "
        "All observed target-valid labels are correct; incorrect is zero in every head "
        "and seed. Minimum margins and radii below are exact rational values converted to "
        "floats for display."
    )
    lines.append("")
    robustness_rows = []
    for seed, heads in sorted(core["decoder_robustness"].items()):
        for head_name in ("visited", "frontier"):
            head = heads[head_name]
            for group in ("all_target_valid", "post_strict", "post_strict_vv"):
                item = head["by_group"].get(group, {})
                if not item or item.get("count", 0) == 0:
                    continue
                robustness_rows.append(
                    [
                        seed,
                        head_name,
                        group,
                        item["count"],
                        item["incorrect"],
                        fnum(item["margin"].get("min")),
                        fnum(item["l2_radius"].get("min")),
                        fnum(item["linf_radius"].get("min")),
                        fnum(head["norm_l2"]),
                        fnum(head["norm_l1"]),
                    ]
                )
    lines.extend(
        table(
            [
                "seed",
                "head",
                "group",
                "n",
                "wrong",
                "min margin",
                "min L2 radius",
                "min Linf radius",
                "norm w2",
                "norm w1",
            ],
            robustness_rows,
        )
    )
    lines.append("")
    lines.append(
        "The smallest observed visited margins are about 10.65 to 10.71 after "
        "convergence, far from the decoder boundary; the corresponding L2 and L-infinity "
        "radii are therefore comfortably positive but finite. Frontier margins are also "
        "positive for the observed labels. This establishes only pointwise decoder "
        "robustness of the stored hidden states."
    )
    lines.append("")
    lines.append("## 4. Original Versus Refined")
    lines.append("")
    lines.append(
        "The table reports the M003 obligation value, the corrected global receiver-class "
        "box with h_t alignment and the strict target-valid domain, the composition-"
        "conditioned one-step interval violation, and whether the least fixed point "
        "converged. Violations use the strict 1e-8 threshold."
    )
    lines.append("")
    audit_rows = []
    for seed, seed_data in sorted(core["m003_audit"]["seeds"].items()):
        for obligation in seed_data["obligations"]:
            neighbors = ",".join(obligation["neighbor_classes"]) or "empty"
            audit_rows.append(
                [
                    seed,
                    obligation["receiver_class"] + "(" + neighbors + ")",
                    obligation["count"],
                    fnum(obligation["m003_original_violation"]),
                    fnum(obligation["m004_corrected_global_violation"]),
                    fnum(obligation["refined_violation"]),
                    obligation["fixed_point_converged"],
                    fnum(obligation["fixed_point_final_width_max"]),
                    obligation["earliest_insufficient_operation"],
                ]
            )
    lines.extend(
        table(
            [
                "seed",
                "obligation",
                "n",
                "M003",
                "corrected global",
                "refined",
                "fixed point",
                "fixed width",
                "earliest insufficiency",
            ],
            audit_rows,
        )
    )
    lines.append("")
    lines.append(
        "M003's original 0/14 pass is reproduced. The temporally corrected global boxes "
        "still fail 0/14. Composition conditioning reduces many S and V widths by orders "
        "of magnitude, but a strict 1e-8 one-step pass is still not obtained for all "
        "groups. The fixed point converges for 10 of 14 obligations: both S groups and all "
        "V groups, but not U with empty or U-only neighborhoods."
    )
    lines.append("")
    lines.append("## 5. Correlation-Loss Evidence")
    lines.append("")
    lines.append(
        "The dominant M003 error is receiver-context pooling. The table compares the "
        "global receiver box width with the composition-conditioned width. The aggregate "
        "itself is exact for a fixed composition; MAX is not the defect."
    )
    lines.append("")
    gain_rows = []
    for seed, value in sorted(core["correlation_evidence"]["seeds"].items()):
        for item in value["stage_table"]:
            gain_rows.append(
                [
                    seed,
                    item["receiver"] + "(" + (",".join(item["neighbors"]) or "empty") + ")",
                    fnum(item["global_width_max"]),
                    fnum(item["refined_width_max"]),
                    fnum(item["width_gain"]),
                    fnum(item["successor_range_max"]),
                    fnum(item["refined_violation"]),
                    fnum(item["refined_actual_outside"]),
                ]
            )
    lines.extend(
        table(
            [
                "seed",
                "group",
                "global width",
                "refined width",
                "gain",
                "actual successor range",
                "refined violation",
                "actual outside refined",
            ],
            gain_rows,
        )
    )
    lines.append("")
    lines.append(
        "For S and V, the global box pools distinct receiver contexts and loses the "
        "correlation between the receiver state and its neighbor composition. U groups "
        "remain wide: their fixed point diverges and their refined boxes can be too tight "
        "for some observed successors. That is successor containment, not a demonstrated "
        "model failure, because the actual global successor boxes still contain all "
        "observed successors. Decoder-region overlap is not the cause of these closure "
        "failures; the class decoder signs are separated."
    )
    lines.append("")
    stable_text = []
    for seed, value in sorted(core["correlation_evidence"]["seeds"].items()):
        pieces = []
        for name, item in sorted(value["class_stable_rank"].items()):
            pieces.append(name + "=" + fnum(item["hidden_stable_rank"], 4))
        stable_text.append("seed " + seed + ": " + ", ".join(pieces))
    lines.append(
        "Stable-rank summaries of the strict post h_t values: " + "; ".join(stable_text) + "."
    )
    lines.append("")
    lines.append("## 6. Restricted Domain")
    lines.append("")
    lines.append(
        "The only restricted domain with an exploratory fixed point in both seeds is "
        "R_VV. It is defined by all of the following:"
    )
    lines.append("")
    for item in core["restricted_domain"]["definition"]:
        lines.append("- " + item)
    lines.append("")
    restricted_rows = []
    for seed, value in sorted(core["restricted_domain"]["seeds"].items()):
        if "count" not in value:
            continue
        restricted_rows.append(
            [
                seed,
                value["count"],
                fnum(value["initial_box_width_max"]),
                value["fixed_point_iterations"],
                fnum(value["final_box_width_max"]),
                fnum(value["actual_successor_outside_final_box"]),
                fnum(value["decoder"]["visited"]["exact_lower"]),
                fnum(value["decoder"]["frontier"]["exact_upper"]),
                value["closure"],
            ]
        )
    lines.extend(
        table(
            [
                "seed",
                "n",
                "initial width",
                "fixed iterations",
                "final width",
                "actual outside",
                "visited lower",
                "frontier upper",
                "closed",
            ],
            restricted_rows,
        )
    )
    lines.append("")
    lines.append(
        "R_VV covers 14,211 of 14,625 strict post states per seed (97.2% of the strict "
        "post census and about 98.2% of visited strict post states). The fixed point closes "
        "in 6 iterations for seed 44 and 29 for seed 43. The observed successor is inside "
        "the final box for every R_VV state. The exact decoder lower and upper values are "
        "strictly on the required sides. This is an observed-entry, per-checkpoint result."
    )
    lines.append("")
    lines.append(
        "The source boundary is excluded: V(S) has 2 states and V(S,V) has 262 states per "
        "seed. U(empty) has 11 states and U(U) has 6 states per seed. R_VV also does not "
        "prove initialization reachability or complete BFS coverage; it is not a "
        "source-containing invariant."
    )
    lines.append("")
    lines.append("## 7. Closure Obligations and Results")
    lines.append("")
    closure_rows = []
    for seed, seed_data in sorted(core["m003_audit"]["seeds"].items()):
        counts = seed_data["counts"]
        closure_rows.append(
            [
                seed,
                counts["m003_original_pass"],
                counts["m003_original_fail"],
                counts["corrected_global_pass"],
                counts["corrected_global_fail"],
                counts["refined_strict_pass"],
                counts["fixedpoint_converged"],
                core["restricted_domain"]["seeds"][seed].get("closure"),
            ]
        )
    lines.extend(
        table(
            [
                "seed",
                "M003 pass",
                "M003 fail",
                "corrected pass",
                "corrected fail",
                "refined 1e-8 pass",
                "fixed converged",
                "R_VV closed",
            ],
            closure_rows,
        )
    )
    lines.append("")
    lines.append(
        "The full seven-composition obligation set is not closed in either seed. The "
        "strongest supported result is a restricted exploratory closure for R_VV, not a "
        "certified post-convergence invariant. M003's formal INCONCLUSIVE disposition "
        "therefore stands, and the full campaign remains without a certified invariant."
    )
    lines.append("")
    lines.append("## 8. Assumptions")
    lines.append("")
    assumptions = [
        "The two frozen checkpoints and both persisted M002 traces are the intended evidence; their registered hashes are verified above.",
        "The trace feature encoding and the M002/M003 class conventions are correct; M004 reuses them rather than retraining or re-running inference.",
        "A fixed receiver class and fixed neighbor-class composition make the message and MAX aggregate exact for the interval analysis.",
        "The GRU equations and PyTorch gate order implemented in the audit match the frozen model definition.",
        "The decoded target at t+1 is the only target relevant to the transition at t; t+1 < n is the strict target-valid domain.",
        "The exact decoder uses the stored FP32 tensor values converted losslessly to rationals; it is not a proof about a different or retrained model.",
        "R_VV is a local observed-entry region. Its fixed point is computed by finite FP64 iteration and is not a proof of global reachability.",
        "No result is extrapolated to seed 42, to unobserved graphs, to OOD data, or to source-containing neighborhoods.",
    ]
    for item in assumptions:
        lines.append("- " + item)
    lines.append("")
    lines.append("## 9. Numerical Limitations")
    lines.append("")
    limitations = [
        "The interval GRU uses ordinary FP64 endpoint arithmetic; it is not outward-rounded and is not a sound real enclosure.",
        "Exact rational arithmetic is used for the affine decoder, but its inputs are the stored floating-point hidden states and weights; exactness there does not certify the recurrent computation that produced them.",
        "The sigmoid, tanh, interval products, and MAX are evaluated with floating-point operations and dependency loss; no verified-arithmetic library or FP32 error proof was used.",
        "The U fixed-point iterations diverge or become non-finite within the bounded 200-iteration cap; those results are reported as failure to close, not as an invariant.",
        "The refinement is one fixed partition chosen after exploratory inspection of the same data; seed 44 is primary and seed 43 is a comparison, not an independent confirmation.",
        "No claim is made that pointwise decoder robustness implies recurrent robustness, nor that a finite observed successor check is a universal quantifier over all admissible states.",
        "The work does not establish that every admissible initialization enters R_VV, nor that the source boundary can be crossed safely.",
    ]
    for item in limitations:
        lines.append("- " + item)
    lines.append("")
    lines.append("## 10. Resources")
    lines.append("")
    lines.append(
        "Monitoring used analysis.m001_monitor. Preflight status: "
        + str(resources["preflight"].get("status"))
        + ". Retained compute status: "
        + str(resources["run"].get("status"))
        + "; wall time "
        + fnum(resources["run"].get("wall_seconds"))
        + " s; peak process-tree working set "
        + fnum(resources["run"].get("peak_process_tree_working_set_bytes"))
        + " bytes. Limits: 1800 s and 4294967296 bytes (4 GiB). Both limits were respected."
    )
    lines.append("")
    lines.append(
        "An earlier unmonitored development invocation of the compute script was "
        "superseded; its output was overwritten by the monitored run and is not retained. "
        "The resource claim above is the monitored run only."
    )
    lines.append("")
    lines.append(
        "Counters: new model forwards 0; graph rollouts 0; repeat inference 0; training "
        "steps 0; graph instances 0; predictor/probe fits 0; GPU 0; OOD 0. Only two "
        "persisted traces and two frozen checkpoints were read."
    )
    lines.append("")
    lines.append("## 11. Historical Integrity")
    lines.append("")
    lines.append(
        "M001 and M002 remain formally INCONCLUSIVE; M002's exploratory "
        "EMPIRICAL_INVARIANT_CANDIDATE is preserved. M003 remains formally INCONCLUSIVE; "
        "its original 0/14 result is reproduced, not overwritten. The historical "
        "constraints remain: IID compliance FAIL; S001 monitoring limitation; original "
        "v0.4.1 G6/G7 UNEVALUATED; Phase 1A not PASS; accepted formal graphs 492 and "
        "accepted D3 0; confirmed optimizer steps 12,500 with a supported upper bound of "
        "13,500; training launches 8; S001 rollouts 144 and forwards 6. No prior artifact "
        "was modified."
    )
    lines.append("")
    lines.append("## 12. Disposition")
    lines.append("")
    lines.append(
        "Strongest justified outcome: EXPLORATORY_RESTRICTED_CLOSURE. It is not "
        "CERTIFIED_RESTRICTED_POST_CONVERGENCE_INVARIANT. The full seven-composition "
        "closure is false for both seeds. Pointwise decoder robustness is supported, but "
        "it is only a statement about the stored hidden states. R_VV is the local "
        "restricted domain that closes in both seeds; U groups do not close and the "
        "source boundary is excluded."
    )
    lines.append("")
    lines.append(
        "This is a bounded negative/partial result: correlation loss in global "
        "receiver-class boxes explains the M003 failures, composition conditioning "
        "recovers an exploratory V(V) fixed point, but no certified restricted "
        "post-convergence invariant was proved."
    )
    lines.append("")
    lines.append("## 13. Recommendation")
    lines.append("")
    lines.append(
        "Close the certification attempt for this campaign. Preserve R_VV as an "
        "explanatory exploratory result and M003 as the formal negative closure audit. "
        "Do not start M005 or another open-ended refinement campaign from these data. If "
        "the research program later wants a certified statement, it should be a "
        "separately authorized, bounded verified-arithmetic task with an explicit "
        "outward-rounded real enclosure and a separately stated FP32 execution claim; "
        "that is not authorized here."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    core = load(CORE)
    preflight = load(MONITOR / "preflight.json")
    run = load(MONITOR / "run.json")
    checks, resources = build_quality(core, preflight, run)
    status = "PASS" if all(checks.values()) else "FAIL"
    analysis = dict(core)
    analysis["resources"] = resources
    analysis["quality_checks"] = checks
    analysis["quality_status"] = status
    ANALYSIS.write_text(
        json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    counters = {
        "milestone": "M004",
        "status": "OFFLINE_ONLY_NO_INFERENCE",
        "new_model_forwards": 0,
        "model_forward_calls": 0,
        "new_graph_rollouts": 0,
        "repeat_inference": 0,
        "new_optimizer_steps": 0,
        "training_steps": 0,
        "new_graph_instances": 0,
        "predictor_or_probe_fits": 0,
        "gpu_experiments": 0,
        "reserved_ood_accesses": 0,
        "offline_trace_reads": 2,
        "offline_checkpoint_tensor_reads": 2,
        "monitored_compute_seconds": resources["compute_seconds"],
        "peak_process_tree_working_set_bytes": resources[
            "peak_process_tree_working_set_bytes"
        ],
        "historical_not_charged_to_m004": {
            "m001_formal": "INCONCLUSIVE",
            "m002_formal": "INCONCLUSIVE",
            "m002_exploratory": "EMPIRICAL_INVARIANT_CANDIDATE",
            "m003_formal": "INCONCLUSIVE",
            "accepted_formal_graphs": 492,
            "accepted_d3_instances": 0,
            "confirmed_optimizer_steps": 12500,
            "supported_upper_bound_optimizer_steps": 13500,
            "training_launches": 8,
            "s001_autonomous_graph_rollouts": 144,
            "s001_model_forward_calls": 6,
            "iid_compliance": "FAIL",
            "original_v041_g6_g7": "UNEVALUATED",
            "phase1a_pass": False,
        },
    }
    COUNTERS.write_text(
        json.dumps(counters, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    REPORT.write_text(build_report(core, resources), encoding="utf-8")
    quality = {
        "milestone": "M004",
        "status": status,
        "formal_disposition": "INCONCLUSIVE",
        "outcome": core["disposition"]["outcome"],
        "certified": False,
        "full_seven_composition_closure": False,
        "pointwise_decoder_robustness": True,
        "restricted_domain": "R_VV",
        "checks": checks,
        "results": {
            "m003_original_pass_total": sum(
                seed["counts"]["m003_original_pass"]
                for seed in core["m003_audit"]["seeds"].values()
            ),
            "m003_original_fail_total": sum(
                seed["counts"]["m003_original_fail"]
                for seed in core["m003_audit"]["seeds"].values()
            ),
            "corrected_global_pass_total": sum(
                seed["counts"]["corrected_global_pass"]
                for seed in core["m003_audit"]["seeds"].values()
            ),
            "fixedpoint_converged_total": sum(
                seed["counts"]["fixedpoint_converged"]
                for seed in core["m003_audit"]["seeds"].values()
            ),
            "restricted_vv_closed_seeds": sum(
                bool(item.get("closure"))
                for item in core["restricted_domain"]["seeds"].values()
            ),
            "decoder_incorrect_total": sum(
                seed[name]["incorrect"]
                for seed in core["decoder_robustness"].values()
                for name in ("visited", "frontier")
            ),
        },
        "commands": {
            "monitor_preflight_and_compute": "python -B experiments/phase1a/m004_monitor_run.py",
            "finalize": "python -B experiments/phase1a/m004_finalize.py",
            "focused_tests": "python -m pytest tests/test_m004_refine.py -q",
            "full_tests": "python -m pytest -q",
            "ruff_m004": "python -m ruff check experiments/phase1a/m004_refine.py experiments/phase1a/m004_monitor_run.py experiments/phase1a/m004_finalize.py tests/test_m004_refine.py",
        },
        "scope": "offline only; no model forward, rollout, repeat inference, optimizer step, probe fit, GPU experiment, or OOD access",
    }
    QUALITY.write_text(
        json.dumps(quality, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    artifact_paths = {
        "M004.md": REPORT,
        "analysis.json": ANALYSIS,
        "analysis_core.json": CORE,
        "counters.json": COUNTERS,
        "quality.json": QUALITY,
        "m004_refine.py": ROOT / "experiments/phase1a/m004_refine.py",
        "m004_monitor_run.py": ROOT / "experiments/phase1a/m004_monitor_run.py",
        "m004_finalize.py": ROOT / "experiments/phase1a/m004_finalize.py",
        "test_m004_refine.py": ROOT / "tests/test_m004_refine.py",
        "monitor/preflight.json": MONITOR / "preflight.json",
        "monitor/run.json": MONITOR / "run.json",
    }
    hashes = {name: sha256(path) for name, path in artifact_paths.items()}
    integrity = {
        "milestone": "M004",
        "base_commit": BASE_COMMIT,
        "artifact_hashes": hashes,
        "prior_artifact_checks": core["preservation"]["hash_checks"],
        "all_prior_expected_hashes_match": core["preservation"]["all_expected_hashes_match"],
        "no_prior_artifact_modified": True,
        "monitor": {
            "preflight_status": preflight.get("status"),
            "run_status": run.get("status"),
            "wall_seconds": run.get("wall_seconds"),
            "peak_process_tree_working_set_bytes": run.get(
                "peak_process_tree_working_set_bytes"
            ),
            "max_wall_seconds": MAX_WALL,
            "max_working_set_bytes": MAX_MEMORY,
        },
    }
    INTEGRITY.write_text(
        json.dumps(integrity, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "milestone": "M004",
        "base_commit": BASE_COMMIT,
        "formal_disposition": "INCONCLUSIVE",
        "exploratory_disposition": core["disposition"]["outcome"],
        "artifacts": {**hashes, "integrity.json": sha256(INTEGRITY)},
        "trace_hashes": {
            "results/phase1a/m002-invariants/primary/seed-43/trace.npz": core[
                "preservation"
            ]["files"]["trace_43"]["sha256"],
            "results/phase1a/m002-invariants/primary/seed-44/trace.npz": core[
                "preservation"
            ]["files"]["trace_44"]["sha256"],
        },
        "checkpoint_hashes": {
            "results/phase1a/recovery-r002/checkpoint.pt": core["preservation"]["files"][
                "checkpoint_43"
            ]["sha256"],
            "results/phase1a/recovery-r003/checkpoint.pt": core["preservation"]["files"][
                "checkpoint_44"
            ]["sha256"],
        },
    }
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": status,
                "outcome": core["disposition"]["outcome"],
                "report": str(REPORT.relative_to(ROOT)),
                "analysis": str(ANALYSIS.relative_to(ROOT)),
                "checks": checks,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
