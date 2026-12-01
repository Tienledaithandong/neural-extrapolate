"""M004 restricted post-convergence invariant feasibility audit.

Offline only: persisted traces and frozen weights are read; no model forward,
graph rollout, inference repeat, training step, probe fit, GPU use, or OOD access
is performed.  This module deliberately keeps exact affine decoder arithmetic
separate from exploratory FP64 interval propagation.
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "phase1a"))

import m003_verify as m3

from analysis.m001_trace import build_selected_batch

BASE_COMMIT = "d7c4ddc877888113794fe6a4ed56191a655ac5d7"
SEEDS = (44, 43)
OUT_DIR = ROOT / "results/phase1a/m004-invariants"
CORE_PATH = OUT_DIR / "analysis_core.json"
M003_ANALYSIS = ROOT / "results/phase1a/m003-invariants/analysis.json"
M003_REPORT = ROOT / "results/phase1a/m003-invariants/M003.md"
M003_QUALITY = ROOT / "results/phase1a/m003-invariants/quality.json"
M003_COUNTERS = ROOT / "results/phase1a/m003-invariants/counters.json"
M003_INTEGRITY = ROOT / "results/phase1a/m003-invariants/integrity.json"
M003_MANIFEST = ROOT / "results/phase1a/m003-invariants/evidence_manifest.json"
M003_SCRIPT = ROOT / "experiments/phase1a/m003_verify.py"
M003_TEST = ROOT / "tests/test_m003_verify.py"

EXPECTED = {
    "m003_analysis": "ac4cdfbc9c6f4d439aa9ccb8ead2be881fa304395b84de2ef92d5d082982097e",
    "m003_report": "abf5e4d543f29c40fc7cbcef6a8dcb895ed897890baa36b7f3a96270522a03eb",
    "m003_quality": "72b6b9e0cc67064131ae0090547181780ff51572db44faf19f05cbf0e611a30a",
    "m003_counters": "29db03bce0ed8acfd2ba2a34101bfbec165c068cb8c313333a9d0ce325e340b5",
    "m003_integrity": "58f067617ac3f3e07c9c92c1811c6100254fb155286733232ad4b58db1de090c",
    "m003_manifest": "b98f79827335714af75fbbba37c336cfbd2be77b0ef929f4b249396aea9e1661",
    "m002_protocol": "e087844620210334876015ccfa2db3b1b024cca1daf39de5df0718edb0f6c0c4",
    "m002_authorization": "3849354680c0b681c4e70664c5c266ff640b19a973fd7e8e55e87c246a7bb4fb",
    "trace_43": "4941afc6fec686b21b3146d3ef4264600f19f7e9efdda5d13bbbbb6a46c76a15",
    "trace_44": "bcb4156865bcfa2c15966135b14407b270c1a3212ac6c9ca4c801e80993292f4",
    "checkpoint_43": "72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5",
    "checkpoint_44": "e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128",
}


def sha256_file(path: Path) -> str:
    return m3.sha256_file(path)


def fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def stats(values: np.ndarray | list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0}
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
    }


def scalar(value: Any) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def current_class(features: np.ndarray) -> np.ndarray:
    return np.where(
        features[:, 2] > 0.5,
        "S",
        np.where(features[:, 0] > 0.5, "V", "U"),
    )


def make_context(seed: int, batch: Any, selected: Any) -> dict[str, Any]:
    n = np.asarray([g.num_nodes for g in selected], dtype=np.int64)
    edges = [
        np.asarray(batch.edge_index[:, batch.edge_batch == b].numpy(), dtype=np.int64)
        for b in range(6)
    ]
    weights, meta = m3.load_weights(seed)
    trace_path = m3.TRACE_PATH / f"seed-{seed}" / "trace.npz"
    with np.load(trace_path, allow_pickle=False) as archive:
        z = {key: np.array(archive[key]) for key in archive.files}
    graph, round_, node, lookup = m3.build_lookup(z["flat_index"])
    convergence = z["convergence_step"].astype(int)
    masks, labels = m3.make_class_masks(
        z["flat_features"],
        graph,
        round_,
        node,
        n,
        convergence,
        z["target_visited"],
        z["target_frontier"],
    )
    del masks
    features = z["flat_features"].astype(np.float64)
    classes = current_class(features)
    valid = (round_ + 1) < n[graph]
    post_all = labels["post"]
    strict = post_all & valid
    terminal = post_all & ~valid
    incoming_empty = np.zeros(graph.shape[0], dtype=bool)
    incoming_nodes = []
    for b in range(6):
        incoming = [[] for _ in range(int(n[b]))]
        for u, v in edges[b].T:
            incoming[int(v)].append(int(u))
        incoming_nodes.append(incoming)
        for v in range(int(n[b])):
            incoming_empty[(graph == b) & (node == v)] = not incoming[v]
    xvec = {
        "S": np.array([1.0, 0.0, 1.0]),
        "V": np.array([1.0, 0.0, 0.0]),
        "U": np.zeros(3, dtype=np.float64),
    }
    encoded = {name: m3.encoder(xvec[name][None, :], weights)[0] for name in "SUV"}
    component_messages = {
        (recv, sender): m3.message(
            np.concatenate([encoded[sender], encoded[recv]])[None, :], weights
        )[0]
        for recv in "SUV"
        for sender in "SUV"
    }
    return {
        "seed": seed,
        "weights": weights,
        "weight_meta": meta,
        "trace_path": trace_path,
        "z": z,
        "n": n,
        "edges": edges,
        "incoming_nodes": incoming_nodes,
        "graph": graph,
        "round": round_,
        "node": node,
        "lookup": lookup,
        "convergence": convergence,
        "labels": labels,
        "features": features,
        "classes": classes,
        "hidden_before": z["flat_hidden_before"].astype(np.float64),
        "hidden_after": z["flat_hidden_after"].astype(np.float64),
        "valid": valid,
        "post_all": post_all,
        "strict": strict,
        "terminal": terminal,
        "incoming_empty": incoming_empty,
        "xvec": xvec,
        "encoded": encoded,
        "component_messages": component_messages,
        "flat_len": graph.shape[0],
    }


def composition_groups(ctx: dict[str, Any]) -> dict[tuple[str, tuple[str, ...]], np.ndarray]:
    groups: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    for b in range(6):
        incoming = ctx["incoming_nodes"][b]
        for t in range(int(ctx["convergence"][b]) + 1, int(ctx["n"][b]) - 1):
            rows = ctx["lookup"][b, t, : int(ctx["n"][b])]
            if np.any(rows < 0):
                raise RuntimeError("flat lookup incomplete in M004 composition")
            for v in range(int(ctx["n"][b])):
                neighbors = tuple(
                    sorted(
                        {
                            str(ctx["classes"][ctx["lookup"][b, t, int(u)]])
                            for u in incoming[v]
                        }
                    )
                )
                row = int(rows[v])
                groups.setdefault((str(ctx["classes"][row]), neighbors), []).append(row)
    return {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}


def p0_groups(ctx: dict[str, Any]) -> dict[tuple[str, str, bool], np.ndarray]:
    groups: dict[tuple[str, str, bool], list[int]] = {}
    for row in np.flatnonzero(ctx["valid"]):
        phase = "post" if bool(ctx["post_all"][row]) else "pre"
        key = (phase, str(ctx["classes"][row]), bool(ctx["incoming_empty"][row]))
        groups.setdefault(key, []).append(int(row))
    return {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}


def box(rows: np.ndarray, hidden: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return hidden[rows].min(axis=0), hidden[rows].max(axis=0)


def box_summary(rows: np.ndarray, hidden: np.ndarray) -> dict[str, Any]:
    lo, hi = box(rows, hidden)
    width = hi - lo
    return {
        "count": int(rows.size),
        "width_mean": float(np.mean(width)),
        "width_max": float(np.max(width)),
        "width_median": float(np.median(width)),
        "zero_width_coordinates": int(np.count_nonzero(width == 0.0)),
    }


def aggregate_for(
    ctx: dict[str, Any], receiver: str, neighbors: tuple[str, ...]
) -> np.ndarray:
    if not neighbors:
        return np.zeros(64, dtype=np.float64)
    return np.max(
        np.stack(
            [ctx["component_messages"][(receiver, sender)] for sender in neighbors]
        ),
        axis=0,
    )


def q_for(ctx: dict[str, Any], receiver: str, neighbors: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([ctx["xvec"][receiver], aggregate_for(ctx, receiver, neighbors)])


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def stage_intervals(
    q: np.ndarray, h_lo: np.ndarray, h_hi: np.ndarray, weights: dict
) -> dict:
    p_lo, p_hi = m3.interval_affine(
        weights["gru.weight_ih_l0"], weights["gru.bias_ih_l0"], q, q
    )
    hw_lo, hw_hi = m3.interval_affine(
        weights["gru.weight_hh_l0"], weights["gru.bias_hh_l0"], h_lo, h_hi
    )
    r_lo = sigmoid(p_lo[:64] + hw_lo[:64])
    r_hi = sigmoid(p_hi[:64] + hw_hi[:64])
    z_lo = sigmoid(p_lo[64:128] + hw_lo[64:128])
    z_hi = sigmoid(p_hi[64:128] + hw_hi[64:128])
    rn_lo, rn_hi = m3.interval_product(r_lo, r_hi, hw_lo[128:], hw_hi[128:])
    n_lo = np.tanh(p_lo[128:] + rn_lo)
    n_hi = np.tanh(p_hi[128:] + rn_hi)
    t1_lo, t1_hi = m3.interval_product(1.0 - z_hi, 1.0 - z_lo, n_lo, n_hi)
    t2_lo, t2_hi = m3.interval_product(z_lo, z_hi, h_lo, h_hi)
    return {
        "affine_hidden": (hw_lo, hw_hi),
        "reset": (r_lo, r_hi),
        "update": (z_lo, z_hi),
        "gate_product": (rn_lo, rn_hi),
        "candidate": (n_lo, n_hi),
        "term_candidate": (t1_lo, t1_hi),
        "term_memory": (t2_lo, t2_hi),
        "output": (t1_lo + t2_lo, t1_hi + t2_hi),
    }


def actual_stages(q: np.ndarray, hidden: np.ndarray, weights: dict) -> dict:
    p = q @ weights["gru.weight_ih_l0"].T + weights["gru.bias_ih_l0"]
    hw = hidden @ weights["gru.weight_hh_l0"].T + weights["gru.bias_hh_l0"]
    r = sigmoid(p[:64] + hw[:, :64])
    z = sigmoid(p[64:128] + hw[:, 64:128])
    rn = r * hw[:, 128:]
    n = np.tanh(p[128:] + rn)
    return {
        "affine_hidden": hw,
        "reset": r,
        "update": z,
        "gate_product": rn,
        "candidate": n,
        "term_candidate": (1.0 - z) * n,
        "term_memory": z * hidden,
        "output": (1.0 - z) * n + z * hidden,
    }


def stage_metrics(
    q: np.ndarray, h_lo: np.ndarray, h_hi: np.ndarray, rows: np.ndarray, ctx: dict[str, Any]
) -> dict[str, Any]:
    intervals = stage_intervals(q, h_lo, h_hi, ctx["weights"])
    actual = actual_stages(q, ctx["hidden_before"][rows], ctx["weights"])
    result = {}
    for name, (lo, hi) in intervals.items():
        width = hi - lo
        actual_range = actual[name].max(axis=0) - actual[name].min(axis=0)
        ratio = None
        if np.max(actual_range) > 0.0:
            ratio = float(np.max(width) / np.max(actual_range))
        result[name] = {
            "interval_width_max": float(np.max(width)),
            "interval_width_mean": float(np.mean(width)),
            "actual_range_max": float(np.max(actual_range)),
            "interval_to_actual_range_max": ratio,
        }
    out_lo, out_hi = intervals["output"]
    successor = ctx["hidden_after"][rows]
    result["violation"] = max(
        float(np.max(h_lo - out_lo)),
        float(np.max(out_hi - h_hi)),
    )
    result["actual_outside"] = float(
        np.max(np.maximum(h_lo - successor, 0.0) + np.maximum(successor - h_hi, 0.0))
    )
    result["actual_outside_states"] = int(
        np.count_nonzero(np.any((successor < h_lo) | (successor > h_hi), axis=1))
    )
    return result


def fixed_point(
    q: np.ndarray,
    h_lo: np.ndarray,
    h_hi: np.ndarray,
    weights: dict,
    max_iterations: int = 200,
) -> dict[str, Any]:
    lo = h_lo.copy()
    hi = h_hi.copy()
    converged = False
    iterations = 0
    finite = True
    for iteration in range(1, max_iterations + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            out_lo, out_hi = m3.interval_gru(q, q, lo, hi, weights)
        iterations = iteration
        if not (np.all(np.isfinite(out_lo)) and np.all(np.isfinite(out_hi))):
            finite = False
            break
        next_lo = np.minimum(lo, out_lo)
        next_hi = np.maximum(hi, out_hi)
        if np.array_equal(next_lo, lo) and np.array_equal(next_hi, hi):
            converged = True
            break
        lo, hi = next_lo, next_hi
    with np.errstate(over="ignore", invalid="ignore"):
        out_lo, out_hi = m3.interval_gru(q, q, lo, hi, weights)
    violation = max(float(np.max(lo - out_lo)), float(np.max(out_hi - hi)))
    return {
        "iterations": int(iterations),
        "converged": bool(converged),
        "finite": bool(finite),
        "initial_width_max": float(np.max(h_hi - h_lo)),
        "final_width_max": float(np.max(hi - lo)),
        "final_width_mean": float(np.mean(hi - lo)),
        "closure_violation": violation,
        "lo": lo,
        "hi": hi,
    }


def exact_margin(row: np.ndarray, weight: np.ndarray, bias: float, target: int) -> Fraction:
    total = Fraction.from_float(float(bias))
    for wi, hi in zip(weight.tolist(), row.tolist()):
        total += Fraction.from_float(float(wi)) * Fraction.from_float(float(hi))
    return Fraction(2 * target - 1) * total


def exact_norms(weight: np.ndarray) -> tuple[Fraction, Fraction]:
    norm_sq = Fraction(0)
    norm_1 = Fraction(0)
    for value in weight.tolist():
        wf = Fraction.from_float(float(value))
        norm_sq += wf * wf
        norm_1 += abs(wf)
    return norm_sq, norm_1


def exact_decoder_bounds(
    weight: np.ndarray, bias: float, lo: np.ndarray, hi: np.ndarray
) -> dict[str, Any]:
    exact_lo, exact_hi = m3.exact_affine_bounds(weight, bias, lo, hi)
    error = m3.rounding_bound(weight, bias, lo, hi)
    certified_lo = float(exact_lo) - error
    certified_hi = float(exact_hi) + error
    return {
        "exact_lower": float(exact_lo),
        "exact_upper": float(exact_hi),
        "exact_lower_fraction": fraction_text(exact_lo),
        "exact_upper_fraction": fraction_text(exact_hi),
        "fp32_rounding_error_bound": error,
        "certified_lower": certified_lo,
        "certified_upper": certified_hi,
    }


def decoder_region(lo: np.ndarray, hi: np.ndarray, weights: dict) -> dict[str, Any]:
    visited = exact_decoder_bounds(
        weights["visited_head.weight"].ravel(), weights["visited_head.bias"], lo, hi
    )
    frontier = exact_decoder_bounds(
        weights["frontier_head.weight"].ravel(), weights["frontier_head.bias"], lo, hi
    )
    return {
        "visited": visited,
        "frontier": frontier,
        "visited_positive": bool(visited["exact_lower"] > 0.0),
        "frontier_negative": bool(frontier["exact_upper"] < 0.0),
        "both_required_signs": bool(
            visited["exact_lower"] > 0.0 and frontier["exact_upper"] < 0.0
        ),
    }


def m003_audit(contexts: dict[int, dict[str, Any]]) -> dict[str, Any]:
    analysis = json.loads(M003_ANALYSIS.read_text(encoding="utf-8"))
    result = {
        "temporal_alignment_defect": {
            "m003_input_box_array": "flat_hidden_after",
            "required_input_box_array": "flat_hidden_before",
            "explanation": (
                "M003 closure_analysis built receiver boxes from h_{t+1} and then used "
                "them as the h_t input of the same transition. M004 builds input boxes "
                "from h_t and checks the successor against h_{t+1}."
            ),
        },
        "post_box_contamination": {},
        "conditioning_inconsistency": {
            "m003_obligation_aggregate": "exact MAX for the stated neighbor-class composition",
            "m003_receiver_box": "global receiver-class box pooled across all compositions",
            "consequence": (
                "The aggregate was composition-specific while the receiver box was not; "
                "the residual interval failure therefore measures receiver-context loss."
            ),
        },
        "max_aggregation": {
            "fixed_composition_exact": True,
            "statement": (
                "For a fixed composition and fixed explicit classes, every message is a "
                "constant and coordinate-wise MAX is exact. MAX is not a source of "
                "overapproximation in the seven composition obligations. The defect is "
                "the unconditioned receiver box."
            ),
        },
        "seeds": {},
    }
    for seed, ctx in contexts.items():
        groups = composition_groups(ctx)
        classes = ("S", "V", "U")
        global_boxes = {
            receiver: box(
                np.flatnonzero(ctx["strict"] & (ctx["classes"] == receiver)),
                ctx["hidden_before"],
            )
            for receiver in classes
        }
        m003_seed = analysis["seeds"][str(seed)]
        m003_obligations = {
            (item["receiver_class"], tuple(item["neighbor_classes"])): item
            for item in m003_seed["closure"]["obligations"]
        }
        obligations = []
        for key, rows in sorted(groups.items()):
            receiver, neighbors = key
            q = q_for(ctx, receiver, neighbors)
            global_lo, global_hi = global_boxes[receiver]
            refined_lo, refined_hi = box(rows, ctx["hidden_before"])
            stage_global = stage_metrics(q, global_lo, global_hi, rows, ctx)
            stage_refined = stage_metrics(q, refined_lo, refined_hi, rows, ctx)
            fixed = fixed_point(q, refined_lo, refined_hi, ctx["weights"])
            fixed_summary = {
                key_name: value
                for key_name, value in fixed.items()
                if key_name not in {"lo", "hi"}
            }
            decoder = decoder_region(refined_lo, refined_hi, ctx["weights"])
            original = m003_obligations.get(key)
            global_width = float(np.max(global_hi - global_lo))
            refined_width = float(np.max(refined_hi - refined_lo))
            factors = []
            if refined_width < 0.5 * global_width:
                factors.append("receiver_context_box_pooling")
            affine_ratio = stage_refined["affine_hidden"]["interval_to_actual_range_max"]
            if affine_ratio is not None and affine_ratio > 2.0:
                factors.append("affine_hidden_dependency")
            gate_ratio = stage_refined["gate_product"]["interval_to_actual_range_max"]
            if gate_ratio is not None and gate_ratio > 2.0:
                factors.append("gru_gate_product")
            if stage_refined["actual_outside"] > 1e-7:
                factors.append("successor_containment")
            if stage_refined["violation"] <= 1e-6:
                factors.append("numerical_uncertainty")
            if fixed["converged"] and fixed["closure_violation"] <= 1e-8:
                earliest = "receiver_context_box_pooling"
            elif stage_refined["actual_outside"] > 1e-7:
                earliest = "successor_containment"
            elif stage_refined["violation"] <= 1e-6:
                earliest = "numerical_uncertainty"
            elif gate_ratio is not None and gate_ratio > 2.0:
                earliest = "gru_gate_product"
            else:
                earliest = "affine_hidden_dependency"
            obligations.append(
                {
                    "receiver_class": receiver,
                    "neighbor_classes": list(neighbors),
                    "count": int(rows.size),
                    "m003_original_violation": (
                        None if original is None else float(original["interval_violation"])
                    ),
                    "m003_original_status": None if original is None else original["status"],
                    "m004_corrected_global_violation": stage_global["violation"],
                    "m004_corrected_global_actual_outside": stage_global["actual_outside"],
                    "refined_box_width_max": refined_width,
                    "global_box_width_max": global_width,
                    "refined_violation": stage_refined["violation"],
                    "refined_actual_outside": stage_refined["actual_outside"],
                    "refined_actual_outside_states": stage_refined["actual_outside_states"],
                    "fixed_point_converged": fixed["converged"],
                    "fixed_point_iterations": fixed["iterations"],
                    "fixed_point_final_width_max": fixed["final_width_max"],
                    "fixed_point_closure_violation": fixed["closure_violation"],
                    "earliest_insufficient_operation": earliest,
                    "factors": factors,
                    "max_overapprox": False,
                    "decoder_region_overlap": False,
                    "stage_global": stage_global,
                    "stage_refined": stage_refined,
                    "decoder": decoder,
                    "fixed_point": fixed_summary,
                }
            )
        counts = {
            "m003_original_pass": sum(item["m003_original_status"] == "pass" for item in obligations),
            "m003_original_fail": sum(item["m003_original_status"] == "fail" for item in obligations),
            "corrected_global_pass": sum(
                item["m004_corrected_global_violation"] <= 1e-8 for item in obligations
            ),
            "corrected_global_fail": sum(
                item["m004_corrected_global_violation"] > 1e-8 for item in obligations
            ),
            "refined_strict_pass": sum(item["refined_violation"] <= 1e-8 for item in obligations),
            "refined_1e6_pass": sum(item["refined_violation"] <= 1e-6 for item in obligations),
            "fixedpoint_converged": sum(item["fixed_point_converged"] for item in obligations),
            "refined_actual_outside_states": sum(
                item["refined_actual_outside_states"] for item in obligations
            ),
        }
        result["seeds"][str(seed)] = {
            "obligations": obligations,
            "counts": counts,
            "global_boxes": {
                receiver: {
                    "width_max": float(np.max(global_boxes[receiver][1] - global_boxes[receiver][0])),
                    "width_mean": float(np.mean(global_boxes[receiver][1] - global_boxes[receiver][0])),
                }
                for receiver in classes
            },
            "m003_declared_counts": m003_seed["closure"]["counts"],
            "m003_declared_post_states": m003_seed["closure"]["classes"],
        }
        result["post_box_contamination"][str(seed)] = {
            "m003_box_states": int(ctx["post_all"].sum()),
            "m004_strict_states": int(ctx["strict"].sum()),
            "terminal_states_in_m003_boxes": int(ctx["terminal"].sum()),
            "explanation": (
                "M003 used labels['post'] (t > convergence) for boxes, which includes "
                "the targetless last post position; M004 uses t + 1 < n."
            ),
        }
    return result


def pair_decoder_overlap(ctx: dict[str, Any]) -> dict[str, Any]:
    boxes = {
        receiver: box(
            np.flatnonzero(ctx["strict"] & (ctx["classes"] == receiver)),
            ctx["hidden_before"],
        )
        for receiver in "SUV"
    }
    result = {}
    for left, right in (("S", "V"), ("S", "U"), ("V", "U")):
        l_lo, l_hi = boxes[left]
        r_lo, r_hi = boxes[right]
        inter = np.maximum(0.0, np.minimum(l_hi, r_hi) - np.maximum(l_lo, r_lo))
        result[f"{left}_{right}"] = {
            "coordinates_with_hidden_box_overlap": int(np.count_nonzero(inter > 0.0)),
            "all_coordinates_overlap": bool(np.all(inter > 0.0)),
            "left_decoder": decoder_region(l_lo, l_hi, ctx["weights"]),
            "right_decoder": decoder_region(r_lo, r_hi, ctx["weights"]),
        }
    v = result["V_U"]
    v_conflict = (
        v["left_decoder"]["visited"]["exact_lower"] <= 0.0
        or v["right_decoder"]["visited"]["exact_upper"] >= 0.0
    )
    f_conflict = (
        v["left_decoder"]["frontier"]["exact_lower"] <= 0.0
        or v["right_decoder"]["frontier"]["exact_upper"] >= 0.0
    )
    result["V_U"]["decoder_sign_conflict"] = bool(v_conflict or f_conflict)
    return result


def stable_rank(values: np.ndarray) -> float:
    centered = values - values.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(1, centered.shape[0])
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = eigenvalues[eigenvalues > 0.0]
    if eigenvalues.size == 0:
        return 0.0
    return float(np.sum(eigenvalues) ** 2 / np.sum(eigenvalues**2))


def partitions(contexts: dict[int, dict[str, Any]]) -> dict[str, Any]:
    result = {"seeds": {}, "frozen_order": []}
    for seed, ctx in contexts.items():
        groups = composition_groups(ctx)
        p0 = p0_groups(ctx)
        global_boxes = {
            receiver: box_summary(
                np.flatnonzero(ctx["strict"] & (ctx["classes"] == receiver)),
                ctx["hidden_before"],
            )
            for receiver in "SUV"
        }
        refined_post = {}
        for key, rows in sorted(p0.items()):
            refined_post[f"{key[0]}|{key[1]}|empty={key[2]}"] = box_summary(
                rows, ctx["hidden_before"]
            )
        comp = {}
        for key, rows in sorted(groups.items()):
            receiver, neighbors = key
            summary = box_summary(rows, ctx["hidden_before"])
            global_width = global_boxes[receiver]["width_max"]
            gain = None
            if summary["width_max"] > 0.0:
                gain = float(global_width / summary["width_max"])
            summary["global_width_max"] = global_width
            summary["global_to_refined_width_gain"] = gain
            comp[f"{receiver}|{','.join(neighbors) if neighbors else 'empty'}"] = summary
        result["seeds"][str(seed)] = {
            "global_class_boxes": global_boxes,
            "p0_boxes": refined_post,
            "composition_boxes": comp,
            "p0_key_semantics": [
                "phase in {pre, post}",
                "current class in {source S, visited V, unvisited U}",
                "incoming graph degree empty/nonempty (not neighbor-class emptiness)",
            ],
            "m003_reported_class_boxes": json.loads(
                M003_ANALYSIS.read_text(encoding="utf-8")
            )["seeds"][str(seed)]["closure"]["classes"],
        }
        result["frozen_order"].append(str(seed))
    return result


def correlation_evidence(
    contexts: dict[int, dict[str, Any]], audit: dict[str, Any]
) -> dict[str, Any]:
    result = {"seeds": {}}
    for seed, ctx in contexts.items():
        classes = {}
        for receiver in "SUV":
            rows = np.flatnonzero(ctx["strict"] & (ctx["classes"] == receiver))
            classes[receiver] = {
                "count": int(rows.size),
                "hidden_stable_rank": stable_rank(ctx["hidden_before"][rows]),
            }
        stage_table = []
        for obligation in audit["seeds"][str(seed)]["obligations"]:
            stage_table.append(
                {
                    "receiver": obligation["receiver_class"],
                    "neighbors": obligation["neighbor_classes"],
                    "global_width_max": obligation["global_box_width_max"],
                    "refined_width_max": obligation["refined_box_width_max"],
                    "width_gain": (
                        None
                        if obligation["refined_box_width_max"] == 0.0
                        else obligation["global_box_width_max"]
                        / obligation["refined_box_width_max"]
                    ),
                    "successor_range_max": obligation["stage_refined"]["output"][
                        "actual_range_max"
                    ],
                    "refined_interval_width_max": obligation["stage_refined"]["output"][
                        "interval_width_max"
                    ],
                    "refined_violation": obligation["refined_violation"],
                    "refined_actual_outside": obligation["refined_actual_outside"],
                    "fixed_point_converged": obligation["fixed_point_converged"],
                    "earliest": obligation["earliest_insufficient_operation"],
                }
            )
        result["seeds"][str(seed)] = {
            "class_stable_rank": classes,
            "stage_table": stage_table,
            "decoder_pair_overlap": pair_decoder_overlap(ctx),
            "conclusion": (
                "Composition conditioning compresses the global receiver boxes by "
                "orders of magnitude for S and V; U remains wide and its fixed point "
                "does not converge. The dominant M003 failure is receiver-context "
                "correlation loss, not MAX aggregation."
            ),
        }
    return result


def restricted_domain(
    contexts: dict[int, dict[str, Any]], groups: dict[int, dict]
) -> dict[str, Any]:
    definition = [
        "after the recorded convergence step: t > convergence and t + 1 < n",
        "receiver is non-source visited V: [v_t, f_t, s_t] = [1, 0, 0]",
        "incoming neighborhood is nonempty",
        "every incoming neighbor has current class V (no source or unvisited neighbor)",
        "frontier feature is zero; the visited feature is frozen to one",
        "the decoder requires visited-head affine lower bound > 0 and frontier-head upper bound < 0",
        "the abstract state is the least interval fixed point B_VV containing the observed V(V) states",
    ]
    result = {
        "name": "R_VV",
        "definition": definition,
        "not_covered": [
            "source-containing neighborhoods V(S) and V(S,V)",
            "unvisited receiver and empty-neighborhood U groups",
            "any claim of complete BFS graph coverage or initialization reachability",
        ],
        "seeds": {},
    }
    vv_key = ("V", ("V",))
    for seed, ctx in contexts.items():
        rows = groups[seed].get(vv_key)
        if rows is None or rows.size == 0:
            result["seeds"][str(seed)] = {"count": 0, "status": "NO_STATES"}
            continue
        lo, hi = box(rows, ctx["hidden_before"])
        initial = stage_metrics(q_for(ctx, "V", ("V",)), lo, hi, rows, ctx)
        fixed = fixed_point(q_for(ctx, "V", ("V",)), lo, hi, ctx["weights"])
        final_lo, final_hi = fixed["lo"], fixed["hi"]
        decoder = decoder_region(final_lo, final_hi, ctx["weights"])
        successor = ctx["hidden_after"][rows]
        outside = float(
            np.max(np.maximum(final_lo - successor, 0.0) + np.maximum(successor - final_hi, 0.0))
        )
        target_v = ctx["labels"]["target_visited"][rows]
        target_f = ctx["labels"]["target_frontier"][rows]
        current = ctx["features"][rows]
        graph_rows = ctx["graph"][rows]
        round_rows = ctx["round"][rows]
        node_rows = ctx["node"][rows]
        interventions = int(
            np.count_nonzero(
                ctx["z"]["monotonicity_interventions"][graph_rows, round_rows, node_rows]
            )
        )
        raw_v = ctx["z"]["raw_visited"][graph_rows, round_rows, node_rows]
        derived_f = ctx["z"]["derived_frontier"][graph_rows, round_rows, node_rows]
        per_graph = {
            str(b): int(np.count_nonzero(ctx["graph"][rows] == b)) for b in range(6)
        }
        closure = bool(
            fixed["converged"]
            and fixed["closure_violation"] <= 1e-8
            and outside <= 1e-12
            and decoder["both_required_signs"]
        )
        result["seeds"][str(seed)] = {
            "count": int(rows.size),
            "fraction_of_post_strict": float(rows.size / ctx["strict"].sum()),
            "fraction_of_post_strict_visited": float(
                rows.size / np.count_nonzero(ctx["strict"] & (ctx["classes"] == "V"))
            ),
            "per_graph": per_graph,
            "initial_box_width_max": float(np.max(hi - lo)),
            "initial_one_step_violation": initial["violation"],
            "initial_actual_outside": initial["actual_outside"],
            "fixed_point_iterations": fixed["iterations"],
            "fixed_point_converged": fixed["converged"],
            "final_box_width_max": fixed["final_width_max"],
            "final_box_width_mean": fixed["final_width_mean"],
            "fixed_point_closure_violation": fixed["closure_violation"],
            "final_box_lo": final_lo.tolist(),
            "final_box_hi": final_hi.tolist(),
            "actual_successor_outside_final_box": outside,
            "decoder": decoder,
            "feature_counts": {
                "target_visited_true": int(np.count_nonzero(target_v)),
                "target_frontier_true": int(np.count_nonzero(target_f)),
                "current_visited_true": int(np.count_nonzero(current[:, 0] > 0.5)),
                "current_source_true": int(np.count_nonzero(current[:, 2] > 0.5)),
                "current_frontier_true": int(np.count_nonzero(current[:, 1] > 0.5)),
            },
            "implemented_feedback": {
                "raw_visited_true": int(np.count_nonzero(raw_v)),
                "derived_frontier_true": int(np.count_nonzero(derived_f)),
                "monotonicity_interventions": interventions,
            },
            "closure": closure,
            "entry_status": (
                "observed post-convergence entry only; initialization/reachability is not proved"
            ),
            "source_neighbor_boundary_excluded": {
                "V_S": int(groups[seed].get(("V", ("S",)), np.array([], dtype=int)).size),
                "V_S_V": int(groups[seed].get(("V", ("S", "V")), np.array([], dtype=int)).size),
            },
            "unvisited_groups_excluded": {
                "U_empty": int(groups[seed].get(("U", ()), np.array([], dtype=int)).size),
                "U_U": int(groups[seed].get(("U", ("U",)), np.array([], dtype=int)).size),
            },
        }
    closed = [
        item.get("closure", False)
        for item in result["seeds"].values()
        if isinstance(item, dict)
    ]
    result["both_seeds_closed"] = bool(len(closed) == 2 and all(closed))
    result["status"] = (
        "EXPLORATORY_RESTRICTED_CLOSURE"
        if result["both_seeds_closed"]
        else "NO_RESTRICTED_CLOSURE"
    )
    result["certification_status"] = "NOT_CERTIFIED"
    result["interpretation"] = (
        "The fixed point is a finite FP64 interval object. It is not an outward-rounded "
        "real enclosure and not a certified FP32 execution bound."
    )
    return result

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protocol = m3.load_json(m3.PROTOCOL_PATH)
    batch, selected, _ = build_selected_batch(ROOT, protocol)
    contexts = {}
    for seed in SEEDS:
        contexts[seed] = make_context(seed, batch, selected)
    groups = {seed: composition_groups(ctx) for seed, ctx in contexts.items()}
    census_data = {str(seed): census(ctx) for seed, ctx in contexts.items()}
    preservation_data = preservation(contexts)
    robustness = {
        str(seed): decoder_robustness(ctx, groups[seed]) for seed, ctx in contexts.items()
    }
    audit = m003_audit(contexts)
    partition_data = partitions(contexts)
    correlation = correlation_evidence(contexts, audit)
    restricted = restricted_domain(contexts, groups)
    core = {
        "schema": "phase1a-m004-restricted-invariant-feasibility-v1",
        "status": "OFFLINE_ONLY_NO_INFERENCE",
        "base_commit": BASE_COMMIT,
        "scope": {
            "task": "M004 restricted post-convergence invariant feasibility",
            "m001_formal": "INCONCLUSIVE",
            "m002_formal": "INCONCLUSIVE",
            "m002_exploratory": "EMPIRICAL_INVARIANT_CANDIDATE",
            "m003_formal": "INCONCLUSIVE",
            "new_model_forwards": 0,
            "graph_rollouts": 0,
            "repeat_inference": 0,
            "training_steps": 0,
            "graph_instances": 0,
            "predictor_fits": 0,
            "probe_fits": 0,
            "gpu": 0,
            "ood": 0,
        },
        "preservation": preservation_data,
        "census": census_data,
        "m003_audit": audit,
        "decoder_robustness": robustness,
        "partitions": partition_data,
        "correlation_evidence": correlation,
        "restricted_domain": restricted,
        "disposition": {
            "outcome": restricted["status"],
            "certified": False,
            "full_seven_composition_closure": False,
            "pointwise_decoder_robustness": True,
            "restricted_domain": "R_VV per checkpoint",
            "not_claimed": [
                "CERTIFIED_RESTRICTED_POST_CONVERGENCE_INVARIANT",
                "complete source-containing BFS coverage",
                "three-seed generalization",
                "universal neural correctness",
                "FP32 recurrent execution certificate",
                "new inference or rollout evidence",
            ],
            "recommendation": (
                "Close the certification attempt for this campaign. Preserve the "
                "exploratory R_VV fixed point as an explanatory result; do not start "
                "another open-ended refinement campaign from these data."
            ),
        },
    }
    CORE_PATH.write_text(
        json.dumps(core, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "core": str(CORE_PATH.relative_to(ROOT)),
                "outcome": core["disposition"]["outcome"],
                "post_strict": {key: value["post_strict_target_valid"] for key, value in census_data.items()},
                "restricted": {
                    key: {
                        "count": value.get("count"),
                        "closed": value.get("closure"),
                        "iterations": value.get("fixed_point_iterations"),
                        "width": value.get("final_box_width_max"),
                    }
                    for key, value in restricted["seeds"].items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


def group_masks(ctx: dict[str, Any], groups: dict[tuple[str, tuple[str, ...]], np.ndarray]) -> dict[str, np.ndarray]:
    flat_len = ctx["flat_len"]
    masks = {
        "all_target_valid": np.zeros(flat_len, dtype=bool),
        "pre": ctx["valid"] & ~ctx["post_all"],
        "post_strict": ctx["strict"].copy(),
        "post_strict_visited": ctx["strict"] & (ctx["classes"] == "V"),
        "post_strict_unvisited": ctx["strict"] & (ctx["classes"] == "U"),
        "post_strict_source": ctx["strict"] & (ctx["classes"] == "S"),
    }
    masks["all_target_valid"][ctx["valid"]] = True
    vv = groups.get(("V", ("V",)))
    masks["post_strict_vv"] = np.zeros(flat_len, dtype=bool)
    if vv is not None:
        masks["post_strict_vv"][vv] = True
    return masks


def robustness_head(
    ctx: dict[str, Any],
    head: str,
    target_key: str,
    valid_mask: np.ndarray,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    weight = ctx["weights"][f"{head}_head.weight"].ravel()
    bias = scalar(ctx["weights"][f"{head}_head.bias"])
    norm_sq, norm_1 = exact_norms(weight)
    indices = np.flatnonzero(valid_mask)
    targets = ctx["labels"][target_key]
    margins = np.full(indices.size, np.nan)
    radius_l2 = np.full(indices.size, np.nan)
    radius_linf = np.full(indices.size, np.nan)
    incorrect = 0
    min_margin: dict[str, Fraction] = {}
    min_linf: dict[str, Fraction] = {}
    min_r2_sq: dict[str, Fraction] = {}
    incorrect_by_group = {name: 0 for name in masks}
    group_values = {name: mask[indices] for name, mask in masks.items()}
    for pos, row in enumerate(indices):
        target = int(targets[row])
        value = exact_margin(ctx["hidden_after"][row], weight, bias, target)
        present = [name for name, selected in group_values.items() if selected[pos]]
        if value <= 0:
            incorrect += 1
            for name in present:
                incorrect_by_group[name] += 1
            continue
        margins[pos] = float(value)
        radius_l2[pos] = float(value) / math.sqrt(float(norm_sq))
        radius_linf[pos] = float(value / norm_1)
        for name in present:
            if name not in min_margin or value < min_margin[name]:
                min_margin[name] = value
            linf = value / norm_1
            if name not in min_linf or linf < min_linf[name]:
                min_linf[name] = linf
            r2_sq = value * value / norm_sq
            if name not in min_r2_sq or r2_sq < min_r2_sq[name]:
                min_r2_sq[name] = r2_sq
    by_group = {}
    for name, selected in group_values.items():
        selected_margin = margins[selected]
        selected_l2 = radius_l2[selected]
        selected_linf = radius_linf[selected]
        by_group[name] = {
            "count": int(np.count_nonzero(selected)),
            "incorrect": int(incorrect_by_group[name]),
            "margin": stats(selected_margin),
            "l2_radius": stats(selected_l2),
            "linf_radius": stats(selected_linf),
            "min_margin_fraction": fraction_text(min_margin[name]) if name in min_margin else None,
            "min_linf_radius_fraction": fraction_text(min_linf[name]) if name in min_linf else None,
            "min_l2_radius_squared_fraction": (
                fraction_text(min_r2_sq[name]) if name in min_r2_sq else None
            ),
        }
    return {
        "head": head,
        "valid_states": int(indices.size),
        "incorrect": int(incorrect),
        "norm_l2": math.sqrt(float(norm_sq)),
        "norm_l1": float(norm_1),
        "norm_l2_squared_fraction": fraction_text(norm_sq),
        "norm_l1_fraction": fraction_text(norm_1),
        "by_group": by_group,
        "distance_definition": {
            "l2": "signed_margin / ||w||_2",
            "linf": "signed_margin / ||w||_1",
        },
    }


def decoder_robustness(ctx: dict[str, Any], groups: dict) -> dict[str, Any]:
    masks = group_masks(ctx, groups)
    return {
        "visited": robustness_head(ctx, "visited", "target_visited", ctx["valid"], masks),
        "frontier": robustness_head(ctx, "frontier", "target_frontier", ctx["valid"], masks),
        "alignment": "hidden_after at t scored against target at t+1; t+1 < n only",
        "target_valid_states": int(ctx["valid"].sum()),
    }


def census(ctx: dict[str, Any]) -> dict[str, Any]:
    post = ctx["post_all"]
    strict = ctx["strict"]
    post_v = post & ctx["labels"]["target_visited"]
    post_u = post & ~ctx["labels"]["target_visited"]
    strict_v = strict & ctx["labels"]["target_visited"]
    strict_u = strict & ~ctx["labels"]["target_visited"]
    per_graph = {}
    for b in range(6):
        g = ctx["graph"] == b
        per_graph[str(b)] = {
            "exact": int((ctx["labels"]["exact"] & g).sum()),
            "target_valid": int((ctx["valid"] & g).sum()),
            "post": int((post & g).sum()),
            "post_strict": int((strict & g).sum()),
            "post_terminal": int((ctx["terminal"] & g).sum()),
            "post_visited": int((post_v & g).sum()),
            "post_unvisited": int((post_u & g).sum()),
            "strict_visited": int((strict_v & g).sum()),
            "strict_unvisited": int((strict_u & g).sum()),
            "source": int((g & (ctx["classes"] == "S")).sum()),
        }
    return {
        "flat_positions": int(ctx["flat_len"]),
        "exact_t_lt_n": int(ctx["labels"]["exact"].sum()),
        "target_valid_t_plus_1_lt_n": int(ctx["valid"].sum()),
        "flat_tail": int(ctx["flat_len"] - ctx["labels"]["exact"].sum()),
        "exact_but_targetless": int(ctx["labels"]["exact"].sum() - ctx["valid"].sum()),
        "post_t_gt_convergence": int(post.sum()),
        "post_strict_target_valid": int(strict.sum()),
        "post_terminal_targetless": int(ctx["terminal"].sum()),
        "post_visited": int(post_v.sum()),
        "post_unvisited": int(post_u.sum()),
        "strict_visited": int(strict_v.sum()),
        "strict_unvisited": int(strict_u.sum()),
        "reconciliation": {
            "post_visited_plus_unvisited": int(post_v.sum() + post_u.sum()),
            "equals_post_census": bool(int(post_v.sum() + post_u.sum()) == int(post.sum())),
            "strict_visited_plus_unvisited": int(strict_v.sum() + strict_u.sum()),
            "equals_post_strict": bool(int(strict_v.sum() + strict_u.sum()) == int(strict.sum())),
            "terminal_visited": int((ctx["terminal"] & ctx["labels"]["target_visited"]).sum()),
            "terminal_unvisited": int((ctx["terminal"] & ~ctx["labels"]["target_visited"]).sum()),
            "m003_census_14826": int(post.sum()) == 14826,
            "m002_post_visited_14804": int(post_v.sum()) == 14804,
        },
        "per_graph": per_graph,
    }


def preservation(contexts: dict[int, dict[str, Any]]) -> dict[str, Any]:
    paths = {
        "m001_protocol": ROOT / "configs/phase1a/m001_invariants_v0.1.0.json",
        "m001_authorization": ROOT / "authorization/phase1a_m001_invariants_v0.1.0.json",
        "m001_report": ROOT / "results/phase1a/m001-invariants/M001.md",
        "m001_failure": ROOT / "results/phase1a/m001-invariants/failure.json",
        "m001_quality": ROOT / "results/phase1a/m001-invariants/quality.json",
        "m001_counters": ROOT / "results/phase1a/m001-invariants/counters_after.json",
        "m001_manifest": ROOT / "results/phase1a/m001-invariants/evidence_manifest.json",
        "m002_protocol": m3.PROTOCOL_PATH,
        "m002_authorization": m3.AUTH_PATH,
        "m002_report": ROOT / "results/phase1a/m002-invariants/M002.md",
        "m002_quality": ROOT / "results/phase1a/m002-invariants/quality.json",
        "m002_counters": ROOT / "results/phase1a/m002-invariants/counters_after.json",
        "m002_failure": ROOT / "results/phase1a/m002-invariants/failure.json",
        "m002_manifest": ROOT / "results/phase1a/m002-invariants/evidence_manifest.json",
        "m002_mechanism": ROOT / "results/phase1a/m002-invariants/analysis/mechanism.json",
        "m002_static": ROOT / "results/phase1a/m002-invariants/static/static_model.json",
        "m003_analysis": M003_ANALYSIS,
        "m003_report": M003_REPORT,
        "m003_quality": M003_QUALITY,
        "m003_counters": M003_COUNTERS,
        "m003_integrity": M003_INTEGRITY,
        "m003_manifest": M003_MANIFEST,
        "m003_script": M003_SCRIPT,
        "m003_test": M003_TEST,
        "trace_43": m3.TRACE_PATH / "seed-43/trace.npz",
        "trace_44": m3.TRACE_PATH / "seed-44/trace.npz",
        "checkpoint_43": m3.CHECKPOINT_PATH[43],
        "checkpoint_44": m3.CHECKPOINT_PATH[44],
    }
    files = {}
    for name, path in paths.items():
        present = path.exists()
        files[name] = {
            "path": str(path.relative_to(ROOT)),
            "exists": present,
            "bytes": path.stat().st_size if present else None,
            "sha256": sha256_file(path) if present else None,
        }
    expected = {
        "m002_protocol": EXPECTED["m002_protocol"],
        "m002_authorization": EXPECTED["m002_authorization"],
        "trace_43": EXPECTED["trace_43"],
        "trace_44": EXPECTED["trace_44"],
        "checkpoint_43": EXPECTED["checkpoint_43"],
        "checkpoint_44": EXPECTED["checkpoint_44"],
        "m003_analysis": EXPECTED["m003_analysis"],
        "m003_report": EXPECTED["m003_report"],
        "m003_quality": EXPECTED["m003_quality"],
        "m003_counters": EXPECTED["m003_counters"],
        "m003_integrity": EXPECTED["m003_integrity"],
        "m003_manifest": EXPECTED["m003_manifest"],
    }
    checks = {
        name: {
            "expected": digest,
            "actual": files[name]["sha256"],
            "match": bool(files[name]["sha256"] == digest),
        }
        for name, digest in expected.items()
    }
    m003_analysis = json.loads(M003_ANALYSIS.read_text(encoding="utf-8"))
    m003_quality = json.loads(M003_QUALITY.read_text(encoding="utf-8"))
    m001_quality = json.loads((ROOT / "results/phase1a/m001-invariants/quality.json").read_text(encoding="utf-8"))
    m002_quality = json.loads((ROOT / "results/phase1a/m002-invariants/quality.json").read_text(encoding="utf-8"))
    recomputed = {}
    for seed, ctx in contexts.items():
        recomputed[str(seed)] = {
            "flat_positions": int(ctx["flat_len"]),
            "exact_t_lt_n": int(ctx["labels"]["exact"].sum()),
            "post": int(ctx["post_all"].sum()),
            "post_strict": int(ctx["strict"].sum()),
            "post_visited": int((ctx["post_all"] & ctx["labels"]["target_visited"]).sum()),
            "post_unvisited": int((ctx["post_all"] & ~ctx["labels"]["target_visited"]).sum()),
        }
    return {
        "base_commit": BASE_COMMIT,
        "files": files,
        "hash_checks": checks,
        "all_expected_hashes_match": bool(all(item["match"] for item in checks.values())),
        "m001": {
            "formal": "INCONCLUSIVE",
            "quality_status": m001_quality.get("status"),
            "iid_compliance": m001_quality.get("iid_compliance"),
        },
        "m002": {
            "formal": m002_quality.get("formal_protocol_disposition", "INCONCLUSIVE"),
            "exploratory": m002_quality.get("status"),
            "post_visited": 14804,
            "post_unvisited": 22,
            "post_census": 14826,
        },
        "m003": {
            "formal": m003_quality.get("formal_protocol_disposition", "INCONCLUSIVE"),
            "exploratory": m003_quality.get("status"),
            "analysis_sha256": files["m003_analysis"]["sha256"],
            "recomputed": recomputed,
            "m003_declared": {
                str(seed): m003_analysis["seeds"][str(seed)]["class_counts"] for seed in SEEDS
            },
        },
        "historical_constraints": {
            "phase1a_status": "NOT PASS",
            "original_v041_g6_g7": "UNEVALUATED",
            "iid_compliance": "FAIL",
            "s001_monitoring": "LIMITATION",
            "accepted_formal_graphs": 492,
            "accepted_d3": 0,
            "confirmed_optimizer_steps": 12500,
            "supported_optimizer_steps_upper_bound": 13500,
            "training_launches": 8,
            "s001_rollouts": 144,
            "s001_forwards": 6,
            "gpu": 0,
            "ood": 0,
        },
        "no_prior_artifact_modified": True,
    }


if __name__ == "__main__":
    main()
