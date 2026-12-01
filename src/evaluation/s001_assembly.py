"""Assemble S001 metrics from persisted predictions only, never from inference."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

import numpy as np

from data.dataset import file_sha256
from evaluation.phase1a_checkpoint import diagnostic_metrics
from evaluation.phase1a_s001 import MODES, SEEDS, SPLIT


def _read_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name]) for name in archive.files}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _balanced_accuracy(target: np.ndarray, prediction: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    selected_target = target[valid].astype(bool)
    selected_prediction = prediction[valid].astype(bool)
    positive = int(selected_target.sum())
    negative = int((~selected_target).sum())
    true_positive = int((selected_target & selected_prediction).sum())
    true_negative = int((~selected_target & ~selected_prediction).sum())
    tpr = _rate(true_positive, positive)
    tnr = _rate(true_negative, negative)
    balanced = None if tpr is None or tnr is None else (tpr + tnr) / 2
    return {
        "positive": positive,
        "negative": negative,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": negative - true_negative,
        "false_negative": positive - true_positive,
        "tpr": tpr,
        "tnr": tnr,
        "balanced_accuracy": balanced,
    }


def _margin_stats(values: np.ndarray) -> dict[str, Any]:
    flat = values.reshape(-1).astype(np.float64)
    if flat.size == 0:
        return {"count": 0, "min": None, "median": None, "p5": None}
    return {
        "count": int(flat.size),
        "min": float(np.min(flat)),
        "median": float(np.median(flat)),
        "p5": float(np.percentile(flat, 5.0)),
    }


def _margin_report(graphs: dict[str, np.ndarray], arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    target = graphs["target_visited"].astype(bool)
    node_mask = graphs["node_mask"].astype(bool)
    time_mask = graphs["time_mask"].astype(bool)
    num_nodes = graphs["num_nodes"].astype(np.int64)
    convergence = graphs["convergence_step"].astype(np.int64)
    report: dict[str, Any] = {}
    for mode in MODES:
        logits = arrays[f"{mode}_raw_logits"].astype(np.float64)
        batch, horizon, _width = logits.shape
        all_values: list[np.ndarray] = []
        positive_values: list[np.ndarray] = []
        negative_values: list[np.ndarray] = []
        near_values: list[np.ndarray] = []
        after_values: list[np.ndarray] = []
        instances: list[dict[str, Any]] = []
        round_values: list[list[np.ndarray]] = [[] for _ in range(horizon)]
        for index in range(batch):
            n = int(num_nodes[index])
            terminal = int(convergence[index])
            valid = node_mask[index, :n][None, :] & time_mask[index, :n][:, None]
            margin = (2.0 * target[index, :n, :n].astype(np.float64) - 1.0) * logits[index, :n, :n]
            selected = margin[valid]
            if selected.size == 0:
                raise RuntimeError("S001 margin has no eligible entries")
            signed = target[index, :n, :n][valid]
            positive = selected[signed]
            negative = selected[~signed]
            near_rounds = [value for value in (terminal - 1, terminal, terminal + 1) if 1 <= value <= n]
            near = margin[np.asarray(near_rounds, dtype=np.int64) - 1][valid[np.asarray(near_rounds, dtype=np.int64) - 1]]
            after_rounds = [value for value in range(1, n + 1) if value > terminal]
            after = margin[np.asarray(after_rounds, dtype=np.int64) - 1][valid[np.asarray(after_rounds, dtype=np.int64) - 1]] if after_rounds else np.asarray([], dtype=np.float64)
            instance = {
                "graph_id": str(graphs["graph_id"][index]),
                "num_nodes": n,
                "actual_depth": int(graphs["depth"][index]),
                "convergence_round": terminal,
                "all": _margin_stats(selected),
                "positive": _margin_stats(positive),
                "negative": _margin_stats(negative),
                "near_convergence": _margin_stats(near),
                "after_convergence": _margin_stats(after),
            }
            instances.append(instance)
            all_values.append(selected)
            positive_values.append(positive)
            negative_values.append(negative)
            near_values.append(near)
            after_values.append(after)
            for round_index in range(n):
                round_values[round_index].append(margin[round_index][valid[round_index]])
        all_flat = np.concatenate(all_values)
        per_round = []
        for round_index, values in enumerate(round_values, start=1):
            if values:
                per_round.append({"round": round_index, **_margin_stats(np.concatenate(values))})
        report[mode] = {
            "definition": "margin = (2 * target - 1) * raw_visited_logit",
            "all": _margin_stats(all_flat),
            "positive": _margin_stats(np.concatenate(positive_values)) if positive_values else {"count": 0},
            "negative": _margin_stats(np.concatenate(negative_values)) if negative_values else {"count": 0},
            "instance_min": _margin_stats(np.asarray([item["all"]["min"] for item in instances], dtype=np.float64)),
            "instance_median": _margin_stats(np.asarray([item["all"]["median"] for item in instances], dtype=np.float64)),
            "instance_p5": _margin_stats(np.asarray([item["all"]["p5"] for item in instances], dtype=np.float64)),
            "near_convergence": _margin_stats(np.concatenate(near_values)) if near_values else {"count": 0},
            "after_convergence": _margin_stats(np.concatenate(after_values)) if after_values else {"count": 0},
            "per_round": per_round,
            "instances": instances,
        }
    return report


def _error_partition(
    target: np.ndarray, prediction: np.ndarray, node_mask: np.ndarray, time_mask: np.ndarray, convergence: np.ndarray
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(target.shape[0]):
        n = int(node_mask[index].sum())
        terminal = int(convergence[index])
        valid = node_mask[index, :n][None, :] & time_mask[index, :n][:, None]
        errors = prediction[index, :n, :n].astype(bool) != target[index, :n, :n].astype(bool)
        errors &= valid
        rounds = np.arange(1, n + 1)
        before = int(errors[rounds < terminal].sum())
        at = int(errors[rounds == terminal].sum())
        after = int(errors[rounds > terminal].sum())
        first = None
        if errors.any():
            first = int(np.argwhere(errors)[0, 0]) + 1
        rows.append({
            "errors_before_convergence": before,
            "errors_at_convergence": at,
            "errors_after_convergence": after,
            "first_error_round": first,
            "total_errors": int(errors.sum()),
        })
    return rows


def _enrich_per_graph(
    graphs: dict[str, np.ndarray], arrays: dict[str, np.ndarray], per_graph: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    target = graphs["target_visited"].astype(bool)
    node_mask = graphs["node_mask"].astype(bool)
    time_mask = graphs["time_mask"].astype(bool)
    enriched: list[dict[str, Any]] = []
    for index, original in enumerate(per_graph):
        row = dict(original)
        n = int(graphs["num_nodes"][index])
        valid = node_mask[index, :n][None, :] & time_mask[index, :n][:, None]
        for mode in MODES:
            mode_row = dict(row[mode])
            raw = arrays[f"{mode}_raw_visited"].astype(bool)
            corrected = arrays[f"{mode}_corrected_visited"].astype(bool)
            mode_row["raw_balanced_accuracy"] = _balanced_accuracy(target[index, :n, :n], raw[index, :n, :n], valid)
            mode_row["corrected_balanced_accuracy"] = _balanced_accuracy(target[index, :n, :n], corrected[index, :n, :n], valid)
            mode_row["error_partition"] = _error_partition(
                target[index : index + 1, :n, :n],
                raw[index : index + 1, :n, :n],
                node_mask[index : index + 1, :n],
                time_mask[index : index + 1, : n],
                graphs["convergence_step"][index : index + 1],
            )[0]
            mode_row["corrected_error_partition"] = _error_partition(
                target[index : index + 1, :n, :n],
                corrected[index : index + 1, :n, :n],
                node_mask[index : index + 1, :n],
                time_mask[index : index + 1, :n],
                graphs["convergence_step"][index : index + 1],
            )[0]
            mode_row["first_erroneous_round"] = mode_row["first_error_round"]
            if mode_row["first_raw_error_round"] is not None:
                mode_row["first_erroneous_round"] = mode_row["first_raw_error_round"]
            if mode_row["corrected_error_partition"]["first_error_round"] is not None:
                mode_row["first_erroneous_round"] = mode_row["corrected_error_partition"]["first_error_round"]
            row[mode] = mode_row
        row["structure_id"] = str(graphs["structure_id"][index])
        row["source_label"] = str(graphs["source_label"][index])
        row["actual_depth"] = int(graphs["depth"][index])
        row["convergence_round"] = int(graphs["convergence_step"][index])
        row["eligible_node_rounds"] = int(valid.sum())
        row["first_erroneous_round"] = min(
            (
                row[mode]["first_erroneous_round"]
                for mode in MODES
                if row[mode]["first_erroneous_round"] is not None
            ),
            default=None,
        )
        enriched.append(row)
    return enriched


def _comparisons(per_graph: list[dict[str, Any]]) -> dict[str, Any]:
    path_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tree_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_graph:
        if row["family"] == "path":
            path_groups[row["structure_id"]].append(row)
        elif row["family"] == "tree":
            tree_groups[row["structure_id"]].append(row)
    path: list[dict[str, Any]] = []
    for structure, members in sorted(path_groups.items()):
        ordered = sorted(members, key=lambda item: int(item["source"]))
        path.append({
            "structure_id": structure,
            "num_nodes": int(ordered[0]["num_nodes"]),
            "sources": [
                {
                    "source": int(item["source"]),
                    "actual_depth": int(item["actual_depth"]),
                    "exact_oracle": bool(item["oracle"]["graph_exact"]),
                    "exact_autonomous": bool(item["autonomous"]["graph_exact"]),
                    "corrected_state_errors": int(item["autonomous"]["corrected_state_errors"]),
                    "raw_state_errors": int(item["autonomous"]["raw_state_errors"]),
                }
                for item in ordered
            ],
        })
    tree: list[dict[str, Any]] = []
    for structure, members in sorted(tree_groups.items()):
        ordered = sorted(members, key=lambda item: int(item["source"]))
        tree.append({
            "structure_id": structure,
            "num_nodes": int(ordered[0]["num_nodes"]),
            "root_depth": int(ordered[0]["actual_depth"]) if ordered[0]["source_label"] == "backbone_root" else int(ordered[-1]["actual_depth"]),
            "sources": [
                {
                    "source": int(item["source"]),
                    "source_label": str(item["source_label"]),
                    "actual_depth": int(item["actual_depth"]),
                    "exact_oracle": bool(item["oracle"]["graph_exact"]),
                    "exact_autonomous": bool(item["autonomous"]["graph_exact"]),
                    "corrected_state_errors": int(item["autonomous"]["corrected_state_errors"]),
                    "raw_state_errors": int(item["autonomous"]["raw_state_errors"]),
                }
                for item in ordered
            ],
        })
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_size_depth: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in tree:
        root = next(member for member in item["sources"] if member["source_label"] == "backbone_root")
        by_size[int(item["num_nodes"])].append(item)
        by_depth[int(root["actual_depth"])].append(item)
        by_size_depth[(int(item["num_nodes"]), int(root["actual_depth"]))].append(item)
    return {
        "path_matched_sources": path,
        "tree_root_vs_endpoint": tree,
        "tree_fixed_root_depth": [
            {"root_depth": depth, "structures": [item["structure_id"] for item in items]}
            for depth, items in sorted(by_depth.items())
        ],
        "tree_fixed_size": [
            {"num_nodes": size, "root_depths": [int(next(member for member in item["sources"] if member["source_label"] == "backbone_root")["actual_depth"]) for item in items]}
            for size, items in sorted(by_size.items())
        ],
        "tree_size_depth_cells": [
            {"num_nodes": size, "root_depth": depth, "structures": [item["structure_id"] for item in items]}
            for (size, depth), items in sorted(by_size_depth.items())
        ],
    }


def _failure_taxonomy(per_graph: list[dict[str, Any]]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    modes: Counter[str] = Counter()
    for row in per_graph:
        for mode in MODES:
            mode_row = row[mode]
            if mode_row["graph_exact"] and mode_row["corrected_state_errors"] == 0:
                continue
            failures.append({
                "graph_id": row["graph_id"],
                "seed": row.get("seed"),
                "mode": mode,
                "family": row["family"],
                "num_nodes": int(row["num_nodes"]),
                "source": int(row["source"]),
                "actual_depth": int(row["actual_depth"]),
                "graph_exact": bool(mode_row["graph_exact"]),
                "raw_state_errors": int(mode_row["raw_state_errors"]),
                "corrected_state_errors": int(mode_row["corrected_state_errors"]),
                "first_error_round": mode_row["first_erroneous_round"],
                "reach_errors": mode_row["reach_errors"],
                "unreachable_false_positive_nodes": mode_row["unreachable_false_positive_nodes"],
            })
            modes[mode] += 1
    return {
        "status": "NO_OBSERVED_FAILURE" if not failures else "OBSERVED_FAILURE",
        "failure_count": len(failures),
        "mode_counts": dict(modes),
        "failures": failures,
    }


def _summary(metrics_by_seed: dict[int, dict[str, Any]], per_graph: list[dict[str, Any]]) -> dict[str, Any]:
    seeds: dict[str, Any] = {}
    totals = {mode: {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "exact": 0, "state_errors": 0} for mode in MODES}
    for seed, metrics in metrics_by_seed.items():
        item: dict[str, Any] = {}
        for mode in MODES:
            values = metrics["modes"][mode]
            balanced = values["corrected_visited"] if mode == "autonomous" else values["raw_visited"]
            raw = values["raw_visited"]
            exact = values["graph_exact_first_reach"]
            item[mode] = {
                "raw_balanced_accuracy": raw["balanced_accuracy"],
                "corrected_balanced_accuracy": values["corrected_visited"]["balanced_accuracy"],
                "raw_state_errors": raw["state_errors"],
                "corrected_state_errors": values["corrected_visited"]["state_errors"],
                "graph_exact": exact,
                "raw_graph_exact": values["raw_graph_exact_first_reach"],
                "monotonicity_interventions": values["monotonicity_interventions"],
                "reach_errors": values["reach_errors"],
                "frontier_derived": values["derived_frontier"],
                "frontier_auxiliary": values["auxiliary_frontier"],
                "predicted_convergence": values["convergence_agreement"],
            }
            totals[mode]["tp"] += int(balanced["true_positive"])
            totals[mode]["tn"] += int(balanced["true_negative"])
            totals[mode]["fp"] += int(balanced["false_positive"])
            totals[mode]["fn"] += int(balanced["false_negative"])
            totals[mode]["exact"] += int(exact["numerator"])
            totals[mode]["state_errors"] += int(values["corrected_visited"]["state_errors"])
        seeds[str(seed)] = item
    pooled = {}
    for mode, counts in totals.items():
        tpr = _rate(counts["tp"], counts["tp"] + counts["fn"])
        tnr = _rate(counts["tn"], counts["tn"] + counts["fp"])
        pooled[mode] = {
            **counts,
            "tpr": tpr,
            "tnr": tnr,
            "balanced_accuracy": None if tpr is None or tnr is None else (tpr + tnr) / 2,
            "exact_rate": _rate(counts["exact"], 144),
        }
    return {
        "status": "ASSEMBLED",
        "split": SPLIT,
        "primary_pairs": 144,
        "seeds": seeds,
        "pooled": pooled,
        "per_graph_count": len(per_graph),
    }


def assemble_s001_campaign(
    output: Path,
    protocol: dict[str, Any],
    protocol_hash: str,
    authorization: dict[str, Any],
    *,
    dataset_dir: Path,
) -> dict[str, Any]:
    del dataset_dir
    graphs = _read_npz(output / "graphs.npz")
    predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for seed in SEEDS:
        predictions[seed] = {}
        for mode in MODES:
            path = output / f"seed{seed}_{mode}.npz"
            if not path.exists():
                raise RuntimeError(f"missing persisted prediction {path.name}")
            predictions[seed][mode] = _read_npz(path)
    metrics_by_seed: dict[int, dict[str, Any]] = {}
    margins_by_seed: dict[int, dict[str, Any]] = {}
    combined_per_graph: list[dict[str, Any]] = []
    for seed in SEEDS:
        arrays = {key: value.copy() for key, value in graphs.items()}
        for mode in MODES:
            for key, value in predictions[seed][mode].items():
                if key.startswith(f"{mode}_"):
                    arrays[key] = value
        metrics = diagnostic_metrics(
            arrays,
            evaluation_weights=(
                protocol["evaluation"]["loss_weights"]["visited_positive"],
                protocol["evaluation"]["loss_weights"]["frontier_positive"],
                protocol["evaluation"]["loss_weights"]["frontier_auxiliary_scale"],
            ),
        )
        margins = _margin_report(graphs, arrays)
        enriched = _enrich_per_graph(graphs, arrays, metrics["per_graph"])
        for row in enriched:
            row["seed"] = seed
        combined_per_graph.extend(enriched)
        metrics["per_graph"] = enriched
        metrics_by_seed[seed] = metrics
        margins_by_seed[seed] = margins
        _write_json(output / f"metrics_seed{seed}.json", metrics)
        _write_json(output / f"margins_seed{seed}.json", margins)
    summary = _summary(metrics_by_seed, combined_per_graph)
    comparisons = _comparisons(combined_per_graph)
    taxonomy = _failure_taxonomy(combined_per_graph)
    _write_json(output / "summary.json", summary)
    _write_json(output / "comparisons.json", comparisons)
    _write_json(output / "failure_taxonomy.json", taxonomy)
    _write_json(output / "assembly.json", {
        "status": "COMPLETE",
        "protocol_sha256": protocol_hash,
        "authorization_sha256": authorization.get("authorization_sha256"),
        "prediction_files": [f"seed{seed}_{mode}.npz" for seed in SEEDS for mode in MODES],
        "prediction_sha256": {
            f"seed{seed}_{mode}.npz": file_sha256(output / f"seed{seed}_{mode}.npz")
            for seed in SEEDS
            for mode in MODES
        },
        "graphs_sha256": file_sha256(output / "graphs.npz"),
        "metrics_sha256": {f"seed{seed}": file_sha256(output / f"metrics_seed{seed}.json") for seed in SEEDS},
        "margins_sha256": {f"seed{seed}": file_sha256(output / f"margins_seed{seed}.json") for seed in SEEDS},
        "summary_sha256": file_sha256(output / "summary.json"),
        "comparisons_sha256": file_sha256(output / "comparisons.json"),
        "failure_taxonomy_sha256": file_sha256(output / "failure_taxonomy.json"),
        "post_inference_assembly": True,
    })
    return {"status": "COMPLETE", "summary": summary["status"], "failure_taxonomy": taxonomy["status"]}
