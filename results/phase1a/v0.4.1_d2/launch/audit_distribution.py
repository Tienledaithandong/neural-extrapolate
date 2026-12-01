"""Descriptive D2-versus-D1 distribution audit; no inferential tests."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from algorithms.graph import SparseGraph
from data.dataset import dataset_content_hash, file_sha256

D1 = ROOT / "data" / "phase1a" / "v0.4.1-d1"
D2 = ROOT / "data" / "phase1a" / "v0.4.1-d2"
OUT = ROOT / "results" / "phase1a" / "v0.4.1_d2" / "distribution_audit.json"
MD = ROOT / "results" / "phase1a" / "v0.4.1_d2" / "DISTRIBUTION_AUDIT.md"


def _load(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {key: np.array(loaded[key], copy=True) for key in loaded.files}


def _reconstruct(inputs: dict[str, np.ndarray], manifest: dict[str, Any], index: int) -> SparseGraph:
    start = int(inputs["arc_ptr"][index])
    stop = int(inputs["arc_ptr"][index + 1])
    return SparseGraph(
        int(inputs["num_nodes"][index]),
        inputs["edge_index"][:, start:stop].copy(),
        inputs["edge_weight"][start:stop].copy(),
        directed=bool(manifest["instances"][index]["directed"]),
    )


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "min": float(np.min(array)),
        "q1": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "q3": float(np.percentile(array, 75)),
        "max": float(np.max(array)),
    }


def _ks(left: list[float], right: list[float]) -> float:
    a = np.sort(np.asarray(left, dtype=np.float64))
    b = np.sort(np.asarray(right, dtype=np.float64))
    grid = np.unique(np.concatenate([a, b]))
    ca = np.searchsorted(a, grid, side="right") / a.size
    cb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(ca - cb)))


def _cliffs(left: list[float], right: list[float]) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    greater = sum(float(np.sum(a_i > b)) for a_i in a)
    less = sum(float(np.sum(a_i < b)) for a_i in a)
    return float((greater - less) / (a.size * b.size))


def _smd(left: list[float], right: list[float]) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    pooled = math.sqrt((float(np.var(a, ddof=1)) + float(np.var(b, ddof=1))) / 2.0)
    if pooled == 0.0:
        return 0.0
    return float((float(np.mean(a)) - float(np.mean(b))) / pooled)


def _tv(left: dict[str, int], right: dict[str, int]) -> float:
    keys = sorted(set(left) | set(right))
    total_left = sum(left.values())
    total_right = sum(right.values())
    return 0.5 * sum(
        abs(left.get(key, 0) / total_left - right.get(key, 0) / total_right) for key in keys
    )


def _compare(d2: dict[str, Any], d1: dict[str, Any]) -> dict[str, Any]:
    numeric = (
        "num_nodes",
        "num_arcs",
        "density",
        "depth",
        "mean_degree",
        "unreachable_fraction",
        "reachable_fraction",
        "weak_components",
    )
    comparison: dict[str, Any] = {
        "categorical": {
            "family_counts": {"d2": d2["family_counts"], "d1": d1["family_counts"], "total_variation": _tv(d2["family_counts"], d1["family_counts"])},
            "directed_counts": {"d2": d2["directed_counts"], "d1": d1["directed_counts"], "total_variation": _tv(d2["directed_counts"], d1["directed_counts"])},
        },
        "numeric": {},
    }
    for field in numeric:
        left = [float(value) for value in d2["values"][field]]
        right = [float(value) for value in d1["values"][field]]
        comparison["numeric"][field] = {
            "d2_mean": float(np.mean(left)),
            "d1_mean": float(np.mean(right)),
            "mean_difference_d2_minus_d1": float(np.mean(left) - np.mean(right)),
            "median_difference_d2_minus_d1": float(np.median(left) - np.median(right)),
            "standardized_mean_difference": _smd(left, right),
            "cliffs_delta_d2_over_d1": _cliffs(left, right),
            "ks_statistic": _ks(left, right),
        }
    return comparison


def _dataset_metrics(directory: Path, split: str) -> dict[str, Any]:
    inputs = _arrays(directory / "inputs.npz")
    targets = _arrays(directory / "targets.npz")
    manifest = _load(directory / "manifest.json")
    selected = [i for i, value in enumerate(inputs["split"]) if str(value) == split]
    values: dict[str, list[float]] = {
        key: []
        for key in (
            "num_nodes",
            "num_arcs",
            "density",
            "depth",
            "mean_degree",
            "unreachable_fraction",
            "reachable_fraction",
            "weak_components",
        )
    }
    family_counts: Counter[str] = Counter()
    directed_counts: Counter[str] = Counter()
    structure_hashes: list[str] = []
    depths: list[int] = []
    family_details: dict[str, dict[str, Any]] = {}
    for index in selected:
        graph = _reconstruct(inputs, manifest, index)
        n = graph.num_nodes
        m = graph.num_arcs
        depth = int(targets["depth"][index])
        reachable = np.asarray(targets["reachable"][index, :n], dtype=bool)
        reachable_count = int(np.sum(reachable))
        nx_graph = graph.to_networkx()
        if graph.directed:
            components = nx.number_weakly_connected_components(nx_graph)
        else:
            components = nx.number_connected_components(nx_graph)
        degrees = [int(value) for _, value in nx_graph.degree()]
        family = str(inputs["family"][index])
        family_counts[family] += 1
        directed_counts[str(bool(graph.directed)).lower()] += 1
        structure_hashes.append(graph.structure_hash())
        depths.append(depth)
        values["num_nodes"].append(float(n))
        values["num_arcs"].append(float(m))
        values["density"].append(float(m / (n * (n - 1))))
        values["depth"].append(float(depth))
        values["mean_degree"].append(float(np.mean(degrees)))
        values["unreachable_fraction"].append(float(1.0 - reachable_count / n))
        values["reachable_fraction"].append(float(reachable_count / n))
        values["weak_components"].append(float(components))
        bucket = family_details.setdefault(
            family, {"count": 0, "num_nodes": [], "depth": [], "unreachable_fraction": []}
        )
        bucket["count"] += 1
        bucket["num_nodes"].append(n)
        bucket["depth"].append(depth)
        bucket["unreachable_fraction"].append(float(1.0 - reachable_count / n))
    family_table = {
        family: {
            "count": int(item["count"]),
            "num_nodes_median": float(np.median(item["num_nodes"])),
            "depth_median": float(np.median(item["depth"])),
            "unreachable_fraction_mean": float(np.mean(item["unreachable_fraction"])),
        }
        for family, item in sorted(family_details.items())
    }
    return {
        "dataset": directory.name,
        "split": split,
        "count": len(selected),
        "content_sha256": dataset_content_hash(inputs, targets),
        "manifest_sha256": file_sha256(directory / "manifest.json"),
        "family_counts": dict(sorted(family_counts.items())),
        "family_table": family_table,
        "directed_counts": dict(sorted(directed_counts.items())),
        "depth_histogram": {str(key): int(value) for key, value in sorted(Counter(depths).items())},
        "unique_structure_hashes": len(set(structure_hashes)),
        "structure_hashes": structure_hashes,
        "summary": {key: _summary(value) for key, value in values.items()},
        "values": values,
    }


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _table(rows: Sequence[tuple[str, ...]]) -> list[str]:
    header = rows[0]
    divider = tuple("---" for _ in header)
    body = [header, divider, *rows[1:]]
    return ["| " + " | ".join(row) + " |" for row in body]


def main() -> int:
    d2 = _dataset_metrics(D2, "development_diagnostic")
    d1_validation = _dataset_metrics(D1, "validation_iid")
    d1_train = _dataset_metrics(D1, "train")
    comparisons = {
        "D2_vs_D1_validation_iid": _compare(d2, d1_validation),
        "D2_vs_D1_train": _compare(d2, d1_train),
    }
    d2_hashes = set(d2["structure_hashes"])
    d1_hashes = set(d1_validation["structure_hashes"] + d1_train["structure_hashes"])
    overlap = sorted(d2_hashes & d1_hashes)
    audit: dict[str, Any] = {
        "status": "DESCRIPTIVE_ONLY",
        "generated_at": "2026-12-01T08:30:00Z",
        "reference": "D1 validation_iid is the primary descriptive reference; D1 train is secondary context.",
        "datasets": {"D2": d2, "D1_validation_iid": d1_validation, "D1_train": d1_train},
        "comparisons": comparisons,
        "structure_overlap": {
            "d2_vs_all_D1_exact_structure_hashes": len(overlap),
            "overlap_examples": overlap[:5],
            "d2_unique_structure_hashes": d2["unique_structure_hashes"],
        },
        "caveats": [
            "D2 is a near-OOD development diagnostic split, not a randomized or isolated intervention on BFS depth.",
            "D2 differs from D1 simultaneously in graph size, depth, family mix, directedness, density, and reachability; no exclusive depth attribution is supported.",
            "All quantities are descriptive over 120 D2 graphs and 120 D1 validation graphs; no p-values, confidence intervals, or population claims are made.",
            "Exact structure-hash overlap is a necessary uniqueness check, not a proof of distributional independence.",
            "The D1 train split is shown for context only and was not used to select D2.",
        ],
    }
    for dataset_key in ("D2", "D1_validation_iid", "D1_train"):
        audit["datasets"][dataset_key].pop("structure_hashes")
    OUT.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    lines: list[str] = [
        "# D2 descriptive distribution audit",
        "",
        "Status: **descriptive only**. D2 is a near-OOD development diagnostic split, not an isolated depth intervention.",
        "",
        "No p-values or population claims are reported. D1 validation_iid is the primary reference; D1 train is context.",
        "",
        "## Coverage",
        "",
    ]
    rows = [("quantity", "D2", "D1 validation_iid", "D1 train")]
    for field, label in (
        ("count", "graphs"),
        ("unique_structure_hashes", "unique structures"),
    ):
        rows.append((label, str(d2[field]), str(d1_validation[field]), str(d1_train[field])))
    for field, label in (
        ("num_nodes", "nodes"),
        ("num_arcs", "stored arcs"),
        ("density", "density"),
        ("depth", "BFS depth"),
        ("mean_degree", "mean total degree"),
        ("unreachable_fraction", "unreachable fraction"),
        ("weak_components", "weak components"),
    ):
        rows.append((
            label,
            f"{_fmt(d2['summary'][field]['mean'])} ({_fmt(d2['summary'][field]['min'], 0)}-{_fmt(d2['summary'][field]['max'], 0)})",
            f"{_fmt(d1_validation['summary'][field]['mean'])} ({_fmt(d1_validation['summary'][field]['min'], 0)}-{_fmt(d1_validation['summary'][field]['max'], 0)})",
            f"{_fmt(d1_train['summary'][field]['mean'])} ({_fmt(d1_train['summary'][field]['min'], 0)}-{_fmt(d1_train['summary'][field]['max'], 0)})",
        ))
    lines.extend(_table(rows))
    lines.extend([
        "",
        "## Family allocation",
        "",
    ])
    family_keys = sorted(set(d2["family_counts"]) | set(d1_validation["family_counts"]) | set(d1_train["family_counts"]))
    family_rows = [("family", "D2", "D1 validation_iid", "D1 train")]
    for family in family_keys:
        family_rows.append((
            family,
            str(d2["family_counts"].get(family, 0)),
            str(d1_validation["family_counts"].get(family, 0)),
            str(d1_train["family_counts"].get(family, 0)),
        ))
    lines.extend(_table(family_rows))
    lines.extend([
        "",
        "## Depth and size distributions",
        "",
        "D2 depth histogram: " + json.dumps(d2["depth_histogram"], sort_keys=True),
        "",
        "D1 validation depth histogram: " + json.dumps(d1_validation["depth_histogram"], sort_keys=True),
        "",
        "## Descriptive contrasts versus D1 validation_iid",
        "",
    ])
    contrast_rows = [("quantity", "mean diff (D2-D1)", "SMD", "Cliff delta", "KS D")]
    for field, label in (
        ("num_nodes", "nodes"),
        ("num_arcs", "arcs"),
        ("density", "density"),
        ("depth", "depth"),
        ("mean_degree", "mean degree"),
        ("unreachable_fraction", "unreachable fraction"),
        ("weak_components", "weak components"),
    ):
        item = comparisons["D2_vs_D1_validation_iid"]["numeric"][field]
        contrast_rows.append((
            label,
            _fmt(item["mean_difference_d2_minus_d1"]),
            _fmt(item["standardized_mean_difference"]),
            _fmt(item["cliffs_delta_d2_over_d1"]),
            _fmt(item["ks_statistic"], 3),
        ))
    lines.extend(_table(contrast_rows))
    cat = comparisons["D2_vs_D1_validation_iid"]["categorical"]
    lines.extend([
        "",
        f"Family total-variation distance: {_fmt(cat['family_counts']['total_variation'], 3)}. Directedness total-variation distance: {_fmt(cat['directed_counts']['total_variation'], 3)}.",
        "",
        f"Exact structure-hash overlap with all D1 graphs: {len(overlap)} of {d2['count']} D2 graphs.",
        "",
        "## Caveats",
        "",
        *[f"- {item}" for item in audit["caveats"]],
        "",
    ])
    MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": audit["status"],
        "D2": {k: d2[k] for k in ("count", "family_counts", "depth_histogram", "unique_structure_hashes")},
        "D1_validation_iid": {k: d1_validation[k] for k in ("count", "family_counts", "depth_histogram", "unique_structure_hashes")},
        "overlap": len(overlap),
        "audit_sha256": file_sha256(OUT),
        "markdown_sha256": file_sha256(MD),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())