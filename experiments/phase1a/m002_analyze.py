"""Offline M002 mechanistic analysis from persisted traces; no model inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m001_trace import (
    build_selected_batch,
    load_frozen_checkpoint,
    load_json,
    sha256_file,
)

PRIMARY = ROOT / "results/phase1a/m002-invariants/primary"
SEEDS = (43, 44)


def _load_weights(seed: int, protocol: dict) -> dict[str, np.ndarray]:
    path = ROOT / f"results/phase1a/recovery-r00{seed - 41}/checkpoint.pt"
    model = load_frozen_checkpoint(
        path,
        seed,
        str(protocol["frozen_identities"]["recovery_protocol_sha256"]),
        str(protocol["frozen_identities"]["training_view_manifest_sha256"]),
    )
    return {name: value.detach().cpu().numpy().astype(np.float64) for name, value in model.state_dict().items()}


def _encoder(features: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    hidden = np.maximum(features @ weights["encoder.0.weight"].T + weights["encoder.0.bias"], 0.0)
    return np.maximum(hidden @ weights["encoder.2.weight"].T + weights["encoder.2.bias"], 0.0)


def _message(encoded: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    hidden = np.maximum(encoded @ weights["message.0.weight"].T + weights["message.0.bias"], 0.0)
    return np.maximum(hidden @ weights["message.2.weight"].T + weights["message.2.bias"], 0.0)


def _gate_values(features: np.ndarray, aggregate: np.ndarray, hidden_before: np.ndarray, weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = np.concatenate([features, aggregate], axis=1)
    wih, whh = weights["gru.weight_ih_l0"], weights["gru.weight_hh_l0"]
    bih, bhh = weights["gru.bias_ih_l0"], weights["gru.bias_hh_l0"]
    r = 1.0 / (1.0 + np.exp(-(q @ wih[:64].T + bih[:64] + hidden_before @ whh[:64].T + bhh[:64])))
    z = 1.0 / (1.0 + np.exp(-(q @ wih[64:128].T + bih[64:128] + hidden_before @ whh[64:128].T + bhh[64:128])))
    n = np.tanh(q @ wih[128:].T + bih[128:] + r * (hidden_before @ whh[128:].T + bhh[128:]))
    return r, z, n, (1.0 - z) * n + z * hidden_before


def _stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    if values.ndim == 1:
        return {"count": int(values.size), "mean": float(values.mean()), "std": float(values.std()), "min": float(values.min()), "max": float(values.max())}
    norms = np.linalg.norm(values, axis=1)
    centroid = values.mean(axis=0)
    within_rms = float(np.sqrt(np.mean(np.sum((values - centroid) ** 2, axis=1))))
    return {
        "count": int(values.shape[0]),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "coordinate_min": float(values.min()),
        "coordinate_max": float(values.max()),
        "coordinate_std_mean": float(values.std(axis=0).mean()),
        "within_class_rms": within_rms,
        "empirical_box_radius_inf": float(np.max(np.abs(values - centroid))),
        "centroid": centroid.round(8).tolist(),
    }


def _class_report(name: str, hidden: np.ndarray, mask: np.ndarray) -> dict:
    return {"name": name, "mask_count": int(mask.sum()), "hidden": _stats(hidden[mask])}


def _gate_summary(reset: np.ndarray, update: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> dict:
    if not np.any(mask):
        return {"count": 0}
    r, z, n = reset[mask], update[mask], candidate[mask]
    return {
        "count": int(mask.sum()),
        "reset_mean": float(r.mean()),
        "update_mean": float(z.mean()),
        "candidate_mean": float(n.mean()),
        "candidate_abs_mean": float(np.abs(n).mean()),
        "reset_active_fraction": float(np.mean(r > 0.5)),
        "update_keep_fraction": float(np.mean(z > 0.5)),
        "reset_saturated_fraction": float(np.mean((r > 0.99) | (r < 0.01))),
        "update_saturated_fraction": float(np.mean((z > 0.99) | (z < 0.01))),
    }


def _one_step_jacobian(features: np.ndarray, aggregate: np.ndarray, hidden: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    q = np.concatenate([features, aggregate])
    wih, whh = weights["gru.weight_ih_l0"], weights["gru.weight_hh_l0"]
    bih, bhh = weights["gru.bias_ih_l0"], weights["gru.bias_hh_l0"]
    p = q @ wih.T + bih
    hw = hidden @ whh.T + bhh
    r = 1.0 / (1.0 + np.exp(-(p[:64] + hw[:64])))
    z = 1.0 / (1.0 + np.exp(-(p[64:128] + hw[64:128])))
    n = np.tanh(p[128:] + r * hw[128:])
    dr = r * (1.0 - r)
    dz = z * (1.0 - z)
    d_h = (1.0 - n * n) * (r[:, None] * whh[128:] + hw[128:][:, None] * (dr[:, None] * whh[:64]))
    return (1.0 - z)[:, None] * d_h - n[:, None] * (dz[:, None] * whh[64:128]) + z[:, None] * np.eye(64) + hidden[:, None] * (dz[:, None] * whh[64:128])


def _pair_distance(a: np.ndarray, b: np.ndarray) -> dict:
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    distance = float(np.linalg.norm(ca - cb))
    ra = float(np.sqrt(np.mean(np.sum((a - ca) ** 2, axis=1)))) if a.size else 0.0
    rb = float(np.sqrt(np.mean(np.sum((b - cb) ** 2, axis=1)))) if b.size else 0.0
    scale = float(np.sqrt(0.5 * (ra * ra + rb * rb))) if (ra or rb) else 0.0
    box_a_min, box_a_max = a.min(axis=0), a.max(axis=0)
    box_b_min, box_b_max = b.min(axis=0), b.max(axis=0)
    cosine = float(np.dot(ca, cb) / (np.linalg.norm(ca) * np.linalg.norm(cb))) if np.linalg.norm(ca) and np.linalg.norm(cb) else None
    return {
        "centroid_distance": distance,
        "centroid_cosine": cosine,
        "within_rms_a": ra,
        "within_rms_b": rb,
        "separation_ratio": float(distance / scale) if scale else None,
        "b_in_a_box_fraction": float(np.mean(np.all((b >= box_a_min) & (b <= box_a_max), axis=1))),
        "a_in_b_box_fraction": float(np.mean(np.all((a >= box_b_min) & (a <= box_b_max), axis=1))),
    }


def analyse_seed(seed: int, protocol: dict, weights: dict[str, np.ndarray], batch, edges_by_graph: list[np.ndarray], indegree: np.ndarray) -> dict:
    directory = PRIMARY / f"seed-{seed}"
    with np.load(directory / "trace.npz", allow_pickle=False) as archive:
        z = {name: np.array(archive[name]) for name in archive.files}
    steps = int(z["raw_visited"].shape[1])
    node_mask = z["node_mask"].astype(bool)
    target_time = z["time_mask"][:, 1 : steps + 1].astype(bool)
    exact_mask = node_mask[:, None, :] & target_time[:, :, None]
    target_visited = z["target_visited"][:, 1 : steps + 1].astype(bool)
    target_frontier = z["target_frontier"][:, 1 : steps + 1].astype(bool)
    exactness = {
        "trace_flat_positions": int(z["flat_index"].shape[0]),
        "target_aligned_exact_positions": int(exact_mask.sum()),
        "excluded_tail_positions": int(z["flat_index"].shape[0] - exact_mask.sum()),
        "valid_positions": int(exact_mask.sum()),
        "raw_mismatches": int(np.count_nonzero(z["raw_visited"][exact_mask] != target_visited[exact_mask])),
        "corrected_mismatches": int(np.count_nonzero(z["corrected_visited"][exact_mask] != target_visited[exact_mask])),
        "derived_frontier_mismatches": int(np.count_nonzero(z["derived_frontier"][exact_mask] != target_frontier[exact_mask])),
        "auxiliary_mismatches": int(np.count_nonzero(z["aux_frontier_pred"][exact_mask] != target_frontier[exact_mask])),
        "monotonicity_interventions": int(np.count_nonzero(z["monotonicity_interventions"][exact_mask])),
        "per_graph": [],
    }
    flat = z["flat_index"]
    flat_graph, flat_round, flat_node = flat[:, 0].astype(int), flat[:, 1].astype(int), flat[:, 2].astype(int)
    n = z["num_nodes"].astype(int)
    convergence = z["convergence_step"].astype(int)
    source = z["source"].astype(int)
    exact_flat = flat_round < n[flat_graph]
    for b, graph_id in enumerate(z["graph_id"]):
        graph_mask = exact_mask[b]
        exactness["per_graph"].append({
            "graph_id": str(graph_id),
            "valid_positions": int(graph_mask.sum()),
            "raw_mismatches": int(np.count_nonzero(z["raw_visited"][b][graph_mask] != target_visited[b][graph_mask])),
            "corrected_mismatches": int(np.count_nonzero(z["corrected_visited"][b][graph_mask] != target_visited[b][graph_mask])),
            "derived_frontier_mismatches": int(np.count_nonzero(z["derived_frontier"][b][graph_mask] != target_frontier[b][graph_mask])),
            "auxiliary_mismatches": int(np.count_nonzero(z["aux_frontier_pred"][b][graph_mask] != target_frontier[b][graph_mask])),
            "post_strict_positions": int(n[b] * np.count_nonzero((np.arange(steps) > int(convergence[b])) & (np.arange(steps) < int(n[b])))),
            "visited_positions": int(np.count_nonzero(target_visited[b][graph_mask])),
            "frontier_positions": int(np.count_nonzero(target_frontier[b][graph_mask])),
            "unreachable_positions": int(np.count_nonzero(~z["reachable"][b, : n[b]]) * n[b]),
            "min_margin": float(np.min((2.0 * target_visited[b][graph_mask] - 1.0) * z["raw_logits"][b][graph_mask])),
        })
    # Reconstruct encoder, messages, GRU and heads from the persisted features; no model call.
    features = z["flat_features"].astype(np.float64)
    encoded = _encoder(features, weights)
    aggregate_expected = np.zeros_like(z["flat_aggregate"], dtype=np.float64)
    message_norm_sum = 0.0
    message_count = 0
    zero_message_edges = 0
    for b in range(len(n)):
        local_edges = edges_by_graph[b]
        if local_edges.size == 0:
            rows = np.flatnonzero((flat_graph == b) & (flat_round <= n[b]))
            aggregate_expected[rows] = 0.0
            continue
        for t in range(min(int(n[b]) + 1, steps)):
            rows = np.flatnonzero((flat_graph == b) & (flat_round == t))
            positions = np.full(int(n[b]), -1, dtype=np.int64)
            positions[flat_node[rows]] = rows
            if np.any(positions < 0):
                raise RuntimeError("flat lookup incomplete during analysis")
            src, dst = local_edges[0], local_edges[1]
            encoded_pairs = np.concatenate([encoded[positions[src]], encoded[positions[dst]]], axis=1)
            messages = _message(encoded_pairs, weights)
            message_norm_sum += float(np.linalg.norm(messages, axis=1).sum())
            message_count += int(messages.shape[0])
            zero_message_edges += int(np.count_nonzero(np.all(messages == 0.0, axis=1)))
            agg = np.zeros((int(n[b]), encoded.shape[1]), dtype=np.float64)
            np.maximum.at(agg, dst, messages)
            aggregate_expected[rows] = agg
    aggregate_error = float(np.max(np.abs(aggregate_expected - z["flat_aggregate"])))
    r, gate_z, candidate, hidden_expected = _gate_values(features, z["flat_aggregate"].astype(np.float64), z["flat_hidden_before"].astype(np.float64), weights)
    saved_gate_error = float(np.max(np.abs(np.stack([r, gate_z, candidate], axis=1) - z["flat_gates"].astype(np.float64))))
    hidden_error = float(np.max(np.abs(hidden_expected - z["flat_hidden_after"])))
    visited_expected = z["flat_hidden_after"].astype(np.float64) @ weights["visited_head.weight"].T.ravel() + float(weights["visited_head.bias"][0])
    aux_expected = z["flat_hidden_after"].astype(np.float64) @ weights["frontier_head.weight"].T.ravel() + float(weights["frontier_head.bias"][0])
    logit_error = float(max(np.max(np.abs(visited_expected - z["flat_logits"][:, 0])), np.max(np.abs(aux_expected - z["flat_logits"][:, 1]))))
    # Labels on exact positions.
    g = flat_graph[exact_flat]
    et = flat_round[exact_flat]
    v = flat_node[exact_flat]
    visited = target_visited[g, et, v]
    frontier = target_frontier[g, et, v]
    reachable = z["reachable"][g, v].astype(bool)
    is_source = v == source[g]
    pre = et < convergence[g]
    post_strict = et > convergence[g]
    hidden = z["flat_hidden_after"][exact_flat].astype(np.float64)
    hidden_before = z["flat_hidden_before"][exact_flat].astype(np.float64)
    aggregate = z["flat_aggregate"][exact_flat].astype(np.float64)
    zero_aggregate = np.linalg.norm(aggregate, axis=1) == 0.0
    indeg = indegree[g, v]
    r_exact, z_exact, n_exact = r[exact_flat], gate_z[exact_flat], candidate[exact_flat]
    logits = z["flat_logits"][exact_flat, 0].astype(np.float64)
    margins = (2.0 * visited.astype(np.float64) - 1.0) * logits
    delta = np.linalg.norm(hidden - hidden_before, axis=1)
    class_masks = {
        "all": np.ones_like(visited, dtype=bool),
        "phase_pre": pre,
        "phase_post": ~pre,
        "phase_post_strict": post_strict,
        "phase_convergence_round": et == convergence[g],
        "visited": visited,
        "unvisited": ~visited,
        "frontier": frontier,
        "nonfrontier": ~frontier,
        "source": is_source,
        "non_source": ~is_source,
        "reachable": reachable,
        "unreachable": ~reachable,
        "zero_aggregate": zero_aggregate,
        "nonzero_aggregate": ~zero_aggregate,
        "indegree_0": indeg == 0,
        "indegree_1": indeg == 1,
        "indegree_2plus": indeg >= 2,
        "post_visited": (~pre) & visited,
        "post_unvisited": (~pre) & ~visited,
        "post_frontier": (~pre) & frontier,
        "post_strict_visited": post_strict & visited,
        "post_strict_unvisited": post_strict & ~visited,
        "pre_frontier": pre & frontier,
        "pre_nonfrontier": pre & ~frontier,
    }
    classes = {name: {"mask_count": int(mask.sum()), "hidden": _stats(hidden[mask]), "delta": _stats(delta[mask]), "margin": _stats(margins[mask]), "logit": _stats(logits[mask]), "gate": _gate_summary(r_exact, z_exact, n_exact, mask)} for name, mask in class_masks.items()}
    pairwise = {}
    pairs = [("visited", "unvisited"), ("frontier", "nonfrontier"), ("source", "non_source"), ("reachable", "unreachable"), ("phase_pre", "phase_post"), ("post_visited", "post_unvisited"), ("post_strict_visited", "post_strict_unvisited")]
    for left, right in pairs:
        pairwise[f"{left}__{right}"] = _pair_distance(hidden[class_masks[left]], hidden[class_masks[right]])
    # Gate and margin summaries.
    saturation = {
        "reset_gt_0.99": float(np.mean(r_exact > 0.99)),
        "reset_lt_0.01": float(np.mean(r_exact < 0.01)),
        "update_gt_0.99": float(np.mean(z_exact > 0.99)),
        "update_lt_0.01": float(np.mean(z_exact < 0.01)),
    }
    # Message groups by receiver class and predecessor presence.
    empty_mask = indeg == 0
    nonempty_mask = indeg > 0
    message_groups = {
        "empty_neighborhood_aggregate_zero": int(np.count_nonzero(zero_aggregate & empty_mask)),
        "empty_neighborhood_count": int(empty_mask.sum()),
        "nonempty_aggregate_zero": int(np.count_nonzero(zero_aggregate & nonempty_mask)),
        "aggregate_nonnegative": bool(np.all(aggregate >= 0.0)),
        "aggregate_norm_by_receiver": {"visited": _stats(np.linalg.norm(aggregate[visited], axis=1)), "frontier": _stats(np.linalg.norm(aggregate[frontier], axis=1)), "unvisited": _stats(np.linalg.norm(aggregate[~visited], axis=1))},
        "indegree_by_receiver": {"visited": _stats(indeg[visited].astype(float)), "frontier": _stats(indeg[frontier].astype(float)), "unvisited": _stats(indeg[~visited].astype(float))},
        "message_count_checked": message_count,
        "mean_message_norm": float(message_norm_sum / message_count) if message_count else None,
        "zero_message_edges": zero_message_edges,
    }
    # Predecessor-conditioned message groups and max-versus-sum behavior.
    predecessor_rows: dict[str, list[tuple[float, float, int]]] = {
        "visited_predecessor_0": [], "visited_predecessor_1": [], "visited_predecessor_2plus": [],
        "frontier_predecessor_0": [], "frontier_predecessor_1plus": [],
        "source_predecessor_0": [], "source_predecessor_1plus": [],
    }
    sum_ratio: list[float] = []
    for b in range(len(n)):
        local_edges = edges_by_graph[b]
        if local_edges.size == 0:
            continue
        for t in range(int(n[b])):
            # explicit rows for this graph and round
            rows = np.flatnonzero((g == b) & (flat_round[exact_flat] == t))
            if rows.size == 0:
                continue
            positions = np.full(int(n[b]), -1, dtype=np.int64)
            positions[flat_node[exact_flat][rows]] = rows
            src, dst = local_edges[0], local_edges[1]
            encoded_pairs = np.concatenate([encoded[exact_flat][positions[src]], encoded[exact_flat][positions[dst]]], axis=1)
            messages = _message(encoded_pairs, weights)
            agg = np.zeros((int(n[b]), 64)); np.maximum.at(agg, dst, messages)
            total = np.zeros((int(n[b]), 64)); np.add.at(total, dst, messages)
            for node in np.unique(dst):
                mask_edges = dst == node
                agg_norm = float(np.linalg.norm(agg[node]))
                sum_norm = float(np.linalg.norm(total[node]))
                if sum_norm > 0:
                    sum_ratio.append(agg_norm / sum_norm)
                source_nodes = src[mask_edges]
                vc = int(target_visited[b, t, source_nodes].sum())
                fc = int(target_frontier[b, t, source_nodes].sum())
                sc = int((source_nodes == source[b]).sum())
                edge_norm = float(np.mean(np.linalg.norm(messages[mask_edges], axis=1)))
                bucket = "0" if vc == 0 else ("1" if vc == 1 else "2plus")
                predecessor_rows[f"visited_predecessor_{bucket}"].append((agg_norm, edge_norm, int(mask_edges.sum())))
                predecessor_rows["frontier_predecessor_1plus" if fc else "frontier_predecessor_0"].append((agg_norm, edge_norm, int(mask_edges.sum())))
                predecessor_rows["source_predecessor_1plus" if sc else "source_predecessor_0"].append((agg_norm, edge_norm, int(mask_edges.sum())))
    message_groups["predecessor_conditions"] = {
        key: {"positions": len(values), "aggregate_norm_mean": float(np.mean([x[0] for x in values])) if values else None}
        for key, values in predecessor_rows.items()
    }
    for key, values in predecessor_rows.items():
        message_groups["predecessor_conditions"][key]["edge_count_mean"] = float(np.mean([x[2] for x in values])) if values else None
        message_groups["predecessor_conditions"][key]["edge_message_norm_mean"] = float(np.mean([x[1] for x in values])) if values else None
    message_groups["max_over_sum_norm_ratio"] = {"count": len(sum_ratio), "mean": float(np.mean(sum_ratio)) if sum_ratio else None, "min": float(np.min(sum_ratio)) if sum_ratio else None, "max": float(np.max(sum_ratio)) if sum_ratio else None, "fraction_below_0.9": float(np.mean(np.asarray(sum_ratio) < 0.9)) if sum_ratio else None}
    # Local one-step GRU Jacobian on a deterministic sample of strict-post states.
    jacobian_rows = np.flatnonzero(post_strict)
    if jacobian_rows.size:
        sample = jacobian_rows[np.linspace(0, jacobian_rows.size - 1, min(256, jacobian_rows.size)).astype(int)]
        radii = []
        for row in sample:
            jac = _one_step_jacobian(features[exact_flat][row], aggregate[row], hidden[row], weights)
            radii.append(float(np.max(np.abs(np.linalg.eigvals(jac)))))
        contraction = {"sample_count": len(radii), "spectral_radius_mean": float(np.mean(radii)), "spectral_radius_max": float(np.max(radii)), "fraction_lt_1": float(np.mean(np.asarray(radii) < 1.0))}
    else:
        contraction = {"sample_count": 0}

    # Dynamics per round.
    round_delta = {str(bb): [float(np.mean(delta[(g == bb) & (et == rr)])) if np.any((g == bb) & (et == rr)) else None for rr in range(int(n[bb]))] for bb in range(len(n))}
    # Feature feedback exactness against target at t.
    feature_errors = {}
    for b in range(len(n)):
        rows = (flat_graph == b) & (flat_round <= n[b])
        if not np.any(rows):
            continue
        rr, vv = flat_round[rows], flat_node[rows]
        expected_v = z["target_visited"][b, rr, vv].astype(np.float32)
        expected_f = z["target_frontier"][b, rr, vv].astype(np.float32)
        expected_s = (vv == source[b]).astype(np.float32)
        actual = z["flat_features"][rows]
        feature_errors[str(b)] = {
            "visited_max_abs": float(np.max(np.abs(actual[:, 0] - expected_v))),
            "frontier_max_abs": float(np.max(np.abs(actual[:, 1] - expected_f))),
            "source_max_abs": float(np.max(np.abs(actual[:, 2] - expected_s))),
        }
    # Selected trajectories (compact).
    selected = []
    for b in range(len(n)):
        for slot, node in enumerate(z["selected_nodes"][b]):
            if node < 0:
                continue
            valid_rounds = z["selected_valid"][b, slot]
            selected.append({
                "graph_id": str(z["graph_id"][b]),
                "node": int(node),
                "source": int(node == source[b]),
                "reachable": bool(z["reachable"][b, node]),
                "valid_rounds": int(valid_rounds.sum()),
                "hidden_norm_by_round": np.linalg.norm(z["selected_hidden_after"][b, slot][valid_rounds], axis=1).round(6).tolist(),
                "logit_by_round": z["selected_logits"][b, slot][valid_rounds, 0].round(6).tolist(),
            })
    return {
        "seed": seed,
        "trace_sha256": sha256_file(directory / "trace.npz"),
        "trace_bytes": (directory / "trace.npz").stat().st_size,
        "exactness": exactness,
        "algebraic_checks": {
            "encoder_reconstruction": "encoder recomputed from flat_features and checkpoint weights",
            "message_aggregate_max_abs_error": aggregate_error,
            "saved_gate_array_max_abs_error": saved_gate_error,
            "saved_gate_array_status": "DEFECTIVE_INSTRUMENTATION_ONLY: tracer passed a 3-D hidden tensor to _manual_gates; model forward and hidden states are unaffected",
            "hidden_recurrence_max_abs_error": hidden_error,
            "decoder_logit_max_abs_error": logit_error,
            "flat_positions": int(flat.shape[0]),
            "exact_positions": int(exact_flat.sum()),
        },
        "feature_feedback_max_abs_error": feature_errors,
        "labels": {name: int(mask.sum()) for name, mask in class_masks.items()},
        "classes": classes,
        "pairwise": pairwise,
        "gate_saturation": saturation,
        "message_groups": message_groups,
        "local_contraction": contraction,
        "deltas": {"all": _stats(delta), "pre": _stats(delta[pre]), "post": _stats(delta[~pre]), "post_strict": _stats(delta[post_strict]), "post_nonzero_fraction": float(np.mean(delta[~pre] > 1e-6)) if np.any(~pre) else None, "post_strict_nonzero_fraction": float(np.mean(delta[post_strict] > 1e-6)) if np.any(post_strict) else None},
        "margins": {"all": _stats(margins), "min_correct": float(np.min(margins[margins > 0])) if np.any(margins > 0) else None, "incorrect_count": int(np.count_nonzero(margins <= 0)), "post": _stats(margins[~pre]), "post_strict": _stats(margins[post_strict]), "pre": _stats(margins[pre])},
        "round_delta": round_delta,
        "selected": selected,
    }


def main() -> int:
    protocol = load_json(ROOT / "configs/phase1a/m002_invariants_v0.1.0.json")
    batch, _, _ = build_selected_batch(ROOT, protocol)
    edges_by_graph = [batch.edge_index[:, batch.edge_batch == b].numpy().astype(int) for b in range(len(batch.num_nodes))]
    indegree = np.zeros(tuple(batch.node_mask.shape), dtype=int)
    for b, edges in enumerate(edges_by_graph):
        if edges.size:
            np.add.at(indegree[b], edges[1], 1)
    output = ROOT / "results/phase1a/m002-invariants/analysis"
    output.mkdir(parents=True, exist_ok=True)
    report = {"status": "OFFLINE_ONLY_NO_INFERENCE", "protocol_sha256": sha256_file(ROOT / "configs/phase1a/m002_invariants_v0.1.0.json"), "seeds": {}}
    for seed in SEEDS:
        weights = _load_weights(seed, protocol)
        report["seeds"][str(seed)] = analyse_seed(seed, protocol, weights, batch, edges_by_graph, indegree)
    report["production_validation"] = {
        "production_status": "EXACTNESS_FAILED",
        "production_status_is_authoritative": True,
        "frozen_protocol_sha256": report["protocol_sha256"],
        "target_alignment_defect": "production exactness compares output t to target t; registered S001 metric compares output t to target t+1",
        "post_hoc_corrected_alignment": {str(seed): {
            "valid_positions": report["seeds"][str(seed)]["exactness"]["valid_positions"],
            "raw_mismatches": report["seeds"][str(seed)]["exactness"]["raw_mismatches"],
            "corrected_mismatches": report["seeds"][str(seed)]["exactness"]["corrected_mismatches"],
            "derived_frontier_mismatches": report["seeds"][str(seed)]["exactness"]["derived_frontier_mismatches"],
            "auxiliary_mismatches": report["seeds"][str(seed)]["exactness"]["auxiliary_mismatches"],
            "monotonicity_interventions": report["seeds"][str(seed)]["exactness"]["monotonicity_interventions"],
        } for seed in SEEDS},
        "disclosure": "The post-hoc alignment is exploratory only and is not protocol-conformant; no rerun is authorized.",
    }
    report["status"] = "OFFLINE_ONLY_NO_INFERENCE; production EXACTNESS_FAILED preserved; post-hoc alignment exploratory"
    (output / "mechanism.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({seed: {"raw_mismatches": report["seeds"][str(seed)]["exactness"]["raw_mismatches"], "valid": report["seeds"][str(seed)]["exactness"]["valid_positions"], "agg_err": report["seeds"][str(seed)]["algebraic_checks"]["message_aggregate_max_abs_error"], "gate_err": report["seeds"][str(seed)]["algebraic_checks"]["saved_gate_array_max_abs_error"]} for seed in SEEDS}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
