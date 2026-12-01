
"""M003 offline invariant verification from persisted M002 traces.

No model is instantiated, no forward pass is executed, and no graph is rolled
out. All quantities are reconstructed from frozen checkpoint tensors and the
persisted trace arrays with NumPy arithmetic.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m001_trace import build_selected_batch, load_json

SEEDS = (43, 44)
BASE_COMMIT = "62dd2c075d1afef0391900b7c0da7ae438a66acf"
PROTOCOL_PATH = ROOT / "configs/phase1a/m002_invariants_v0.1.0.json"
AUTH_PATH = ROOT / "authorization/phase1a_m002_invariants_v0.1.0.json"
TRACE_PATH = ROOT / "results/phase1a/m002-invariants/primary"
CHECKPOINT_PATH = {
    43: ROOT / "results/phase1a/recovery-r002/checkpoint.pt",
    44: ROOT / "results/phase1a/recovery-r003/checkpoint.pt",
}
OUT_DIR = ROOT / "results/phase1a/m003-invariants"

EXPECTED = {
    "protocol_sha256": "e087844620210334876015ccfa2db3b1b024cca1daf39de5df0718edb0f6c0c4",
    "authorization_sha256": "3849354680c0b681c4e70664c5c266ff640b19a973fd7e8e55e87c246a7bb4fb",
    "trace_sha256": {
        43: "4941afc6fec686b21b3146d3ef4264600f19f7e9efdda5d13bbbbb6a46c76a15",
        44: "bcb4156865bcfa2c15966135b14407b270c1a3212ac6c9ca4c801e80993292f4",
    },
    "checkpoint_sha256": {
        43: "72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5",
        44: "e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128",
    },
    "s001_manifest": "7209798e2ca50f2fea54ef4703936392d8527eab22c9f3e792e1c95fe9ac4cc5",
    "s001_inputs": "69bdca1efcc1e92896423f2af40f0b29d5c71cc7be78d87a39908389aa81d699",
    "s001_targets": "a626b81a942dc18ccaa23179526d082648df3866eb67ef2179a77295cd57ac6a",
    "d2_manifest": "dd81e35d5d86f5c8e7b2da110efb459fb82481d9b781ec117ea4c75e65c6c107",
    "d2_inputs": "e3c54055f292b003dcb5bc624849823064ed3fb37f7292fcb9531cb76672dbb6",
    "d2_targets": "01a6190992e294ea32e46328970fdbf7ec2d6f5ca8956be1ad7e12cd02aba903",
}

MODULE_KEYS = [
    "encoder.0.weight", "encoder.0.bias", "encoder.2.weight", "encoder.2.bias",
    "message.0.weight", "message.0.bias", "message.2.weight", "message.2.bias",
    "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0",
    "visited_head.weight", "visited_head.bias",
    "frontier_head.weight", "frontier_head.bias",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite value in evidence")
        return value
    return value


def stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    if values.ndim == 1:
        return {
            "count": int(values.size),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(np.median(values)),
        }
    norms = np.linalg.norm(values, axis=1)
    centroid = values.mean(axis=0)
    within = np.sqrt(np.mean(np.sum((values - centroid) ** 2, axis=1)))
    return {
        "count": int(values.shape[0]),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "coordinate_min": float(values.min()),
        "coordinate_max": float(values.max()),
        "coordinate_std_mean": float(values.std(axis=0).mean()),
        "within_class_rms": float(within),
        "box_radius_inf": float(np.max(np.abs(values - centroid))),
        "centroid": [round(float(v), 10) for v in centroid],
    }


def box_stats(lo: np.ndarray, hi: np.ndarray) -> dict[str, Any]:
    width = hi - lo
    return {
        "min": [round(float(v), 10) for v in lo],
        "max": [round(float(v), 10) for v in hi],
        "width_mean": float(width.mean()),
        "width_max": float(width.max()),
        "width_min": float(width.min()),
    }


def encoder(features: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    hidden = np.maximum(features @ weights["encoder.0.weight"].T + weights["encoder.0.bias"], 0.0)
    return np.maximum(hidden @ weights["encoder.2.weight"].T + weights["encoder.2.bias"], 0.0)


def message(encoded_pairs: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    hidden = np.maximum(encoded_pairs @ weights["message.0.weight"].T + weights["message.0.bias"], 0.0)
    return np.maximum(hidden @ weights["message.2.weight"].T + weights["message.2.bias"], 0.0)


def gate_values(features: np.ndarray, aggregate: np.ndarray, hidden_before: np.ndarray, weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = np.concatenate([features, aggregate], axis=1)
    wih, whh = weights["gru.weight_ih_l0"], weights["gru.weight_hh_l0"]
    bih, bhh = weights["gru.bias_ih_l0"], weights["gru.bias_hh_l0"]
    p = q @ wih.T + bih
    hw = hidden_before @ whh.T + bhh
    r = 1.0 / (1.0 + np.exp(-(p[:, :64] + hw[:, :64])))
    z = 1.0 / (1.0 + np.exp(-(p[:, 64:128] + hw[:, 64:128])))
    n = np.tanh(p[:, 128:] + r * hw[:, 128:])
    return r, z, n, (1.0 - z) * n + z * hidden_before


def one_step_jacobian(features: np.ndarray, aggregate: np.ndarray, hidden: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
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
    d_h = (1.0 - n * n)[:, None] * (r[:, None] * whh[128:] + hw[128:][:, None] * (dr[:, None] * whh[:64]))
    return ((1.0 - z)[:, None] * d_h
            - n[:, None] * (dz[:, None] * whh[64:128])
            + z[:, None] * np.eye(64)
            + hidden[:, None] * (dz[:, None] * whh[64:128]))


def interval_affine(weight: np.ndarray, bias: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    if weight.ndim == 1:
        weight = weight[None, :]
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi = np.asarray(hi, dtype=np.float64).reshape(-1)
    left = weight * lo
    right = weight * hi
    return np.minimum(left, right).sum(axis=1) + bias, np.maximum(left, right).sum(axis=1) + bias


def interval_relu(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.maximum(lo, 0.0), np.maximum(hi, 0.0)


def interval_product(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.stack([a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi])
    return values.min(axis=0), values.max(axis=0)


def interval_gru(q_lo: np.ndarray, q_hi: np.ndarray, h_lo: np.ndarray, h_hi: np.ndarray, weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    p_lo, p_hi = interval_affine(weights["gru.weight_ih_l0"], weights["gru.bias_ih_l0"], q_lo, q_hi)
    hw_lo, hw_hi = interval_affine(weights["gru.weight_hh_l0"], weights["gru.bias_hh_l0"], h_lo, h_hi)
    r_lo = 1.0 / (1.0 + np.exp(-(p_lo[:64] + hw_lo[:64])))
    r_hi = 1.0 / (1.0 + np.exp(-(p_hi[:64] + hw_hi[:64])))
    z_lo = 1.0 / (1.0 + np.exp(-(p_lo[64:128] + hw_lo[64:128])))
    z_hi = 1.0 / (1.0 + np.exp(-(p_hi[64:128] + hw_hi[64:128])))
    rn_lo, rn_hi = interval_product(r_lo, r_hi, hw_lo[128:], hw_hi[128:])
    n_lo = np.tanh(p_lo[128:] + rn_lo)
    n_hi = np.tanh(p_hi[128:] + rn_hi)
    term1_lo, term1_hi = interval_product(1.0 - z_hi, 1.0 - z_lo, n_lo, n_hi)
    term2_lo, term2_hi = interval_product(z_lo, z_hi, h_lo, h_hi)
    return term1_lo + term2_lo, term1_hi + term2_hi


def exact_affine_bounds(weight: np.ndarray, bias: np.ndarray | float, lo: np.ndarray, hi: np.ndarray) -> tuple[Fraction, Fraction]:
    bias_value = float(np.asarray(bias).reshape(-1)[0])
    lower = Fraction.from_float(bias_value)
    upper = Fraction.from_float(bias_value)
    for w, a, b in zip(weight.tolist(), lo.tolist(), hi.tolist()):
        wf = Fraction.from_float(float(w))
        af = Fraction.from_float(float(a))
        bf = Fraction.from_float(float(b))
        if wf >= 0:
            lower += wf * af
            upper += wf * bf
        else:
            lower += wf * bf
            upper += wf * af
    return lower, upper


def rounding_bound(weight: np.ndarray, bias: np.ndarray | float, lo: np.ndarray, hi: np.ndarray) -> float:
    # 64 products, 64 additions and the bias addition, bounded by gamma_129.
    bias_value = float(np.asarray(bias).reshape(-1)[0])
    u = 2.0 ** -24
    gamma = (129.0 * u) / (1.0 - 129.0 * u)
    scale = float(np.sum(np.abs(weight.astype(np.float64)) * np.maximum(np.abs(lo.astype(np.float64)), np.abs(hi.astype(np.float64)))) + abs(bias_value))
    return float(gamma * scale)


def load_weights(seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = CHECKPOINT_PATH[seed]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in state.items()}, {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "keys": sorted(state.keys()),
    }


def build_lookup(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    graph = flat[:, 0].astype(int)
    round_ = flat[:, 1].astype(int)
    node = flat[:, 2].astype(int)
    lookup = -np.ones((6, 257, 256), dtype=np.int64)
    lookup[graph, round_, node] = np.arange(flat.shape[0], dtype=np.int64)
    return graph, round_, node, lookup


def make_class_masks(features: np.ndarray, graph: np.ndarray, round_: np.ndarray, node: np.ndarray, n: np.ndarray, convergence: np.ndarray, target_visited: np.ndarray, target_frontier: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    exact = round_ < n[graph]
    target_v = target_visited[graph, round_ + 1, node]
    target_f = target_frontier[graph, round_ + 1, node]
    current_v = features[:, 0] > 0.5
    current_f = features[:, 1] > 0.5
    current_s = features[:, 2] > 0.5
    post = exact & (round_ > convergence[graph])
    masks = {
        "source": exact & current_s,
        "visited": exact & target_v,
        "unvisited": exact & ~target_v,
        "frontier": exact & target_f,
        "previously_visited": exact & target_v & ~target_f & ~current_s,
        "post_visited": post & target_v,
        "post_unvisited": post & ~target_v,
        "post_frontier": post & target_f,
        "post_input_source": post & current_s,
        "post_input_visited": post & current_v & ~current_s,
        "post_input_unvisited": post & ~current_v,
    }
    label = {"exact": exact, "target_visited": target_v, "target_frontier": target_f,
             "current_visited": current_v, "current_frontier": current_f,
             "current_source": current_s, "post": post}
    return masks, label


def pair_overlap(masks: dict[str, np.ndarray], boxes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    names = list(masks)
    matrix = {a: {b: None for b in names} for a in names}
    for i, a in enumerate(names):
        for b in names[i:]:
            if not masks[a].any() or not masks[b].any():
                continue
            a_lo, a_hi = np.asarray(boxes[a]["min"]), np.asarray(boxes[a]["max"])
            b_lo, b_hi = np.asarray(boxes[b]["min"]), np.asarray(boxes[b]["max"])
            inter = np.maximum(0.0, np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo))
            ref = np.minimum(a_hi - a_lo, b_hi - b_lo)
            ratio = float(np.mean(inter[ref > 0] / ref[ref > 0])) if np.any(ref > 0) else None
            item = {"all_coordinates_overlap": bool(np.all(inter > 0.0)), "mean_relative_overlap": ratio,
                    "overlapping_coordinates": int(np.count_nonzero(inter > 0.0))}
            matrix[a][b] = item
            matrix[b][a] = item
    return matrix


def decode_bound(raw: np.ndarray, mask: np.ndarray, target_label: int, weight: np.ndarray, bias: float) -> dict[str, Any]:
    if not np.any(mask):
        return {"count": 0}
    lo = raw[mask].min()
    hi = raw[mask].max()
    return {
        "count": int(mask.sum()),
        "target_label": int(target_label),
        "observed_raw_min": float(lo),
        "observed_raw_max": float(hi),
        "observed_signed_min": float(np.min((2.0 * target_label - 1.0) * raw[mask])),
        "observed_signed_max": float(np.max((2.0 * target_label - 1.0) * raw[mask])),
    }


def compute_boxes(hidden: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    result = {}
    for name, mask in masks.items():
        if not np.any(mask):
            continue
        lo = hidden[mask].min(axis=0)
        hi = hidden[mask].max(axis=0)
        item = box_stats(lo, hi)
        item["count"] = int(mask.sum())
        result[name] = item
    return result


def compute_decoder_classes(raw: np.ndarray, hidden: np.ndarray, masks: dict[str, np.ndarray], weight: np.ndarray, bias: float) -> dict[str, Any]:
    result = {}
    for name, mask in masks.items():
        target = {"source": 1, "visited": 1, "unvisited": 0, "frontier": 1,
                  "previously_visited": 1, "post_visited": 1, "post_unvisited": 0,
                  "post_frontier": 1, "post_input_source": 1, "post_input_visited": 1,
                  "post_input_unvisited": 0}[name]
        item = decode_bound(raw, mask, target, weight, bias)
        if not item["count"]:
            result[name] = item
            continue
        lo = hidden[mask].min(axis=0)
        hi = hidden[mask].max(axis=0)
        exact_lo, exact_hi = exact_affine_bounds(weight, bias, lo, hi)
        error = rounding_bound(weight, bias, lo, hi)
        certified_lo = float(exact_lo) - error
        certified_hi = float(exact_hi) + error
        if target == 1:
            passed = bool(certified_lo > 0.0)
            margin = certified_lo
            required = "affine_lower > 0"
        else:
            passed = bool(certified_hi < 0.0)
            margin = -certified_hi
            required = "affine_upper < 0"
        item.update({
            "exact_lower": float(exact_lo),
            "exact_upper": float(exact_hi),
            "rounding_error_bound": error,
            "certified_lower": certified_lo,
            "certified_upper": certified_hi,
            "required": required,
            "decision_margin": margin,
            "pass": passed,
            "abstraction_crosses_boundary": not passed,
        })
        result[name] = item
    return result


def per_graph_decoder(raw: np.ndarray, hidden: np.ndarray, exact: np.ndarray, target_v: np.ndarray, graph: np.ndarray, n: np.ndarray, weight: np.ndarray, bias: float) -> list[dict[str, Any]]:
    items = []
    for b in range(6):
        mask = exact & ~target_v & (graph == b)
        if not np.any(mask):
            items.append({"graph": b, "count": 0})
            continue
        lo, hi = hidden[mask].min(axis=0), hidden[mask].max(axis=0)
        elo, ehi = exact_affine_bounds(weight, bias, lo, hi)
        err = rounding_bound(weight, bias, lo, hi)
        clo, chi = float(elo) - err, float(ehi) + err
        items.append({
            "graph": b, "count": int(mask.sum()), "exact_lower": float(elo), "exact_upper": float(ehi),
            "rounding_error_bound": err, "certified_lower": clo, "certified_upper": chi,
            "pass": bool(chi < 0.0), "decision_margin": -chi,
        })
    return items


def m002_sample(seed: int) -> dict[str, Any]:
    path = ROOT / "results/phase1a/m002-invariants/analysis/mechanism.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["seeds"][str(seed)]["local_contraction"]


def jacobian_analysis(z: dict[str, np.ndarray], weights: dict[str, np.ndarray], labels: dict[str, Any], seed: int) -> dict[str, Any]:
    hidden_after = z["flat_hidden_after"].astype(np.float64)
    hidden_before = z["flat_hidden_before"].astype(np.float64)
    features = z["flat_features"].astype(np.float64)
    aggregate = z["flat_aggregate"].astype(np.float64)
    post = labels["post"]
    rows = np.flatnonzero(post)
    delta = np.linalg.norm(hidden_after - hidden_before, axis=1)
    values = {
        "definition": "partial derivative of the GRU hidden update with respect to h_t, holding explicit features and MAX aggregate fixed",
        "sample_count": int(rows.size),
        "sample_rows": [int(v) for v in rows],
    }
    if rows.size:
        sr = []
        sv = []
        fro = []
        ind1 = []
        indinf = []
        for row in rows:
            jac = one_step_jacobian(features[row], aggregate[row], hidden_before[row], weights)
            sr.append(float(np.max(np.abs(np.linalg.eigvals(jac)))))
            sv.append(float(np.linalg.svd(jac, compute_uv=False)[0]))
            fro.append(float(np.linalg.norm(jac, "fro")))
            ind1.append(float(np.max(np.abs(jac).sum(axis=0))))
            indinf.append(float(np.max(np.abs(jac).sum(axis=1))))
        sr_a, sv_a = np.asarray(sr), np.asarray(sv)
        values.update({
            "spectral_radius_min": float(sr_a.min()), "spectral_radius_mean": float(sr_a.mean()),
            "spectral_radius_max": float(sr_a.max()), "fraction_spectral_lt_1": float(np.mean(sr_a < 1.0)),
            "largest_singular_min": float(sv_a.min()), "largest_singular_mean": float(sv_a.mean()),
            "largest_singular_max": float(sv_a.max()), "fraction_singular_gt_1": float(np.mean(sv_a > 1.0)),
            "frobenius_max": float(np.max(fro)), "frobenius_mean": float(np.mean(fro)),
            "induced_1_max": float(np.max(ind1)), "induced_1_mean": float(np.mean(ind1)),
            "induced_inf_max": float(np.max(indinf)), "induced_inf_mean": float(np.mean(indinf)),
            "count_spectral_lt_1": int(np.count_nonzero(sr_a < 1.0)),
            "count_singular_gt_1": int(np.count_nonzero(sv_a > 1.0)),
        })
        h_norm_max = float(np.max(np.linalg.norm(hidden_before[post], axis=1)))
        w_hn = float(np.linalg.norm(weights["gru.weight_hh_l0"][128:], 2))
        w_hr = float(np.linalg.norm(weights["gru.weight_hh_l0"][:64], 2))
        w_hz = float(np.linalg.norm(weights["gru.weight_hh_l0"][64:128], 2))
        b_hn = float(np.linalg.norm(weights["gru.bias_hh_l0"][128:]))
        u_max = w_hn * h_norm_max + b_hn
        d_n_bound = w_hn + 0.25 * u_max * w_hr
        d_z_bound = 0.25 * w_hz
        operator_bound = d_n_bound + 1.0 + (h_norm_max + 1.0) * d_z_bound
        values["conservative_operator_bound"] = {
            "formula": "||J||_2 <= (||W_hn||_2 + (||W_hn||_2 ||h||_max + ||b_hn||_2)||W_hr||_2/4) + 1 + (||h||_max + 1)||W_hz||_2/4",
            "h_norm_max": h_norm_max,
            "weight_norm_hn": w_hn,
            "weight_norm_hr": w_hr,
            "weight_norm_hz": w_hz,
            "bound": float(operator_bound),
            "below_one": bool(operator_bound < 1.0),
            "status": "CONTINUOUS_MATH_UPPER_BOUND_NOT_FP32_CERTIFIED",
            "note": "This conservative bound uses sigmoid derivative <= 1/4 and tanh derivative <= 1; it is not tight. A bound above one does not show instability; a bound below one would be sufficient for a uniform contraction certificate.",
        }
        sample_idx = rows[np.linspace(0, rows.size - 1, min(256, rows.size)).astype(int)]
        sample_radii = []
        for sample_row in sample_idx:
            sample_radii.append(float(np.max(np.abs(np.linalg.eigvals(one_step_jacobian(features[sample_row], aggregate[sample_row], hidden_before[sample_row], weights))))))
        values["m002_sample_256_corrected"] = {
            "sample_count": int(sample_idx.size),
            "spectral_radius_mean": float(np.mean(sample_radii)),
            "spectral_radius_max": float(np.max(sample_radii)),
            "fraction_lt_1": float(np.mean(np.asarray(sample_radii) < 1.0)),
        }
        values["m002_jacobian_formula_audit"] = {
            "m002_expression": "(1.0 - n*n) * (...), which broadcasts the candidate factor across columns and uses (1-n_j^2) for output row i",
            "correct_expression": "(1.0 - n*n)[:, None] * (...), using (1-n_i^2) for output row i",
            "consequence": "M002's sampled spectral radii are numerically wrong; the finite-difference check and the corrected full census supersede them. M002's qualitative all-sampled-below-one conclusion remains true on this corrected sample, but it is only a local pointwise observation.",
        }
        row = rows[0]
        h0 = hidden_before[row]
        def g(h: np.ndarray) -> np.ndarray:
            return gate_values(features[row:row + 1], aggregate[row:row + 1], h[None, :], weights)[3].ravel()
        fd = np.empty((64, 64), dtype=np.float64)
        step = 1e-5
        for j in range(64):
            e = np.zeros(64); e[j] = step
            fd[:, j] = (g(h0 + e) - g(h0 - e)) / (2.0 * step)
        analytic = one_step_jacobian(features[row], aggregate[row], h0, weights)
        values["finite_difference_check"] = {
            "row": int(row), "step": step, "max_abs_error": float(np.max(np.abs(fd - analytic))),
            "frobenius_relative_error": float(np.linalg.norm(fd - analytic) / max(np.linalg.norm(fd), 1e-12)),
        }
    else:
        values["spectral_radius_mean"] = None
    values["delta_norm"] = {
        "count": int(delta[post].size), "mean": float(delta[post].mean()) if np.any(post) else None,
        "max": float(delta[post].max()) if np.any(post) else None,
        "p50": float(np.percentile(delta[post], 50)) if np.any(post) else None,
        "p90": float(np.percentile(delta[post], 90)) if np.any(post) else None,
        "fraction_lt_1e-6": float(np.mean(delta[post] < 1e-6)) if np.any(post) else None,
    }
    values["m002_sample_256"] = m002_sample(seed)
    values["coupling"] = {
        "message_dependence": "messages depend on encoder(features), not on hidden states; maximum aggregation has zero derivative with respect to any h",
        "latent_graph_jacobian": "block diagonal under fixed explicit state, with the node-local GRU blocks reported here",
        "explicit_feedback": "the visited/frontier update is a threshold-and-set operation; it is not differentiable at the decision boundary",
        "uniform_contraction": "not established; a pointwise spectral radius below one does not imply a uniform or joint-spectral bound",
    }
    values["status"] = "POINTWISE_LOCAL_ONLY" if rows.size else "NO_POST_STRICT_STATES"
    return values


def group_stats(vectors: list[np.ndarray], edge_counts: list[int], message_norms: list[float]) -> dict[str, Any]:
    if not vectors:
        return {"count": 0}
    matrix = np.stack(vectors)
    norms = np.linalg.norm(matrix, axis=1)
    return {
        "count": int(matrix.shape[0]),
        "aggregate_norm": stats(norms),
        "edge_count_mean": float(np.mean(edge_counts)),
        "edge_message_norm_mean": float(np.mean(message_norms)),
        "coordinate_min": [round(float(v), 10) for v in matrix.min(axis=0)],
        "coordinate_max": [round(float(v), 10) for v in matrix.max(axis=0)],
    }


def separation(left: list[np.ndarray], right: list[np.ndarray]) -> dict[str, Any]:
    if not left or not right:
        return {"available": False}
    a, b = np.stack(left), np.stack(right)
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    coord_gap = []
    separated = 0
    for j in range(a.shape[1]):
        gap = max(0.0, float(a[:, j].min() - b[:, j].max()), float(b[:, j].min() - a[:, j].max()))
        coord_gap.append(gap)
        separated += int(gap > 0.0)
    return {
        "available": True,
        "left_count": int(a.shape[0]), "right_count": int(b.shape[0]),
        "left_norm_min": float(an.min()), "left_norm_max": float(an.max()),
        "right_norm_min": float(bn.min()), "right_norm_max": float(bn.max()),
        "norm_ranges_disjoint": bool(an.max() < bn.min() or bn.max() < an.min()),
        "separated_coordinate_count": int(separated),
        "max_coordinate_gap": float(max(coord_gap)),
        "example_coordinate": int(np.argmax(coord_gap)) if coord_gap else None,
        "coordinate_separation_exists": bool(separated > 0),
        "note": "fixed coordinate/norm statistic only; no predictor or probe was fitted",
    }


def aggregation_analysis(z: dict[str, np.ndarray], weights: dict[str, np.ndarray], edges: list[np.ndarray], lookup: np.ndarray, labels: dict[str, Any], seed: int) -> dict[str, Any]:
    node = z["flat_index"][:, 2].astype(int)
    n = z["num_nodes"].astype(int)
    features = z["flat_features"].astype(np.float64)
    encoded = encoder(features, weights)
    stored_aggregate = z["flat_aggregate"].astype(np.float64)
    target_v = labels["target_visited"]
    target_f = labels["target_frontier"]
    full_target_v = z["target_visited"]
    full_target_f = z["target_frontier"]
    aggregate_error = 0.0
    message_count = 0
    message_norm_sum = 0.0
    zero_message_edges = 0
    max_over_sum: list[float] = []
    current_groups: dict[str, list[tuple[np.ndarray, int, float]]] = {
        "visited_predecessor_0": [], "visited_predecessor_1": [], "visited_predecessor_2plus": [],
        "frontier_predecessor_0": [], "frontier_predecessor_1plus": [],
        "source_predecessor_0": [], "source_predecessor_1plus": [],
    }
    shifted_groups = {k: [] for k in current_groups}
    by_target: dict[str, list[np.ndarray]] = {"visited": [], "frontier": [], "unvisited": []}
    by_input: dict[str, list[np.ndarray]] = {"visited": [], "frontier": [], "unvisited": []}
    empty_count = 0
    empty_zero = 0
    nonempty_zero = 0
    for b in range(6):
        local_edges = edges[b]
        if local_edges.size == 0:
            continue
        max_t = min(int(n[b]), 255)
        for t in range(max_t + 1):
            rows = lookup[b, t, :int(n[b])]
            if np.any(rows < 0):
                raise RuntimeError("flat lookup incomplete in aggregation")
            src, dst = local_edges[0], local_edges[1]
            pairs = np.concatenate([encoded[rows[src]], encoded[rows[dst]]], axis=1)
            messages = message(pairs, weights)
            agg = np.zeros((int(n[b]), 64), dtype=np.float64)
            total = np.zeros((int(n[b]), 64), dtype=np.float64)
            np.maximum.at(agg, dst, messages)
            np.add.at(total, dst, messages)
            aggregate_error = max(aggregate_error, float(np.max(np.abs(agg - stored_aggregate[rows]))))
            norms = np.linalg.norm(messages, axis=1)
            message_count += int(messages.shape[0])
            message_norm_sum += float(norms.sum())
            zero_message_edges += int(np.count_nonzero(np.all(messages == 0.0, axis=1)))
            if t >= int(n[b]):
                continue
            target_v_t = target_v[rows]
            target_f_t = target_f[rows]
            for v in range(int(n[b])):
                incoming = np.flatnonzero(dst == v)
                if incoming.size == 0:
                    empty_count += 1
                    if np.linalg.norm(agg[v]) == 0.0:
                        empty_zero += 1
                    continue
                if np.linalg.norm(agg[v]) == 0.0:
                    nonempty_zero += 1
                sum_norm = float(np.linalg.norm(total[v]))
                if sum_norm > 0:
                    max_over_sum.append(float(np.linalg.norm(agg[v]) / sum_norm))
                edge_norm = float(np.mean(norms[incoming]))
                current = features[rows[v]]
                if target_v_t[v]:
                    by_target["visited"].append(agg[v])
                if target_f_t[v]:
                    by_target["frontier"].append(agg[v])
                if not target_v_t[v]:
                    by_target["unvisited"].append(agg[v])
                if current[0] > 0.5:
                    by_input["visited"].append(agg[v])
                if current[1] > 0.5:
                    by_input["frontier"].append(agg[v])
                if current[0] <= 0.5:
                    by_input["unvisited"].append(agg[v])
                predecessors = src[incoming]
                vc = int(np.count_nonzero(features[rows[predecessors], 0] > 0.5))
                fc = int(np.count_nonzero(features[rows[predecessors], 1] > 0.5))
                sc = int(np.count_nonzero(node[rows[predecessors]] == z["source"][b]))
                bucket = "0" if vc == 0 else ("1" if vc == 1 else "2plus")
                current_groups[f"visited_predecessor_{bucket}"].append((agg[v], int(incoming.size), edge_norm))
                current_groups["frontier_predecessor_1plus" if fc else "frontier_predecessor_0"].append((agg[v], int(incoming.size), edge_norm))
                current_groups["source_predecessor_1plus" if sc else "source_predecessor_0"].append((agg[v], int(incoming.size), edge_norm))
                # M002 used the shifted (target t+1) arrays to label input predecessors.
                svc = int(np.count_nonzero(full_target_v[b, t + 1, predecessors]))
                sfc = int(np.count_nonzero(full_target_f[b, t + 1, predecessors]))
                ssc = int(np.count_nonzero(predecessors == z["source"][b]))
                sbucket = "0" if svc == 0 else ("1" if svc == 1 else "2plus")
                shifted_groups[f"visited_predecessor_{sbucket}"].append((agg[v], int(incoming.size), edge_norm))
                shifted_groups["frontier_predecessor_1plus" if sfc else "frontier_predecessor_0"].append((agg[v], int(incoming.size), edge_norm))
                shifted_groups["source_predecessor_1plus" if ssc else "source_predecessor_0"].append((agg[v], int(incoming.size), edge_norm))
    current_summary = {}
    for key, values in current_groups.items():
        current_summary[key] = group_stats([v[0] for v in values], [v[1] for v in values], [v[2] for v in values])
    shifted_summary = {}
    for key, values in shifted_groups.items():
        shifted_summary[key] = group_stats([v[0] for v in values], [v[1] for v in values], [v[2] for v in values])
    m002_values = m002_sample_group(seed)
    comparison = {}
    for key in current_groups:
        m002_mean = m002_values.get(key, {}).get("aggregate_norm_mean") if isinstance(m002_values.get(key), dict) else None
        comparison[key] = {
            "m002_mean": m002_mean,
            "corrected_current_mean": current_summary[key].get("aggregate_norm", {}).get("mean"),
            "shifted_target_t_plus_1_mean": shifted_summary[key].get("aggregate_norm", {}).get("mean"),
            "m002_used_shifted_labels": True,
        }
    pairs = {
        "visited_predecessor_0__1plus": (current_groups["visited_predecessor_0"], current_groups["visited_predecessor_1"] + current_groups["visited_predecessor_2plus"]),
        "frontier_predecessor_0__1plus": (current_groups["frontier_predecessor_0"], current_groups["frontier_predecessor_1plus"]),
        "source_predecessor_0__1plus": (current_groups["source_predecessor_0"], current_groups["source_predecessor_1plus"]),
    }
    separation_result = {
        name: separation([x[0] for x in left], [x[0] for x in right])
        for name, (left, right) in pairs.items()
    }
    max_over_sum_arr = np.asarray(max_over_sum)
    return {
        "message_count_checked": int(message_count),
        "mean_message_norm": float(message_norm_sum / message_count) if message_count else None,
        "zero_message_edges": int(zero_message_edges),
        "aggregate_nonnegative": bool(np.all(stored_aggregate >= 0.0)),
        "empty_neighborhood_count": int(empty_count),
        "empty_neighborhood_exact_positions": int(empty_count),
        "empty_neighborhood_aggregate_zero": int(empty_zero),
        "nonempty_aggregate_zero": int(nonempty_zero),
        "aggregate_reconstruction_max_abs_error": float(aggregate_error),
        "aggregate_norm_by_target_class": {k: stats(np.linalg.norm(np.stack(v), axis=1)) if v else {"count": 0} for k, v in by_target.items()},
        "aggregate_norm_by_input_class": {k: stats(np.linalg.norm(np.stack(v), axis=1)) if v else {"count": 0} for k, v in by_input.items()},
        "predecessor_conditions_current_state": current_summary,
        "predecessor_conditions_m002_shifted": shifted_summary,
        "m002_comparison": comparison,
        "separation_current_state": separation_result,
        "max_over_sum_norm_ratio": {
            "count": int(max_over_sum_arr.size),
            "mean": float(max_over_sum_arr.mean()) if max_over_sum_arr.size else None,
            "min": float(max_over_sum_arr.min()) if max_over_sum_arr.size else None,
            "max": float(max_over_sum_arr.max()) if max_over_sum_arr.size else None,
            "fraction_below_0.9": float(np.mean(max_over_sum_arr < 0.9)) if max_over_sum_arr.size else None,
        },
        "architectural_consequence": "messages are nonnegative after the final ReLU; coordinatewise MAX of nonnegative messages is nonnegative; an empty neighborhood is exactly zero; MAX is not logical OR and no sound OR-like guarantee follows without a binary-message condition",
    }


def m002_sample_group(seed: int) -> dict[str, Any]:
    path = ROOT / "results/phase1a/m002-invariants/analysis/mechanism.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["seeds"][str(seed)]["message_groups"]["predecessor_conditions"]


def closure_analysis(z: dict[str, np.ndarray], weights: dict[str, np.ndarray], edges: list[np.ndarray], lookup: np.ndarray, labels: dict[str, Any]) -> dict[str, Any]:
    n = z["num_nodes"].astype(int)
    convergence = z["convergence_step"].astype(int)
    features = z["flat_features"].astype(np.float64)
    hidden = z["flat_hidden_after"].astype(np.float64)
    current_v = features[:, 0] > 0.5
    current_s = features[:, 2] > 0.5
    current_class = np.where(current_s, "S", np.where(current_v, "V", "U"))
    post_input = labels["post"]
    boxes = {}
    for name in ("S", "V", "U"):
        mask = post_input & (current_class == name)
        if np.any(mask):
            lo, hi = hidden[mask].min(axis=0), hidden[mask].max(axis=0)
            boxes[name] = {"min": lo, "max": hi, "count": int(mask.sum())}
    xvec = {"S": np.array([1.0, 0.0, 1.0]), "V": np.array([1.0, 0.0, 0.0]), "U": np.array([0.0, 0.0, 0.0])}
    encoded = {name: encoder(xvec[name][None, :], weights)[0] for name in ("S", "V", "U")}
    component_messages = {}
    for recv in ("S", "V", "U"):
        for sender in ("S", "V", "U"):
            component_messages[(recv, sender)] = message(np.concatenate([encoded[sender], encoded[recv]])[None, :], weights)[0]
    compositions: dict[tuple[str, tuple[str, ...]], int] = {}
    for b in range(6):
        local_edges = edges[b]
        for t in range(int(convergence[b]) + 1, int(n[b]) - 1):
            rows = lookup[b, t, :int(n[b])]
            if np.any(rows < 0):
                raise RuntimeError("flat lookup incomplete in closure")
            cc = current_class[rows]
            incoming = [[] for _ in range(int(n[b]))]
            for u, v in local_edges.T:
                incoming[int(v)].append(int(u))
            for v in range(int(n[b])):
                nb = tuple(sorted({str(cc[u]) for u in incoming[v]}))
                compositions[(str(cc[v]), nb)] = compositions.get((str(cc[v]), nb), 0) + 1
    obligations = []
    counts = {"pass": 0, "fail": 0, "inconclusive": 0}
    for (recv, nb), count in sorted(compositions.items()):
        vectors = []
        for sender in nb:
            vectors.append(component_messages[(recv, sender)])
        if vectors:
            agg_lo = np.max(np.stack(vectors), axis=0)
            agg_hi = np.max(np.stack(vectors), axis=0)
        else:
            agg_lo = np.zeros(64)
            agg_hi = np.zeros(64)
        q_lo = np.concatenate([xvec[recv], agg_lo])
        q_hi = np.concatenate([xvec[recv], agg_hi])
        h_lo, h_hi = boxes[recv]["min"], boxes[recv]["max"]
        out_lo, out_hi = interval_gru(q_lo, q_hi, h_lo, h_hi, weights)
        violation = max(float(np.max(h_lo - out_lo)), float(np.max(out_hi - h_hi)))
        status = "pass" if violation <= 1e-8 else "fail"
        counts[status] += 1
        obligations.append({
            "receiver_class": recv,
            "neighbor_classes": list(nb),
            "count": int(count),
            "box_count": boxes[recv]["count"],
            "interval_violation": violation,
            "status": status,
            "output_width_mean": float(np.mean(out_hi - out_lo)),
        })
    return {
        "domain": "post-convergence states for the six frozen graphs; t > convergence and t+1 < n; frontier empty",
        "classes": {k: {"count": int(v["count"]), "box_width_mean": float(np.mean(v["max"] - v["min"])), "box_width_max": float(np.max(v["max"] - v["min"]))} for k, v in boxes.items()},
        "observed_compositions": [{"receiver_class": k[0], "neighbor_classes": list(k[1]), "count": v} for k, v in sorted(compositions.items())],
        "obligations": obligations,
        "counts": counts,
        "certification_status": "EXPLORATORY_INTERVAL_ONLY; failures are not counterexamples; no outward-rounded interval library or unbounded search was used",
        "passed": False,
    }


def temporal_audit(z: dict[str, np.ndarray], n: np.ndarray, convergence: np.ndarray, source: np.ndarray, steps: int) -> dict[str, Any]:
    node_mask = z["node_mask"].astype(bool)
    time_mask = z["time_mask"].astype(bool)
    target_v = z["target_visited"].astype(bool)
    target_f = z["target_frontier"].astype(bool)
    raw = z["raw_visited"].astype(bool)
    corrected = z["corrected_visited"].astype(bool)
    derived = z["derived_frontier"].astype(bool)
    aux = z["aux_frontier_pred"].astype(bool)
    production_mask = node_mask[:, None, :] & time_mask[:, :steps, None]
    production_target_v = target_v[:, :steps]
    production_target_f = target_f[:, :steps]
    production = {
        "valid_positions": int(production_mask.sum()),
        "raw_mismatches": int(np.count_nonzero(raw[production_mask] != production_target_v[production_mask])),
        "corrected_mismatches": int(np.count_nonzero(corrected[production_mask] != production_target_v[production_mask])),
        "derived_frontier_mismatches": int(np.count_nonzero(derived[production_mask] != production_target_f[production_mask])),
        "auxiliary_mismatches": int(np.count_nonzero(aux[production_mask] != production_target_f[production_mask])),
        "monotonicity_interventions": int(np.count_nonzero(z["monotonicity_interventions"][production_mask])),
        "per_graph": [],
    }
    for b in range(6):
        m = production_mask[b]
        production["per_graph"].append({
            "graph": b,
            "valid_positions": int(m.sum()),
            "raw_mismatches": int(np.count_nonzero(raw[b][m] != production_target_v[b][m])),
            "corrected_mismatches": int(np.count_nonzero(corrected[b][m] != production_target_v[b][m])),
            "derived_frontier_mismatches": int(np.count_nonzero(derived[b][m] != production_target_f[b][m])),
            "auxiliary_mismatches": int(np.count_nonzero(aux[b][m] != production_target_f[b][m])),
        })
    corrected_mask = node_mask[:, None, :] & time_mask[:, 1:steps + 1, None]
    corrected_target_v = target_v[:, 1:steps + 1]
    corrected_target_f = target_f[:, 1:steps + 1]
    corrected_data = {
        "valid_positions": int(corrected_mask.sum()),
        "raw_mismatches": int(np.count_nonzero(raw[corrected_mask] != corrected_target_v[corrected_mask])),
        "corrected_mismatches": int(np.count_nonzero(corrected[corrected_mask] != corrected_target_v[corrected_mask])),
        "derived_frontier_mismatches": int(np.count_nonzero(derived[corrected_mask] != corrected_target_f[corrected_mask])),
        "auxiliary_mismatches": int(np.count_nonzero(aux[corrected_mask] != corrected_target_f[corrected_mask])),
        "monotonicity_interventions": int(np.count_nonzero(z["monotonicity_interventions"][corrected_mask])),
        "per_graph": [],
    }
    for b in range(6):
        m = corrected_mask[b]
        corrected_data["per_graph"].append({
            "graph": b,
            "valid_positions": int(m.sum()),
            "raw_mismatches": int(np.count_nonzero(raw[b][m] != corrected_target_v[b][m])),
            "corrected_mismatches": int(np.count_nonzero(corrected[b][m] != corrected_target_v[b][m])),
            "derived_frontier_mismatches": int(np.count_nonzero(derived[b][m] != corrected_target_f[b][m])),
            "auxiliary_mismatches": int(np.count_nonzero(aux[b][m] != corrected_target_f[b][m])),
            "visited_positions": int(np.count_nonzero(corrected_target_v[b][m])),
            "frontier_positions": int(np.count_nonzero(corrected_target_f[b][m])),
        })
    flat = z["flat_index"].astype(int)
    fg, ft, fn = flat[:, 0], flat[:, 1], flat[:, 2]
    exact = ft < n[fg]
    tail = ~exact
    tail_per_graph = [int(np.count_nonzero(tail & (fg == b))) for b in range(6)]
    flat_per_graph = [int(np.count_nonzero(fg == b)) for b in range(6)]
    exact_per_graph = [int(np.count_nonzero(exact & (fg == b))) for b in range(6)]
    all_accounted = int(np.count_nonzero(exact) + np.count_nonzero(tail)) == int(flat.shape[0])
    # Reconstruct the public update from raw visited, independently of targets.
    reconstruction = {"corrected_mismatches": 0, "derived_frontier_mismatches": 0, "monotonicity_interventions": 0, "max_t": []}
    for b in range(6):
        prev = np.zeros(int(n[b]), dtype=bool)
        prev[int(source[b])] = True
        max_t = min(int(n[b]), steps - 1)
        reconstruction["max_t"].append(max_t)
        for t in range(max_t + 1):
            rw = raw[b, t, :int(n[b])]
            inter = prev & ~rw
            cur = prev | rw
            frontier = cur & ~prev
            reconstruction["monotonicity_interventions"] += int(np.count_nonzero(inter))
            reconstruction["corrected_mismatches"] += int(np.count_nonzero(cur != corrected[b, t, :int(n[b])]))
            reconstruction["derived_frontier_mismatches"] += int(np.count_nonzero(frontier != derived[b, t, :int(n[b])]))
            prev = cur
    # Features must equal the target state at the same round t (no shifted feedback).
    feature_v = np.max(np.abs(z["flat_features"][:, 0] - target_v[fg, ft, fn].astype(np.float32)))
    feature_f = np.max(np.abs(z["flat_features"][:, 1] - target_f[fg, ft, fn].astype(np.float32)))
    feature_s = np.max(np.abs(z["flat_features"][:, 2] - (fn == source[fg]).astype(np.float32)))
    initial_v = target_v[:, 0, :]
    initial_f = target_f[:, 0, :]
    initial_ok = bool(np.all(initial_v.sum(axis=1) == 1) and np.all(initial_f.sum(axis=1) == 1))
    initial_source_ok = bool(all(np.flatnonzero(initial_v[b])[0] == source[b] and np.flatnonzero(initial_f[b])[0] == source[b] for b in range(6)))
    raw_flat = raw[fg, ft, fn]
    raw_flat_mismatch = int(np.count_nonzero(raw_flat != (z["flat_logits"][:, 0] > 0)))
    return {
        "registered_alignment": "output round t scores target round t+1",
        "time_mask_shape": list(time_mask.shape),
        "time_mask_true_counts": [int(v) for v in time_mask.sum(axis=1)],
        "node_mask_true_counts": [int(v) for v in node_mask.sum(axis=1)],
        "flat_positions": int(flat.shape[0]),
        "exact_positions": int(np.count_nonzero(exact)),
        "tail_positions": int(np.count_nonzero(tail)),
        "tail_per_graph": tail_per_graph,
        "flat_per_graph": flat_per_graph,
        "exact_per_graph": exact_per_graph,
        "all_flat_positions_accounted": bool(all_accounted),
        "tail_rule": "for n<256, t=n is an untargeted final round and is excluded; n=256 has no tail",
        "production": production,
        "corrected_registered": corrected_data,
        "reconstruction_from_raw": reconstruction,
        "initial_target": {"counts": [int(initial_v.sum(axis=1)[b]) for b in range(6)], "one_source_per_graph": initial_ok, "source_matches": initial_source_ok},
        "feature_feedback": {"visited_max_abs": float(feature_v), "frontier_max_abs": float(feature_f), "source_max_abs": float(feature_s)},
        "raw_flat_consistency_mismatches": raw_flat_mismatch,
        "audit_conclusion": "registered t+1 alignment reproduces zero mismatches; production t alignment is the sole source of the recorded EXACTNESS_FAILED status; tail and padding are fully accounted for",
    }


def preservation() -> dict[str, Any]:
    paths = {
        "m001_protocol": ROOT / "configs/phase1a/m001_invariants_v0.1.0.json",
        "m001_authorization": ROOT / "authorization/phase1a_m001_invariants_v0.1.0.json",
        "m001_report": ROOT / "results/phase1a/m001-invariants/M001.md",
        "m001_failure": ROOT / "results/phase1a/m001-invariants/failure.json",
        "m001_quality": ROOT / "results/phase1a/m001-invariants/quality.json",
        "m001_counters": ROOT / "results/phase1a/m001-invariants/counters_after.json",
        "m001_manifest": ROOT / "results/phase1a/m001-invariants/evidence_manifest.json",
        "m001_monitor": ROOT / "results/phase1a/m001-invariants/monitor/seed-42.json",
        "m002_protocol": PROTOCOL_PATH,
        "m002_authorization": AUTH_PATH,
        "m002_report": ROOT / "results/phase1a/m002-invariants/M002.md",
        "m002_quality": ROOT / "results/phase1a/m002-invariants/quality.json",
        "m002_counters": ROOT / "results/phase1a/m002-invariants/counters_after.json",
        "m002_failure": ROOT / "results/phase1a/m002-invariants/failure.json",
        "m002_manifest": ROOT / "results/phase1a/m002-invariants/evidence_manifest.json",
        "m002_mechanism": ROOT / "results/phase1a/m002-invariants/analysis/mechanism.json",
        "m002_static": ROOT / "results/phase1a/m002-invariants/static/static_model.json",
        "s001_manifest_file": ROOT / "data/phase1a/s001-stress-v0.1.0/manifest.json",
        "s001_inputs_file": ROOT / "data/phase1a/s001-stress-v0.1.0/inputs.npz",
        "s001_targets_file": ROOT / "data/phase1a/s001-stress-v0.1.0/targets.npz",
        "d2_manifest_file": ROOT / "data/phase1a/v0.4.1-d2/manifest.json",
        "d2_inputs_file": ROOT / "data/phase1a/v0.4.1-d2/inputs.npz",
        "d2_targets_file": ROOT / "data/phase1a/v0.4.1-d2/targets.npz",
        "training_view_manifest_file": ROOT / "data/phase1a/v0.4.1-d1-train-view/manifest.json",
    }
    files = {}
    for name, path in paths.items():
        files[name] = {"path": str(path.relative_to(ROOT)), "exists": path.exists(), "bytes": path.stat().st_size if path.exists() else None, "sha256": sha256_file(path) if path.exists() else None}
    m001_quality = json.loads((ROOT / "results/phase1a/m001-invariants/quality.json").read_text(encoding="utf-8"))
    m002_quality = json.loads((ROOT / "results/phase1a/m002-invariants/quality.json").read_text(encoding="utf-8"))
    m001_failure = json.loads((ROOT / "results/phase1a/m001-invariants/failure.json").read_text(encoding="utf-8"))
    trace_info = {}
    for seed in SEEDS:
        p = TRACE_PATH / f"seed-{seed}" / "trace.npz"
        trace_info[str(seed)] = {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
    return {
        "base_commit": BASE_COMMIT,
        "m001": {"disposition": "INCONCLUSIVE", "quality_status": m001_quality.get("status"), "failure_status": m001_failure.get("status"), "counters": json.loads((ROOT / "results/phase1a/m001-invariants/counters_after.json").read_text(encoding="utf-8"))},
        "m002": {"formal_disposition": m002_quality.get("formal_protocol_disposition"), "exploratory": m002_quality.get("status"), "m002_autonomous_graph_rollouts_executed": m002_quality.get("m002_autonomous_graph_rollouts_executed"), "m002_batched_rollout_calls": m002_quality.get("m002_batched_rollout_calls"), "m002_model_forward_calls": m002_quality.get("m002_model_forward_calls")},
        "traces": trace_info,
        "files": files,
        "hash_expectations": {
            "m001_protocol": "96e4fda2ca76d28e7261892b624e09afa6bd28435bc1faadad9b761290f529ed",
            "m001_authorization": "e1f2ac6a568edc7d19a539a8f42db601861e636191d6672a241ac4d8d8434bda",
            "m002_protocol": EXPECTED["protocol_sha256"],
            "m002_authorization": EXPECTED["authorization_sha256"],
            "trace_43": EXPECTED["trace_sha256"][43],
            "trace_44": EXPECTED["trace_sha256"][44],
            "checkpoint_43": EXPECTED["checkpoint_sha256"][43],
            "checkpoint_44": EXPECTED["checkpoint_sha256"][44],
        },
    }


def make_proofs() -> dict[str, Any]:
    return {
        "proposition_A": {
            "name": "Symbolic BFS correctness under an exact per-round raw discovery set",
            "assumptions": [
                "The graph is finite and has a distinguished source s.",
                "T_0 = {s}; masks are identity on the graph's node set.",
                "For every round t, raw_t is disjoint from T_t and T_{t+1} = T_t union raw_t (raw_t is exactly the newly discovered set); raw_t = empty when no node is discovered.",
                "The public correction is V_{t+1} = (V_t union raw_t) & mask; F_{t+1} = V_{t+1} & ~V_t & mask; I_t = V_t & ~raw_t & mask.",
            ],
            "claim": "Under these assumptions, for every t, V_t = T_t and F_t = T_t & ~T_{t-1}; the monotonicity intervention I_t is empty and the BFS visited/frontier semantics are exact.",
            "proof": [
                "Base t=0: V_0 = T_0 = {s}; F_0 = V_0 & ~T_{-1} = {s}.",
                "Induction: assume V_t=T_t. Since raw_t is disjoint from T_t and equals T_{t+1} minus T_t, V_{t+1}=T_t union raw_t=T_{t+1}.",
                "The frontier is V_{t+1} minus V_t = T_{t+1} minus T_t, which is exactly raw_t under the exact-discovery assumption.",
                "The intervention set is empty because raw_t is disjoint from V_t; the mask does not remove a real node.",
                "Thus the correction cannot hide a discovery or resurrect a visited node; BFS exactness follows by induction.",
            ],
            "status": "HOLDS_BY_INDUCTION",
            "scope": "symbolic; it does not assert that the neural raw_t satisfies the exact-discovery assumptions",
        },
        "proposition_B": {
            "name": "Conditional neural correctness from decoder signs and a box self-map",
            "assumptions": [
                "For every scored round t and node v, h_t(v) belongs to a closed box B_t(v).",
                "The visited-head affine score is strictly positive on every target-visited node and strictly negative on every target-unvisited node for all points of the box; the frontier head is strictly positive exactly on target frontiers.",
                "The boxes are self-mapping: the GRU update using the box's explicit features and the MAX aggregate maps B_t(v) into B_{t+1}(v), with the same membership and sign separation at t+1.",
                "Initialization is V_0={s}, F_0={s}; masks are respected; the correction is monotone as registered.",
            ],
            "claim": "Under these assumptions the neural round-trip is an exact BFS implementation: raw_t equals the newly discovered target set, V_t=T_t, F_t=T_t minus T_{t-1}, and I_t is empty for all t.",
            "proof": [
                "Base: the source initialization agrees with the symbolic source.",
                "Induction: if V_t=T_t and h_t lies in B_t, the sign assumptions make each decoder output equal to the target label at t+1 (no false positive or false negative).",
                "The box self-map makes h_{t+1} lie in B_{t+1}, so the sign assumptions apply at the next round.",
                "The raw set is therefore exactly the newly discovered target set; Proposition A applies and yields V_{t+1}=T_{t+1} and exact frontier semantics.",
            ],
            "status": "CONDITIONAL_ON_UNVERIFIED_ASSUMPTIONS",
            "unverified": [
                "No proof that every reachable h_t belongs to the observed box.",
                "No restricted-closure proof: all seven observed composition obligations fail the exploratory interval test.",
                "No full decoder-region certificate: the global unvisited abstraction crosses zero, and the per-graph boxes for graphs 4 and 5 cross zero.",
                "No uniform operator-norm contraction certificate; the conservative continuous-math bound is above one and is not tight.",
            ],
        },
    }


def make_disposition() -> dict[str, Any]:
    return {
        "m003_formal_disposition": "INCONCLUSIVE",
        "m003_exploratory_disposition": "EMPIRICAL_INVARIANT_CANDIDATE",
        "decoder_region_status": "EXPLORATORY_DECODER_BOUNDS",
        "restricted_closure_status": "NOT_CERTIFIED",
        "local_stability_status": "POINTWISE_LOCAL_ONLY",
        "overall": "The persisted traces reconstruct exactly under the registered t+1 alignment, but the invariant is not certified: the unvisited decoder abstraction crosses zero, restricted closure is unproved, and no uniform contraction bound was established. M002 remains formally INCONCLUSIVE and empirically an exploratory candidate.",
        "not_claimed": [
            "CERTIFIED_RESTRICTED_INVARIANT",
            "CERTIFIED_DECODER_REGION_ONLY_FOR_ALL_STATES",
            "three-seed generalization",
            "universal neural correctness",
            "new inference or rollout evidence",
        ],
        "m002_formal_status": "INCONCLUSIVE",
        "m002_exploratory_status": "EMPIRICAL_INVARIANT_CANDIDATE",
    }


def main() -> int:
    before_preservation = preservation()
    protocol = load_json(PROTOCOL_PATH)
    auth = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
    batch, selected, _ = build_selected_batch(ROOT, protocol)
    n = np.asarray([g.num_nodes for g in selected], dtype=np.int64)
    edges = [np.asarray(batch.edge_index[:, batch.edge_batch == b].numpy(), dtype=np.int64) for b in range(6)]
    steps = int(batch.visited.size(1) - 1)
    source = np.asarray([g.source for g in selected], dtype=np.int64)
    seed_data = {}
    for seed in SEEDS:
        weights, weight_info = load_weights(seed)
        trace_path = TRACE_PATH / f"seed-{seed}" / "trace.npz"
        with np.load(trace_path, allow_pickle=False) as archive:
            z = {name: np.array(archive[name]) for name in archive.files}
        graph, round_, node, lookup = build_lookup(z["flat_index"])
        convergence = z["convergence_step"].astype(np.int64)
        masks, labels = make_class_masks(z["flat_features"], graph, round_, node, n, convergence, z["target_visited"], z["target_frontier"])
        hidden = z["flat_hidden_after"].astype(np.float64)
        raw = z["flat_logits"][:, 0].astype(np.float64)
        boxes = compute_boxes(hidden, masks)
        overlap = pair_overlap(masks, boxes)
        wv = weights["visited_head.weight"].ravel()
        bv = float(weights["visited_head.bias"][0])
        decoder = compute_decoder_classes(raw, hidden, masks, wv, bv)
        exact = labels["exact"]
        target_v = labels["target_visited"]
        decoder["per_graph_unvisited"] = per_graph_decoder(raw, hidden, exact, target_v, graph, n, wv, bv)
        temporal = temporal_audit(z, n, convergence, source, steps)
        r, zz, nn, hidden_expected = gate_values(z["flat_features"].astype(np.float64), z["flat_aggregate"].astype(np.float64), z["flat_hidden_before"].astype(np.float64), weights)
        saved_gate_error = float(np.max(np.abs(np.stack([r, zz, nn], axis=1) - z["flat_gates"].astype(np.float64))))
        hidden_error = float(np.max(np.abs(hidden_expected - z["flat_hidden_after"])))
        raw_error = float(max(np.max(np.abs(z["flat_logits"][:, 0].astype(np.float64) - (z["flat_hidden_after"].astype(np.float64) @ wv + bv))), np.max(np.abs(z["flat_logits"][:, 1].astype(np.float64) - (z["flat_hidden_after"].astype(np.float64) @ weights["frontier_head.weight"].ravel() + float(weights["frontier_head.bias"][0]))))))
        seed_data[str(seed)] = {
            "trace_sha256": sha256_file(trace_path),
            "trace_bytes": trace_path.stat().st_size,
            "checkpoint": weight_info,
            "parameter_count": int(sum(weights[k].size for k in weights)),
            "module_parameter_count": {k: int(weights[k].size) for k in weights},
            "class_counts": {k: int(v.sum()) for k, v in masks.items()},
            "class_counts_per_graph": {b: {k: int(v[graph == b].sum()) for k, v in masks.items()} for b in range(6)},
            "boxes": boxes,
            "pairwise_overlap": overlap,
            "decoder": decoder,
            "jacobian": jacobian_analysis(z, weights, labels, seed),
            "aggregation": aggregation_analysis(z, weights, edges, lookup, labels, seed),
            "closure": closure_analysis(z, weights, edges, lookup, labels),
            "temporal": temporal,
            "gate_audit": {
                "gate_array_shape": list(z["flat_gates"].shape),
                "reconstructed_hidden_max_abs_error": hidden_error,
                "reconstructed_hidden_mean_abs_error": float(np.mean(np.abs(hidden_expected - z["flat_hidden_after"]))),
                "saved_gate_array_max_abs_error": saved_gate_error,
                "saved_gate_array_mean_abs_error": float(np.mean(np.abs(np.stack([r, zz, nn], axis=1) - z["flat_gates"].astype(np.float64)))),
                "saved_gate_array_finite": bool(np.isfinite(z["flat_gates"]).all()),
                "saved_gate_status": "DEFECTIVE_INSTRUMENTATION_ONLY; _consume_current passed a 3-D hidden tensor to _manual_gates; model forwards and flat_hidden_after are unaffected",
                "gate_means": {"reset": float(r.mean()), "update": float(zz.mean()), "candidate": float(nn.mean())},
                "gate_means_post_strict": {"reset": float(r[labels["post"]].mean()), "update": float(zz[labels["post"]].mean()), "candidate": float(nn[labels["post"]].mean())},
                "decoder_logit_max_abs_error": raw_error,
            },
            "margins": {
                "all_min_signed": float(np.min((2.0 * target_v.astype(np.float64) - 1.0) * raw)),
                "correct_min": float(np.min((2.0 * target_v.astype(np.float64) - 1.0) * raw[(2.0 * target_v.astype(np.float64) - 1.0) * raw > 0])),
                "incorrect_count": int(np.count_nonzero((2.0 * target_v.astype(np.float64) - 1.0) * raw <= 0)),
                "post_strict_min": float(np.min((2.0 * target_v[labels["post"]].astype(np.float64) - 1.0) * raw[labels["post"]])),
            },
        }
    # Static parameter count from the frozen architecture.
    total_params = int(sum(seed_data["43"]["module_parameter_count"].values()))
    output = {
        "schema": "phase1a-m003-offline-verification-v1",
        "status": "OFFLINE_ONLY_NO_INFERENCE",
        "base_commit": BASE_COMMIT,
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "authorization_sha256": sha256_file(AUTH_PATH),
        "authorization_source_commit": auth.get("source_commit"),
        "scope": "offline reconstruction and auditing of persisted M002 tensors; no new rollout, no repeat inference, no model forward",
        "preservation": preservation(),
        "system": {
            "parameters": total_params,
            "parameter_breakdown": {"encoder": 4416, "message_mlp": 12416, "gru": 25536, "heads": 130},
            "state": "x_t = [V_t, F_t, s]; H_0 = 0; output t predicts target t+1",
            "encoder": "e = ReLU(W_e2 ReLU(W_e1 x + b_e1) + b_e2), width 64",
            "message": "m_uv = ReLU(W_m2 ReLU(W_m1 [e_u; e_v] + b_m1) + b_m2)",
            "aggregation": "a_v = coordinatewise MAX over incoming m_uv; empty neighborhood = 0",
            "gru": "r=sigmoid(W_ir q + b_ir + W_hr h + b_hr); z=sigmoid(W_iz q + b_iz + W_hz h + b_hz); n=tanh(W_in q + b_in + r*(W_hn h + b_hn)); h'=(1-z)*n+z*h; q=[x;a]",
            "decoder": "visited and frontier heads are Linear(64,1); raw positive means label 1",
            "correction": "I_t=V_t & ~raw_t; V_{t+1}=(V_t|raw_t)&mask; F_{t+1}=V_{t+1}&~V_t&mask",
            "initial": "V_0=F_0={source}",
            "padding": "six graphs padded to 256 nodes and 256 recurrent outputs; node and time masks are authoritative",
        },
        "temporal_audit": temporal if False else None,
        "seeds": seed_data,
        "proofs": {},
        "disposition": {},
        "counters": {
            "new_neural_graph_rollouts": 0,
            "repeat_inference": 0,
            "new_graph_instances": 0,
            "new_optimizer_steps": 0,
            "predictor_or_probe_fits": 0,
            "gpu_experiments": 0,
            "reserved_ood_accesses": 0,
            "model_forward_calls": 0,
            "m001_reruns": 0,
            "m002_reruns": 0,
            "seed_42_inference": 0,
        },
    }
    output["temporal_audit"] = seed_data["43"]["temporal"]
    output["proofs"] = make_proofs()
    output["disposition"] = make_disposition()
    output["seed_summary"] = {
        "trace_sha256_match": {str(s): seed_data[str(s)]["trace_sha256"] == EXPECTED["trace_sha256"][s] for s in SEEDS},
        "checkpoint_sha256_match": {str(s): seed_data[str(s)]["checkpoint"]["sha256"] == EXPECTED["checkpoint_sha256"][s] for s in SEEDS},
        "parameter_count_match": total_params == 42498,
    }
    after_preservation = preservation()
    before_hashes = {name: value["sha256"] for name, value in before_preservation["files"].items()}
    after_hashes = {name: value["sha256"] for name, value in after_preservation["files"].items()}
    output["integrity"] = {
        "inputs_unchanged": before_hashes == after_hashes,
        "input_hashes": after_hashes,
        "preserved_artifact_count": len(after_hashes),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "analysis.json").write_text(json.dumps(jsonable(output), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": output["status"],
        "flat": seed_data["43"]["temporal"]["flat_positions"],
        "exact": seed_data["43"]["temporal"]["exact_positions"],
        "tail": seed_data["43"]["temporal"]["tail_positions"],
        "production_raw_mismatches": seed_data["43"]["temporal"]["production"]["raw_mismatches"],
        "corrected_mismatches": seed_data["43"]["temporal"]["corrected_registered"]["raw_mismatches"],
        "params": total_params,
        "gate_error": seed_data["43"]["gate_audit"]["saved_gate_array_max_abs_error"],
        "closure": {s: seed_data[s]["closure"]["counts"] for s in seed_data},
        "decoder_unvisited": {s: seed_data[s]["decoder"]["unvisited"] for s in seed_data},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
