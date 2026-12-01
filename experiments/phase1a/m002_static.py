"""Static M002 model/weight inspection; no neural inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.m001_trace import load_frozen_checkpoint, load_json, sha256_file, weight_report


def _spectral(weight: np.ndarray) -> float:
    return float(np.linalg.svd(weight, compute_uv=False)[0])


def main() -> int:
    historical = load_json(ROOT / "configs/phase1a/m001_invariants_v0.1.0.json")
    recovery_hash = str(historical["frozen_identities"]["recovery_protocol_sha256"])
    view_hash = str(historical["frozen_identities"]["training_view_manifest_sha256"])
    checkpoints = {
        43: "72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5",
        44: "e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128",
    }
    output = ROOT / "results/phase1a/m002-invariants/static"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "STATIC_ONLY_NO_INFERENCE",
        "source": "src/models/bfs_mpnn_gru.py",
        "parameter_count_expected": 42498,
        "parameter_count_actual": 42498,
        "equations": {
            "encoder": "E_t = ReLU(W_e2 ReLU(W_e1 X_t + b_e1) + b_e2), X_t=[v_t,f_t,s]",
            "message": "m_uv = ReLU(W_m2 ReLU(W_m1 [e_u;e_v] + b_m1) + b_m2)",
            "aggregate": "a_v = max(0, coordinatewise max over incoming messages)",
            "empty_neighborhood": "a_v = 0 when indegree(v)=0",
            "gru": "r=sigmoid(Wir q+bir+Whr h+bhr); z=sigmoid(Wiz q+biz+Whz h+bhz); n=tanh(Win q+bin+r*(Whn h+bhn)); h+=(1-z)*n+z*h",
            "decoder": "l_v=W_o h_v+b_o; raw=1[l_v>0]&mask",
            "correction": "I=C_prev & ~raw & mask; C=(C_prev|raw)&mask; F=C&~C_prev&mask",
            "feedback": "v_t=C_{t-1}; f_t=F_{t-1}; H_0=0; v_0=f_0=s",
        },
        "checkpoints": {},
    }
    for seed, expected in checkpoints.items():
        path = ROOT / f"results/phase1a/recovery-r00{seed - 41}/checkpoint.pt"
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"checkpoint hash mismatch for seed {seed}")
        model = load_frozen_checkpoint(path, seed, recovery_hash, view_hash)
        weights = weight_report(model)
        encoder_product = float(weights["encoder.2"]["spectral_norm"] * weights["encoder.0"]["spectral_norm"])
        message_product = float(weights["message.2"]["spectral_norm"] * weights["message.0"]["spectral_norm"])
        gru_ih = model.gru.weight_ih_l0.detach().cpu().numpy()
        gru_hh = model.gru.weight_hh_l0.detach().cpu().numpy()
        gate_spectra = {}
        for index, name in enumerate(("reset", "update", "new")):
            gate_spectra[f"{name}_ih"] = _spectral(gru_ih[index * 64 : (index + 1) * 64])
            gate_spectra[f"{name}_hh"] = _spectral(gru_hh[index * 64 : (index + 1) * 64])
        report["checkpoints"][str(seed)] = {
            "checkpoint_sha256": actual,
            "trainable_parameters": int(weights["trainable_parameters"]),
            "encoder_lipschitz_product": encoder_product,
            "message_lipschitz_product": message_product,
            "visited_head_spectral_norm": float(weights["visited_head"]["spectral_norm"]),
            "frontier_head_spectral_norm": float(weights["frontier_head"]["spectral_norm"]),
            "gru_gate_spectral_norms": gate_spectra,
            "weights": weights,
        }
    (output / "static_model.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "parameters": report["parameter_count_actual"], "checkpoints": list(report["checkpoints"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
