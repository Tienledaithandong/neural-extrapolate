"""Fail-closed preflight for the single canonical Phase 1A D2 build."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, cast

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from data import phase1a_constructive as constructive
from data.dataset import content_hash, dataset_content_hash

APPROVED_COMMIT = "08b055b99d8891eff49687ccfc4c9eb25b59f968"
PROTOCOL = ROOT / "configs" / "phase1a" / "proposed_protocol_v0.4.1.json"
AUTH = ROOT / "authorization" / "phase1a_dataset_generation_v0.4.1_d2.json"
D0 = ROOT / "data" / "phase1a" / "v0.4.1-d0"
D1 = ROOT / "data" / "phase1a" / "v0.4.1-d1"
VIEW = ROOT / "data" / "phase1a" / "v0.4.1-d1-train-view"
OUTDIR = ROOT / "results" / "phase1a" / "v0.4.1_d2"
D2 = ROOT / "data" / "phase1a" / "v0.4.1-d2"

EXPECTED = {
    "protocol_sha256": "4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09",
    "d0_inputs_sha256": "53a0c06848d73ed55571c153de89c266fe8ca62863d1652f19a84b23805a9c64",
    "d0_targets_sha256": "3d48b62e15ef763c9538db79d0e4bb2297bd595305c25cfd0da06648321bb24f",
    "d0_manifest_sha256": "b111a8ccd93c8685d0e8f835032cc975c17e020f2f08852e17d7c89c5bbf3c8e",
    "d0_content_sha256": "b40fcab1ce27c1f0124b17896ef12c1234eb8418f0f7f88b76f107f268c08c2d",
    "d1_inputs_sha256": "b77c60be3cb59f70cbf2d7ba0868e80d8306fb2058f78c298ec307975eb232e6",
    "d1_targets_sha256": "3f7651655e8a02bbea54dceb8ba25ff9654aef26d69d4c463ca4e3e17e107dcb",
    "d1_manifest_sha256": "e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84",
    "d1_content_sha256": "eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c",
    "view_inputs_sha256": "687b24b560a0e844bd854baea434cfd52e77113dd1146a5436d20b5a336e4fe9",
    "view_targets_sha256": "f4cb8090a64b197a7df5def433574816b34e8ae3e484707f5a1f268646698521",
    "view_manifest_sha256": "3724c4826b33d1f2595fb812991f389d2bb984cd852729b14e8084f3215c83fa",
    "view_content_sha256": "654f84b37f625767a060b5c479ba486a535d11c2b6b52a24d973c788b209953c",
    "matching_sha256": "73352540b90aca326188ab24058b10b8001ad48fd7a9be789fa25e6623ca378b",
    "reservation_sha256": "11f9439c4cb21eb897efe15999ef2b9f298a7e0633b2d5eb27af940c40b9dfe3",
    "slot_spec_sha256": "93f3ef2b788bd60231acd6025cf0def8dfc6f76b9872a0bef3e88cbcf716f537",
    "g5_evidence_sha256": "3ee68736a967ca9aaf4186d6eafb9bc079def7b863a9d42c6d37e2792d0df4b2",
    "heldout_manifest_sha256": "b3a67e2a4af5933ac5ede275c74c2a4474592b608d3851937a6005d6eb39ffba",
    "heldout_artifacts": 37,
    "recovery_protocol_sha256": "ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc",
    "d0_auth_sha256": "b8cc3fc757c7fdffcd393edd317374c948a677199d736ad2e1bc709ff39475b8",
    "d1_auth_sha256": "0946f67b567b428ade771c490cee0d129fc00751c200ac9f428a47fcef84c327",
}

EXPECTED_D2_FAMILIES = {
    "path": 8,
    "cycle": 6,
    "tree": 24,
    "grid": 8,
    "disconnected": 22,
    "isolated": 8,
    "tie": 22,
    "directed_dag": 22,
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {key: np.array(loaded[key], copy=True) for key in loaded.files}


def _canonical_sha(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    failures: list[str] = []
    checks: dict[str, bool] = {}

    def require(name: str, condition: bool, detail: str = "") -> None:
        checks[name] = bool(condition)
        if not condition:
            failures.append(f"{name}: {detail}" if detail else name)

    head = _git("rev-parse", "HEAD")
    require("approved_source_commit", head == APPROVED_COMMIT, f"{head} != {APPROVED_COMMIT}")
    tracked_diff = _git("diff", "--name-only", "HEAD", "--").splitlines()
    require("tracked_worktree_unmodified", not tracked_diff, ", ".join(tracked_diff))
    staged_diff = _git("diff", "--cached", "--name-only", "HEAD", "--").splitlines()
    require("index_unmodified", not staged_diff, ", ".join(staged_diff))
    protected = [
        "data/phase1a/v0.4.1-d0",
        "data/phase1a/v0.4.1-d1",
        "data/phase1a/v0.4.1-d1-train-view",
        "authorization/phase1a_recovery_heldout_v0.5.0.json",
        "results/phase1a/recovery_evaluation",
        "configs/phase1a/proposed_protocol_v0.4.1.json",
    ]
    changed_protected = [
        item
        for item in tracked_diff
        if any(item == path or item.startswith(path + "/") for path in protected)
    ]
    require("protected_paths_unmodified", not changed_protected, ", ".join(changed_protected))

    require("d2_absent", not D2.exists(), str(D2))
    require("d2_auth_exists", AUTH.exists(), str(AUTH))
    require("disposition_exists", (OUTDIR / "execution_deviation_disposition.json").exists())

    protocol_sha = _sha(PROTOCOL)
    require("protocol_sha256", protocol_sha == EXPECTED["protocol_sha256"], protocol_sha)
    protocol = _load(PROTOCOL)

    auth = _load(AUTH)
    auth_sha = _sha(AUTH)
    disposition_sha = _sha(OUTDIR / "execution_deviation_disposition.json")
    require("authorization_id", auth.get("authorization_id") == "phase1a-dataset-generation-20261201-pa004-v041-d2")
    require("authorization_source_commit", auth.get("source_commit") == APPROVED_COMMIT)
    require("authorization_protocol_sha256", auth.get("protocol_sha256") == protocol_sha)
    require("authorization_dataset_generation", auth.get("dataset_generation") is True)
    require("authorization_milestone", auth.get("milestone") == "D2")
    require("authorization_graph_count", int(auth.get("dataset_total_graphs", -1)) == 120)
    require("authorization_builds", int(auth.get("authorized_dataset_builds", -1)) == 1)
    require("authorization_regenerations", int(auth.get("authorized_independent_regenerations", -1)) == 1)
    require("authorization_human_approved", auth.get("human_approved") is True)
    require("authorization_execution_approved", auth.get("execution_approval_recorded") is True)
    require("authorization_no_training", auth.get("training") is False)
    require("authorization_no_ood", auth.get("ood_generation") is False and auth.get("ood_evaluation") is False)
    require("authorization_no_gpu", auth.get("gpu_authorized") is False)
    require("authorization_prior_inputs", auth.get("prior_inputs") == [
        "data/phase1a/v0.4.1-d0/inputs.npz",
        "data/phase1a/v0.4.1-d1/inputs.npz",
    ])
    require("authorization_prior_content", auth.get("prior_dataset_content_sha256") == EXPECTED["d1_content_sha256"])
    require("authorization_prior_manifest", auth.get("prior_manifest_file_sha256") == EXPECTED["d1_manifest_sha256"])
    deviation = cast(dict[str, Any], auth.get("heldout_execution_deviation", {}))
    require("authorization_deviation_hash", deviation.get("sha256") == disposition_sha, str(deviation.get("sha256")))
    require("authorization_deviation_acknowledged", deviation.get("acknowledged") is True)

    prior: dict[str, Any] = {}
    for label, directory, expected in (
        ("d0", D0, EXPECTED),
        ("d1", D1, EXPECTED),
        ("view", VIEW, EXPECTED),
    ):
        files = {
            "inputs": _sha(directory / "inputs.npz"),
            "targets": _sha(directory / "targets.npz"),
            "manifest": _sha(directory / "manifest.json"),
        }
        for key, value in files.items():
            require(f"{label}_{key}_sha256", value == expected[f"{label}_{key}_sha256"], value)
        inputs = _arrays(directory / "inputs.npz")
        targets = _arrays(directory / "targets.npz")
        manifest = _load(directory / "manifest.json")
        content = dataset_content_hash(inputs, targets)
        require(f"{label}_content_sha256", content == expected[f"{label}_content_sha256"], content)
        require(f"{label}_manifest_content", manifest["content_sha256"] == content)
        require(f"{label}_input_content", manifest["input_content_sha256"] == content_hash(inputs))
        require(f"{label}_target_content", manifest["target_content_sha256"] == content_hash(targets))
        if "counts" in manifest:
            graphs = int(manifest["counts"]["graphs"])
            splits = dict(manifest["counts"]["splits"])
        else:
            graphs = len(inputs["num_nodes"])
            splits = dict(Counter(str(value) for value in inputs["split"]))
        prior[label] = {
            "graphs": graphs,
            "content_sha256": content,
            "files": files,
            "splits": splits,
        }
    require("d0_graph_count", prior["d0"]["graphs"] == 12)
    require("d1_graph_count", prior["d1"]["graphs"] == 360)
    require("view_graph_count", prior["view"]["graphs"] == 240)
    require("d1_splits", prior["d1"]["splits"] == {"train": 240, "validation_iid": 120})
    require("view_splits", prior["view"]["splits"] == {"train": 240})
    require("d0_decision", _load(ROOT / "results/phase1a/v0.4.1_d0/decision.json").get("acceptance") == "GO")
    require("d1_decision", _load(ROOT / "results/phase1a/v0.4.1_d1/decision.json").get("acceptance") == "GO")
    require("d0_auth_sha256", _sha(ROOT / "authorization/phase1a_dataset_generation_v0.4.1_d0.json") == EXPECTED["d0_auth_sha256"])
    require("d1_auth_sha256", _sha(ROOT / "authorization/phase1a_dataset_generation_v0.4.1_d1.json") == EXPECTED["d1_auth_sha256"])

    g5_path = ROOT / "results/phase1a/v0.4.1_g5/evidence.json"
    require("g5_evidence_sha256", _sha(g5_path) == EXPECTED["g5_evidence_sha256"])
    integrity = _load(ROOT / "results/phase1a/recovery_preparation/integrity.json")
    require("historical_integrity", integrity.get("status") == "PASS", str(integrity.get("status")))
    require("historical_ood_accesses", int(integrity.get("ood_accesses", -1)) == 0)
    require("historical_d2_d3_zero", int(integrity.get("d2_d3_generations", -1)) == 0)
    checkpoints = cast(dict[str, Any], integrity.get("checkpoints", {}))
    expected_checkpoints = {
        "E001": "ba0c1bf3f47472a5c08aecd19ed40f4bb19a444fcfee287fd79b36f0295c567a",
        "E002": "2b469c2f9b07da695d84e810142312e9609f25131d9096ec3cfe5d2bcde8757f",
        "E003": "40e9c3afcf0fda75b8e91900d2dc1f575003aacf394d865a619b0d284adbd82d",
        "E004": "0d8e738059fedfffbb4aeb3068acb8716801112f310756c241121cc377dab926",
        "E005": "94b88b230a522bef2692f2dc62f5bcc633c244a22aace48f6a038320c45fa3e2",
    }
    require("historical_checkpoints", {k: checkpoints.get(k, {}).get("sha256") for k in expected_checkpoints} == expected_checkpoints)

    heldout_manifest_path = ROOT / "results/phase1a/recovery_evaluation/evidence_manifest.json"
    heldout_sha = _sha(heldout_manifest_path)
    require("heldout_manifest_sha256", heldout_sha == EXPECTED["heldout_manifest_sha256"], heldout_sha)
    heldout = _load(heldout_manifest_path)
    require("heldout_artifact_count", len(heldout.get("artifacts", [])) == EXPECTED["heldout_artifacts"])
    require("heldout_protocol", heldout.get("protocol_sha256") == EXPECTED["recovery_protocol_sha256"])
    heldout_bad: list[str] = []
    for artifact in heldout["artifacts"]:
        path = ROOT / str(artifact["path"])
        if not path.exists() or _sha(path) != artifact["sha256"]:
            heldout_bad.append(str(artifact["path"]))
    require("heldout_artifacts_verified", not heldout_bad, ", ".join(heldout_bad))

    phase0 = _load(ROOT / "results/phase0/pilot/metrics.json")
    require("phase0_status", phase0.get("status") == "pass")
    require("phase0_content", phase0["dataset"]["content_sha256"] == "1e091f42f98f11dcf2bd9351d7364c8e70df9cc31dc106207eaacec964c2febf")

    dataset = protocol["dataset"]
    require("d2_count", int(dataset["development_diagnostic"]["count"]) == 120)
    require("d2_n_range", int(dataset["development_diagnostic"]["n_min"]) == 8 and int(dataset["development_diagnostic"]["n_max"]) == 32)
    require("d2_depth_range", int(dataset["development_diagnostic"]["depth_min"]) == 9 and int(dataset["development_diagnostic"]["depth_max"]) == 16)
    require("d2_family_allocation", {k: v for k, v in dataset["family_allocations"]["development_diagnostic"].items() if v > 0} == EXPECTED_D2_FAMILIES)
    require("d2_exact_grid_depths", dataset.get("slot_depth_requirements", {}).get("development_diagnostic", {}).get("grid") == list(range(9, 17)))
    require("constructive_enabled", dataset.get("constructive_matching", {}).get("enabled") is True)
    require("rejection_limit", int(dataset["audit"]["rejection_limit_per_instance"]) == 100)
    require("ood_not_generated", protocol["isolation"].get("ood_generated") is False and protocol["isolation"].get("ood_opened") is False)

    matching = constructive.match_dataset_slots(protocol)
    constructive.require_complete_matching(matching)
    matching_sha = _canonical_sha(matching.evidence())
    require("matching_sha256", matching_sha == EXPECTED["matching_sha256"], matching_sha)
    assigned = sorted({witness.class_id for witness in matching.assignments.values()})
    reservations = {
        "class_count": len(assigned),
        "classes": assigned,
        "before_stochastic_sampling": True,
    }
    reservation_sha = _canonical_sha(reservations)
    require("reservation_sha256", reservation_sha == EXPECTED["reservation_sha256"], reservation_sha)
    require("reservation_count", len(assigned) == 270)
    require("slot_spec", constructive.slot_spec_sha256(protocol) == EXPECTED["slot_spec_sha256"])
    require("matching_complete", matching.matched == matching.required == 270)

    d2_slots = [slot for slot in matching.slots if slot.split == "development_diagnostic"]
    d2_deterministic = [slot for slot in d2_slots if slot.deterministic]
    d2_stochastic = [slot for slot in d2_slots if not slot.deterministic]
    require("d2_slot_count", len(d2_slots) == 120)
    require("d2_deterministic_slots", len(d2_deterministic) == 96)
    require("d2_stochastic_slots", len(d2_stochastic) == 24)
    d2_family_slots = dict(sorted(Counter(slot.family for slot in d2_slots).items()))
    require("d2_slot_families", d2_family_slots == EXPECTED_D2_FAMILIES, str(d2_family_slots))
    deterministic_families = dict(sorted(Counter(slot.family for slot in d2_deterministic).items()))
    require("d2_deterministic_families", deterministic_families == {k: v for k, v in EXPECTED_D2_FAMILIES.items() if k != "tree"})
    d2_assigned_classes = sorted({matching.assignments[slot.slot_id].class_id for slot in d2_deterministic})
    require("d2_reservation_count", len(d2_assigned_classes) == 96)
    require("d2_reservations_unique", len(set(d2_assigned_classes)) == 96)
    plus_one = [slot.slot_id for slot in d2_slots]
    require("d2_slot_ids", all(item.startswith("phase1a-development_diagnostic-") for item in plus_one))
    require("d2_no_prior_slot_ids", not set(plus_one).intersection({slot.slot_id for slot in matching.slots if slot.split != "development_diagnostic"}))
    require("d2_grid_exact_depth_assignments", sorted(
        matching.assignments[slot.slot_id].actual_depth for slot in d2_deterministic if slot.family == "grid"
    ) == list(range(9, 17)))

    ood_seed = int(protocol["isolation"]["ood_master_seed"])
    require("ood_master_seed_value", ood_seed == 20261133)
    protocol_text = PROTOCOL.read_text(encoding="utf-8")
    require("ood_seed_only_in_isolation", protocol_text.count(str(ood_seed)) == 1)
    require("ood_not_in_prior_manifests", all(
        "ood" not in str(_load(directory / "manifest.json").get("milestone", "")).lower()
        for directory in (D0, D1, VIEW)
    ))
    require("ood_not_in_d2_auth", "20261133" not in AUTH.read_text(encoding="utf-8"))

    status = "PASS" if not failures else "FAIL"
    payload = {
        "status": status,
        "approved_source_commit": head,
        "source_commit_matches": head == APPROVED_COMMIT,
        "protocol_sha256": protocol_sha,
        "authorization": {"path": "authorization/phase1a_dataset_generation_v0.4.1_d2.json", "sha256": auth_sha},
        "deviation_disposition_sha256": disposition_sha,
        "prior": prior,
        "d2": {
            "split": "development_diagnostic",
            "graphs": 120,
            "deterministic_slots": len(d2_deterministic),
            "stochastic_slots": len(d2_stochastic),
            "family_allocation": d2_family_slots,
            "deterministic_reservations": len(d2_assigned_classes),
            "canonical_output_dir": "data/phase1a/v0.4.1-d2",
            "output_absent_at_preflight": not D2.exists(),
        },
        "matching": {
            "sha256": matching_sha,
            "reservation_sha256": reservation_sha,
            "slot_spec_sha256": constructive.slot_spec_sha256(protocol),
            "matched": matching.matched,
            "required": matching.required,
            "reserved_classes": len(assigned),
            "hash_scope": "complete matching evidence; sorted reservation object; canonical compact JSON",
        },
        "heldout": {"manifest_sha256": heldout_sha, "artifacts_verified": len(heldout["artifacts"])},
        "phase0_content_sha256": phase0["dataset"]["content_sha256"],
        "ood_accesses": 0,
        "checks": checks,
        "failures": failures,
        "environment": {
            "python": sys.version.replace("\n", " "),
            "numpy": np.__version__,
            "networkx": nx.__version__,
            "platform": platform.platform(),
            "cuda_visible_devices": "not used; dataset generation imports no torch",
        },
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "preflight.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())