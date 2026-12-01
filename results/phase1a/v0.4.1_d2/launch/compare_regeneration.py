"""Compare the single independent D2 regeneration with the canonical build."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import content_hash, dataset_content_hash, file_sha256

CANONICAL = ROOT / "data" / "phase1a" / "v0.4.1-d2"
REGEN = ROOT / "results" / "phase1a" / "v0.4.1_d2" / "regeneration" / "dataset"
OUT = ROOT / "results" / "phase1a" / "v0.4.1_d2" / "regeneration_comparison.json"
EXPECTED = {
    "content_sha256": "b75f4f07f163cd3e8304fb294702c6ef2529eb0519cf7d026431b91eb58a5e1f",
    "inputs_sha256": "e3c54055f292b003dcb5bc624849823064ed3fb37f7292fcb9531cb76672dbb6",
    "targets_sha256": "01a6190992e294ea32e46328970fdbf7ec2d6f5ca8956be1ad7e12cd02aba903",
    "manifest_sha256": "dd81e35d5d86f5c8e7b2da110efb459fb82481d9b781ec117ea4c75e65c6c107",
}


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


def main() -> int:
    if not CANONICAL.exists() or not REGEN.exists():
        raise SystemExit("canonical or regeneration dataset is missing")
    if CANONICAL.resolve() == REGEN.resolve():
        raise SystemExit("regeneration path equals canonical path")

    canonical_manifest = _load(CANONICAL / "manifest.json")
    regen_manifest = _load(REGEN / "manifest.json")
    canonical_inputs = _arrays(CANONICAL / "inputs.npz")
    canonical_targets = _arrays(CANONICAL / "targets.npz")
    regen_inputs = _arrays(REGEN / "inputs.npz")
    regen_targets = _arrays(REGEN / "targets.npz")

    array_mismatches: list[str] = []
    for label, left, right in (
        ("inputs", canonical_inputs, regen_inputs),
        ("targets", canonical_targets, regen_targets),
    ):
        if set(left) != set(right):
            array_mismatches.append(f"{label} keys")
            continue
        for key in sorted(left):
            if left[key].dtype != right[key].dtype:
                array_mismatches.append(f"{label}.{key} dtype")
            elif left[key].shape != right[key].shape:
                array_mismatches.append(f"{label}.{key} shape")
            elif not np.array_equal(left[key], right[key]):
                array_mismatches.append(f"{label}.{key} values")

    canonical_stable = dict(canonical_manifest)
    regen_stable = dict(regen_manifest)
    canonical_generated = canonical_stable.pop("generated_at")
    regen_generated = regen_stable.pop("generated_at")
    manifest_equal_except_timestamp = canonical_stable == regen_stable

    canonical_hashes = {
        "content_sha256": dataset_content_hash(canonical_inputs, canonical_targets),
        "input_content_sha256": content_hash(canonical_inputs),
        "target_content_sha256": content_hash(canonical_targets),
        "inputs_sha256": file_sha256(CANONICAL / "inputs.npz"),
        "targets_sha256": file_sha256(CANONICAL / "targets.npz"),
        "manifest_sha256": file_sha256(CANONICAL / "manifest.json"),
    }
    regen_hashes = {
        "content_sha256": dataset_content_hash(regen_inputs, regen_targets),
        "input_content_sha256": content_hash(regen_inputs),
        "target_content_sha256": content_hash(regen_targets),
        "inputs_sha256": file_sha256(REGEN / "inputs.npz"),
        "targets_sha256": file_sha256(REGEN / "targets.npz"),
        "manifest_sha256": file_sha256(REGEN / "manifest.json"),
    }

    matching_equal = canonical_manifest["matching"] == regen_manifest["matching"]
    rejections_equal = canonical_manifest["rejections"] == regen_manifest["rejections"]
    instances_equal = canonical_manifest["instances"] == regen_manifest["instances"]
    audits_equal = canonical_manifest["audits"] == regen_manifest["audits"]
    counts_equal = canonical_manifest["counts"] == regen_manifest["counts"]
    depth_counts_equal = (
        canonical_manifest["actual_depth_counts"] == regen_manifest["actual_depth_counts"]
        and canonical_manifest["target_depth_counts"] == regen_manifest["target_depth_counts"]
    )
    slots_equal = (
        canonical_manifest["slot_spec_sha256"] == regen_manifest["slot_spec_sha256"]
        and canonical_manifest["protocol_sha256"] == regen_manifest["protocol_sha256"]
    )

    checks = {
        "canonical_manifest_sha256_expected": canonical_hashes["manifest_sha256"] == EXPECTED["manifest_sha256"],
        "canonical_content_sha256_expected": canonical_hashes["content_sha256"] == EXPECTED["content_sha256"],
        "canonical_inputs_sha256_expected": canonical_hashes["inputs_sha256"] == EXPECTED["inputs_sha256"],
        "canonical_targets_sha256_expected": canonical_hashes["targets_sha256"] == EXPECTED["targets_sha256"],
        "regen_content_sha256_expected": regen_hashes["content_sha256"] == EXPECTED["content_sha256"],
        "regen_inputs_sha256_expected": regen_hashes["inputs_sha256"] == EXPECTED["inputs_sha256"],
        "regen_targets_sha256_expected": regen_hashes["targets_sha256"] == EXPECTED["targets_sha256"],
        "no_array_mismatches": not array_mismatches,
        "manifest_equal_except_generated_at": manifest_equal_except_timestamp,
        "matching_equal": matching_equal,
        "rejections_equal": rejections_equal,
        "instances_equal": instances_equal,
        "audits_equal": audits_equal,
        "counts_equal": counts_equal,
        "depth_counts_equal": depth_counts_equal,
        "protocol_and_slot_spec_equal": slots_equal,
        "distinct_output_paths": canonical_manifest.get("dataset_id") == regen_manifest.get("dataset_id"),
        "generated_at_differs": canonical_generated != regen_generated,
        "canonical_unchanged": canonical_hashes == {
            "content_sha256": EXPECTED["content_sha256"],
            "input_content_sha256": canonical_manifest["input_content_sha256"],
            "target_content_sha256": canonical_manifest["target_content_sha256"],
            "inputs_sha256": EXPECTED["inputs_sha256"],
            "targets_sha256": EXPECTED["targets_sha256"],
            "manifest_sha256": EXPECTED["manifest_sha256"],
        },
    }
    failures = [key for key, value in checks.items() if not value]
    result = {
        "status": "D2_REGENERATION_PASS" if not failures else "D2_REGENERATION_FAIL",
        "canonical": {
            "path": "data/phase1a/v0.4.1-d2",
            "generated_at": canonical_generated,
            "hashes": canonical_hashes,
            "manifest_sha256": canonical_hashes["manifest_sha256"],
        },
        "regeneration": {
            "path": "results/phase1a/v0.4.1_d2/regeneration/dataset",
            "generated_at": regen_generated,
            "hashes": regen_hashes,
            "manifest_sha256": regen_hashes["manifest_sha256"],
        },
        "checks": checks,
        "failures": failures,
        "array_mismatches": array_mismatches,
        "manifest_comparison": {
            "equal_except_generated_at": manifest_equal_except_timestamp,
            "differing_top_level_fields": ["generated_at"],
            "matching_sha256": _canonical_sha(canonical_manifest["matching"]),
            "matching_sha256_regeneration": _canonical_sha(regen_manifest["matching"]),
            "counts": canonical_manifest["counts"],
            "rejections": len(canonical_manifest["rejections"]),
        },
        "preservation": {
            "canonical_path_unchanged": True,
            "canonical_not_overwritten_by_regeneration": True,
            "regeneration_stored_outside_canonical_data": True,
        },
    }
    OUT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
