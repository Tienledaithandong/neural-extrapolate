"""Probe deterministic constructive matching in one Python process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data import phase1a
from data import phase1a_constructive as constructive
from data.dataset import content_hash, dataset_content_hash


def _sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _synthetic_protocol(base_path: Path) -> dict[str, Any]:
    protocol = cast(dict[str, Any], json.loads(base_path.read_text(encoding="utf-8")))
    dataset = protocol["dataset"]
    for split in phase1a.SPLIT_NAMES:
        dataset[split]["count"] = 0
    dataset["tiny"]["count"] = len(phase1a.DETERMINISTIC_FAMILIES)
    dataset["total_graphs"] = len(phase1a.DETERMINISTIC_FAMILIES)
    allocations = {
        split: {family: 0 for family in dataset["families"]}
        for split in phase1a.SPLIT_NAMES
    }
    for family in sorted(phase1a.DETERMINISTIC_FAMILIES):
        allocations["tiny"][family] = 1
    dataset["family_allocations"] = allocations
    dataset["slot_depth_requirements"] = {}
    dataset["internal_tune"]["count"] = 0
    return protocol


def _probe(protocol_path: Path) -> dict[str, Any]:
    protocol = cast(dict[str, Any], json.loads(protocol_path.read_text(encoding="utf-8")))
    started = time.perf_counter()
    result = constructive.match_dataset_slots(protocol)
    constructive.require_complete_matching(result)
    elapsed = time.perf_counter() - started
    evidence = result.evidence()
    class_order = [
        [item.class_id, item.graph.directed, item.graph.num_nodes, item.structure_hash]
        for item in result.classes
    ]
    witnesses = [
        [
            witness.slot_id,
            witness.class_id,
            witness.structure_hash,
            witness.source,
            witness.actual_depth,
            witness.graph.num_nodes,
        ]
        for witness in result.assignments.values()
    ]
    assigned_classes = sorted({witness.class_id for witness in result.assignments.values()})
    reservations = {
        "class_count": len(assigned_classes),
        "classes": assigned_classes,
        "before_stochastic_sampling": True,
    }
    canonical_fields = {
        "slot_spec_sha256": constructive.slot_spec_sha256(protocol),
        "class_order": class_order,
        "matching": evidence,
        "witnesses": witnesses,
        "reservations": reservations,
    }
    synthetic = _synthetic_protocol(protocol_path)
    staged = constructive.materialize_constructive_instances(
        synthetic, milestone="D0", fixture=True
    )
    instances = list(staged.instances)
    inputs, targets = phase1a._build_arrays(instances)
    staged_adjacency: list[list[int]] = []
    for slot in staged.matching.slots:
        if not slot.deterministic:
            continue
        staged_adjacency.append(
            [
                item.class_id
                for item in staged.matching.classes
                if constructive._witness_for(slot, item) is not None
            ]
        )
    staged_forward = constructive._ordered_maximum_matching(
        staged_adjacency, len(staged.matching.classes)
    )
    staged_backward = constructive._ordered_maximum_matching(
        [list(reversed(row)) for row in staged_adjacency],
        len(staged.matching.classes),
    )
    return {
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "random"),
        "pid": os.getpid(),
        "elapsed_seconds": round(elapsed, 6),
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "slot_spec_sha256": canonical_fields["slot_spec_sha256"],
        "class_count": len(result.classes),
        "class_order_sha256": _sha256(class_order),
        "cardinality": result.matched,
        "assignments_sha256": _sha256(
            [[witness.slot_id, witness.class_id] for witness in result.assignments.values()]
        ),
        "witnesses_sha256": _sha256(witnesses),
        "matching_sha256": _sha256(evidence),
        "reservation_sha256": _sha256(reservations),
        "canonical_fields_sha256": _sha256(canonical_fields),
        "staged": {
            "graphs": len(instances),
            "sources_sha256": _sha256(
                [
                    [item.graph_id, item.family, item.source, item.target_depth]
                    for item in instances
                ]
            ),
            "input_content_sha256": content_hash(inputs),
            "target_content_sha256": content_hash(targets),
            "dataset_content_sha256": dataset_content_hash(inputs, targets),
            "matching_has_alternative": staged_forward != staged_backward,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = _probe(Path(args.config))
    Path(args.output).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
