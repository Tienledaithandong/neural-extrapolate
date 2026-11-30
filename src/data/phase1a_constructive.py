"""Constructive, target-specific Phase 1A dataset allocation.

The v0.4.0 builder uses this module after a v0.3.0 build demonstrated that
aggregate capacity matching was not materialized. Deterministic families are
consumed as a bipartite matching witness; stochastic families retain bounded
rejection sampling against the complete deterministic reservation. The v0.4.1
correction selects that witness with ordered Kuhn matching over integer slot
and class indices, not NetworkX assignment selection.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from algorithms.bfs import run_bfs
from algorithms.graph import SparseGraph
from data import phase1a as base


def load_prior_structures(inputs_path: str | Path) -> tuple[SparseGraph, ...]:
    """Reconstruct accepted graph structures from a frozen inputs.npz file."""
    path = Path(inputs_path)
    with np.load(path) as arrays:
        required = {
            "graph_id",
            "family",
            "num_nodes",
            "node_ptr",
            "arc_ptr",
            "edge_index",
            "edge_weight",
        }
        missing = required.difference(arrays.files)
        if missing:
            raise base.DatasetGenerationError(
                f"prior input is missing arrays: {', '.join(sorted(missing))}"
            )
        graph_ids = arrays["graph_id"]
        families = arrays["family"]
        node_ptr = arrays["node_ptr"]
        arc_ptr = arrays["arc_ptr"]
        edge_index = arrays["edge_index"]
        edge_weight = arrays["edge_weight"]
        num_nodes = arrays["num_nodes"]
        expected_ptr = (len(graph_ids) + 1,)
        if node_ptr.shape != expected_ptr or arc_ptr.shape != expected_ptr:
            raise base.DatasetGenerationError("prior input has invalid pointer arrays")
        graphs = []
        for index in range(len(graph_ids)):
            arc_start = int(arc_ptr[index])
            arc_stop = int(arc_ptr[index + 1])
            graphs.append(
                SparseGraph(
                    int(num_nodes[index]),
                    edge_index[:, arc_start:arc_stop],
                    edge_weight[arc_start:arc_stop],
                    directed=str(families[index]) == "directed_dag",
                )
            )
    return tuple(graphs)


MILESTONES: dict[str, tuple[str, ...]] = {
    "D0": ("tiny",),
    "D1": ("train", "validation_iid"),
    "D2": ("development_diagnostic",),
    "D3": base.SPLIT_NAMES,
}
MILESTONE_REQUIRES: dict[str, tuple[str, ...]] = {
    "D0": (),
    "D1": ("D0",),
    "D2": ("D1",),
    "D3": ("D0", "D1", "D2"),
}
MAX_FAILURE_TRACE = 100


@dataclass(frozen=True)
class SourceOption:
    source: int
    depth: int
    all_reachable: bool
    outgoing: bool


@dataclass(frozen=True)
class DatasetSlot:
    slot_id: str
    split: str
    family: str
    ordinal: int
    n_min: int
    n_max: int
    depth_min: int
    depth_max: int
    exact_depths: tuple[int, ...] | None
    preferred_depth: int
    directed: bool
    require_outgoing: bool
    require_unreachable: bool
    source_isolated_zero: bool
    deterministic: bool

    def allows_depth(self, depth: int) -> bool:
        if self.exact_depths is not None:
            return depth in self.exact_depths
        return self.depth_min <= depth <= self.depth_max

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "split": self.split,
            "family": self.family,
            "ordinal": self.ordinal,
            "n_min": self.n_min,
            "n_max": self.n_max,
            "depth_min": self.depth_min,
            "depth_max": self.depth_max,
            "exact_depths": list(self.exact_depths) if self.exact_depths else None,
            "preferred_depth": self.preferred_depth,
            "directed": self.directed,
            "require_outgoing": self.require_outgoing,
            "require_unreachable": self.require_unreachable,
            "source_isolated_zero": self.source_isolated_zero,
            "deterministic": self.deterministic,
        }


@dataclass
class StructuralClass:
    class_id: int
    graph: SparseGraph
    families: tuple[str, ...]
    structure_hash: str
    options: tuple[SourceOption, ...]


@dataclass(frozen=True)
class SlotWitness:
    slot_id: str
    class_id: int
    structure_hash: str
    graph: SparseGraph
    source: int
    actual_depth: int


@dataclass(frozen=True)
class MatchingResult:
    slots: tuple[DatasetSlot, ...]
    classes: tuple[StructuralClass, ...]
    assignments: dict[str, SlotWitness]
    unmatched: tuple[str, ...]
    candidate_counts: dict[str, int]
    required: int
    matched: int

    @property
    def complete(self) -> bool:
        return self.matched == self.required and not self.unmatched

    def evidence(self) -> dict[str, Any]:
        assignments = []
        for slot in self.slots:
            if not slot.deterministic:
                continue
            witness = self.assignments.get(slot.slot_id)
            if witness is None:
                continue
            assignments.append({
                "slot_id": slot.slot_id,
                "class_id": witness.class_id,
                "structure_sha256": witness.structure_hash,
                "source": witness.source,
                "actual_depth": witness.actual_depth,
                "num_nodes": witness.graph.num_nodes,
                "family": slot.family,
                "split": slot.split,
            })
        return {
            "required_slots": self.required,
            "matched_slots": self.matched,
            "unmatched_slots": list(self.unmatched),
            "candidate_count_min": min(self.candidate_counts.values(), default=0),
            "candidate_count_max": max(self.candidate_counts.values(), default=0),
            "assignments": assignments,
        }


def constructive_enabled(protocol: dict[str, Any]) -> bool:
    config = protocol.get("dataset", {}).get("constructive_matching", {})
    return bool(config.get("enabled", False))


def milestone_splits(milestone: str) -> tuple[str, ...]:
    if milestone not in MILESTONES:
        raise base.DatasetGenerationError(f"unknown dataset milestone {milestone}")
    return MILESTONES[milestone]


def milestone_count(protocol: dict[str, Any], milestone: str) -> int:
    counts = base._split_counts(protocol, fixture=False)
    return sum(counts[split] for split in milestone_splits(milestone))


def _exact_requirements(protocol: dict[str, Any]) -> dict[str, dict[str, list[int]]]:
    raw = protocol.get("dataset", {}).get("slot_depth_requirements", {})
    if not isinstance(raw, dict):
        raise base.DatasetGenerationError("slot_depth_requirements must be a mapping")
    requirements: dict[str, dict[str, list[int]]] = {}
    for split, families in raw.items():
        if split not in base.SPLIT_NAMES or not isinstance(families, dict):
            raise base.DatasetGenerationError("invalid slot_depth_requirements split")
        requirements[split] = {}
        for family, values in families.items():
            if not isinstance(values, list) or not values:
                raise base.DatasetGenerationError("exact slot depths must be a non-empty list")
            requirements[split][family] = [int(value) for value in values]
    return requirements


def build_slot_spec(protocol: dict[str, Any], *, fixture: bool = False) -> tuple[DatasetSlot, ...]:
    """Build the deterministic slot specification without constructing graphs."""
    counts = base._split_counts(protocol, fixture)
    allocations = {
        split: base._family_allocation(protocol, split, counts[split])
        for split in base.SPLIT_NAMES
    }
    exact = _exact_requirements(protocol)
    slots: list[DatasetSlot] = []
    for split in base.SPLIT_NAMES:
        spec = protocol["dataset"][split]
        ordinal = 0
        for family in base._families(protocol, split):
            quota = int(allocations[split].get(family, 0))
            if quota <= 0:
                continue
            exact_values = exact.get(split, {}).get(family)
            if exact_values is not None and len(exact_values) != quota:
                raise base.DatasetGenerationError(
                    f"slot_depth_requirements[{split}][{family}] has {len(exact_values)} "
                    f"depths for {quota} slots"
                )
            for family_index in range(quota):
                slot_id = f"phase1a-{split}-{ordinal:04d}-{family}"
                preferred = base._target_depth(spec, ordinal, tiny=split == "tiny")
                isolated_zero = split == "tiny" and family == "isolated" and family_index == 0
                exact_depths: tuple[int, ...] | None = None
                if isolated_zero:
                    exact_depths = (0,)
                    preferred = 0
                elif exact_values is not None:
                    exact_depths = (int(exact_values[family_index]),)
                    preferred = exact_depths[0]
                depth_min = int(spec["depth_min"])
                depth_max = int(spec["depth_max"])
                if split == "tiny" and family == "isolated" and not isolated_zero:
                    depth_min = max(1, depth_min)
                if (
                    exact_depths is not None
                    and not isolated_zero
                    and any(
                        depth < depth_min or depth > depth_max for depth in exact_depths
                    )
                ):
                    raise base.DatasetGenerationError(
                        f"exact depth for {slot_id} lies outside the registered depth range"
                    )
                slots.append(
                    DatasetSlot(
                        slot_id=slot_id,
                        split=split,
                        family=family,
                        ordinal=ordinal,
                        n_min=int(spec["n_min"]),
                        n_max=int(spec["n_max"]),
                        depth_min=depth_min,
                        depth_max=depth_max,
                        exact_depths=exact_depths,
                        preferred_depth=preferred,
                        directed=family == "directed_dag",
                        require_outgoing=bool(spec.get("source_outgoing_required", False)),
                        require_unreachable=family in {"disconnected", "isolated"},
                        source_isolated_zero=isolated_zero,
                        deterministic=family in base.DETERMINISTIC_FAMILIES,
                    )
                )
                ordinal += 1
    if len(slots) != sum(counts.values()):
        raise base.DatasetGenerationError("slot specification does not cover the dataset count")
    return tuple(slots)


def slot_spec_sha256(protocol: dict[str, Any], *, fixture: bool = False) -> str:
    payload = [slot.as_dict() for slot in build_slot_spec(protocol, fixture=fixture)]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

def _source_options(graph: SparseGraph) -> tuple[SourceOption, ...]:
    options: list[SourceOption] = []
    for source in range(graph.num_nodes):
        outgoing = bool(
            graph.out_csr.indptr[source + 1] - graph.out_csr.indptr[source]
        )
        result = run_bfs(graph, source)
        options.append(
            SourceOption(
                source=source,
                depth=int(result.convergence.depth),
                all_reachable=bool(result.reachable.all()),
                outgoing=outgoing,
            )
        )
    return tuple(options)


def _candidate_graphs(
    family: str, n: int, max_parameter: int, rng: np.random.Generator
) -> Iterable[SparseGraph]:
    if family == "grid":
        for rows in range(2, int(np.sqrt(n)) + 1):
            if n % rows == 0 and n // rows >= 2:
                yield base._grid_graph(n, rows, n // rows)
        return
    parameters = (
        range(1, min(max_parameter, n - 1) + 1)
        if family in {"disconnected", "tie", "directed_dag"}
        else (0,)
    )
    for parameter in parameters:
        try:
            graph = base._make_graph(family, n, parameter, rng)
        except base.DatasetGenerationError:
            continue
        if graph is not None:
            yield graph


def enumerate_deterministic_candidates(
    protocol: dict[str, Any], *, fixture: bool = False
) -> tuple[StructuralClass, ...]:
    slots = build_slot_spec(protocol, fixture=fixture)
    families = {slot.family for slot in slots if slot.deterministic}
    if not families:
        return ()
    n_values = {
        n
        for slot in slots
        for n in range(slot.n_min, slot.n_max + 1)
        if slot.deterministic
    }
    max_parameter = max(slot.depth_max for slot in slots)
    rng = np.random.default_rng(0)
    classes: list[StructuralClass] = []
    exact_hashes: dict[str, int] = {}
    by_key: dict[tuple[bool, int], list[int]] = defaultdict(list)
    for family in sorted(families):
        for n in sorted(n_values):
            for graph in _candidate_graphs(family, n, max_parameter, rng):
                digest = graph.structure_hash()
                class_id = exact_hashes.get(digest)
                if class_id is None:
                    key = (graph.directed, graph.num_nodes)
                    candidate = graph.to_networkx()
                    for existing_id in by_key.get(key, []):
                        if nx.is_isomorphic(
                            classes[existing_id].graph.to_networkx(), candidate
                        ):
                            class_id = existing_id
                            break
                    if class_id is None:
                        class_id = len(classes)
                        classes.append(
                            StructuralClass(
                                class_id=class_id,
                                graph=graph,
                                families=(family,),
                                structure_hash=digest,
                                options=_source_options(graph),
                            )
                        )
                        by_key[key].append(class_id)
                    exact_hashes[digest] = class_id
                if family not in classes[class_id].families:
                    classes[class_id].families = tuple(
                        sorted((*classes[class_id].families, family))
                    )
    ordered = sorted(
        classes,
        key=lambda item: (item.graph.directed, item.graph.num_nodes, item.structure_hash),
    )
    return tuple(
        StructuralClass(
            class_id=index,
            graph=item.graph,
            families=item.families,
            structure_hash=item.structure_hash,
            options=item.options,
        )
        for index, item in enumerate(ordered)
    )


def _witness_for(slot: DatasetSlot, structural_class: StructuralClass) -> SlotWitness | None:
    if structural_class.graph.directed != slot.directed:
        return None
    if slot.family not in structural_class.families:
        return None
    if not (slot.n_min <= structural_class.graph.num_nodes <= slot.n_max):
        return None
    options = [
        option
        for option in structural_class.options
        if slot.allows_depth(option.depth)
        and (not slot.require_outgoing or option.outgoing)
        and (not slot.require_unreachable or not option.all_reachable)
    ]
    if slot.source_isolated_zero:
        options = [
            option
            for option in options
            if option.depth == 0 and not option.outgoing
        ]
    if not options:
        return None
    option = min(
        options,
        key=lambda item: (abs(item.depth - slot.preferred_depth), item.depth, item.source),
    )
    return SlotWitness(
        slot_id=slot.slot_id,
        class_id=structural_class.class_id,
        structure_hash=structural_class.structure_hash,
        graph=structural_class.graph,
        source=option.source,
        actual_depth=option.depth,
    )


def _ordered_maximum_matching(
    adjacency: list[list[int]], right_size: int
) -> list[int]:
    """Kuhn augmenting paths over explicitly ordered integer indices."""
    pair_left = [-1] * len(adjacency)
    pair_right = [-1] * right_size

    def augment(left: int, seen: list[bool]) -> bool:
        for right in adjacency[left]:
            if seen[right]:
                continue
            seen[right] = True
            other = pair_right[right]
            if other == -1 or augment(other, seen):
                pair_left[left] = right
                pair_right[right] = left
                return True
        return False

    for left in range(len(adjacency)):
        augment(left, [False] * right_size)
    return pair_left


def maximum_bipartite_matching(
    left: Iterable[str], edges: Mapping[str, Sequence[str]]
) -> dict[str, str]:
    """Maximum-cardinality matching with stable integer node indices."""
    left_nodes = sorted(set(left))
    right_nodes = sorted(
        {right for slot_id in left_nodes for right in edges.get(slot_id, ())}
    )
    right_index = {node: index for index, node in enumerate(right_nodes)}
    adjacency = [
        [right_index[right] for right in sorted(set(edges.get(slot_id, ())))]
        for slot_id in left_nodes
    ]
    pair_left = _ordered_maximum_matching(adjacency, len(right_nodes))
    return {
        slot_id: right_nodes[right]
        for slot_id, right in zip(left_nodes, pair_left)
        if right != -1
    }


def match_dataset_slots(
    protocol: dict[str, Any], *, fixture: bool = False
) -> MatchingResult:
    slots = build_slot_spec(protocol, fixture=fixture)
    classes = enumerate_deterministic_candidates(protocol, fixture=fixture)
    deterministic_slots = [slot for slot in slots if slot.deterministic]
    candidates: dict[str, list[tuple[int, SlotWitness]]] = {}
    for slot in deterministic_slots:
        compatible: list[tuple[int, SlotWitness]] = []
        for structural_class in classes:
            witness = _witness_for(slot, structural_class)
            if witness is not None:
                compatible.append((structural_class.class_id, witness))
        compatible.sort(key=lambda item: item[0])
        candidates[slot.slot_id] = compatible
    candidate_counts = {key: len(value) for key, value in candidates.items()}
    adjacency = [
        [class_id for class_id, _ in candidates[slot.slot_id]]
        for slot in deterministic_slots
    ]
    pair_left = _ordered_maximum_matching(adjacency, len(classes))
    assignments: dict[str, SlotWitness] = {}
    for slot, class_id in zip(deterministic_slots, pair_left):
        if class_id == -1:
            continue
        assignments[slot.slot_id] = next(
            witness
            for candidate_id, witness in candidates[slot.slot_id]
            if candidate_id == class_id
        )
    unmatched = tuple(
        slot.slot_id for slot in deterministic_slots if slot.slot_id not in assignments
    )
    return MatchingResult(
        slots=slots,
        classes=classes,
        assignments=assignments,
        unmatched=unmatched,
        candidate_counts=candidate_counts,
        required=len(deterministic_slots),
        matched=len(assignments),
    )


def _infeasibility_detail(result: MatchingResult) -> dict[str, Any]:
    slot_by_id = {slot.slot_id: slot for slot in result.slots}
    unmatched_detail = []
    for slot_id in result.unmatched:
        slot = slot_by_id[slot_id]
        unmatched_detail.append(
            {
                "slot_id": slot_id,
                "split": slot.split,
                "family": slot.family,
                "exact_depths": list(slot.exact_depths) if slot.exact_depths else None,
                "depth_interval": [slot.depth_min, slot.depth_max],
                "candidate_count": result.candidate_counts.get(slot_id, 0),
                "candidate_n_range": [slot.n_min, slot.n_max],
            }
        )
    family_required: Counter[str] = Counter()
    family_matched: Counter[str] = Counter()
    for slot in result.slots:
        if not slot.deterministic:
            continue
        family_required[slot.family] += 1
        if slot.slot_id in result.assignments:
            family_matched[slot.family] += 1
    return {
        "status": "target_specific_matching_infeasible",
        "required_slots": result.required,
        "matched_slots": result.matched,
        "unmatched_slots": list(result.unmatched),
        "unmatched_detail": unmatched_detail,
        "unmatched_candidate_counts": {
            slot_id: result.candidate_counts.get(slot_id, 0) for slot_id in result.unmatched
        },
        "family_required": dict(sorted(family_required.items())),
        "family_matched": dict(sorted(family_matched.items())),
        "candidate_count_min": min(result.candidate_counts.values(), default=0),
        "candidate_count_max": max(result.candidate_counts.values(), default=0),
    }


def require_complete_matching(result: MatchingResult) -> None:
    if not result.complete:
        raise base.DatasetGenerationError(
            json.dumps(_infeasibility_detail(result), sort_keys=True)
        )

def _validate_protocol_shape(
    protocol: dict[str, Any], *, fixture: bool
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    dataset = protocol["dataset"]
    counts = base._split_counts(protocol, fixture)
    max_nodes = int(dataset["max_nodes"])
    allocations: dict[str, dict[str, int]] = {}
    for split in base.SPLIT_NAMES:
        spec = dataset[split]
        low_n, high_n = int(spec["n_min"]), int(spec["n_max"])
        low_d, high_d = int(spec["depth_min"]), int(spec["depth_max"])
        if low_n < 1 or high_n < low_n or high_n > max_nodes:
            raise base.DatasetGenerationError(f"{split} has an invalid node-size range")
        if low_d < 0 or high_d < low_d:
            raise base.DatasetGenerationError(f"{split} has an invalid depth range")
        allocation = base._family_allocation(protocol, split, counts[split])
        if sum(allocation.values()) != counts[split]:
            raise base.DatasetGenerationError(f"{split} family allocation has the wrong total")
        if not fixture:
            minimum = int(spec.get("min_per_family", 0))
            for family in base._families(protocol, split):
                if allocation[family] < minimum:
                    raise base.DatasetGenerationError(
                        f"{split} family {family} has {allocation[family]} < "
                        f"min_per_family {minimum}"
                    )
        allocations[split] = allocation
    if not fixture:
        tiny_spec = dataset["tiny"]
        tiny = allocations["tiny"]
        if sum(1 for value in tiny.values() if value > 0) < int(
            tiny_spec.get("min_families", 0)
        ):
            raise base.DatasetGenerationError("tiny split covers too few families")
        if tiny.get("directed_dag", 0) < int(tiny_spec.get("min_directed", 0)):
            raise base.DatasetGenerationError("tiny split has too few directed graphs")
        if tiny.get("tie", 0) < int(tiny_spec.get("min_tie", 0)):
            raise base.DatasetGenerationError("tiny split has too few tie graphs")
        unreachable = tiny.get("disconnected", 0) + tiny.get("isolated", 0)
        if unreachable < int(tiny_spec.get("min_unreachable", 0)):
            raise base.DatasetGenerationError(
                "tiny split has too few graphs with unreachable nodes"
            )
        diagnostic = allocations["development_diagnostic"]
        if sum(1 for value in diagnostic.values() if value > 0) < int(
            dataset["development_diagnostic"].get("min_families", 0)
        ):
            raise base.DatasetGenerationError("development diagnostic covers too few families")
    rejection_limit = int(dataset["audit"].get("rejection_limit_per_instance", -1))
    if rejection_limit != base.REJECTION_LIMIT:
        raise base.DatasetGenerationError(
            f"rejection limit {rejection_limit} does not match the bounded builder limit "
            f"{base.REJECTION_LIMIT}"
        )
    for split in base.SPLIT_NAMES:
        spec = dataset[split]
        if int(spec["depth_min"]) > max_nodes - 1:
            raise base.DatasetGenerationError(
                f"{split} depth_min cannot fit any generated graph"
            )
    return counts, allocations


def constructive_preflight(
    protocol: dict[str, Any], *, fixture: bool = False
) -> dict[str, Any]:
    counts, allocations = _validate_protocol_shape(protocol, fixture=fixture)
    result = match_dataset_slots(protocol, fixture=fixture)
    require_complete_matching(result)
    assigned_ids = {witness.class_id for witness in result.assignments.values()}
    if len(assigned_ids) != result.matched:
        raise base.DatasetGenerationError("matching assigned one structure class twice")
    deterministic_required = {
        family: sum(allocations[split].get(family, 0) for split in base.SPLIT_NAMES)
        for family in sorted(base.DETERMINISTIC_FAMILIES)
    }
    deterministic_capacity: dict[str, dict[str, int]] = {}
    for family in sorted(base.DETERMINISTIC_FAMILIES):
        required = deterministic_required[family]
        if required == 0:
            continue
        available = sum(1 for item in result.classes if family in item.families)
        deterministic_capacity[family] = {
            "available_global_classes": available,
            "required_structures": required,
        }
    exact_witnesses = []
    for slot in result.slots:
        if slot.exact_depths is None:
            continue
        witness = result.assignments.get(slot.slot_id)
        if witness is None:
            continue
        exact_witnesses.append(
            {
                "slot_id": slot.slot_id,
                "required_depth": witness.actual_depth,
                "source": witness.source,
                "structure_sha256": witness.structure_hash,
                "num_nodes": witness.graph.num_nodes,
            }
        )
    shared = {
        item.structure_hash: sorted(item.families)
        for item in result.classes
        if len(item.families) > 1
    }
    stochastic_families = sorted(
        family
        for family in base.STOCHASTIC_FAMILIES
        if any(allocations[split].get(family, 0) > 0 for split in base.SPLIT_NAMES)
    )
    return {
        "status": "target_specific_matching_passed",
        "protocol_version": str(protocol.get("version", "")),
        "counts": counts,
        "family_allocations": allocations,
        "slot_spec_sha256": slot_spec_sha256(protocol, fixture=fixture),
        "slot_counts": {
            "total": len(result.slots),
            "deterministic": result.required,
            "stochastic": len(result.slots) - result.required,
        },
        "deterministic_capacity": deterministic_capacity,
        "shared_deterministic_structures": shared,
        "exact_slot_witnesses": exact_witnesses,
        "matching": result.evidence(),
        "reservations": {
            "class_count": len(assigned_ids),
            "classes": sorted(assigned_ids),
            "before_stochastic_sampling": True,
        },
        "stochastic_families": stochastic_families,
        "limitations": [
            (
                "The matching proves only that the 270 deterministic slots have "
                "target-specific witnesses. Stochastic families still require bounded "
                "sampling and are not proven feasible by this preflight."
            ),
            (
                "All matched deterministic classes are reserved before stochastic "
                "sampling; a stochastic graph colliding with any reserved class is rejected."
            ),
            (
                "Target depths for non-exact slots are the witness depths inside the "
                "registered split interval; they are not a redrawn rejection-dependent schedule."
            ),
            (
                "A passing preflight is not dataset acceptance, Phase 1A GO, or execution "
                "authorization."
            ),
        ],
    }

@dataclass(frozen=True)
class ConstructiveInstances:
    instances: tuple[base.Phase1AInstance, ...]
    rejections: tuple[dict[str, Any], ...]
    matching: MatchingResult
    milestone: str
    selected_splits: tuple[str, ...]
    slot_spec_sha256: str


def _reserved_collision(
    graph: SparseGraph,
    reserved_hashes: set[str],
    reserved_by_key: dict[tuple[bool, int], list[nx.Graph]],
) -> str | None:
    digest = graph.structure_hash()
    if digest in reserved_hashes:
        return "reserved_exact_structure"
    candidate = graph.to_networkx()
    for existing in reserved_by_key.get((graph.directed, graph.num_nodes), []):
        if nx.is_isomorphic(existing, candidate):
            return "reserved_isomorphic_structure"
    return None


def _stochastic_instance(
    slot: DatasetSlot,
    protocol: dict[str, Any],
    master: int,
    known_hashes: set[str],
    known_by_key: dict[tuple[bool, int], list[nx.Graph]],
    reserved_hashes: set[str],
    reserved_by_key: dict[tuple[bool, int], list[nx.Graph]],
) -> tuple[base.Phase1AInstance | None, dict[str, Any] | None, dict[str, Any] | None]:
    spec = protocol["dataset"][slot.split]
    domain = "tiny" if slot.split == "tiny" else slot.split
    seed = base.derive_seed(master, f"{domain}:sample", slot.ordinal)
    rng = np.random.default_rng(seed)
    traces: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    for attempt in range(1, base.REJECTION_LIMIT + 1):
        trace: dict[str, Any] = {
            "attempt": attempt,
            "split": slot.split,
            "slot_id": slot.slot_id,
            "family": slot.family,
            "target_depth_hint": slot.preferred_depth,
            "seed": seed,
            "candidate_n": None,
            "params": {},
            "source_eligible": False,
            "source": None,
            "actual_depth": None,
            "collision_category": None,
            "reserved_collision": None,
        }
        try:
            n = base._pick_n(spec, slot.preferred_depth, slot.family, rng)
            trace["candidate_n"] = n
            graph = base._make_graph(
                slot.family,
                n,
                slot.preferred_depth,
                rng,
                params=trace["params"],
            )
        except base.DatasetGenerationError as exc:
            trace["collision_category"] = f"generator_error:{exc}"
            reason_counts[trace["collision_category"]] += 1
            traces.append(trace)
            continue
        if graph is None:
            trace["collision_category"] = "generator_rejected"
            reason_counts["generator_rejected"] += 1
            traces.append(trace)
            continue
        selected = base._select_source(
            graph,
            slot.preferred_depth,
            slot.depth_min,
            slot.depth_max,
            rng,
            require_outgoing=slot.require_outgoing,
            require_unreachable=slot.require_unreachable,
            source_isolated_zero=False,
        )
        if selected is None:
            trace["collision_category"] = "source_depth_unavailable"
            reason_counts["source_depth_unavailable"] += 1
            traces.append(trace)
            continue
        source, actual = selected
        trace["source_eligible"] = True
        trace["source"] = source
        trace["actual_depth"] = actual
        duplicate, reason = base._is_duplicate(graph, known_hashes, known_by_key)
        if duplicate:
            trace["collision_category"] = reason
            trace["reserved_collision"] = _reserved_collision(
                graph, reserved_hashes, reserved_by_key
            )
            reason_counts[reason] += 1
            traces.append(trace)
            continue
        base._register(graph, known_hashes, known_by_key)
        instance = base.Phase1AInstance(
            graph_id=slot.slot_id,
            split=slot.split,
            family=slot.family,
            graph=graph,
            source=source,
            seed=seed,
            target_depth=actual,
            actual_depth=actual,
        )
        summary = None
        if traces:
            summary = {
                "graph_id": slot.slot_id,
                "split": slot.split,
                "family": slot.family,
                "attempts": len(traces),
                "reason_counts": dict(sorted(reason_counts.items())),
                "reserved_collisions": sum(
                    1 for item in traces if item["reserved_collision"]
                ),
            }
        return instance, summary, None
    detail = {
        "status": "rejection_budget_exhausted",
        "split": slot.split,
        "slot_id": slot.slot_id,
        "family": slot.family,
        "target_depth_hint": slot.preferred_depth,
        "depth_range": [slot.depth_min, slot.depth_max],
        "n_range": [slot.n_min, slot.n_max],
        "attempts": base.REJECTION_LIMIT,
        "reason_counts": dict(sorted(reason_counts.items())),
        "reserved_collisions": sum(1 for item in traces if item["reserved_collision"]),
        "final_counts": {
            "known_structures": len(known_hashes),
            "reserved_structures": len(reserved_hashes),
        },
        "attempt_trace": traces[-MAX_FAILURE_TRACE:],
    }
    return None, None, detail


def _validate_constructive_instances(
    protocol: dict[str, Any],
    instances: list[base.Phase1AInstance],
    selected_splits: tuple[str, ...],
    *,
    fixture: bool,
) -> None:
    dataset = protocol["dataset"]
    counts = base._split_counts(protocol, fixture)
    allocations = {
        split: base._family_allocation(protocol, split, counts[split])
        for split in selected_splits
    }
    for split in selected_splits:
        subset = [item for item in instances if item.split == split]
        spec = dataset[split]
        if len(subset) != counts[split]:
            raise base.DatasetGenerationError(
                f"{split} generated {len(subset)} graphs, expected {counts[split]}"
            )
        family_counts = Counter(item.family for item in subset)
        if dict(family_counts) != {
            family: value
            for family, value in allocations[split].items()
            if value > 0
        }:
            raise base.DatasetGenerationError(f"{split} family allocation mismatch")
        if not fixture:
            for item in subset:
                if not (int(spec["n_min"]) <= item.graph.num_nodes <= int(spec["n_max"])):
                    raise base.DatasetGenerationError(
                        f"node size constraint violation for {item.graph_id}: "
                        f"{item.graph.num_nodes} not in [{spec['n_min']}, {spec['n_max']}]"
                    )
                depth_ok = (
                    int(spec["depth_min"])
                    <= item.actual_depth
                    <= int(spec["depth_max"])
                )
                if split == "tiny" and item.actual_depth == 0:
                    depth_ok = True
                if not depth_ok:
                    raise base.DatasetGenerationError(
                        f"depth constraint violation for {item.graph_id}: "
                        f"{item.actual_depth} not in [{spec['depth_min']}, {spec['depth_max']}]"
                    )
                if item.target_depth != item.actual_depth:
                    raise base.DatasetGenerationError(
                        "target depth must equal the materialized exact witness depth"
                    )
        if (
            not fixture
            and "min_families" in spec
            and len(family_counts) < int(spec["min_families"])
        ):
            raise base.DatasetGenerationError(f"{split} covers too few families")
    tiny = [item for item in instances if item.split == "tiny"]
    if tiny:
        zero_count = int(dataset["tiny"].get("depth_zero_exception", 0))
        if sum(1 for item in tiny if item.actual_depth == 0) != zero_count:
            raise base.DatasetGenerationError("tiny depth-zero exception count mismatch")
        if zero_count > 0 and not any(
            item.actual_depth == 0
            and item.graph.degree_sequence()[item.source] == 0
            for item in tiny
        ):
            raise base.DatasetGenerationError("tiny depth-zero source is not isolated")
        if not fixture and len(tiny) >= 12:
            spec = dataset["tiny"]
            if sum(1 for item in tiny if item.graph.directed) < int(
                spec.get("min_directed", 2)
            ):
                raise base.DatasetGenerationError("tiny split has too few directed graphs")
            if sum(1 for item in tiny if item.family == "tie") < int(
                spec.get("min_tie", 2)
            ):
                raise base.DatasetGenerationError("tiny split has too few tie graphs")
            unreachable = sum(
                1
                for item in tiny
                if not run_bfs(item.graph, item.source).reachable.all()
            )
            if unreachable < int(spec.get("min_unreachable", 2)):
                raise base.DatasetGenerationError(
                    "tiny split has too few graphs with unreachable nodes"
                )
    train = [item for item in instances if item.split == "train"]
    tune_count = int(dataset.get("internal_tune", {}).get("count", 0))
    if (
        "train" in selected_splits
        and sum(1 for item in train if item.role == base.TUNE_ROLE) != tune_count
    ):
        raise base.DatasetGenerationError("internal tune count mismatch")
    if not fixture:
        for split in ("train", "validation_iid"):
            if split not in selected_splits:
                continue
            subset = [item for item in instances if item.split == split]
            minimum = float(dataset[split].get("unreachable_graph_fraction_min", 0.0))
            actual = sum(
                1
                for item in subset
                if not run_bfs(item.graph, item.source).reachable.all()
            ) / len(subset)
            if actual + 1e-12 < minimum:
                raise base.DatasetGenerationError(
                    f"{split} unreachable fraction {actual:.3f} < {minimum}"
                )
    audit = base._audit(instances)
    if audit["exact_duplicate_instance_count"] or audit["isomorphic_groups"]:
        raise base.DatasetGenerationError("materialized instances violate global uniqueness")


def materialize_constructive_instances(
    protocol: dict[str, Any],
    *,
    milestone: str = "D3",
    fixture: bool = False,
    matching: MatchingResult | None = None,
    prior_structures: Iterable[SparseGraph] = (),
) -> ConstructiveInstances:
    if not constructive_enabled(protocol):
        raise base.DatasetGenerationError("constructive matching is not enabled")
    selected_splits = milestone_splits(milestone)
    result = matching if matching is not None else match_dataset_slots(protocol, fixture=fixture)
    require_complete_matching(result)
    known_hashes: set[str] = set()
    known_by_key: dict[tuple[bool, int], list[nx.Graph]] = defaultdict(list)
    reserved_hashes: set[str] = set()
    reserved_by_key: dict[tuple[bool, int], list[nx.Graph]] = defaultdict(list)
    for slot in result.slots:
        if not slot.deterministic:
            continue
        witness = result.assignments[slot.slot_id]
        base._register(witness.graph, known_hashes, known_by_key)
        reserved_hashes.add(witness.structure_hash)
        reserved_by_key.setdefault(
            (witness.graph.directed, witness.graph.num_nodes), []
        ).append(witness.graph.to_networkx())
    prior = list(prior_structures)
    prior_hashes: set[str] = set()
    prior_by_key: dict[tuple[bool, int], list[nx.Graph]] = defaultdict(list)
    for graph in prior:
        base._register(graph, prior_hashes, prior_by_key)
    selected_deterministic = [
        result.assignments[slot.slot_id]
        for slot in result.slots
        if slot.split in selected_splits and slot.deterministic
    ]
    for witness in selected_deterministic:
        duplicate, reason = base._is_duplicate(
            witness.graph, prior_hashes, prior_by_key
        )
        if duplicate:
            raise base.DatasetGenerationError(
                "prior accepted dataset conflicts with a selected deterministic slot: "
                + reason
            )
    for graph in prior:
        digest = graph.structure_hash()
        if digest in reserved_hashes:
            continue
        duplicate, _ = base._is_duplicate(graph, known_hashes, known_by_key)
        if not duplicate:
            base._register(graph, known_hashes, known_by_key)
    master = int(protocol["seeds"]["master"]["train"])
    validation_master = int(protocol["seeds"]["master"]["validation"])
    instances: list[base.Phase1AInstance] = []
    rejections: list[dict[str, Any]] = []
    for slot in result.slots:
        if slot.split not in selected_splits:
            continue
        if slot.deterministic:
            witness = result.assignments[slot.slot_id]
            seed_master = (
                master if slot.split in {"tiny", "train"} else validation_master
            )
            domain = "tiny" if slot.split == "tiny" else slot.split
            instance = base.Phase1AInstance(
                graph_id=slot.slot_id,
                split=slot.split,
                family=slot.family,
                graph=witness.graph,
                source=witness.source,
                seed=base.derive_seed(seed_master, f"{domain}:sample", slot.ordinal),
                target_depth=witness.actual_depth,
                actual_depth=witness.actual_depth,
            )
            instances.append(instance)
            continue
        seed_master = master if slot.split in {"tiny", "train"} else validation_master
        stochastic_instance, rejection_summary, failure = _stochastic_instance(
            slot,
            protocol,
            seed_master,
            known_hashes,
            known_by_key,
            reserved_hashes,
            reserved_by_key,
        )
        if failure is not None:
            raise base.DatasetGenerationError(json.dumps(failure, sort_keys=True))
        if stochastic_instance is None:
            raise base.DatasetGenerationError("stochastic generation returned no instance")
        instances.append(stochastic_instance)
        if rejection_summary is not None:
            rejections.append(rejection_summary)
    train = [item for item in instances if item.split == "train"]
    tune_count = int(protocol["dataset"].get("internal_tune", {}).get("count", 0))
    if "train" in selected_splits and tune_count:
        base._assign_internal_tune(
            train, tune_count, base.derive_seed(master, "internal_tune", 0)
        )
    _validate_constructive_instances(
        protocol, instances, selected_splits, fixture=fixture
    )
    return ConstructiveInstances(
        instances=tuple(instances),
        rejections=tuple(rejections),
        matching=result,
        milestone=milestone,
        selected_splits=selected_splits,
        slot_spec_sha256=slot_spec_sha256(protocol, fixture=fixture),
    )

