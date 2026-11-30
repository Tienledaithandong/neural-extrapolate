"""Deterministic Phase 1A dataset construction and fail-closed authorization.

Formal data generation is not authorized by the presence of this module. The
public builder requires an authorization record whose protocol hash matches
the frozen protocol and whose scope permits dataset generation. Synthetic
fixture mode is deliberately capped and exists only for CPU tests.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from algorithms.bfs import run_bfs
from algorithms.controls import max_reach_control
from algorithms.graph import SparseGraph
from data.dataset import content_hash, dataset_content_hash, file_sha256

SPLIT_NAMES = ("tiny", "train", "validation_iid", "development_diagnostic")
TRAIN_ROLE = "optimization"
TUNE_ROLE = "internal_tune"
MAX_FIXTURE_GRAPHS = 24
REJECTION_LIMIT = 100
DETERMINISTIC_FAMILIES = frozenset(
    {"path", "cycle", "grid", "disconnected", "isolated", "tie", "directed_dag"}
)
STOCHASTIC_FAMILIES = frozenset(
    {"tree", "erdos_renyi", "barabasi_albert", "watts_strogatz"}
)


class DatasetGenerationError(RuntimeError):
    """Raised when bounded rejection sampling cannot satisfy the protocol."""


class DatasetAuthorizationError(PermissionError):
    """Raised when a build lacks a valid dataset-generation authorization."""


@dataclass(frozen=True)
class Phase1AInstance:
    graph_id: str
    split: str
    family: str
    graph: SparseGraph
    source: int
    seed: int
    target_depth: int
    actual_depth: int
    role: str = TRAIN_ROLE

    @property
    def structure_hash(self) -> str:
        return self.graph.structure_hash()

    @property
    def instance_hash(self) -> str:
        return self.graph.instance_hash(self.source)


@dataclass(frozen=True)
class DatasetBundle:
    instances: tuple[Phase1AInstance, ...]
    inputs: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    manifest: dict[str, Any]
    rejections: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def derive_seed(master: int, domain: str, ordinal: int) -> int:
    """Domain-separated seed derivation from the frozen Phase 1A definition."""
    if domain == "ood" or int(master) == 20261133:
        raise ValueError("the reserved OOD master seed and domain are forbidden")
    payload = f"neural-extrapolate-phase1a|{int(master)}|{domain}|{int(ordinal)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def protocol_sha256(path: str | Path) -> str:
    return file_sha256(path)


def validate_authorization(
    protocol: dict[str, Any],
    protocol_hash: str,
    authorization: dict[str, Any] | None,
    *,
    fixture: bool,
    expected_graphs: int | None = None,
) -> None:
    if fixture:
        return
    if authorization is None:
        raise DatasetAuthorizationError("formal dataset generation requires an authorization file")
    if authorization.get("protocol_sha256") != protocol_hash:
        raise DatasetAuthorizationError("authorization protocol hash does not match")
    if authorization.get("human_approved") is not True:
        raise DatasetAuthorizationError("human approval is not recorded")
    if authorization.get("execution_approval_recorded") is not True:
        raise DatasetAuthorizationError("execution approval is not recorded")
    stages = authorization.get("stages", [])
    if not isinstance(stages, list) or "dataset_generation" not in stages:
        raise DatasetAuthorizationError("authorization does not permit dataset_generation")
    if authorization.get("dataset_generation") is not True:
        raise DatasetAuthorizationError("dataset_generation flag is not true")
    if authorization.get("ood_generation") is not False:
        raise DatasetAuthorizationError("OOD generation must be explicitly disabled")
    if not str(authorization.get("approved_by", "")).strip():
        raise DatasetAuthorizationError("approver identity is missing")
    expected = authorization.get("dataset_total_graphs")
    required = (
        int(protocol["dataset"]["total_graphs"])
        if expected_graphs is None
        else int(expected_graphs)
    )
    if expected is not None and int(expected) != required:
        raise DatasetAuthorizationError("authorized graph count does not match protocol")


def _split_counts(protocol: dict[str, Any], fixture: bool) -> dict[str, int]:
    dataset = protocol["dataset"]
    counts = {
        "tiny": int(dataset["tiny"]["count"]),
        "train": int(dataset["train"]["count"]),
        "validation_iid": int(dataset["validation_iid"]["count"]),
        "development_diagnostic": int(dataset["development_diagnostic"]["count"]),
    }
    total = sum(counts.values())
    if fixture and total > MAX_FIXTURE_GRAPHS:
        raise DatasetGenerationError(f"fixture size {total} exceeds the cap {MAX_FIXTURE_GRAPHS}")
    if total != int(dataset["total_graphs"]):
        expected_total = int(dataset["total_graphs"])
        raise DatasetGenerationError(f"split counts total {total}, expected {expected_total}")
    return counts


def _families(protocol: dict[str, Any], split: str) -> list[str]:
    dataset = protocol["dataset"]
    spec = dataset[split]
    if split == "development_diagnostic" and "diagnostic_families" in dataset:
        families = list(dataset["diagnostic_families"])
    else:
        families = list(spec.get("families", dataset["families"]))
    if len(set(families)) != len(families) or not families:
        raise DatasetGenerationError(f"invalid family list for {split}")
    return families


def _allocate_families(count: int, families: list[str], fixed: dict[str, int] | None = None) -> dict[str, int]:
    fixed = fixed or {}
    if any(name not in families for name in fixed):
        raise DatasetGenerationError("fixed allocation names a family outside the split")
    allocation = {name: int(fixed.get(name, 0)) for name in families}
    remaining = count - sum(allocation.values())
    if remaining < 0:
        raise DatasetGenerationError("fixed family allocation exceeds split count")
    index = 0
    while remaining:
        allocation[families[index % len(families)]] += 1
        index += 1
        remaining -= 1
    return allocation


def _family_allocation(protocol: dict[str, Any], split: str, count: int) -> dict[str, int]:
    families = _families(protocol, split)
    declared = protocol["dataset"].get("family_allocations")
    if declared is not None:
        if set(declared) != set(SPLIT_NAMES):
            raise DatasetGenerationError("family_allocations must name every split exactly once")
        declared_split = declared[split]
        if not isinstance(declared_split, dict):
            raise DatasetGenerationError(f"family_allocations[{split}] must be a mapping")
        unknown = sorted(
            name
            for name, value in declared_split.items()
            if name not in families and int(value) != 0
        )
        if unknown:
            raise DatasetGenerationError(
                f"family_allocations[{split}] names families outside the split: {unknown}"
            )
        allocation = {family: int(declared_split.get(family, 0)) for family in families}
        if any(value < 0 for value in allocation.values()):
            raise DatasetGenerationError(f"family_allocations[{split}] has a negative count")
        total = sum(allocation.values())
        if total != count:
            if protocol.get("_fixture"):
                return _allocate_families(count, families)
            raise DatasetGenerationError(
                f"family_allocations[{split}] totals {total}, expected {count}"
            )
        return allocation
    if split == "tiny" and count >= 12:
        fixed = {
            "isolated": 2,
            "directed_dag": 2,
            "tie": 2,
            "disconnected": 2,
        }
    elif split == "tiny":
        fixed = {"isolated": 2} if count >= 2 and "isolated" in families else {}
    elif split == "train" and count >= 48:
        fixed = {"disconnected": 24, "isolated": 24}
    elif split == "validation_iid" and count >= 24:
        fixed = {"disconnected": 12, "isolated": 12}
    else:
        fixed = {}
    return _allocate_families(count, families, fixed)


def _target_depth(spec: dict[str, Any], index: int, *, tiny: bool) -> int:
    low, high = int(spec["depth_min"]), int(spec["depth_max"])
    if tiny:
        index = max(0, index - 1)
    return low + (index % (high - low + 1))


def _pick_n(spec: dict[str, Any], target: int, family: str, rng: np.random.Generator) -> int:
    low, high = int(spec["n_min"]), int(spec["n_max"])
    needed = target + 1
    if family == "disconnected":
        needed = target + 3
    elif family in {"isolated", "tie"}:
        needed = target + 2
    elif family == "cycle":
        needed = max(target + 1, 2 * target)
    low = max(low, needed)
    if low > high:
        raise DatasetGenerationError("depth target does not fit the node-size range")
    return int(rng.integers(low, high + 1))


def _from_edges(n: int, edges: list[tuple[int, int]], directed: bool = False) -> SparseGraph:
    return SparseGraph.from_edges(n, edges, directed=directed)


def _grid_size(n: int, rng: np.random.Generator) -> tuple[int, int] | None:
    pairs = [(r, n // r) for r in range(2, int(np.sqrt(n)) + 1) if n % r == 0 and n // r >= 2]
    if not pairs:
        return None
    return pairs[int(rng.integers(0, len(pairs)))]


def _grid_graph(n: int, rows: int, cols: int) -> SparseGraph:
    if rows * cols != n or rows < 2 or cols < 2:
        raise DatasetGenerationError("invalid grid dimensions")
    edges = []
    for row in range(rows):
        for col in range(cols):
            node = row * cols + col
            if col + 1 < cols:
                edges.append((node, node + 1))
            if row + 1 < rows:
                edges.append((node, node + cols))
    return _from_edges(n, edges)


def _make_graph(
    family: str,
    n: int,
    target: int,
    rng: np.random.Generator,
    params: dict[str, Any] | None = None,
) -> SparseGraph | None:
    if family == "path":
        return _from_edges(n, [(i, i + 1) for i in range(n - 1)])
    if family == "cycle":
        if n < 3:
            return None
        return _from_edges(n, [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)])
    if family == "tree":
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        if params is not None:
            params["tree_seed"] = seed
        return SparseGraph.from_networkx(nx.random_labeled_tree(n, seed=seed))
    if family == "grid":
        size = _grid_size(n, rng)
        if size is None:
            return None
        rows, cols = size
        if params is not None:
            params["rows"] = rows
            params["cols"] = cols
        return _grid_graph(n, rows, cols)
    if family == "erdos_renyi":
        p = float(rng.uniform(0.04, 0.22))
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        if params is not None:
            params["p"] = p
            params["graph_seed"] = seed
        return SparseGraph.from_networkx(nx.gnp_random_graph(n, p, seed=seed))
    if family == "barabasi_albert":
        m = int(rng.integers(1, min(3, n - 1) + 1))
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        if params is not None:
            params["m"] = m
            params["graph_seed"] = seed
        return SparseGraph.from_networkx(nx.barabasi_albert_graph(n, m, seed=seed))
    if family == "watts_strogatz":
        k = int(rng.integers(1, min(3, (n - 1) // 2) + 1)) * 2
        if k >= n:
            return None
        p = float(rng.uniform(0.05, 0.35))
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        if params is not None:
            params["k"] = k
            params["p"] = p
            params["graph_seed"] = seed
        return SparseGraph.from_networkx(nx.watts_strogatz_graph(n, k, p, seed=seed))
    if family == "disconnected":
        first = max(2, target + 1)
        second = n - first
        if second < 2:
            return None
        if params is not None:
            params["first_component"] = first
            params["second_component"] = second
        edges = [(i, i + 1) for i in range(first - 1)]
        edges += [(first + i, first + i + 1) for i in range(second - 1)]
        return _from_edges(n, edges)
    if family == "isolated":
        component = n - 1
        if component < 2:
            return None
        if params is not None:
            params["component"] = component
        return _from_edges(n, [(i, i + 1) for i in range(component - 1)])
    if family == "tie":
        if target < 2 or n < target + 2:
            return None
        if params is not None:
            params["target"] = target
        edges = [(i, i + 1) for i in range(target)]
        branch = target + 1
        edges += [(0, branch), (branch, 2)]
        for node in range(branch + 1, n):
            edges.append((0, node))
        return _from_edges(n, edges)
    if family == "directed_dag":
        if target > n - 1:
            return None
        if params is not None:
            params["target"] = target
        edges = [(i, i + 1) for i in range(target)]
        for node in range(target + 1, n):
            edges.append((0, node))
        return _from_edges(n, edges, directed=True)
    raise DatasetGenerationError(f"unsupported family {family}")


def _select_source(
    graph: SparseGraph,
    target: int,
    depth_min: int,
    depth_max: int,
    rng: np.random.Generator,
    *,
    require_outgoing: bool,
    require_unreachable: bool,
    source_isolated_zero: bool,
) -> tuple[int, int] | None:
    candidates = [int(value) for value in rng.permutation(graph.num_nodes)]
    fallback: tuple[int, int, int] | None = None
    for source in candidates:
        if require_outgoing and graph.out_csr.indptr[source] == graph.out_csr.indptr[source + 1]:
            continue
        result = run_bfs(graph, source)
        depth = int(result.convergence.depth)
        if source_isolated_zero:
            if depth != 0 or graph.out_csr.indptr[source] != graph.out_csr.indptr[source + 1]:
                continue
        elif not (depth_min <= depth <= depth_max):
            continue
        if require_unreachable and bool(result.reachable.all()):
            continue
        if depth == target:
            return source, depth
        distance = abs(depth - target)
        if fallback is None or distance < fallback[2]:
            fallback = (source, depth, distance)
    if fallback is None:
        return None
    return fallback[0], fallback[1]


def _is_duplicate(
    graph: SparseGraph,
    known_hashes: set[str],
    known_by_key: dict[tuple[bool, int], list[nx.Graph]],
) -> tuple[bool, str]:
    digest = graph.structure_hash()
    if digest in known_hashes:
        return True, "exact_structure_duplicate"
    key = (graph.directed, graph.num_nodes)
    candidate = graph.to_networkx()
    for existing in known_by_key.get(key, []):
        if nx.is_isomorphic(existing, candidate):
            return True, "isomorphic_structure"
    return False, ""


def _register(graph: SparseGraph, known_hashes: set[str], known_by_key: dict[tuple[bool, int], list[nx.Graph]]) -> None:
    known_hashes.add(graph.structure_hash())
    known_by_key.setdefault((graph.directed, graph.num_nodes), []).append(graph.to_networkx())


@dataclass
class _StructureRecord:
    family: str
    graph: SparseGraph
    targets: set[int] = field(default_factory=set)


def _capacity_target_values(
    protocol: dict[str, Any], allocations: dict[str, dict[str, int]], family: str
) -> list[int]:
    values: set[int] = set()
    for split in SPLIT_NAMES:
        if allocations[split].get(family, 0) <= 0:
            continue
        spec = protocol["dataset"][split]
        low, high = int(spec["depth_min"]), int(spec["depth_max"])
        values.update(range(low, high + 1))
    return sorted(values)


def _deterministic_records(
    protocol: dict[str, Any], allocations: dict[str, dict[str, int]]
) -> list[_StructureRecord]:
    dataset = protocol["dataset"]
    max_nodes = int(dataset["max_nodes"])
    n_values: set[int] = set()
    for split in SPLIT_NAMES:
        if not any(value > 0 for value in allocations[split].values()):
            continue
        spec = dataset[split]
        low, high = int(spec["n_min"]), int(spec["n_max"])
        n_values.update(range(low, min(high, max_nodes) + 1))
    records: list[_StructureRecord] = []
    by_family: dict[tuple[str, bool, int], list[_StructureRecord]] = defaultdict(list)
    seen_by_family: dict[str, set[str]] = defaultdict(set)
    for family in sorted(DETERMINISTIC_FAMILIES):
        if not any(allocations[split].get(family, 0) > 0 for split in SPLIT_NAMES):
            continue
        targets = _capacity_target_values(protocol, allocations, family)
        target_specific = family in {"disconnected", "tie", "directed_dag"}
        seen_hashes = seen_by_family[family]
        for n in sorted(n_values):
            candidates: list[tuple[int, SparseGraph]] = []
            if family == "grid":
                for rows in range(2, int(np.sqrt(n)) + 1):
                    if n % rows == 0 and n // rows >= 2:
                        candidates.append((0, _grid_graph(n, rows, n // rows)))
            else:
                for target in targets if target_specific else [0]:
                    try:
                        graph = _make_graph(
                            family, n, target, np.random.default_rng(0)
                        )
                    except DatasetGenerationError:
                        continue
                    if graph is not None:
                        candidates.append((target, graph))
            for target, graph in candidates:
                digest = graph.structure_hash()
                if digest in seen_hashes:
                    continue
                candidate = graph.to_networkx()
                existing: _StructureRecord | None = None
                for record in by_family[(family, graph.directed, n)]:
                    if nx.is_isomorphic(record.graph.to_networkx(), candidate):
                        existing = record
                        break
                if existing is not None:
                    if target_specific:
                        existing.targets.add(target)
                    seen_hashes.add(digest)
                    continue
                record = _StructureRecord(family=family, graph=graph)
                if target_specific:
                    record.targets.add(target)
                records.append(record)
                by_family[(family, graph.directed, n)].append(record)
                seen_hashes.add(digest)
    return records


def _source_profile(graph: SparseGraph) -> list[tuple[int, int, bool, bool]]:
    profile: list[tuple[int, int, bool, bool]] = []
    for source in range(graph.num_nodes):
        result = run_bfs(graph, source)
        outgoing = graph.out_csr.indptr[source] != graph.out_csr.indptr[source + 1]
        profile.append(
            (source, int(result.convergence.depth), bool(result.reachable.all()), outgoing)
        )
    return profile


def _allowed_structures(
    protocol: dict[str, Any],
    split: str,
    family: str,
    records: list[_StructureRecord],
    profile_cache: dict[str, list[tuple[int, int, bool, bool]]],
) -> set[int]:
    spec = protocol["dataset"][split]
    low_n, high_n = int(spec["n_min"]), int(spec["n_max"])
    low_d, high_d = int(spec["depth_min"]), int(spec["depth_max"])
    require_outgoing = bool(spec.get("source_outgoing_required", False))
    require_unreachable = family in {"disconnected", "isolated"}
    target_specific = family in {"disconnected", "tie", "directed_dag"}
    allowed: set[int] = set()
    for index, record in enumerate(records):
        graph = record.graph
        if not (low_n <= graph.num_nodes <= high_n):
            continue
        if target_specific and not (record.targets & set(range(low_d, high_d + 1))):
            continue
        depths = profile_cache.setdefault(graph.structure_hash(), _source_profile(graph))
        for _, depth, all_reachable, outgoing in depths:
            if require_outgoing and not outgoing:
                continue
            if require_unreachable and all_reachable:
                continue
            if low_d <= depth <= high_d:
                allowed.add(index)
                break
        if (
            split == "tiny"
            and family == "isolated"
            and any(depth == 0 and not outgoing for _, depth, _, outgoing in depths)
        ):
            allowed.add(index)
    return allowed


def _maximum_matching(adjacency: list[list[int]], right_size: int) -> tuple[int, list[int]]:
    pair_u = [-1] * len(adjacency)
    pair_v = [-1] * right_size

    def augment(slot: int, seen: list[bool]) -> bool:
        for structure in adjacency[slot]:
            if seen[structure]:
                continue
            seen[structure] = True
            other = pair_v[structure]
            if other == -1 or augment(other, seen):
                pair_u[slot] = structure
                pair_v[structure] = slot
                return True
        return False

    matched = 0
    for slot in range(len(adjacency)):
        if augment(slot, [False] * right_size):
            matched += 1
    return matched, pair_u


def _structure_class_ids(records: list[_StructureRecord]) -> list[int]:
    """Map each record to one global isomorphism class.

    Records from different families can describe the same graph (for example the
    4-cycle in cycle, grid, and tie). The matching must count that graph once,
    not once per family.
    """
    class_ids = [-1] * len(records)
    representatives: dict[tuple[bool, int], list[tuple[int, int]]] = defaultdict(list)
    next_class = 0
    for index, record in enumerate(records):
        key = (record.graph.directed, record.graph.num_nodes)
        candidate = record.graph.to_networkx()
        for class_id, representative in representatives[key]:
            if nx.is_isomorphic(records[representative].graph.to_networkx(), candidate):
                class_ids[index] = class_id
                break
        else:
            class_ids[index] = next_class
            representatives[key].append((next_class, index))
            next_class += 1
    return class_ids


def _shared_structure_counts(records: list[_StructureRecord]) -> dict[str, int]:
    grouped: dict[tuple[bool, int], list[_StructureRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.graph.directed, record.graph.num_nodes)].append(record)
    shared: dict[str, int] = defaultdict(int)
    for group in grouped.values():
        for left in range(len(group)):
            for right in range(left + 1, len(group)):
                first, second = group[left], group[right]
                if first.family == second.family:
                    continue
                if nx.is_isomorphic(
                    first.graph.to_networkx(), second.graph.to_networkx()
                ):
                    key = "|".join(sorted((first.family, second.family)))
                    shared[key] += 1
    return dict(sorted(shared.items()))


def capacity_preflight(
    protocol: dict[str, Any], *, fixture: bool = False
) -> dict[str, Any]:
    """Check necessary structural capacity before any graph is generated.

    Deterministic families are enumerated combinatorially and matched against
    the requested split quotas. Stochastic family capacity is not proven here;
    the returned limitations state that empirical rejection sampling remains a
    separate feasibility question.
    """
    if bool(
        protocol.get("dataset", {})
        .get("constructive_matching", {})
        .get("enabled", False)
    ):
        from data.phase1a_constructive import constructive_preflight

        return constructive_preflight(protocol, fixture=fixture)
    dataset = protocol["dataset"]
    counts = _split_counts(protocol, fixture)
    max_nodes = int(dataset["max_nodes"])
    allocations: dict[str, dict[str, int]] = {}
    for split in SPLIT_NAMES:
        spec = dataset[split]
        low_n, high_n = int(spec["n_min"]), int(spec["n_max"])
        low_d, high_d = int(spec["depth_min"]), int(spec["depth_max"])
        if low_n < 1 or high_n < low_n or high_n > max_nodes:
            raise DatasetGenerationError(f"{split} has an invalid node-size range")
        if low_d < 0 or high_d < low_d:
            raise DatasetGenerationError(f"{split} has an invalid depth range")
        allocation = _family_allocation(protocol, split, counts[split])
        if sum(allocation.values()) != counts[split]:
            raise DatasetGenerationError(f"{split} family allocation has the wrong total")
        if not fixture:
            minimum = int(spec.get("min_per_family", 0))
            for family in _families(protocol, split):
                if allocation[family] < minimum:
                    raise DatasetGenerationError(
                        f"{split} family {family} has {allocation[family]} < min_per_family {minimum}"
                    )
        allocations[split] = allocation
    if not fixture:
        tiny_spec = dataset["tiny"]
        tiny = allocations["tiny"]
        if sum(1 for value in tiny.values() if value > 0) < int(tiny_spec.get("min_families", 0)):
            raise DatasetGenerationError("tiny split covers too few families")
        if tiny.get("directed_dag", 0) < int(tiny_spec.get("min_directed", 0)):
            raise DatasetGenerationError("tiny split has too few directed graphs")
        if tiny.get("tie", 0) < int(tiny_spec.get("min_tie", 0)):
            raise DatasetGenerationError("tiny split has too few tie graphs")
        unreachable = tiny.get("disconnected", 0) + tiny.get("isolated", 0)
        if unreachable < int(tiny_spec.get("min_unreachable", 0)):
            raise DatasetGenerationError("tiny split has too few graphs with unreachable nodes")
        diagnostic = allocations["development_diagnostic"]
        if sum(1 for value in diagnostic.values() if value > 0) < int(
            dataset["development_diagnostic"].get("min_families", 0)
        ):
            raise DatasetGenerationError("development diagnostic covers too few families")
    rejection_limit = int(dataset["audit"].get("rejection_limit_per_instance", -1))
    if rejection_limit != REJECTION_LIMIT:
        raise DatasetGenerationError(
            f"rejection limit {rejection_limit} does not match the bounded builder limit "
            f"{REJECTION_LIMIT}"
        )
    records = _deterministic_records(protocol, allocations)
    class_ids = _structure_class_ids(records)
    family_records: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        family_records[record.family].append(index)
    profile_cache: dict[str, list[tuple[int, int, bool, bool]]] = {}
    allowed: dict[tuple[str, str], set[int]] = {}
    slots: list[tuple[str, str]] = []
    for split in SPLIT_NAMES:
        for family in _families(protocol, split):
            count = allocations[split].get(family, 0)
            if count <= 0:
                continue
            if family in DETERMINISTIC_FAMILIES:
                keys = family_records.get(family, [])
                local_records = [records[index] for index in keys]
                local_allowed = _allowed_structures(
                    protocol, split, family, local_records, profile_cache
                )
                mapping = {local: keys[local] for local in range(len(keys))}
                global_allowed = {class_ids[mapping[local]] for local in local_allowed}
                if not global_allowed:
                    raise DatasetGenerationError(
                        f"{split} family {family} has no structure compatible with "
                        f"its node/depth/source constraints"
                    )
                if len(global_allowed) < count:
                    raise DatasetGenerationError(
                        f"{split} family {family} needs {count} unique structures but only "
                        f"{len(global_allowed)} satisfy its node/depth/source constraints"
                    )
                allowed[(split, family)] = global_allowed
                slots.extend((split, family) for _ in range(count))
            elif family not in STOCHASTIC_FAMILIES:
                raise DatasetGenerationError(f"unsupported family {family}")
            elif int(dataset[split]["depth_min"]) > max_nodes - 1:
                raise DatasetGenerationError(
                    f"{split} depth_min cannot fit any generated graph"
                )
    adjacency: list[list[int]] = []
    for split, family in slots:
        adjacency.append(sorted(allowed[(split, family)]))
    class_count = len(set(class_ids)) if records else 0
    matched, _ = _maximum_matching(adjacency, class_count)
    if matched != len(slots):
        raise DatasetGenerationError(
            f"simultaneous deterministic capacity is insufficient: matched {matched} "
            f"of {len(slots)} required graphs"
        )
    capacity: dict[str, dict[str, Any]] = {}
    for family in sorted(DETERMINISTIC_FAMILIES):
        required = sum(allocations[split].get(family, 0) for split in SPLIT_NAMES)
        if required == 0:
            continue
        capacity[family] = {
            "available_structures": len(family_records.get(family, [])),
            "required_structures": required,
            "per_split_available": {
                split: len(allowed.get((split, family), set()))
                for split in SPLIT_NAMES
                if allocations[split].get(family, 0) > 0
            },
        }
    return {
        "status": "necessary_checks_passed",
        "protocol_version": str(protocol.get("version", "")),
        "counts": counts,
        "family_allocations": allocations,
        "deterministic_capacity": capacity,
        "shared_deterministic_structures": _shared_structure_counts(records),
        "stochastic_families": sorted(
            family
            for family in STOCHASTIC_FAMILIES
            if any(allocations[split].get(family, 0) > 0 for split in SPLIT_NAMES)
        ),
        "matching": {"required_slots": len(slots), "matched_slots": matched},
        "limitations": [
            (
                "Deterministic capacity matching is necessary, not sufficient: random "
                "node/dimension selection and bounded rejection can still fail."
            ),
            (
                "Stochastic family reachability is not proven; independent synthetic "
                "probes are required before claiming generation feasibility."
            ),
            (
                "Path structures are also valid trees; tree sampling must reject them "
                "under the unchanged global isomorphism policy."
            ),
            "This preflight does not consume any registered formal seed stream.",
        ],
    }


def _generate_split(
    protocol: dict[str, Any],
    split: str,
    count: int,
    master: int,
    known_hashes: set[str],
    known_by_key: dict[tuple[bool, int], list[nx.Graph]],
    rejections: list[dict[str, Any]],
) -> list[Phase1AInstance]:
    spec = protocol["dataset"][split]
    low, high = int(spec["depth_min"]), int(spec["depth_max"])
    allocation = _family_allocation(protocol, split, count)
    instances: list[Phase1AInstance] = []
    ordinal = 0
    zero_assigned = False
    for family in _families(protocol, split):
        family_count = allocation.get(family, 0)
        for family_index in range(family_count):
            zero_here = split == "tiny" and family == "isolated" and not zero_assigned
            if zero_here:
                target = 0
            else:
                target = _target_depth(spec, ordinal, tiny=(split == "tiny"))
                if family == "tie" and target < 2:
                    target = 2 if high >= 2 else target
            seed = derive_seed(master, "tiny" if split == "tiny" else split, ordinal)
            rng = np.random.default_rng(seed)
            accepted: Phase1AInstance | None = None
            reasons: list[str] = []
            for attempt in range(REJECTION_LIMIT):
                try:
                    n = _pick_n(spec, target, family, rng)
                    graph = _make_graph(family, n, target, rng)
                except DatasetGenerationError as exc:
                    reasons.append(str(exc))
                    continue
                if graph is None:
                    reasons.append("generator_rejected")
                    continue
                selected = _select_source(
                    graph,
                    target,
                    low,
                    high,
                    rng,
                    require_outgoing=bool(spec.get("source_outgoing_required", False)),
                    require_unreachable=family in {"disconnected", "isolated"},
                    source_isolated_zero=zero_here,
                )
                if selected is None:
                    reasons.append("source_depth_unavailable")
                    continue
                source, actual = selected
                duplicate, reason = _is_duplicate(graph, known_hashes, known_by_key)
                if duplicate:
                    reasons.append(reason)
                    continue
                _register(graph, known_hashes, known_by_key)
                accepted = Phase1AInstance(
                    graph_id=f"phase1a-{split}-{ordinal:04d}-{family}",
                    split=split,
                    family=family,
                    graph=graph,
                    source=source,
                    seed=seed,
                    target_depth=target,
                    actual_depth=actual,
                )
                break
            if accepted is None:
                detail = {
                    "split": split,
                    "family": family,
                    "ordinal": ordinal,
                    "target_depth": target,
                    "attempts": REJECTION_LIMIT,
                    "reasons": sorted(Counter(reasons).items()),
                }
                raise DatasetGenerationError(json.dumps(detail, sort_keys=True))
            if reasons:
                rejections.append({
                    "graph_id": accepted.graph_id,
                    "split": split,
                    "family": family,
                    "attempts": len(reasons),
                    "reason_counts": dict(Counter(reasons)),
                })
            if zero_here:
                zero_assigned = True
            instances.append(accepted)
            ordinal += 1
    if len(instances) != count:
        raise DatasetGenerationError(f"{split} generated {len(instances)} graphs, expected {count}")
    return instances


def _assign_internal_tune(train: list[Phase1AInstance], count: int, seed: int) -> None:
    if count < 0 or count > len(train):
        raise ValueError("internal tune count is outside the train pool")
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, instance in enumerate(train):
        depth = instance.actual_depth
        if depth <= 2:
            buckets["1-2"].append(index)
        elif depth <= 4:
            buckets["3-4"].append(index)
        elif depth <= 6:
            buckets["5-6"].append(index)
        else:
            buckets["7-8"].append(index)
    rng = np.random.default_rng(seed)
    target = count // len(buckets)
    chosen: list[int] = []
    for name in ("1-2", "3-4", "5-6", "7-8"):
        values = list(buckets[name])
        order = rng.permutation(len(values))
        chosen.extend(values[int(i)] for i in order[:target])
    remaining = [index for index in range(len(train)) if index not in set(chosen)]
    order = rng.permutation(len(remaining))
    chosen.extend(remaining[int(i)] for i in order[: count - len(chosen)])
    if len(chosen) != count:
        raise DatasetGenerationError("internal tune selection did not reach the requested count")
    chosen_set = set(chosen)
    for index, instance in enumerate(train):
        if index in chosen_set:
            object.__setattr__(instance, "role", TUNE_ROLE)
    if sum(1 for item in train if item.role == TUNE_ROLE) != count:
        raise DatasetGenerationError("internal tune role count mismatch")


def _audit(instances: list[Phase1AInstance]) -> dict[str, Any]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for item in instances:
        by_hash[item.structure_hash].append(item.graph_id)
    exact = sorted((sorted(group) for group in by_hash.values() if len(group) > 1), key=lambda x: x[0])
    by_key: dict[tuple[bool, int], list[tuple[str, nx.Graph]]] = defaultdict(list)
    for item in instances:
        by_key[(item.graph.directed, item.graph.num_nodes)].append((item.graph_id, item.graph.to_networkx()))
    iso: list[list[str]] = []
    for bucket in by_key.values():
        groups: list[list[str]] = []
        representatives: list[nx.Graph] = []
        for graph_id, graph in bucket:
            for index, representative in enumerate(representatives):
                if nx.is_isomorphic(graph, representative):
                    groups[index].append(graph_id)
                    break
            else:
                representatives.append(graph)
                groups.append([graph_id])
        iso.extend(sorted(group) for group in groups if len(group) > 1)
    return {
        "exact_duplicate_instance_count": sum(len(group) - 1 for group in exact),
        "exact_duplicate_groups": exact,
        "isomorphic_groups": sorted(iso, key=lambda x: x[0]),
        "isomorphism_audit_complete": True,
        "isomorphism_method": "exact NetworkX isomorphism within equal node count and directedness",
    }


def _build_arrays(instances: list[Phase1AInstance]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    if not instances:
        raise ValueError("at least one instance is required")
    graphs = len(instances)
    max_n = max(item.graph.num_nodes for item in instances)
    max_t = max(item.graph.num_nodes for item in instances)
    node_ptr = np.zeros(graphs + 1, dtype=np.int64)
    arc_ptr = np.zeros(graphs + 1, dtype=np.int64)
    for index, item in enumerate(instances):
        node_ptr[index + 1] = node_ptr[index] + item.graph.num_nodes
        arc_ptr[index + 1] = arc_ptr[index] + item.graph.num_arcs
    edge_index = np.concatenate([item.graph.edge_index for item in instances], axis=1).astype(np.int64)
    edge_weight = np.concatenate([item.graph.edge_weight for item in instances]).astype(np.int64)
    visited = np.zeros((graphs, max_t + 1, max_n), dtype=bool)
    frontier = np.zeros((graphs, max_t + 1, max_n), dtype=bool)
    first_reach = np.full((graphs, max_n), -1, dtype=np.int64)
    distance = np.full((graphs, max_n), np.inf, dtype=np.float64)
    reachable = np.zeros((graphs, max_n), dtype=bool)
    node_mask = np.zeros((graphs, max_n), dtype=bool)
    time_mask = np.zeros((graphs, max_t + 1), dtype=bool)
    num_nodes = np.zeros(graphs, dtype=np.int64)
    source = np.zeros(graphs, dtype=np.int64)
    depth = np.zeros(graphs, dtype=np.int64)
    convergence = np.zeros(graphs, dtype=np.int64)
    target_depth = np.zeros(graphs, dtype=np.int64)
    split = np.asarray([item.split for item in instances], dtype="<U32")
    family = np.asarray([item.family for item in instances], dtype="<U32")
    role = np.asarray([item.role for item in instances], dtype="<U32")
    graph_id = np.asarray([item.graph_id for item in instances], dtype="<U96")
    for index, item in enumerate(instances):
        n = item.graph.num_nodes
        result = run_bfs(item.graph, item.source)
        control = max_reach_control(item.graph, item.source)
        num_nodes[index] = n
        source[index] = item.source
        depth[index] = result.convergence.depth
        convergence[index] = result.convergence.num_steps
        target_depth[index] = item.target_depth
        node_mask[index, :n] = True
        time_mask[index, : n + 1] = True
        visited[index, 0, item.source] = True
        frontier[index, 0, item.source] = True
        for t in range(1, n + 1):
            state_index = min(t, control.states.shape[0] - 1)
            visited[index, t, :n] = control.states[state_index]
            frontier[index, t, :n] = control.frontiers[state_index]
        first_reach[index, :n] = np.where(np.isfinite(result.distances), result.distances, -1)
        distance[index, :n] = result.distances
        reachable[index, :n] = result.reachable
    inputs = {
        "graph_id": graph_id,
        "split": split,
        "family": family,
        "role": role,
        "num_nodes": num_nodes,
        "source": source,
        "node_ptr": node_ptr,
        "arc_ptr": arc_ptr,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "node_mask": node_mask,
        "time_mask": time_mask,
        "target_depth": target_depth,
    }
    targets = {
        "visited": visited,
        "frontier": frontier,
        "first_reach": first_reach,
        "distance": distance,
        "reachable": reachable,
        "depth": depth,
        "convergence_step": convergence,
    }
    if set(inputs) & set(targets):
        raise AssertionError("input and target keys must be disjoint")
    return inputs, targets


def _manifest(
    protocol: dict[str, Any],
    protocol_hash: str,
    instances: list[Phase1AInstance],
    inputs: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    rejections: list[dict[str, Any]],
    generated_at: str,
    *,
    milestone: str | None = None,
    matching: dict[str, Any] | None = None,
    slot_spec_hash: str | None = None,
) -> dict[str, Any]:
    split_counts = Counter(item.split for item in instances)
    family_counts = Counter(item.family for item in instances)
    role_counts = Counter(item.role for item in instances)
    unreachable = {
        split: int(sum(1 for item in instances if item.split == split and not run_bfs(item.graph, item.source).reachable.all()))
        for split in SPLIT_NAMES
    }
    manifest: dict[str, Any] = {
        "dataset_id": "phase1a-v0",
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["version"],
        "protocol_sha256": protocol_hash,
        "generated_at": generated_at,
        "counts": {
            "graphs": len(instances),
            "nodes": int(sum(item.graph.num_nodes for item in instances)),
            "arcs": int(sum(item.graph.num_arcs for item in instances)),
            "splits": dict(sorted(split_counts.items())),
            "families": dict(sorted(family_counts.items())),
            "roles": dict(sorted(role_counts.items())),
            "unreachable_graphs": unreachable,
        },
        "target_depth_counts": dict(sorted(Counter(item.target_depth for item in instances).items())),
        "actual_depth_counts": dict(sorted(Counter(item.actual_depth for item in instances).items())),
        "content_sha256": dataset_content_hash(inputs, targets),
        "input_content_sha256": content_hash(inputs),
        "target_content_sha256": content_hash(targets),
        "input_keys": sorted(inputs),
        "target_keys": sorted(targets),
        "audits": _audit(instances),
        "rejections": rejections,
        "instances": [
            {
                "graph_id": item.graph_id,
                "split": item.split,
                "family": item.family,
                "source": item.source,
                "seed": item.seed,
                "num_nodes": item.graph.num_nodes,
                "num_arcs": item.graph.num_arcs,
                "directed": item.graph.directed,
                "target_depth": item.target_depth,
                "actual_depth": item.actual_depth,
                "role": item.role,
                "structure_sha256": item.structure_hash,
                "instance_sha256": item.instance_hash,
            }
            for item in instances
        ],
        "isolation": {
            "ood_generated": False,
            "ood_opened": False,
            "ood_master_seed_used": False,
        },
        "claim_boundary": "Phase 1A synthetic feasibility dataset; no OOD split and no neural results.",
    }
    if milestone is not None:
        from data.phase1a_constructive import MILESTONE_REQUIRES, milestone_splits

        manifest["milestone"] = milestone
        manifest["milestone_splits"] = list(milestone_splits(milestone))
        manifest["milestone_requires"] = list(MILESTONE_REQUIRES[milestone])
        manifest["staged_acceptance"] = {
            "acceptance_scope": "this milestone only; it does not authorize the next milestone",
            "frozen_slot_identities": True,
            "frozen_target_depths": True,
            "global_deterministic_reservations": True,
            "symbolic_controls": ["global_isomorphism", "node_and_depth_constraints", "split_isolation"],
            "deterministic_regeneration_required": True,
            "immutable_after_acceptance": True,
        }
    if slot_spec_hash is not None:
        manifest["slot_spec_sha256"] = slot_spec_hash
    if matching is not None:
        manifest["matching"] = matching
    return manifest


def generate_instances(protocol: dict[str, Any], *, fixture: bool = False) -> tuple[list[Phase1AInstance], list[dict[str, Any]]]:
    if bool(
        protocol.get("dataset", {})
        .get("constructive_matching", {})
        .get("enabled", False)
    ):
        from data.phase1a_constructive import materialize_constructive_instances

        constructed = materialize_constructive_instances(protocol, fixture=fixture)
        return list(constructed.instances), list(constructed.rejections)
    counts = _split_counts(protocol, fixture)
    capacity_preflight(protocol, fixture=fixture)
    master = int(protocol["seeds"]["master"]["train"])
    validation_master = int(protocol["seeds"]["master"]["validation"])
    known_hashes: set[str] = set()
    known_by_key: dict[tuple[bool, int], list[nx.Graph]] = defaultdict(list)
    rejections: list[dict[str, Any]] = []
    all_instances: list[Phase1AInstance] = []
    for split in SPLIT_NAMES:
        seed_master = master if split in {"tiny", "train"} else validation_master
        all_instances.extend(
            _generate_split(protocol, split, counts[split], seed_master, known_hashes, known_by_key, rejections)
        )
    train = [item for item in all_instances if item.split == "train"]
    tune_count = int(protocol["dataset"].get("internal_tune", {}).get("count", 0))
    if tune_count:
        if tune_count > len(train):
            raise DatasetGenerationError("internal tune count exceeds train pool")
        _assign_internal_tune(train, tune_count, derive_seed(master, "internal_tune", 0))
    _validate_split_contract(protocol, all_instances, fixture)
    return all_instances, rejections


def _validate_split_contract(protocol: dict[str, Any], instances: list[Phase1AInstance], fixture: bool) -> None:
    dataset = protocol["dataset"]
    for split in SPLIT_NAMES:
        subset = [item for item in instances if item.split == split]
        spec = dataset[split]
        expected = int(spec["count"])
        if len(subset) != expected:
            raise DatasetGenerationError(f"{split} count {len(subset)} != {expected}")
        if not fixture:
            for item in subset:
                if not (int(spec["n_min"]) <= item.graph.num_nodes <= int(spec["n_max"])):
                    raise DatasetGenerationError("node size constraint violation")
                if not (int(spec["depth_min"]) <= item.actual_depth <= int(spec["depth_max"])):
                    raise DatasetGenerationError("depth constraint violation")
    tiny = [item for item in instances if item.split == "tiny"]
    if sum(1 for item in tiny if item.actual_depth == 0) != int(dataset["tiny"].get("depth_zero_exception", 0)):
        raise DatasetGenerationError("tiny depth-zero exception count mismatch")
    if not any(item.actual_depth == 0 and item.graph.degree_sequence()[item.source] == 0 for item in tiny):
        raise DatasetGenerationError("tiny depth-zero source is not isolated")
    train = [item for item in instances if item.split == "train"]
    tune = [item for item in train if item.role == TUNE_ROLE]
    if len(tune) != int(dataset.get("internal_tune", {}).get("count", 0)):
        raise DatasetGenerationError("internal tune count mismatch")
    for split in SPLIT_NAMES:
        subset = [item for item in instances if item.split == split]
        spec = dataset[split]
        family_counts = Counter(item.family for item in subset)
        if "min_families" in spec and len(family_counts) < int(spec["min_families"]):
            raise DatasetGenerationError(f"{split} covers too few families")
        if "min_per_family" in spec and min(family_counts.values()) < int(spec["min_per_family"]):
            raise DatasetGenerationError(f"{split} has a family below min_per_family")
    if not fixture and "tiny" in protocol["dataset"]:
        tiny = [item for item in instances if item.split == "tiny"]
        spec = protocol["dataset"]["tiny"]
        if len(tiny) >= 12:
            if sum(1 for item in tiny if item.graph.directed) < int(spec.get("min_directed", 2)):
                raise DatasetGenerationError("tiny split has too few directed graphs")
            if sum(1 for item in tiny if not run_bfs(item.graph, item.source).reachable.all()) < int(
                spec.get("min_unreachable", 2)
            ):
                raise DatasetGenerationError("tiny split has too few graphs with unreachable nodes")
            if sum(1 for item in tiny if item.family == "tie") < int(spec.get("min_tie", 2)):
                raise DatasetGenerationError("tiny split has too few tie graphs")
    if not fixture:
        for split in ("train", "validation_iid"):
            subset = [item for item in instances if item.split == split]
            min_fraction = float(dataset[split].get("unreachable_graph_fraction_min", 0.0))
            actual = sum(1 for item in subset if not run_bfs(item.graph, item.source).reachable.all()) / len(subset)
            if actual + 1e-12 < min_fraction:
                raise DatasetGenerationError(f"{split} unreachable fraction {actual:.3f} < {min_fraction}")


def generate_dataset(
    protocol: dict[str, Any],
    output_dir: str | Path,
    *,
    protocol_hash: str,
    authorization: dict[str, Any] | None = None,
    fixture: bool = False,
    generated_at: str = "2026-11-30T00:00:00Z",
    write: bool = True,
    milestone: str = "D3",
    prior_structures: Iterable[SparseGraph] = (),
) -> DatasetBundle:
    constructive = bool(
        protocol.get("dataset", {})
        .get("constructive_matching", {})
        .get("enabled", False)
    )
    if constructive:
        from data.phase1a_constructive import (
            match_dataset_slots,
            materialize_constructive_instances,
            milestone_splits,
        )

        counts = _split_counts(protocol, fixture)
        expected = sum(counts[split] for split in milestone_splits(milestone))
        validate_authorization(
            protocol,
            protocol_hash,
            authorization,
            fixture=fixture,
            expected_graphs=expected,
        )
        if fixture:
            protocol = json.loads(json.dumps(protocol))
            protocol["_fixture"] = True
        plan = match_dataset_slots(protocol, fixture=fixture)
        constructed = materialize_constructive_instances(
            protocol,
            milestone=milestone,
            fixture=fixture,
            matching=plan,
            prior_structures=prior_structures,
        )
        instances = list(constructed.instances)
        rejections = list(constructed.rejections)
        inputs, targets = _build_arrays(instances)
        manifest = _manifest(
            protocol,
            protocol_hash,
            instances,
            inputs,
            targets,
            rejections,
            generated_at,
            milestone=milestone,
            matching=plan.evidence(),
            slot_spec_hash=constructed.slot_spec_sha256,
        )
    else:
        if milestone != "D3":
            raise DatasetGenerationError(
                "staged milestones require constructive matching to be enabled"
            )
        validate_authorization(protocol, protocol_hash, authorization, fixture=fixture)
        if fixture:
            protocol = json.loads(json.dumps(protocol))
            protocol["_fixture"] = True
        instances, rejections = generate_instances(protocol, fixture=fixture)
        inputs, targets = _build_arrays(instances)
        manifest = _manifest(
            protocol,
            protocol_hash,
            instances,
            inputs,
            targets,
            rejections,
            generated_at,
        )
    if write:
        destination = Path(output_dir)
        names = ("inputs.npz", "targets.npz", "manifest.json")
        existing = [name for name in names if (destination / name).exists()]
        if existing:
            raise FileExistsError("artifact already exists: " + ", ".join(existing))
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / "inputs.npz", **inputs)  # type: ignore[arg-type]
        np.savez_compressed(destination / "targets.npz", **targets)  # type: ignore[arg-type]
        manifest["files"] = {
            "inputs.npz": file_sha256(destination / "inputs.npz"),
            "targets.npz": file_sha256(destination / "targets.npz"),
        }
        (destination / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return DatasetBundle(tuple(instances), inputs, targets, manifest, tuple(rejections))


__all__ = [
    "DatasetAuthorizationError",
    "DatasetBundle",
    "DatasetGenerationError",
    "Phase1AInstance",
    "capacity_preflight",
    "derive_seed",
    "generate_dataset",
    "generate_instances",
    "protocol_sha256",
    "validate_authorization",
]
