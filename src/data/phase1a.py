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
    if expected is not None and int(expected) != int(protocol["dataset"]["total_graphs"]):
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


def _make_graph(family: str, n: int, target: int, rng: np.random.Generator) -> SparseGraph | None:
    if family == "path":
        return _from_edges(n, [(i, i + 1) for i in range(n - 1)])
    if family == "cycle":
        if n < 3:
            return None
        return _from_edges(n, [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)])
    if family == "tree":
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        return SparseGraph.from_networkx(nx.random_labeled_tree(n, seed=seed))
    if family == "grid":
        size = _grid_size(n, rng)
        if size is None:
            return None
        rows, cols = size
        edges = []
        for row in range(rows):
            for col in range(cols):
                node = row * cols + col
                if col + 1 < cols:
                    edges.append((node, node + 1))
                if row + 1 < rows:
                    edges.append((node, node + cols))
        return _from_edges(n, edges)
    if family == "erdos_renyi":
        p = float(rng.uniform(0.04, 0.22))
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        return SparseGraph.from_networkx(nx.gnp_random_graph(n, p, seed=seed))
    if family == "barabasi_albert":
        m = int(rng.integers(1, min(3, n - 1) + 1))
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        return SparseGraph.from_networkx(nx.barabasi_albert_graph(n, m, seed=seed))
    if family == "watts_strogatz":
        k = int(rng.integers(1, min(3, (n - 1) // 2) + 1)) * 2
        if k >= n:
            return None
        p = float(rng.uniform(0.05, 0.35))
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        return SparseGraph.from_networkx(nx.watts_strogatz_graph(n, k, p, seed=seed))
    if family == "disconnected":
        first = max(2, target + 1)
        second = n - first
        if second < 2:
            return None
        edges = [(i, i + 1) for i in range(first - 1)]
        edges += [(first + i, first + i + 1) for i in range(second - 1)]
        return _from_edges(n, edges)
    if family == "isolated":
        component = n - 1
        if component < 2:
            return None
        return _from_edges(n, [(i, i + 1) for i in range(component - 1)])
    if family == "tie":
        if target < 2 or n < target + 2:
            return None
        edges = [(i, i + 1) for i in range(target)]
        branch = target + 1
        edges += [(0, branch), (branch, 2)]
        for node in range(branch + 1, n):
            edges.append((0, node))
        return _from_edges(n, edges)
    if family == "directed_dag":
        if target > n - 1:
            return None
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
) -> dict[str, Any]:
    split_counts = Counter(item.split for item in instances)
    family_counts = Counter(item.family for item in instances)
    role_counts = Counter(item.role for item in instances)
    unreachable = {
        split: int(sum(1 for item in instances if item.split == split and not run_bfs(item.graph, item.source).reachable.all()))
        for split in SPLIT_NAMES
    }
    return {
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


def generate_instances(protocol: dict[str, Any], *, fixture: bool = False) -> tuple[list[Phase1AInstance], list[dict[str, Any]]]:
    counts = _split_counts(protocol, fixture)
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
) -> DatasetBundle:
    validate_authorization(protocol, protocol_hash, authorization, fixture=fixture)
    if fixture:
        protocol = json.loads(json.dumps(protocol))
        protocol["_fixture"] = True
    instances, rejections = generate_instances(protocol, fixture=fixture)
    inputs, targets = _build_arrays(instances)
    manifest = _manifest(protocol, protocol_hash, instances, inputs, targets, rejections, generated_at)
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
    "derive_seed",
    "generate_dataset",
    "generate_instances",
    "protocol_sha256",
    "validate_authorization",
]
