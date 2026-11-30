"""Deterministic sparse graph generators for the frozen Phase 0 pilot."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from algorithms.graph import SparseGraph


@dataclass(frozen=True)
class PilotInstance:
    """One generated graph with its audit metadata."""

    instance_id: str
    family: str
    params: dict[str, Any]
    graph: SparseGraph
    source: int
    seed: int

    @property
    def structure_hash(self) -> str:
        return self.graph.structure_hash()

    @property
    def instance_hash(self) -> str:
        return self.graph.instance_hash(self.source)


def load_protocol(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        protocol = json.load(handle)
    if not isinstance(protocol, dict) or "pilot" not in protocol:
        raise ValueError("protocol must contain a pilot section")
    return protocol


def _suffix(spec: Mapping[str, Any], index: int) -> str:
    if "sizes" in spec:
        return f"n{spec['sizes'][index]}"
    if "shapes" in spec:
        rows, cols = spec["shapes"][index]
        return f"{rows}x{cols}"
    item = spec["specs"][index]
    if "p" in item:
        return f"n{item['n']}-p{str(item['p']).replace('.', '')}"
    if "m" in item:
        return f"n{item['n']}-m{item['m']}"
    if "k" in item:
        return f"n{item['n']}-k{item['k']}-p{str(item['p']).replace('.', '')}"
    return f"n{item['n']}"


def _finish(
    family: str,
    instance_id: str,
    params: dict[str, Any],
    edges: list[tuple[int, int]],
    num_nodes: int,
    source: int,
    directed: bool,
    rng: np.random.Generator,
    weight_range: Mapping[str, int],
    seed: int,
) -> PilotInstance:
    weights = rng.integers(
        int(weight_range["min"]),
        int(weight_range["max"]) + 1,
        size=len(edges),
    )
    graph = SparseGraph.from_edges(num_nodes, edges, weights, directed=directed)
    return PilotInstance(
        instance_id=instance_id,
        family=family,
        params=params,
        graph=graph,
        source=source,
        seed=seed,
    )


def _from_networkx(
    family: str,
    instance_id: str,
    params: dict[str, Any],
    graph: nx.Graph,
    source: int,
    rng: np.random.Generator,
    weight_range: Mapping[str, int],
    seed: int,
) -> PilotInstance:
    return _finish(
        family=family,
        instance_id=instance_id,
        params=params,
        edges=[(int(u), int(v)) for u, v in graph.edges()],
        num_nodes=graph.number_of_nodes(),
        source=source,
        directed=graph.is_directed(),
        rng=rng,
        weight_range=weight_range,
        seed=seed,
    )


def _build_one(
    family: str,
    spec: Mapping[str, Any],
    index: int,
    ordinal: int,
    master_seed: int,
) -> PilotInstance:
    seed = master_seed + ordinal
    rng = np.random.default_rng(seed)
    suffix = _suffix(spec, index)
    instance_id = f"pilot-{ordinal:03d}-{family}-{suffix}"
    directed = bool(spec.get("directed", False))
    weights = spec["weights"]
    source = 0

    if family in {"path", "cycle", "tree", "disconnected", "isolated"}:
        n = int(spec["sizes"][index])
        params: dict[str, Any] = {"n": n}
        if family == "path":
            edges = [(i, i + 1) for i in range(n - 1)]
        elif family == "cycle":
            edges = [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)]
        elif family == "tree":
            edges = [(int(rng.integers(0, node)), node) for node in range(1, n)]
        elif family == "grid":
            raise AssertionError("grid uses shapes")
        elif family == "disconnected":
            half = n // 2
            edges = [(i, i + 1) for i in range(half - 1)]
            edges += [(half + i, half + i + 1) for i in range(half - 1)]
            params["components"] = 2
        else:
            edges = [(i, i + 1) for i in range(n - 2)]
            params["isolated_nodes"] = [n - 1]
        return _finish(
            family, instance_id, params, edges, n, source, directed, rng, weights, seed
        )

    if family == "grid":
        rows, cols = (int(v) for v in spec["shapes"][index])
        n = rows * cols
        edges = []
        for row in range(rows):
            for col in range(cols):
                node = row * cols + col
                if col + 1 < cols:
                    edges.append((node, node + 1))
                if row + 1 < rows:
                    edges.append((node, node + cols))
        return _finish(
            family,
            instance_id,
            {"rows": rows, "cols": cols},
            edges,
            n,
            source,
            directed,
            rng,
            weights,
            seed,
        )

    if family == "erdos_renyi":
        item = spec["specs"][index]
        n, p = int(item["n"]), float(item["p"])
        nx_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        graph = nx.gnp_random_graph(n, p, seed=nx_seed)
        return _from_networkx(
            family,
            instance_id,
            {"n": n, "p": p, "nx_seed": nx_seed},
            graph,
            source,
            rng,
            weights,
            seed,
        )

    if family == "barabasi_albert":
        item = spec["specs"][index]
        n, m = int(item["n"]), int(item["m"])
        nx_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        graph = nx.barabasi_albert_graph(n, m, seed=nx_seed)
        return _from_networkx(
            family,
            instance_id,
            {"n": n, "m": m, "nx_seed": nx_seed},
            graph,
            source,
            rng,
            weights,
            seed,
        )

    if family == "watts_strogatz":
        item = spec["specs"][index]
        n, k, p = int(item["n"]), int(item["k"]), float(item["p"])
        nx_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        graph = nx.watts_strogatz_graph(n, k, p, seed=nx_seed)
        return _from_networkx(
            family,
            instance_id,
            {"n": n, "k": k, "p": p, "nx_seed": nx_seed},
            graph,
            source,
            rng,
            weights,
            seed,
        )

    if family == "tie":
        n = int(spec["sizes"][index])
        if n == 6:
            edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5)]
        elif n == 8:
            edges = [
                (0, 1), (0, 2), (1, 3), (2, 3), (3, 4),
                (3, 5), (4, 6), (5, 6), (6, 7),
            ]
        else:
            raise ValueError("unsupported tie graph size")
        return _finish(
            family, instance_id, {"n": n}, edges, n, source, directed, rng, weights, seed
        )

    if family == "directed_dag":
        n = int(spec["sizes"][index])
        edges = [(i, i + 1) for i in range(n - 1)]
        edges += [(i, i + 2) for i in range(n - 2)]
        edges.append((0, n - 1))
        return _finish(
            family,
            instance_id,
            {"n": n},
            edges,
            n,
            source,
            True,
            rng,
            weights,
            seed,
        )

    raise ValueError(f"unsupported graph family: {family}")


def generate_pilot_instances(protocol: Mapping[str, Any]) -> list[PilotInstance]:
    pilot = protocol["pilot"]
    master_seed = int(protocol["master_seed"])
    instances: list[PilotInstance] = []
    for spec in pilot["families"]:
        count = len(spec.get("sizes", spec.get("shapes", spec.get("specs", []))))
        for index in range(count):
            instances.append(
                _build_one(str(spec["name"]), spec, index, len(instances), master_seed)
            )
    if len(instances) != int(pilot["expected_instances"]):
        raise ValueError(
            f"generated {len(instances)} instances, expected {pilot['expected_instances']}"
        )
    ids = [item.instance_id for item in instances]
    if len(ids) != len(set(ids)):
        raise ValueError("instance ids must be unique")
    return instances
