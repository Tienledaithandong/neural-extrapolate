"""Focused tests for the M004 offline audit helpers."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from experiments.phase1a import m004_refine as m4


def test_exact_decoder_margin_and_radius_formulas() -> None:
    weight = np.array([3.0, 4.0])
    row = np.array([1.0, 2.0])
    margin = m4.exact_margin(row, weight, 1.0, 1)
    assert margin == Fraction(12)
    norm_sq, norm_1 = m4.exact_norms(weight)
    assert norm_sq == Fraction(25)
    assert norm_1 == Fraction(7)
    assert float(margin * margin / norm_sq) == 144.0 / 25.0
    assert float(margin / norm_1) == 12.0 / 7.0


def test_exact_decoder_bounds_are_exact_for_affine_box() -> None:
    weight = np.array([1.0, -1.0])
    bounds = m4.exact_decoder_bounds(
        weight,
        0.0,
        np.array([-1.0, 0.0]),
        np.array([1.0, 2.0]),
    )
    assert bounds["exact_lower"] == -3.0
    assert bounds["exact_upper"] == 1.0
    assert bounds["exact_lower_fraction"] == "-3/1"
    assert bounds["exact_upper_fraction"] == "1/1"


def test_census_reconciles_post_visited_and_terminal() -> None:
    n = 10
    exact = np.zeros(n, dtype=bool)
    exact[:8] = True
    valid = np.zeros(n, dtype=bool)
    valid[:3] = True
    post = np.zeros(n, dtype=bool)
    post[:5] = True
    target_visited = np.zeros(n, dtype=bool)
    target_visited[:4] = True
    ctx = {
        "flat_len": n,
        "graph": np.zeros(n, dtype=np.int64),
        "labels": {
            "exact": exact,
            "target_visited": target_visited,
            "target_frontier": np.zeros(n, dtype=bool),
        },
        "valid": valid,
        "post_all": post,
        "strict": post & valid,
        "terminal": post & ~valid,
        "classes": np.array(["V"] * 4 + ["U"] * 6),
    }
    result = m4.census(ctx)  # type: ignore[arg-type]
    assert result["post_t_gt_convergence"] == 5
    assert result["post_strict_target_valid"] == 3
    assert result["post_terminal_targetless"] == 2
    assert result["post_visited"] == 4
    assert result["post_unvisited"] == 1
    assert result["strict_visited"] == 3
    assert result["strict_unvisited"] == 0
    assert result["reconciliation"]["equals_post_census"] is True
    assert result["reconciliation"]["equals_post_strict"] is True


def test_p0_partition_keys_use_phase_class_and_empty_degree() -> None:
    n = 4
    ctx = {
        "valid": np.ones(n, dtype=bool),
        "post_all": np.array([False, False, True, True]),
        "classes": np.array(["V", "U", "V", "V"]),
        "incoming_empty": np.array([True, False, False, True]),
    }
    groups = m4.p0_groups(ctx)  # type: ignore[arg-type]
    assert ("pre", "V", True) in groups
    assert ("pre", "U", False) in groups
    assert ("post", "V", False) in groups
    assert ("post", "V", True) in groups
    assert sum(group.size for group in groups.values()) == n
