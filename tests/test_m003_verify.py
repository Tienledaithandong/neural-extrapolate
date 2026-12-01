
"""Focused offline checks for the M003 Jacobian and interval bounds."""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.phase1a.m003_verify import (
    exact_affine_bounds,
    gate_values,
    interval_affine,
    one_step_jacobian,
)


def _weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    return {
        "gru.weight_ih_l0": rng.normal(0.0, 0.3, size=(192, 67)),
        "gru.weight_hh_l0": rng.normal(0.0, 0.3, size=(192, 64)),
        "gru.bias_ih_l0": rng.normal(0.0, 0.1, size=192),
        "gru.bias_hh_l0": rng.normal(0.0, 0.1, size=192),
    }


def test_jacobian_matches_finite_difference() -> None:
    weights = _weights()
    rng = np.random.default_rng(11)
    features = rng.normal(0.0, 0.5, size=3)
    aggregate = rng.normal(0.0, 0.5, size=64)
    hidden = rng.normal(0.0, 0.5, size=64)
    analytic = one_step_jacobian(features, aggregate, hidden, weights)

    def update(value: np.ndarray) -> np.ndarray:
        return gate_values(features[None, :], aggregate[None, :], value[None, :], weights)[3].ravel()

    fd = np.empty((64, 64), dtype=np.float64)
    step = 1e-6
    for column in range(64):
        delta = np.zeros(64)
        delta[column] = step
        fd[:, column] = (update(hidden + delta) - update(hidden - delta)) / (2.0 * step)
    assert np.max(np.abs(fd - analytic)) < 1e-7


def test_exact_affine_bounds_and_interval_affine_agree() -> None:
    weight = np.array([1.5, -2.0], dtype=np.float64)
    bias = np.array([0.25], dtype=np.float64)
    lo = np.array([-1.0, -0.5])
    hi = np.array([2.0, 3.0])
    lower, upper = exact_affine_bounds(weight, bias, lo, hi)
    ilo, ihi = interval_affine(weight, bias, lo, hi)
    assert float(lower) == ilo[0]
    assert float(upper) == ihi[0]
    assert lower == Fraction(1, 1) * Fraction.from_float(-1.5) + Fraction.from_float(-6.0) + Fraction.from_float(0.25)


def test_exact_affine_bounds_contain_endpoints() -> None:
    rng = np.random.default_rng(5)
    weight = rng.normal(size=8)
    bias = rng.normal(size=1)
    lo = rng.normal(size=8) - 1.0
    hi = lo + rng.random(8) + 0.1
    lower, upper = exact_affine_bounds(weight, bias, lo, hi)
    for point in (lo, hi, (lo + hi) / 2.0):
        value = float(point @ weight + bias[0])
        assert float(lower) <= value <= float(upper)
