"""网关侧校验/修复的纯逻辑测试（不涉及 HTTP）。"""
from __future__ import annotations

import numpy as np
import pytest

from app.experts import EXPERT_MATRICES
from app.verifier import MatVecMeter, verify_group


def _x(i: int, n: int) -> np.ndarray:
    return np.array([0.1 * i - 0.3, 0.2, -0.1, 0.4])


def _group(n: int):
    return [(f"t{i}", _x(i, n).tolist()) for i in range(n)]


def _outputs(items, expert_id: int, bad: int | None, delta: float):
    out = []
    for i, (_, x) in enumerate(items):
        y = EXPERT_MATRICES[expert_id] @ np.asarray(x, dtype=float)
        if i == bad:
            y = y.copy()
            y[0] += delta
        out.append(y.tolist())
    return out


@pytest.mark.parametrize(
    ("n", "bad", "delta"),
    [(n, bad, d) for n in range(1, 7) for bad in range(n)
     for d in (0.5, 1.0, 2.0)],
)
def test_detects_and_repairs_every_bad_row_within_four_matvec(n, bad, delta):
    items = _group(n)
    meter = MatVecMeter()
    fixed, info = verify_group(
        2, items, _outputs(items, 2, bad, delta), meter)

    assert info["bad_index"] == bad
    assert info["bad_token_id"] == f"t{bad}"
    assert info["matvec"] <= 4
    assert meter.count == info["matvec"]
    for (tid, x), y in zip(items, fixed):
        np.testing.assert_allclose(y, EXPERT_MATRICES[2] @ np.asarray(x),
                                   atol=1e-12)


def test_normal_group_costs_exactly_one_matvec_and_keeps_values():
    items = _group(6)
    meter = MatVecMeter()
    fixed, info = verify_group(
        0, items, _outputs(items, 0, None, 0.0), meter)
    assert info["bad_index"] is None and info["matvec"] == 1
    assert meter.count == 1
    np.testing.assert_allclose(
        fixed, _outputs(items, 0, None, 0.0), atol=0)


def test_normal_single_row_group_costs_one():
    items = _group(1)
    meter = MatVecMeter()
    _, info = verify_group(1, items, _outputs(items, 1, None, 0.0), meter)
    assert info["bad_index"] is None and info["matvec"] == 1


def test_matvec_meter_counts_vectors_not_calls():
    meter = MatVecMeter()
    meter.matvec(0, [[0.1, 0.2, 0.3, 0.4]] * 5)
    meter.matvec(0, [[0.1, 0.2, 0.3, 0.4]])
    assert meter.count == 6
