"""Three built-in bias-free linear experts shared by every process.

An expert is a fixed matrix W_e (no bias).  Its only operation is the linear
map ``y = x @ W_e.T``.  Matrices are generated once with a fixed seed so the
two worker processes and the gateway always see identical data without having
to sync anything at runtime.
"""
from __future__ import annotations

import numpy as np

DIM_IN = 4
DIM_OUT = 3
EXPERT_IDS = (0, 1, 2)

# Deterministic, matrix entries in roughly [-0.8, 0.8].
_RNG = np.random.default_rng(20261128)
EXPERT_MATRICES: dict[int, np.ndarray] = {
    e: _RNG.uniform(-0.8, 0.8, size=(DIM_OUT, DIM_IN)) for e in EXPERT_IDS
}


def expert_output(expert_id: int, x: np.ndarray) -> np.ndarray:
    """Apply a single bias-free linear expert to one input vector."""
    if expert_id not in EXPERT_MATRICES:
        raise KeyError(f"unknown expert {expert_id}")
    x = np.asarray(x, dtype=float)
    return EXPERT_MATRICES[expert_id] @ x


def max_abs_row_sum(expert_id: int) -> float:
    """Maximum absolute row sum of the expert matrix.

    For a skipped expert whose contribution is ``c_e * (W_e x)``, the
    per-component worst-case bound given ``|x_i| <= 1`` is

        |c_e| * max_j sum_i |W_e[j, i]|   =   |c_e| * max-abs-row-sum(W_e).
    """
    if expert_id not in EXPERT_MATRICES:
        raise KeyError(f"unknown expert {expert_id}")
    return float(np.abs(EXPERT_MATRICES[expert_id]).sum(axis=1).max())


def skip_error_bound(expert_id: int, coef: float) -> float:
    return abs(float(coef)) * max_abs_row_sum(expert_id)


def matrix_snapshot() -> dict[int, list[list[float]]]:
    return {e: W.tolist() for e, W in EXPERT_MATRICES.items()}
