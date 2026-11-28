"""Gateway-side verification and repair of one compute group.

故障模型
========
执行端（worker）在选中 ``(卡, 专家)`` 组合的一批送算中，最多让一行出错：
该行输出的首分量被加上 ``delta``（0.5～2）。其余行保持原值。

校验只看三样东西：网关送出的输入向量、专家矩阵、worker 返回的输出向量。
因此这里不依赖任何「故障注入参数」，只做数学上的复核：

1. **整组校验（1 次矩阵乘向量）**
   专家是线性的，所以 ``W · Σx_i == Σy_i``。把整组输入相加成 *一个* 向量，
   与整组输出之和比较即可。正常组到此结束，成本固定为 1。
2. **二分定位坏行（至多 ⌈log2 n⌉ 次）**
   组内至多一行错算，故「子组和」同样满足线性关系：把候选区间对半，复核
   其中一半的和，不一致则坏行在这一半，否则在另一半。每次都是一次矩阵乘
   向量（子组和是单条向量）。
3. **修复（0 次）**
   若二分过程中复核过单行候选，那次 ``W x_i`` 就是原实算精度，直接复用；
   否则用整组残差反解：``r = Σy - W·Σx`` 恰好等于坏行自身的偏差（好行两两
   抵消），于是 ``W·x_bad = y_bad - r``。

于是故障组「校验 + 修复」最多 1 + ⌈log2 n⌉ 次；本系统每组至多 6 行，
最坏 1 + 3 = 4 次，满足上限。好行一律沿用 worker 返回值，整组核过之后才
允许把贡献计入 token 结果。
计数规则：``MatVecMeter.matvec`` 把一组向量合并成一次矩阵乘法，但按
**向量条数**计费（与题面「合并运算按向量数计」一致）。
"""
from __future__ import annotations

import numpy as np

from .experts import EXPERT_MATRICES

# 浮点求和顺序差异远小于该阈值；注入的 0.5～2 偏移远大于它。
_CHECK_ATOL = 1e-9
MAX_REPAIR_MATVEC = 4


class MatVecMeter:
    """网关侧矩阵乘向量计费器（合并调用按向量条数计）。"""

    def __init__(self) -> None:
        self.count = 0

    def matvec(self, expert_id: int,
               vectors: list[list[float]] | list[np.ndarray]) -> list[np.ndarray]:
        if len(vectors) == 0:
            return []
        W = EXPERT_MATRICES[expert_id]
        X = np.asarray(vectors, dtype=float)
        if X.ndim == 1:                     # 单条向量
            X = X.reshape(1, -1)
        # 一次矩阵乘法处理整组向量，但按向量条数计费
        self.count += X.shape[0]
        return [np.asarray(v, dtype=float) for v in (W @ X.T).T]


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.allclose(a, b, rtol=0.0, atol=_CHECK_ATOL))


def verify_group(
    expert_id: int,
    items: list[tuple[str, list[float]]],
    returned: list[list[float]],
    meter: MatVecMeter,
) -> tuple[list[list[float]], dict]:
    """校验一个 compute 组；返回 (定稿输出, 组信息)。

    ``items``    网关实际送算的 ``(token_id, vector)``，顺序与 ``returned`` 对齐。
    ``returned`` worker 返回的输出向量。
    ``meter``    计费器，本次调用期间累计。

    组信息字段：
      * ``matvec``: 本组网关矩阵乘向量次数；
      * ``bad_index``: 坏行下标（0 起算），正常组为 ``None``；
      * ``bad_token_id``: 坏行 token，正常组为 ``None``；
      * ``residual``: 整组偏差向量（仅故障组），可用于审计。
    """
    if not items:
        return [], {"matvec": 0, "bad_index": None, "bad_token_id": None,
                    "residual": None}
    assert len(items) == len(returned), "送算与返回行数必须一致"

    before = meter.count
    xs = [np.asarray(x, dtype=float) for _, x in items]
    ys = [np.asarray(y, dtype=float) for y in returned]

    # 1) 整组和校验：成本 1 次矩阵乘向量，正常组到此结束
    expected_sum = meter.matvec(expert_id, [np.sum(np.stack(xs), axis=0)])[0]
    if _close(np.sum(np.stack(ys), axis=0), expected_sum):
        return [y.tolist() for y in ys], {
            "matvec": meter.count - before,
            "bad_index": None,
            "bad_token_id": None,
            "residual": None,
        }

    residual = np.sum(np.stack(ys), axis=0) - expected_sum

    # 2) 二分定位坏行（不超过⌈log2 n⌉ 次矩阵乘向量）
    single_cache: dict[int, np.ndarray] = {}
    if len(items) == 1:
        single_cache[0] = expected_sum        # 整组和即该行，已算出
    lo, hi = 0, len(items)                # 坏行候选区间 [lo, hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        sub_x = np.sum(np.stack(xs[lo:mid]), axis=0)
        expected = meter.matvec(expert_id, [sub_x])[0]
        if mid - lo == 1:
            single_cache[lo] = expected
        if not _close(np.sum(np.stack(ys[lo:mid]), axis=0), expected):
            hi = mid                      # 坏行在左半
        else:
            lo = mid                      # 坏行在右半
    bad_index = lo

    # 3) 修复（0 次额外矩阵乘向量）：优先用已算出的单行结果，
    #    否则用残差反解（残差只来自坏行）
    repaired = [y.copy() for y in ys]
    if bad_index in single_cache:
        repaired[bad_index] = single_cache[bad_index]
    else:
        repaired[bad_index] = ys[bad_index] - residual

    cost = meter.count - before
    if cost > MAX_REPAIR_MATVEC:          # 设计上不可达（组大小 <= 6）
        raise RuntimeError(
            f"故障组校验成本 {cost} 超过上限 {MAX_REPAIR_MATVEC}"
        )

    return [y.tolist() for y in repaired], {
        "matvec": cost,
        "bad_index": bad_index,
        "bad_token_id": items[bad_index][0],
        "residual": residual.tolist(),
    }
