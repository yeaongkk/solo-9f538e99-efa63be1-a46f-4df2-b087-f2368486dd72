"""Pydantic request/response schemas (validation lives only at the API edge)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

CardId = Literal["A", "B"]


class SessionRequest(BaseModel):
    """Initial expert residency.

    Two independent worker processes each resident exactly one expert; the
    third expert starts swapped out.  This call also resets all batch state,
    but deliberately keeps the gateway's isolated (card, expert) pairs: those
    survive until the gateway process restarts.
    """

    card_a_expert: int = Field(..., ge=0, le=2, description="专家初始驻留在卡 A")
    card_b_expert: int = Field(..., ge=0, le=2, description="专家初始驻留在卡 B")

    @model_validator(mode="after")
    def _distinct(self) -> "SessionRequest":
        if self.card_a_expert == self.card_b_expert:
            raise ValueError("两张卡的初始驻留专家必须不同")
        return self


class TokenIn(BaseModel):
    token_id: str = Field(..., min_length=1)
    home_card: CardId
    vector: list[float] = Field(..., description="分量必须落在 [-1, 1]")
    experts: list[int] = Field(..., min_length=2, max_length=2, description="两个不同专家")
    coefficients: list[float] = Field(..., min_length=2, max_length=2)
    error_cap: float = Field(..., gt=0, description="逐分量误差上限（严格为正）")

    @field_validator("vector")
    @classmethod
    def _vector_bounds(cls, v: list[float]) -> list[float]:
        from .experts import DIM_IN

        if len(v) != DIM_IN:
            raise ValueError(f"向量维度必须为 {DIM_IN}")
        if any(x < -1.0 or x > 1.0 for x in v):
            raise ValueError("向量分量必须在 [-1, 1] 内")
        return v

    @field_validator("experts")
    @classmethod
    def _expert_values(cls, v: list[int]) -> list[int]:
        from .experts import EXPERT_IDS

        if any(e not in EXPERT_IDS for e in v):
            raise ValueError(f"专家编号必须属于 {list(EXPERT_IDS)}")
        if v[0] == v[1]:
            raise ValueError("两个专家必须不同")
        return v

    @model_validator(mode="after")
    def _lengths(self) -> "TokenIn":
        if len(self.coefficients) != 2:
            raise ValueError("合成系数必须与专家一一对应（2 个）")
        return self


class BatchRequest(BaseModel):
    swap_limit: int = Field(..., ge=0, description="全批换入次数上限")
    cross_limit: int = Field(..., ge=0, description="跨卡送算条数上限")
    tokens: list[TokenIn] = Field(..., min_length=1, max_length=6)

    @model_validator(mode="after")
    def _unique_ids(self) -> "BatchRequest":
        ids = [t.token_id for t in self.tokens]
        if len(set(ids)) != len(ids):
            raise ValueError("token_id 必须唯一")
        return self


class FaultInjection(BaseModel):
    """错算注入：在 /docs 中选一组专家送算及其中一行。

    执行端收到该 ``(卡, 专家)`` 组合的第一批 compute 时，把选中行输出向量的
    首分量加上 ``delta``（0.5～2），同组其余行保持原值。行可用 1 起算的
    ``row`` 指定，也可用 ``token_id`` 指定（``token_id`` 优先）。
    """

    card: CardId = Field(..., description="故障卡")
    expert_id: int = Field(..., ge=0, le=2, description="故障专家")
    row: int = Field(1, ge=1, description="该组内第几行（1 起算）")
    token_id: Optional[str] = Field(
        default=None,
        description="可选：按 token 选中该组中的一行（优先于 row）",
    )
    delta: float = Field(
        1.0, ge=0.5, le=2.0, description="加到该行输出首分量的偏移量（0.5～2）"
    )

    @field_validator("expert_id")
    @classmethod
    def _expert_ok(cls, v: int) -> int:
        from .experts import EXPERT_IDS

        if v not in EXPERT_IDS:
            raise ValueError(f"专家编号必须属于 {list(EXPERT_IDS)}")
        return v


class OpenBatchRequest(BatchRequest):
    """开批请求；可指定一次换入失败，或注入一行错算。"""

    fail_swap_index: Optional[int] = Field(
        default=None,
        ge=1,
        description="1 起算：让第 N 次换入调用失败；留空表示不注入失败",
    )
    fault: Optional[FaultInjection] = Field(
        default=None,
        description="可选：选一组送算及其中一行，让执行端模拟错算",
    )


class ComputeIn(BaseModel):
    expert_id: int
    token_ids: list[str] = Field(..., min_length=1)
    vectors: list[list[float]] = Field(..., min_length=1)
    fault_row: Optional[int] = Field(
        default=None, ge=1,
        description="本次调用中第几行（1 起算）错算；留空表示不注入",
    )
    fault_delta: float = Field(
        default=1.0, ge=0.5, le=2.0, description="错算行首分量偏移量"
    )

    @model_validator(mode="after")
    def _aligned(self) -> "ComputeIn":
        if len(self.token_ids) != len(self.vectors):
            raise ValueError("token_ids 与 vectors 条数必须一致")
        return self


class SwapIn(BaseModel):
    expert_id: int
    simulate_failure: bool = False
