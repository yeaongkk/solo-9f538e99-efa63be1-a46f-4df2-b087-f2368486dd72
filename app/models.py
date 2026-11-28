"""Pydantic request/response schemas (validation lives only at the API edge)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

CardId = Literal["A", "B"]


class SessionRequest(BaseModel):
    """Initial expert residency.

    Two independent worker processes each resident exactly one expert; the
    third expert starts swapped out.  This call also resets all batch state.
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


class OpenBatchRequest(BatchRequest):
    """开批请求；可指定第几次换入注入一次失败（仅模拟一次）。"""

    fail_swap_index: Optional[int] = Field(
        default=None,
        ge=1,
        description="1 起算：让第 N 次换入调用失败；留空表示不注入失败",
    )


class ComputeIn(BaseModel):
    expert_id: int
    token_ids: list[str] = Field(..., min_length=1)
    vectors: list[list[float]] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _aligned(self) -> "ComputeIn":
        if len(self.token_ids) != len(self.vectors):
            raise ValueError("token_ids 与 vectors 条数必须一致")
        return self


class SwapIn(BaseModel):
    expert_id: int
    simulate_failure: bool = False
