"""Expert worker process.

Two independent copies of this app run (one per card/GPU emulation).  Each
process holds at most one resident expert at a time.  The gateway reaches the
workers over HTTP; there is no shared memory between the three processes.
"""
from __future__ import annotations

import os

import numpy as np
from fastapi import FastAPI, HTTPException

from .experts import EXPERT_IDS, expert_output, matrix_snapshot
from .models import ComputeIn, SwapIn

CARD_ID = os.environ.get("CARD_ID", "A")
INITIAL_EXPERT = int(os.environ.get("INITIAL_EXPERT", "0"))
if INITIAL_EXPERT not in EXPERT_IDS:
    raise RuntimeError(f"INITIAL_EXPERT 非法: {INITIAL_EXPERT}")

app = FastAPI(title=f"边缘 MoE 专家进程 - 卡 {CARD_ID}", version="1.0.0")

_state: dict = {"resident": INITIAL_EXPERT, "compute_calls": 0, "swap_calls": 0}


@app.get("/card")
def card_status() -> dict:
    return {
        "card_id": CARD_ID,
        "resident_expert": _state["resident"],
        "compute_calls": _state["compute_calls"],
        "swap_calls": _state["swap_calls"],
        "matrices": matrix_snapshot(),
    }


@app.post("/swap")
def swap_in(body: SwapIn) -> dict:
    """换入一个专家；simulate_failure=True 时模拟一次换入失败。

    失败时驻留专家保持不变、照常计一次换入次数（计数发生在网关侧）。
    """
    if body.expert_id not in EXPERT_IDS:
        raise HTTPException(400, f"未知专家 {body.expert_id}")
    if body.simulate_failure:
        raise HTTPException(
            503,
            f"模拟换入失败：卡 {CARD_ID} 保留原驻留专家 {_state['resident']}",
        )
    previous = _state["resident"]
    _state["resident"] = body.expert_id
    _state["swap_calls"] += 1
    return {
        "card_id": CARD_ID,
        "previous_expert": previous,
        "resident_expert": body.expert_id,
        "ok": True,
    }


@app.post("/compute")
def compute(body: ComputeIn) -> dict:
    """按专家成批实算：一次调用处理一个专家下的多条 token。"""
    if body.expert_id != _state["resident"]:
        raise HTTPException(
            409,
            f"卡 {CARD_ID} 当前驻留专家 {_state['resident']}，"
            f"无法计算专家 {body.expert_id}（需要先换入）",
        )
    outputs = []
    for tid, vec in zip(body.token_ids, body.vectors):
        y = expert_output(body.expert_id, np.asarray(vec, dtype=float))
        outputs.append({"token_id": tid, "output": y.tolist()})
    _state["compute_calls"] += 1
    return {
        "card_id": CARD_ID,
        "expert_id": body.expert_id,
        "batch_size": len(body.token_ids),
        "outputs": outputs,
    }


@app.post("/reset")
def reset() -> dict:
    _state["resident"] = INITIAL_EXPERT
    _state["compute_calls"] = 0
    _state["swap_calls"] = 0
    return {"card_id": CARD_ID, "resident_expert": INITIAL_EXPERT}
