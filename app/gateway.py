"""Gateway / orchestrator process.

职责
====
* /docs 下指定两张卡的初始驻留专家（两个独立 worker 进程各驻留一个）；
* 接收至多 6 个 token 的批次与双限（全批换入次数、跨卡送算条数）；
* 调用纯函数规划器在双限内求最优批次方案（全交齐优先，其次完整计算优先）；
* 驱动两个 worker 执行：按专家成批实算、加权求和，逐 token 交付；
* 可模拟一次换入失败：照计次数、保留原驻留与已有结果，按剩余额度只重排
  未交付项；
* 每个妥投输出立即可查，带逐分量误差界与批次用量；无解标明未完成。
"""
from __future__ import annotations

import os
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException

from .experts import DIM_IN, DIM_OUT, matrix_snapshot, skip_error_bound
from .models import (
    BatchRequest,
    OpenBatchRequest,
    SessionRequest,
)
from .planner import Action, PlanResult, plan_full, plan_partial, CARD_A, CARD_B

WORKER_URL = {
    "A": os.environ.get("WORKER_A_URL", "http://worker-a:8000"),
    "B": os.environ.get("WORKER_B_URL", "http://worker-b:8000"),
}

app = FastAPI(
    title="边缘 MoE 推理网关（换入/跨卡双限调度）",
    version="1.0.0",
    description=(
        "两个独立专家进程各驻留一个专家，三个内置无偏置线性专家。"
        "在换入次数与跨卡送算条数双限内，优先完整计算尽可能多的 token。"
    ),
)


# --------------------------------------------------------------------------- #
# 进程内批次状态
# --------------------------------------------------------------------------- #
class BatchState:
    def __init__(self) -> None:
        self.reset_session(0, 1)

    def reset_session(self, expert_a: int, expert_b: int) -> None:
        self.residency: dict[str, int] = {"A": expert_a, "B": expert_b}
        self.initial_residency = dict(self.residency)
        self.tokens: dict[str, dict] = {}
        self.order: list[str] = []
        self.results: dict[str, dict] = {}
        self.swap_limit = 0
        self.cross_limit = 0
        self.swaps_used = 0
        self.cross_used = 0
        self.status = "idle"          # idle / running / delivered / infeasible
        self.fail_swap_index: Optional[int] = None
        self.swap_call_count = 0
        self.failure_record: Optional[dict] = None
        self.plan_log: list[dict] = []
        self.execution_log: list[dict] = []
        self.compute_batches: list[dict] = []
        self.last_plan: Optional[PlanResult] = None
        self.replan_count = 0


STATE = BatchState()


# --------------------------------------------------------------------------- #
# Worker 客户端（测试时可 monkeypatch 本模块下的这两个函数）
# --------------------------------------------------------------------------- #
async def worker_swap(card: str, expert_id: int, simulate_failure: bool) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/swap",
            json={"expert_id": expert_id, "simulate_failure": simulate_failure},
        )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)
    return resp.json()


async def worker_compute(card: str, expert_id: int,
                         items: list[tuple[str, list[float]]]) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/compute",
            json={
                "expert_id": expert_id,
                "token_ids": [t for t, _ in items],
                "vectors": [v for _, v in items],
            },
        )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)
    return resp.json()


async def worker_reset(card: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(f"{WORKER_URL[card]}/reset")
    except httpx.HTTPError:
        # 离线测试场景下 worker 不可用时不阻断网关状态重置
        pass


# --------------------------------------------------------------------------- #
# 规划辅助
# --------------------------------------------------------------------------- #
def _token_payloads(token_ids: Optional[list[str]] = None) -> list[dict]:
    ids = token_ids if token_ids is not None else STATE.order
    return [STATE.tokens[t] for t in ids]


def _serialise_plan(plan: PlanResult) -> dict:
    return {
        "feasible": plan.feasible,
        "full_delivery": plan.full_delivery,
        "note": plan.note,
        "swaps_used": plan.swaps_used,
        "cross_used": plan.cross_used,
        "fully_computed_tokens": plan.fully_computed,
        "delivered": plan.delivered,
        "dropped": plan.dropped,
        "skipped": [{"token_id": t, "expert_id": e} for t, e in plan.skipped],
        "actions": [a.__dict__ for a in plan.actions],
    }


def _new_record() -> dict:
    return {
        "output": [0.0] * DIM_OUT,
        "computed_experts": [],
        "skipped_experts": [],
        "skip_bounds": {},
        "status": "pending",
        "fully_computed": False,
        "error_bound": None,
        "_pending": {},
    }


def _stage_compute(token_id: str, expert_id: int) -> None:
    """登记一条待实算贡献的系数（输出由 worker 批量返回后加权）。"""
    tok = STATE.tokens[token_id]
    coef = float(tok["coefficients"][tok["experts"].index(expert_id)])
    rec = STATE.results.setdefault(token_id, _new_record())
    rec["_pending"][expert_id] = coef


def _apply_worker_output(token_id: str, expert_id: int, y: list[float]) -> None:
    rec = STATE.results[token_id]
    coef = rec["_pending"].pop(expert_id)
    rec["output"] = [o + coef * v for o, v in zip(rec["output"], y)]
    if expert_id not in rec["computed_experts"]:
        rec["computed_experts"].append(expert_id)


def _mark_skip(token_id: str, expert_id: int) -> float:
    tok = STATE.tokens[token_id]
    coef = float(tok["coefficients"][tok["experts"].index(expert_id)])
    bound = skip_error_bound(expert_id, coef)
    rec = STATE.results.setdefault(token_id, _new_record())
    if expert_id not in rec["skipped_experts"]:
        rec["skipped_experts"].append(expert_id)
        rec["skip_bounds"][expert_id] = bound
    return bound


def _try_finalise(token_id: str) -> bool:
    """两个专家都已处置（实算/省算）且无挂起实算时定稿。"""
    tok = STATE.tokens[token_id]
    rec = STATE.results.get(token_id)
    if rec is None or rec["status"] == "unfinished":
        return False
    decided = set(rec["computed_experts"]) | set(rec["skipped_experts"])
    if set(tok["experts"]) <= decided and not rec["_pending"]:
        rec["error_bound"] = sum(rec["skip_bounds"].values())
        rec["fully_computed"] = len(rec["skipped_experts"]) == 0
        rec["status"] = "delivered"
        return True
    return False


# --------------------------------------------------------------------------- #
# 执行引擎
# --------------------------------------------------------------------------- #
def _schedule(actions: list[Action], eligible: set[str]) -> list[dict]:
    """把规划动作转成执行步骤，在不改变 swap 顺序的前提下按专家成批。

    规划动作按原序执行时驻留始终正确，因此任何重排都不得让 compute 跨越
    swap。规则（单遍线性扫描）：
      * 连续的 compute 动作若属于同一 (卡,专家) 且中间没有 swap，则合成一批；
      * 遇到 swap：先冲出挂起批次，再输出 swap（硬驻留边界）；
      * drop/skip 为即时动作，输出前先冲出挂起批次。
    """
    steps: list[dict] = []
    pending: Optional[dict] = None  # {"card","expert_id","actions":[...]}

    def flush():
        nonlocal pending
        if pending is not None:
            steps.append({"type": "compute_batch",
                          "card": pending["card"],
                          "expert_id": pending["expert_id"],
                          "actions": pending["actions"]})
            pending = None

    for a in actions:
        if a.token_id not in eligible:
            continue
        if a.kind == "compute":
            if pending is not None and (
                pending["card"] == a.card
                and pending["expert_id"] == a.expert_id
            ):
                pending["actions"].append(a)
            else:
                flush()
                pending = {"card": a.card, "expert_id": a.expert_id,
                           "actions": [a]}
        else:
            flush()
            steps.append({"type": a.kind, "action": a})
    flush()
    return steps


async def _flush_compute(pending: dict) -> None:
    """pending: {(card, expert_id): [(token_id, vector), ...]} 按专家成批实算。"""
    for (card, expert_id), items in sorted(pending.items()):
        data = await worker_compute(card, expert_id, items)
        cross_items = [tid for tid, _ in items
                       if STATE.tokens[tid]["home_card"] != card]
        STATE.cross_used += len(cross_items)
        STATE.compute_batches.append({
            "card": card,
            "expert_id": expert_id,
            "token_ids": [tid for tid, _ in items],
            "batch_size": len(items),
            "cross_token_ids": cross_items,
        })
        STATE.execution_log.append({
            "event": "compute_batch", "card": card, "expert_id": expert_id,
            "batch_size": len(items), "cross_count": len(cross_items),
        })
        for row in data["outputs"]:
            _apply_worker_output(row["token_id"], expert_id, row["output"])
    pending.clear()
    for tid in list(STATE.results.keys()):
        _try_finalise(tid)


async def _run_steps(steps: list[dict], fail_enabled: bool,
                     skip_precomputed: Optional[set[tuple[str, int]]] = None
                     ) -> Optional[str]:
    """执行调度步骤；返回 'failed' 表示发生了模拟换入失败（调用方负责重排）。"""
    skip_precomputed = skip_precomputed or set()
    pending: dict[tuple[str, int], list[tuple[str, list[float]]]] = {}

    for step in steps:
        if step["type"] == "drop":
            a = step["action"]
            rec = STATE.results.setdefault(a.token_id, _new_record())
            rec["status"] = "unfinished"
            rec["output"] = None
            STATE.execution_log.append(
                {"event": "drop", "token_id": a.token_id})
            continue

        if step["type"] == "skip":
            a = step["action"]
            if (a.token_id, a.expert_id) in skip_precomputed:
                continue
            bound = _mark_skip(a.token_id, a.expert_id)
            STATE.execution_log.append({
                "event": "skip", "token_id": a.token_id,
                "expert_id": a.expert_id, "error_bound": bound,
                "cap": STATE.tokens[a.token_id]["error_cap"],
            })
            _try_finalise(a.token_id)
            continue

        if step["type"] == "swap":
            await _flush_compute(pending)
            a = step["action"]
            STATE.swap_call_count += 1
            inject = fail_enabled and STATE.swap_call_count == (
                STATE.fail_swap_index or 1
            )
            if inject:
                # 模拟一次换入失败：照计次数，驻留与已有结果保持不变
                STATE.swaps_used += 1
                STATE.failure_record = {
                    "swap_call": STATE.swap_call_count,
                    "card": a.card,
                    "expert_id": a.expert_id,
                    "resident_kept": STATE.residency[a.card],
                }
                STATE.execution_log.append({
                    "event": "swap_failed", "card": a.card,
                    "expert_id": a.expert_id,
                    "swap_used_after": STATE.swaps_used,
                })
                return "failed"
            await worker_swap(a.card, a.expert_id, False)
            STATE.swaps_used += 1
            STATE.residency[a.card] = a.expert_id
            STATE.execution_log.append({
                "event": "swap_ok", "card": a.card,
                "expert_id": a.expert_id,
                "swap_used_after": STATE.swaps_used,
            })
            continue

        if step["type"] == "compute_batch":
            for a in step["actions"]:
                if (a.token_id, a.expert_id) in skip_precomputed:
                    continue  # 失败前已实算，复用部分和
                vec = STATE.tokens[a.token_id]["vector"]
                _stage_compute(a.token_id, a.expert_id)
                pending.setdefault((step["card"], step["expert_id"]), []).append(
                    (a.token_id, vec)
                )

    await _flush_compute(pending)
    return None


async def _execute(plan: PlanResult, undelivered: list[str],
                   fail_enabled: bool) -> None:
    """按调度步骤执行初始方案；失败则转入按余额重排。"""
    eligible = set(undelivered)
    steps = _schedule(plan.actions, eligible)
    outcome = await _run_steps(steps, fail_enabled)
    if outcome == "failed":
        await _replan_after_failure(eligible)


async def _replan_after_failure(undelivered_set: set[str]) -> None:
    """换入失败后：按剩余额度只重排未交付项，已交付结果原样保留。"""
    STATE.replan_count += 1
    precomputed: dict[str, set[int]] = {}
    pre_skipped: dict[str, set[int]] = {}
    remaining: list[str] = []

    for tid in STATE.order:
        if tid not in undelivered_set:
            continue
        rec = STATE.results.get(tid)
        if rec is not None and rec["status"] == "delivered":
            continue
        if rec is not None and rec["status"] == "unfinished":
            continue
        # 失败前已部分处置（实算/省算）：复用这些专家，不重复送算、不计费；
        # 完全未碰过的 token 两个集合都为空，照常全量规划
        if rec is not None:
            computed = set(rec["computed_experts"])
            skipped = set(rec["skipped_experts"])
            if computed:
                precomputed[tid] = computed
            if skipped:
                pre_skipped[tid] = skipped
        remaining.append(tid)

    swap_left = STATE.swap_limit - STATE.swaps_used
    cross_left = STATE.cross_limit - STATE.cross_used
    plan = plan_partial(
        _token_payloads(remaining), STATE.residency, swap_left, cross_left,
        precomputed=precomputed, pre_skipped=pre_skipped,
    )
    STATE.plan_log.append(
        {"stage": "replan_after_failure", **_serialise_plan(plan)}
    )
    STATE.last_plan = plan

    if not plan.feasible:
        for tid in remaining:
            rec = STATE.results.setdefault(tid, _new_record())
            rec["status"] = "unfinished"
            rec["output"] = None
        STATE.status = "infeasible"
        return

    precomputed_pairs = {
        (tid, e) for tid, exps in precomputed.items() for e in exps
    }
    pre_skipped_pairs = {
        (tid, e) for tid, exps in pre_skipped.items() for e in exps
    }
    steps = _schedule(plan.actions, set(remaining))
    await _run_steps(steps, fail_enabled=False,
                     skip_precomputed=precomputed_pairs | pre_skipped_pairs)

    for tid in remaining:
        rec = STATE.results.get(tid, {})
        if rec.get("status") != "unfinished":
            _try_finalise(tid)

    if all(STATE.results[t]["status"] in ("delivered", "unfinished")
           for t in STATE.order):
        STATE.status = (
            "delivered"
            if all(STATE.results[t]["status"] == "delivered"
                   for t in STATE.order)
            else "infeasible"
        )


# --------------------------------------------------------------------------- #
# HTTP 接口
# --------------------------------------------------------------------------- #
@app.post("/session")
async def create_session(body: SessionRequest) -> dict:
    """指定初始驻留并重置全部状态（含两个 worker 进程）。"""
    await worker_reset("A")
    await worker_reset("B")
    STATE.reset_session(body.card_a_expert, body.card_b_expert)
    return {
        "status": "ok",
        "initial_residency": STATE.initial_residency,
        "expert_matrices": matrix_snapshot(),
        "dim_in": DIM_IN,
        "dim_out": DIM_OUT,
    }


@app.post("/batch/plan")
def dry_run(body: BatchRequest) -> dict:
    """只规划不开批：返回双限内的最优方案与批次用量，不产生副作用。"""
    plan = plan_full(
        [t.model_dump() for t in body.tokens],
        STATE.initial_residency,
        body.swap_limit,
        body.cross_limit,
    )
    return _serialise_plan(plan)


@app.post("/batch/open")
async def open_batch(body: OpenBatchRequest) -> dict:
    """开批：双限内能交齐才执行；否则 409 标明未完成，不动 worker。"""
    payloads = [t.model_dump() for t in body.tokens]
    plan = plan_full(payloads, STATE.initial_residency,
                     body.swap_limit, body.cross_limit)
    if not plan.feasible:
        # 同时给出部分最优解，说明最多能交付多少
        partial = plan_partial(payloads, STATE.initial_residency,
                               body.swap_limit, body.cross_limit)
        STATE.status = "infeasible"
        STATE.last_plan = partial
        STATE.plan_log = [{"stage": "open_rejected", **_serialise_plan(partial)}]
        raise HTTPException(409, detail={
            "message": "双限内无法交齐全部 token，不开批",
            "best_partial": _serialise_plan(partial),
        })

    STATE.reset_session(STATE.initial_residency["A"],
                        STATE.initial_residency["B"])
    STATE.tokens = {t.token_id: t.model_dump() for t in body.tokens}
    STATE.order = [t.token_id for t in body.tokens]
    STATE.results = {}
    STATE.swap_limit = body.swap_limit
    STATE.cross_limit = body.cross_limit
    STATE.fail_swap_index = body.fail_swap_index
    STATE.status = "running"
    STATE.plan_log = [{"stage": "initial", **_serialise_plan(plan)}]
    STATE.last_plan = plan

    # 新批次从初始驻留开始：同步重置两个 worker 进程
    await worker_reset("A")
    await worker_reset("B")
    STATE.residency = dict(STATE.initial_residency)

    await _execute(plan, list(STATE.order),
                   fail_enabled=body.fail_swap_index is not None)

    if STATE.status == "running":
        delivered = sum(
            1 for t in STATE.order
            if STATE.results.get(t, {}).get("status") == "delivered"
        )
        STATE.status = "delivered" if delivered == len(STATE.order) else "infeasible"
    return batch_status()


@app.get("/batch")
def batch_status() -> dict:
    return {
        "status": STATE.status,
        "initial_residency": STATE.initial_residency,
        "residency_now": STATE.residency,
        "limits": {"swap": STATE.swap_limit, "cross": STATE.cross_limit},
        "usage": {
            "swaps_used": STATE.swaps_used,
            "cross_used": STATE.cross_used,
            "swap_remaining": STATE.swap_limit - STATE.swaps_used,
            "cross_remaining": STATE.cross_limit - STATE.cross_used,
            "compute_batches": STATE.compute_batches,
            "replan_count": STATE.replan_count,
        },
        "failure": STATE.failure_record,
        "plan_log": STATE.plan_log,
        "execution_log": STATE.execution_log,
        "tokens": [token_status(t) for t in STATE.order],
    }


@app.get("/tokens/{token_id}")
def token_status(token_id: str) -> dict:
    if token_id not in STATE.tokens:
        raise HTTPException(404, f"未知 token {token_id}")
    tok = STATE.tokens[token_id]
    rec = STATE.results.get(token_id)
    base = {
        "token_id": token_id,
        "home_card": tok["home_card"],
        "experts": tok["experts"],
        "coefficients": tok["coefficients"],
        "error_cap": tok["error_cap"],
    }
    if rec is None:
        return {**base, "status": "pending"}
    return {
        **base,
        "status": rec.get("status", "pending"),
        "output": rec.get("output"),
        "fully_computed": rec.get("fully_computed"),
        "computed_experts": rec.get("computed_experts", []),
        "skipped_experts": rec.get("skipped_experts", []),
        "skip_error_bounds": rec.get("skip_bounds", {}),
        "error_bound": rec.get("error_bound"),
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "residency": STATE.residency}
