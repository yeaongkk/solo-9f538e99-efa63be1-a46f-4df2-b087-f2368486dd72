"""Gateway / orchestrator process.

职责
====
* /docs 下指定两张卡的初始驻留专家（两个独立 worker 进程各驻留一个）；
* 接收至多 6 个 token 的批次与双限（全批换入次数、跨卡送算条数）；
* 调用纯函数规划器在双限内求最优批次方案（全交齐优先，其次完整计算优先）；
* 驱动两个 worker 执行：按专家成批实算、加权求和，逐 token 交付；
* 可模拟一次换入失败：照计次数、保留原驻留与已有结果，按剩余额度只重排
  未交付项；
* 可注入一行错算：每次 compute 返回后只用「送算向量 + 专家矩阵 + 返回值」
  复核整组，定位并修复坏行，隔离出错的 (卡, 专家) 组合直到进程重启；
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
    FaultInjection,
    OpenBatchRequest,
    SessionRequest,
)
from .planner import Action, PlanResult, plan_full, plan_partial
from .verifier import MatVecMeter, verify_group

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
# 已隔离的 (卡, 专家) 组合：进程级、跨批次、直到网关重启才清除。
ISOLATED: dict[tuple[str, int], dict] = {}
# 网关进程内的开批序号（用于标注隔离发生在第几批）。
BATCH_SEQ = 0
# 当前待注入的故障（执行端在命中的第一个 (卡,专家) 批次里做一次错算）。
FAULT: Optional[FaultInjection] = None
FAULT_STATUS: Optional[dict] = None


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
        # 本批校验/修复统计
        self.matvec_count = 0
        self.bad_row: Optional[dict] = None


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
                         items: list[tuple[str, list[float]]],
                         fault_row: Optional[int] = None,
                         fault_delta: float = 1.0) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{WORKER_URL[card]}/compute",
            json={
                "expert_id": expert_id,
                "token_ids": [t for t, _ in items],
                "vectors": [v for _, v in items],
                "fault_row": fault_row,
                "fault_delta": fault_delta,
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


async def _flush_compute(pending: dict, meter: MatVecMeter) -> bool:
    """pending: {(card, expert_id): [(token_id, vector), ...]} 按专家成批实算。

    按规划顺序逐组送算，每次 worker 返回后先在网关复核整组（送算向量 +
    专家矩阵 + 返回值）：正常组只做 1 次矩阵乘向量；发现坏行则定位并修复，
    整组核过之后才把贡献计入 token 结果。

    返回 ``True`` 表示某个组发现了坏行（该组已修复并隔离组合）；此时后续
    尚未送出的组一律不送，其暂存贡献撤销，交由调用方按隔离集合重排。
    """
    global FAULT, FAULT_STATUS
    keys = list(pending.keys())           # 插入顺序即规划执行顺序
    bad_any = False
    for pos, key in enumerate(keys):
        card, expert_id = key
        items = pending[key]
        # 故障注入：在命中的第一个满足条件的 (卡,专家) 批次里错算一行
        fault_row = None
        fault_delta = 1.0
        if FAULT is not None and (card, expert_id) == (FAULT.card, FAULT.expert_id):
            target = FAULT.token_id
            if target is not None:
                # 指定 token：只有该 token 在本组时才注入
                for idx, (tid, _) in enumerate(items, start=1):
                    if tid == target:
                        fault_row = idx
                        break
            elif len(items) >= FAULT.row:
                # 未指定 token：要求本组至少有第 row 行，避免静默改行
                fault_row = FAULT.row
            if fault_row is not None:
                fault_delta = FAULT.delta
                FAULT = None

        data = await worker_compute(card, expert_id, items,
                                    fault_row=fault_row,
                                    fault_delta=fault_delta)
        if fault_row is not None and FAULT_STATUS is not None:
            FAULT_STATUS.update(
                state="injected", card=card, expert_id=expert_id,
                token_id=items[fault_row - 1][0], row=fault_row,
                delta=fault_delta, batch_token_ids=[t for t, _ in items],
            )
        returned = [row["output"] for row in data["outputs"]]
        outputs, info = verify_group(expert_id, items, returned, meter)
        STATE.matvec_count = meter.count

        cross_items = [tid for tid, _ in items
                       if STATE.tokens[tid]["home_card"] != card]
        STATE.cross_used += len(cross_items)
        STATE.compute_batches.append({
            "card": card,
            "expert_id": expert_id,
            "token_ids": [tid for tid, _ in items],
            "batch_size": len(items),
            "cross_token_ids": cross_items,
            "gateway_matvec": info["matvec"],
            "bad_row": info["bad_token_id"],
        })
        STATE.execution_log.append({
            "event": "compute_batch", "card": card, "expert_id": expert_id,
            "batch_size": len(items), "cross_count": len(cross_items),
            "gateway_matvec": info["matvec"],
            "fault_injected_row": fault_row,
            "bad_row": info["bad_token_id"],
        })
        if info["bad_token_id"] is not None:
            # 本组修复后照常计入；后续组不再送出，撤销暂存避免 token 挂起
            for (tid, _), y in zip(items, outputs):
                _apply_worker_output(tid, expert_id, y)
            _record_bad_row(card, expert_id, info, items)
            bad_any = True
            for later_key in keys[pos + 1:]:
                later_expert = later_key[1]
                for tid, _ in pending[later_key]:
                    rec = STATE.results.get(tid)
                    if rec is not None:
                        rec["_pending"].pop(later_expert, None)
            break
        for (tid, _), y in zip(items, outputs):
            _apply_worker_output(tid, expert_id, y)
    pending.clear()
    for tid in list(STATE.results.keys()):
        _try_finalise(tid)
    return bad_any


def _record_bad_row(card: str, expert_id: int, finding: dict,
                    items: list[tuple[str, list[float]]]) -> None:
    """登记坏行并隔离 (卡, 专家) 组合，直到网关重启。"""
    global ISOLATED
    token_id = finding["bad_token_id"]
    entry = {
        "card": card,
        "expert_id": expert_id,
        "token_id": token_id,
        "bad_index": finding["bad_index"],
        "group_size": len(items),
        "residual": finding["residual"],
        "gateway_matvec": finding["matvec"],
        "isolated_at_batch": BATCH_SEQ,
    }
    if STATE.bad_row is None:
        STATE.bad_row = entry
    elif STATE.bad_row.get("token_id") != token_id:
        # 一批至多修一次错误组合；若再次发现另属异常，也记录下来
        STATE.bad_row.setdefault("additional", []).append(entry)
    ISOLATED.setdefault((card, expert_id), entry)
    STATE.execution_log.append({
        "event": "isolate_pair", "card": card, "expert_id": expert_id,
        "token_id": token_id, "reason": "校验发现该组一行错算，已按原实算精度修复",
    })


async def _run_steps(steps: list[dict], fail_enabled: bool,
                     meter: MatVecMeter,
                     skip_precomputed: Optional[set[tuple[str, int]]] = None
                     ) -> Optional[str]:
    """执行调度步骤。

    返回 ``'failed'``：模拟换入失败，调用方按余额重排；
    返回 ``'bad_row'``：发现并修复了一行错算、隔离了该组合，调用方须按
    隔离集合重排剩余 token；
    返回 ``None``：全部步骤正常执行完。
    """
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
            if await _flush_compute(pending, meter):
                return "bad_row"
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
            if (step["card"], step["expert_id"]) in ISOLATED:
                # 隔离组合绝不再送算；重排后不应再有这类动作
                raise HTTPException(
                    500, f"隔离组合 {(step['card'], step['expert_id'])} 仍在调度中"
                )
            for a in step["actions"]:
                if (a.token_id, a.expert_id) in skip_precomputed:
                    continue  # 失败前已实算，复用部分和
                vec = STATE.tokens[a.token_id]["vector"]
                _stage_compute(a.token_id, a.expert_id)
                pending.setdefault((step["card"], step["expert_id"]), []).append(
                    (a.token_id, vec)
                )

    if await _flush_compute(pending, meter):
        return "bad_row"
    return None


async def _execute(plan: PlanResult, undelivered: list[str],
                   fail_enabled: bool, meter: MatVecMeter) -> Optional[str]:
    """按调度步骤执行初始方案；失败/坏行则转入按余额重排。"""
    eligible = set(undelivered)
    steps = _schedule(plan.actions, eligible)
    outcome = await _run_steps(steps, fail_enabled, meter)
    if outcome == "failed":
        return await _replan_after_failure(eligible, meter)
    if outcome == "bad_row":
        return await _replan_after_isolation(eligible, meter)
    return None


def _replan_inputs(undelivered_set: set[str]) -> tuple[
        list[str], dict[str, set[int]], dict[str, set[int]]]:
    """汇总待重排 token、失败前已实算/已省的专家（复用、不计费）。"""
    precomputed: dict[str, set[int]] = {}
    pre_skipped: dict[str, set[int]] = {}
    remaining: list[str] = []
    for tid in STATE.order:
        if tid not in undelivered_set:
            continue
        rec = STATE.results.get(tid)
        if rec is not None and rec["status"] in ("delivered", "unfinished"):
            continue
        if rec is not None:
            computed = set(rec["computed_experts"])
            skipped = set(rec["skipped_experts"])
            # 已整组校验并定稿的部分和（含坏行修复值）可安全复用、不计费
            if computed:
                precomputed[tid] = computed
            if skipped:
                pre_skipped[tid] = skipped
        remaining.append(tid)
    return remaining, precomputed, pre_skipped


def _pairs(pre: dict[str, set[int]]) -> set[tuple[str, int]]:
    return {(tid, e) for tid, exps in pre.items() for e in exps}


def _finalise_status(remaining: list[str]) -> None:
    for tid in STATE.order:
        rec = STATE.results.get(tid)
        if rec is not None and rec["status"] != "unfinished":
            _try_finalise(tid)
    if all(STATE.results.get(t, {}).get("status") in ("delivered", "unfinished")
           for t in STATE.order):
        STATE.status = (
            "delivered"
            if all(STATE.results[t]["status"] == "delivered"
                   for t in STATE.order)
            else "infeasible"
        )


async def _replan_after_failure(undelivered_set: set[str],
                                meter: MatVecMeter) -> Optional[str]:
    """换入失败后：按剩余额度只重排未交付项，已交付结果原样保留。"""
    return await _replan(undelivered_set, meter, stage="replan_after_failure")


async def _replan_after_isolation(undelivered_set: set[str],
                                  meter: MatVecMeter) -> Optional[str]:
    """坏行修复、组合隔离后：按剩余双限重排所有未完成 token。

    隔离集合在进程内持续生效，重排、后续新批、再失败重排都会避开该组合。
    重排沿用原误差上限与双额度：已用额度照扣，省算仍按原 error_cap 判定。

    坏行所在组已经整组核验、坏行已按原实算精度修复，因此该组的
    ``computed_experts`` 可以安全复用（否则坏行 token 反而会因组合被隔离
    而无法交付）。隔离只约束后续送算。
    """
    return await _replan(undelivered_set, meter, stage="replan_after_isolation")


async def _replan(undelivered_set: set[str], meter: MatVecMeter,
                  stage: str) -> Optional[str]:
    """按余额重排未交付项；沿用原双额度与误差上限，并避开隔离组合。"""
    STATE.replan_count += 1
    remaining, precomputed, pre_skipped = _replan_inputs(undelivered_set)

    swap_left = STATE.swap_limit - STATE.swaps_used
    cross_left = STATE.cross_limit - STATE.cross_used
    plan = plan_partial(
        _token_payloads(remaining), STATE.residency, swap_left, cross_left,
        precomputed=precomputed, pre_skipped=pre_skipped,
        isolated=set(ISOLATED),
    )
    STATE.plan_log.append({"stage": stage, **_serialise_plan(plan)})
    STATE.last_plan = plan

    if not plan.feasible:
        for tid in remaining:
            rec = STATE.results.setdefault(tid, _new_record())
            rec["status"] = "unfinished"
            rec["output"] = None
        STATE.status = "infeasible"
        return None

    steps = _schedule(plan.actions, set(remaining))
    outcome = await _run_steps(
        steps, fail_enabled=False, meter=meter,
        skip_precomputed=_pairs(precomputed) | _pairs(pre_skipped),
    )
    if outcome == "bad_row":
        # 理论上每批至多一行错算；若重排又命中另一组，继续按隔离集合收敛
        return await _replan_after_isolation(set(remaining), meter)

    _finalise_status(remaining)
    return None


# --------------------------------------------------------------------------- #
# HTTP 接口
# --------------------------------------------------------------------------- #
@app.post("/session")
async def create_session(body: SessionRequest) -> dict:
    """指定初始驻留并重置全部状态（含两个 worker 进程）。

    注意：已隔离的 ``(卡, 专家)`` 组合属于网关进程生命周期，``/session``
    不会清除；只有重启网关才恢复。
    """
    await worker_reset("A")
    await worker_reset("B")
    STATE.reset_session(body.card_a_expert, body.card_b_expert)
    return {
        "status": "ok",
        "initial_residency": STATE.initial_residency,
        "expert_matrices": matrix_snapshot(),
        "dim_in": DIM_IN,
        "dim_out": DIM_OUT,
        "isolated": _isolated_view(),
    }


@app.post("/batch/plan")
def dry_run(body: BatchRequest) -> dict:
    """只规划不开批：返回双限内的最优方案与批次用量，不产生副作用。

    规划同样避开已隔离组合，报告里的 ``isolated`` 一并给出。
    """
    plan = plan_full(
        [t.model_dump() for t in body.tokens],
        STATE.initial_residency,
        body.swap_limit,
        body.cross_limit,
        isolated=set(ISOLATED),
    )
    return {**_serialise_plan(plan), "isolated": _isolated_view()}


@app.post("/batch/open")
async def open_batch(body: OpenBatchRequest) -> dict:
    """开批：双限内能交齐才执行；否则 409 标明未完成，不动 worker。

    规划回避已隔离的 ``(卡, 专家)`` 组合；可注入一次换入失败或一行错算。
    """
    global FAULT, FAULT_STATUS, BATCH_SEQ
    payloads = [t.model_dump() for t in body.tokens]
    plan = plan_full(payloads, STATE.initial_residency,
                     body.swap_limit, body.cross_limit,
                     isolated=set(ISOLATED))
    if not plan.feasible:
        # 同时给出部分最优解，说明最多能交付多少
        partial = plan_partial(payloads, STATE.initial_residency,
                               body.swap_limit, body.cross_limit,
                               isolated=set(ISOLATED))
        STATE.status = "infeasible"
        STATE.last_plan = partial
        STATE.plan_log = [{"stage": "open_rejected", **_serialise_plan(partial)}]
        raise HTTPException(409, detail={
            "message": "双限内无法交齐全部 token（已避开隔离组合），不开批",
            "best_partial": _serialise_plan(partial),
            "isolated": _isolated_view(),
        })

    STATE.reset_session(STATE.initial_residency["A"],
                        STATE.initial_residency["B"])
    BATCH_SEQ += 1
    STATE.tokens = {t.token_id: t.model_dump() for t in body.tokens}
    STATE.order = [t.token_id for t in body.tokens]
    STATE.results = {}
    STATE.swap_limit = body.swap_limit
    STATE.cross_limit = body.cross_limit
    STATE.fail_swap_index = body.fail_swap_index
    STATE.status = "running"
    STATE.plan_log = [{"stage": "initial", **_serialise_plan(plan)}]
    STATE.last_plan = plan
    FAULT = body.fault
    FAULT_STATUS = (
        {"state": "pending", "requested_card": body.fault.card,
         "requested_expert_id": body.fault.expert_id,
         "requested_row": body.fault.row,
         "requested_token_id": body.fault.token_id,
         "delta": body.fault.delta}
        if body.fault is not None else None
    )
    if FAULT is not None and (FAULT.card, FAULT.expert_id) in ISOLATED:
        FAULT = None
        FAULT_STATUS.update(
            state="rejected",
            reason="目标组合已隔离，故障不会送到执行端",
        )

    # 新批次从初始驻留开始：同步重置两个 worker 进程
    await worker_reset("A")
    await worker_reset("B")
    STATE.residency = dict(STATE.initial_residency)

    meter = MatVecMeter()
    await _execute(plan, list(STATE.order),
                   fail_enabled=body.fail_swap_index is not None,
                   meter=meter)
    # 若整批执行完毕仍未命中目标组合，标记故障未触发（下批不再保留）
    if FAULT is not None:
        FAULT = None
        if FAULT_STATUS is not None and FAULT_STATUS.get("state") == "pending":
            FAULT_STATUS.update(
                state="not_triggered",
                reason="本批未向该组合送算，故障未触发",
            )

    if STATE.status == "running":
        delivered = sum(
            1 for t in STATE.order
            if STATE.results.get(t, {}).get("status") == "delivered"
        )
        STATE.status = "delivered" if delivered == len(STATE.order) else "infeasible"
    return batch_status()


def _isolated_view() -> list[dict]:
    return [
        {"card": card, "expert_id": expert_id,
         "token_id": info.get("token_id"),
         "isolated_at_batch": info.get("isolated_at_batch")}
        for (card, expert_id), info in ISOLATED.items()
    ]


def fault_view() -> Optional[dict]:
    """本批故障注入的执行情况（请求了什么、是否真的送到执行端）。"""
    return FAULT_STATUS


@app.get("/batch")
def batch_status() -> dict:
    bad = STATE.bad_row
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
            "gateway_matvec_total": STATE.matvec_count,
        },
        "failure": STATE.failure_record,
        # 坏行 token/隔离组合/每组网关矩阵乘向量次数
        "bad_row": bad,
        "fault": fault_view(),
        "isolated": _isolated_view(),
        "matvec_by_group": [
            {
                "seq": i,
                "card": b["card"],
                "expert_id": b["expert_id"],
                "batch_size": b["batch_size"],
                "token_ids": b["token_ids"],
                "gateway_matvec": b["gateway_matvec"],
                "bad_row": b["bad_row"],
            }
            for i, b in enumerate(STATE.compute_batches)
        ],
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
    return {"status": "ok", "residency": STATE.residency,
            "isolated": _isolated_view()}


@app.get("/isolation")
def isolation() -> dict:
    """当前进程内仍生效的隔离组合（网关重启后清空）。"""
    return {"isolated": _isolated_view()}
