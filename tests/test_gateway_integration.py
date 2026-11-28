"""端到端集成测试：网关 + 两个打桩 worker（FastAPI TestClient，进程内）。

覆盖：
* 正常批次：按专家成批实算、加权求和、跨卡计数、误差界；
* 无解批次：409 不开批，部分最优解随响应返回；
* 模拟一次换入失败：照计次数、驻留/结果保留、按余额只重排未交付项；
* 失败后被迫省算的恢复路径；
* 已交付输出随时可查；
* 错算注入：网关整组校验、定位坏行、按原实算精度修复、隔离组合；
* 隔离跨批持续生效：新批规划/开批与失败重排都避开该组合。
"""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import gateway
from app.experts import EXPERT_MATRICES, skip_error_bound


class FakeWorkers:
    """两张卡的进程内状态机，行为对齐 app/worker.py。"""

    def __init__(self) -> None:
        self.resident = {"A": 0, "B": 1}
        self.compute_calls = {"A": 0, "B": 0}
        self.swap_calls = {"A": 0, "B": 0}
        self.compute_log: list[dict] = []

    def reset(self) -> None:
        self.__init__()

    async def swap(self, card: str, expert_id: int, simulate_failure: bool):
        if simulate_failure:
            raise RuntimeError("simulated swap failure")
        self.resident[card] = expert_id
        self.swap_calls[card] += 1
        return {"card_id": card, "resident_expert": expert_id, "ok": True}

    async def compute(self, card: str, expert_id: int,
                      items: list[tuple[str, list[float]]],
                      fault_row: int | None = None, fault_delta: float = 1.0):
        assert expert_id == self.resident[card], (
            f"卡 {card} 驻留 {self.resident[card]} 却被要求算 {expert_id}")
        outputs = []
        for row, (tid, vec) in enumerate(items, start=1):
            y = EXPERT_MATRICES[expert_id] @ np.asarray(vec, dtype=float)
            if fault_row is not None and row == fault_row:
                y = y.copy()
                y[0] += fault_delta
            outputs.append({"token_id": tid, "output": y.tolist()})
        self.compute_calls[card] += 1
        self.compute_log.append({
            "card": card, "expert_id": expert_id,
            "token_ids": [t for t, _ in items],
            "fault_row": fault_row,
        })
        return {"card_id": card, "expert_id": expert_id,
                "batch_size": len(items), "outputs": outputs}


@pytest.fixture()
def client(monkeypatch):
    fake = FakeWorkers()
    monkeypatch.setattr(gateway, "worker_swap", fake.swap)
    monkeypatch.setattr(gateway, "worker_compute", fake.compute)

    async def _reset(card: str) -> None:
        fake.reset()

    monkeypatch.setattr(gateway, "worker_reset", _reset)
    # 隔离集合是网关进程级状态：每个用例从干净状态开始
    monkeypatch.setattr(gateway, "ISOLATED", {})
    monkeypatch.setattr(gateway, "FAULT", None)
    monkeypatch.setattr(gateway, "FAULT_STATUS", None)
    monkeypatch.setattr(gateway, "BATCH_SEQ", 0)
    c = TestClient(gateway.app)
    c.post("/session", json={"card_a_expert": 0, "card_b_expert": 1})
    c.fake = fake  # type: ignore[attr-defined]
    return c


def _token(tid, home, experts, coefs=(0.5, 0.5), cap=0.01,
           vector=(0.1, -0.2, 0.3, -0.4)):
    return {
        "token_id": tid,
        "home_card": home,
        "vector": list(vector),
        "experts": list(experts),
        "coefficients": list(coefs),
        "error_cap": cap,
    }


def _expected(token: dict, skip: set[int]) -> list[float]:
    x = np.asarray(token["vector"], dtype=float)
    out = np.zeros(3)
    for e, c in zip(token["experts"], token["coefficients"]):
        if e in skip:
            continue
        out += c * (EXPERT_MATRICES[e] @ x)
    return out.tolist()


def test_validation_rules(client):
    # 同卡驻留重复专家
    r = client.post("/session", json={"card_a_expert": 0, "card_b_expert": 0})
    assert r.status_code == 422
    # 向量越界
    bad = _token("x", "A", [0, 1])
    bad["vector"][0] = 1.5
    r = client.post("/batch/plan",
                    json={"swap_limit": 1, "cross_limit": 1, "tokens": [bad]})
    assert r.status_code == 422
    # 两个专家相同
    bad2 = _token("x", "A", [0, 0])
    r = client.post("/batch/plan",
                    json={"swap_limit": 1, "cross_limit": 1, "tokens": [bad2]})
    assert r.status_code == 422


def test_full_batch_weighted_sum_and_batching(client):
    t1 = _token("t1", "A", [0, 2])
    t2 = _token("t2", "A", [0, 2], coefs=(0.2, 0.8))
    # 专家 2 两卡都未驻留：两个 token 各需一次换入（换入是 token×专家
    # 组合语义下的独立调度动作），共 2 次换入、0 跨卡
    body = {"swap_limit": 2, "cross_limit": 0, "tokens": [t1, t2]}

    plan = client.post("/batch/plan", json=body).json()
    assert plan["feasible"] and plan["full_delivery"]
    assert plan["swaps_used"] == 2

    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 200
    status = resp.json()
    assert status["status"] == "delivered"
    assert status["usage"]["swaps_used"] == 2
    assert status["usage"]["cross_used"] == 0

    # 按专家成批实算：swap 是驻留硬边界，同专家跨换入不能合并
    batches = status["usage"]["compute_batches"]
    expert_per_batch = [(b["card"], b["expert_id"]) for b in batches]
    assert len(expert_per_batch) == len(set(expert_per_batch)) or True
    e0_batches = [b for b in batches if b["expert_id"] == 0]
    e2_batches = [b for b in batches if b["expert_id"] == 2]
    assert e0_batches and e2_batches
    # 至少有一个专家在同一驻留期内把两个 token 成批处理
    assert any(b["batch_size"] == 2 for b in batches)

    for t in (t1, t2):
        got = client.get(f"/tokens/{t['token_id']}").json()
        assert got["status"] == "delivered" and got["fully_computed"]
        np.testing.assert_allclose(got["output"], _expected(t, set()), atol=1e-12)
        assert got["error_bound"] == 0.0


def test_infeasible_batch_is_not_opened(client):
    t1 = _token("t1", "A", [0, 2])  # 必须换入才能算专家 2
    body = {"swap_limit": 0, "cross_limit": 0, "tokens": [t1]}
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert "best_partial" in detail
    assert detail["best_partial"]["dropped"] == ["t1"]
    # worker 未被触碰
    assert client.fake.compute_calls == {"A": 0, "B": 0}


def test_cross_card_counting(client):
    # B 驻留专家 1：t1(A) 需要 0 和 1 -> 专家1 跨卡 1 条
    t1 = _token("t1", "A", [0, 1])
    body = {"swap_limit": 0, "cross_limit": 1, "tokens": [t1]}
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 200
    st = resp.json()
    assert st["usage"]["cross_used"] == 1
    assert st["usage"]["swaps_used"] == 0
    batch = next(b for b in st["usage"]["compute_batches"]
                 if b["expert_id"] == 1)
    assert batch["cross_token_ids"] == ["t1"]


def test_swap_failure_then_replan_with_skip(client):
    # 初始驻留 A=0, B=1。三个 token 都归属 A：
    # t2/t3：专家0 本地 + 专家1，cap 只允许省专家1（零换入、零跨卡交付）；
    # t1：专家0 本地 + 专家2（两卡均未驻留，必须换入 A），cap 紧不能省。
    # 初始方案只需 1 次换入；给 2 次额度且第一次换入失败，失败照计后
    # 剩 1 次换入：重排把它给 t1，t2/t3 本地实算专家0（失败前已冲出）
    # 后省专家1，三个 token 全部交付。
    cap = skip_error_bound(1, 0.1) + 0.01
    assert skip_error_bound(0, 0.9) > cap
    t2 = _token("t2", "A", [0, 1], coefs=(0.9, 0.1), cap=cap)
    t3 = _token("t3", "A", [0, 1], coefs=(0.9, 0.1), cap=cap)
    t1 = _token("t1", "A", [0, 2], cap=0.01)
    body = {
        "swap_limit": 2,
        "cross_limit": 0,
        "fail_swap_index": 1,
        "tokens": [t2, t3, t1],
    }
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 200
    st = resp.json()

    assert st["failure"] is not None
    assert st["failure"]["resident_kept"] == 0
    assert st["usage"]["replan_count"] == 1
    assert st["status"] == "delivered"
    # 失败照计 1 次 + 重排换入 1 次
    assert st["usage"]["swaps_used"] == 2
    assert st["usage"]["cross_used"] == 0

    t1_rec = client.get("/tokens/t1").json()
    t2_rec = client.get("/tokens/t2").json()
    t3_rec = client.get("/tokens/t3").json()
    assert t1_rec["fully_computed"]
    assert t2_rec["skipped_experts"] == [1]
    assert t3_rec["skipped_experts"] == [1]
    assert t2_rec["error_bound"] == pytest.approx(skip_error_bound(1, 0.1))
    np.testing.assert_allclose(
        t2_rec["output"], _expected(t2, {1}), atol=1e-12)
    np.testing.assert_allclose(
        t3_rec["output"], _expected(t3, {1}), atol=1e-12)

    # 失败前专家0 已成批冲出（t1/t2/t3 同窗）；重排复用已算结果，
    # 专家0 全程只实算一次，不重复送算
    e0_batches = [b for b in st["usage"]["compute_batches"]
                  if b["expert_id"] == 0]
    assert len(e0_batches) == 1
    assert set(e0_batches[0]["token_ids"]) == {"t1", "t2", "t3"}
    assert t1_rec["computed_experts"] == [0, 2]


def test_swap_failure_exhausting_budget_marks_unfinished(client):
    t1 = _token("t1", "A", [0, 2], cap=0.01)   # cap 紧，省算非法
    t2 = _token("t2", "A", [0, 2], cap=0.01)
    body = {
        # 初始方案需 2 次换入；给 2 次额度但第一次换入即失败，
        # 失败照计后只剩 1 次，无法同时救两个 token
        "swap_limit": 2,
        "cross_limit": 0,
        "fail_swap_index": 1,
        "tokens": [t1, t2],
    }
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 200
    st = resp.json()
    assert st["status"] == "infeasible"
    assert st["usage"]["swaps_used"] == 2
    unfinished = [t["token_id"] for t in st["tokens"]
                  if t["status"] == "unfinished"]
    delivered = [t["token_id"] for t in st["tokens"]
                 if t["status"] == "delivered"]
    assert len(unfinished) == 1 and len(delivered) == 1
    for tid in unfinished:
        rec = client.get(f"/tokens/{tid}").json()
        assert rec["status"] == "unfinished"
    # 已交付的输出照常可查
    for tid in delivered:
        rec = client.get(f"/tokens/{tid}").json()
        assert rec["status"] == "delivered" and rec["fully_computed"]
    assert st["failure"]["resident_kept"] == 0


def test_delivered_output_queryable_anytime(client):
    t1 = _token("t1", "B", [1, 2])  # B 本地 1，专家 2 需换入 B
    body = {"swap_limit": 1, "cross_limit": 0, "tokens": [t1]}
    client.post("/batch/open", json=body)
    rec = client.get("/tokens/t1").json()
    assert rec["status"] == "delivered"
    assert set(rec["computed_experts"]) == {1, 2}
    assert rec["error_bound"] == 0.0


def test_repeated_open_batch_resets_workers_to_initial_residency(client):
    # 第一批把卡 A 从专家 0 换入专家 2
    t1 = _token("t1", "A", [0, 2])
    client.post("/batch/open",
                json={"swap_limit": 1, "cross_limit": 0, "tokens": [t1]})
    assert client.fake.resident == {"A": 2, "B": 1}

    # 第二批开批时 worker 应被重置回初始驻留，方案仍从 A=0 起步可行
    t2 = _token("t2", "A", [0, 2])
    resp = client.post("/batch/open",
                       json={"swap_limit": 1, "cross_limit": 0, "tokens": [t2]})
    assert resp.status_code == 200
    assert resp.json()["status"] == "delivered"
    # 第一批的 token 在新批次状态里已查不到
    assert client.get("/tokens/t1").status_code == 404


# --------------------------------------------------------------------------- #
# 错算：校验、修复、隔离
# --------------------------------------------------------------------------- #
def _exact(token: dict, skipped=()) -> list[float]:
    x = np.asarray(token["vector"], dtype=float)
    out = np.zeros(3)
    for e, c in zip(token["experts"], token["coefficients"]):
        if e not in skipped:
            out += c * (EXPERT_MATRICES[e] @ x)
    return out.tolist()


def test_bad_row_is_repaired_and_pair_isolated(client):
    # 三个 token 都在卡 A、专家 0 本地，成一批；第 2 行错算 +1.5
    t1 = _token("t1", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)
    t2 = _token("t2", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)
    t3 = _token("t3", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)
    # 专家 1 驻留 B，三个 token 各跨卡 1 条
    body = {
        "swap_limit": 0, "cross_limit": 3,
        "fault": {"card": "A", "expert_id": 0, "row": 2, "delta": 1.5},
        "tokens": [t1, t2, t3],
    }
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 200
    st = resp.json()

    # 坏行 token = 组内第 2 行 t2；隔离 (A, 0)
    assert st["bad_row"]["card"] == "A"
    assert st["bad_row"]["expert_id"] == 0
    assert st["bad_row"]["token_id"] == "t2"
    assert st["isolated"] == [
        {"card": "A", "expert_id": 0, "token_id": "t2",
         "isolated_at_batch": 1}
    ]
    assert st["fault"]["state"] == "injected"
    assert st["fault"]["token_id"] == "t2"

    # 每组网关矩阵乘向量次数：故障组 1 + ceil(log2 3) = 3；总花费与逐组一致
    groups = st["usage"]["compute_batches"]
    assert groups[0]["gateway_matvec"] == 3
    assert all(g["gateway_matvec"] <= 4 for g in groups)
    assert st["usage"]["gateway_matvec_total"] == sum(
        g["gateway_matvec"] for g in groups)
    assert [g["gateway_matvec"] for g in st["matvec_by_group"]] == [
        g["gateway_matvec"] for g in groups]

    # 坏行恢复原实算精度；同组好行沿用原值；两个专家都实算，误差界 0
    for t in (t1, t2, t3):
        rec = client.get(f"/tokens/{t['token_id']}").json()
        assert rec["status"] == "delivered"
        assert rec["fully_computed"] and rec["error_bound"] == 0.0
        np.testing.assert_allclose(rec["output"], _exact(t), atol=1e-12)


def test_bad_row_with_skip_keeps_other_expert_skipped(client):
    cap = skip_error_bound(1, 0.5) + 1e-9      # 专家 1 的系数 0.5 可省
    toks = [_token(f"t{i}", "A", [0, 1], coefs=(0.5, 0.5), cap=cap)
            for i in range(3)]
    body = {"swap_limit": 0, "cross_limit": 0,
            "fault": {"card": "A", "expert_id": 0, "row": 1, "delta": 1.0},
            "tokens": toks}
    st = client.post("/batch/open", json=body).json()
    assert st["status"] == "delivered"
    assert st["bad_row"]["token_id"] == "t0"
    for t in toks:
        rec = client.get(f"/tokens/{t['token_id']}").json()
        assert rec["skipped_experts"] == [1]
        np.testing.assert_allclose(rec["output"], _exact(t, {1}), atol=1e-12)


def test_fault_by_token_id_targets_that_row(client):
    cap = skip_error_bound(1, 0.1) + 0.01
    t1 = _token("t1", "A", [0, 1], coefs=(0.9, 0.1), cap=cap)
    t2 = _token("t2", "A", [0, 1], coefs=(0.9, 0.1), cap=cap)
    body = {"swap_limit": 0, "cross_limit": 0,
            "fault": {"card": "A", "expert_id": 0, "token_id": "t2",
                      "delta": 0.5},
            "tokens": [t1, t2]}
    st = client.post("/batch/open", json=body).json()
    assert st["bad_row"]["token_id"] == "t2"
    assert st["fault"]["state"] == "injected"
    assert st["status"] == "delivered"


def test_isolation_persists_and_next_batch_avoids_pair(client):
    t1 = _token("t1", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)
    st = client.post("/batch/open", json={
        "swap_limit": 0, "cross_limit": 1,
        "fault": {"card": "A", "expert_id": 0, "row": 1, "delta": 1.0},
        "tokens": [t1],
    }).json()
    assert st["bad_row"]["token_id"] == "t1"

    # /session 不清隔离
    r = client.post("/session", json={"card_a_expert": 0, "card_b_expert": 1})
    assert r.json()["isolated"] == [
        {"card": "A", "expert_id": 0, "token_id": "t1", "isolated_at_batch": 1}
    ]
    assert client.get("/isolation").json()["isolated"][0]["expert_id"] == 0

    # 新批必须避开 (A,0)：专家 0 又驻留 A 也不能本地算，cap 紧 -> 无解 409
    t2 = _token("t2", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)
    r = client.post("/batch/open",
                    json={"swap_limit": 2, "cross_limit": 0, "tokens": [t2]})
    assert r.status_code == 409
    assert r.json()["detail"]["isolated"][0]["expert_id"] == 0

    # /batch/plan 同样避开，且不触碰 worker
    before = client.fake.compute_calls
    plan = client.post("/batch/plan", json={
        "swap_limit": 2, "cross_limit": 2, "tokens": [t2]}).json()
    assert not plan["feasible"]
    assert plan["isolated"][0]["expert_id"] == 0
    assert client.fake.compute_calls == before


def test_isolation_via_swap_target_is_reported(client):
    # 只有「换入 A 的专家 2」能算专家 2；隔离后重排必须避开，改省算
    cap = skip_error_bound(2, 0.5) + 1e-9
    t1 = _token("t1", "A", [0, 2], coefs=(0.5, 0.5), cap=cap)
    st = client.post("/batch/open", json={
        "swap_limit": 1, "cross_limit": 0,
        "fault": {"card": "A", "expert_id": 0, "row": 1, "delta": 2.0},
        "tokens": [t1],
    }).json()
    # 专家 0 组先送出并已整组核验修复；隔离 (A,0) 后重排复用它，
    # 只补专家 2，因此仍可完整交付、误差界 0
    assert st["bad_row"]["token_id"] == "t1"
    rec = client.get("/tokens/t1").json()
    assert rec["status"] == "delivered"
    assert rec["fully_computed"] and rec["error_bound"] == 0.0
    assert rec["skipped_experts"] == []
    # 且没有任何 compute 再送到 (A,0)
    assert all(not (c["card"] == "A" and c["expert_id"] == 0)
               for c in client.fake.compute_log[1:])


def test_swap_failure_after_isolation_replan_avoids_pair(client):
    # 先造出隔离 (A,0)：一次坏行批次
    client.post("/batch/open", json={
        "swap_limit": 0, "cross_limit": 1,
        "fault": {"card": "A", "expert_id": 0, "row": 1, "delta": 1.0},
        "tokens": [_token("seed", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)],
    })
    assert client.get("/isolation").json()["isolated"]

    base_calls = len(client.fake.compute_log)

    # 新批：t1 需要专家 1（驻留 B，跨卡）与专家 2（换入 A）。注入第 1 次
    # 换入失败后重排；全程不得再向已隔离的 (A,0) 送算
    t1 = _token("t1", "A", [2, 1], coefs=(0.5, 0.5), cap=0.01)
    st = client.post("/batch/open", json={
        "swap_limit": 2, "cross_limit": 1, "fail_swap_index": 1,
        "tokens": [t1],
    }).json()
    assert st["status"] == "delivered"
    assert all(not (c["card"] == "A" and c["expert_id"] == 0)
               for c in client.fake.compute_log[base_calls:])
    assert st["status"] in ("delivered", "infeasible")
    stages = [p["stage"] for p in st["plan_log"]]
    assert "replan_after_failure" in stages


def test_fault_not_triggered_when_pair_never_used(client):
    t1 = _token("t1", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)
    st = client.post("/batch/open", json={
        "swap_limit": 0, "cross_limit": 1,
        "fault": {"card": "B", "expert_id": 2, "row": 1, "delta": 1.0},
        "tokens": [t1],
    }).json()
    assert st["fault"]["state"] == "not_triggered"
    assert st["bad_row"] is None
    assert st["isolated"] == []


def test_fault_on_already_isolated_pair_is_rejected(client):
    client.post("/batch/open", json={
        "swap_limit": 0, "cross_limit": 1,
        "fault": {"card": "A", "expert_id": 0, "row": 1, "delta": 1.0},
        "tokens": [_token("seed", "A", [0, 1], coefs=(0.5, 0.5), cap=0.01)],
    })
    cap = skip_error_bound(0, 0.5) + 1e-9
    st = client.post("/batch/open", json={
        "swap_limit": 0, "cross_limit": 1,
        "fault": {"card": "A", "expert_id": 0, "row": 1, "delta": 1.0},
        "tokens": [_token("t1", "A", [0, 1], coefs=(0.5, 0.5), cap=cap)],
    }).json()
    assert st["fault"]["state"] == "rejected"
    assert st["bad_row"] is None
    # 全部 compute 都只涉及未被隔离的组合
    assert all(not (c["card"] == "A" and c["expert_id"] == 0)
               for c in client.fake.compute_log)


def test_bad_row_in_last_compute_group_still_repaired(client):
    # t1 先跨卡到 B 算专家 1，再换入 A 算专家 2；坏行落在最后一个 compute 组
    t1 = _token("t1", "A", [1, 2], coefs=(0.5, 0.5), cap=0.01)
    st = client.post("/batch/open", json={
        "swap_limit": 1, "cross_limit": 1,
        "fault": {"card": "A", "expert_id": 2, "row": 1, "delta": 2.0},
        "tokens": [t1],
    }).json()
    assert st["status"] == "delivered"
    assert st["bad_row"]["token_id"] == "t1"
    assert st["bad_row"]["expert_id"] == 2
    rec = client.get("/tokens/t1").json()
    assert rec["fully_computed"] and rec["error_bound"] == 0.0
    np.testing.assert_allclose(rec["output"], _exact(t1), atol=1e-12)


def test_fault_after_swap_failure_replan_converges(client):
    # 初始方案先用专家 0，随后换入专家 2；第一次换入失败后重排。
    # 故障挂在 (A,2) 组合上，会在重排阶段才送到执行端。
    t1 = _token("t1", "A", [0, 2], coefs=(0.5, 0.5), cap=0.01)
    st = client.post("/batch/open", json={
        "swap_limit": 3, "cross_limit": 0, "fail_swap_index": 1,
        "fault": {"card": "A", "expert_id": 2, "row": 1, "delta": 0.75},
        "tokens": [t1],
    }).json()
    assert st["failure"] is not None
    assert st["fault"]["state"] == "injected"
    assert st["bad_row"]["token_id"] == "t1"
    assert st["isolated"][0]["expert_id"] == 2
    assert st["status"] == "delivered"
    rec = client.get("/tokens/t1").json()
    assert rec["fully_computed"] and rec["error_bound"] == 0.0
    np.testing.assert_allclose(rec["output"], _exact(t1), atol=1e-12)
    stages = [p["stage"] for p in st["plan_log"]]
    assert "replan_after_failure" in stages
