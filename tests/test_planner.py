"""规划器纯逻辑单元测试。"""
from __future__ import annotations

import pytest

from app.experts import skip_error_bound
from app.planner import plan_full, plan_partial

RES = {"A": 0, "B": 1}


def tok(tid: str, home: str, experts, coefs=(0.5, 0.5), cap=0.01) -> dict:
    return {
        "token_id": tid,
        "home_card": home,
        "experts": list(experts),
        "coefficients": list(coefs),
        "error_cap": cap,
    }


def test_local_and_swap_path():
    # 归属 A，需要 0(本地) 和 2(两卡都没有)：必须换入
    r = plan_full([tok("t1", "A", [0, 2])], RES, swap_limit=1, cross_limit=0)
    assert r.feasible and r.full_delivery
    assert r.swaps_used == 1 and r.cross_used == 0
    assert r.fully_computed == 1


def test_zero_budget_infeasible_when_skip_not_allowed():
    r = plan_full([tok("t1", "A", [0, 2], cap=0.01)], RES, 0, 0)
    assert not r.feasible


def test_cross_only_when_other_card_hosts_expert():
    # B 驻留 1 而不是 2：跨卡也救不了
    r = plan_full([tok("t1", "A", [0, 2])], RES, 0, 5)
    assert not r.feasible
    # B 驻留 2：跨卡 1 条即可
    r = plan_full([tok("t1", "A", [0, 2])], {"A": 0, "B": 2}, 0, 1)
    assert r.feasible and r.cross_used == 1 and r.swaps_used == 0


def test_skip_legal_only_within_cap():
    bound = skip_error_bound(2, 0.5)
    # cap 足够大：省算专家 2，零成本交付，但不是完整计算
    r = plan_full([tok("t1", "A", [0, 2], cap=bound + 1e-9)], RES, 0, 0)
    assert r.feasible and r.skipped == [("t1", 2)]
    assert r.fully_computed == 0 and r.swaps_used == 0
    # cap 不够：省算非法，零额度无解
    r = plan_full([tok("t1", "A", [0, 2], cap=bound - 1e-9)], RES, 0, 0)
    assert not r.feasible


def test_at_most_one_skip_per_token():
    # 两个专家都可省的情况下，规划器仍只允许省一个；另一个必须实算
    t = tok("t1", "A", [0, 2], cap=100.0)
    r = plan_full([t], RES, 0, 0)
    assert r.feasible
    assert len(r.skipped) == 1


def test_full_delivery_prefers_more_complete_tokens():
    # 两个 token：一个可省算零成本交付，另一个必须换入才能完整计算
    t_skip = tok("s", "A", [0, 2], cap=100.0)
    t_full = tok("f", "A", [0, 2], cap=0.01)
    r = plan_full([t_skip, t_full], RES, swap_limit=1, cross_limit=0)
    assert r.feasible and r.full_delivery
    assert set(r.delivered) == {"s", "f"}
    assert r.fully_computed == 1          # f 完整，s 省算
    assert r.skipped == [("s", 2)]


def test_partial_plan_drops_when_budget_exhausted():
    toks = [tok(f"t{i}", "A", [0, 2]) for i in range(3)]
    # 每次完整交付都要 1 次换入；只有 1 次额度 -> 交付 1 个，drop 2 个
    r = plan_partial(toks, RES, swap_limit=1, cross_limit=0)
    assert r.feasible and not r.full_delivery
    assert len(r.delivered) == 1 and len(r.dropped) == 2


def test_replan_with_precomputed_expert_is_free():
    toks = [tok("t1", "A", [0, 2]), tok("t2", "A", [1, 2])]
    # 失败前 t1 的专家 0 已实算：重排不应再为它计费
    r = plan_partial(toks, RES, swap_limit=1, cross_limit=1,
                     precomputed={"t1": {0}})
    assert r.feasible
    assert "t1" in r.delivered
    # 归一化后 t1 只剩专家 2 待处置
    norm_actions = [(a.token_id, a.expert_id, a.kind) for a in r.actions
                    if a.token_id == "t1"]
    assert all(e != 0 for _, e, _ in norm_actions)


def test_replan_respects_pre_skipped_limit():
    # t1 已省过一个专家，重排不允许再省第二个；零额度下只能 drop
    t = tok("t1", "A", [0, 2], cap=100.0)
    r = plan_partial([t], RES, 0, 0, pre_skipped={"t1": {0}})
    # 只剩专家 2；已省过 1 个 -> 不能再省，零额度无法交付
    assert r.feasible and not r.full_delivery
    assert r.dropped == ["t1"] and r.delivered == []


def test_six_token_search_performance():
    import time
    toks = [
        tok(f"t{i}", "A" if i % 2 == 0 else "B",
            [i % 3, (i + 1) % 3], coefs=(0.3, 0.7), cap=0.05)
        for i in range(6)
    ]
    start = time.time()
    r = plan_full(toks, RES, swap_limit=4, cross_limit=8)
    assert time.time() - start < 2.0
    assert r.feasible


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_isolated_pair_is_never_dispatched():
    # 隔离 (A, 2) 后，t1 需要专家 0(本地) + 2：不能再本地/跨卡/换入送算，
    # cap 紧不能省 -> 双限内无解
    iso = {("A", 2)}
    r = plan_full([tok("t1", "A", [0, 2])], RES, 2, 2, isolated=iso)
    assert not r.feasible
    # cap 够大时可以省掉专家 2 交付
    bound = skip_error_bound(2, 0.5)
    r = plan_full([tok("t1", "A", [0, 2], cap=bound + 1e-9)], RES, 2, 2,
                  isolated=iso)
    assert r.feasible and r.skipped == [("t1", 2)]
    assert r.swaps_used == 0 and r.cross_used == 0


def test_isolation_allows_other_card_for_same_expert():
    # 隔离 (A, 2) 不影响 (B, 2)：专家 2 正驻留 B，t1 归属 B 可本地实算；
    # 专家 0 驻留 A，跨卡 1 条到 A 仍合法
    t = tok("t1", "B", [0, 2], cap=0.01)
    r = plan_full([t], {"A": 0, "B": 2}, 0, 1, isolated={("A", 2)})
    assert r.feasible and r.swaps_used == 0 and r.cross_used == 1


def test_isolation_blocks_cross_card_too():
    # 卡 B 驻留专家 2；隔离 (B, 2) 后 t1(A) 不能跨卡到 B 算专家 2
    r = plan_full([tok("t1", "A", [0, 2])], {"A": 0, "B": 2}, 0, 1,
                  isolated={("B", 2)})
    assert not r.feasible


def test_isolation_blocks_swap_into_pair():
    # 换入卡 A 的专家 2 被隔离：既不能换入，双限再多也无解
    r = plan_full([tok("t1", "A", [0, 2])], RES, 5, 5,
                  isolated={("A", 2)})
    assert not r.feasible


def test_partial_replan_avoids_isolated_pair():
    toks = [tok("t1", "A", [0, 2]), tok("t2", "A", [0, 1])]
    r = plan_partial(toks, RES, 2, 0, isolated={("A", 2)})
    assert r.feasible and r.delivered == ["t2"] and r.dropped == ["t1"]
