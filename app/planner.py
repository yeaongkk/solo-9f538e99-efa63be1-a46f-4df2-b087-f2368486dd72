"""Resource-constrained batch planner (pure logic, no I/O, easy to unit test).

资源模型
========
* 两张卡（A/B），每卡常驻一个专家；``swap`` 把目标专家换入某张卡（顶掉当前
  驻留专家），每次换入计 1 次换入额度。
* 某 token 的某个待处置专家有三种选择：
    - LOCAL  : 专家当前驻留在该 token 的归属卡上，直接算，无成本；
    - CROSS  : 专家驻留在另一张卡，跨卡送算，1 条跨卡额度
               （每个 token×专家组合计一条）；
    - SWAP   : 在归属卡上把该专家换入，1 次换入额度，随后 LOCAL 计算；
    - SKIP   : 省算该专家（每个 token 至多省 1 个），仅当
               |coef| * 专家矩阵最大绝对行和 <= 逐分量误差上限 时合法。
* DROP 仅在部分模式（无法全交齐 / 换入失败重排）使用：整个 token 标未完成。

目标按字典序：
  1) 交付尽可能多的 token；
  2) 其中完整计算（无省算）的 token 尽可能多；
  3) 跨卡送算条数尽可能省（边缘跨卡通信更昂贵）；
  4) 换入次数尽可能省。

重排场景（换入失败后）可通过 ``precomputed`` / ``pre_skipped`` 告知规划器
哪些专家在失败前已经实算/省算：它们不产生任何成本，也不再出现在待处置列表。

``isolated`` 为网关校验发现坏行后隔离的 ``(卡, 专家)`` 组合：该卡不得再以
本地/跨卡/换入等任何方式送算该专家，只剩省算或整体放弃 token 两条路。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .experts import skip_error_bound

CARD_A = "A"
CARD_B = "B"
OTHER = {CARD_A: CARD_B, CARD_B: CARD_A}


@dataclass(frozen=True)
class Action:
    kind: str            # swap / compute / skip / drop
    token_id: str
    expert_id: int
    card: Optional[str] = None      # compute: 实际算的卡；swap: 换入的卡
    cross: bool = False             # compute 是否跨卡送算
    cost_swap: int = 0
    cost_cross: int = 0
    reason: str = ""


@dataclass
class PlanResult:
    feasible: bool
    full_delivery: bool
    actions: list[Action] = field(default_factory=list)
    delivered: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    skipped: list[tuple[str, int]] = field(default_factory=list)
    swaps_used: int = 0
    cross_used: int = 0
    fully_computed: int = 0
    note: str = ""


# --------------------------------------------------------------------------- #
# 输入归一化（可含失败前已算/已省的专家）
# --------------------------------------------------------------------------- #
def _normalise_tokens(
    tokens: list[dict],
    precomputed: Optional[dict[str, set[int]]] = None,
    pre_skipped: Optional[dict[str, set[int]]] = None,
) -> list[dict]:
    precomputed = precomputed or {}
    pre_skipped = pre_skipped or {}
    out = []
    for t in tokens:
        pairs = sorted(zip(t["experts"], t["coefficients"]),
                       key=lambda p: p[0])
        done = precomputed.get(t["token_id"], set()) | pre_skipped.get(
            t["token_id"], set())
        remaining = [(e, float(c)) for e, c in pairs if e not in done]
        out.append(
            {
                "token_id": t["token_id"],
                "home_card": t["home_card"],
                "experts": [e for e, _ in remaining],
                "coefficients": [c for _, c in remaining],
                "error_cap": float(t["error_cap"]),
                "already_skipped": len(pre_skipped.get(t["token_id"], set())),
            }
        )
    return out


def _skip_ok(token: dict, expert: int, coef: float) -> bool:
    return skip_error_bound(expert, coef) <= token["error_cap"] + 1e-12


def _pair_ok(card: str, expert: int, isolated: set[tuple[str, int]]) -> bool:
    """隔离组合 ``(卡, 专家)`` 不得再以任何形式被送算（swap/cross/local）。"""
    return (card, expert) not in isolated


# --------------------------------------------------------------------------- #
# 深度优先搜索（记忆化）
# --------------------------------------------------------------------------- #
def _search(
    tokens: list[dict],
    initial_residency: dict[str, int],
    swap_limit: int,
    cross_limit: int,
    allow_drop: bool,
    isolated: Optional[set[tuple[str, int]]] = None,
) -> PlanResult:
    n = len(tokens)
    memo: dict = {}
    isolated = isolated or set()

    def expert_choices(token: dict, expert: int, coef: float,
                       view: dict[str, int]) -> list[list[Action]]:
        """给定当前驻留视图，生成单个专家的所有合法处置（含处置后视图）。

        ``(卡, 专家)`` 已隔离时，该卡上不得再以任何方式送算该专家：
        本地/跨卡/换入该专家全部剔除，只剩省算（if legal）或放弃 token。
        """
        home = token["home_card"]
        other = OTHER[home]
        choices: list[list[Action]] = []
        if view[home] == expert and _pair_ok(home, expert, isolated):
            choices.append([Action("compute", token["token_id"], expert, home,
                                   reason="本地实算")])
        else:
            if view[other] == expert and _pair_ok(other, expert, isolated):
                choices.append([Action(
                    "compute", token["token_id"], expert, other,
                    cross=True, cost_cross=1, reason="跨卡送算")])
            if _pair_ok(home, expert, isolated):
                choices.append([
                    Action("swap", token["token_id"], expert, home, cost_swap=1,
                           reason=f"卡{home}换入专家{expert}"),
                    Action("compute", token["token_id"], expert, home,
                           reason="换入后本地实算"),
                ])
        if token["already_skipped"] == 0 and _skip_ok(token, expert, coef):
            choices.append([Action("skip", token["token_id"], expert, home,
                                   reason="省算（误差界达标）")])
        return choices

    def dfs_token(i, residency, swap_left, cross_left, skip_used_this_token):
        """token 级递归：处理第 i 个 token 的所有专家，再进入下一个 token。

        得分元组语义（字典序从高到低）：
            (交付数, -省算数, -跨卡条数, -换入次数, 后缀动作)
        """
        if swap_left < 0 or cross_left < 0:
            return None
        if i == n:
            return (0, 0, 0, 0, [])

        key = (i, residency[CARD_A], residency[CARD_B],
               swap_left, cross_left, skip_used_this_token)
        if key in memo:
            return memo[key]

        token = tokens[i]
        # 专家处理顺序：当前归属卡已驻留的专家优先（零成本先算），
        # 其余按编号稳定排序。顺序只影响搜索效率与动作聚拢程度，
        # 所有组合仍由专家级递归完整枚举。
        expert_pairs = list(zip(token["experts"], token["coefficients"]))
        expert_pairs.sort(key=lambda ec: (
            0 if residency[token["home_card"]] == ec[0] else 1, ec[0]
        ))

        # 部分模式：整体放弃该 token，驻留与额度不变
        drop_option = None
        if allow_drop:
            sub = dfs_token(i + 1, dict(residency), swap_left, cross_left, 0)
            if sub is not None:
                drop_option = (
                    sub[0], sub[1], sub[2], sub[3],
                    [Action("drop", token["token_id"], -1,
                            reason="余额不足，标记未完成")] + sub[4],
                )

        def dfs_expert(j, view, sw_left, cr_left, skipped_here, prefix,
                       used_swap, used_cross):
            """专家级递归：处置当前 token 的第 j 个待处置专家。

            used_swap/used_cross 记录本 token 已用资源，最终并入后缀得分，
            保证得分元组的资源分量覆盖“当前 token + 后续所有 token”。
            """
            if j == len(expert_pairs):
                sub = dfs_token(i + 1, dict(view), sw_left, cr_left, 0)
                if sub is None:
                    return None
                # (交付, -省算, -跨卡, -换入, 动作)：先省跨卡，再省换入
                return (
                    1 + sub[0],
                    -skipped_here + sub[1],
                    -(used_cross + (-sub[2])),
                    -(used_swap + (-sub[3])),
                    prefix + sub[4],
                )

            e, coef = expert_pairs[j]
            best_local = None
            for opt in expert_choices(token, e, coef, view):
                if skip_used_this_token + skipped_here + (
                    1 if any(a.kind == "skip" for a in opt) else 0
                ) > 1:
                    continue
                ds = sum(a.cost_swap for a in opt)
                dc = sum(a.cost_cross for a in opt)
                new_view = dict(view)
                for a in opt:
                    if a.kind == "swap":
                        new_view[a.card] = a.expert_id
                is_skip = any(a.kind == "skip" for a in opt)
                cand = dfs_expert(
                    j + 1, new_view, sw_left - ds, cr_left - dc,
                    skipped_here + (1 if is_skip else 0),
                    prefix + opt,
                    used_swap + ds, used_cross + dc,
                )
                if cand is not None and (
                    best_local is None or cand[:4] > best_local[:4]
                ):
                    best_local = cand
            return best_local

        keep_option = dfs_expert(
            0, dict(residency), swap_left, cross_left, 0, [], 0, 0
        ) if token["experts"] else dfs_token(
            i + 1, dict(residency), swap_left, cross_left, 0
        )

        candidates = [c for c in (drop_option, keep_option) if c is not None]
        result = max(candidates, key=lambda c: c[:4]) if candidates else None
        memo[key] = result
        return result

    root = dfs_token(0, dict(initial_residency), swap_limit, cross_limit, 0)
    if root is None:
        return PlanResult(feasible=False, full_delivery=False,
                          note="双限内不存在可交付方案")
    actions = root[4]
    return _build_result(actions, tokens, allow_drop)


def _build_result(actions: list[Action], tokens: list[dict],
                  allow_drop: bool) -> PlanResult:
    delivered, dropped, skipped = [], [], []
    swaps = sum(a.cost_swap for a in actions)
    cross = sum(a.cost_cross for a in actions)
    by_token: dict[str, list[Action]] = {}
    for a in actions:
        by_token.setdefault(a.token_id, []).append(a)
    for t in tokens:
        acts = by_token.get(t["token_id"], [])
        if any(a.kind == "drop" for a in acts):
            dropped.append(t["token_id"])
            continue
        delivered.append(t["token_id"])
        for a in acts:
            if a.kind == "skip":
                skipped.append((t["token_id"], a.expert_id))
    # 失败前已省算的专家同样计入“非完整计算”
    fully = len(delivered) - len(skipped) - sum(
        1 for t in tokens if t["already_skipped"] and t["token_id"] in delivered
    )
    full_delivery = len(dropped) == 0
    note = ("全部 token 可在双限内交齐" if full_delivery
            else f"双限内无法全交齐，交付 {len(delivered)}/{len(tokens)} 个"
                 f" token，未完成: {', '.join(dropped) if dropped else '无'}")
    return PlanResult(
        feasible=True,
        full_delivery=full_delivery,
        actions=actions,
        delivered=delivered,
        dropped=dropped,
        skipped=skipped,
        swaps_used=swaps,
        cross_used=cross,
        fully_computed=fully,
        note=note,
    )


def plan_full(tokens: list[dict], residency: dict[str, int],
              swap_limit: int, cross_limit: int,
              precomputed: Optional[dict[str, set[int]]] = None,
              pre_skipped: Optional[dict[str, set[int]]] = None,
              isolated: Optional[set[tuple[str, int]]] = None) -> PlanResult:
    """尝试在双限内交齐全部 token；不可行则 feasible=False。

    ``isolated`` 为已隔离的 ``(卡, 专家)`` 组合，规划时必须避开。
    """
    norm = _normalise_tokens(tokens, precomputed, pre_skipped)
    result = _search(norm, residency, swap_limit, cross_limit, allow_drop=False,
                     isolated=isolated)
    return result


def plan_partial(tokens: list[dict], residency: dict[str, int],
                 swap_limit: int, cross_limit: int,
                 precomputed: Optional[dict[str, set[int]]] = None,
                 pre_skipped: Optional[dict[str, set[int]]] = None,
                 isolated: Optional[set[tuple[str, int]]] = None) -> PlanResult:
    """按余额重排：允许放弃 token，最大化交付数与完整计算数。"""
    norm = _normalise_tokens(tokens, precomputed, pre_skipped)
    return _search(norm, residency, swap_limit, cross_limit, allow_drop=True,
                   isolated=isolated)
