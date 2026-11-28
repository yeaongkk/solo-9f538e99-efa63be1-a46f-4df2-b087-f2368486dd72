"""端到端演示脚本：对真实运行的 gateway + 两个 worker 进程打 HTTP 请求。

用法（先启动 docker compose 或本地三个 uvicorn 进程）：
    python scripts/demo.py --base http://localhost:8000

覆盖：
  1. /docs 所需的初始驻留设置；
  2. 无解批次被 409 拒绝（不开批、不动 worker）；
  3. 正常批次按专家成批实算、加权求和、误差界为 0；
  4. 模拟一次换入失败后的省算恢复路径；
  5. 已交付/未完成 token 的逐条查询与批次用量。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许用 `python -I` 运行：显式加入项目根与外部依赖目录
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for _p in ("/tmp/pylibs",):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.append(_p)

import httpx

from app.experts import EXPERT_MATRICES, skip_error_bound  # noqa: F401,E402


def pp(title: str, payload) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(base: str) -> None:
    with httpx.Client(base_url=base, timeout=30) as cli:
        # 1. 初始驻留：A=专家0，B=专家1
        pp("设置初始驻留", cli.post("/session", json={
            "card_a_expert": 0, "card_b_expert": 1}).json())

        cap = skip_error_bound(1, 0.1) + 0.01
        tokens = [
            # 可省算恢复的两个 token（专家0 本地，专家1 可省）
            {"token_id": "t2", "home_card": "A",
             "vector": [0.1, -0.2, 0.3, -0.4],
             "experts": [0, 1], "coefficients": [0.9, 0.1],
             "error_cap": cap},
            {"token_id": "t3", "home_card": "A",
             "vector": [-0.5, 0.5, -0.5, 0.5],
             "experts": [0, 1], "coefficients": [0.9, 0.1],
             "error_cap": cap},
            # 必须完整计算：专家2 两卡都没有，需换入 A，且 cap 紧不能省
            {"token_id": "t1", "home_card": "A",
             "vector": [0.2, 0.4, -0.6, 0.8],
             "experts": [0, 2], "coefficients": [0.5, 0.5],
             "error_cap": 0.01},
        ]

        # 2. 无解批次：零额度且省算非法 -> 409
        bad = {"swap_limit": 0, "cross_limit": 0, "tokens": [tokens[2]]}
        r = cli.post("/batch/open", json=bad)
        pp("无解批次（期望 409）", {"status_code": r.status_code,
                                  "detail": r.json()["detail"]})

        # 3. 正常批次（不注入失败）
        good = {"swap_limit": 2, "cross_limit": 0, "tokens": tokens}
        st = cli.post("/batch/open", json=good).json()
        pp("正常批次结果", {
            "status": st["status"],
            "usage": st["usage"],
            "tokens": [{"token_id": t["token_id"],
                        "status": t["status"],
                        "fully_computed": t["fully_computed"],
                        "output": t["output"],
                        "error_bound": t["error_bound"]}
                       for t in st["tokens"]],
        })

        # 4. 重置后注入第一次换入失败，验证省算恢复
        cli.post("/session", json={"card_a_expert": 0, "card_b_expert": 1})
        fail_body = dict(good, fail_swap_index=1)
        st2 = cli.post("/batch/open", json=fail_body).json()
        pp("换入失败后重排", {
            "status": st2["status"],
            "failure": st2["failure"],
            "usage": {k: v for k, v in st2["usage"].items()
                      if k != "compute_batches"},
            "tokens": [{"token_id": t["token_id"],
                        "status": t["status"],
                        "fully_computed": t["fully_computed"],
                        "skipped_experts": t["skipped_experts"],
                        "error_bound": t["error_bound"]}
                       for t in st2["tokens"]],
        })

        # 5. 逐条查询
        for tid in ("t1", "t2", "t3"):
            pp(f"查询 {tid}", cli.get(f"/tokens/{tid}").json())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    main(ap.parse_args().base)
