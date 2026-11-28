# 边缘 MoE 推理：换入/跨卡双限调度

在边缘场景下，两张卡（两个独立进程）各常驻一个专家，共三个内置**无偏置线性
专家**。系统在「全批换入次数」和「跨卡送算条数」双上限内，尽量给出完整
结果：优先交齐尽可能多的 token，其次让完整计算（不省算）的 token 尽可能多。

## 架构

三个独立进程，进程间只通过 HTTP 通信，无共享内存：

| 进程 | 模块 | 职责 |
|------|------|------|
| `worker-a` | `app/worker.py` | 卡 A，常驻一个专家，提供换入/成批实算 |
| `worker-b` | `app/worker.py` | 卡 B，同上 |
| `gateway` | `app/gateway.py` | 编排：校验、规划、驱动 worker、加权求和、查询 |

- 专家矩阵在 `app/experts.py` 中用固定种子生成，三进程天然一致；专家是纯
  线性映射 `y = W_e x`（无偏置）。
- 网关 `app/gateway.py` 持有全部批次状态；规划器 `app/planner.py` 是纯函数，
  无 I/O，可独立单测。
- 技术栈：FastAPI + NumPy + Pydantic + Uvicorn。

## 核心规则

### 资源与动作

- **换入（swap）**：把某专家换入某张卡（顶掉当前驻留专家），计 1 次换入额度。
- **跨卡送算（cross）**：token 的归属卡未驻留目标专家、但另一张卡驻留时，
  把该 token 送到另一张卡算；每个「token × 专家」组合计 1 条跨卡额度。
- **本地实算（local）**：专家正驻留在归属卡，零成本。
- **省算（skip）**：每个 token 至多省 1 个专家，且仅当误差界达标。

### 省算误差界

省掉专家 `e`（合成系数 `c_e`）时，输入分量满足 `|x_i| ≤ 1`，逐分量最坏误差：

```
误差上界 = |c_e| · max_j Σ_i |W_e[j, i]|
        = |c_e| · 专家矩阵最大绝对行和
```

只有该上界 `≤ token 的逐分量误差上限` 时才允许省算；超过上限就必须实算。
多个省算专家的误差界逐分量相加，作为该 token 输出的总误差界。

### 规划目标（字典序）

1. 交付尽可能多的 token；
2. 其中完整计算（无省算）的 token 尽可能多；
3. 跨卡送算条数尽可能省（边缘跨卡通信更昂贵）；
4. 换入次数尽可能省。

规划器用带记忆化的深度优先搜索（token 级 + 专家级两层递归），状态只依赖
当前位置、驻留快照和剩余额度，可安全跨前缀复用。6 个 token 规模下毫秒级返回。

### 开批与无解

- 网关先求「全交齐」方案；**双限内能交齐才开批**，否则返回 `409` 不动 worker，
  并在响应里附上能交付最多 token 的部分最优解。
- 部分模式允许整体放弃 token（标记 `unfinished`），已交付输出照常可查。

### 换入失败模拟

- 开批请求可带 `fail_swap_index`（1 起算），让第 N 次换入调用失败。
- 失败**照计一次换入额度**；两张卡驻留保持不变，已冲出的实算结果保留。
- 网关按**剩余额度只重排未交付项**：失败前已实算/已省算的专家通过
  `precomputed` / `pre_skipped` 复用，不重复送算、不重复计费。
- 重排仍无法交付的 token 标 `unfinished`，其余正常交付、立即可查。

### 按专家成批实算

执行器把规划动作以 swap 为驻留硬边界分段，同一驻留期内同 `(卡, 专家)` 的
compute 合成一批调用 worker；任何 compute 发出时该卡必然正驻留目标专家。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 网关文档（含初始驻留设置）
open http://localhost:8000/docs
```

`docker-compose.yml` 启动三个服务：`worker-a`（初始驻留专家 0）、
`worker-b`（初始驻留专家 1）、`gateway`（映射到宿主 8000 端口）。

## 主要接口

| 方法/路径 | 说明 |
|-----------|------|
| `POST /session` | 指定两卡初始驻留专家并重置全部状态 |
| `POST /batch/plan` | 只规划不开批，返回最优方案与用量（无副作用） |
| `POST /batch/open` | 开批执行；可带 `fail_swap_index` 模拟换入失败 |
| `GET /batch` | 批次状态、用量、驻留、规划/执行日志、所有 token 汇总 |
| `GET /tokens/{id}` | 单 token 输出、误差界、实算/省算专家 |
| `GET /health` | 健康检查 |

worker 侧另有 `POST /swap`、`POST /compute`、`POST /reset`、`GET /card`。

### 请求体示例

```json
{
  "swap_limit": 2,
  "cross_limit": 0,
  "fail_swap_index": 1,
  "tokens": [
    {
      "token_id": "t1",
      "home_card": "A",
      "vector": [0.1, -0.2, 0.3, -0.4],
      "experts": [0, 2],
      "coefficients": [0.5, 0.5],
      "error_cap": 0.01
    }
  ]
}
```

校验规则：至多 6 个 token；向量维度为 4 且分量在 `[-1,1]`；两个专家必须不同；
系数与专家一一对应；`error_cap` 严格为正。

## 本地试跑（无 Docker）

```bash
# 依赖装到独立目录（系统 Python 受 PEP 668 限制时）
python3 -m pip install --target /tmp/pylibs -r requirements.txt

PYTHONPATH=/tmp/pylibs CARD_ID=A INITIAL_EXPERT=0 \
  python3 -m uvicorn app.worker:app --port 8011
PYTHONPATH=/tmp/pylibs CARD_ID=B INITIAL_EXPERT=1 \
  python3 -m uvicorn app.worker:app --port 8012
PYTHONPATH=/tmp/pylibs \
  WORKER_A_URL=http://127.0.0.1:8011 WORKER_B_URL=http://127.0.0.1:8012 \
  python3 -m uvicorn app.gateway:app --port 8010

PYTHONPATH=/tmp/pylibs python3 -I scripts/demo.py --base http://127.0.0.1:8010
```

## 测试

```bash
PYTHONPATH=/tmp/pylibs python3 -m pytest tests/ -v
```

- `tests/test_planner.py`：规划器纯逻辑（换入/跨卡/省算合法性、每 token 至多
  一省、双限无解、部分交付、重排复用、6 token 性能）。
- `tests/test_gateway_integration.py`：网关 + 打桩 worker 的端到端流程，含
  无解 409、加权求和、成批、跨卡计数、换入失败后省算恢复、余额耗尽标未完成、
  已交付随时可查。

## 实测结果（本地三进程 HTTP 试跑）

- 17 个 pytest 用例全部通过；额外 500 组随机场景的动作流全部满足驻留合法性、
  双限不超标、每 token 至多一省、成本计数一致。
- 真实三进程 `scripts/demo.py` 验证：
  - 无解批次返回 `409`，worker 未被触碰；
  - 正常批次 3 个 token 中专家 0 的三条在同一驻留期成一批实算，加权求和数值
    与独立 NumPy 复算一致，完整计算 token 误差界为 `0`；
  - 注入第一次换入失败后：失败照计、卡 A 驻留保持专家 0，重排用剩余 1 次
    换入救回必须完整计算的 token，另外两个 token 走「本地实算 + 省算」交付，
    误差界 `0.2384`（= `|0.1| × 专家1最大绝对行和`）且不超过各自 cap；
  - 失败前已冲出的专家 0 批次在重排中只实算一次，无重复送算。
- worker 单测：模拟换入失败返回 `503`、驻留与成功换入计数不变；对非驻留
  专家送算返回 `409`。

## 余项与设计取舍

- 状态保存在网关进程内存，未做持久化；`/session` 会重置批次，适合演示与单
  节点边缘部署，多副本网关需要外接状态存储。
- 双限资源的次级优先顺序取「先省跨卡、再省换入」；题目只要求双限内可行，
  若业务更看重换入代价，调整 `app/planner.py` 得分元组第 3、4 分量即可。
- 专家矩阵维度固定为 4 进 3 出（`app/experts.py` 常量），扩展维度只需改常量。
- 换入失败最多模拟一次（由 `fail_swap_index` 指定）；真实环境若需多次失败
  注入，可把该字段扩展为列表，重排循环已支持按余额反复收敛。
