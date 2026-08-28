# VAM ReAct Planner 修改实施方案

## 1. 文档用途

本文档用于指导 Codex 修改 Visual Agentic Memory（VAM）的检索与决策流程。执行者应把本文档当作工程实施规格，而不是概念性建议。

本次修改的核心目标是：将当前以固定检索流程、跨源加权和阈值判断为主的实现，改造成由模型动态选择检索与观察动作的 ReAct-style Planner。Embedding 仍然保留，但只作为 Planner action set 中的一种候选召回工具，不再直接决定候选是否正确。

执行过程中必须保留 VAM 已有的在线索引、层级记忆以及原始视觉帧存储能力。本次修改集中在查询理解、候选召回、视觉检查、证据管理和最终决策层，不创建新 benchmark，不重写无关模块，也不引入训练流程。

---

## 2. 当前问题

当前系统的主要问题不是 embedding 本身无效，而是不同证据源被固定流程过早合并。Frame embedding、event、summary 和 visual inspection 的输出具有不同语义，却被统一转换为可加权或可阈值判断的分数，导致某个分数在不适合的问题中占据主导地位。

已观察到的典型失败包括：查询狐狸时，真实狐狸帧的 embedding 排名较低，熊的画面反而排在前面；同时系统曾产生 `score = 0.579`、`inspection = "no visual evidence of a fox"`、`found = true` 这类内部结论互相冲突的结果。这说明检索相似度、视觉观察和最终状态没有清晰分层，`found` 可能由综合分数直接生成，而不是由完整证据链决定。

需要解决的不是“永远降低 embedding 权重”，因为换一种问题后 embedding 可能重新变得重要。真正需要移除的是固定、全局、与问题类型无关的证据融合规则。

---

## 3. 目标架构

目标流程如下：

```text
Question
  -> Planner 分析问题与当前证据
  -> Planner 选择一个 action
  -> Tool 执行动作并返回结构化结果
  -> Evidence State 更新
  -> Planner 决定继续搜索、观察、调整范围或回答
  -> Answer + evidence intervals
```

必须严格区分以下三层：

1. **Candidate Retrieval**：回答“哪些位置可能相关”。
2. **Evidence Acquisition**：回答“这些位置实际显示了什么”。
3. **Planner Decision**：根据问题类型、候选、观察结果和剩余预算决定下一步。

Embedding similarity、文本相关度和视觉观察结果不得再被默认视为同一量纲。工具返回各自的原始信息，Planner 基于证据语义决策，而不是对所有分数套用一个固定公式。

视觉检查中的 `support`、`contradict` 和 `uncertain` 只描述当前采样结果，不具有单独的最终裁决权。视觉否定可能来自抽帧过稀、目标位于相邻帧、遮挡或视觉模型误判；Planner 可以选择扩大区间、提高采样密度、检查其他候选或切换检索源。

---

## 4. 非目标

本次修改不做以下工作：

- 不替换或重新训练现有 embedding 模型。
- 不重写在线索引和层级记忆构建流程。
- 不删除原始帧、event 或 summary 数据源。
- 不创建新的 benchmark；优先使用现有 benchmark 和已知失败样例测试。
- 不让 LLM 直接读取一组异构分数后隐式完成“加权融合”。
- 不一次性重构整个仓库。
- 不把单次视觉否定设置成无条件的一票否决。

---

## 5. Planner Action Set

第一版只实现最小闭环，稳定后再增加动作。所有 action 必须使用结构化输入和结构化输出。

### 5.1 第一阶段必须实现的动作

#### `embedding_search`

用途：使用现有 embedding 能力召回候选帧或候选时间段。

输入示例：

```json
{
  "query": "a small orange fox appearing",
  "source": "frame",
  "top_k": 10
}
```

输出示例：

```json
{
  "candidates": [
    {
      "candidate_id": "frame-127",
      "source": "frame",
      "start_sec": 127.0,
      "end_sec": 127.0,
      "retrieval_score": 0.302,
      "metadata": {}
    }
  ]
}
```

约束：

- 该工具只能生成候选。
- 不能输出最终答案。
- 不能根据 similarity 直接生成 `found=true`。
- `retrieval_score` 只能在同一检索源、同一次查询的候选内部辅助排序。

#### `visual_inspect`

用途：读取候选区间的原始视觉内容，生成当前采样下的观察结果。

输入示例：

```json
{
  "candidate_ids": ["frame-127"],
  "query": "Is a small orange fox visible?",
  "sampling": {
    "before_sec": 2.0,
    "after_sec": 2.0,
    "fps": 1.0
  }
}
```

输出示例：

```json
{
  "observations": [
    {
      "candidate_id": "frame-127",
      "verdict": "uncertain",
      "description": "An orange animal is partly visible, but the species cannot be confirmed.",
      "observed_intervals": [[125.0, 129.0]],
      "confidence": 0.55
    }
  ]
}
```

约束：

- `verdict` 只能是 `support`、`contradict` 或 `uncertain`。
- `verdict` 表示当前观察结果，不直接等价于最终 `found`。
- `description` 必须描述看见了什么，不能只返回分数。
- 必须记录实际观察的时间区间和采样参数。

#### `answer`

用途：在 Planner 判断证据足够时结束循环并回答。

输出示例：

```json
{
  "answer": "The fox appears around 122–127 seconds.",
  "evidence_candidate_ids": ["frame-122", "frame-127"],
  "evidence_intervals": [[122.0, 127.0]],
  "reason": "The selected intervals contain visual observations supporting the answer."
}
```

约束：

- 对视觉事实问题，答案必须关联已观察的候选或时间区间。
- 如果证据不足，Planner 应返回明确的 insufficient-evidence 结果，不得仅凭最高 embedding similarity 强行回答。

### 5.2 第二阶段增加的动作

#### `memory_search`

分别搜索 event、summary 或其他文本记忆。各 source 独立返回候选和 source-local score，不进行跨源统一排序。

#### `expand_interval`

围绕现有候选扩大时间范围或提高采样密度，用于处理目标位于相邻帧、短暂出现或当前视觉观察不确定的情况。

#### `scan_timeline`

当 embedding 或文本记忆无法提供可靠候选时，对较大视频区间分片扫描，作为主动回退动作。

#### `compare_candidates`

把多个候选放在同一次视觉上下文中进行相对比较，例如区分狐狸和熊，避免每个候选独立打分导致的尺度漂移。

---

## 6. 建议的数据模型

实际字段名称可根据仓库现有 Pydantic/dataclass 风格调整，但语义必须保持一致。

```python
class Candidate:
    candidate_id: str
    source: str
    start_sec: float
    end_sec: float
    retrieval_score: float | None
    query: str
    metadata: dict


class VisualObservation:
    observation_id: str
    candidate_id: str
    verdict: Literal["support", "contradict", "uncertain"]
    description: str
    observed_intervals: list[tuple[float, float]]
    sampling: dict
    confidence: float | None


class EvidenceState:
    question: str
    candidates: dict[str, Candidate]
    observations: list[VisualObservation]
    action_history: list[dict]
    remaining_budget: dict


class PlannerAction:
    name: Literal[
        "embedding_search",
        "visual_inspect",
        "memory_search",
        "expand_interval",
        "scan_timeline",
        "compare_candidates",
        "answer",
    ]
    arguments: dict
```

不得用单个 `score` 字段同时表示检索相关度、视觉可信度和最终答案可信度。不得让互相矛盾的 `inspection` 和 `found` 字段同时存在且没有解释。

---

## 7. Planner 循环

目标伪代码：

```python
state = EvidenceState(question=question, ...)

for turn in range(max_turns):
    action = planner.next_action(compact_state(state))
    validate_action(action, state)

    if action.name == "embedding_search":
        result = embedding_search_tool(**action.arguments)
    elif action.name == "visual_inspect":
        result = visual_inspect_tool(**action.arguments)
    elif action.name == "memory_search":
        result = memory_search_tool(**action.arguments)
    elif action.name == "expand_interval":
        result = expand_interval_tool(**action.arguments)
    elif action.name == "scan_timeline":
        result = scan_timeline_tool(**action.arguments)
    elif action.name == "compare_candidates":
        result = compare_candidates_tool(**action.arguments)
    elif action.name == "answer":
        return validate_and_finalize_answer(action, state)

    state = update_evidence_state(state, action, result)

return finalize_insufficient_evidence(state)
```

Planner 只能看到紧凑、结构化的 state summary，不要在每轮重复注入全部帧、全部 caption 或完整历史。原始帧由观察工具按需读取，Planner 接收观察摘要、候选标识和时间区间。

---

## 8. Planner 决策原则

Planner prompt 和 action validator 至少应体现以下规则：

1. 先判断问题需要哪类证据：视觉属性、实体存在、事件语义、时间关系或跨区间实体连续性。
2. Embedding search 用于缩小范围，不等价于事实确认。
3. Event 和 summary 更适合语义与事件线索，但不能自动覆盖原始视觉观察。
4. 单次 visual inspection 只代表当前采样结果；出现冲突时可以重采样、扩展区间、比较候选或切换 source。
5. 不允许比较不同 source 的原始分数大小来直接选择最终候选。
6. 每次行动必须带有目的，例如“召回候选”“验证颜色”“扩大相邻区间”。
7. 达到调用预算后必须回答或明确返回证据不足，不能无限循环。

---

## 9. 代码修改策略

在开始编辑前，Codex 必须先阅读仓库内的 `AGENTS.md`（如果存在），运行 `git status --short`，并使用 `rg` 确认实际函数和调用关系。下述文件位置来自现有调试记录，只能作为定位线索，不能在未检查源码的情况下假设接口完全一致。

### 9.1 `vam/retrieval/frame_store.py`

预期修改：

- 保留现有向量检索、cosine distance 和 top-k 召回能力。
- 将输出明确转换为 Candidate 列表。
- 保留原始 source 和 source-local retrieval score。
- 找出并移除“similarity 超过阈值即得到最终 found”的路径。
- 不在该模块完成跨 frame/event/summary 的最终融合。

### 9.2 `vam/retrieval/agent_search.py`

预期修改：

- 将其改造成 Planner 与 action tools 的调度入口，或新增独立 planner 模块后由该文件调用。
- 把现有一次性 search/inspect/found 流程拆成多轮状态机。
- 保存 action history、候选、观察结果和剩余预算。
- 将 `image_query_emb`、`top_k`、`inspect_k`、threshold 和 source selection 暴露为 action 参数或工具内部参数，而不是固定全局决策。
- 最终 answer 必须引用 evidence candidate 或 interval。

### 9.3 视觉检查模块

根据仓库实际位置定位当前视觉 inspection 的生成和解析逻辑。

预期修改：

- 输出结构化 `verdict + description + observed_intervals + sampling`。
- 不从单次 inspection 直接生成最终 found。
- 保留失败原因和原始模型文本，便于调试解析失败。
- 对 malformed JSON、空响应和超时返回显式错误状态，不伪造正常观察。

### 9.4 新增 Planner 模块（如现有模块不适合承载）

推荐职责：

- 构造紧凑 EvidenceState。
- 定义 action schema。
- 调用 Planner LLM。
- 校验 action 名称、参数、候选引用和预算。
- 处理无效 action、重复 action 和达到 max turns 的情况。

不要让 Planner 模块负责视频解码、embedding 计算或底层数据库查询。

---

## 10. 分阶段实施计划

### Phase 0：建立基线与调用链

- 记录当前失败样例的输入、候选排名、visual inspection、最终 answer 和日志。
- 使用 `rg` 找到 `found`、综合 score、跨源融合和 inspection 的全部生成位置。
- 画出实际调用链，确认修改边界。
- 在修改前运行现有测试并保存结果。

完成标准：能够解释 `score = 0.579`、`inspection = "no visual evidence of a fox"`、`found = true` 分别在哪一层生成。

### Phase 1：拆分候选与最终判断

- 新增或统一 Candidate 数据结构。
- 让 embedding 检索只返回候选。
- 保留旧接口适配层，避免一次破坏所有调用方。
- 增加 Candidate 序列化和单元测试。

完成标准：embedding similarity 不再直接产生最终 `found`。

### Phase 2：结构化视觉观察

- 引入 VisualObservation 数据结构。
- 将视觉输出解析为 `support/contradict/uncertain` 和描述。
- 保留采样参数和时间区间。
- 为视觉模型空响应、错误 JSON 和超时增加测试。

完成标准：视觉观察与检索分数可以同时保存，但不会被提前压缩成一个 final score。

### Phase 3：最小 ReAct Planner

- 只开放 `embedding_search`、`visual_inspect` 和 `answer`。
- 实现多轮 Planner 循环、EvidenceState 和 max-turn budget。
- 对 Planner action 做严格校验。
- 为测试注入 deterministic mock Planner，避免单元测试依赖真实 API。

完成标准：狐狸失败样例中，Planner 能检查多个候选；当观察和召回结果冲突时，不会仅凭最高 similarity 直接结束。

### Phase 4：主动回退动作

- 加入 `expand_interval`、`memory_search`、`scan_timeline` 和 `compare_candidates`。
- 为重复动作和无进展循环增加检测。
- 设置每类 action 的调用预算。

完成标准：初始 top-k 不包含正确候选时，系统可以扩大区间、切换 source 或扫描时间线，而不是直接失败。

### Phase 5：现有 benchmark 评估

至少比较以下版本：

1. 当前 fixed weighted fusion 基线。
2. Candidate 与 observation 解耦版本。
3. 最小 ReAct Planner。
4. 加入主动回退动作的完整版本。

除准确率外，同时记录：平均 Planner turns、各 action 调用次数、总观察帧数、API 成本或 token、平均延迟、insufficient-evidence 比例，以及不同问题类型上的表现。

---

## 11. 测试要求

### 单元测试

- Embedding search 返回候选但不返回最终 found。
- 不同 source 的 retrieval score 不被直接进行全局大小比较。
- Visual inspection 可以稳定解析三种 verdict。
- `uncertain` 会保留为证据不足状态，而不是自动变成 true 或 false。
- Planner 引用不存在的 candidate_id 时被拒绝。
- Planner 超出 action budget 或 max turns 时安全结束。
- API 错误、超时、空内容和无效 JSON 不得被记录为成功观察。

### 集成测试

- 使用 mock Planner 固定执行 `embedding_search -> visual_inspect -> answer`。
- 使用 mock Planner 执行冲突后的 `expand_interval` 或第二候选检查。
- 验证 action history、候选、观察和最终 evidence intervals 全部写入日志。
- 验证旧的索引和数据库读取能力没有被破坏。

### 回归测试

- 保留当前狐狸/熊失败样例。
- 验证系统不再因为单个最高 embedding similarity 直接确认错误候选。
- 验证单次视觉 `contradict` 不会被硬编码成不可恢复的全局否定；Planner 仍可根据上下文选择复查。
- 在现有 benchmark 上比较修改前后的准确率与成本。

---

## 12. 日志与可观测性

每个 Planner turn 至少记录：

```json
{
  "turn": 2,
  "action": "visual_inspect",
  "arguments": {},
  "result_summary": {},
  "candidate_ids": ["frame-127"],
  "remaining_budget": {},
  "latency_ms": 0,
  "error": null
}
```

最终结果至少记录：

- question；
- answer；
- evidence candidate IDs；
- evidence intervals；
- 完整 action sequence；
- 每个 source 的原始候选排名；
- 每次 visual inspection 的描述和 verdict；
- 是否因 max turns、预算或错误结束。

不得只保留一个 final score，否则无法判断错误来自召回、观察还是 Planner。

---

## 13. Codex 执行约束

1. 先诊断和建立测试，再修改生产代码。
2. 每个 Phase 单独提交或至少保持独立 diff，禁止一次性完成所有重构。
3. 保留用户已有修改，不覆盖无关 dirty files。
4. 优先复用现有数据模型、LLM client、日志和测试基础设施。
5. 修改接口时提供最小兼容适配层，并标注后续删除条件。
6. 不引入未经验证的新依赖。
7. 不把真实 API Key、视频数据或数据库写入测试。
8. 单元测试使用 fake/mocked backend；真实 API 仅用于明确的集成实验。
9. 如果源码结构与本文档假设不一致，先报告实际调用链，再调整实施位置，不得凭文件名猜测。
10. 每阶段结束后运行相关测试、静态检查和一个已知失败样例，并汇报证据。

---

## 14. 最终验收标准

修改完成后必须满足：

- Planner 能根据问题和当前证据动态选择检索与观察动作。
- Embedding 是候选召回动作，而不是最终事实判断器。
- Frame、event、summary 和 visual observation 保持各自语义，不使用固定全局权重强行融合。
- `found` 或最终答案不再由单个 similarity threshold 直接决定。
- 视觉观察结果不会与最终状态无解释地冲突。
- 证据冲突时可以重新观察、扩展区间、检查其他候选或切换检索源。
- 初始召回失败时存在主动回退路径。
- 最终答案能够追溯到候选、观察和时间区间。
- 现有索引、层级记忆和数据存储能力保持可用。
- 在现有 benchmark 和狐狸/熊失败样例上完成修改前后对比。

---

## 15. 一句话总结

将 VAM 从“固定检索、跨源加权后再让模型确认”的流程，改造成“模型按需选择 embedding 检索、记忆搜索和视觉观察动作，并根据逐步积累的多源证据决定下一步”的主动视频理解系统。
