# AutoResearch Program: Tiered VAM × LensWalk

> 本文档是本仓库自主研究（AutoResearch）的唯一权威规约（“研究宪法”）。
> 所有通过 `/goal` 启动的自主实验循环**必须严格遵守**本文档中的目标、权限边界、缓存严谨性规则、Keep/Discard 判定标准与熔断机制。

---

## 1. Research Objective & Target Architecture

在 **Visual Agentic Memory (VAM)** 的在线流式索引与持久化记忆底座上，融合 **LensWalk** 风格的按需动态观察能力，构建并系统优化以下 4 大核心机制，在 **OVO-Bench Backward Tracing（EPM / ASI / HLD）** 上实现显著超越原版 VAM 的准确率与证据校准表现，同时维持可控的视觉帧预算与查询延迟：

1. **Hot / Warm / Cold 分层视觉记忆**
   - **Hot**：连续高质量视频 clips，支持任意时间点与帧率重采样；
   - **Warm**：经 VAM online indexing & filtering 筛选的关键区间压缩 clips，保留局部重采样能力并显式标注被丢弃区间；
   - **Cold**：仅保留稀疏关键帧、event summaries、embeddings 及 temporal scope（严守“未观察到 ≠ 未发生”的认知边界）。
2. **渐进细化与层级聚合的 Chronology**
   - 入库先建轻量初始时间骨架（coarse event summary + keyframes + temporal scope）；
   - 每次主动观察后，以**不可变骨架 + 带溯源证据追加**的方式反向写回实体状态、sub-events、修正边界与新视觉证据；
   - 按需调用 VLM 聚合形成 `big event -> sub-event -> frames/clips` 层次化结构。
3. **存储层感知的 ReAct Planner + 差异化观察工具**
   - 先做 `memory_search`；若已验证的 chronology 足以回答则走 Fast Path 免重看视频；
   - 否则按目标所在存储层调度：`scan_observe`、`focus_observe`（含时间 bin 锚点）、`stitched_verify`（跨段异构 FPS 验证），Warm 限保留区间、Cold 限稀疏关键帧。
4. **独立 Evidence Sufficiency Judgment（4 态裁决器）**
   - 在输出最终答案前独立审核问题、精选 chronology、新视觉证据与存储层覆盖率，输出 `sufficient` / `need_more_observation` / `conflict_detected` / `insufficient_unrecoverable`，抑制 premature conclusion 与 evidence dilution，并杜绝 Cold 层空转。

---

## 2. Reference Baselines (Apples-to-Apples)

统一评测基线配置（对齐 VAM 论文与本地 EPM 297 实测）：
- **Chat / Planner / Inspector / Event Writer**：`google/gemini-3-flash-preview`（via OpenRouter）
- **Embedding**：`google/gemini-embedding-2`（3072-dim，via OpenRouter）
- **Indexing Defaults**：`VIDEO_FPS=0.5`，`VIDEO_SIMILARITY_THRESHOLD=0.88`，`VIDEO_EVENT_MAX_DURATION_S=60.0`，`EMBEDDING_FAIL_FAST=1`
- **Deterministic Decoding**：AutoResearch 期间 Planner / Inspector / Judge 尽量保持 `temperature=0.0` 以压低方差。

| Source | EPM (297) | ASI (148) | HLD (186) | BT Avg | Notes |
|---|---:|---:|---:|---:|---|
| VAM Paper (`arXiv:2605.16481v1`, Table 1) | 62.29% | 66.22% | 45.16% | 57.89% | `max_event_dur=300s`, 原版 `agent_search` |
| End-to-End `Gemini 3 Flash` (Paper Table 1) | 58.92% | 76.35% | 52.15% | 62.47% | 无记忆框架裸跑 |
| Local Baseline (Current ReAct Planner) | **62.13%** (169/272) | *running* | *running* | *pending* | 剔除 25 条硬 402；`ok_acc=64.75%` (`169/261`) |

*(待后台 ASI 148 + HLD 186 跑完后，立即回填上表并冻结 `experiments/dev_split.json`。)*

---

## 3. Dual-Track Execution Mode（双轨制）

本项目采用**架构搭建与自主调优分离的双轨制**：

- **Track A — 架构 Phase 落地（人机规划驱动）**：
  - 涉及底层存储 Schema、Hot/Warm/Cold 媒体管理、Chronology 数据表结构、新增工具接口或独立 Judge 状态机等大架构改动，必须先通过 `/plan` 产出设计方案并由 PI 确认后再实现，并通过完整单元测试。
- **Track B — AutoResearch 自主优化循环（`/goal` 驱动）**：
  - 在已稳定的代码骨架上，围绕单变量策略、Prompt 机制、采样/过滤参数、写回规则、Judge 判定标准与消融实验，在独立实验分支（`exp/...`）上自动循环迭代。
  - **试跑要求**：首次启动先跑 **3 轮试跑（Pilot）** 验收链路、成本与合规性；确认无误后，每批放开 **6–8 轮**。

---

## 4. File Permissions（权限白名单与红线）

### Mutable（AutoResearch 循环允许修改）
- `vam/retrieval/`（Planner、Tool Executor、Sampler、Chronology/FrameStore、Judge）
- `vam/prompts.py`
- `vam/video.py`
- `vam/config.py`
- `tests/`（只允许新增/扩展测试，不得删除或弱化已有断言）
- `experiments/results.tsv`、`experiments/experiment_log.md`（仅追加记录）

### Read-Only（严禁 AutoResearch 修改）
- 评测打分与防未来泄漏逻辑（[run_ovobench_vam.py](file:///data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory/run_ovobench_vam.py) 中的 `clip_video`、`parse_prediction`、`validate_index_result`、`validate_query_result`、`max_indexed_t > realtime` 校验）
- 固定数据切分清单：`experiments/dev_split.json` 与 `experiments/heldout_split.json`
- 原始数据集与历史基线结果文件（`results/*.raw_backup.jsonl`、已完成的基线 jsonl）
- `program.md` 本身（仅由人类 PI 修改）

---

## 5. Dataset Split & Evaluation Protocol

### 5.1 Dev / Held-out 切分原则
- **Dev 集（`experiments/dev_split.json`，共 30 题）**：
  - 构成：**`EPM (10) + ASI (10) + HLD (10) = 30 题`**；
  - **按视频严格隔离**：同一视频的所有样本必须全部落在同一集合，Dev 与 Held-out 零视频重叠；
  - **分层代表性**：兼顾短视频（`<60s`）、中视频（`60–180s`）、长视频（`>=180s`），且混合基线做对题（防回归）与基线做错/拒答题（测提升空间）。
- **Held-out 集（剩余全部 EPM/ASI/HLD 视频与样本）**：
  - AutoResearch 循环期间**绝对禁止查看 Held-out 错题日志或针对其调优**；
  - 仅在 Dev 集累计取得阶段性显著收益（如完成某个大模块或累计净增 `>= +3` 题）后，由 PI 决定触发一次盲测终审。

### 5.2 三层漏斗评测（Evaluation Gates）
- **Gate 0 — 免费单元测试（必过，秒级）**
  ```bash
  /data/lanruya/miniconda3/envs/vamenv/bin/python -m unittest discover -s tests -v
  ```
  未通过 Gate 0 **严禁**发起任何真实 API 评测。
- **Gate 1 — 快速 Dev 集评测（每轮 AutoResearch 主反馈）**
  ```bash
  bash scripts/eval_autoresearch_dev.sh
  ```
  *(脚本将在 Dev 集冻结时同步落地，固定执行 30 题 Dev 集并输出汇总指标与失败样例清单。)*
- **Gate 2 — Held-out 盲测 / 全量消融（里程碑验收）**
  仅在 PI 批准的里程碑节点运行，报告完整的端到端耗时、存储占用与分任务准确率。

### 5.3 缓存复用的 4 条科学严谨性硬规则
1. **前缀切片缓存（`prefix.mp4`）**：按 `(video_path, mtime/size, realtime)` 缓存且强校验 `duration <= realtime + 0.1s`，永久安全复用。
2. **只读索引快照 + 每次深拷贝（Copy-on-Write）**：初始索引库作为只读 Golden Snapshot 存放；每轮评测前拷贝到独立临时目录运行，Chronology 反向写回只作用于临时副本，跑完销毁，**杜绝跨轮记忆污染**。
3. **索引指纹自动失效（Index Fingerprint）**：缓存 key 必须绑定 `hash(video, realtime, indexing_code_ver, embed_model, vlm_model, fps, sim_thresh, event_max_dur, tier_policy, initial_chronology_prompt_hash)`；改动任何索引/分层逻辑时指纹自动变化并触发重建，**严禁复用脏索引**。
4. **单样本严格隔离 & 端到端口径分离**：常规 OVO-Bench 评测坚持一题一库防未来泄漏；最终消融/汇报表格必须单独如实统计真实端到端索引时间与存储开销，不得将缓存命中的 `0s` 报为系统总延迟。

---

## 6. Metrics & Keep / Discard Rules

每轮 Gate 1 评测必须在 `experiments/results.tsv` 中记录：
- `total_correct`（`/30`）与 `total_acc`
- 分任务正确数：`epm_correct`（`/10`）、`asi_correct`（`/10`）、`hld_correct`（`/10`）
- 失败与拒答观测：`error_count`、`invalid_402_count`、`parse_error_count`、`insuff_count`
- 效率与成本护栏：`avg_observed_frames`、`avg_planner_turns`、`avg_query_s`、`index_cache_hit`

### Keep 条件（同时满足以下 4 条才允许 `git commit` 保留）
1. **零工程故障**：Gate 0 全绿；Gate 1 中 `error_count == 0` 且 `invalid_402_count == 0`。
2. **主指标达标（二选一）**：
   - **精度提升路径**：`total_correct >= best_correct + 2`（净增至少 **2 题 / +6.67%**，过滤单题随机抖动），且 `avg_observed_frames <= 1.30 * baseline_avg_frames` 且 `avg_query_s <= 1.30 * baseline_avg_query_s`；
   - **效率提升路径**：`total_correct >= best_correct`（准确率零回退），且 `avg_observed_frames <= 0.85 * best_avg_frames` 或 `avg_query_s <= 0.85 * best_avg_query_s`（下降 **>= 15%**）。
3. **无单任务严重崩塌**：EPM / ASI / HLD 任一子任务不得相对当前最佳版本骤降超过 2 题（防止牺牲一个任务去刷另一个任务）。
4. **泛化合规**：改动必须是通用机制/策略改进，**严禁**针对 Dev 集中具体题目、特定物体名或特定视频编写特例规则或 Prompt hack。

### Discard 处理
- 任何未满足 Keep 条件的实验：
  1. 仍必须如实将结果追加到 `experiments/results.tsv`（`decision=discard`）并在 `experiments/experiment_log.md` 记录原因与失效教训；
  2. 回滚所有被修改的代码文件（保留 `experiments/results.tsv` 和 `experiments/experiment_log.md` 的实验记录），回到上一版 Keep 的 clean commit 再开启下一轮。

---

## 7. Per-Iteration Loop Discipline & Circuit Breakers

### 每轮标准步骤
1. **Diagnose**：读取 `experiments/results.tsv`、`experiments/experiment_log.md` 及上一轮 Dev 错题明细，定位 1 个具体失败模式（如：召回遗漏、无时间戳误判先后、抽帧过稀、过早下结论、HLD 强答幻觉、Cold 层空转）。
2. **Hypothesize**：提出 1 个清晰、单变量、可证伪的假设，并写明预期改善哪类错题以及对帧数/延迟的影响。
3. **Implement**：仅修改白名单内必要文件，并为新行为补充单元测试。
4. **Verify**：依次运行 Gate 0 → Gate 1。
5. **Log & Decide**：写入 `results.tsv` 与 `experiment_log.md`；按第 6 节规则执行 `git commit`（Keep）或代码回滚（Discard）。

### 强制熔断条件（满足任一条立即停止并向 PI 汇报）
- 达到本批次最大轮数上限（**Pilot 试跑 = 3 轮**；**正式批次 = 6–8 轮**）；
- 连续 **4 轮** `discard` 无进展（停止盲试，输出深度错题归因报告，等待 PI 介入调整思路或进入 `/boost` 诊断）；
- 触发 **HTTP 402 / 余额不足**（worker 退出码 `42`）或单轮 `error_count >= 2`；
- 发现评测脚本、数据或缓存指纹本身存在 bug（先修基础设施并告知 PI，不带着坏指标继续循环）。

---

## 8. Research Backlog（优先级路线图）

### Phase 1：观察精度与工具语义增强（低风险、高收益起步）
1. **时间戳 bin 锚点注入**：借鉴 LensWalk `BaseVideoObserver`，在视觉检查器图文消息中按时间窗标注 `"Frames from [s to e]:"`，修复无时间戳导致的时序/先后误判（重点提升 ASI / EPM）。
2. **Hot/Warm 真实视频重采样器（`TieredVideoSampler`）**：基于 `MediaTierManager` 实现 Hot 连续 clip、Warm 关键区间压缩 clip、Cold 稀疏关键帧三层路由，移植 LensWalk 预算缩放采样逻辑，并透传 `tier` 与 `coverage_status`（`full_clip` / `partial_warm_clip` / `dropped_in_warm` / `sparse_cold_keyframes`）。
3. **观察动作升级**：将现有 Planner 工具对齐为 `memory_search`、`scan_observe`（受预算上限约束的并行切片扫描）、`focus_observe`（高 fps/高分辨率精查）、`stitched_verify`（跨段异构 fps 拼接验证）。

### Phase 2：可演化 Chronology 与 Fast Path
4. **SQLite 增量持久化 + 层级 Chronology 表结构**：替换全表重写持久化，支持 `big_event -> event -> sub_event -> observations/entities` 层级关系与实体状态表（参考 LensWalk Subject Registry 但去除 15 条上限与覆写 bug）。
5. **不可变骨架 + 溯源追加写回**：观察结果作为带 `tier / fps / observed_intervals / confidence` 的客观事实追加写回，冲突保留而非覆盖；放开已验证 Chronology 的 Fast Path 免重看路径。

### Phase 3：独立 Evidence Sufficiency Judge 与全面消融
6. **独立 4 态 Evidence Sufficiency Judge**：在 `propose_answer` 落地前审核充分性、冲突与覆盖率，重点攻克 **HLD 幻觉拒答** 与 EPM/ASI 的 **premature conclusion / evidence dilution**，并在 Cold 层已查尽时直接终止避免死循环。
7. **系统消融实验（Gate 2 Held-out 验收）**：
   - `Baseline (VAM ReAct)` vs `+Tiered Sampler & LensWalk Observers` vs `+Chronology Write-back` vs `+Independent Judge`；
   - Hot/Warm/Cold 不同时间窗口与存储压缩率下的精度–存储–延迟 Pareto 曲线。
