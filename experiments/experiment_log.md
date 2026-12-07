# AutoResearch Experiment Log

> 每完成一轮 Gate 1 评测，无论 `keep` 还是 `discard`，都必须在此追加一条简洁、客观的归因记录，防止跨轮/跨会话重复尝试已被证伪的假设。

## Entry Template

```markdown
### exp_XXX (YYYY-MM-DD HH:MM) | commit: <sha> | decision: baseline / keep / discard
- **Hypothesis**: <本轮唯一假设与针对的失败模式>
- **Changes**: <修改的文件与核心改动点>
- **Metrics (Dev 30)**: Total X/30 (XX.X%) | EPM X/10 | ASI X/10 | HLD X/10 | avg_frames=XX.X | avg_turns=X.X | avg_query_s=XX.Xs | err=0 | 402=0
- **Delta vs Best**: <对比当前最优 Keep 版本的净增减与翻转题号（如 +EPM:12, -ASI:501）>
- **Failure Analysis / Takeaway**: <为什么有效或为什么无效；下轮应该聚焦什么>
```

---

*(等待 ASI 148 + HLD 186 全量基线完成后，切分 `experiments/dev_split.json` 并写入 `exp_000` 基线记录。)*
