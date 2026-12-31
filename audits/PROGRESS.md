# 项目进度总览（老板固定入口）

> 只读审查员维护。**文件现状 > plan > docs**。所有审查文档在 `audits/` 命名空间，与施工代码隔离。
> **时点说明**：本文件主体停留在 2026-12-28 审查快照（53 测试、混合 RRF）；2026-12-31 混合检索已升级为 BM25 + 分数融合并有 91 项单测，现行口径以 `README.md` §5.1、`docs/e2e-record.md` §9 与代码为准。
> 每次审查先读本文件，延续而非重来；增量更新，不推倒重写。

---

## 当前快照

| 项 | 值 |
|---|---|
| 最近更新 | 2026-12-28 下午（第 2 轮审计后续：混合检索落地 + 文档清理 + A 级问题修复） |
| 总体完成度 | **约 95%**（核心功能齐；剩余：全量答案人工评估、图片去重是否应用、前端真点复测） |
| 当前焦点 | 验收彩排 + 回答质量抽检（Q07 漏答 / Q20 偏题已知） |
| 工作树 | `main`，大量未提交改动（HEAD ae05906），交付前需清理并提交 |

---

## 任务状态一览

| 任务 | 状态 | 技术/框架 | 依据文件 | 备注 |
|---|---|---|---|---|
| T0 环境/依赖 | ✅ 已完成 | uv + .venv / Py3.13.14 | `.venv/`、`requirements.lock.txt` | 53 测试全绿（2026-12-28） |
| T0b 组员/报告信息 | ✅ 已完成 | — | 本文件 / 报告封面 | 三人姓名学号已确认 |
| T1 在途改动评审 | ✅ 已完成 | — | 代码注释与测试留痕 | 历史报告已清理（见审计报告） |
| T2 配置单点化+状态重构 | ✅ 已完成 | dataclass + TypedDict | `src/agent/{config,state}.py` | 默认模型 qwen3-4b |
| T3 本地模型接入 | ✅ 已完成 | ollama qwen3-4b-rag（GPU）；HF 备选 | `src/llm/`、`models/` | 20 题 17 题生成 / 3 兜底 / 0 拦截 |
| T4 检索+verify+图编译 | ✅ 已完成 | LangGraph 12 节点 4 条件边；**混合检索 RRF + 双条件门控** | `src/agent/{tools,verify,graph}.py`、`src/retrieval/lexical.py` | hit_rate 0.70→0.80；53 测试；扩充标定暴露全库误放问题（§七） |
| T5 图片放大+可观测 UI | 🔄 进行中 | FastAPI+React 主界面 / Gradio 兜底 | `api/server.py`、`web/`、`app/app.py` | 浏览器真点未测 |
| T6 回归集+测试 | ✅ 已完成 | unittest | `configs/eval_questions.json`、`tests/` | v2 题集；Q03 锚点改正、Q15 无效数字清空 |
| T7 端到端记录 | ✅ 已完成 | run_benchmark.py | `docs/e2e-result.json`、`docs/e2e-record.md` | 2026-12-28 混合 k=8 结果 |
| T8 中期报告定稿 | ✅ 已完成 | python-docx + Word COM | `output/周益浩-孙鹏宇-明鑫亮.pdf` | 13 页，七章齐全（中间产物已清理） |
| T9 现场验收彩排 | ⬜ 未开始 | `scripts/start-ollama.ps1` → `scripts/start-api.ps1` | 本文档 / e2e-record | 截止 2027-01-06 |
| 离线建库（16 份） | ✅ 已完成 | PyMuPDF+BGE+Chroma | `data/extracted/`、`vectorstore/` | 1833 chunks / 849 figs |
| 图像标注 | ✅ 已完成 | VLM 人工看图 | `data/extracted/*/figures.jsonl` | 829 有描述；25 无效图块；20 未标（靠邻近文本入库） |

---

## 关键指标（2026-12-28 现行实测）

| 指标 | 值 | 来源 |
|---|---|---|
| 手册入库 | 16 份 / 1242 页 / **1833 chunks / 849 figs**（chroma 直查；874 抽出 − 25 无效） | `scripts/audit_grounding.py` |
| 图片去重 | 46 组/67 张可复现但**未应用**（`duplicate_of=0`，849 含重复） | `scripts/dedup_figures.py` 只读 |
| 检索命中率 | **0.800**（16/20，混合检索 + top_k=8）；纯向量基线 0.700 | `docs/e2e-result.json` |
| 兜底 / 拦截 | 兜底 3（Q17/Q18/Q19）；引用校验拦截 0（摘录兜底 0） | 同上 |
| 延迟 | p50 2415ms / p95 9202ms（4B GPU，混合 k=8；首题 50.9s 含冷加载） | 同上 |
| 单元测试 | **53 项全绿**（43 原有 + 7 混合检索 + 3 扩充标定完整性） | `python -m unittest discover -s tests` |
| 阈值标定（20 题） | 相关 0.509~0.724 / 无关 0.286~0.389；词面门控 0.25 | `scripts/calib_threshold.py` |
| **阈值复核（扩充 127 正例/30 负例/10 歧义）** | 现行阈值正例 120/127（94.5%）；负例误放 17/30；歧义 10/10；无零误放阈值组合 | `scripts/calib_expanded.py` → `docs/calib-expanded.json`、`docs/chunking-strategy.md` §七 |
| 已知负面 | Q07 漏答（只答束桨器）；Q20 语义偏题却过校验；全库无 filter top-1 文档 13/16；iPhone 跨品牌误答 | `docs/e2e-record.md` §6 |

---

## 待办优先级（滚动）

1. 🟡 回答质量全量逐条评估（当前抽查 4 条：Q07 漏答 / Q20 偏题已知；17 条模型答案未逐条评分）
2. 🟡 全库模式库外品牌误放（扩充标定 17/30）+ Q20 类跨产品歧义收口（产品/品牌校验、澄清）；Q07 答案完整性（提示词"逐条列全"或更大模型）
3. 🟡 补截图 + 图片放大浏览器真点验证（解锁 T5）
4. 🟡 现场验收彩排：`start-ollama.ps1` → `start-api.ps1` → `/api/status` model=ollama:qwen3-4b-rag → 正常/无关/复合各 1 题 + 断网备选（`AGENT_MODEL=minimind2`）
5. ⬜ 最终报告（2027-01-06，每人一份，≥5000 字）
6. ⬜（可选）图片去重落地：`dedup_figures.py --apply` + `python -m src.retrieval.build`（849→782，会重建图片索引）

---

## 已知废弃方案 / 清理记录（2026-12-28）

- 已删除过期文档：`implementation-report.md`（0.6B 时代快照）、`orchestration-langgraph-upgrade.md`（P0-1 已落地，其余为未实施计划）、`annotation-handover.md`（标注已完成）、`agent-skills-使用指南.md`（与本项目无关的工具指南）、`audits/2026-11-29_1553.md`（旧轮），以及 `configs/eval_questions.v1-broken.json`、`output/midterm-beautify-20261130/`、12 个过期 `scripts/probe_*.py`/`bench_e2e.py`/`classify_pdfs.py`。
- 已修：Q15 无效数字断言「30 秒」清空；Q03 锚点由目录页 `c0006` 改正文 `c0012`；`calib_threshold.py` Q20 误归无关题导致区间倒挂；`config.py` 无依据标定注释；Gradio 首页写死 1928/785；SPA 兜底路由目录穿越。
- 已落地：混合检索（`src/retrieval/lexical.py` + `DualIndex.search_chunks_hybrid` + 双条件门控 + `top_k=8` + 开关 `enable_hybrid_retrieval`）。

---

## 审查历史

| 轮次 | 时间 | 报告 |
|---|---|---|
| 1 | 2026-11-29 | 已清理（结论已并入第 2 轮） |
| 2 | 2026-12-28 | [2026-12-28_验收审计.md](./2026-12-28_验收审计.md)（A 级 6 / B 级 9 / C 级 5；后半日修复复核见文末） |