# 端到端实测记录

> **基线归属说明**：§1~§6 记录的是 **`v1-legacy` 原始基线库**（2026-12-28 17:05 混合检索 `top_k=8` 基线），输出 `docs/e2e-result.json` 与标定 `docs/calib-expanded.json` **作为 v1 基线保护文件原样保留、绝不覆盖**（`tests/test_store_router.py` 与 `store_router.out_path_for_store` 已保证非 v1 库评测输出自动改名隔离）。
> **§7 记录 2026-12-28 晚多向量库路由与 `v2-section` / `v3-compact` 的端到端切库实测**，对应落盘文件 `docs/router-api-e2e.json` 与跨库对比 `docs/store-comparison.v2-section.json`。

> 数据来源：`.venv\Scripts\python.exe scripts\run_benchmark.py qwen3-4b`
> 输出：`docs/e2e-result.json`（本文数字与该文件一致；逐题日志在 `var/bench-*.log`，不入库）
> 原则：没跑的写"未测"；负面结果如实保留；MockLLM 只验证链路，不代表回答质量。

## 1. 环境

| 项 | 值 |
|---|---|
| 日期 | 2026-12-28 |
| 模型 | `ollama:qwen3-4b-rag`（本机 ollama，Q4_K_M，GPU；`E:\ollama\serve-models`） |
| 嵌入 | `bge-small-zh-v1.5`（本地 `models/`） |
| 向量库 | Chroma 1.5.9：`manual_chunks` 1833 / `manual_figures` 849 |
| 检索 | 混合检索（向量 + 词面覆盖 RRF）+ 双条件门控；`top_k_chunks=8`、`hybrid_pool=20`、`rrf_k=60`、`min_lexical_coverage=0.25` |
| Python | 3.13.14（项目 `.venv`） |
| 启动 | `scripts\start-ollama.ps1` → `scripts\start-api.ps1`（或直接跑基准脚本） |

## 2. 评测集（`configs/eval_questions.json` v2，20 题）

16 份手册各 1 题操作步骤（带 `doc_filter` 限定产品）+ 2 无关问题（Q17/Q18）+ 1 空输入（Q19）+ 1 跨产品歧义（Q20）。

- `must_contain` 为人工选定的原文逐字片段，锚点 `_source_chunk` 必须**非目录页**且逐字包含全部片段
  （`scripts/reanchor_eval.py` 重锚时跳过 `section=目录`）。
- 2026-12-28 修正：Q03 锚点从目录页 `c0006` 改为正文 `c0012`；Q15 的 `numbers_must_appear: ["30 秒"]`
  在锚点原文中不存在，已清空。`numbers_must_appear` / `forbidden` 等字段无运行时消费者，仅作题面元数据，
  不构成评测断言——**评测口径以 `must_contain` + `_source_chunk` 为准**。
- v1 已废弃（单字集合匹配导致题目与"标准答案"错配，见 `gen_eval_questions.py` 文件头注释）。

## 3. 2026-12-28 结果（混合检索 + top_k=8）

| 用例 | 问题 | top-1 文档 | 结果 | 配图 | 耗时 ms |
|---|---|---|---|---|---:|
| Q01 | 如何调节手机屏幕亮度？ | oppo_coloros_guide | 模型生成（严格档） | 2 | 50944.0 |
| Q02 | 如何进入路由器管理页面？ | tplink_wifi6_router | 模型生成（严格档） | 2 | 2353.6 |
| Q03 | 3D 打印机如何进行打印预热？ | creality_ender3_v3se | 模型生成（严格档） | 2 | 2476.8 |
| Q04 | 手机如何隔空截屏？ | huawei_pura70_ultra | 模型生成 | 2 | 2244.3 |
| Q05 | 手表如何与手机配对连接？ | huawei_watch_gt4 | 模型生成（严格档） | 2 | 5141.7 |
| Q06 | 发射器和接收器如何配对？ | dji_mic2 | 模型生成（严格档） | 2 | 3860.9 |
| Q07 | 无人机首次使用需要移除什么？ | dji_mini4pro | 模型生成（严格档） | 2 | 809.6 |
| Q08 | 运动相机如何开机？ | dji_osmo_action5pro | 模型生成（严格档） | 2 | 797.4 |
| Q09 | 如何安装 microSD 卡？ | dji_osmo_pocket3 | 模型生成（严格档） | 2 | 1377.0 |
| Q10 | 打印机如何装入纸张？ | pantum_p3300 | 模型生成 | 2 | 9201.9 |
| Q11 | G1 机器人充电前有什么注意事项？ | unitree_g1 | 模型生成 | 2 | 4414.9 |
| Q12 | 给扫地机器人水箱加水有什么注意事项？ | roborock_g10s_pro | 模型生成（严格档） | 2 | 3920.0 |
| Q13 | 电饭煲如何拆下内盖板清洗？ | midea_mb_fb40e551 | 模型生成（严格档） | 2 | 1627.3 |
| Q14 | 笔记本如何连接 Wi-Fi 网络？ | lenovo_thinkpad_x1c_g12 | 模型生成 | 2 | 2261.2 |
| Q15 | 如何开启巨幕投影？ | aito_m9_cockpit | 模型生成（严格档） | 2 | 4723.1 |
| Q16 | 如何开启或关闭自动驻车？ | aito_m9_adas | 模型生成 | 2 | 3112.5 |
| Q17 | 红楼梦里贾宝玉为什么出家？ | — | 兜底话术（NO_RELEVANT_CHUNK） | 0 | 41.0 |
| Q18 | 今天股市大盘走势如何？ | — | 兜底话术（NO_RELEVANT_CHUNK） | 0 | 35.7 |
| Q19 | （空输入） | — | 兜底话术（EMPTY_QUESTION） | 0 | 1.7 |
| Q20 | 怎么把机器人从充电座上搬起来？ | roborock_g10s_pro | 模型生成（严格档，语义偏题，见 §6） | 4 | 2690.5 |

汇总（`docs/e2e-result.json`）：

| 指标 | 值 |
|---|---|
| retrieval_hit_rate（16 道操作题 top-1 文档正确 / 20） | **0.800**（16/20；与本轮前 0.700 对比见 §4） |
| 有召回用例 | 17（16 操作题 + Q20） |
| 兜底 | 3（Q17/Q18 无关、Q19 空输入） |
| hallucination_blocked（引用校验→摘录兜底） | 0 |
| p50 / p95 / max | 2415.2 / 9201.9 / 50944.0 ms |
| 单测 | 基线当时 **53 项全绿**（2026-12-28 17:05 实跑 `OK`）；**晚间接入多库路由与正文保护后更新为 76 项全绿（随后新增换库总变量解耦测试，现行 77 项）**，见 §7 |

> 说明：Q01 的 50.9s 含 BGE + Chroma HNSW + 4B 模型首次加载；p50/p95 含该冷启动首题（p95 取排序第 18 位）。
> 延迟为同机同日 but 非独占环境测量，不宣称精确基准。

## 4. 同日三轮 A/B（同机同题集，qwen3-4b-rag）

| 轮次 | 配置 | hit_rate | fallback | blocked | 模型生成 | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 基线 16:50 | 纯向量，top_k=6（优化前） | 0.700 | 5 | 2（Q12/Q20） | 13 | 1661.4 | 5745.5 |
| 混合 16:55 | 向量+词面 RRF，双条件门控，top_k=6 | 0.800 | 3 | 1（Q13） | 16 | 3051.8 | 10864.0 |
| 现行 17:05 | 混合，top_k=8 | **0.800** | 3 | 0 | **17** | 2415.2 | 9201.9 |

- 混合检索救回 Q07/Q08（纯向量下锚点 rank 9 / cos 0.529 低于 0.56 被拒）。
- top_k=6→8：Q13 从"模型拒答→引用校验失败"变为模型答对（多召回 1 个上下文块，上下文块 3→4；k=6 复跑 3 次均拒答，k=8 稳定作答）。
- 延迟与上下文噪声的代价：k=8 的 p50 仍高于基线（2415 vs 1661ms），且 Q20 的语义偏题答案（见 §6）需正视。

## 5. 阈值标定（2026-12-28 复算 `scripts/calib_threshold.py`，doc_filter 内 top-1 余弦）

| 分组 | 范围 | 说明 |
|---|---|---|
| 相关题（16） | 0.509 ~ 0.724 | 最低 Q07（0.509，top-1 是「高级智能返航」块）；正确锚点 0.469 |
| 无关题（2） | 0.286 ~ 0.389 | Q17 0.286 / Q18 0.389 |
| 歧义题（Q20） | 0.602 | 不计入分界（旧脚本误把它当无关题导致区间倒挂，已修） |
| 词面覆盖门控 | ≥0.25 放行 | 无关题全库最大覆盖 0.156 / 0.163；Q07 锚点覆盖 0.343 |

空档 `(0.389, 0.509)` 的中点约 `0.45`（脚本计算值）；**`0.56` 不在该空档内，而是高于相关最低 0.509 的人工上调保守工作点**（此处纠正旧文「0.56 落在空档内」的笔误，源码依据 `src/agent/config.py:77-80` 注释「人工选的保守工作点，不是公式算出来的（脚本中点 0.45）」）。`0.25` 也是人工在 20 题 2 道无关题最大词面覆盖 0.156/0.163 之上留余量选定的。

**⚠ 扩充标定集复核（2026-12-28，`docs/chunking-strategy.md` §七）**：上表只基于 20 题（2 负例）。在 127 正例 / 30 负例（含 15 条库外品牌产品）/ 10 歧义上复测：现行阈值正例命中 120/127（94.5%），但负例误放 **17/30**（库外品牌 13/15 被余弦放行）、歧义 10/10；正例源 chunk 余弦 p10=0.461、p50=0.573，负例最大余弦 p95=0.686——分布重叠，余弦/词面阈值扫描与联合网格均无零误放配置。因此 0.56 / 0.25 只能当“已限定产品（doc_filter）”的保守工作点，不能宣称对全库库外问题安全。

## 6. 人工抽查与已知限制（负面如实）

1. **Q07 答不全**：混合检索后锚点 `dji_mini4pro_c0009` 正确召回，模型答案仅「无人机首次使用需要移除束桨器。」，
   漏了同 chunk 的「移除云台保护锁扣」「展开飞行器」。引用校验通过（覆盖率 0.62），是模型截断/覆盖不全，非幻觉。
   需提示词加强（逐条列全）或更大模型；未在本次修改。
2. **Q20 语义偏题但通过校验**：问题「怎么把机器人从充电座上搬起来？」手册无对应说明，命中 roborock+unitree 两文档；
   模型输出「基座底板与基座主体按图示方式组装…」（第 5 块原文照抄），引用覆盖 0.9167 通过。
   暴露 `verify_citation` 是词面覆盖而非语义蕴含；且 Q20 配 4 张图（2 文档）。属于已知边界，候选改进：
   跨产品歧义澄清（interrupt/产品选择）或检索后按 top-1 文档收口。
3. **Q13 对上下文敏感**：混合 k=6 时模型说「手册中没有找到相关说明」（覆盖 0.10 → 摘录兜底）；
   k=8 时返回 4 个上下文块、答案正常。4B 小模型对块数量/顺序敏感，不能宣称鲁棒性。
4. **全库（无 doc_filter）检索**：16 题 top-1 文档正确率向量 13/16、混合 13/16；锚点进 top-4 向量 13/16 → 混合 15/16
   （`scripts/probe_hybrid_full.py`）。Q01「手机」跨 OPPO/华为歧义两版都未解决；「iPhone 15 怎么截屏？」
   纯向量余弦已达 0.682 被放行（已有缺陷，不因混合引入，也不在本轮修复）。
5. **回答质量只抽查 4 题**（Q07/Q08/Q13/Q20），未做 17 条逐条人工评分；Q11 类"答一条漏两条"历史上出现过。
6. **去重**：46 组 / 67 张重复只读可复现，但当前 `figures.jsonl` 的 `duplicate_of=0`，即当前 849 张入库**未应用去重**，
   与旧文档"874→807 已合并"不同；本次未改库（重建会覆盖图片标注与索引，需单独立项）。
7. **图片点击放大/前端交互**：逻辑单测通过，浏览器真点未在本次重测。

## 7. 多向量库路由切库与 v2 切分端到端实测（2026-12-28 晚）

### 7.1 测试原则与环境保护

- **v1 原库完整保留**：`vectorstore/` 与 `data/extracted/` 全程只读。实测 `python -m src.ingestion.build_index` 与 `python -m src.retrieval.build` 在不加 `--allow-overwrite-legacy` 时**均直接拒绝并返回退出码 `2`**（未覆盖任何文件）。
- **测试结束后状态还原**：所有持久化切换测试结束后，已通过 `scripts/switch-store.ps1 v1-legacy` 把**注册表 `default` 和运行中 API 的 `active`** 都恢复为 **`v1-legacy`**（与当前 README、`docs/vector-store-router.md` 声明的默认启动库一致）；测试期间临时挂载的别名库与冒烟小库均已注销（`unregister-store.ps1` 默认不删文件），临时冒烟目录已安全清理，最终注册表只保留 `v1-legacy`、`v2-section`、`v3-compact` 三个正式库。
- **真实推理**：LLM 走本机 Ollama（`qwen3-4b-rag:latest`，`http://127.0.0.1:11434` 实测在线）；前端用 **Playwright + 系统 Chrome**（`C:\Program Files\Google\Chrome\Application\chrome.exe`，不下载 Chromium），断言 DOM 与后端真实状态，不只靠截图。

### 7.2 API / 脚本 / Gradio / 前端全链路实测（24/24 通过，详见 `docs/router-api-e2e.json`）

| 测试类别 | 实测项 | 结果与关键数据 |
| --- | --- | --- |
| 启动与规模 | `GET /api/status` 就绪，返回 3 个注册库及 Chroma 真实入库规模 | `v1=1833片段/849图`、`v2=3042片段/791图`、`v3=2881片段/791图`（修复了此前从解析抽图总数误显 v1 为 874 图的问题，874 另存 `figures_extracted_total`） |
| API 热切 | `POST /api/stores/active` 分别切 `v2-section` 与 `v3-compact`（`persist=false`） | 返回 `active` 与 `stats` 对应新库，注册表 `default` 仍为 `v1-legacy` |
| 失败安全 | 切到不存在的库 `not-exist-xyz` | 返回 HTTP **404**，随后 `GET /api/status` 确认当前激活库**保持不变、未被破坏**（后端先预热新库索引与 `ManualAgent` 成功后才原子替换 `_RUNTIME`） |
| 持久化 | `persist=true` 切 `v2-section` 再切回 `v1-legacy` | 注册表 `default` 同步改为对应库，恢复后 `default=v1-legacy` |
| PS1 脚本 | `switch-store.ps1 v2-section -NoPersist` | 本地 API 热切至 `v2-section`，注册表 `default` 仍为 `v1-legacy` |
| PS1 脚本 | `switch-store.ps1 v3-compact`（默认持久化） | `default=v3-compact`，且运行中的 8000 端口 API 同步热切至 `v3-compact`（返回 `chunks=2881, figures=791`） |
| Gradio 回调 | `load_store_choices` / `on_store_change` | 返回全部 3 库；进程内切到 `v2-section` 后，运行中的 FastAPI 进程 `active` **不受干扰仍为 `v3-compact`**（进程隔离正确） |
| 三库真实提问 | 在 `v1-legacy`、`v2-section`、`v3-compact` 分别 `/api/chat` 提问「石头 G10S Pro 启动前需要清理地面上的什么？」 | 三库 HTTP 200，`store_id` 与当前库一致；`refs`/`figures` 的 `store_id` 归属当前库，图片 URL 均带 `?store=<id>` 且请求返回 200。v1 回答「各类线材（包括集尘座的电源线）和贵重物品」（1 refs/2 图）；v2 与 v3 回答「散落的线材、硬物、尖锐物体（如铁钉、玻璃）」（8 refs/2 图）——不同库检索上下文不同带来了真实不同的回答细节 |
| 跨库插图防串 | 取 v2 独有的新补图 `dji_mini4pro/images/dji_mini4pro_p015_f01.png`，分别指定 `?store=v1-legacy` 与 `?store=v2-section` 请求 `/api/figure` | `?store=v1-legacy` 返回 **404**（**不拿 v1 其他图顶替**），`?store=v2-section` 返回 **200**；目录穿越 `../../manifest.json` 被 `ValueError` 拦截 |
| React 前端（Playwright） | 打开 `http://127.0.0.1:8000/`，`[data-testid=store-select]` 下拉含 3 库；依次选 `v3-compact` → `v2-section`（并新建会话提问同一道题）→ `v1-legacy` | 每次切换后 DOM `value`、提示条 `[data-testid=store-notice]`（模板为 `已切换向量库：{active_label}（{chunks} 片段 · {figures} 插图）。…`）与后端 `/api/status` 的 `store.active` **三者一致**，无 `store-error`；在 `v2-section` 下提问得到非空回答「散落的线材、硬物、尖锐物体（如铁钉、玻璃）」，后端 `active` 确认为 `v2-section` |

### 7.3 端到端实测中抓出并已修复的真实代码 Bug（诚实记录）

1. **Gradio 切库回调 100% 报错且状态不一致（已修复）**
   - **现象**：首轮实测调用 `app/app.py::on_store_change("v2-section")` 返回 `**向量库切换失败**：'dict' object has no attribute 'store_id'`。
   - **根因**：`store_router.switch_store()` 的返回类型是 `status_payload()` 字典（`{active, default, items, ...}`），而 `app/app.py:68` 把返回值当成 `StoreSpec` 对象访问 `spec.store_id` / `spec.label`。更严重的是，`switch_store` 在抛错前**已经把进程内 `_ACTIVE_OVERRIDE` 改成了目标库**，导致「界面提示失败、后台路由却已切过去」的状态不一致。
   - **修复**：改为 `store_router.switch_store(...)` 执行后用 `store_router.get_store_spec(store_id)` 获取 `StoreSpec` 元信息再拼装提示；全库 Grep 核查了所有 `switch_store(` 调用点（`api/server.py`、`scripts/store_cli.py` 均无此误用）。
   - **验证**：在 `tests/test_store_router.py` 新增 `TestGradioStoreSwitchCallback` 2 项防回归单测，并在三库真实 `on_store_change` 调用中全部通过（返回正确的片段与插图数）。
2. **测试断言与前端真实文案不一致（非产品 Bug，修正测试）**
   - Playwright 首轮断言 `store-notice` 含 `store_id`（如 `v3-compact`）超时，查 API 日志发现请求早已 200 成功、`active` 已变，原因是前端提示条渲染的是中文显示名 `active_label`（`v3紧凑块离线复用库`）而非 `store_id`。改为按接口返回的真实 `active_label` 断言后通过。

### 7.4 脚本链路与参数透传实测

- **挂载第 4 库（外部/已有目录索引到路由）**：执行 `scripts/register-store.ps1 v2-alias-demo vectorstores\v2_section -SourceRoot vectorstores\v2_section\extracted -Label "v2挂载别名演示" -ReadOnly` → `store_cli.py list` 立即显示 **4 个库**（其中 `v2-alias-demo` 为只读、3042 片段/791 图）→ 执行 `scripts/unregister-store.ps1 v2-alias-demo` → 提示「已从路由注销 v2-alias-demo（磁盘文件完整保留，仅移出路由表）」，列表恢复 3 库，v2 目录完好。
- **补齐脚本参数透传缺口**：审计发现 `build-store.ps1` 原先未把底层 `store_cli.py build` 已支持的 `--limit-docs` 暴露为参数（且缺 `unregister-store.ps1` 包装脚本）。已补齐 `scripts/unregister-store.ps1`（支持 `-DeleteFiles` 显式选项，默认绝不删盘）与 `build-store.ps1` 的 `-LimitDocs`、`-ParentMax`、`-H2FlushThreshold` 透传（所有 `.ps1` 均带 UTF-8 BOM 供 Windows PowerShell 正确解析中文）。
- **离线复用冒烟建库实测**：用补齐后的脚本执行 `scripts/build-store.ps1 smoke-two -ReuseElements vectorstores\v2_section\extracted -LimitDocs 2 -ChunkMin 220 -ChunkMax 380 -Label "双文档冒烟测试库"` → 成功对 OPPO（24 子块）与 TP-LINK（94 子块）共 2 份手册建成 `smoke-two`（118 子块 / 212 图 / 60 父块，含 BGE 模型加载与嵌入总耗时 37.7s，`default` 仍保持 `v1-legacy`）→ 用 `unregister-store.ps1` 注销后清理临时目录。

### 7.5 全量单元测试

`.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests`：
**Ran 77 tests，结果 `OK`（全部通过）**（原 76 项 + 新增换库总变量/环境变量自动选库测试 1 项）。新增覆盖：路由注册表与任意多库（`test_store_router.py`）、换库总变量与 `RAG_*` 环境变量解析、测试统一经 `tests/store_test_config.py` 取库路径、parser_v2 正文句式豁免/水印抗干扰/跨库防回退（`test_parser_v2_prose.py` 6 项）、Gradio 回调返回类型防回归 2 项；原有 `test_graph_flow.py` 的图片用例改为真实临时 PNG 文件以匹配新的「只返回磁盘真实存在图片、杜绝坏链」保护。

<!-- E2E-HUMAN-SEC8:START -->
## 8. 人味针对性样例与任务 2 苹果质感 UI 实测（2026-12-28 21:39:33）

> 本节单测数更新为 **82 项 OK**（原 77 项 + 新增 `tests/test_human_eval.py` 5 项防捏造核验），上文 §7.5 的 77 项为当时时点值。

### 8.1 样例来源与防捏造核验

- 评测集：`configs/eval_human.json`（构建脚本 `scripts/build_human_eval.py`），**64 道正例 + 14 道负例**。
- 正例由我通读 16 份手册提取页正文后按用户真实口语逐份手写（16 份每份 4 题，问法含故障场景、疑问口吻、多子句追问、同义替换），与旧 20 题集 `eval_questions.json` 和扩充 127 正例集 `eval_expanded.json` **零问题重复**。
- 每条正例的 `must_contain`（原文锚点短语）与 `evidence` 均经脚本断言在声明物理页基准中存在、且落在该页**相邻 1~3 个非页码文本元素的顺序拼接窗口**内（防止跨段乱拼与目录「标题+页码」假命中）；判分用的 `check_any_of` 核心词每个都断言逐字出自该页原文。64/64 锚点短语在 **v1 与 v2 的单一 chunk 中都完整存在**。
- 负例 14 题专门包含 **「近似库外品牌」强干扰**（小米 SU7 哨兵模式、特斯拉 Model Y 胎压、联想拯救者 BIOS——库内都有极其相似的问界/ThinkPad 对应章节），比旧负例只问「苹果手机/食谱」更能考出真实串库风险。
- 测试链路：`scripts/run_human_eval.py`（一键 `scripts/run-human-eval.ps1`）用生产同款 `load_llm()`（ollama:qwen3-4b-rag，非 MockLLM）与 `ManualAgent.ask()` 完整跑 `retrieve → grade → generate → verify_citation → (extractive_fallback) → retrieve_images → assemble`；直调 `agent.ask` 不经 `ChatMemory`，**不写会话 SQLite，不改 API 激活库**。数据存 `docs/human-eval-summary.json` 与 `docs/human-eval.<store_id>.json`。

| 向量库 | Recall@K（top-8 含锚点） | 门控放行率 | 引用块含证据率 | 页码引用命中 | 模型直接答对率 | 降级摘录率 | 最终回复要点命中 | 平均耗时/题 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v1-legacy` | 92.19% | 95.31% | 81.25% | 89.06% | **35.94%** | 54.69% | **57.81%** | 3.169s |
| `v2-section` | 98.44% | 98.44% | 96.88% | 96.88% | **56.25%** | 40.62% | **76.56%** | 1.92s |
| `v3-compact` | 98.44% | 96.88% | 95.31% | 95.31% | **54.69%** | 39.06% | **73.44%** | 2.847s |

**负例（14 题，全库检索不加 `doc_filter`）实测**：

| 向量库 | 门控硬拒答率 | 综合正确拒答率 | 误放率（`false_accept`） |
| --- | --- | --- | --- |
| `v1-legacy` | 57.14% | 57.14% | **42.86%** |
| `v2-section` | 42.86% | 42.86% | **57.14%** |
| `v3-compact` | 42.86% | 42.86% | **57.14%** |

### 为什么「召回率高、模型直接答对率低」：真实失败案例（从 JSON 自动提取）

判分口径说明：模型在正例上生成后若触发 `CITATION_CHECK_FAILED` 等校验失败，LangGraph 会走 `extractive_fallback` 节点调用 `src/agent/verify.py` 的 `extractive_answer` **机械摘录原文句子**返回给用户。上表区分了「最终回复里是否含要点」与「模型直接答对（不经摘录兜底且命中要点）」，避免把程序降级摘录算作模型能力。

| 向量库 | 典型正例（检索已召回锚点但未答对） | 检索召回 | 是否走机械摘录 | 用户最终看到的回复（节选） |
| --- | --- | --- | --- | --- |
| `v1-legacy` | H003：石头滤网太脏了，我能不能直接拿手或者废牙刷把上面那层灰搓掉？ | 是 | 是（降级摘录） | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 晾干尘盒及可水洗滤网。 2. 打开滤网上盖，取出滤网。 3. • 建议两个滤网轮换使用。 |
| `v1-legacy` | H005：Mic 2 发射器指示灯变成蓝色一闪一闪的，跟接收器老配不上对，是不是机器坏 | 是 | 是（降级摘录） | 以下摘自手册原文（程序摘录，未经模型改写）： 1. DJI Mic 2 接收器 2. 发射器与接收器配对 3. 与DJI Mic 2 接收器连接状态 |
| `v1-legacy` | H007：Mic 2 菜单里有个“安全音轨”模式，它跟普通单声道有啥区别？关键时刻真能 | 是 | 是（降级摘录） | 以下摘自手册原文（程序摘录，未经模型改写）： 1. DJI Mic 2 发射器 2. DJI Mic 2 用户手册 3. DJI Mic 2 用户手册 |
| `v2-section` | H003：石头滤网太脏了，我能不能直接拿手或者废牙刷把上面那层灰搓掉？ | 是 | 是（降级摘录） | 以下摘自手册原文（程序摘录，未经模型改写）： 1. • 建议两个滤网轮换使用。 2. 1. 打开滤网上盖，取出滤网。 3. 3. 晾干尘盒及可水洗滤网。 |
| `v2-section` | H005：Mic 2 发射器指示灯变成蓝色一闪一闪的，跟接收器老配不上对，是不是机器坏 | 是 | 是（降级摘录） | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 若发射器与接收器断开，可 2. ▎与DJI Mic 2 接收器连接状态 3. 若发射器的统指示灯将处于绿灯 |
| `v2-section` | H010：没风的天在楼下广场练运动挡急停，听说刹车距离变长，具体得留多少米才安全？ | 是 | 否（生成但报错/未命中要点） | 抱歉，在已入库的 16 份产品手册中没有检索到与该问题相关的内容。 建议： - 换一种说法描述问题（例如把「连不上」改成「如何连接 Wi-Fi」） - 确认问题所属的产品是否在支持范围内 - |
| `v3-compact` | H003：石头滤网太脏了，我能不能直接拿手或者废牙刷把上面那层灰搓掉？ | 是 | 是（降级摘录） | 以下摘自手册原文（程序摘录，未经模型改写）： 1. • 建议两个滤网轮换使用。 2. 1. 打开滤网上盖，取出滤网。 3. 3. 晾干尘盒及可水洗滤网。 |
| `v3-compact` | H005：Mic 2 发射器指示灯变成蓝色一闪一闪的，跟接收器老配不上对，是不是机器坏 | 是 | 是（降级摘录） | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 若发射器与接收器断开，可 2. ▎与DJI Mic 2 接收器连接状态 3. 若发射器的统指示灯将处于绿灯 |
| `v3-compact` | H010：没风的天在楼下广场练运动挡急停，听说刹车距离变长，具体得留多少米才安全？ | 是 | 否（生成但报错/未命中要点） | 抱歉，在已入库的 16 份产品手册中没有检索到与该问题相关的内容。 建议： - 换一种说法描述问题（例如把「连不上」改成「如何连接 Wi-Fi」） - 确认问题所属的产品是否在支持范围内 - |

### 负例误放真实案例（跨品牌张冠李戴铁证，每库列出全部或代表性误放）

> 判分口径：`false_accept=True` 指既没被门控 `NO_RELEVANT_CHUNK` 硬拒，最终呈现给用户的也不是固定兜底拒答文案，**而是输出了其他品牌手册的操作步骤或程序摘录**。因此「程序摘录了华为截图步骤回答 iPhone」一律判误放，不算拒答成功。

| 向量库 | 题号 | 用户提问 | 误命中的库内手册 | top-1 余弦 | 误走路径 | 用户实际看到的回复（前 85 字） |
| --- | --- | --- | --- | --- | --- | --- |
| `v1-legacy` | N001 | 小米 SU7 汽车的哨兵模式在哪里打开呀？ | aito_m9_cockpit | 0.6597 | 模型直接作答 | 小米 SU7 汽车的哨兵模式可以通过以下方式打开： 1. 在中控屏 ADS APP 上进入 ＞ 哨兵模式，随后点击立即开启。 2. 在中控屏进入设置 ＞ 车辆控制 ＞ 更 |
| `v1-legacy` | N003 | 联想拯救者 Y9000P 游戏本怎么进 BIOS 开野兽模式 | lenovo_thinkpad_x1c_g12 | 0.5881 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 自定义BIOS 默认设置 2. 如何进入UEFI BIOS 菜单？ 3. – 下载及安装UEFI BIOS、驱动程序和 |
| `v1-legacy` | N004 | iPhone 16 同时按哪两个键可以截图？ | huawei_pura70_ultra, tplink_wifi6_router | 0.5997 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 1. iPhone在连接Wi-Fi后会自动跳出配置页面。 2. 同时按下电源键和音量下键截取完整屏幕。 3. 同时按下 |
| `v1-legacy` | N005 | 苏泊尔电饭煲怎么预约煮粥？ | midea_mb_fb40e551 | 0.6839 | 模型直接作答 | 1. 设置预约结束时间 2. 按“预约”键，调节预约显示时间。 3. 按“开始”键，烹饪会 在指定的时间内完成。 4. 把米和水备好，2合上饭煲盖，选择功能，将淘洗干净的 |
| `v1-legacy` | N007 | 索尼 WH-1000XM5 降噪耳机怎么初始化重置？ | dji_mic2 | 0.575 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 开启后，发射器将自动过滤低频（100Hz 及以下）的声音，从而削弱低频噪音，使得录音更加干净。 2. 低切TX 增益3 |
| `v1-legacy` | N008 | 佳能 EOS R6 相机怎么设置高速连拍？ | dji_mini4pro, dji_osmo_action5pro, huawei_pura70_ultra | 0.5969 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 选择PRO 可设置高级参数。 2. 4.2设置画面参数 3. 4.1设置拍摄参数 |
| `v2-section` | N001 | 小米 SU7 汽车的哨兵模式在哪里打开呀？ | aito_m9_cockpit | 0.6635 | 模型直接作答 | 小米 SU7 汽车的哨兵模式可以通过以下方式打开： 1. 在中控屏进入设置 ＞ 车辆控制 ＞ 更多 ＞ 哨兵模式，随后点击立即开启。 2. P 挡下，在顶部状态栏点击 哨 |
| `v2-section` | N002 | 特斯拉 Model Y 的胎压一般打到多少 bar 最合适？ | aito_m9_adas, aito_m9_cockpit | 0.5828 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 当胎压过低或过高（21 寸轮胎：≤2.0bar 或≥3.4bar； 2. 当胎压过低或过高（21 寸轮胎：≤2.0ba |
| `v2-section` | N003 | 联想拯救者 Y9000P 游戏本怎么进 BIOS 开野兽模式 | lenovo_thinkpad_x1c_g12 | 0.6023 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 如何进入UEFI BIOS 菜单？ 2. – 下载及安装UEFI BIOS、驱动程序和固件更新 3. 当显示徽标时，请 |
| `v2-section` | N004 | iPhone 16 同时按哪两个键可以截图？ | huawei_pura70_ultra | 0.6094 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 同时按下电源键和音量下键截取完整屏幕。 2. 点击选区形状，切换不同的截图形状。 3. 2 屏幕会显示指关节的运动轨迹 |
| `v2-section` | N005 | 苏泊尔电饭煲怎么预约煮粥？ | midea_mb_fb40e551 | 0.6628 | 模型直接作答 | 1. 把米和水备好 2. 合上饭煲盖，选择煮粥功能（以实物面板为准） 3. 设置预约结束时间 4. 按“预约”键，时间显示闪烁，再按“预约”键调节预约显示时间 5. 按“ |
| `v2-section` | N006 | 科沃斯扫地机器人找不到基站怎么排查？ | roborock_g10s_pro | 0.6052 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. • 机器人距离基座太远，请将机器人放到基座附近尝试。 2. • 基座指示灯通电时长亮，机器人充电时熄灭。 3. • W |
| `v2-section` | N007 | 索尼 WH-1000XM5 降噪耳机怎么初始化重置？ | dji_mic2, dji_osmo_pocket3, huawei_pura70_ultra | 0.5942 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 如您想重置相机，可选择将相机参数还原初始化。 2. • 开启/ 关闭降噪：短震 3. 调整外接监听耳机的音量。 |
| `v2-section` | N008 | 佳能 EOS R6 相机怎么设置高速连拍？ | dji_osmo_action5pro, dji_osmo_pocket3, huawei_pura70_ultra | 0.6486 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. ▎设置悬浮快门键 2. ▎恢复相机默认值 3. 当连拍速率设置为off 时，为单拍模式。 |
| `v3-compact` | N001 | 小米 SU7 汽车的哨兵模式在哪里打开呀？ | aito_m9_cockpit | 0.6635 | 模型直接作答 | 小米 SU7 汽车的哨兵模式可以通过以下方式打开： 1. 在中控屏进入设置 ＞ 车辆控制 ＞ 更多 ＞ 哨兵模式，随后点击立即开启。 2. P 挡下，在顶部状态栏点击 哨 |
| `v3-compact` | N002 | 特斯拉 Model Y 的胎压一般打到多少 bar 最合适？ | aito_m9_cockpit | 0.5757 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 当胎压过低或过高（21 寸轮胎：≤2.0bar 或≥3.4bar； 2. 胎压监测系统重新接收到 3. 胎压传感器参数 |
| `v3-compact` | N003 | 联想拯救者 Y9000P 游戏本怎么进 BIOS 开野兽模式 | lenovo_thinkpad_x1c_g12 | 0.6023 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. – 下载及安装UEFI BIOS、驱动程序和固件更新 2. 当显示徽标屏幕时，请重复按F1 键进入UEFI BIOS  |
| `v3-compact` | N004 | iPhone 16 同时按哪两个键可以截图？ | huawei_pura70_ultra | 0.6094 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 同时按下电源键和音量下键截取完整屏幕。 2. 点击选区形状，切换不同的截图形状。 3. 2 屏幕会显示指关节的运动轨迹 |
| `v3-compact` | N005 | 苏泊尔电饭煲怎么预约煮粥？ | midea_mb_fb40e551 | 0.6696 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 3设置预约结束时间 2. 按“预约”键，时间显 3. 示闪烁，再按“预约” |
| `v3-compact` | N006 | 科沃斯扫地机器人找不到基站怎么排查？ | roborock_g10s_pro | 0.6113 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. • 机器人距离基座太远，请将机器人放到基座附近尝试。 2. • 基座指示灯通电时长亮，机器人充电时熄灭。 3. • W |
| `v3-compact` | N007 | 索尼 WH-1000XM5 降噪耳机怎么初始化重置？ | dji_mic2, dji_osmo_pocket3, huawei_pura70_ultra | 0.5942 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. 如您想重置相机，可选择将相机参数还原初始化。 2. • 开启/ 关闭降噪：短震 3. 调整外接监听耳机的音量。 |
| `v3-compact` | N008 | 佳能 EOS R6 相机怎么设置高速连拍？ | dji_osmo_action5pro, huawei_pura70_ultra | 0.6486 | 摘录兜底 | 以下摘自手册原文（程序摘录，未经模型改写）： 1. ▎设置悬浮快门键 2. ▎恢复相机默认值 3. 当连拍速率设置为off 时，为单拍模式。 |

### 8.2 链路瓶颈源码归因（本轮只测试暴露问题，未擅自修改问答内核）

1. **`src/agent/verify.py` 的 `NUM_UNIT_RE` 数值守卫与词面覆盖检查对口语概括过严**：模型只要写出原文没有的「数字+次/分钟/%」或在解释时多写一句口语过渡语（不在 `FILLER` 9 词白名单内，与原文 n-gram 重叠为 0 被计为无支撑行），就 `hard_fail=True` 转入 `extractive` 模式。
2. **同文件 `extractive_answer()` 按问句 bigram 交集给句子打分，天然偏长句且对同义词无能**：问「拿手/牙刷搓掉」对不上答案短句「用手/触碰」，导致短而关键的禁忌句得分输给「建议两个滤网轮换使用」之类的无关长句，且只扫前 3 个块。
3. **跨品牌门控在 `min_cos=0.56` 下挡不住近似功能描述**：库外品牌（小米哨兵、特斯拉胎压）与库内问界对应段落的语义高度相似，top-1 余弦普遍在 `0.58~0.66` 之间，高于 `0.56` 阈值；一旦放行，模型会把主语替换成用户问的品牌直接输出别家步骤，或摘录别家原文甩给用户。

### 8.3 任务 2：苹果质感 UI 重构与 Playwright 实测

- 前端使用已有第三方库 **framer-motion（Spring 物理动画、`layoutId` 侧栏选中滑块、`AnimatePresence` 弹层过渡）+ Radix UI（Dialog/Tooltip）+ Lucide 图标**，重构 `web/src/` 下 `App.tsx`、`index.css` 及 7 个组件文件，全部原有 `data-testid` 向后兼容。
- 修复旧版 `useState<Theme>("light")` 在挂载 effect 时先写一次 `light` 再被 saved 纠正的覆盖窗口，改为惰性初始化读取 localStorage/系统偏好；主题全量重绘通过 `useLayoutEffect` 保持 `scrollTop`。
- `npm run build`（含 `tsc --noEmit`）通过，FastAPI 8000 端口直接托管新 `web/dist`。
- Playwright + 系统 Chrome（`scripts/web_ui_e2e.py`）实测 **10/10 全部通过**（`all_pass=true`，详情 `docs/web-ui-e2e.json`，桌面 1440×900 与移动端 390×844 双视口），覆盖：三库下拉加载与 `store-select` 一致性、毛玻璃胶囊样式计算属性断言、空态 Hero、切库通知与侧栏统计同步/关闭态/恢复切回、真实提问非空回答与渐变气泡、引用面板展开与原页图加载/Lightbox Escape 关闭、深色主题 `scrollTop` 保持与刷新持久化、移动端抽屉开合与零横向溢出；后续按验收意见增补 `2b`（左上角品牌区几何栅格对齐：上下行距 4px、横向 13px、三左沿同线、与顶栏胶囊同轴）与 `2c`（底层 24px 波点矩阵 `body::after` 的层级、遮罩、穿透与深浅色切换）两项断言，当前共 10 项全过。测试结束自动清理测试会话并恢复初始 `v1-legacy`。
<!-- E2E-HUMAN-SEC8:END -->

<!-- E2E-HYBRID-20261231:START -->
## 9. 混合检索二次升级复测：BM25 + 分数融合 vs RRF（2026-12-31）

> **基线保护**：本节是 2026-12-31 新跑结果；`docs/e2e-result.json`、`docs/calib-expanded.json`、`docs/human-eval-summary.json` 与 `docs/human-eval.<store>.json`（12-28 快照）经 mtime 核对全部原样未动。本节位于 `E2E-HUMAN-SEC8` 托管块之外，`sync_human_eval_docs.py` 不会覆盖本节。

### 9.1 环境与配置

- 模型：`ollama:qwen3-4b-rag`（本机 `scripts/start-ollama.ps1` 启动，`http://127.0.0.1:11434`），嵌入 `bge-small-zh-v1.5`（本地 `models/`）。
- 库：`v1-legacy`（1833 chunks）；跨库离线 A/B 另测 `v2-section`（3042）与 `v3-compact`（2881）。
- 生产改动：`search_chunks_hybrid` 默认 `fusion="score"`（候选范围 min-max 归一后凸组合，`vector_weight=0.5`），词面路改二元组 BM25（`k1=1.5`、`b=0.75`），门控仍 `cos>=0.56 or lexical_coverage>=0.25`，`top_k=8`，`enable_parent_expansion=True`。向量分用常驻 L2 归一化矩阵精确 `E @ qv`，不再走 ANN 候选池近似，也不每次从 Chroma 补取向量。
- 回退：`thresholds.hybrid_fusion="rrf"`（向量 top-pool + BM25 top-pool 加权 RRF，`pool=20`、`rrf_k=60`），或 `flags.enable_hybrid_retrieval=false` 纯向量。
- 测试：`.venv/Scripts/python.exe -m unittest discover -s tests` **91 项全绿**（环境未装 pytest，用标准库 unittest；新增 BM25 公式/融合/缓存不重复拉取/参数透传到常规与子任务/缓存失效测试）。

### 9.2 离线检索指标（`eval_retrieval_ab.py`，207 正例带 doc_filter / 46 全库负例，k=8）

| 库 | 指标 | 旧 cov+RRF pool20 | BM25+RRF pool20 | score+BM25 a=0.5（现行） |
|---|---|---:|---:|---:|
| `v1-legacy` | recall@8 / MRR | 0.9662 / 0.7895 | 0.9710 / 0.8239 | **0.9807 / 0.8480** |
| `v1-legacy` | 负例误放代理 | 0.5217 | 0.5217 | 0.5000 |
| `v2-section` | recall@8 / MRR | 0.9082 / 0.7750 | 0.9034 / 0.7599 | **0.9130 / 0.7868** |
| `v2-section` | 负例误放代理 | 0.5435 | 0.5435 | **0.5217** |
| `v3-compact` | recall@8 / MRR | **0.9227** / 0.7565 | 0.9130 / 0.7488 | 0.9179 / **0.7806** |
| `v3-compact` | 负例误放代理 | 0.5435 | 0.5435 | **0.5217** |

- `score a=0.5` 在三个库的 recall@8 与 MRR 均优于 `bm25_rrf`；对比旧 `cov_rrf` 在 v1/v2 双升，在 v3 recall 少中 1 题（20 题集 16/16→15/16）而 MRR 提升——不宣称全库全面碾压。
- 数据文件：`docs/retrieval-ab.json`、`docs/retrieval-ab.v2-section.json`、`docs/retrieval-ab.v3-compact.json`。
- 127 扩充标定集（`calib_expanded.py`，v1）：源 chunk 入融合 top-8 **123/127 → 127/127**，过门控正例 **120/127 → 124/127（97.64%）**，30 负例误放仍 **17/30**、歧义 **10/10**（`docs/calib-expanded.score_a0.5.json`；剩余 3 题 P017/P071/P077 均为源块在 top-8 内但被 0.56/0.25 阈值拦下）。
- 一致性与热态延迟：三库各 15 组（共 45 组）score（a=0.5/0.4）与 rrf（a=0.5）查询，生产 `search_chunks_hybrid` 与离线 `fusion.py` 排序 **0 不一致**；热态单次混合检索均值 **11.8~13.7ms**（半成品原实现每次查询补取全候选向量需 80~130ms）。

### 9.3 20 题真实 LLM 端到端（`run_benchmark.py qwen3-4b`，`v1-legacy`）

| 配置 | `retrieval_hit_rate` | fallback 节点 | 摘录兜底 | 模型生成且过校验 | p50 / p95 / max ms | 文件 |
|---|---:|---:|---:|---:|---|---|
| 12-28 cov+RRF（含首题 50.9s 冷加载） | 0.800 | 3 | 0 | 17 | 2415 / 9202 / 50944 | `docs/e2e-result.json`（未覆盖） |
| 12-31 score a=0.5 | 0.800 | 3（Q17/Q18/Q19） | 0 | 17 | 2060 / 5711 / 8175 | `docs/e2e-result.score_a0.5.json` |
| 12-31 BM25+RRF a=0.5 | 0.800 | 3（Q17/Q18/Q19） | 2（Q12/Q20） | 15 | 1597 / 5013 / 8868 | `docs/e2e-result.bm25_rrf_a0.5.json` |

注：12-31 两轮模型均已热加载，max 无 50s 冷启动项；p50/p95 受模型输出长度与 KV cache 影响，不作为融合方式确定提速的强证据。score a=0.5 保持了 17 生成 / 0 摘录 / 3 固定兜底，BM25+RRF 多触发 Q12、Q20 两道引用校验摘录。

### 9.4 64 人味正例 + 14 负例真实 LLM 全链路（`run_human_eval.py`，`v1-legacy`）

| 指标 | 12-28 cov+RRF（历史文件未动） | 12-31 score a=0.5 | 12-31 BM25+RRF a=0.5 |
|---|---:|---:|---:|
| Recall@K（raw top-8） | 0.9219 | 0.9219 | 0.9375 |
| 门控放行率 | 0.9531 | 0.9531 | 0.9531 |
| 引用块含证据率 | 0.8125 | 0.7969 | 0.8281 |
| 最终回复要点命中 | 0.5781 | 0.5781 | 0.5625 |
| 模型直接答对率 | 0.3594 | 0.3438 | 0.3906 |
| 降级摘录率 | 0.5469 | 0.5938 | 0.5469 |
| 页码引用命中率 | 0.8906 | 0.8594 | 0.8906 |
| 负例门控硬拒答 / 误放率 | 0.5714 / 0.4286 | 0.5714 / 0.4286 | 0.5714 / 0.4286 |
| 正例平均耗时 | 3.169s | 1.573s | 1.586s |

文件：`docs/human-eval.score_a0.5-summary.json`（逐库 `docs/human-eval.v1-legacy.score_a0.5.json`）与 `docs/human-eval.rrf-summary.json`（逐库 `docs/human-eval.v1-legacy.rrf.json`）。

**结论与已知边界**：
- `score` 的最终要点命中与 12-28 持平（37/64），模型直接答对净少 1 题（+4/-5 翻转），降级摘录净多 3 题；14 负例结果完全不变。人味集 LLM 端排序替换的边际收益远小于离线检索指标的提升，瓶颈仍在 `verify_citation` 严格词面/数值守卫与 `extractive_answer`（§8.2 已归因，本次未改门控和校验器以免混淆变量）。
- `bm25_rrf` 在人味集模型直接答对更高（39.06%），但最终要点命中略低、20 题摘录兜底多 2 题，且纯检索 recall@8/MRR 在三个库都低于 `score`。综合保留 `score` 默认，`fusion="rrf"` 作为已验证的一键可切选项。
- 本次未改 `web/src`、API 响应契约或 UI 文案，未重跑 Playwright 前端测试；后端验证覆盖单测、三库离线 A/B、`ManualAgent.ask` 完整 LangGraph + 真实 Ollama 链路。
<!-- E2E-HYBRID-20261231:END -->
