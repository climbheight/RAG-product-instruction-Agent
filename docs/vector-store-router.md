# 多向量库路由与隔离机制（vector-store-router）

> 适用范围：本项目全部向量库的**注册、建库、索引路由切换、跨库隔离与只读保护**。
> 核心设计目标：**不限于两个库，支持任意第 3、第 4…第 N 个向量库**；切换向量库**不删除、不覆盖、不损坏任何原有向量库**（尤其是原始基线库 `v1-legacy`）。
> 实测基准日期：2026-12-28（全部库规模、阈值与测试结论均来自本机真实运行，出处见对应章节与 `docs/store-comparison.v2-section.json`）。

---

## 一、设计原则与架构

1. **注册表即路由（Registry-based Routing）**
   所有向量库统一登记在 `configs/vectorstores.json` 的 `stores` 字典（键为 `store_id`，值是一个库的配置对象）。业务代码（FastAPI、Gradio、React 前端、评测与标定脚本）**不硬编码任何固定库名**，只通过 `src/retrieval/store_router.py` 解析当前激活库、按 `store_id` 获取对应 `DualIndex`。
2. **库目录与提取产物自包含**
   每个新建向量库拥有独立的：
   - `persist_dir`：Chroma 向量库目录（内含 `chroma.sqlite3` 与集合 `manual_chunks` / `manual_figures`）；
   - `source_root`：该库自己的元素/子块/父块提取目录（`<source_root>/<doc_id>/chunks.jsonl`、`parent_index.jsonl`，v2 解析另含 `elements.jsonl`、`figures_raw.jsonl`、`reports.json`）；
   - 原始插图目录：默认在 `persist_dir` 同级的 `raw_images/<doc_id>/images/`，图路径相对 `source_root` 记录。
3. **原库永久保留（`v1-legacy` 只读保护）**
   `v1-legacy`（`persist_dir=vectorstore/`、`source_root=data/extracted/`）为课程设计早期基线库，标记 `readonly=True`。注册中心禁止注销、删除其文件、篡改其 `persist_dir` / `source_root` 或将其改为可写；原 `src/ingestion/build_index.py` 与 `src/retrieval/build.py` 默认拒绝覆盖这两个目录（直接运行退出码 `2`）。
4. **跨库产物严格隔离，绝不互相兜底顶替**
   父块扩展、图注补回、图片读取均只查调用方库自己的 `source_root` 与 `raw_images`；缺文件时宁可降级返回子块本身 / 返回 HTTP 404，也**绝不拿 `v1` 的 `data/extracted` 或别的库的同名文件顶替**，避免「用 A 库检索，展示 B 库图片/父段」的静默串库事故。

```mermaid
flowchart TB
    subgraph Clients["调用端（均不硬编码库路径）"]
        UI["React Web 前端<br/>Header 下拉 store-select"]
        GD["Gradio (app/app.py)<br/>向量库下拉"]
        API["FastAPI (api/server.py)<br/>GET /api/stores · POST /api/stores/active"]
        CLI["CLI / 一键脚本<br/>store_cli.py · switch-store.ps1 · build-store.ps1"]
        EVAL["评测/标定脚本<br/>compare_stores.py · calib_threshold.py · eval_topk_sweep.py"]
    end

    subgraph Router["src/retrieval/store_router.py"]
        REG[("configs/vectorstores.json<br/>stores: { id: StoreSpec } · default")]
        RES["resolve_active_store_id()<br/>优先级: _ACTIVE_OVERRIDE > 环境变量 VECTOR_STORE > default"]
        IDX["get_index(store_id) 缓存与预热<br/>switch_store(store_id, persist)"]
    end

    subgraph Stores["已注册向量库（互不影响、可同时在线）"]
        S1["v1-legacy（只读基线，default）<br/>vectorstore/ + data/extracted/<br/>chunks=1833, 图=849, 父块=1318"]
        S2["v2-section（语义小节+正文保护修复）<br/>vectorstores/v2_section<br/>chunks=3042, 图=791, 父块=1142"]
        S3["v3-compact（第 3 库：离线复用紧凑参数）<br/>vectorstores/v3-compact<br/>chunks=2881, 图=791, 父块=1142"]
        SN["…第 N 个向量库<br/>build-store.ps1 新建 或 register-store.ps1 挂载已有库"]
    end

    UI --> API
    GD --> IDX
    API --> IDX
    CLI --> REG
    CLI -. "HTTP 通知运行中的 API 热切" .-> API
    EVAL --> IDX
    IDX --> RES --> REG
    IDX --> S1 & S2 & S3 & SN
```

---

## 二、注册表结构与激活优先级

### 2.1 `configs/vectorstores.json` 字段（`StoreSpec`）

`stores` 是 **dict**（key = `store_id`），不是 list；`store_id` 仅允许字母、数字、下划线、点、短横线（正则 `^[A-Za-z0-9_.-]+$`），因为会进入文件路径和 URL 查询参数。

| 字段 | 含义 | 说明 |
| --- | --- | --- |
| `persist_dir` | Chroma 持久化目录 | 相对项目根或绝对路径（跨盘/外部目录返回绝对路径） |
| `source_root` | 该库提取文本/父块根目录 | **每个新库必须独立，禁止指向 v1 的 `data/extracted`** |
| `label` | 显示名称 | 前端下拉展示 |
| `strategy` / `strategy_desc` | 切分策略标识与说明 | 如 `v2-section-aware` |
| `chunk_min` / `chunk_max` / `overlap` | 切分目标参数记录 | v1=`300~480/80`（旧代码窗口值）；v2=`240/400/60`；v3=`200/340/50`（注意：这是**装箱软目标**，硬上界见 §七） |
| `readonly` | 是否只读保护 | `v1-legacy` 恒为 `True` |
| `strategy` 等之外的 `built` | 运行时检测是否已建库 | 检查 `persist_dir` 下是否存在有效 Chroma 数据 |

`status_payload()` / `summary()` 返回的 `chunks` 与 `figures` **直接统计 Chroma 集合真实入库条数**（通过只读 sqlite `mode=ro` 查询 `manual_chunks` / `manual_figures` 的 embedding 计数，不加载向量模型）；`figures_extracted_total` 单独列出解析阶段抽出的图片总数，避免把「抽图 874 张」误当成「入库 849 张」（`v1` 有 24 张无效图块与 1 张未入库差额的差异，以 Chroma 真实入库为准：`v1=1833 chunks / 849 figures`）。

### 2.2 当前进程激活哪个库？三级优先级

`resolve_active_store_id()`（`store_router.py`）按以下顺序判定，**高优先级覆盖低优先级**：

1. **`_ACTIVE_OVERRIDE`（进程内内存覆盖，仅当前 Python 进程有效）**
   - `switch_store(store_id, persist=False)` 会设置它。
   - **只影响发起调用的那个进程**：在脚本进程里调 `switch_store(persist=False)`，脚本一退出就失效，运行中的 API 进程完全不知道！因此 `scripts/switch-store.ps1` / `store_cli.py switch` 必须额外通过 HTTP `POST http://127.0.0.1:8000/api/stores/active` 通知正在运行的 API 进程也执行真切。
2. **环境变量 `VECTOR_STORE`**（`store_router.ENV_STORE_KEY`）
   - 优先级高于注册表 `default`，适合临时启动一个指向特定库的独立服务实例（例如验收时并排跑两个不同端口的 API 分别连 v1、v2）。
3. **注册表 `default`**
   - `switch_store(store_id, persist=True)` 会把 `default` 写进 `configs/vectorstores.json` 并把 `_ACTIVE_OVERRIDE` 清空（回落到刚写入的 `default`），因此**重启服务后仍保持该库**。

当前仓库默认状态：`default = "v1-legacy"`（保留原始基线作为默认启动库，所有新库可随时热切或持久化切换；未强制改变老师/验收默认看到的原始基线行为，可在交付说明中明确如何一键切到新库）。

### 2.3 换库总变量（单点解耦：测试 / 脚本 / 核心路径）

库 ID 与旧目录路径只在 `src/retrieval/store_router.py` 定义一次：`LEGACY_STORE_ID = "v1-legacy"`、`LEGACY_PERSIST_DIR`、`LEGACY_SOURCE_ROOT`。核心代码（`vectorstore.py`、`tools.py`、`api/pages.py`、`build_store.py`、`build.py`、`build_index.py`）、管理脚本与测试全部引用总常量或统一解析函数，不再各处写死库名/`data/extracted`。

| 环境变量 | 作用 | 未设置时默认 |
| --- | --- | --- |
| `VECTOR_STORE` | 运行时/脚本激活库总开关 | 注册表 `default` |
| `RAG_TEST_STORE` | 单元测试的被测库（优先于 `VECTOR_STORE`） | 回退 `VECTOR_STORE` → 当前激活库（默认 `v1-legacy`） |
| `RAG_EVAL_STORE` | 评测集 `source_chunk` 锚点所属源库（20 题 / 127 题原文校验路径） | `LEGACY_STORE_ID`（v1 基线） |
| `RAG_SECOND_STORE` | 双库对比/测试的第二库 | 注册表里另一个已建库（非 legacy 优先，当前 `v2-section`） |
| `RAG_OCR_REF_STORE` | `compare_stores.py` 共享 OCR 原文基准参考库 | 自动选含 `elements.jsonl` 的已建库（当前 `v2-section`） |
| `RAG_BUILD_STORE_ID` | `build_store.py` / `build-store.ps1` 未传 `--store-id` 时的兜底目标库 | 空 → 明确报错，不再默认写死 `v2-section` |

测试统一经 `tests/store_test_config.py` 读取 `TEST_STORE_ID` / `EVAL_SOURCE_STORE_ID` / `SECOND_STORE_ID` 与 `chunks_dir_for(store_id)`（内部走 `StoreSpec.chunks_jsonl_dir`），换库不改任何测试源码：

```powershell
# 整套测试换到任意已建库（例如 v2-section / v3-compact）
$env:VECTOR_STORE = "v3-compact"
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
# 或只切测试而不影响当前运行时环境变量
$env:RAG_TEST_STORE = "v2-section"
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_retrieval_eval.py"
```

`compare_stores.py` / `compare-stores.ps1` 已去掉写死的默认 `--store-a v1-legacy --store-b v2-section`：不传参数时自动取 `LEGACY_STORE_ID` 与注册表另一已建库，也可用上表环境变量覆盖；`--ocr-ref-store` 可显式指定 OCR 基准库。`build-store.ps1` / `build_store.py` 不再默认写入 `v2-section`，未指定库 ID 直接报错退出。

---

## 三、第 3~N 个向量库如何接入（三条已实测途径）

### 途径 A：全新离线重解析建库（推荐用于验证解析器改动）

```powershell
# 在项目根 E:\code\软件课设智能体 执行（Windows PowerShell）
powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 `
  -StoreId v4-my-exp -Label "我的第4个实验库" -Reparse `
  -ChunkMin 240 -ChunkMax 400 -Overlap 60

# 只想先跑前 2 份手册冒烟测试（不碰正式全量库）：
powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 `
  -StoreId smoke-v2 -Label "冒烟测试库" -Reparse -LimitDocs 2
```

底层调用 `python -m src.ingestion.build_store --store-id ... --reparse ...`，完成：
`parser_v2` 解析（OCR + VLM 图注复用 + 正文防误删） → `chunker_v2` 语义小节切分 → 像素复核/VLM 图注继承/哈希去重/无效图剔除对账 → BGE 嵌入写入该库专属 `persist_dir` → 写出 `manifest.json`（含 `embed_token_stats` 与图片对账表） → **自动注册进 `configs/vectorstores.json`**。
默认不会改动 `default`（加 `-SetDefault` 才会设为默认库）；若同名非只读库已存在，允许原地重建更新其配置；若指向 `v1-legacy` 或 `vectorstore/` 会直接抛 `PermissionError` 拒绝。

### 途径 B：跨库离线复用解析元素建库（**零 PDF/OCR 重解析，秒级切分**）

当只想比较**切分参数**（`chunk_min/chunk_max/overlap/parent_max/h2_flush_threshold`）而不想重新跑几分钟 PDF 解析和 OCR 时：

```powershell
# 已实测：直接复用 v2-section 已解析好的元素与原始插图，建第 3 个库 v3-compact
powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 `
  -StoreId v3-compact -Label "v3紧凑块离线复用库" `
  -ReuseElements vectorstores\v2_section\extracted `
  -ChunkMin 200 -ChunkMax 340 -Overlap 50
```

`build_store.py` 在 `reuse_elements_dir` 模式下的真实行为（已做源码核对与实测）：
- 直接读取 `<reuse_elements_dir>/<doc_id>/elements.jsonl`（跳过重解析、OCR 与图注调用）；
- 图元数据优先读取**未去重的原始抽图清单** `<doc_id>/figures_raw.jsonl`（没有时才读 `figures.jsonl`），并对当次切分独立做无效图剔除与哈希去重（不会把别的库去重剩下的子集误当成原始全集）；
- 原始 PNG 搜索根自动包含 `<reuse_elements_dir>`、其同级 `../raw_images`（v2 的原始图归档在 `vectorstores/v2_section/raw_images/<doc_id>/images/`）与 `data/extracted`，因此传入 `vectorstores\v2_section\extracted` 即可找到全部原始插图；
- 产物（`extracted/`、`parent_index.jsonl`、`manifest.json`、Chroma 库）写入新库自己的 `source_root` / `persist_dir`，**原库文件零修改**。
- **实测结果（`v3-compact`）**：`chunks=2881`、`parents=1142`、入库图 `manual_figures=791`（抽图 874 = 入库 791 + 去重 59 + 无效剔除 24）、`embed_token_stats.max_tokens=401`、超 512 token 块数 `0`。

> **注意（软目标 vs 硬上界）**：`chunk_min/chunk_max` 在 `chunker_v2.py` 中是**装箱与合并的软目标**（装箱阈值 `min_size*0.7`、短块二次合并上限 `max(max_size*1.2, 460)`，外加原子单元本身不可拆断），真正的嵌入长度硬上界是 `EMBED_CHAR_LIMIT=430` 字 + 496 token 二分护栏。因此 `v3-compact`（`200/340/50`）切出的 2881 块均值 `278.3` 字（`p50=284`，`max=430`），反而略少于 `v2-section`（`240/400/60`）的 3042 块（均值 `263.8` 字，`p50=257`）：`v3` 的超 400 字大块从 286 个压到 142 个，块长更集中在 340~430 区间（`>340` 字的块数从 646 增至 943，`>400` 字的块数从 286 降至 142）。对比两库参数时请以**真实长度分布**为准，不要只看配置名义值。

### 途径 C：挂载（注册）一个已经存在的向量库目录

若已经在别的目录/磁盘用相同 schema（集合名 `manual_chunks` / `manual_figures`）建好了 Chroma 库，只想「把路由索引到它上面」：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register-store.ps1 `
  -StoreId ext-chroma-01 `
  -PersistDir "D:\some_existing_chroma_dir" `
  -SourceRoot "D:\some_existing_chroma_dir\extracted" `
  -Label "外部已建向量库" -ReadOnly
```

- 若目标目录**已存在**且**没有对应的本地 `parent_index.jsonl`**，`register_store` 会从注册表相对目录推导父块位置（也可手动在 `<source_root>/parent_index.jsonl` 放置父块 JSONL）；
- `unregister-store.ps1 <StoreId>` 可从注册表移除（**只允许删注册表项**，传 `-DeleteFiles` 也只对非 `readonly` 且不在保护目录列表内的自建目录生效；`v1-legacy` 和 `vectorstore/` 永远拒绝注销/删除）。**正常切换演示不需要注销任何库，让它们全部留在下拉里随时切即可。**

---

## 四、切换向量库的方式与持久化语义（路径同步切换对照）

| 入口 | 命令 / 操作 | 对运行中的 FastAPI 生效？ | 写入注册表 `default`（重启后仍保持）？ |
| --- | --- | --- | --- |
| **React 前端下拉** | 页面顶部「向量库」下拉选择（`data-testid="store-select"`） | 是（调 `POST /api/stores/active`，`persist=false`） | 否（刷新页面后看 API 进程当前 active；重启 API 回 `default`） |
| **FastAPI 接口** | `POST /api/stores/active`，body `{"store_id":"v2-section","persist":false}` | 是（先预热新库索引与 `ManualAgent` 成功后才原子替换运行时引用） | 由 `persist` 参数决定（`true` 则写 `default`） |
| **一键脚本（推荐验收用）** | `scripts\switch-store.ps1 v2-section` | 是（写配置后自动 HTTP 调用本地 8000 端口 API 热切） | **是**（默认持久化；重启也保持） |
| 一键脚本只热切 | `scripts\switch-store.ps1 v2-section -NoPersist` | 是（HTTP 热切 API 进程） | 否（仅当前 API 进程，重启恢复原 `default`） |
| 只改配置不碰在线服务 | `scripts\switch-store.ps1 v2-section`（默认带 `--persist`）加 `-NoLiveApi` | 否（下次启动 API 时生效） | 是 |
| **CLI** | `.\.venv\Scripts\python.exe -X utf8 scripts\store_cli.py switch v2-section [--no-persist]` | 同 `switch-store.ps1`（内部调 API） | 默认同 `persist=True` |
| **环境变量（进程级强制）** | 启动 API 前 `$env:VECTOR_STORE="v2-section"` | 该新启动进程启动即走该库（优先级高于 `default`，低于运行中后续 `switch(persist=False)` 的 `_ACTIVE_OVERRIDE`） | 否（仅环境变量生命周期内） |
| **Gradio（旧版备用界面）** | 界面顶部向量库下拉（`gr.Dropdown`） | 切换该 Gradio 进程内 `_active_store_id` 并重绑 `ManualAgent`（不影响 FastAPI 进程） | 否 |

> **验收现场最稳的做法**：使用 `scripts\switch-store.ps1 <store_id>`（默认持久化 + 同步热切在线 API），或者直接在前端下拉切换后观察 Header 提示条「当前向量库：xxx（id）」与提问返回的 `store_id`。
> 脚本与代码路径同步点：
> - **FastAPI / Gradio**：不硬编码库名，统一经 `store_router`；`/api/status`、`/api/stores` 返回当前 `active` 与全部 `items`。
> - **图片 URL**：`/api/chat` 返回的每条 `refs` 和 `figures` 都带 `store_id` 字段，`figures[].url` 带查询参数 `?store=<store_id>`（如 `/api/figure/dji_mic2/images/xxx.jpg?store=v2-section`）。因此**切换库之后，历史对话里属于旧库的插图 URL 仍指向旧库，加载依然正确**。
> - **检索参数标定/评测脚本路径同步**：
>   - 支持 `--store-id` 指定库（默认不指定时走当前激活路由）：`scripts/calib_threshold.py`、`scripts/eval_topk_sweep.py`、`scripts/probe_hybrid_full.py`（这三个只读探查脚本只打印终端、不写报告文件）、`scripts/run_benchmark.py`（写报告，非 v1 库经 `out_path_for_store` 插入 store_id 后缀；v1 目标已存在且未传 `--out` 时自动改写带融合模式后缀的新文件，需 `--overwrite` 才覆盖）。
>   - **会写 JSON 且默认不覆盖已有基线的脚本**：`scripts/calib_expanded.py`（v1 默认报告 `docs/calib-expanded.json` 已存在时自动改写 `docs/calib-expanded.<fusion>_a<weight>.json`，加 `--overwrite` 才覆盖）；`scripts/run_human_eval.py`（`--no-llm`、`--limit N` 或显式 `--fusion/--vector-weight/--no-hybrid` 时逐库与汇总文件自动加后缀，避免覆盖全量 LLM 基线；也可传 `--out-dir`）；`scripts/eval_retrieval_ab.py`（非默认 `--alpha/--pool` 且未显式 `--out` 时写 `retrieval-ab.partial.json`）。
>   - **仅限 v1 基线的脚本**：`scripts/calib_expanded.py`（其评测 case 硬索引 v1 的 `source_chunk` chunk_id，直接换库跑会大量找不到源块）；**跨库检索/切分对比统一用 `scripts/compare_stores.py` 或 `scripts/compare-stores.ps1`**（按证据短语与各库自包含父块独立评估，不依赖 v1 chunk_id，内部 `search_with_trace` 透传 `configs/agent.json` 的 `hybrid_fusion`/`hybrid_vector_weight`）。
>   - **审计脚本 `scripts/audit_grounding.py`**：固定审计 v1 基线真实落盘数据，不随路由切换。

---

## 五、跨库防串数据保护矩阵（源码审计与实测）

本轮审计在通用路由之上，额外补齐了以下跨库污染漏洞（均已写入单元测试并在真实服务验证）：

| # | 风险点 | 原隐患 | 现行保护（代码位置） |
| --- | --- | --- | --- |
| 1 | 父块扩展串库 | `DualIndex.get_parents` 在本库无 `parent_index.jsonl` 时会回退读全局 `data/extracted/parent_index.jsonl` | `src/retrieval/vectorstore.py::get_parents`：查找顺序改为 `<persist_dir>/parent_index.jsonl` → `<source_root>/parent_index.jsonl` → **仅当 `source_root` 规范化后就是 `data/extracted` 本身时**才读全局 `data/extracted/parent_index.jsonl`；其余库返回 `{}`，上层 `_context_for_hit` 自动退回子块自身 |
| 2 | 插图磁盘路径跨库回退 | `abs_figure_path` / `api/pages.py::figure_path` 在本库找不到图时回退去 `data/extracted` 找同名文件 | `src/agent/tools.py::abs_figure_path` 与 `api/pages.py::figure_path` 均**去掉跨库回退**；只查传入的 `source_root`（默认 `None` 时兼容旧调用用 `EXTRACTED`）；`figure_path` 保留 `commonpath` 防目录穿越（`../../` 返回 400） |
| 3 | 返回不存在图片造成坏链/串图 | Agent 只按元数据路径拼接图片，不检查文件在不在本库磁盘 | `src/agent/graph.py` 过滤 `figures` 时强制 `os.path.isfile(f["abs_path"])`：本库缺图则不放进回答图片列表，宁可少展示绝不展示错图/坏链 |
| 4 | 新库复用图片却读不到原始 PNG | 离线复用 v2 元素时只找 `source_root/images/`，而 v2 原图在 `raw_images/` | `src/ingestion/build_store.py`：`reuse_elements_dir` 模式下自动把 `<reuse_elements_dir>`、同级 `../raw_images` 与 `data/extracted` 加入 `local_png_roots`，并优先读未去重的 `figures_raw.jsonl` |
| 5 | `v1` 被误覆盖/误删 | 直接跑旧的 `build_index.py` / `build.py` 会清空 `data/extracted` / `vectorstore/` | 两个旧脚本入口默认检查目标路径，若是 `data/extracted` 或 `vectorstore/` 直接报错退出（`exit=2`），需显式 `--allow-overwrite-legacy` 才放行；`store_router.register_store` 也强制保护 `v1-legacy` 的目录与只读属性 |

---

## 六、Windows 中文路径与 Chroma 的 Junction 机制（重要运维须知）

本项目路径 `E:\code\软件课设智能体` 含中文。ChromaDB 底层 C++ 组件（hnswlib / sqlite 绑定）在部分版本中对非 ASCII 路径处理不稳定，因此 `DualIndex`（`src/retrieval/vectorstore.py`）在打开 Chroma 持久化目录时采用**目录联接（Junction）映射**：

1. 计算持久化目录绝对路径的 SHA1，取前 12 位生成联接路径：`E:\.vs_links\vs_<sha1前12位>`。
2. 若该路径不存在，调用 `mklink /J` 创建指向真实 `persist_dir` 的 Junction（**只是目录联接，不复制数据、不移动文件**）；创建后校验确实指向目标目录。
3. 将 `chroma.PersistentClient(path=...)` 指向 Junction 的绝对路径，避免 `os.chdir` 全局改变工作目录导致相对路径（如 `models/bge-small-zh-v1.5`）失效。
4. 极端情况下（Junction 创建失败且路径含非 ASCII）才回退到临时 `chdir` 方案，正常 Windows 环境走不到该分支。
5. **`E:\.vs_links` 下的联接严禁用 `Remove-Item -Recurse` 删除**：递归删除工具可能穿透联接误删真实向量库数据！本项目清理逻辑使用 `os.rmdir`（只移除联接本身不删目标）或由代码托管，人工不要清理 `E:\.vs_links`。

---

## 七、参数与检索口径须知（验收防误解）

- **`chunk_min` / `chunk_max` 是软装箱区间，不是严格切片长度上限**：
  - `chunker_v2` 的装箱条件为 `cur_real >= int(min_size*0.7)` 且加入后超过 `max_size` 时先切；短块（`< max(int(min_size*0.62), 150)`）二次合并上限为 `max(max_size*1.2, 460)`；原子语义单元（完整句段/表格行）本身不拆断。
  - 真正不可逾越的硬上界是嵌入前长度护栏：`EMBED_CHAR_LIMIT = 430` 字（超出在原子正文单元边界二分）+ BGE `max_seq_length=512` 下的 **496 token 硬二分**（基于真实 tokenizer 计数）。
  - 因此三个库 `strip_fig_marks` 后嵌入文本实测最大 token 分别为 **v1=464、v2=412、v3=401**，**超 512 token 的块均为 0**。此前文档/口头提到的「v1 有 58 块超 512、max=978」是把**存储用带 `[[FIG:...]]` 占位符文本**误当成嵌入文本计算所致（实际送入嵌入器前统一调用 `strip_fig_marks` 剥离占位符），已核实纠正。
- **父子块关系**：`parents` 与 `chunks` 不是一一对应。一个父块（按 H1/H2 聚合、上限 `parent_max`）下挂多个子块（上限 `parent_max` 但会被装箱拆成多个 200~400 字子块）；`v1` 的 `parent_index.jsonl` 在 `data/extracted/`（1318 个父块），`v2` 在 `vectorstores/v2_section/extracted/parent_index.jsonl`（1142 个父块），`v3` 在 `vectorstores/v3-compact/extracted/parent_index.jsonl`（1142 个父块，因父块切分参数 `parent_max/h2_flush_threshold` 与 v2 相同，父子结构一致，仅子块参数不同）。
- **门控阈值与切分库解耦**：`min_chunk_score=0.56`、`min_lexical_coverage=0.25` 是全局检索门控参数（来自 `configs/agent.json` / `AgentConfig`）。`compare_stores.py` 实测证明：同一份 127 正例 + 30 负例下，`v1` 和 `v2` 被门控拒答的正例**完全相同（P017、P071 两题，通过率均为 125/127 = 0.9843）**；30 负例误放行率 `v1=60.0%`、`v2=56.7%`（差异极小，换切分策略**不能**替代门控重标定）。

---

## 八、本轮工具链补齐与端到端实测记录摘要（2026-12-28）

为消除「文档写了命令但脚本参数不存在」的前后不一致，本轮对脚本与文档做了一致性对齐并全部真跑验证：

1. **补齐 `scripts/unregister-store.ps1`**（UTF-8 BOM）：对应 `store_cli.py unregister <store_id> [--delete-files]`，默认只从注册表移除、保留磁盘文件，`v1-legacy` 与指向 `vectorstore/` 的条目拒绝注销。
2. **补齐 `scripts/build-store.ps1` 参数透传**：新增 `-LimitDocs`、`-ParentMax`、`-H2FlushThreshold`，与 `store_cli.py build` 已有的 `--limit-docs`、`--parent-max`、`--h2-flush-threshold` 对齐（此前文档示例中的 `-LimitDocs 2` 在该脚本未透传，现已真实支持并实测）。
3. **脚本实测结果**：
   - `register-store.ps1 v2-alias-demo vectorstores\v2_section ...` 挂载第 4 个库 → `store_cli.py list` 显示 4 库 → `unregister-store.ps1 v2-alias-demo` 注销（原 v2 目录完整保留）→ 恢复 3 库；
   - `build-store.ps1 smoke-two -ReuseElements vectorstores\v2_section\extracted -LimitDocs 2 -ChunkMin 220 -ChunkMax 380` 冒烟建成 2 文档小库（118 chunks / 212 图）→ 注销并安全清理临时目录；
   - `compare-stores.ps1` 参数（`-StoreA/-StoreB/-OcrRefStore/-Out`，库名参数可省略并由注册表/环境变量自动解析）与 `compare_stores.py` 的 `--store-a/--store-b/--ocr-ref-store/--out` 核对一致且带 BOM。
4. **端到端实测产物**：`docs/router-api-e2e.json` 记录 **24 项检查全部通过（`all_pass=true`）**，覆盖 API 热切/持久化/404 保护、`switch-store.ps1` 两种模式、Gradio 切库回调（含实测发现并修复的 `dict.store_id` Bug）、三库真实提问与插图 `?store=` 隔离、Playwright 前端切库与提问。详细记录见 `docs/e2e-record.md` §7。
