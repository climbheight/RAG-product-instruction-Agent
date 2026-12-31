# RAG-product-instruction-Agent

基于产品文档的大模型智能体 —— 2026 软件课程设计（华中科技大学 电子信息与通信学院 · 电信 2405）

用户输入产品使用问题（安装、连接、设置、故障处理），系统检索课程提供的手册，返回**相关文字 + 对应原图**，由本地轻量大模型组织成有依据的回答，通过对话界面呈现。

---

## 课程指定的技术路线

| 环节 | 选型 | 说明 |
| --- | --- | --- |
| PDF 解析 | **PyMuPDF** | 文本 + 图片提取，保留章节 / 型号 / 版本关联 |
| 切分 | 自实现（多策略可路由） | 基线库 `v1-legacy`：句子原子单元打包 300~480 字符 / 重叠 80；新库 `v2-section`：语义小节切分 240~400 软目标 + 430 字硬护栏 + 标题路径头（见「多向量库路由与 v2 切分策略」） |
| 嵌入 | **BGE** `bge-small-zh-v1.5` | 文档与查询必须用同一模型 |
| 向量库 / 检索 | **Chroma**（多库注册路由，非写死单库） | 基线 `v1-legacy`：1833 子块 + 849 图（永久保留只读）；新库 `v2-section`：3042 子块 + 791 图；第 3 库 `v3-compact`：2881 子块 + 791 图。**混合检索**：向量余弦 + 二元组 BM25 分数融合（2026-12-31 升级，可切 RRF），top_k=8，双条件门控 cos≥0.56 或词面覆盖≥0.25（真实来源与局限见下文） |
| Agent 编排 | **LangGraph** | 节点 / 状态 / 条件边 |
| 本地推理 | **ollama + Qwen3-4B**（`qwen3-4b-rag`，GPU） | 备选 HF Qwen3-0.6B / MiniMind2（CPU） |
| 界面 | **FastAPI + React**（演示主界面） | Gradio 保留为兜底界面；输入框、产品选择、会话、等待态、图片放大 |

## 四项核心任务

1. **离线建库** —— 加载 → 切分 → 嵌入 → 存储。全部 16 份手册纳入知识库，保存"文本片段 ↔ 所属文档 ↔ 章节 ↔ 图片"的关系。
2. **Agent 链路** —— LangGraph 连接用户输入、检索、模型调用、结果返回；检索封装为可调用工具；无结果 / 工具失败要有明确提示。
3. **本地模型推理** —— MiniMind 权重与依赖匹配，CPU 或 GPU 加载，提示词工程约束"不编造手册外的参数"。
4. **图文对话界面** —— 答案 + 手册原图并排展示，无图时正常显示文字。

## 项目结构

```
RAG-product-instruction-Agent/
├── src/
│   ├── ingestion/        # PDF 解析（parser.py / parser_v2.py）、切分（chunker.py / chunker_v2.py）、build_store.py 多库构建
│   ├── retrieval/        # BGE 嵌入、Chroma 双索引、lexical.py（BM25/覆盖）、fusion.py（分数/RRF 融合）、vectorstore.py、store_router.py 多库路由
│   ├── agent/            # LangGraph 图：状态、12 节点、4 组条件边、阈值配置、防幻觉校验
│   └── llm/              # 本地推理封装：LLMBase / OllamaLLM / HFLocalLLM / MockLLM
├── api/                  # 服务层（项目根目录下，不在 src/ 内）：FastAPI server.py / pages.py / memory.py
├── app/
│   └── app.py            # Gradio 兜底界面（含启动预热）
├── web/                  # React 演示前端（Vite + shadcn/ui + Lucide）
├── configs/
│   ├── manuals.json      # 16 份手册的 doc_id / 品牌 / 型号映射
│   ├── agent.json        # 阈值 / 开关 / 模型参数覆盖（话术与提示词默认值在 src/agent/config.py）
│   ├── vectorstores.json # 多向量库路由注册表（stores dict + default），由 store_router 维护
│   ├── eval_questions.json  # 20 题评测集（v2，人工定题 + 逐字片段断言）
│   └── eval_expanded.json   # 扩充评测集（127 正例 + 30 负例 + 10 歧义）
├── data/
│   ├── raw_pdfs/         # 16 份课程手册（.gitignore，本地保留）
│   └── extracted/        # v1-legacy 专属解析产物（只读保护，严禁覆盖）
├── vectorstores/         # 新建向量库本地目录（.gitignore 不入库；建库时各自生成 extracted/、manifest.json）
├── docs/
│   ├── course/           # 课程 PPT、任务书、指导书（.gitignore）
│   ├── annotation-requirements.md   # 图片标注规范（VLM 图注三段式要求）
│   ├── chunking-strategy.md         # 切分与检索策略（§一~§七 v1 基线；§八~§十 v2 切分、锚点核验与阈值来源）
│   ├── vector-store-router.md       # 多向量库路由专篇（N 库注册/建库/挂载/切换、隔离保护、Junction 原理）
│   ├── web-frontend.md              # FastAPI+React 前端与界面层实测记录
│   ├── agent-framework-comparison.md # 框架选型对比（保留 LangGraph 的依据）
│   └── e2e-record.md                # 端到端实测记录（§1~§8 为 12-28 快照，§9 为 12-31 混合检索升级复测）
├── audits/               # 验收审查（PROGRESS.md 索引 + 各轮审计报告）
├── models/               # 本地模型权重（权重忽略；Modelfile.qwen3-rag 等配置模板入库）
├── scripts/              # 一键 ps1（建库/切库/挂载/注销/对比）+ run-human-eval.ps1 人味评测 + web_ui_e2e.py 前端实测
├── tests/                # 91 项单元测试（2026-12-31 全量 unittest 实跑 OK：含 BM25/融合/缓存/透传、路由、parser_v2、人味原文核验、标定完整性）
├── vectorstore/          # v1-legacy Chroma 目录（本地构建/保留，.gitignore 不入库）
└── README.md
```

## 数据说明

课程提供 16 份产品手册，覆盖 12 个品牌：

| 类别 | 手册 |
| --- | --- |
| 手机 / 穿戴 | OPPO ColorOS 给长辈的玩机指南、华为 Pura70 Ultra (HarmonyOS 5)、华为 WATCH GT4 |
| 影像设备 | 大疆 Mini 4 Pro、Osmo Action 5 Pro、Osmo Pocket 3、DJI Mic 2 |
| 电脑 / 打印 | 联想 ThinkPad X1 Carbon Gen12、奔图 P3300 系列 |
| 家电 | 美的 MB-FB40E551 智能电饭煲、石头 G10S Pro |
| 网络 | TP-LINK WiFi6 无线路由器 |
| 汽车 | 问界 M9 智能座舱与车辆操作、辅助驾驶与泊车（章节摘录） |
| 机器人 / 3D 打印 | 宇树 G1 官方手册、创想三维 Ender3 V3 SE |

> **入库边界（看 GitHub 仓库时必读）**：原始 PDF（`data/raw_pdfs/`）、抽出的图片文件（`data/extracted/*/images/`）、Chroma 向量库二进制（`vectorstore/`、`vectorstores/`）、模型权重与 GGUF、前端 `node_modules` 与 `web/dist`、运行时 `var/` 均已加入 `.gitignore`，**不在 Git 仓库里**。Git 仓库保留的是源码、`data/extracted` 的 JSONL 切分与人工/VLM 图注产物、父块索引、评测集、Ollama Modelfile 与实测报告 JSON。因此从 GitHub 克隆后需要本地构建一次向量库（见下），不能直接“裸启”。

## 快速开始（适用于从 GitHub 新克隆 / 本地全新部署）

以下命令默认在 Windows PowerShell 或 Git Bash 中于项目根目录执行；Windows 终端直接用 `python` 打印中文若遇编码报错，可加 `-X utf8` 或改用 `.venv/Scripts/python.exe -X utf8`。

### 1. Python 环境

```bash
# 方式 A：uv（推荐，uv.toml 已配好清华源与本地缓存目录 .deps/）
uv venv .venv --python 3.13
uv pip install -r requirements.lock.txt      # 精确复现（也可改用 requirements.txt）
# 若要用 pytest 跑测试（可选，unittest 不需要）：uv pip install -r requirements-dev.txt

# 方式 B：标准库 venv
# python -m venv .venv
# .venv/Scripts/python.exe -m pip install -r requirements.txt
```
下文统一用 `.venv/Scripts/python.exe` 调用（Windows 路径写法；Linux/macOS 对应 `.venv/bin/python`）。

### 2. 嵌入模型 BGE（必装）

- 将 `bge-small-zh-v1.5` 放到 `models/bge-small-zh-v1.5/`，需含 `config.json`、`model.safetensors`、`tokenizer.json`、`vocab.txt`、`1_Pooling/config.json`。
- 不放置本地目录时，`src/retrieval/embed.py` 会回退到 HuggingFace 仓库名 `BAAI/bge-small-zh-v1.5` 联网下载（首次较慢）。

### 3. 本地推理 LLM（主模型走 Ollama `qwen3-4b-rag`）

`configs/agent.json` 默认 `model.default="qwen3-4b"`，对应调用本机 Ollama 的 `qwen3-4b-rag`（非官方同名模型，需用本仓库 Modelfile 创建）：

1. 下载 **Qwen3-4B（hybrid 版，非 Thinking-2507）Q4_K_M GGUF**（ModelScope `Qwen/Qwen3-4B-GGUF` 或同级来源），例如存为 `Qwen3-4B-Q4_K_M.gguf`。
2. 编辑 `models/Modelfile.qwen3-rag` 第一行 `FROM ...`，改成你机器上该 GGUF 的真实路径（仓库模板默认写的是本机 `E:\ollama\gguf\...`，换机必须改）。
3. 创建模型并启动 Ollama：

```bash
ollama create qwen3-4b-rag -f models/Modelfile.qwen3-rag
# Windows 也可用 scripts\start-ollama.ps1（注意脚本内 $ModelsRoot 写死为 E:\ollama\serve-models，换盘请按本机情况改脚本）
ollama serve
```

`load_llm()` 的真实优先级（`src/llm/base.py`）：`model_path` 参数 > `model_name` 参数 > 环境变量 `AGENT_MODEL` > `configs/agent.json` 的 `model.default` > `MockLLM`；**不会**自动扫描 `models/` 目录。备选 HF 本地模型（CPU 较慢）：
- 下载 `jingyaogong/MiniMind2` 到 `models/MiniMind2/`，将 `configs/agent.json` 的 `model.default` 改为 `"minimind2"`（或设环境变量 `AGENT_MODEL=minimind2`）；
- 下载 `Qwen/Qwen3-0.6B` 到 `models/Qwen3-0.6B/`，改 `model.default` 为 `"qwen3-0.6b"`；
- 或在代码里显式 `load_llm(model_path="models/MiniMind2")`。真实模型不可用时会回退 `MockLLM`（仅验证流程，不代表回答质量）；不想允许回退可传 `load_llm(allow_mock=False)`。

### 4. 构建本地 Chroma 向量库（GitHub 克隆后必做）

注册表 `configs/vectorstores.json` 默认激活 `v1-legacy`。`v2-section`、`v3-compact` 在未建库前 `store-list` 显示 `built=false` 属正常，不影响默认库启动。

**方式 A：不放 PDF，先用仓库自带的 JSONL 切分与图注产物建库（最快，文本问答可跑）**
```powershell
.venv\Scripts\python.exe -X utf8 -m src.retrieval.build --persist vectorstore --allow-overwrite-legacy
```
- 该命令从 `data/extracted/*/chunks.jsonl` 与 `figures.jsonl` 嵌入生成 `vectorstore/` 的 `manual_chunks` / `manual_figures`，无需重新解析 PDF。
- `--allow-overwrite-legacy` 用于显式确认写入默认指向 `vectorstore/` 的受保护目标；若该目录已有不想丢的本地数据请先备份。
- 注意：抽图图片文件未入库，所以未重解析 PDF 前回答配图会因本地缺图文件被自动跳过（不报错），**文字问答与引用文本正常**。

**方式 B：有 16 份原始 PDF，重建完整图文库（含插图文件）**
1. 将 16 份 PDF 放入 `data/raw_pdfs/`，文件名须与 `configs/manuals.json` 的键完全一致。
2. 重新解析抽图与切分并建向量库（会重写本地 `data/extracted`）：
```powershell
.venv\Scripts\python.exe -X utf8 -m src.ingestion.build_index --allow-overwrite-legacy
.venv\Scripts\python.exe -X utf8 -m src.retrieval.build --persist vectorstore --allow-overwrite-legacy
```
3. 需要额外的语义小节库或紧凑库时，再用一键脚本新建（自动注册，不覆盖 `vectorstore/`）：
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 my-v2 -Reparse -ChunkMin 240 -ChunkMax 400 -Overlap 60
powershell -ExecutionPolicy Bypass -File scripts\store-list.ps1
```
> 扫描页 OCR 依赖 `rapidocr-onnxruntime`（首次运行会下载约 15MB 模型）；如改动了切分重建导致锚点编号变化，可用 `python scripts/reanchor_eval.py` 重锚评测集。

### 5. 启动问答界面

FastAPI 只在本地存在 `web/dist` 时才挂载前端静态页，因此 GitHub 克隆后需先构建一次前端：

```powershell
# 1) 构建 React 前端（生成被 gitignore 的 web/dist）
cd web
npm install
npm run build
cd ..

# 2) 启动 FastAPI（先确保 Ollama 服务在跑；启动时会加载向量库与预热混合检索）
powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1
# 或直接：.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000 （注意：api/server.py 没有 __main__ 入口，python -m api.server 不会启动服务）
```

其他方式：
- 前端开发热更新：`cd web; npm run dev`（Vite 在 `http://127.0.0.1:5173`，已代理 `/api` 到 8000；仍需后端在 8000 运行）。
- 切换向量库：`powershell -ExecutionPolicy Bypass -File scripts\switch-store.ps1 v1-legacy`（或在 Web 界面下拉框切换，仅切已建成的库）。
- Gradio 兜底界面：`.venv\Scripts\python.exe -m app.app`（`http://127.0.0.1:7860`，同样需先建好激活向量库）。

### 6. 运行测试

```powershell
# 标准库 unittest（当前 91 项，无需安装 pytest；含需真实向量库/BGE 的检索测试）
.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```
纯逻辑测试不依赖向量库；`tests/test_retrieval_eval.py` 等真实检索测试需先按第 4 步建好对应本地库与 BGE 模型。

## 当前进度

| 阶段 | 状态 | 产物 |
| --- | --- | --- |
| 手册解析 + 切分 | 完成 | 16 份 / 1242 页 / **1833 chunks**（2026-12-23 前置页过滤+父子索引重建） |
| 图片抽取 | 完成 | 874 张抽出；剔除 25 张「无效图块」（Logo/二维码/页眉脚残片/误判文字块）后 **849 张入库** |
| 扫描页版面切分 | 完成 | 宇树 G1、美的电饭煲共 61 个图区 |
| 图片去重 | 分析完成（当前库未应用） | 46 组 / 67 张可只读复现；⚠ 12-23 重建后 `duplicate_of=0`，849 张入库仍含 67 张重复（见 docs/chunking-strategy.md §2.3） |
| VLM 图片标注 | **完成** | 829 / 874 有描述；其余 45 = 25 张「无效图块」+ 20 张未标注（靠邻近文本入库） |
| BGE 嵌入 + 双索引 | 完成 | `manual_chunks` **1833** + `manual_figures` **849**（含 parent_id/parent_ids 元数据） |
| 混合检索（向量 + 词面融合） | **完成并升级（2026-12-31）** | `lexical.py`（BM25 + coverage）+ `fusion.py` + `search_chunks_hybrid`：默认候选范围 min-max 分数融合 `a=0.5`（`rrf` 可回退）+ 双条件门控 + `top_k=8`；207 正例 recall@8 0.9662→**0.9807**、MRR 0.7895→**0.8480**（12-28 RRF 的 20 题 LLM hit_rate 0.70→0.80 见下文历史记录） |
| LangGraph 链路 | 完成 | **12 节点 + 4 组条件边**（含 subtasks 复合问题节点） |
| 界面 | 完成 | **FastAPI+React 主界面**（会话记忆/产品选择/检索详情）+ Gradio 兜底 |
| 本地推理模型 | 已就位 | **ollama qwen3-4b-rag（GPU）**；HF Qwen3-0.6B/MiniMind2 备选 |

> **任务一与任务二的边界**：`src/retrieval/vectorstore.py` 里的
> `collect_candidates()` / `rerank_figures()` 是「答案生成后再检索图片」的实现，
> 已接入 LangGraph 的 `retrieve_images` 节点。

## 问答链路（LangGraph 深度增强版）

```mermaid
flowchart TD
    START([START]) --> V[validate_input]
    V -->|空问题| FB[fallback]
    V -->|复合问题| ST[subtasks 串行检索+严格生成]
    V -->|通过| RW{rewrite_query?}
    RW -->|开关开| R[retrieve]
    RW -->|默认关| R
    ST --> VC
    R --> G[grade]
    G -->|high| GEN[generate]
    G -->|medium| GENS[generate_strict]
    G -->|low 或检索失败| FB
    GEN --> VC[verify_citation]
    GENS --> VC
    VC -->|校验通过| RI[retrieve_images]
    VC -->|不通过，改用原文摘录| EF[extractive_fallback]
    VC -->|生成失败| FB
    EF --> RI
    RI --> A[assemble]
    FB --> A
    A --> E([END])

    classDef prog fill:#E6F1FB,stroke:#185FA5,color:#0C447C
    classDef model fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class V,R,G,VC,RI,A,FB,EF,ST,RW prog
    class GEN,GENS model
```

> 蓝色 = 程序节点，绿色 = 模型节点（模型调用仅 `generate` / `generate_strict`；
> `subtasks` 内部对每个子任务复用严格生成）。
> `rewrite_query` 节点代码里有，但 `configs/agent.json` 的 `enable_query_rewrite=false`，默认不参与链路。


**哪些由程序控制、哪些由模型生成**（验收会问）：

| 环节 | 归属 | 说明 |
| --- | --- | --- |
| 输入校验 / 检索 / 召回分档 | 程序 | validate_input + @tool 检索（默认 BM25 + 分数融合混合检索，可切 RRF）+ grade 双条件门控（cos≥0.56 或词面覆盖≥0.25）再分档（top1 余弦 ≥0.65 high / 否则 medium） |
| 引用校验 | 程序 | 3-gram 覆盖 + **数值守卫**（手册外参数直接拦截） |
| 摘录兜底 | 程序 | 校验失败时照抄原文，不经过模型 |
| 候选池限定 / 图片精排 | 程序 | 按文档分池防串图（top-1 文档锁池）；余弦 ≥ 0.42，单文档最多 2 张（跨产品复合问题按文档各取，Q20 实测 2 文档 4 张） |
| 兜底话术 | 程序 | ErrorInfo 结构化错误码 → 查表，不靠字符串匹配 |
| **自然语言答案** | **模型** | 仅 generate / generate_strict 两处 |

界面「检索详情」分三段展示：执行路径（模型节点标 `*`）、程序控制步骤、模型生成步骤。
可观测性来自 `trace` 字段，每个事件标 `kind=program|model`。

> **防幻觉核查是启发式词面检查，不是语义蕴含判定**——能拦住"编造手册外数值"，
> 但释义性改写可能误判。界面和报告都如实标明边界。

框架选型对比（AutoGen / AgentScope / CrewAI）见 `docs/agent-framework-comparison.md`，结论：保留 LangGraph。

**召回阈值 `0.56` 与 `0.25` 的真实来源**：20 题小样（16 操作正例 + 2 无关负例 + 歧义题，带 `doc_filter`）上的**人工保守选点，不是公式算出的理论值**：

| 类别 | top-1 分数 |
| --- | --- |
| 相关题（16 题） | 0.509 ~ 0.724 |
| 无关题（2 题） | 0.286 ~ 0.389 |
| 歧义题（Q20，单列不计分界） | 0.602 |

注意：无关最高 `0.389` 与相关最低 `0.509` 的中点（脚本计算值）约为 **`0.45`**；`0.56` **不在** `(0.389, 0.509)` 空档内，而是**高于相关最低分 `0.509`** 的人工上调点（目的：宁可拦掉一部分低分正例，也不让擦边错块进上下文诱发模型编造；Q07 锚点 cos `0.469` 就是被 `0.56` 拦下后靠词面 `0.343≥0.25` 救回的）。早先用 `0.45` 时，「量子计算机怎么搭建」（cos `0.453`）会被判成召回充分、拿路由器手册作答，故把余弦阈值从 `0.45` 人工上移到 `0.56`。
2026-12-28 起加第二道门控：词面覆盖 ≥ 0.25 也放行（20 题里无关最大覆盖 0.156/0.163）。**注意**：扩充标定集（127 正例 / 30 负例 / 10 歧义）复核发现 0.56/0.25 只在 20 题小样成立，库外品牌题（如“苏泊尔电饭煲怎么预约煮饭”）17/30 被误放，单独调阈值解决不了——见 `docs/chunking-strategy.md` §七。

> ✅ **主模型 ollama qwen3-4b-rag**（`model.default=qwen3-4b`，GPU）。
> HF 备选 `models/Qwen3-0.6B/`、`models/MiniMind2/` 权重仍在本地：
> Qwen3 强制关 thinking、CPU fp32、提示词按模型分流；
> `AGENT_MODEL=minimind2 python -m app.app` 可切备选。

## 图片检索的设计要点

图片本身不能被 BGE 嵌入，所以每张图都要先变成一段文本（`search_text`）：

```
【产品名】章节 第N页插图。画面：<VLM描述> 说明：<邻近文本> 图中文字：<OCR/矢量取字>
```

四个必须踩对的点：

1. **本语料几乎没有图注**（实测 5 份正式手册 `^图\s*\d+-\d+` 命中 0 次），
   所以图文关联靠**空间邻近 + 阅读顺序 + 「如图/参见图」引用词**，不靠图注正则。
2. **矢量图要单独取字**：石头 G10S Pro、大疆 Mic2 全篇是矢量插图，
   `get_images()` 返回 0、OCR 也无从下手，必须用 `page.get_text(clip=bbox外扩)` 从文本层挖标签。
3. **套话必须清洗**：「配图仅供参考，请以产品实际为准」紧贴图片，
   空间邻近判据下必然胜出，不清掉会让所有图的向量高度相似、检索失效。
4. **候选池必须锁死单个产品**：实测「怎么把机器人搬起来」会同时命中石头和宇树，
   若把两个文档的图都放进池子，就会把宇树的充电图配给扫地机。

## 切分与检索的实现说明（必读）

这一节是为了避免后来者误判方向。**当前实现不是定长滑窗切分，也没有改过数据路径。**

### 1. 切分办法：结构化切分 + 原子图组绑定

不是按字符硬切，而是 element-based chunking（`src/ingestion/chunker.py`）。
核心目的只有一个：不让「图注在 A 块、图片在 B 块」。

| 步骤 | 做什么 | 为什么 |
| --- | --- | --- |
| ① 元素流 | PyMuPDF 解析出段落 / 标题 / 图片，带页码 | 保留版面结构 |
| ② 按句切 | 中文句末标点断句；英文句点**必须后跟空格**才断 | 否则 `4.5V`、`1.2.3` 会被切开 |
| ③ 原子单元 | 每张图挂到它**后面那一句**上，打包时绝不从中间断开 | 图是给下面那段做说明的 |
| ④ 打包 | `min_size=300`、`max_size=480`、`overlap=80` | 课程要求 300~600 / 50~100 |
| ⑤ 嵌入前 | 剥掉 `[[FIG:...]]` 占位符 | 占位符不是自然语言，会污染向量 |

**overlap 按整句回退**，从尾部往前累加不超过 80 字，不按字符位置硬截；
图片占位符不重复计入 overlap。

**为什么上界收到 480 而不是课程允许的 600**：`bge-small-zh-v1.5` 输入窗口 512 token，
中文约 1 字 1 token，600 字符会超窗被截断，尾部信息直接丢。480 仍落在 300~600 区间内。

实测（2026-12-23 重建，1833 条）：**最大 479 字、超 480 上界 0 条**（旧库联想目录块最大 2495 字已修复）；
带图 chunk 463 条。前置页过滤剔除目录 3 页/封面 2 页/版权保修卡块若干，详见 `docs/chunking-strategy.md`。

`chunk_min/chunk_max` 注意口径：在 `v1-legacy`（旧 `chunker.py`）中 300~480 配合 `_split_long_unit` 实现任何块 ≤480 字；在 `v2-section`（`chunker_v2.py`）中 `240/400/60` 是**装箱与短块合并的软目标**，真正硬上界是嵌入护栏 **430 字 + 496 token**（因此 v2 块正文 max=430 字）。
> **Chroma `documents` 与嵌入文本口径（分库如实区分）**：`v1-legacy` 历史入库时 `documents` 已剥掉 `[[FIG:]]` 占位符；`v2-section` / `v3-compact` 建库在 `documents` 中**保留** `[[FIG:]]` 供图注原位补回，但**两者送入 BGE 嵌入前统一调用 `strip_fig_marks` 剥离占位符**。因此嵌入向量用的文本 max token 实测为 **v1=464、v2=412、v3=401**，**超 512 token 块数均为 0**（旧说法「v1 有 58 块超 512 / max=978」是把含占位符的存储字符串误当嵌入文本统计所致，已核实纠正）。

### 2. 切分侧历史缺陷（2026-12-23 已修，记录在案）

1. ~~`target` 死参数~~ —— 已删除。
2. ~~联想目录页 2495 字怪物块~~ —— 双管齐下：`frontmatter.py` 把目录页整页剔出元素流
   （点线识别兼容「单点+空格」形态）；`_split_long_unit` 增加点线/换行二级切分+硬截兜底，
   **任何 chunk 不超 480 字**成为硬不变量（测试守护）。
3. ~~版权页/保修卡短块~~ —— 块级关键词剔除（联想 17 块/石头 6 块等）。
4. **新增父子索引（small-to-big）**：章节父块（≤1500 字，不嵌入）+ 子块携带
   `parent_id`/`parent_ids`，命中后按预算扩展父块给模型，单事实不再被大块稀释。
   开关 `flags.enable_parent_expansion`。设计全文见 `docs/chunking-strategy.md`。

### 3. 路径处理：Junction（`E:\\.vs_links`）与 `_ascii_safe_path()`（多库安全前提）

**它不改数据位置、不复制向量库文件，`vectorstore/` 与各 `vectorstores/<id>` 始终在原目录。**

它解决的是 chromadb 1.5.9 在 Windows 上的一个 bug：加载 HNSW 段时把路径按**窄字符**
交给 hnswlib 的 `open()`，路径含中文（本项目目录就叫「软件课设智能体」）时打不开，报：

```
Error loading hnsw index: Error constructing hnsw segment reader
```

单变量对照（同一份 33MB 索引，只改路径写法）：

| 传给 chromadb 的路径 | 结果 |
| --- | --- |
| `"vectorstore"`（相对，全 ASCII） | OK |
| `"E:/code/软件课设智能体/vectorstore"`（绝对，含中文） | **报错** |
| `"E:/.vs_links/vs_<sha1前12位>"`（绝对，纯 ASCII 目录联接） | **OK** |

**现行 `_ascii_safe_path()`（`src/retrieval/vectorstore.py:50-89`）顺序**：
1. 绝对路径本身全 ASCII → 原样返回；
2. 含非 ASCII → **优先调用 `_junction_for(abspath)`**：在盘符根目录 `E:\.vs_links\vs_<sha1前12位>` 用 `mklink /J` 创建指向真实 `persist_dir` 的 Junction（免管理员权限、不移动数据、不改进程 cwd），校验 `realpath` 指向正确后返回该绝对路径；若已存在同名陈旧联接，只用 `cmd /c rmdir` 删联接本身（不删目标文件）再重建；
3. 仅当 Junction 创建失败且相对路径也含中文时，才走最后的兜底 `os.chdir(parent)`（**正常本机环境全部走第 2 步，不会改 cwd**——这也是多向量库能同时打开而不互相踩 cwd 的前提）。

> ⚠ **严禁用 `Remove-Item -Recurse` 删 `E:\.vs_links` 下的目录**：递归删除可能穿透联接误删真实向量库！代码内清理陈旧联接只用 `rmdir`。

### 4. 召回阈值与双条件门控是怎么来的

2026-12-28 复算（`scripts/calib_threshold.py`，20 题，带 `doc_filter`），按 top-1 余弦分布：

| 类别 | top-1 分数 |
| --- | --- |
| 相关题（16 题） | 0.509 ~ 0.724 |
| 无关题（2 题） | 0.286 ~ 0.389 |
| 歧义题（Q20，单列） | 0.602 |

无关题最高 0.389，相关题最低 0.509，两区间空档为 (0.389, 0.509)（宽 0.120，脚本中点约 0.45）；**0.56 不在空档内，而是高于相关最低 0.509 的人工保守工作点**。
**取舍原则是「宁可误拒，不可误答」**：降阈值会让「文档对、片段错」的 chunk 通过门控，
模型照着错片段编、引用校验反而通过——那才是真正的幻觉入口。

> 早先用 0.45 时，「量子计算机怎么搭建」会被判成召回充分、拿路由器手册作答，已修正。

**2026-12-28 起：混合检索 + 双条件门控。** 向量分不够时，词面覆盖（字符二元组 + IDF 加权，
`src/retrieval/lexical.py`）够高也放行：`cosine >= 0.56 or lexical_coverage >= 0.25`。
20 题里无关题全库最大词面覆盖 0.156 / 0.163；Q07 正确块 cos 0.469 但覆盖 0.343 → 放行。**扩充标定集复核（127 正例/30 负例/10 歧义，`scripts/calib_expanded.py`）**：现行阈值正例命中 120/127（94.5%），但库外品牌题被误放 17/30、歧义题 10/10；余弦/词面两条分布严重重叠，全局阈值无法做到零误放——需“全部产品”模式加产品/品牌校验（§七，本轮未改生产阈值）。

### 5. 混合检索落地与二次升级 + 双条件门控

#### 5.1 现行默认：向量余弦 + 二元组 BM25 分数融合（2026-12-31 升级）

**改动范围与接线（生产、配置、脚本同一套代码）**：
- `src/retrieval/lexical.py`：`LexicalIndex` 同时提供 `coverage(query)`（二值 IDF 覆盖，只用于门控第二判据）
  与 `bm25(query)`（二元组 BM25，`k1=1.5`、`b=0.75`，用于词面候选排序；同样剥离 `[[FIG:...]]` 占位符）。
- `src/retrieval/fusion.py`：纯函数 `fused_scores`（mask 内各自 min-max 归一后凸组合）、`top_k`
  （分数降序、块下标升序破平，可复现）与 `rrf_fuse`（回退用）。
- `src/retrieval/vectorstore.py`：`DualIndex.search_chunks_hybrid` 在首次混合检索时一次性原子构建并缓存
  `(LexicalIndex, L2 归一化向量矩阵 E, doc_id 数组, 原文与元数据)`。score 模式直接算精确 `E @ qv` 与 BM25，
  在 `doc_filter` 范围内融合取 top-k（**精确矩阵余弦，不走 ANN 近似，也不再每次查询从 Chroma 补取全候选向量**）。
- **参数透传闭环**：`configs/agent.json` 的 `thresholds.hybrid_fusion`（`"score"` 默认 / `"rrf"`）与
  `hybrid_vector_weight`（默认 `0.5`）经 `ManualAgent._retrieve`、复合子任务 `_run_subtasks`、`search_with_trace`
  透传到 `search_chunks_hybrid`，并写入 `trace` 的 `detail.args`（含 `mode="hybrid"`、`fusion`、`vector_weight`）。
  `hybrid_pool` 与 `rrf_k` 只在 `fusion="rrf"` 时生效。
- **门控不变**：每条 hit 的 `score` 仍是余弦相似度，`_grade` 与 `_run_subtasks` 继续用
  `score >= 0.56 or lexical_coverage >= 0.25`，`quality` 分档仍看余弦最大值；hit 另附
  `lexical_coverage`、`lexical_bm25`、`hybrid_score` 便于观测。
- **缓存失效**：`DualIndex.build()` 自动失效本实例混合缓存；`store_router.register_store()` 与
  `src/retrieval/build.py` 会调用新增的 `store_router.invalidate_index_cache()` 清理进程内缓存的 `DualIndex`
  （只移除缓存引用，不置空 `client`，不打断在途请求）。
- **脚本与生产同口径**：`eval_retrieval_ab.py`、`calib_expanded.py`、`compare_stores.py`、`run_human_eval.py`、
  `eval_topk_sweep.py`、`probe_hybrid_full.py` 均改为调用生产融合/词面函数或 `search_with_trace` 并传全参数。
  历史 v1 基线文件（`docs/calib-expanded.json`、`docs/e2e-result.json`、`docs/human-eval*.json`）不会被新脚本静默覆盖
  （默认改写带模式后缀的新文件，或需显式 `--overwrite` / 显式默认参数）。

**离线 A/B 实测**（`scripts/eval_retrieval_ab.py`，`docs/retrieval-ab.json`，`v1-legacy` 1833 chunks，
207 正例带各自 `doc_filter` + 46 全库负例，`k=8`，门控 `0.56 / 0.25`；score/rrf 直接调用生产 `fusion.py`）：

| 变体 | recall@8 | MRR | 正例过门控率 | 负例误放（门控代理） |
| --- | ---: | ---: | ---: | ---: |
| 旧基线：二值覆盖 + 等权 RRF（pool=20） | 0.9662 | 0.7895 | 0.9662 | 0.5217 |
| 等权 RRF + BM25（`fusion="rrf"`, pool=20） | 0.9710 | 0.8239 | 0.9662 | 0.5217 |
| **分数融合 + BM25，a=0.5（现行默认）** | **0.9807** | **0.8480** | 0.9662 | 0.5000 |
| 分数融合 + BM25，a=0.4（仅高 1 题，防过拟合未选） | 0.9855 | 0.8515 | 0.9662 | 0.4783 |
| 分数融合 + BM25，a=0.3 / 0.6 / 0.7 | 0.9807 / 0.9807 / 0.9614 | 0.8432 / 0.8383 / 0.8200 | 0.9662 / 0.9662 / 0.9614 | 0.4783 / 0.5217 / 0.5217 |

- 选 `score, a=0.5` 而非 `a=0.4`：`a` 在 `0.3~0.5` recall@8 都 ≥0.9807，`0.4` 只在 207 题里多中 1 题，避免过拟合取等权。
- **跨库复测（同 207 正例/46 负例，`score a=0.5` vs 旧 `cov_rrf/pool20`，非全面碾压如实记录）**：

  | 向量库 | cov_rrf recall@8 / MRR | score a=0.5 recall@8 / MRR | 负例误放代理（旧 → 新） | 说明 |
  | --- | --- | --- | --- | --- |
  | `v1-legacy` | 0.9662 / 0.7895 | **0.9807 / 0.8480** | 0.5217 → **0.5000** | recall/MRR 双升 |
  | `v2-section` | 0.9082 / 0.7750 | **0.9130 / 0.7868** | 0.5435 → **0.5217** | recall/MRR 双升（64 人味 recall 0.953→0.969） |
  | `v3-compact` | **0.9227** / 0.7565 | 0.9179 / **0.7806** | 0.5435 → **0.5217** | recall 少中 1 题（207 题中；20 题集 16/16→15/16），但 MRR 与误放代理改善 |

  报告文件：`docs/retrieval-ab.json`、`docs/retrieval-ab.v2-section.json`、`docs/retrieval-ab.v3-compact.json`（按库隔离）。
- **生产 vs 离线一致性实测**：对三个库（`v1-legacy`/`v2-section`/`v3-compact`）各测 15 组查询（5 个问句 × score a=0.5 / score a=0.4 / rrf a=0.5，三库共 45 组），
  生产 `search_chunks_hybrid` 返回顺序与离线融合公式 **0 不一致**；热态单次混合检索均值 **11.8~13.7ms**（原半成品实现每次查询补取全候选向量需 80~130ms，12-28 词面 RRF 约 18ms）。
  （注：BM25 在 64 人味题集上 `score a=0.5` recall@8 为 0.9375，`bm25_rrf` / 部分变体为 0.9375~0.9531，非所有子集都单调提升，完整分数据集指标见 JSON `by_dataset`。）
- **16 题专项（`eval_topk_sweep.py`）**：k=8 锚点过门控仍为 16/16，MRR 0.854（12-28 RRF 为 16/16、MRR 0.875——16 题小样本 MRR 略低，大样本 207 题 MRR 由 0.7895 升至 0.8480）；k≥3 全部 16/16。纯向量基线复测与原表完全一致（k=6 14/16，MRR 0.812）。
- **扩充标定集（`scripts/calib_expanded.py`，v1，`docs/calib-expanded.score_a0.5.json`）**：
  源 chunk 进入融合 top-8 从 **123/127 → 127/127（100%）**，过门控正例从 **120/127 → 124/127（97.64%）**；
  剩余 3 题（P017/P071/P077）均为源块已进 top-8 但 `cos<0.56 且 cov<0.25` 被门控拦下。
  因为门控阈值未动，30 负例误放仍是 **17/30**、歧义 **10/10**，网格仍无「零负例误放」配置——全库品牌外误放是门控/产品校验问题，不能靠换融合方式宣称解决。

**20 题真实 LLM 端到端对比**（`scripts/run_benchmark.py qwen3-4b`，`v1-legacy`，`qwen3-4b-rag`，`k=8`，LangGraph 完整链路）：

| 检索配置 | `retrieval_hit_rate` | 固定兜底节点 | 引用校验后摘录兜底 | 直接模型生成且过校验 | p50 / p95 / max |
| --- | ---: | ---: | ---: | ---: | --- |
| 12-28 历史基线（coverage RRF，首题含 50.9s 冷加载） | 0.800 | 3（Q17/Q18/Q19） | 0 | 17 | 2415 / 9202 / 50944ms（`docs/e2e-result.json`，未覆盖） |
| **12-31 现行 score a=0.5** | **0.800** | **3（Q17/Q18/Q19）** | **0** | **17** | 2060 / 5711 / 8175ms（`docs/e2e-result.score_a0.5.json`） |
| 12-31 回退对照 BM25+RRF（`fusion="rrf"`, a=0.5） | 0.800 | 3（Q17/Q18/Q19） | 2（Q12/Q20） | 15 | 1597 / 5013 / 8868ms（`docs/e2e-result.bm25_rrf_a0.5.json`） |

- 12-31 两轮模型已热加载（max 均在 8.8s 内，12-28 的 max 含首题模型冷加载），p50/p95 还受模型当轮输出长度与 KV cache 影响，**不能单凭 20 题宣称延迟大幅下降**；确定结论是 score a=0.5 在新融合下保持了 17 题生成、0 摘录、0 额外兜底，而 BM25+RRF 多触发 2 道引用校验摘录（Q12、Q20）。

**回退与调参**（改 `configs/agent.json` 后重启 API/Gradio 生效）：
- `thresholds.hybrid_fusion: "rrf"` → 回退 BM25 + 加权 RRF（`hybrid_pool`、`rrf_k` 生效）。
- `flags.enable_hybrid_retrieval: false` → 回退纯向量检索 + 余弦单门控。

#### 5.2 历史基线：混合检索 RRF + 双条件门控（2026-12-28 实测留档）

问题：一块 450~470 字里常塞十来个互不相关的要点，单个事实被稀释，Q07 就是典型
（正确片段 cos 0.469、向量 rank 9）。

改法（12-28 版）：`doc_filter` 内 **RRF(向量 top-20, 词面覆盖 top-20)** 融合取 top-k，门控改双条件；
**不需要重建向量库**（切分、嵌入、HNSW 一个字节不动），词面索引首次构建约 1.1s、每查询约 18ms、
无需 jieba。实测（`scripts/eval_topk_sweep.py`）：

| 方案 | 锚点过门控（16 题） | 锚点 MRR |
| --- | --- | --- |
| 纯向量 k=6（原） | 14/16 | 0.812 |
| 纯向量 k=10 | 14/16（Q07 进候选但仍被 0.56 拦） | 0.819 |
| 混合 RRF k=6 | 16/16 | 0.875 |
| 混合 RRF k=8（现行） | 16/16 | 0.875 |

端到端（qwen3-4b-rag，20 题，同日 A/B）：hit_rate **0.700 → 0.800**；兜底 5 → 3；
引用校验拦截 2 → 0；模型生成 13 → 17 题。代价：p50 1661 → 2415ms（平均上下文块 4.06 → 6.25 个）。
`top_k_chunks` 取 8 而非 6：k=6 时 Q13 模型拒答，k=8 多一个上下文块后正常作答（k=6 复跑 3 次均拒答）。
已知负面：Q07 答成"移除束桨器"漏了"云台保护锁扣"；Q20 语义偏题却通过词面校验——详见 `docs/e2e-record.md` §6。

## 多向量库路由与 v2 切分策略（2026-12-28 实测）

> 详细专篇见 **`docs/vector-store-router.md`**；切分与评测对比专篇见 **`docs/chunking-strategy.md` §八~§十**。

### 1. 设计要点：支持任意第 N 个库，原库永久保留

- **通用注册表**：`configs/vectorstores.json` 的 `stores` 是字典（key = 任意合法 `store_id`），**不写死两个库**。以后新建第 4、第 5 个库，或把外部已有 Chroma 目录 `register-store.ps1` 挂进来，都能在下拉框里直接切换。
- **三层激活优先级**：`store_router._ACTIVE_OVERRIDE`（当前进程内热切覆盖）> 环境变量 `VECTOR_STORE` > 注册表 `default`。当前仓库 `default = "v1-legacy"`（保留原基线为默认启动库）。
- **换库总变量（单点解耦）**：库 ID 与旧目录路径只在 `src/retrieval/store_router.py` 定义一次（`LEGACY_STORE_ID` / `LEGACY_PERSIST_DIR` / `LEGACY_SOURCE_ROOT`），业务代码、脚本、测试统一引用，不再各处写死。测试经 `tests/store_test_config.py` 取库与路径：把 `VECTOR_STORE`（或 `RAG_TEST_STORE`）一处改成任意已建库即可整套换库跑测试；`RAG_EVAL_STORE` 切评测锚点源库；`RAG_SECOND_STORE` / `RAG_OCR_REF_STORE` 控制对比脚本默认第二库与 OCR 基准库；`RAG_BUILD_STORE_ID` 为建库兜底（不设且未传 `--store-id` 明确报错，不再偷偷默认 `v2-section`）。
- **自包含与防串库**：每个新库有独立 `persist_dir`、`source_root`（自己的 `chunks.jsonl`、`parent_index.jsonl`、`elements.jsonl`）和原始插图目录。父块扩展、图片路径均**只查本库，不回退拿 v1 顶替**；图片 URL 携带 `?store=<store_id>`，切换库后历史对话里的旧库图片仍能正确显示。

```mermaid
flowchart LR
    FE["React 前端下拉 / Gradio 下拉"] --> API["FastAPI POST /api/stores/active"]
    PS["switch-store.ps1 / store_cli.py"] --> REG[("configs/vectorstores.json")]
    PS -. "HTTP 热切运行中的 API" .-> API
    API --> SR["store_router.get_index(id)"]
    GD["Gradio on_store_change"] --> SR
    SR --> V1["v1-legacy（只读基线）<br/>vectorstore/ + data/extracted/"]
    SR --> V2["v2-section（语义小节+正文修复）<br/>vectorstores/v2_section/"]
    SR --> V3["v3-compact（第 3 库离线复用）<br/>vectorstores/v3-compact/"]
    SR --> VN["…第 N 个库<br/>register-store.ps1 挂载"]
```

### 2. 三个已建库真实规模与策略对照（Chroma 实测计数）

| store_id | 目录 (`persist_dir`) | 策略与参数（软目标/重叠） | 子块 chunks | 父块 parents | Chroma 入库图 | 图注覆盖率 | 目录点线泄漏块 / 孤儿序号行 | 嵌入 max token（strip 后，超512=0） |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `v1-legacy` | `vectorstore/` | 旧句子跨节打包 `300~480/80` | 1833 | 1318 | 849 | 94.7% | 7 / 2572 | 464 |
| `v2-section` | `vectorstores/v2_section` | `parser_v2` 正文保护 + `chunker_v2` 语义小节 `240~400/60`（父块 ≤1100） | 3042 | 1142 | 791 | **99.87%** | **0 / 0** | 412 |
| `v3-compact` | `vectorstores/v3-compact` | 离线复用 v2 元素，参数 `200~340/50` | 2881 | 1142 | 791 | **99.87%** | **0 / 0** | 401 |

> 图片对账（v2 / v3 完全一致）：PDF 抽图 `874` = 入库 `791` + 哈希去重 `59` + 无效图块剔除 `24` + 缺文件 `0`（v1 未做哈希去重与图注像素复核剔无效图，849 张入库含 67 张重复）。`v2` 图片对账 16 份逐份闭合，详见各库 `manifest.json`。

### 3. 一键脚本对照表（全部在 Windows PowerShell 实跑验证）

| 脚本 | 常用命令 | 作用 |
| --- | --- | --- |
| `scripts/build-store.ps1` | `... -File scripts\build-store.ps1 <id> -Reparse [-ChunkMin 240 -ChunkMax 400 -Overlap 60]` | 重解析 16 份 PDF 建全新向量库并自动注册，绝不碰 v1 |
| 同上（离线复用） | `... build-store.ps1 <id> -ReuseElements vectorstores\v2_section\extracted -ChunkMin 200 -ChunkMax 340 -Overlap 50` | 不重跑 OCR/PDF 解析，秒级切分+嵌入建第 N 个切分实验库（可加 `-LimitDocs 2` 冒烟） |
| `scripts/switch-store.ps1` | `... switch-store.ps1 v2-section` | 默认持久化写 `default` + 同步热切本地 8000 端口 API |
| 同上（只热切） | `... switch-store.ps1 v2-section -NoPersist` | 仅热切运行中的 API，不改重启默认库（加 `-NoLiveApi` 则只切 CLI 本进程，退出即失效） |
| `scripts/register-store.ps1` | `... register-store.ps1 my-ext <已有Chroma目录> -SourceRoot <插图与父块根> -ReadOnly` | 把任意已建好的 Chroma 目录挂进路由（第 N 库直接索引过来） |
| `scripts/unregister-store.ps1` | `... unregister-store.ps1 my-ext` | 仅从路由表移除（**默认绝不删磁盘文件**；`v1-legacy` 拒绝注销） |
| `scripts/compare-stores.ps1` | `... compare-stores.ps1 [-StoreA <id>] [-StoreB <id>] [-OcrRefStore <id>] [-Out docs\my-compare.json]` | 只读对比两库的切分结构、三层漏斗证据命中、门控正负例表现；不传库名时 A 默认 `v1-legacy`、B 自动取注册表另一已建库，可用 `RAG_SECOND_STORE`/`RAG_OCR_REF_STORE` 覆盖 |

### 4. 切分实测结论（诚实版，不吹新库全面碾压）

- **结构与去噪全面改善**：目录点线泄漏块 `7→0`、孤儿序号行 `2572→0`、命名章节归属率 `97.11%→99.54%`、图注覆盖率 `94.7%→99.87%`、子块平均正文从 `458.2` 字收敛到 `263.8` 字（降低单块主题稀释）。修复了 `parser_v2` 初版误删正文的问题后（Ender3 电压防烧机警告、宇树 G1 封面安全声明等已实测找回），20 题中 16 道操作题混合检索 Recall@8、A 单块含锚点率、B 生产上下文证据率 **v1 与 v2 均为 1.0**（旧误删版 v2 为 0.9375）。
- **门控误拒与负例误放不因换切分库根治**：同一 127 正例 + 30 负例下，两库门控通过率均为 `125/127`（**98.43%**），拒掉的同为 `P017`（cos `0.5523`）与 `P071`（cos `0.4175`）；30 负例误放行率 v1 **`60.0%`（18/30）**、v2 **`56.7%`（17/30）**，`0.56/0.25` 门控本身对库外/近域问题区分力不足。
- **127 整串锚点口径 v2 低于 v1，已查明非丢正文主因**：在统一共享原文核验短语（127/127 可核验）下，生产上下文整串全含率 v1 `95.28%` vs v2 `87.40%`；但按「≥80% 连续字符内容覆盖」为 `96.06%` vs `91.34%`，「≥60%」为 `96.06%` vs `95.28%`。差距主要来自 v2 切块变小后跨块/图标/菜单符号插断使原长句不再连续，加上 `P039`（`2.1安装电池13`）、`P064`（`与 iOS 手机配对连接4`）两题**目录页标题+页码拼接假锚点被 v2 正确滤除**。逐题证据见 `docs/chunking-strategy.md` §九。

<!-- README-HUMAN-UI-SEC:START -->
## 人味针对性测试样例与苹果质感 UI（2026-12-28 晚）

### 1. 人味样例集 `configs/eval_human.json`（64 正例 + 14 负例，逐条原文核验）

- **像真人问的**：由 16 份手册原文通读后按日常口语手写（如「我家路由器是双频合一的 5G WiFi，石头扫地机死活搜不到网络，这机器是不支持 5G 吗？」「Pocket 3 想蓝牙直连我手头的一代 DJI Mic 发射器能配上吗？」），每份手册 4 题，与旧 20 题和 127 扩充题**零重复**。
- **防捏造硬核验**：`scripts/build_human_eval.py` 断言每条 `must_contain` 与 `evidence` 出现在声明页原文、且位于相邻 1~3 个非页码元素拼接窗口内（挡住目录页码假锚点）；评分特征词逐字出自该页原文；64/64 锚点在 v1 与 v2 单一 chunk 中均完整存在。防捏造单测在 `tests/test_human_eval.py`（全量单测已达 **82 项 OK**）。
- **怎么跑**：
  ```powershell
  # 三库全量（64 正例 + 14 负例，真实 LLM 全链路，不污染会话库/不改 API 激活库）
  powershell -ExecutionPolicy Bypass -File scripts\run-human-eval.ps1 -AllBuilt
  # 冒烟或指定某几个库（-StoreIds 接受字符串数组）
  powershell -ExecutionPolicy Bypass -File scripts\run-human-eval.ps1 -StoreIds @('v1-legacy','v2-section') -Limit 10
  # 仅测检索与门控（不跑 LLM，秒级完成）
  powershell -ExecutionPolicy Bypass -File scripts\run-human-eval.ps1 -AllBuilt -NoLlm
  ```
- **实测摘要**（全量结果自动同步自 `docs/human-eval-summary.json`，完整案例与根因见 `docs/e2e-record.md` §8 和 `docs/chunking-strategy.md` §十一）：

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

### 2. 任务 2：苹果质感 Web UI（framer-motion + Radix + Lucide）

- 全面重构 `web/src/`：macOS 极光柔光背景与 Finder 毛玻璃 Source List 侧栏、`layoutId` 弹簧滑动选中块、蓝紫渐变 squircle App 图标与渐变 Hero 大字（配 4 张人味示例问题卡）、macOS 工具栏毛玻璃胶囊（含切库 loading 与关闭态横幅）、iMessage 渐变蓝气泡 + 圆角毛玻璃答案卡、插图白卡与毛玻璃页码胶囊、`AnimatePresence` 引用面板、macOS Quick Look 风 Radix Dialog Lightbox、聚焦蓝环毛玻璃输入框。
- 保留全部原有 `data-testid`；修复主题 localStorage 首帧覆盖窗口并在主题切换时保持消息流 `scrollTop`。
- 改完 `web/src` 必须重新 `cd web; npm run build`（FastAPI 托管的是 `web/dist`）。前端端到端测试：`& .\.venv\Scripts\python.exe -X utf8 scripts\web_ui_e2e.py`（Playwright + 系统 Chrome），当前实测 **10/10 通过**（`docs/web-ui-e2e.json`），详见 `docs/web-frontend.md` §八。
<!-- README-HUMAN-UI-SEC:END -->

### 3. 混合检索二次升级后的人味集复测（2026-12-31，独立于上方 12-28 RRF 快照）

上方表格与失败案例仍是 `docs/human-eval-summary.json`（2026-12-28 混合 RRF）的留档。12-31 用生产 `run_human_eval.py`（`v1-legacy`，`qwen3-4b-rag`，默认 `agent.ask` 完整 LLM 链路）对三种配置复测；**受保护历史文件均未覆盖**，新结果分别存于 `docs/human-eval.score_a0.5-summary.json` 与 `docs/human-eval.rrf-summary.json`（及对应逐库 `.score_a0.5.json` / `.rrf.json`）：

| 指标（64 正例 + 14 全库负例，`v1-legacy`） | 12-28 历史 RRF（coverage+RRF） | 12-31 score a=0.5（现行默认） | 12-31 BM25+RRF（`fusion="rrf"`, a=0.5） |
| --- | ---: | ---: | ---: |
| Recall@K（raw top-8 含 `must_contain`） | 0.9219（59/64） | 0.9219（59/64） | **0.9375（60/64）** |
| 门控放行率 | 0.9531 | 0.9531 | 0.9531 |
| 过门控引用块含 `must_contain` | 0.8125 | 0.7969 | **0.8281** |
| **最终回复要点命中率** | **0.5781（37/64）** | **0.5781（37/64）** | 0.5625（36/64） |
| 模型直接答对率（不经摘录兜底） | 0.3594（23/64） | 0.3438（22/64） | **0.3906（25/64）** |
| 降级摘录率 | 0.5469 | 0.5938 | **0.5469** |
| 页码引用命中率 | **0.8906** | 0.8594 | **0.8906** |
| 负例门控硬拒答 / 综合误放率 | 0.5714 / 0.4286 | 0.5714 / 0.4286 | 0.5714 / 0.4286 |
| 正例平均耗时（含模型生成） | 3.169s | 1.573s | 1.586s |

**怎么解读（不挑好看的写）**：
1. **检索排序层选 `score` 的依据充分**：纯检索 `eval_retrieval_ab.py` 中，`score a=0.5` 在 `v1/v2/v3` 三个库的 recall@8 与 MRR **全部高于 `bm25_rrf`**（v1 0.9807/0.8480 vs 0.9710/0.8239；v2 0.9130/0.7868 vs 0.9034/0.7599；v3 0.9179/0.7806 vs 0.9130/0.7488）。127 扩充集源块入 top-8 也从 123/127 升到 127/127。
2. **LLM 端人味集上 `score` 与 `bm25_rrf` 互有胜负、幅度在几题之内**：`score` 的最终用户要点命中与 12-28 持平（37/64），模型直接答对少 1 题、降级摘录多 3 题；`bm25_rrf` 模型直接答对多 3 题，但最终要点命中少 1 题。逐题对比 `score` vs 12-28 有 14 题状态变化（模型直接答对 +4/-5，要点命中 +4/-4），14 道负例 0 题变化——波动主要来自上下文内容/顺序变化后模型生成与 `verify_citation` 启发式拦截（见 §8.2 已知瓶颈），不是门控误放变差。
3. **保留 `score` 为默认，同时开放 `rrf` 回退**：若后续更看重人味集模型直接生成率，可在 `configs/agent.json` 设 `thresholds.hybrid_fusion="rrf"` 一行切换（已实测全链路透传生效）；两者平均检索本身仅十几毫秒，表中 1.57s vs 3.17s 的平均耗时差主要来自 12-28 与 12-31 运行时模型热度/生成长度差异，**不当作融合方式带来的确定性提速**。
4. `--no-llm` 检索专项也跑过三库（结果在 `docs/human-eval.no-llm-summary.json`，其中「答案要点」字段在该模式是上下文文本匹配、不代表 LLM 作答，故不在此引用为作答指标）；它与 `agent.ask` 的差异在于不经过 NFKC 查询归一化与复合问题 `subtasks` 拆分路径，不能与上表混作同一口径。

## 开发计划

**任务一 · 离线建库**
- [x] 环境与依赖锁定
- [x] PDF 解析：文本层检测，扫描页 OCR 兜底（55 页）
- [x] 图片抽取：位图 / 矢量渲染 / 扫描页版面切分
- [x] 图片去重：dHash + aHash + 像素差异三重判据（46 组/67 张可复现；⚠ 当前库未应用，见 docs/chunking-strategy.md §2.3）
- [x] 切分策略（300~480 字符 / overlap 80，图与说明绑成原子单元）
- [x] 前置页过滤（封面/目录/版权保修卡）+ 章节父子索引（2026-12-23）
- [x] 尺寸硬不变量（任何 chunk ≤480）+ 评测锚点重锚脚本
- [x] BGE 嵌入 + Chroma 双索引，写入完整元数据
- [x] VLM 图片标注 829 / 874（25 张无效图块剔除后入库 849；其余 20 张未标注靠邻近文本入库）
- [x] 图文二次检索（单产品候选池 + 阈值触发）
- [x] 混合检索（向量 + 词面覆盖 RRF）+ 双条件门控 + top_k=8（2026-12-28，hit_rate 0.70→0.80）
- [x] 混合检索升级：二元组 BM25 + min-max 分数融合（默认 a=0.5，可切 RRF），全链路/配置/评测脚本同口径与缓存失效（2026-12-31，207 正例 recall@8 0.9807、MRR 0.8480）

**任务二 · Agent 链路**
- [x] LangGraph 图：retrieve → grade → generate → retrieve_images，含 fallback
- [x] 检索封装为可调用方法，节点间用 TypedDict 状态传递
- [x] 无结果 / 空输入 / 异常三种兜底话术
- [x] 召回阈值实测标定（0.56 余弦 + 词面覆盖 0.25 双条件）
- [x] **接入本地真实推理**（主模型 ollama qwen3-4b-rag，20 题真实问答已实测）

**任务四 · 界面**
- [x] Gradio：问题输入 + 产品下拉 + 答案 + 图片画廊
- [x] 检索详情折叠区（执行路径 / 命中片段 / 相似度 / 配图判定）
- [x] 空输入提示、等待态、无图时正常显示
- [x] 图片点击放大（Gallery.select → 独立大图面板；无浏览器自动化，未做真点验证）
- [x] 启动预热（先加载向量库与模型，避免首问 30 秒空等；实测 16.8~20.6 秒）

**收尾**
- [x] 端到端测试脚本与实测记录（`scripts/run_benchmark.py` → `docs/e2e-record.md`）
- [x] 20 题评测集 v2（人工定题 + 逐字片段断言；v1 因单字匹配挑错 chunk 已废弃）
- [x] 召回阈值实测标定（`scripts/calib_threshold.py`）
- [ ] 全量答案逐条人工评估（2026-12-28 抽查 4 条：Q07 漏答、Q20 偏题已记录；17 条未逐条评分）
- [x] 中期报告（2026-11-30）已交付：13 页，七章齐全

## 已验证 / 未验证

诚实记录，避免把没测过的当已实现：

| 项 | 状态 | 说明 |
| --- | --- | --- |
| 检索召回正确性 | ✅ 已验证 | 2026-12-31 现行 score+BM25：20 题 LLM 链路 `retrieval_hit_rate=0.800`（与 12-28 RRF 相同），离线 207 正例 recall@8 `0.9807`、MRR `0.8480`（v1）；三库生产与离线融合顺序 0 不一致。纯向量 20 题基线 0.700。口径：top-1 块文档正确且过门控（文档级命中，不验答案内容） |
| 无关问题不硬答 | 🔶 小样本通过 | 原 20 题里 2 个无关题全部走 fallback；**扩充 30 负例（含库外品牌）17/30 被现行门控误放**，见 docs/chunking-strategy.md §七 |
| 跨产品配图 | 🔶 部分实现 | 候选池按文档分池（top-1 锁池）；但最终选图允许 ≤3 文档×2，Q20 实测 4 张来自 2 文档，检索详情文案仍写"锁定 X" |
| 链路节点流转 | ✅ 已验证 | **91 项测试全绿**（2026-12-31 全量 `.venv/Scripts/python.exe -m unittest discover -s tests` 实跑 OK；环境未装 pytest。含 BM25/融合/缓存/透传、多库路由、换库总变量解耦、parser_v2 正文保护、人味样例原文核验等） |
| 界面构建 | ✅ 已验证 | 17 个产品选项（全部产品 + 16 手册），Blocks 构建成功，启动预热 16.8~20.6 秒（12-23 前测） |
| **回答质量** | 🔶 部分验证 | qwen3-4b：现行 score a=0.5（2026-12-31）20 题模型生成 17 / 兜底 3 / 摘录 0（同 12-28）；64 人味集最终要点命中 57.81%（同 12-28）、模型直接答对 34.38%（12-28 为 35.94%，BM25+RRF 为 39.06%）。历史人工抽查 Q07 漏答、Q20 语义偏题等已知问题见 `docs/e2e-record.md` |
| 图文配合准确度 | 🔶 部分验证 | 16 道操作题均配 2 张 + Q20 配 4 张（2 文档）；"配得对不对"未逐条评 |
| 图片点击放大 | 🔶 部分验证 | Web 前端引用面板图片点击/原图加载已在 Playwright 冒烟中验证（`web_smoke.py`）；Gradio 画廊真点未重测 |
| 多向量库切换（第3库任意路由） | ✅ 已验证 | API / `switch-store.ps1` / `register-store.ps1` / `unregister-store.ps1` / Gradio / Playwright 前端下拉全链路 **24/24 检查通过**（`docs/router-api-e2e.json`），跨库插图 `?store=` 404 防串实测通过 |
| 推理速度 | ✅ 已实测 | **2026-12-28 混合 k=8：p50 2415ms / p95 9202ms**（含首题冷加载 50.9s）；同机纯向量基线 1661/5746ms；旧 0.6B CPU p50 9603ms |

## 交付节点

| 内容 | 命名 | 截止 |
| --- | --- | --- |
| 中期报告（每组一份） | 小组成员姓名.docx | 2026-11-30 |
| 课程设计报告（每人一份） | 个人姓名_学号.docx | 2027-01-06 |
| 源码 + 用户使用说明书（每组一份） | 小组成员姓名.rar | 2027-01-06 |
| 现场验收 | — | 2027-01-06 |

评分：现场验收 60% + 课程文档 40%。重点看 Agent 设计规范性、RAG 检索完整性、回答准确无幻觉、界面美观。


