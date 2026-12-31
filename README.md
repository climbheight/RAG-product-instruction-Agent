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
| 向量库 / 检索 | **Chroma**（多库注册路由，非写死单库） | 基线 `v1-legacy`：1833 子块 + 849 图（永久保留只读）；新库 `v2-section`：3042 子块 + 791 图；第 3 库 `v3-compact`：2881 子块 + 791 图。**混合检索** RRF（top_k=8），双条件门控 cos≥0.56 或词面覆盖≥0.25（真实来源与局限见下文） |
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
│   ├── retrieval/        # BGE 嵌入、Chroma 双索引、混合检索、store_router.py 多向量库路由注册中心
│   ├── agent/            # LangGraph 图：状态、12 节点、4 组条件边、阈值配置、防幻觉校验
│   └── llm/              # 本地推理封装：LLMBase / OllamaLLM / HFLocalLLM / MockLLM
├── api/                  # 服务层（项目根目录下，不在 src/ 内）：FastAPI server.py / pages.py / memory.py
├── app/
│   └── app.py            # Gradio 兜底界面（含启动预热）
├── web/                  # React 演示前端（Vite + shadcn/ui + Lucide）
├── configs/
│   ├── manuals.json      # 16 份手册的 doc_id / 品牌 / 型号映射
│   ├── agent.json        # 阈值 / 话术 / 提示词 / 开关，单点配置
│   ├── vectorstores.json # 多向量库路由注册表（stores dict + default），由 store_router 维护
│   ├── eval_questions.json  # 20 题评测集（v2，人工定题 + 逐字片段断言）
│   └── eval_expanded.json   # 扩充评测集（127 正例 + 30 负例 + 10 歧义）
├── data/
│   ├── raw_pdfs/         # 16 份课程手册（.gitignore，本地保留）
│   └── extracted/        # v1-legacy 专属解析产物（只读保护，严禁覆盖）
├── vectorstores/         # 新建向量库独立目录（如 v2_section/、v3-compact/，各自含 extracted/、manifest.json）
├── docs/
│   ├── course/           # 课程 PPT、任务书、指导书（.gitignore）
│   ├── annotation-requirements.md   # 图片标注规范（VLM 图注三段式要求）
│   ├── chunking-strategy.md         # 切分与检索策略（§一~§七 v1 基线；§八~§十 v2 切分、锚点核验与阈值来源）
│   ├── vector-store-router.md       # 多向量库路由专篇（N 库注册/建库/挂载/切换、隔离保护、Junction 原理）
│   ├── web-frontend.md              # FastAPI+React 前端与界面层实测记录
│   ├── agent-framework-comparison.md # 框架选型对比（保留 LangGraph 的依据）
│   └── e2e-record.md                # 端到端实测记录（2026-12-28 现行，含 A/B 与负面结果）
├── audits/               # 验收审查（PROGRESS.md 索引 + 各轮审计报告）
├── models/               # 本地模型权重（.gitignore）
├── scripts/              # 一键 ps1（建库/切库/挂载/注销/对比）+ run-human-eval.ps1 人味评测 + web_ui_e2e.py 前端实测
├── tests/                # 82 项单元测试（2026-12-28 全量实跑 OK：含路由注册表、换库总变量解耦、parser_v2 正文保护、人味样例原文核验、链路、标定完整性）
├── vectorstore/          # v1-legacy Chroma 持久化目录（永久只读保留）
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

> `data/raw_pdfs/` 与 `docs/course/` 已加入 `.gitignore`，仅本地保留，不提交到仓库。

## 快速开始

```bash
# 1. 环境（uv 管理，依赖与缓存全部落在项目目录内，不写 C 盘）
#    uv.toml 已配好：清华源 + cache-dir=.deps/uv-cache
uv venv .venv --python 3.13
uv pip install -r requirements.lock.txt     # 精确复现（推荐）
# 或按版本区间装最新兼容版：
# uv pip install -r requirements.txt

# 跑脚本直接用 venv 里的解释器，不必激活：
#   .venv/Scripts/python.exe -m src.ingestion.build_index
# 要激活：source .venv/Scripts/activate   （Windows Git Bash）

# 2. 嵌入模型权重（bge-small-zh-v1.5，约 96MB）
#    放到 models/bge-small-zh-v1.5/，需含：
#    config.json  model.safetensors  tokenizer.json  vocab.txt
#    1_Pooling/config.json（必须含 "embedding_dimension": 512）
#    也可不下载，代码会回落到 HF 仓库名自动拉取

# 3. 向量库说明与多库建库
#    仓库已自带原基线库 v1-legacy（vectorstore/ + data/extracted/）以及新库 v2-section、v3-compact，
#    默认直接启动即可，不必重新建库！v1 两个目录受只读保护，旧脚本默认拒绝覆盖（直接运行退出码 2）。
#    新建自己的向量库（绝不覆盖 v1，自动注册进路由表）：
powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 my-store -Reparse -ChunkMin 240 -ChunkMax 400 -Overlap 60
#    若只改切分参数想离线秒级复用已解析元素（零 OCR 重跑）：
powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 my-store2 -ReuseElements vectorstores\v2_section\extracted -ChunkMin 200 -ChunkMax 340 -Overlap 50

# 4. 切换当前使用的向量库（三库随时互切，原库不删）
powershell -ExecutionPolicy Bypass -File scripts\switch-store.ps1 v2-section            # 持久化切换 + 同步热切本地 8000 API
powershell -ExecutionPolicy Bypass -File scripts\switch-store.ps1 v1-legacy -NoPersist  # 只热切 API，不改重启默认

# 5. 启动推理服务（主模型走 ollama）
ollama serve                                  # 需已 ollama create qwen3-4b-rag

# 6. 启动界面（二选一）
python -m api.server                          # FastAPI 后端 http://127.0.0.1:8000
cd web && npm install && npm run dev          # React 前端（演示主界面）
python -m app.app                             # 或 Gradio 兜底 http://127.0.0.1:7860
```

### 接入本地推理模型（必做，否则只有占位输出）

**主模型已切到 ollama 的 `qwen3-4b-rag`**（`configs/agent.json` `model.default=qwen3-4b`，
GPU 推理，20 题 p50 约 1.1s）。HF 小模型保留为备选（CPU 演示/离线兜底）：

```bash
# 方案 A：MiniMind2（课程首选，权重 208MB）
# 下载 jingyaogong/MiniMind2 的全部非 images/ 文件到 models/MiniMind2/

# 方案 B：Qwen3-0.6B（课程允许的备选）
# 下载 Qwen/Qwen3-0.6B 到 models/Qwen3-0.6B/
```

放好后 `load_llm()` 会自动扫描 `models/` 下第一个含 `config.json` 的非 bge 目录并加载；
也可显式指定：`load_llm("models/MiniMind2")`。

> 扫描页 OCR 需要 `rapidocr-onnxruntime`，首次运行会下载约 15MB 的模型。
> 切分重建后评测锚点会重编号：`python scripts/reanchor_eval.py` 重锚 `_source_chunk`。

## 当前进度

| 阶段 | 状态 | 产物 |
| --- | --- | --- |
| 手册解析 + 切分 | 完成 | 16 份 / 1242 页 / **1833 chunks**（2026-12-23 前置页过滤+父子索引重建） |
| 图片抽取 | 完成 | 874 张抽出；剔除 25 张「无效图块」（Logo/二维码/页眉脚残片/误判文字块）后 **849 张入库** |
| 扫描页版面切分 | 完成 | 宇树 G1、美的电饭煲共 61 个图区 |
| 图片去重 | 分析完成（当前库未应用） | 46 组 / 67 张可只读复现；⚠ 12-23 重建后 `duplicate_of=0`，849 张入库仍含 67 张重复（见 docs/chunking-strategy.md §2.3） |
| VLM 图片标注 | **完成** | 829 / 874 有描述；其余 45 = 25 张「无效图块」+ 20 张未标注（靠邻近文本入库） |
| BGE 嵌入 + 双索引 | 完成 | `manual_chunks` **1833** + `manual_figures` **849**（含 parent_id/parent_ids 元数据） |
| 混合检索（向量+词面 RRF） | **完成（2026-12-28）** | `src/retrieval/lexical.py` + `search_chunks_hybrid` + 双条件门控 + `top_k=8`；hit_rate 0.70→0.80 |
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
| 输入校验 / 检索 / 召回分档 | 程序 | validate_input + @tool 检索（混合 RRF）+ grade 双条件门控（cos≥0.56 或词面覆盖≥0.25）再分档（top1 余弦 ≥0.65 high / 否则 medium） |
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

### 5. 已落地：混合检索 RRF + 双条件门控（2026-12-28）

问题：一块 450~470 字里常塞十来个互不相关的要点，单个事实被稀释，Q07 就是典型
（正确片段 cos 0.469、向量 rank 9）。

改法：`doc_filter` 内 **RRF(向量 top-20, 词面覆盖 top-20)** 融合取 top-k，门控改双条件；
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
| 检索召回正确性 | ✅ 已验证 | 20 题 `retrieval_hit_rate = 0.800`（16/20，2026-12-28 混合检索 + top_k=8）；纯向量基线 0.700。口径：16 道操作题 top-1 文档正确且过门控（文档级命中，不验答案内容） |
| 无关问题不硬答 | 🔶 小样本通过 | 原 20 题里 2 个无关题全部走 fallback；**扩充 30 负例（含库外品牌）17/30 被现行门控误放**，见 docs/chunking-strategy.md §七 |
| 跨产品配图 | 🔶 部分实现 | 候选池按文档分池（top-1 锁池）；但最终选图允许 ≤3 文档×2，Q20 实测 4 张来自 2 文档，检索详情文案仍写"锁定 X" |
| 链路节点流转 | ✅ 已验证 | 20 题执行路径符合预期，**82 项测试全绿**（2026-12-28 全量 `unittest discover -s tests` 实跑 OK，含多库路由、换库总变量解耦、parser_v2 正文保护、人味样例原文核验等） |
| 界面构建 | ✅ 已验证 | 17 个产品选项（全部产品 + 16 手册），Blocks 构建成功，启动预热 16.8~20.6 秒（12-23 前测） |
| **回答质量** | 🔶 部分验证 | qwen3-4b（2026-12-28）：模型生成 17 题 / 兜底 3 题 / 摘录兜底 0 题；人工抽查 4 条：Q08/Q13 正确、Q07 漏答（只答束桨器，漏云台保护锁扣）、Q20 语义偏题却过校验；17 条未逐条评分 |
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


