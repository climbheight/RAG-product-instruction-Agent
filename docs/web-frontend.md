# Web 前端与接口层（2026-12-14 初版；2026-12-15 切 Qwen3-4B via ollama；2026-12-28 接入多向量库路由切换）

Gradio 版（`app/app.py`）保留为兜底界面；新增一套可对外演示的 Web 界面：
**FastAPI 接口层 + React 前端 + 会话记忆压缩**。两者共用同一个 `ManualAgent` 内核与同一个 sqlite 会话库。
2026-12-28 起，两套界面都支持**在多个向量库之间切换**（由 `src/retrieval/store_router.py` 统一路由，不写死库数量，详见 `docs/vector-store-router.md`）。

## 一、怎么跑

```powershell
# 0. ollama 模型服务（Qwen3-4B，模型库固定 E 盘；11434 已在跑可跳过）
powershell -ExecutionPolicy Bypass -File scripts\start-ollama.ps1

# 1. 后端（加载 BGE + chroma；2026-12-15 热启动约 37s，首次更久）
powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1
#    或手动：.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000

# 2. 打开 http://127.0.0.1:8000/          ← 前端已构建在 web/dist，由后端直接托管
```

不依赖 ollama、切回本地 HF 小模型（CPU）时，启动前设：

```powershell
$env:AGENT_MODEL = "qwen3-0.6b"   # 或 minimind2；可选名见 src/agent/config.py 的 model.paths
```

前端改代码时走热更新：

```powershell
cd web
npm run dev          # 5173，/api 自动代理到 8000
npm run build        # 产出 dist/，后端自动托管，刷新页面即生效
```

冒烟测试（Playwright + 系统 Chrome，不下载 Chromium）：

```powershell
.\.venv\Scripts\python.exe scripts\web_smoke.py
```

## 二、接口一览（`api/server.py`）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/status` | 就绪状态、模型名、产品清单、向量库统计、会话列表、`store` 多库路由信息（含 `active`、`default`、`items` 全部注册库列表及各自 Chroma 真实片段/图数） |
| GET | `/api/stores` | 返回与 `status.store` 相同的 `store_router.status_payload()`（`active`/`default`/`active_label`/`env_override`/`items`），供前端下拉渲染与验收查询 |
| POST | `/api/stores/active` | body `{store_id: str, persist: bool=false}`：热切当前 FastAPI 服务路由到的向量库（先预热新库索引和 `ManualAgent` 成功后再原子替换，失败不影响原库）；`persist=true` 同时写回注册表 `default` 供重启保持。未注册 404、未建库 400。返回 `{ok, active, persisted, stats:{chunks, figures}, store}` |
| POST | `/api/chat` | `{q, doc_id, conversation_id}` → 答案 + 引用 + 插图 + trace + 记忆元信息；额外返回 `store_id`（本轮实际作答的向量库 ID），且 `refs[]`、`figures[]` 均带 `store_id` 字段，`figures[].url` 带 `?store=<store_id>` 查询参数 |
| GET | `/api/conversations` | 会话列表 |
| POST | `/api/conversations` | 新建会话 |
| GET | `/api/conversations/{cid}` | 取某会话全部问答轮（含每轮引用，可回放） |
| DELETE | `/api/conversations/{cid}` | 删除会话 |
| GET | `/api/page/{doc_id}/{page}` | 手册原页 JPEG（140dpi，首次约 2s，之后读缓存 ~7ms） |
| GET | `/api/figure/{doc_id}/{rel}?store=<store_id>` | 手册插图原图。`store` 指定时严格读取该库 `source_root` 下的图，**未传 `store` 时读取当前激活库 `source_root`**；若目标库没有该文件返回 **404**（绝不跨库拿 v1 同名图顶替），目录穿越返回 400 |

接口层只做四件事：解析请求、取会话记忆、调 `ManualAgent`、把 state 剪成 UI 需要的形状。
检索、阈值、图片精排、兜底判断全部留在 `src/agent/graph.py`，没有在这里复制一份。

## 三、会话记忆与压缩（`api/memory.py`）

三层结构：

1. **原文层**：`messages` 表，一问一答两行，永不删除。UI 回放、验收追溯都靠它。
2. **摘要层**：`conv_summary` 表，一条会话一行，记录「已压缩到第几轮」+ 摘要文本。
3. **拼装层**：进 prompt 的 `context_text` = 摘要 + 最近 2 轮原文，硬截断到 1600 字。

触发规则：待压缩轮次总字符 > 2400 且轮数 > 2 时，把最早的若干轮交给本机模型压成
≤600 字备忘录（只保留产品型号、已确认条件、未解决问题，**不写步骤和数值**），
`covered_turns` 记录进度，避免每轮重复压缩。

两条硬规则：

- **摘要只用于解析指代，不作为事实依据**：它在 prompt 里位于
  `【补充上下文（仅用于理解指代，不作为事实依据）】` 段，答案解析仍只能来自检索到的【资料】。
- **摘要失败不阻断提问**：模型异常 → 退化成抽取式压缩（问句 + 答案首句截断），
  并回传 `degraded=True`，前端显示「上下文降级压缩」，而不是悄悄丢掉历史。

前端会把「已把 N 轮压成摘要 / 接续 N 轮摘要」显示在每条回答的页脚，压缩是可观察的。

## 四、界面与交互（`web/src/`）

- 组件栈：React 18 + TypeScript + Tailwind CSS + **Radix UI（Dialog / Tooltip）** + **framer-motion（Spring 弹簧物理动画）** + **Lucide React 图标**（均为项目 `package.json` 已有第三方依赖，未额外引入重型组件库）。
- 版面：左侧 macOS Finder 风格毛玻璃会话侧栏（宽 276px，移动端 288px 毛玻璃抽屉）+ 中间问答流（最大宽 820px）+ 底部悬浮毛玻璃输入胶囊；页面背景为低饱和 macOS 极光柔光。
- 引用溯源：答案里的 `[n]` 是圆角药丸按钮；点击后通过 `AnimatePresence` 平滑展开引用面板（左原页图、右书名/相似度/页码胶囊/原文摘录卡片），点原页图打开 Radix Dialog Lightbox（深色毛玻璃浮层，支持 Escape 关闭）。模型没输出 `[n]` 时，答案下方自动补一行「参考页码」胶囊按钮（`refc-{n}`），**保证任何一条命中都能点开原页，不依赖模型守格式**。
- 状态可视化：等待态带脉冲呼吸点与 shimmer 骨架、切库下拉 loading 旋转图标与禁用态、检索过程 trace 可折叠展开、耗时/记忆压缩/降级提示在页脚显示。
- 深浅色：`useState` 惰性初始化读取 localStorage（**修复旧版 useState 固定 light 导致挂载时先写一次 light 再被 saved 纠正的覆盖窗口，改为惰性初始化首屏即正确主题**），切换主题时保存并恢复消息流 `scrollTop`（不跳滚动位置），刷新后主题保持。

### 向量库切换（`web/src/App.tsx`）

- 下拉 `data-testid="store-select"`（保留原生 `<select>` 以支持键盘与自动化选择，外观封装为无边框毛玻璃胶囊）：选项来自 `/api/status` 的 `store.items`（仅显示 `built=true` 已建库），option 文本为 `{id}{is_default ? "（默认）" : ""}`，value 为 `store_id`；库数量不限（当前 3 个：`v1-legacy`、`v2-section`、`v3-compact`）。
- 选择变化调用 `api.switchStore(nextId)`（`POST /api/stores/active`，默认 `persist=false` 只热切当前服务不改重启默认）；成功后重新拉取 `/api/status` 同步侧栏片段/插图统计，并弹出毛玻璃提示条 `data-testid="store-notice"`（带关闭按钮），文案保持契约兼容：
  `已切换向量库：{active_label}（{chunks} 片段 · {figures} 插图）。后续提问使用新库；上方历史回答仍来自切换前的库。`
- **历史消息与图片不串库**：旧轮次返回的 `figures[].url` 内嵌了当时的 `?store=<旧库id>`，切库后浏览器再次加载历史图片仍从原库读取。
- 切换失败显示毛玻璃提示条 `data-testid="store-error"`（文案 `向量库切换失败：{原因}`，可手动关闭），前端选择器回到当前真实激活库。

## 五、实测记录（2026-12-15 前端实测；检索侧 12-23/12-28 更新见 `docs/e2e-record.md`）

> 下表保留当时的负面结果；其中"封面页排第一"已由 2026-12-23 前置页过滤修复（封面文字剔除 + 目录整页剔除），
> "短问法召回退化"截至 2026-12-28 未复测（`enable_query_rewrite` 仍为 false）。

| 项 | 结果 |
|---|---|
| 后端启动 | 0.6B 时代首次 109s、缓存热后 62s；4B 时代 API 与 ollama 拆成两进程，API 热启动实测 36.9s（BGE + chroma，不含 4B 首次入显存） |
| 单轮问答 | 0.6B/CPU 时代 4.5~9.6s；4B/ollama(Q4_K_M,GPU) 热轮实测 1.1~2.7s（含检索+生成+引用校验），模型冷加载首轮约 7s |
| 4B 多轮追问 | 「滤网怎么清洁/多久换」实测 2.7s 返回结构化步骤+周期、6 条引用且未降级；同一问题在 0.6B 时代曾因引用覆盖不足退化成摘录 |
| 原页渲染 | 首次 2.1s / 51KB，缓存后 7ms |
| 前端构建 | 1661 模块，JS 280KB（gzip 91KB），CSS 28KB（gzip 6KB） |
| 交互冒烟 | 14 项断言全过（空态/提问/引用展开/原页加载/追问接续/深色/移动端抽屉/无 JS 异常） |
| **0.6B 内联引用** | **失败**。给 prompt 加「每句末尾标 [1]」后，0.6B 要么不标，要么标了导致引用校验覆盖率不足，答案被降级成摘录兜底。已回滚该 prompt 改动，改由前端兜底索引承担溯源 |
| 封面页排第一 | **已修复（2026-12-23）**：`frontmatter.py` 把封面文字剔除、目录整页剔除，封面图保留；修复前的现象是问石头 G10S Pro 时 top1 命中第 1 页封面/前言。 |
| 短问法召回退化（4B 复测，2026-12-15） | 同一主题，完整问法「启动扫拖前要整理哪些线材和物品」1.4s 通过；简化成「启动前要清理什么」时召回命中封面碎片，触发 `CITATION_CHECK_FAILED` 摘录兜底，过短的追问甚至 `NO_RELEVANT_CHUNK`。**截至 12-28 未复测**：`enable_query_rewrite` 仍为 false；混合检索未专门处理短问/指代，列在后续待办。 |

## 六、生成模型后端（ollama / Qwen3-4B）

- 接入代码：`src/llm/ollama_backend.py` 的 `OllamaLLM`，实现 `LLMBase` 契约
  （`generate(prompt, max_new_tokens)`、`prompt_style="qwen3"`、`available`）；
  `src/llm/base.py` 的 `load_llm()` 对模型名 `qwen3-4b` 路由到该后端。
  配置：`configs/agent.json` 与 `src/agent/config.py` 的 `model.default="qwen3-4b"`、
  `max_new_tokens=512`；`qwen3-0.6b`/`minimind2` 仍保留为 `AGENT_MODEL` 可切回的 HF 备选。
- 服务：本机 ollama HTTP（默认 `http://127.0.0.1:11434`），非流式 `/api/chat`，
  `num_ctx=8192`、`temperature=0`、`repeat_penalty=1.05`，`keep_alive=10m`。
- **关键坑 1：ollama 库的 `qwen3:4b` 是思考专用权重。** 其 GGUF 元数据
  `general.finetune=Thinking`、`name=Qwen3 4B Thinking 2507`，模板末轮强制开 `<think>`，
  `think:false`、`/no_think`、删模板思考头都无法稳定关闭，推理会漏进答案。
  改用 ModelScope 的 **hybrid** 版 `Qwen/Qwen3-4B-GGUF`（Q4_K_M，约 2.33GiB）。
- **关键坑 2：hybrid 也要显式预填空思考块。** 官方 `tokenizer.chat_template` 在
  `enable_thinking=false` 时给末轮拼的是
  `<|im_start|>assistant\n<think>\n\n</think>\n\n`；写死该前缀的 Modelfile 见
  `models/Modelfile.qwen3-rag`，导入命令
  `ollama create qwen3-4b-rag -f models/Modelfile.qwen3-rag`。
  实测裸问 4.3s 返回、无 `thinking` 字段、无推理泄漏。
- **模型存储迁移。** 托盘 ollama 是设置 `OLLAMA_MODELS` 之前启动的旧进程，不继承用户变量，
  曾把约 2.4GB 权重写入 `C:\Users\WXDN\.ollama`。已 `robocopy /MOVE` 到
  `E:\ollama\models` 并把 C 盘原目录做成 junction；但旧库 manifest 与 ollama 0.40.12
  出现 `bad manifest ... cannot find path`（v1/v2 与 registry 域名混存），故课设改用
  全新空库 **`E:\ollama\serve-models`**（用户级 `OLLAMA_MODELS` 已指向它），
  GGUF 源文件在 `E:\ollama\gguf`。旧 `E:\ollama\models`（含 Thinking 版 blob）
  与 C 盘 junction 暂留，确认不再回退后可手动清理，**未自动删除**。
- 显存：4B Q4 运行时约 5.4~6.6GB / 8GB（含桌面合成占用），属可演示范围；
  若显存吃紧可减小 `num_ctx` 或关闭其他占显存程序。
- 一键脚本：`scripts/start-ollama.ps1`（起 E 盘库并校验 `qwen3-4b-rag` 可见）、
  `scripts/start-api.ps1`（先 ollama 后 uvicorn）。

## 七、多向量库切换前端实测（2026-12-28 晚）

- 环境：FastAPI 单端口 `127.0.0.1:8000` 直接托管最新构建的 `web/dist`（构建产物 JS 中已确认包含 `store-select` / `store-notice`），Playwright 驱动本机系统 Chrome（无头模式）。
- 断言结果（全部通过，已并入 `docs/router-api-e2e.json`）：
  1. `store-select` 包含 `v1-legacy`、`v2-section`、`v3-compact` 三个 option，初始 value 与后端 `active` 均为 `v1-legacy`；
  2. 选择第 3 库 `v3-compact` 后，`select.value`、`store-notice`（含 `v3紧凑块离线复用库（2881 片段 · 791 插图）`）与后端 `/api/status` 的 `store.active` 全部变为 `v3-compact`，`store-error` 数量为 0；
  3. 切换到 `v2-section` 后新建会话提问「石头 G10S Pro 启动前需要清理地面上的什么？」，等待 `[data-testid="turn-0"] .answer` 出现且非空（实际返回「石头 G10S Pro 启动前需要清理地面上的散落的线材、硬物、尖锐物体（如铁钉、玻璃）。」），后端 `active` 确认为 `v2-section`；
  4. 最后在前端切回 `v1-legacy`，DOM `value`、notice 与后端 `active` 恢复一致。
- 备注：前端构建文件 `web/dist` 需保持为包含多库切换逻辑的最新构建；若修改了 `web/src` 代码，需重新 `cd web && npm run build` 后再测 8000 单端口托管版本。

## 八、任务 2 苹果质感 UI 重构与实测（2026-12-28 晚）

### 8.1 设计语言与实现细节

| 模块 | 苹果风格实现（代码位置） |
| --- | --- |
| 品牌与空状态 | 侧栏品牌区 36×36px squircle 图标（圆角 11px，`px-4 pt-3 pb-3`），右侧两行文字显式行高（18px/14px）+ 固定 4px 间距、图标文字横向 13px，文字块与图标中心偏差 0px；图标左沿、新建对话卡片左沿、会话项卡片左沿统一对齐在距侧栏卡片内沿 16px 的同一竖线，并与顶栏工具栏胶囊同轴（top=25px）；`app-icon` 蓝-靛渐变（`145deg #32a5ff→#0071e3→#5e5ce6`，内高光+外投影）；Hero 区底层铺 24px 网格径向波点矩阵（`body::after`，`z-index:1` 在极光之上、所有毛玻璃 `z-10` 之下，`pointer-events:none`，径向遮罩向阅读区渐淡，透过 `backdrop-filter` 被磨砂柔焦，深浅色各自配色）；空状态标题Hero 标题「手册里的答案，一问便知。」42px / `-0.032em` 字距 + 蓝紫渐变文字；4 张人味口语推荐问题卡错峰弹簧入场（`framer-motion` `SPRING_SOFT`），悬停微抬升、箭头胶囊变色 |
| 侧栏 | `sidebar-glass` 毛玻璃 Source List；当前选中项用 `motion.span layoutId="sidebar-active-pill"` 实现跨会话点击的弹簧滑动背景块；删除按钮二次确认变为红色「确认」小胶囊 |
| 顶栏 | macOS 工具栏胶囊（`.toolbar-pill`，`saturate(180%) blur(24px)`、圆角 9999px、0.5px 发丝描边）；库切换带 Database 图标与切库 loading 旋转指示；模型状态胶囊带绿色光晕圆点；深浅色圆形切换按钮带 Radix Tooltip |
| 对话气泡与卡片 | 用户气泡 `.user-bubble` 为 iMessage 风格 `#0a84ff→#0064e0` 线性渐变、圆角 22px（右下角 7px 小尾巴）、内高光；助手回答为圆角 22px 毛玻璃卡片；插图缩略图升级为 16px 圆角白底卡片 + 右下角毛玻璃页码胶囊（替代旧版大面积黑渐变遮罩），悬停 `scale(1.02)` |
| 引用与弹层 | `RefPanel` 通过 `AnimatePresence` 高度+透明度过渡展开，切换页码时正文 `motion.div` 淡入；`Lightbox` 使用 Radix Dialog + Framer Motion `scale(0.94→1)` 弹簧过渡，深色半透明毛玻璃外框（类 macOS Quick Look 预览） |
| 底部输入框 | `.composer-shell` 28px 大圆角毛玻璃悬浮框，聚焦时外圈 4px 蓝色柔光（`--accent-ring`），发送按钮 `motion.button whileTap={{ scale: 0.88 }}` |
| 滚动与响应式 | 主题切换经 `useLayoutEffect` 还原 `scrollTop`（实测 140px 位置切换前后零偏移）；仅当距底部 <240px 时新消息才平滑滚到底，阅读历史时不打断；1024px 以下侧栏切为带背景模糊遮罩的弹簧抽屉 |

### 8.2 保留的测试锚点（向后兼容）

全部原有 `data-testid` 均保留不变：`store-select`、`product-select`、`status-dot`、`store-notice`、`store-error`、`new-chat`、`conv-item-{id}`、`composer-input`、`send-btn`、`turn-{i}`（内部 `.answer`）、`cite-{n}`、`refc-{n}`、`ref-panel-{n}`、`ref-pill-{n}`、`drawer`。

### 8.3 构建与 Playwright 实测结果

- 生产构建：`cd web && npm run build`（含 `tsc --noEmit` 严格类型检查）通过；产物 JS `406.21 kB`（gzip `131.74 kB`，含 framer-motion 完整动效库），CSS `35.83 kB`（gzip `7.75 kB`），由 FastAPI 8000 端口单端口直接托管（改完 `web/src` 后必须重新 `npm run build` 才能在 8000 端口看到新版）。
- 端到端测试脚本：`scripts/web_ui_e2e.py`（Playwright + 系统 Chrome `C:\Program Files\Google\Chrome\Application\chrome.exe`，桌面 1440×900 @2x 与移动端 390×844 @2x 双视口），结果落盘 `docs/web-ui-e2e.json`：
  **10/10 全部通过**（`all_pass=true`）：
  1. 启动加载与 `store-select` 三库选项、与后端 `/api/status` 的 `active` 一致；
  2. 顶栏选择器实测计算样式 `backdrop-filter: saturate(1.8) blur(24px)`、圆角 `9999px`；
  - 新增 `2b` 左上角几何对齐断言：图标 36px、距侧栏卡片顶 12.5px、图标/新建按钮/会话项左沿统一在 29.0px、与顶栏胶囊同 Y、标题副标题间距 4px、图标与文字横向间距 13px、文字块与图标垂直居中偏差 ≤1.5px（实测 0.00px）；
  - 新增 `2c` 底层波点矩阵断言：`body::after` 为 `radial-gradient` 且 `background-size: 24px 24px`、带 `mask-image` 渐变、`z-index: 1 < 10`、`pointer-events: none`、深色模式波点颜色自动切换（并输出 3 倍超清左上角特写 `var/ui_brand_corner_detail.png`、浅色整屏 `var/ui_dotgrid_light_full.png`、深色整屏 `var/ui_dotgrid_dark_full.png`）；
  3. 空状态 Hero 标题 `42px` 与推荐卡片渲染；
  4. 切库全流程：`v1-legacy → v2-section → v1-legacy`，断言提示条文案、侧栏片段数同步刷新、通知可关闭、切回后后端 active 一致；
  5. 真实提问「石头 G10S Pro 启动前需要清理地面上的什么？」→ 非空回答「石头 G10S Pro 启动前需要清理地上的各类线材（包括集尘座的电源线）和贵重物品。」且气泡含 `linear-gradient`；
  6. 引用面板展开、原页图真实加载（`naturalWidth > 0`）、Lightbox 放大弹出与 Escape 关闭、检索过程折叠；
  7. 深色主题切换后背景 `rgb(0, 0, 0)`、`localStorage` 持久化、消息流 `scrollTop` 保持 `140` 不变，刷新后深色保持；
  8. 移动端 390×844 视口 `scrollWidth - innerWidth <= 1`（零横向溢出）、桌面侧栏隐藏、毛玻璃抽屉滑入与点击新建后自动关闭。
- 测试自清：脚本结束时自动通过 API 删除本次测试新建的 3 个会话，并把 API 激活库恢复为测试前的 `v1-legacy`，不污染老板原有会话列表与库路由状态。
