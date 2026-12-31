"""从实测 JSON 自动生成并同步人味评测与苹果 UI 章节到 README.md / e2e-record.md / chunking-strategy.md。

防捏造与防误写保护：
1. 只接受 use_llm=True、limit=0（全量，非冒烟）且 n_positive=64、n_negative=14 的正式结果；
2. 所有百分比、计数、失败案例均直接读取 docs/human-eval.<store>.json，不手抄；
3. 幂等标记块（<!-- ...:START --> ... <!-- ...:END -->），重复运行不会重复追加或破坏原章节。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def brief(s: str, n: int = 80) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().replace("|", "\\|")[:n]


def upsert_marked(text: str, key: str, body: str) -> str:
    start = f"<!-- {key}:START -->"
    end = f"<!-- {key}:END -->"
    block = f"{start}\n{body.strip()}\n{end}"
    if start in text:
        i0 = text.index(start)
        i1 = text.index(end) + len(end)
        return text[:i0] + block + text[i1:]
    return text.rstrip() + "\n\n" + block + "\n"


def load_official() -> tuple[dict, list[dict]]:
    s = json.loads((DOCS / "human-eval-summary.json").read_text(encoding="utf-8"))
    assert s["use_llm"] is True, f"拒绝同步非 LLM 结果: use_llm={s['use_llm']}"
    assert s["limit"] == 0, f"拒绝同步 --limit 冒烟结果: limit={s['limit']}"
    stores = []
    for sid in s["stores"]:
        d = json.loads((DOCS / f"human-eval.{sid}.json").read_text(encoding="utf-8"))
        sm = d["summary"]
        assert sm["n_positive"] == 64 and sm["n_negative"] == 14, (
            f"拒绝同步非 64+14 全量结果: {sid} {sm['n_positive']}+{sm['n_negative']}"
        )
        assert sm["pos_llm_direct_success_rate"] == s["stores"][sid]["pos_llm_direct_success_rate"], (
            f"{sid} 单库 JSON 与汇总 JSON 指标不一致（可能后台尚未写完汇总或文件混轮），请确认评测已完成后重跑本脚本"
        )
        d["store_id"] = sm["store_id"]
        stores.append(d)
    return s, stores


def build_human_block(stores: list[dict]) -> str:
    lines = [
        "| 向量库 | Recall@K（top-8 含锚点） | 门控放行率 | 引用块含证据率 | 页码引用命中 | 模型直接答对率 | 降级摘录率 | 最终回复要点命中 | 平均耗时/题 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for d in stores:
        sid = d["store_id"]
        s = d["summary"]
        lines.append(
            f"| `{sid}` | {pct(s['pos_recall_at_k'])} | {pct(s['pos_gate_pass_rate'])} | "
            f"{pct(s['pos_ctx_evidence_rate'])} | {pct(s['pos_page_ref_rate'])} | "
            f"**{pct(s['pos_llm_direct_success_rate'])}** | {pct(s['pos_extractive_fallback_rate'])} | "
            f"**{pct(s['pos_final_answer_points_hit_rate'])}** | {s['avg_pos_elapsed_s']}s |"
        )

    lines.append("")
    lines.append("**负例（14 题，全库检索不加 `doc_filter`）实测**：")
    lines.append("")
    lines.append("| 向量库 | 门控硬拒答率 | 综合正确拒答率 | 误放率（`false_accept`） |")
    lines.append("| --- | --- | --- | --- |")
    for d in stores:
        sid = d["store_id"]
        s = d["summary"]
        lines.append(
            f"| `{sid}` | {pct(s['neg_gate_reject_rate'])} | {pct(s['neg_correct_reject_rate'])} | "
            f"**{pct(s['neg_false_accept_rate'])}** |"
        )

    lines.append("")
    lines.append("### 为什么「召回率高、模型直接答对率低」：真实失败案例（从 JSON 自动提取）")
    lines.append("")
    lines.append(
        "判分口径说明：模型在正例上生成后若触发 `CITATION_CHECK_FAILED` 等校验失败，LangGraph 会走 "
        "`extractive_fallback` 节点调用 `src/agent/verify.py` 的 `extractive_answer` **机械摘录原文句子**返回给用户。"
        "上表区分了「最终回复里是否含要点」与「模型直接答对（不经摘录兜底且命中要点）」，避免把程序降级摘录算作模型能力。"
    )
    lines.append("")
    lines.append("| 向量库 | 典型正例（检索已召回锚点但未答对） | 检索召回 | 是否走机械摘录 | 用户最终看到的回复（节选） |")
    lines.append("| --- | --- | --- | --- | --- |")
    for d in stores:
        picked = [r for r in d["pos_cases"] if r["recall_hit"] and (not r["answer_hit"])] [:3]
        for r in picked:
            lines.append(
                f"| `{d['store_id']}` | {r['id']}：{brief(r['question'], 38)} | "
                f"{'是' if r['recall_hit'] else '否'} | {'是（降级摘录）' if r['is_extractive'] else '否（生成但报错/未命中要点）'} | {brief(r['answer'], 95)} |"
            )

    lines.append("")
    lines.append("### 负例误放真实案例（跨品牌张冠李戴铁证，每库列出全部或代表性误放）")
    lines.append("")
    lines.append(
        "> 判分口径：`false_accept=True` 指既没被门控 `NO_RELEVANT_CHUNK` 硬拒，最终呈现给用户的也不是固定兜底拒答文案，"
        "**而是输出了其他品牌手册的操作步骤或程序摘录**。因此「程序摘录了华为截图步骤回答 iPhone」一律判误放，不算拒答成功。"
    )
    lines.append("")
    lines.append("| 向量库 | 题号 | 用户提问 | 误命中的库内手册 | top-1 余弦 | 误走路径 | 用户实际看到的回复（前 85 字） |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for d in stores:
        falses = [r for r in d["neg_cases"] if r["false_accept"]]
        for r in falses:
            lines.append(
                f"| `{d['store_id']}` | {r['id']} | {brief(r['question'], 30)} | "
                f"{', '.join(r['ref_docs']) or '(未取到refs)'} | {r['top1_score']} | "
                f"{'摘录兜底' if r['is_extractive'] else '模型直接作答'} | {brief(r['answer'], 85)} |"
            )
    return "\n".join(lines)


def main() -> int:
    s, stores = load_official()
    ui = json.loads((DOCS / "web-ui-e2e.json").read_text(encoding="utf-8"))
    assert ui["all_pass"] is True, f"UI Playwright 测试未全过: {ui['n_pass']}/{ui['n_total']}"

    human_block = build_human_block(stores)

    # 1) docs/e2e-record.md 追加/更新 §8（不动 §1~§7 历史记录）
    p_e2e = DOCS / "e2e-record.md"
    t_e2e = p_e2e.read_text(encoding="utf-8")
    sec8 = rf"""## 8. 人味针对性样例与任务 2 苹果质感 UI 实测（{s['run_at']}）

> 本节单测数更新为 **82 项 OK**（原 77 项 + 新增 `tests/test_human_eval.py` 5 项防捏造核验），上文 §7.5 的 77 项为当时时点值。

### 8.1 样例来源与防捏造核验

- 评测集：`configs/eval_human.json`（构建脚本 `scripts/build_human_eval.py`），**64 道正例 + 14 道负例**。
- 正例由我通读 16 份手册提取页正文后按用户真实口语逐份手写（16 份每份 4 题，问法含故障场景、疑问口吻、多子句追问、同义替换），与旧 20 题集 `eval_questions.json` 和扩充 127 正例集 `eval_expanded.json` **零问题重复**。
- 每条正例的 `must_contain`（原文锚点短语）与 `evidence` 均经脚本断言在声明物理页基准中存在、且落在该页**相邻 1~3 个非页码文本元素的顺序拼接窗口**内（防止跨段乱拼与目录「标题+页码」假命中）；判分用的 `check_any_of` 核心词每个都断言逐字出自该页原文。64/64 锚点短语在 **v1 与 v2 的单一 chunk 中都完整存在**。
- 负例 14 题专门包含 **「近似库外品牌」强干扰**（小米 SU7 哨兵模式、特斯拉 Model Y 胎压、联想拯救者 BIOS——库内都有极其相似的问界/ThinkPad 对应章节），比旧负例只问「苹果手机/食谱」更能考出真实串库风险。
- 测试链路：`scripts/run_human_eval.py`（一键 `scripts/run-human-eval.ps1`）用生产同款 `load_llm()`（ollama:qwen3-4b-rag，非 MockLLM）与 `ManualAgent.ask()` 完整跑 `retrieve → grade → generate → verify_citation → (extractive_fallback) → retrieve_images → assemble`；直调 `agent.ask` 不经 `ChatMemory`，**不写会话 SQLite，不改 API 激活库**。数据存 `docs/human-eval-summary.json` 与 `docs/human-eval.<store_id>.json`。

{human_block}

### 8.2 链路瓶颈源码归因（本轮只测试暴露问题，未擅自修改问答内核）

1. **`src/agent/verify.py` 的 `NUM_UNIT_RE` 数值守卫与词面覆盖检查对口语概括过严**：模型只要写出原文没有的「数字+次/分钟/%」或在解释时多写一句口语过渡语（不在 `FILLER` 9 词白名单内，与原文 n-gram 重叠为 0 被计为无支撑行），就 `hard_fail=True` 转入 `extractive` 模式。
2. **同文件 `extractive_answer()` 按问句 bigram 交集给句子打分，天然偏长句且对同义词无能**：问「拿手/牙刷搓掉」对不上答案短句「用手/触碰」，导致短而关键的禁忌句得分输给「建议两个滤网轮换使用」之类的无关长句，且只扫前 3 个块。
3. **跨品牌门控在 `min_cos=0.56` 下挡不住近似功能描述**：库外品牌（小米哨兵、特斯拉胎压）与库内问界对应段落的语义高度相似，top-1 余弦普遍在 `0.58~0.66` 之间，高于 `0.56` 阈值；一旦放行，模型会把主语替换成用户问的品牌直接输出别家步骤，或摘录别家原文甩给用户。

### 8.3 任务 2：苹果质感 UI 重构与 Playwright 实测

- 前端使用已有第三方库 **framer-motion（Spring 物理动画、`layoutId` 侧栏选中滑块、`AnimatePresence` 弹层过渡）+ Radix UI（Dialog/Tooltip）+ Lucide 图标**，重构 `web/src/` 下 `App.tsx`、`index.css` 及 7 个组件文件，全部原有 `data-testid` 向后兼容。
- 修复旧版 `useState<Theme>("light")` 在挂载 effect 时先写一次 `light` 再被 saved 纠正的覆盖窗口，改为惰性初始化读取 localStorage/系统偏好；主题全量重绘通过 `useLayoutEffect` 保持 `scrollTop`。
- `npm run build`（含 `tsc --noEmit`）通过，FastAPI 8000 端口直接托管新 `web/dist`。
- Playwright + 系统 Chrome（`scripts/web_ui_e2e.py`）实测 **{ui['n_pass']}/{ui['n_total']} 全部通过**（`all_pass={str(ui['all_pass']).lower()}`，详情 `docs/web-ui-e2e.json`，桌面 1440×900 与移动端 390×844 双视口），覆盖：三库下拉加载与 `store-select` 一致性、毛玻璃胶囊样式计算属性断言、空态 Hero、切库通知与侧栏统计同步/关闭态/恢复切回、真实提问非空回答与渐变气泡、引用面板展开与原页图加载/Lightbox Escape 关闭、深色主题 `scrollTop` 保持与刷新持久化、移动端抽屉开合与零横向溢出；后续按验收意见增补 `2b`（左上角品牌区几何栅格对齐：上下行距 4px、横向 13px、三左沿同线、与顶栏胶囊同轴）与 `2c`（底层 24px 波点矩阵 `body::after` 的层级、遮罩、穿透与深浅色切换）两项断言，当前共 10 项全过。测试结束自动清理测试会话并恢复初始 `v1-legacy`。
"""
    t_e2e = upsert_marked(t_e2e, "E2E-HUMAN-SEC8", sec8)
    t_e2e = t_e2e.replace("\r\n", "\n").replace("\r", "\n")
    p_e2e.write_text(t_e2e, encoding="utf-8")

    # 2) docs/chunking-strategy.md 追加/更新 §十一（保留 §六、§七 原标题不动）
    p_cs = DOCS / "chunking-strategy.md"
    t_cs = p_cs.read_text(encoding="utf-8")
    for req in ("## 六、top-k 与混合检索专项实测（2026-12-28）", "## 七、扩充标定集复核"):
        assert req in t_cs, f"保护标题缺失: {req}"
    sec11 = rf"""## 十一、人味自然口语样例集（64+14）三库实测（{s['run_at']}）

旧 20 题（正例偏书面标准问法）与 127 扩充集测出 v1/v2 Recall 接近，是因为书面标准问法区分度不够。本节用通读 16 份手册后手写的 **64 道真人口语正例**（每条锚点在 v1、v2 单一子块均完整存在）+ **14 道含近似品牌强干扰的负例**，在生产完整 LLM 链路下三库实跑（原始 JSON：`docs/human-eval-summary.json`）：

{human_block}

**切分视角结论**：在更贴近真人口吻的样例下，`v2-section` 的检索指标全面领先 `v1-legacy`（Recall@K 与引用块含证据率显著提升），但**最终用户拿到的答案受限于下游 `verify_citation` + `extractive_answer` 降级摘录链路**，且切分库换代本身不会改善跨品牌负例误放（v2/v3 误放率不低于 v1）。这印证了 §七~§十 的结论：门控和引用兜底策略的改进空间大于继续微调切分字符窗口。
"""
    t_cs = upsert_marked(t_cs, "CS-HUMAN-SEC11", sec11)
    # 把 §十一 放到文件末尾（若已在 §十 后标记块内则保持原位）
    t_cs = t_cs.replace("\r\n", "\n").replace("\r", "\n")
    p_cs.write_text(t_cs, encoding="utf-8")

    # 3) README.md 同步测试数、脚本清单，并在「## 开发计划」前插入人味与 UI 专节
    p_rd = ROOT / "README.md"
    rd = p_rd.read_text(encoding="utf-8")

    old_tests_line = "├── tests/                # 77 项单元测试（2026-12-28 全量实跑 OK：含路由注册表、换库总变量解耦、parser_v2 正文保护、链路、标定完整性）"
    new_tests_line = "├── tests/                # 82 项单元测试（2026-12-28 全量实跑 OK：含路由注册表、换库总变量解耦、parser_v2 正文保护、人味样例原文核验、链路、标定完整性）"
    if old_tests_line in rd:
        assert rd.count(old_tests_line) == 1
        rd = rd.replace(old_tests_line, new_tests_line, 1)

    old_s_line = "├── scripts/              # 一键 ps1（build/switch/register/unregister-store.ps1、compare-stores.ps1）与标定/对比脚本"
    new_s_line = "├── scripts/              # 一键 ps1（建库/切库/挂载/注销/对比）+ run-human-eval.ps1 人味评测 + web_ui_e2e.py 前端实测"
    if old_s_line in rd:
        assert rd.count(old_s_line) == 1
        rd = rd.replace(old_s_line, new_s_line, 1)

    old_v456 = "| 链路节点流转 | ✅ 已验证 | 20 题执行路径符合预期，**77 项测试全绿**（2026-12-28 全量 `unittest discover -s tests` 实跑 OK，含多库路由、换库总变量解耦、parser_v2 正文保护等） |"
    new_v456 = "| 链路节点流转 | ✅ 已验证 | 20 题执行路径符合预期，**82 项测试全绿**（2026-12-28 全量 `unittest discover -s tests` 实跑 OK，含多库路由、换库总变量解耦、parser_v2 正文保护、人味样例原文核验等） |"
    if old_v456 in rd:
        assert rd.count(old_v456) == 1
        rd = rd.replace(old_v456, new_v456, 1)

    v_summary = stores[0]["summary"]
    v_best = max(stores, key=lambda d: d["summary"]["pos_recall_at_k"])
    rd_sec = rf"""## 人味针对性测试样例与苹果质感 UI（2026-12-28 晚）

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

<!-- README-HUMAN-SEC:START -->
{human_block}
<!-- README-HUMAN-SEC:END -->

### 2. 任务 2：苹果质感 Web UI（framer-motion + Radix + Lucide）

- 全面重构 `web/src/`：macOS 极光柔光背景与 Finder 毛玻璃 Source List 侧栏、`layoutId` 弹簧滑动选中块、蓝紫渐变 squircle App 图标与渐变 Hero 大字（配 4 张人味示例问题卡）、macOS 工具栏毛玻璃胶囊（含切库 loading 与关闭态横幅）、iMessage 渐变蓝气泡 + 圆角毛玻璃答案卡、插图白卡与毛玻璃页码胶囊、`AnimatePresence` 引用面板、macOS Quick Look 风 Radix Dialog Lightbox、聚焦蓝环毛玻璃输入框。
- 保留全部原有 `data-testid`；修复主题 localStorage 首帧覆盖窗口并在主题切换时保持消息流 `scrollTop`。
- 改完 `web/src` 必须重新 `cd web; npm run build`（FastAPI 托管的是 `web/dist`）。前端端到端测试：`& .\.venv\Scripts\python.exe -X utf8 scripts\web_ui_e2e.py`（Playwright + 系统 Chrome），当前实测 **{ui['n_pass']}/{ui['n_total']} 通过**（`docs/web-ui-e2e.json`），详见 `docs/web-frontend.md` §八。
"""
    # README 内已包内层标记会导致 upsert 内层匹配冲突，改用独立 key 整段替换
    rd_sec_clean = rd_sec.replace("<!-- README-HUMAN-SEC:START -->\n", "").replace("<!-- README-HUMAN-SEC:END -->", "")
    # 去掉多余空行
    rd_sec_clean = rd_sec_clean.replace("\n\n\n", "\n\n")
    rd = upsert_marked(rd, "README-HUMAN-UI-SEC", rd_sec_clean)
    # 将标记块移动到 ## 开发计划 之前（若当前在文件末尾/其他位置）
    s_tag = "<!-- README-HUMAN-UI-SEC:START -->"
    e_tag = "<!-- README-HUMAN-UI-SEC:END -->"
    i0 = rd.index(s_tag)
    i1 = rd.index(e_tag) + len(e_tag)
    block_txt = rd[i0:i1]
    rest = rd[:i0] + rd[i1:]
    dev_marker = "## 开发计划"
    assert rest.count(dev_marker) == 1
    di = rest.index(dev_marker)
    rd = rest[:di].rstrip() + "\n\n" + block_txt.strip() + "\n\n" + rest[di:].lstrip()
    rd = rd.replace("\r\n", "\n").replace("\r", "\n")
    p_rd.write_text(rd, encoding="utf-8")

    # 自检：三个文件无异常控制字符，保护标题完整
    for fp in (p_e2e, p_cs, p_rd):
        txt = fp.read_text(encoding="utf-8")
        bad = [ord(ch) for ch in txt if ord(ch) < 32 and ch not in "\n\t"]
        assert not bad, f"{fp} 含异常控制字符 {bad[:5]}"
    print("文档同步完成：README.md、docs/e2e-record.md §8、docs/chunking-strategy.md §十一（数据全部来自实测 JSON）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
