"""Gradio 界面。


设计对应课程验收点：
- 回答下方展示**手册原图**（不是模型生图）
- 显示"程序做了什么"：命中的片段、相似度、走过的节点，便于解释
  哪些步骤由程序控制、哪些由模型生成
- 空输入 / 无结果 / 模型异常都有明确提示，不静默失败

【注意】本文件**不能**加 `from __future__ import annotations`。
加了之后 `evt: gr.SelectData` 的注解会变成字符串，Gradio 6 靠注解识别
"自动注入的事件对象"，识别不出来就把 evt 当成普通输入，报
`Expected 2 arguments for function on_gallery_select, received 1`，
图片点击放大直接失效。Python 3.13 原生支持 `X | None`，不需要这个 import。
"""
import json
import os
import sys
import time

import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.agent.graph import ManualAgent  # noqa: E402
from src.llm.base import load_llm  # noqa: E402
from src.retrieval.vectorstore import DualIndex  # noqa: E402
from src.retrieval import store_router  # noqa: E402
from app.conversations import ConversationStore  # noqa: E402

def _load_json(path: str):
    """读 JSON 并确保文件句柄关闭。"""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


CFG = os.path.join(ROOT, "configs", "manuals.json")

_AGENTS: dict[str, ManualAgent] = {}
_CONVERSATIONS = ConversationStore(os.path.join(ROOT, "data", "conversations.sqlite3"))


def get_agent(store_id: str | None = None) -> ManualAgent:
    """按向量库 ID 获取（并按库缓存）ManualAgent；切库时新建绑定新 index 的实例。"""
    sid = store_id or store_router.resolve_active_store_id()
    if sid not in _AGENTS:
        index = store_router.get_index(sid)
        _AGENTS[sid] = ManualAgent(index, load_llm())
    return _AGENTS[sid]


def load_store_choices() -> tuple[list[tuple[str, str]], str]:
    st = store_router.status_payload()
    active = st["active"]
    opts = []
    for item in st["items"]:
        if not item["built"]:
            continue
        suffix = "（默认）" if item["is_default"] else ""
        opts.append((f'{item["id"]}{suffix}', item["id"]))
    return opts, active


def on_store_change(store_id: str) -> str:
    """Gradio 下拉切换向量库（进程内切换，不自动改注册表默认）。"""
    try:
        # store_router.switch_store 返回 status_payload() 字典而非 StoreSpec；
        # 显示元信息统一从 get_store_spec(store_id) 读取，避免 '.store_id' 属性错误。
        store_router.switch_store(store_id, persist=False, warmup=True)
        spec = store_router.get_store_spec(store_id)
        st = get_agent(spec.store_id).index.stats()
        return (
            f"**当前向量库**：`{spec.store_id}`（{spec.label}）｜"
            f"{st.get('manual_chunks', 0)} 片段 / {st.get('manual_figures', 0)} 插图｜"
            f"{spec.strategy_desc}"
        )
    except Exception as e:
        return f"**向量库切换失败**：`{e}`"


def load_products() -> tuple[list[tuple[str, str]], dict[str, str]]:
    """返回下拉选项 [(显示名, doc_id)] 和 显示名→doc_id 映射。"""
    if not os.path.exists(CFG):
        return [("全部产品", "")], {}
    with open(CFG, encoding="utf-8") as fh:
        manuals = json.load(fh)
    opts = [("全部产品（跨手册检索）", "")]
    mapping: dict[str, str] = {}
    for meta in manuals.values():
        label = "%s %s" % (meta.get("brand", ""), meta.get("product", ""))
        opts.append((label, meta["doc_id"]))
        mapping[label] = meta["doc_id"]
    return opts, mapping


def _fmt_detail(state: dict) -> str:
    """三段式：执行路径 / 程序控制步骤 / 模型生成步骤。

    验收会问"哪些由程序控制、哪些由模型生成"——trace 里每个事件带 kind，
    这里据此分段，不靠口头解释。
    """
    lines: list[str] = []

    # ---- 第一段：执行路径 ----
    path = state.get("path") or []
    marked = ["%s*" % n if n.startswith("generate") else n for n in path]
    lines.append("### 1. 执行路径")
    lines.append("`START → %s → END`" % " → ".join(marked))
    lines.append("*号 = 模型节点；其余全部为程序节点。")
    note = state.get("note")
    if note:
        lines.append("\n> %s" % note)
    err = state.get("error")
    if err and isinstance(err, dict) and err.get("code") not in (None, "OK"):
        # 只显示错误码，不泄露内部 message（防堆栈外泄）
        lines.append("\n> 状态码：`%s`（阶段：%s）" % (
            err.get("code", ""), err.get("stage", "")))

    # ---- 第二段：程序控制步骤 ----
    lines.append("\n### 2. 程序控制步骤")
    traces = state.get("trace") or []
    p_events = [t for t in traces if t.get("kind") == "program"]
    if p_events:
        for t in p_events:
            d = t.get("detail") or {}
            extra = ""
            if "top1" in d:
                extra = "（top1=%.3f，阈值 %.3f）" % (
                    d["top1"], d.get("threshold", 0))
            if "scores" in d and d["scores"]:
                extra += " 图片余弦分：%s" % ", ".join(
                    "%.3f" % s for s in d["scores"] if isinstance(s, (int, float)))
            lines.append("- `%s` %s%s · %dms" % (
                t.get("node", ""), t.get("summary", ""), extra,
                t.get("elapsed_ms", 0)))
    else:
        lines.append("- （无 trace，旧版状态兼容）")

    hits = state.get("chunks") or []
    if hits:
        lines.append("\n**命中片段**（TOP-K）：")
        for i, h in enumerate(hits, 1):
            lines.append(
                "%d. `%.3f` %s · %s · 第%d页" % (
                    i, h.get("score", 0), h.get("product") or h.get("doc_title", ""),
                    h.get("section", ""), h.get("page_start", 0)))
            snippet = (h.get("text") or "").replace("\n", " ")[:90]
            lines.append("   > %s…" % snippet)

    figs = state.get("figures") or []
    if figs:
        lines.append("\n**配图**（程序按余弦相似度选取的手册原图，非模型生成）：")
        for f in figs:
            desc = f.get("vlm_caption") or f.get("nearby_text") or ""
            lines.append("- `%.3f` %s 第%d页 · %s" % (
                f.get("score", 0), f.get("doc_title", ""), f.get("page", 0),
                desc[:60]))

    sc = state.get("self_check")
    if sc and isinstance(sc, dict):
        lines.append("\n**防幻觉核查（启发式词面检查，非语义判定）**：%s" %
                     sc.get("reason", ""))
        if sc.get("foreign_numbers"):
            lines.append("- 检出手册外数值：%s" % ", ".join(sc["foreign_numbers"]))

    # ---- 第三段：模型生成步骤 ----
    lines.append("\n### 3. 模型生成步骤")
    m_events = [t for t in traces if t.get("kind") == "model"]
    if m_events:
        for t in m_events:
            d = t.get("detail") or {}
            lines.append("- `%s` %s · prompt %d 字符 / 输出 %d 字符 · %dms" % (
                t.get("node", ""), t.get("summary", ""),
                d.get("prompt_chars", 0), d.get("raw_chars", 0),
                t.get("elapsed_ms", 0)))
        lines.append("\n> **本系统只有【生成答案】由模型完成，其余全部为程序控制。**")
    else:
        lines.append("- 本次未调用模型（走兜底或摘录）。")
    return "\n".join(lines)


def _conversation_choices():
    return [(title, cid) for cid, title, _ in _CONVERSATIONS.list_conversations()]


def create_conversation():
    cid = _CONVERSATIONS.create()
    return gr.update(choices=_conversation_choices(), value=cid), cid, [], "", [], None, ""


def load_conversation(cid: str | None):
    return _CONVERSATIONS.get_messages(cid) if cid else []


def delete_conversation(cid: str | None):
    if cid:
        _CONVERSATIONS.delete(cid)
    remaining = _conversation_choices()
    if not remaining:
        new_id = _CONVERSATIONS.create()
        remaining = _conversation_choices()
    else:
        new_id = remaining[0][1]
    return gr.update(choices=remaining, value=new_id), new_id, _CONVERSATIONS.get_messages(new_id), "", [], None, ""


def answer_fn(question: str, context_text: str, product_label: str, mapping: dict,
              conversation_id: str, store_id: str = ""):
    q = (question or "").strip()
    history = _CONVERSATIONS.get_messages(conversation_id)
    empty = (history, [], None, "**未执行**：问题为空。", "")
    if not q:
        return empty
    try:
        agent = get_agent(store_id or None)
    except Exception as e:
        return (history, [], None, "**初始化异常**：`%s`" % e, "")

    doc_id = mapping.get(product_label, "")
    # 只取当前会话最近两轮作为指代线索；持久化历史仍完整保留，不把整段聊天无限塞入小模型。
    recent = history[-4:]
    history_context = "\n".join(
        ("用户：" if item["role"] == "user" else "助手：") + item["content"]
        for item in recent)
    retrieval_hint = ""
    if any(token in q for token in ("它", "这个", "那个", "这款", "上述", "上面那个")):
        retrieval_hint = next((item["content"] for item in reversed(history)
                               if item["role"] == "user"), "")
    supplied_context = (context_text or "").strip()
    context_parts = []
    if history_context:
        context_parts.append("最近对话（仅用于解析追问中的指代）：\n" + history_context)
    if supplied_context:
        context_parts.append("用户补充（仅用于理解本轮问题）：\n" + supplied_context)
    context_text = "\n\n".join(context_parts)[:1200]
    try:
        state = agent.ask(q, doc_filter=[doc_id] if doc_id else None,
                          context_text=context_text or "",
                          retrieval_hint=retrieval_hint)
    except Exception as e:
        return (history, [], None, "**执行异常**：`%s`" % e, "")

    # 统一出口：final_reply 是编排层组装好的最终答案
    answer = state.get("final_reply") or state.get("answer") or "（无回答）"
    gallery = []
    first_path = None
    for f in state.get("figures") or []:
        p = f.get("abs_path") or ""
        if p and os.path.exists(p):
            desc = f.get("vlm_caption") or f.get("nearby_text") or f.get("figure_id", "")
            caption = "%s 第%d页｜%s" % (
                f.get("doc_title", ""), f.get("page", 0), desc[:40])
            gallery.append((p, caption))
            if first_path is None:
                first_path = p
    _CONVERSATIONS.add_turn(conversation_id, q, answer)
    detail_md = "> 向量库：`%s`\n\n%s" % ((store_id or store_router.resolve_active_store_id()), _fmt_detail(state))
    return (_CONVERSATIONS.get_messages(conversation_id), gallery, first_path,
            detail_md, gr.update(choices=_conversation_choices(), value=conversation_id))


def on_gallery_select(evt: gr.SelectData, gallery):
    """点画廊某张图 → 大图面板显示该图。"""
    try:
        idx = evt.index if isinstance(evt.index, int) else 0
        return gallery[idx][0] if gallery and idx < len(gallery) else None
    except Exception:
        return None


def _corpus_line(store_id: str | None = None) -> str:
    """语料规模从当前所选向量库实际索引读取，不写死数字。"""
    try:
        sid = store_id or store_router.resolve_active_store_id()
        stats = get_agent(sid).index.stats()
        chunks, figs = stats.get("manual_chunks", 0), stats.get("manual_figures", 0)
        return "当前向量库 `%s`：%d 个文本片段 / %d 张插图" % (sid, chunks, figs)
    except Exception:
        return "向量库加载中"


def build_ui():
    opts, mapping = load_products()
    # 每个浏览器页面获得独立的新会话；历史会话仍可从侧栏恢复。
    _CONVERSATIONS.create()
    existing = _conversation_choices()
    initial_id = existing[0][1]
    initial_history = _CONVERSATIONS.get_messages(initial_id)

    with gr.Blocks(title="产品手册智能问答") as demo:
        gr.Markdown(
            "# 产品手册智能问答\n"
            "回答严格依据手册原文，并在下方附上对应插图。")

        s_opts, s_active = load_store_choices()
        store_info_md = gr.Markdown(_corpus_line(s_active) + "。可在下方切换向量库对比效果。")
        with gr.Row():
            store_dd = gr.Dropdown(
                choices=s_opts, value=s_active,
                label="向量库切换（即时生效于后续提问；如需设为重启后默认库请用 scripts/switch-store.ps1 -Persist）",
                interactive=True, scale=2)
        store_dd.change(on_store_change, [store_dd], [store_info_md])

        session_id = gr.State(initial_id)
        with gr.Row():
            with gr.Column(scale=1, min_width=220):
                gr.Markdown("### 对话")
                new_chat = gr.Button("＋ 新建对话", variant="primary")
                conversations = gr.Radio(label="历史会话", choices=existing, value=initial_id,
                                          interactive=True, container=False)
                delete_chat = gr.Button("删除当前对话", variant="stop")
            with gr.Column(scale=4):
                # Gradio 6 起 Chatbot 仅支持 messages 格式，type 参数已移除（默认即 messages）
                chat = gr.Chatbot(value=initial_history, label="会话内容", height=380)
                with gr.Row():
                    question = gr.Textbox(
                        label="你的问题", lines=2,
                        placeholder="例如：石头扫地机启动前需要清理地面上的什么？", scale=4)
                    product = gr.Dropdown(
                        choices=[o[0] for o in opts], value=opts[0][0],
                        label="限定产品（可选）", scale=1)

        context_text = gr.Textbox(
            label="补充上下文（可选）", lines=2,
            placeholder="例如：我说的‘它’是型号 X；这里仅帮助理解指代，答案仍以手册检索内容为准。")

        with gr.Row():
            btn = gr.Button("提问", variant="primary")
            clear = gr.Button("清空")

        gr.Markdown("### 手册原图（点击任一图在右侧放大）")
        with gr.Row():
            gallery = gr.Gallery(label="相关插图", columns=2, height="auto",
                                 object_fit="contain")
            zoom = gr.Image(label="大图查看", interactive=False, height=420)

        with gr.Accordion("检索详情（程序做了什么 / 模型生成了什么）", open=False):
            detail = gr.Markdown()

        outputs = [chat, gallery, zoom, detail, conversations]
        btn.click(answer_fn, [question, context_text, product, gr.State(mapping), session_id, store_dd], outputs)
        question.submit(answer_fn, [question, context_text, product, gr.State(mapping), session_id, store_dd], outputs)
        clear.click(lambda q, c: ("", ""), [question, context_text], [question, context_text])
        gallery.select(on_gallery_select, [gallery], [zoom])
        new_chat.click(create_conversation,
                       outputs=[conversations, session_id, chat, question, gallery, zoom, detail])
        conversations.change(load_conversation, [conversations], [chat]).then(
            lambda cid: cid, [conversations], [session_id])
        delete_chat.click(delete_conversation, [session_id],
                          [conversations, session_id, chat, question, gallery, zoom, detail])

        gr.Markdown(
            "> **说明**：检索、阈值判断、候选池限定、图片精排、兜底话术均由程序控制；\n"
            "> 只有最终自然语言答案由本地模型生成。相关度不足时不配图，避免硬凑。")
    return demo


def warmup() -> None:
    """启动时把模型和检索都加载好。

    【为什么单独做】实测 Qwen3-0.6B 首次加载约 25 秒，加上 BGE 与 HNSW 段加载，
    第一题要等 40 秒以上（见 docs/e2e-record.md Q01）。放到启动阶段做，
    用户点进来时就已经就绪；同时把加载耗时打印出来，现场演示时能解释。
    """
    t0 = time.perf_counter()
    print("[启动] 加载向量库与本地模型（约 20~30 秒）……", flush=True)
    agent = get_agent()
    # 真跑一次最小检索：确认嵌入模型、HNSW 段都已就绪，而不是只构造了对象
    try:
        if getattr(agent.cfg.flags, "enable_hybrid_retrieval", False):
            agent.index.search_chunks_hybrid("预热", k=1)
        else:
            agent.index.search_chunks("预热", k=1)
    except Exception as e:      # 预热失败不阻断启动，问题留给首次提问暴露
        print("[启动] 预热检索失败：%s" % e, flush=True)
    print("[启动] 就绪，用时 %.1f 秒" % (time.perf_counter() - t0), flush=True)


def main():
    import gradio as gr

    warmup()
    demo = build_ui()
    # Gradio 6 起 theme 从 Blocks 构造器挪到了 launch()
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True,
                theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
