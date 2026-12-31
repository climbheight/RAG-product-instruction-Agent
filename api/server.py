"""HTTP 接口层（FastAPI）。

职责边界（和 Gradio 版共用同一套内核，不复制业务逻辑）：

  router(api/server.py) → 编排层(src/agent/graph.py) → 检索层(src/retrieval) → 数据层(data/)

  这里只做四件事：解析请求、取会话记忆、调 ManualAgent、把 state 剪成 UI 需要的形状。
  任何检索/生成/兜底判断都不写在这一层。

启动：
    .venv\\Scripts\\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
前端联调（热更新）：
    cd web && npm run dev      # 5173，代理到 8000
生产（单端口）：
    cd web && npm run build    # 产物由本文件托管在 http://127.0.0.1:8000/
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.conversations import ConversationStore
from api.memory import ChatMemory
from api import pages as page_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "conversations.sqlite3")
WEB_DIST = os.path.join(ROOT, "web", "dist")
MANUALS = os.path.join(ROOT, "configs", "manuals.json")

# 上下文预算：进 prompt 的 context_text 上限（摘要 + 最近两轮原文）
CONTEXT_BUDGET_CHARS = 1600

_RUNTIME: dict = {}
_SWITCH_LOCK = threading.RLock()


# ------------------------------------------------------------------ 启动装配
def _summarize(prev: str, turns: list[dict]) -> str | None:
    """用同一台本机模型做压缩。失败返回 None，由 ChatMemory 走抽取式兜底。"""
    llm = _RUNTIME.get("llm")
    if llm is None:
        return None
    body = "\n".join(
        "用户：%s\n助手：%s" % ((t.get("q") or "").strip(),
                              (t.get("answer") or "").strip()[:200])
        for t in turns
    )
    prompt = (
        "把下面的多轮问答压缩成不超过 150 字的备忘录。\n"
        "只保留：用户关心的产品与型号、已确认的限定条件、尚未解决的问题。\n"
        "绝对不要写操作步骤、按键名、参数数值——那些必须重新检索原文。\n"
        "只输出备忘录正文，不要标题、不要解释。\n\n"
        + ("【已有备忘录】\n%s\n\n" % prev if prev else "")
        + "【新增问答】\n" + body[:1200]
    )
    try:
        out = llm.generate(prompt, max_new_tokens=200)
    except Exception:
        return None
    out = (out or "").strip()
    return out or None


@asynccontextmanager
async def lifespan(app: FastAPI):
    from src.agent.graph import ManualAgent
    from src.llm.base import load_llm
    from src.retrieval import store_router

    t0 = time.perf_counter()
    # 初始向量库由多库路由决定（注册表 default 或环境变量 VECTOR_STORE），不再写死 vectorstore/
    _RUNTIME["index"] = store_router.get_index()
    _RUNTIME["llm"] = load_llm()
    _RUNTIME["agent"] = ManualAgent(_RUNTIME["index"], _RUNTIME["llm"])
    store = ConversationStore(DB_PATH)
    _RUNTIME["memory"] = ChatMemory(store, DB_PATH)
    _RUNTIME["boot_ms"] = int((time.perf_counter() - t0) * 1000)
    print("[api] 就绪（向量库路由：%s），用时 %.1f 秒" % (
        store_router.resolve_active_store_id(), _RUNTIME["boot_ms"] / 1000.0), flush=True)
    yield
    _RUNTIME.clear()


app = FastAPI(title="产品手册智能问答 API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"], allow_headers=["*"],
)


# ------------------------------------------------------------------ 数据形状
def _products() -> list[dict]:
    if not os.path.exists(MANUALS):
        return []
    with open(MANUALS, encoding="utf-8") as fh:
        manuals = json.load(fh)
    out = []
    for pdf_name, meta in manuals.items():
        doc_id = meta.get("doc_id")
        if not doc_id:
            continue
        out.append({
            "doc_id": doc_id,
            "label": "%s %s" % (meta.get("brand", ""), meta.get("product", "")),
            "brand": meta.get("brand", ""),
            "product": meta.get("product", ""),
            "category": meta.get("category", ""),
            "has_pdf": page_mod.has_pdf(doc_id),
        })
    return out


def _refs_from_state(state: dict, store_id: str = "") -> list[dict]:
    """命中块 → UI 的引用条目。页码 / 章节 / 原文 / 分数全带，前端才能溯源。"""
    from src.retrieval import store_router
    sid = store_id or store_router.resolve_active_store_id()
    refs = []
    for i, h in enumerate(state.get("chunks") or [], 1):
        refs.append({
            "n": i,
            "store_id": sid,
            "id": h.get("chunk_id", ""),
            "doc_id": h.get("doc_id", ""),
            "book": h.get("doc_title") or h.get("product", ""),
            "section": h.get("section", ""),
            "page": int(h.get("page_start") or 0),
            "page_end": int(h.get("page_end") or 0),
            "text": re.sub(r"\[\[FIG:[^\]]+\]\]", "", h.get("text", "")).strip(),
            "score": round(float(h.get("score") or 0), 3),
        })
    return refs


def _figures_from_state(state: dict, store_id: str = "") -> list[dict]:
    from urllib.parse import quote
    from src.retrieval import store_router
    sid = store_id or store_router.resolve_active_store_id()
    figs = []
    for f in state.get("figures") or []:
        rel = (f.get("path") or "").replace("\\", "/")
        doc_id = f.get("doc_id", "")
        # URL 显式携带 store 标识：① 切库后历史消息仍从原库读图不串图；② 浏览器缓存 key 按库隔离
        url = ("/api/figure/%s/%s?store=%s" % (doc_id, rel, quote(sid, safe=""))
               if doc_id and rel else "")
        figs.append({
            "id": f.get("figure_id", ""),
            "doc_id": doc_id,
            "store_id": sid,
            "page": int(f.get("page") or 0),
            "caption": f.get("vlm_caption") or f.get("nearby_text") or "",
            "doc_title": f.get("doc_title", ""),
            "score": round(float(f.get("score") or 0), 3),
            "url": url,
        })
    return figs


def _trace_lines(state: dict) -> list[str]:
    lines = []
    for t in state.get("trace") or []:
        d = t.get("detail") or {}
        extra = ""
        if "top1" in d and d["top1"] is not None:
            extra = "（top1=%.3f / 阈值 %.2f）" % (float(d["top1"]),
                                                float(d.get("threshold") or 0))
        lines.append("· %s %s%s · %dms" % (
            t.get("node", ""), t.get("summary", ""), extra,
            int(t.get("elapsed_ms") or 0)))
    return lines


# ------------------------------------------------------------------ 接口
@app.get("/api/status")
def status():
    mem: ChatMemory = _RUNTIME.get("memory")
    stats = {"chunks": 0, "figures": 0}
    idx = _RUNTIME.get("index")
    if idx is not None:
        try:
            raw = idx.stats()
            # vectorstore.stats() 用的是集合名 manual_chunks / manual_figures
            stats = {
                "chunks": raw.get("manual_chunks", raw.get("chunks", 0)),
                "figures": raw.get("manual_figures", raw.get("figures", 0)),
            }
        except Exception:
            pass
    llm = _RUNTIME.get("llm")
    return {
        "ready": bool(_RUNTIME.get("agent")),
        "model": getattr(llm, "name", "unknown"),
        "boot_ms": _RUNTIME.get("boot_ms", 0),
        "products": _products(),
        "stats": stats,
        "context_budget": CONTEXT_BUDGET_CHARS,
        "conversations": mem.list_conversations() if mem else [],
        "store": _store_payload(),
    }


def _store_payload() -> dict:
    from src.retrieval import store_router
    return store_router.status_payload()


class StoreSwitchIn(BaseModel):
    store_id: str = Field(min_length=1, max_length=64)
    persist: bool = False   # True 表示同时写回 configs/vectorstores.json 的 default


@app.get("/api/stores")
def list_stores():
    """列出全部已注册向量库（不限数量），供前端下拉切换与验收查看。"""
    return _store_payload()


@app.post("/api/stores/active")
def switch_store(body: StoreSwitchIn):
    """切换当前服务路由到的向量库（原有库保留，可随时切回）。"""
    from src.retrieval import store_router
    from src.agent.graph import ManualAgent

    llm = _RUNTIME.get("llm")
    if llm is None:
        raise HTTPException(503, "模型尚未加载完成，请稍后重试")
    try:
        spec = store_router.get_store_spec(body.store_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    if not spec.is_built():
        raise HTTPException(400, "目标向量库 %s 尚未建库（目录 %s）" % (body.store_id, spec.persist_dir))

    with _SWITCH_LOCK:
        # 先构造并预热新库索引（首次会建词面/BM25 与向量矩阵缓存），全部就绪后再原子替换运行时引用
        idx = store_router.get_index(body.store_id, warmup=True)
        new_agent = ManualAgent(idx, llm)
        try:
            if getattr(new_agent.cfg.flags, "enable_hybrid_retrieval", False):
                idx.search_chunks_hybrid("预热", k=1)
            else:
                idx.search_chunks("预热", k=1)
        except Exception:
            pass
        store_router.switch_store(body.store_id, persist=body.persist, warmup=False)
        _RUNTIME["index"] = idx
        _RUNTIME["agent"] = new_agent

    stats = idx.stats()
    print("[api] 向量库已切换至 %s（persist=%s）" % (body.store_id, body.persist), flush=True)
    return {
        "ok": True,
        "active": store_router.resolve_active_store_id(),
        "persisted": body.persist,
        "stats": {
            "chunks": stats.get("manual_chunks", 0),
            "figures": stats.get("manual_figures", 0),
        },
        "store": _store_payload(),
    }


class ChatIn(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    doc_id: str = ""
    conversation_id: str = ""


@app.post("/api/chat")
def chat(body: ChatIn):
    agent = _RUNTIME.get("agent")
    mem: ChatMemory = _RUNTIME.get("memory")
    if agent is None or mem is None:
        raise HTTPException(503, "服务正在加载模型，请稍后重试")

    q = body.q.strip()
    if not q:
        raise HTTPException(400, "问题为空")

    # 没带会话 id 说明是老前端或直接调接口，兜底开一个新会话
    cid = body.conversation_id or mem.create()

    t0 = time.perf_counter()
    context_text, mem_meta = mem.build_context(cid, _summarize,
                                               max_chars=CONTEXT_BUDGET_CHARS)

    # 指代解析：这轮带“它/这个/刚才”这类词，就把上一问当检索线索
    hint = ""
    if any(tok in q for tok in ("它", "这个", "那个", "这款", "上述", "上面", "刚才")):
        prev = [t for t in mem.turns(cid) if t.get("q")]
        if prev:
            hint = prev[-1]["q"]

    try:
        state = agent.ask(q, doc_filter=[body.doc_id] if body.doc_id else None,
                          context_text=context_text, retrieval_hint=hint)
    except Exception as exc:                       # 不把堆栈泄给前端
        mem.add_turn(cid, q, "检索过程出现异常，本次不作答。", error=True)
        return JSONResponse(status_code=500, content={
            "conversation_id": cid,
            "answer": "检索过程出现异常，本次不作答。请稍后重试或换一种说法提问。",
            "error": True,
            "error_detail": type(exc).__name__,
        })

    answer = state.get("final_reply") or state.get("answer") or "（无回答）"
    from src.retrieval import store_router as _sr
    _sid = _sr.store_id_for_index(getattr(agent, "index", None))
    refs = _refs_from_state(state, _sid)
    figs = _figures_from_state(state, _sid)
    err = state.get("error") or {}
    is_error = bool(err and err.get("code") not in (None, "OK"))

    mem.add_turn(cid, q, answer, refs=refs, figures=figs, error=is_error)

    return {
        "conversation_id": cid,
        "store_id": _sid,
        "answer": answer,
        "refs": refs,
        "figures": figs,
        "trace": _trace_lines(state),
        "path": state.get("path") or [],
        "note": state.get("note") or "",
        "error": is_error,
        "error_code": err.get("code") if isinstance(err, dict) else None,
        "memory": mem_meta,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


@app.get("/api/conversations")
def list_conversations():
    mem: ChatMemory = _RUNTIME.get("memory")
    if mem is None:
        return {"items": []}
    return {"items": [{"id": cid, "title": title, "updated_at": ts}
                      for cid, title, ts in mem.list_conversations()]}


@app.post("/api/conversations")
def create_conversation():
    mem: ChatMemory = _RUNTIME.get("memory")
    if mem is None:
        raise HTTPException(503, "服务未就绪")
    cid = mem.create()
    return {"id": cid, "title": "新对话", "turns": []}


@app.get("/api/conversations/{cid}")
def get_conversation(cid: str):
    mem: ChatMemory = _RUNTIME.get("memory")
    if mem is None:
        raise HTTPException(503, "服务未就绪")
    turns = mem.turns(cid)
    if not turns:
        raise HTTPException(404, "会话不存在或为空")
    return {"id": cid, "turns": turns}


@app.delete("/api/conversations/{cid}")
def delete_conversation(cid: str):
    mem: ChatMemory = _RUNTIME.get("memory")
    if mem is None:
        raise HTTPException(503, "服务未就绪")
    mem.delete(cid)
    return {"ok": True}


@app.get("/api/page/{doc_id}/{page}")
def get_page(doc_id: str, page: int):
    try:
        data = page_mod.render_page(doc_id, page)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/figure/{doc_id}/{rel:path}")
def get_figure(doc_id: str, rel: str, store: str | None = None):
    try:
        if store:
            from src.retrieval import store_router
            try:
                spec = store_router.get_store_spec(store)
            except KeyError as exc:
                raise HTTPException(404, "未注册的向量库: %s" % store) from exc
            src_root = spec.source_root
        else:
            src_root = getattr(_RUNTIME.get("index"), "source_root", None)
        path = page_mod.figure_path(doc_id, rel, source_root=src_root)
    except ValueError:
        raise HTTPException(400, "非法路径")
    if not os.path.exists(path):
        raise HTTPException(404, "插图不存在")
    return FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})


# ------------------------------------------------------------------ 前端托管
if os.path.isdir(WEB_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(WEB_DIST, "assets")),
              name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404, "接口不存在")
        index = os.path.join(WEB_DIST, "index.html")
        candidate = os.path.abspath(os.path.join(WEB_DIST, full_path))
        base = os.path.abspath(WEB_DIST)
        # 只允许落在 web/dist 内（防 /../../data/conversations.sqlite3 目录穿越）
        if full_path and candidate.startswith(base + os.sep) and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(index)
