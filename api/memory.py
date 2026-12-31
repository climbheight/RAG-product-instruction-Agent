"""会话记忆：同一会话内的追问接续 + 超长自动压缩。

三层结构（这是本模块存在的理由）：

  1. **原文层**：`app/conversations.py` 的 messages 表，一问一答两行，永不删除。
     UI 回放历史、导出、验收追溯都靠它。
  2. **摘要层**：`conv_summary` 表，一条会话一行，记录「已压缩到第几轮」+ 摘要文本。
     只在上下文超预算时更新，避免每轮都调模型。
  3. **拼装层**：进 prompt 的 context_text = 摘要 + 最近 K 轮原文，硬截断到预算。

两条硬规则（顺序不能反）：

  - **摘要只用于解析指代，不作为事实依据。**
    prompt 里它被放在 `【补充上下文（仅用于理解指代，不作为事实依据）】` 段，
    答案解析仍然只能来自检索到的【资料】。
  - **摘要失败不能阻断提问。** 模型异常/超时 → 退化成抽取式压缩（截断首句），
    并把 `degraded=True` 回传给 UI，让用户看到「这轮上下文是降级压缩的」，
    而不是悄悄把历史丢了。
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

# ---- 预算参数（都可被 configs/agent.json 覆盖，这里给的是实测默认值） ----
KEEP_VERBATIM_TURNS = 2        # 最近几轮保持原文
TRIGGER_CHARS = 2400           # 待压缩轮次总字符超过这个数才触发摘要
SUMMARY_MAX_CHARS = 600        # 摘要文本上限
SUMMARY_PROMPT_BUDGET = 1400   # 送进摘要模型的原文预算


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatMemory:
    """会话记忆读写。与 Gradio 版共用同一个 sqlite 文件，互不破坏。"""

    def __init__(self, store, path: str):
        self.store = store
        self.path = path
        self._lock = threading.RLock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with self._conn() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conv_summary (
                    conversation_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL DEFAULT '',
                    covered_turns INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
            """)
            # 给 messages 补一列 meta（存引用块 JSON，供 UI 回放）。
            # 老库没有这列；Gradio 版显式 select role, content，不受影响。
            cols = {r[1] for r in db.execute("PRAGMA table_info(messages)")}
            if cols and "meta" not in cols:
                db.execute("ALTER TABLE messages ADD COLUMN meta TEXT")

    @contextmanager
    def _conn(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    # ------------------------------------------------------------ 会话管理
    def list_conversations(self):
        return self.store.list_conversations()

    def create(self, title: str = "新对话") -> str:
        return self.store.create(title)

    def delete(self, conversation_id: str):
        self.store.delete(conversation_id)
        with self._lock, self._conn() as db:
            db.execute("DELETE FROM conv_summary WHERE conversation_id = ?",
                       (conversation_id,))

    def rename(self, conversation_id: str, title: str):
        with self._lock, self._conn() as db:
            db.execute("UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                       ((title.strip() or "新对话")[:40], _now(), conversation_id))

    # ------------------------------------------------------------ 历史读取
    def turns(self, conversation_id: str) -> list[dict]:
        """把 messages 还原成问答轮：[{q, answer, refs, error, ts}]。"""
        with self._lock, self._conn() as db:
            rows = db.execute(
                "SELECT role, content, meta, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY id", (conversation_id,)
            ).fetchall()
        out: list[dict] = []
        pending: dict | None = None
        for r in rows:
            meta = {}
            if r["meta"]:
                try:
                    meta = json.loads(r["meta"])
                except (TypeError, ValueError):
                    meta = {}
            if r["role"] == "user":
                if pending:
                    out.append(pending)
                pending = {"q": r["content"], "answer": "", "refs": [],
                           "trace": [], "error": False, "ts": r["created_at"]}
            else:
                if pending is None:
                    continue
                pending["answer"] = r["content"]
                pending["refs"] = meta.get("refs") or []
                pending["trace"] = meta.get("trace") or []
                pending["error"] = bool(meta.get("error"))
                pending["figures"] = meta.get("figures") or []
                out.append(pending)
                pending = None
        if pending:
            out.append(pending)
        return out

    # ------------------------------------------------------------ 写入
    def add_turn(self, conversation_id: str, question: str, answer: str,
                 refs: list | None = None, trace: list | None = None,
                 figures: list | None = None, error: bool = False):
        self.store.add_turn(conversation_id, question, answer)
        payload = json.dumps({"refs": refs or [], "trace": trace or [],
                              "figures": figures or [], "error": bool(error)},
                             ensure_ascii=False)
        with self._lock, self._conn() as db:
            # 只给刚写入的那条 assistant 补 meta
            row = db.execute(
                "SELECT id FROM messages WHERE conversation_id = ? AND role = 'assistant' "
                "ORDER BY id DESC LIMIT 1", (conversation_id,)).fetchone()
            if row:
                db.execute("UPDATE messages SET meta = ? WHERE id = ?",
                           (payload, row["id"]))

    # ------------------------------------------------------------ 上下文拼装
    def _summary(self, conversation_id: str) -> tuple[str, int]:
        with self._lock, self._conn() as db:
            row = db.execute(
                "SELECT summary, covered_turns FROM conv_summary WHERE conversation_id = ?",
                (conversation_id,)).fetchone()
        return ((row["summary"], int(row["covered_turns"])) if row else ("", 0))

    def _save_summary(self, conversation_id: str, summary: str, covered: int):
        with self._lock, self._conn() as db:
            db.execute(
                "INSERT INTO conv_summary(conversation_id, summary, covered_turns, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(conversation_id) DO UPDATE SET "
                "summary = excluded.summary, covered_turns = excluded.covered_turns, "
                "updated_at = excluded.updated_at",
                (conversation_id, summary, covered, _now()))

    @staticmethod
    def _extractive(turns: list[dict], prev: str) -> str:
        """摘要兜底：抽取式，只留问题主干与答案首句，不做任何改写。"""
        lines = [prev] if prev else []
        for t in turns:
            q = (t.get("q") or "").replace("\n", " ").strip()[:60]
            a = (t.get("answer") or "").replace("\n", " ").strip()[:60]
            lines.append("问：%s／答：%s" % (q, a or "（无）"))
        text = "\n".join(x for x in lines if x)
        return text[:SUMMARY_MAX_CHARS]

    def build_context(self, conversation_id: str, summarize_fn=None,
                      max_chars: int = 1600) -> tuple[str, dict]:
        """返回 (context_text, meta)。

        summarize_fn(prev_summary, old_turns) -> str | None
            由调用方注入（需要模型），返回 None 表示失败 → 走抽取式兜底。
        """
        all_turns = self.turns(conversation_id)
        summary, covered = self._summary(conversation_id)
        meta = {"summary_used": bool(summary), "covered_turns": covered,
                "compressed_now": 0, "degraded": False, "turns_total": len(all_turns)}

        pending = all_turns[covered:]
        # 超过「保留原文」的轮次才可能被压缩
        candidates = pending[:-KEEP_VERBATIM_TURNS] if len(pending) > KEEP_VERBATIM_TURNS else []
        pending_chars = sum(len(t.get("q") or "") + len(t.get("answer") or "")
                            for t in candidates)

        if candidates and pending_chars > TRIGGER_CHARS:
            budget = candidates
            if pending_chars > SUMMARY_PROMPT_BUDGET:
                # 只压最早的若干轮，剩下的下次再压，避免一次喂爆模型窗口
                acc, keep = 0, []
                for t in candidates:
                    size = len(t.get("q") or "") + len(t.get("answer") or "")
                    if acc + size > SUMMARY_PROMPT_BUDGET:
                        break
                    keep.append(t)
                    acc += size
                budget = keep or candidates[:1]

            new_summary = None
            if summarize_fn is not None:
                try:
                    new_summary = summarize_fn(summary, budget)
                except Exception:
                    new_summary = None
            if not new_summary or not str(new_summary).strip():
                new_summary = self._extractive(budget, summary)
                meta["degraded"] = True

            summary = str(new_summary).strip()[:SUMMARY_MAX_CHARS]
            covered += len(budget)
            self._save_summary(conversation_id, summary, covered)
            meta.update({"summary_used": True, "covered_turns": covered,
                         "compressed_now": len(budget)})

        # 最近若干轮原文照旧带上
        recent = all_turns[covered:][-KEEP_VERBATIM_TURNS:]
        blocks: list[str] = []
        if summary:
            blocks.append("【较早轮次摘要】\n" + summary)
        if recent:
            lines = []
            for t in recent:
                lines.append("用户：%s" % (t.get("q") or "").strip())
                ans = (t.get("answer") or "").strip()
                lines.append("助手：%s" % (ans[:400] + ("…" if len(ans) > 400 else "")))
            blocks.append("【最近对话】\n" + "\n".join(lines))
        text = "\n\n".join(blocks)
        if len(text) > max_chars:
            text = text[:max_chars]
            meta["truncated"] = True
        meta["chars"] = len(text)
        return text, meta
