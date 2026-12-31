"""SQLite 持久化会话仓库；每个会话独立保存问答，避免跨对话串线。"""
from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone


class ConversationStore:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.RLock()
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, id);
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def _connection(self):
        db = self._connect()
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def list_conversations(self):
        with self._lock, self._connection() as db:
            rows = db.execute(
                "SELECT id, title, updated_at FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
            return [(r["id"], r["title"], r["updated_at"]) for r in rows]

    def create(self, title: str = "新对话"):
        cid, now = uuid.uuid4().hex, self._now()
        with self._lock, self._connection() as db:
            db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)",
                       (cid, (title.strip() or "新对话")[:40], now, now))
        return cid

    def get_messages(self, conversation_id: str):
        with self._lock, self._connection() as db:
            exists = db.execute("SELECT 1 FROM conversations WHERE id = ?",
                                (conversation_id,)).fetchone()
            if not exists:
                return []
            rows = db.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
            return [{"role": r["role"], "content": r["content"]} for r in rows]

    def add_turn(self, conversation_id: str, question: str, answer: str):
        now = self._now()
        with self._lock, self._connection() as db:
            exists = db.execute("SELECT 1 FROM conversations WHERE id = ?",
                                (conversation_id,)).fetchone()
            if not exists:
                raise KeyError("会话不存在")
            db.executemany(
                "INSERT INTO messages(conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [(conversation_id, "user", question, now),
                 (conversation_id, "assistant", answer, now)],
            )
            db.execute("UPDATE conversations SET updated_at = ?, title = CASE "
                       "WHEN title = '新对话' THEN ? ELSE title END WHERE id = ?",
                       (now, question.strip()[:40] or "新对话", conversation_id))

    def delete(self, conversation_id: str):
        with self._lock, self._connection() as db:
            db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
