"""测试用统一配置入口（换库只改环境变量/注册表，不改测试源码）。

总变量（环境变量，进程内生效）：
  RAG_TEST_STORE   当前被测向量库（未设时回退 VECTOR_STORE，再回退注册表激活库/default）
  RAG_EVAL_STORE   评测集 source_chunk 所属源库（未设时默认 LEGACY_STORE_ID，即 v1 基线）
  RAG_SECOND_STORE 双库测试/对比的第二库（未设时由 store_router 自动选注册表里另一个已建库）
路径一律由对应 StoreSpec 推导（chunks_jsonl_dir / source_root），不再写死 data/extracted、vectorstore。
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.retrieval import store_router  # noqa: E402

LEGACY_STORE_ID = store_router.LEGACY_STORE_ID


def _resolve_test_store_id() -> str:
    explicit = os.environ.get("RAG_TEST_STORE", "").strip()
    if explicit:
        return explicit
    return store_router.resolve_active_store_id()


TEST_STORE_ID = _resolve_test_store_id()
EVAL_SOURCE_STORE_ID = store_router.resolve_eval_store_id()
SECOND_STORE_ID = store_router.resolve_secondary_store_id(TEST_STORE_ID)


def chunks_dir_for(store_id: str) -> str:
    """该库切分产物根目录（v1 为 data/extracted，新库为 <persist_dir>/extracted）。"""
    return store_router.get_store_spec(store_id).chunks_jsonl_dir


def store_is_built(store_id: str) -> bool:
    try:
        return bool(store_router.get_store_spec(store_id).is_built())
    except (KeyError, OSError, ValueError):
        return False