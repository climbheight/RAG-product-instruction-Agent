"""检索能力工具化。

课程要求"检索封装为可调用工具"。这里用 LangChain 的 @tool 装饰（langgraph
传递依赖），让它有明确的 name / args_schema / docstring，可被 agent 或人工调用。

不引入 ToolNode：那会强制 MessagesState，牵动整个状态契约。节点内直接调用
tool.func() 并记 trace，既满足"工具化"，又保留 TypedDict 的可观测性。
"""
from __future__ import annotations

import os
import time

from ..retrieval.vectorstore import DualIndex
from ..retrieval import store_router

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTRACTED = store_router.LEGACY_SOURCE_ROOT


def _make_tool():
    """优先用 langchain_core 的 @tool；不可用时退化为带元信息的普通函数。"""
    try:
        from langchain_core.tools import tool

        @tool("search_manual_chunks")
        def search_manual_chunks(query: str,
                                 doc_filter: list[str] | None = None,
                                 k: int = 6,
                                 index: DualIndex | None = None) -> list[dict]:
            """在 16 份产品手册的文本片段中按语义相似度检索。

            返回带 product / section / page / score 的片段列表。
            index 由调用方注入（不是模型参数），避免工具持有全局单例。
            """
            if index is None:
                raise ValueError("index 未注入：检索工具必须由编排层传入 DualIndex")
            return index.search_chunks(query, k=k, doc_filter=doc_filter)

        return search_manual_chunks
    except Exception:
        def search_manual_chunks(query: str,
                                 doc_filter: list[str] | None = None,
                                 k: int = 6,
                                 index: DualIndex | None = None) -> list[dict]:
            """在 16 份产品手册中检索（无 langchain 时的降级实现）。"""
            if index is None:
                raise ValueError("index 未注入")
            return index.search_chunks(query, k=k, doc_filter=doc_filter)

        search_manual_chunks.name = "search_manual_chunks"
        return search_manual_chunks


search_manual_chunks = _make_tool()


def search_with_trace(index: DualIndex, query: str, k: int,
                      doc_filter: list[str] | None,
                      hybrid: bool = False, pool: int = 20,
                      rrf_k: int = 60, fusion: str = "score",
                      vector_weight: float = 0.5) -> tuple[list[dict], dict]:
    """调用检索工具并返回 (结果, trace_detail)。

    hybrid=True 且索引实现了 search_chunks_hybrid 时走混合检索（向量余弦 + 二元组 BM25，
    默认 score 分数融合，可用 fusion="rrf" 回退名次融合）；否则回退纯向量
    （测试假索引/旧库无该方法时不报错）。
    """
    t0 = time.perf_counter()
    mode = "vector"
    args: dict = {"k": k, "doc_filter": doc_filter}
    if hybrid and hasattr(index, "search_chunks_hybrid"):
        hits = index.search_chunks_hybrid(query, k=k, doc_filter=doc_filter,
                                          pool=pool, rrf_k=rrf_k,
                                          fusion=fusion, vector_weight=vector_weight)
        mode = "hybrid"
        args.update({"fusion": fusion, "vector_weight": vector_weight})
        if fusion == "rrf":
            args.update({"pool": pool, "rrf_k": rrf_k})
    else:
        hits = search_manual_chunks.func(query, doc_filter=doc_filter, k=k, index=index) \
            if hasattr(search_manual_chunks, "func") else \
            search_manual_chunks(query, doc_filter=doc_filter, k=k, index=index)
    return hits, {
        "tool": "search_manual_chunks",
        "mode": mode,
        "args": args,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
        "hits": len(hits),
    }


def abs_figure_path(fig: dict, source_root: str | None = None) -> dict:
    """把 figures.jsonl 的相对路径补成绝对路径（返回新 dict，不改原对象）。

    source_root 默认 None 时用 data/extracted（仅兼容不传参的旧调用）；多库路由下由
    调用方传入当前 DualIndex.source_root，严格从该库目录读取。
    不做跨库回退顶替：当前库缺图时绝不拿 v1 同名文件冒充（调用方按 abs_path 存在性过滤）。
    """
    out = dict(fig)
    p = out.get("path") or ""
    root_dir = source_root or EXTRACTED
    if p and not os.path.isabs(p):
        out["abs_path"] = os.path.join(root_dir, out.get("doc_id", ""), p)
    else:
        out["abs_path"] = p
    return out
