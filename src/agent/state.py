"""LangGraph 状态定义。

设计要点：
1. error 从字符串改为结构化 ErrorInfo——消灭 `err == "空问题"` 这类隐式约定。
2. path / route / trace 用 operator.add reducer，节点只返回增量，不再手写累加。
3. trace 是可观测性主数据，界面据此区分"程序控制"与"模型生成"（验收会问）。
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

ErrorCode = Literal[
    "OK",
    "EMPTY_QUESTION",
    "RETRIEVE_ERROR",
    "NO_RELEVANT_CHUNK",
    "GENERATE_ERROR",
    "CITATION_CHECK_FAILED",
    "IMAGE_RETRIEVE_ERROR",
]
Quality = Literal["", "high", "medium", "low"]
EventKind = Literal["program", "model"]


class ErrorInfo(TypedDict):
    code: ErrorCode
    stage: str
    message: str       # 内部诊断用，绝不直接展示给用户


class TraceEvent(TypedDict):
    node: str
    kind: EventKind
    summary: str       # 一句话，可直接渲染到界面
    detail: dict[str, Any]
    elapsed_ms: int


class SelfCheckResult(TypedDict):
    passed: bool
    mode: Literal["pass", "strip", "extractive"]
    coverage: float
    unsupported_lines: list[str]
    foreign_numbers: list[str]
    reason: str


class AgentState(TypedDict, total=False):
    # ---- 输入 ----
    question: str
    question_normalized: str
    context_text: str
    retrieval_hint: str
    unanswered_tasks: list[str]
    doc_filter: list[str] | None

    # ---- 检索 ----
    chunks: list[dict]           # 过阈值的高分 chunk
    raw_chunks: list[dict]       # 原始 Top-K，诊断用
    top1_score: float
    quality: Quality
    context_blocks: list[str]

    # ---- 生成 ----
    answer: str                  # 最终答案（可能来自摘录兜底）
    answer_raw: str              # 模型原始输出，诊断用
    prompt_style: str
    strict: bool
    self_check: SelfCheckResult | None

    # ---- 图片 ----
    figure_ids: list[str]
    figures: list[dict]

    # ---- 控制 ----
    error: ErrorInfo | None
    note: str
    final_reply: str

    # ---- 可观测（reducer：节点只返回增量）----
    path: Annotated[list[str], operator.add]
    route: Annotated[list[str], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]


def ok_error() -> ErrorInfo:
    return {"code": "OK", "stage": "", "message": ""}


def make_error(code: ErrorCode, stage: str, message: str) -> ErrorInfo:
    return {"code": code, "stage": stage, "message": str(message)[:300]}
