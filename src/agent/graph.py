"""LangGraph 问答链路（深度增强版）。

图结构：

    START → validate_input → retrieve → grade ─条件边─
       ├─ error/low ─→ fallback → assemble → END
       ├─ high ─────→ generate ─┐
       └─ medium ───→ generate_strict ─┤
                                       ↓
                            verify_citation ─条件边─
       ├─ pass ─────→ retrieve_images → assemble → END
       ├─ extractive→ extractive_fallback → assemble → END
       └─ error ────→ fallback → assemble → END

【验收点对应】
1. 哪些步骤程序控制、哪些模型生成：trace 里每个事件标 kind=program/model，
   界面据此分段展示。本系统只有 generate/generate_strict 是模型节点。
2. 无结果/工具失败明确兜底：ErrorInfo 结构化错误码 + REPLIES 查表。
3. 不许编造：verify_citation 数值守卫 + 校验失败时摘录原文（不经模型改写）。

【诚实边界】verify_citation 是启发式词面核查，不是语义蕴含判定。
"""
from __future__ import annotations

import time
import unicodedata
import re

from ..llm.base import LLMBase, build_prompt, clean_answer
from ..retrieval.vectorstore import DualIndex
from .config import AgentConfig, load_config
from .state import AgentState, TraceEvent, make_error, ok_error
from .tools import abs_figure_path, search_with_trace
from .verify import extractive_answer, verify_citation

# 查询改写规则（默认关闭，FLAGS.enable_query_rewrite 控制）
SYNONYMS = {
    "连不上": "连接", "没反应": "无法开机", "开不了机": "无法开机",
    "怎么弄": "如何操作", "咋用": "如何使用", "不工作": "无法工作",
}
ACTION_TERMS = ("搬运", "加水", "加清水", "加清洁液", "清洗", "清洁", "更换", "安装",
                "拆卸", "维护", "保养", "充电", "开机", "关机", "连接", "设置", "排水")


def split_subtasks(question: str, max_tasks: int = 4) -> list[str]:
    """用确定性动作词规则拆分复合问题；不调用模型做规划。"""
    clauses = [p.strip(" \t，,、；;。以及并且然后") for p in
               re.split(r"[，,、；;]|以及|并且|然后|同时", question) if p.strip()]
    if len(clauses) < 2 or len(clauses) > max_tasks:
        return []
    first = clauses[0]
    first_action = min((first.find(x) for x in ACTION_TERMS if x in first), default=-1)
    if first_action < 0:
        return []
    prefix = first[:first_action].strip()
    tasks = [first]
    for clause in clauses[1:]:
        if not any(term in clause for term in ACTION_TERMS):
            return []
        tasks.append((prefix + clause) if prefix and not clause.startswith(prefix) else clause)
    return tasks if len(tasks) >= 2 else []


def _event(node: str, kind: str, summary: str,
           detail: dict | None = None, t0: float = 0.0) -> TraceEvent:
    return {
        "node": node,
        "kind": kind,                       # type: ignore[typeddict-item]
        "summary": summary,
        "detail": detail or {},
        "elapsed_ms": int((time.perf_counter() - t0) * 1000) if t0 else 0,
    }


class ManualAgent:
    def __init__(self, index: DualIndex, llm: LLMBase,
                 config: AgentConfig | None = None):
        self.index = index
        self.llm = llm
        self.cfg = config or load_config()
        self._figure_caption_cache: dict[str, dict] = {}
        self.graph = self._build()

    # ---------------- 程序节点 ----------------

    def _context_for_hit(self, hit: dict, number: int) -> str:
        """在 chunk 内图占位符所在位置补回已绑定图片的图注/邻近说明。

        small-to-big：开关开启且父块不超预算时，用章节父块替换子块正文——
        子块负责召回精度，父块负责给模型完整小节依据（单事实不再被稀释）。
        父块缺失（旧库）或超预算时自动退回子块，链路不阻断。
        """
        text = hit.get("text", "")
        ids = list(hit.get("figure_ids") or [])
        pids = hit.get("parent_ids") or ([hit["parent_id"]] if hit.get("parent_id") else [])
        if self.cfg.flags.enable_parent_expansion and pids \
                and hasattr(self.index, "get_parents"):
            try:
                pars = self.index.get_parents(pids)
            except Exception:
                pars = {}
            # 按触碰顺序取父块并集：跨边界子块扩展无损
            ordered = [pars[p] for p in pids if p in pars]
            joined = "\n".join(p.get("text", "") for p in ordered)
            budget = self.cfg.thresholds.parent_expand_chars
            chosen: list[dict] = []
            if ordered and 0 < len(joined) <= budget:
                chosen = ordered
            elif ordered:
                # 并集超预算：多数父块（事实所在）优先，按触碰顺序贪心累加到预算内。
                # 不能取"最大父块"——最大块可能是相邻无关小节，事实反而丢给模型编。
                maj = hit.get("parent_id")
                seq = ([pars[maj]] if maj in pars else []) + \
                      [p for p in ordered if p.get("parent_id") != maj]
                acc = 0
                for p in seq:
                    n = len(p.get("text", ""))
                    if acc + n > budget:
                        continue
                    chosen.append(p)
                    acc += n
            if chosen:
                text = "\n".join(p.get("text", "") for p in chosen)
                ids = list(dict.fromkeys(f for p in chosen for f in (p.get("figure_ids") or []))) or ids
        if not ids or not hasattr(self.index, "get_figures"):
            return "[%d] （%s / %s / 第%d页）\n%s" % (
                number, hit.get("product") or hit.get("doc_title", ""),
                hit.get("section", ""), hit.get("page_start", 0), text)
        try:
            missing = [fid for fid in ids if fid not in self._figure_caption_cache]
            if missing:
                loaded = self.index.get_figures(missing)
                self._figure_caption_cache.update({
                    fid: {k: value.get(k, "") for k in
                          ("vlm_caption", "nearby_text", "search_text")}
                    for fid, value in loaded.items()
                })
            figures = self._figure_caption_cache
        except Exception:
            figures = {}
        for fid in ids:
            figure = figures.get(fid) or {}
            caption = figure.get("vlm_caption") or figure.get("nearby_text") or figure.get("search_text") or ""
            marker = "[[FIG:%s]]" % fid
            replacement = ("【图示上下文：%s】" % caption[:240]) if caption else ""
            text = text.replace(marker, replacement)
        return "[%d] （%s / %s / 第%d页）\n%s" % (
            number, hit.get("product") or hit.get("doc_title", ""),
            hit.get("section", ""), hit.get("page_start", 0), text)

    def _run_subtasks(self, state: AgentState) -> dict:
        """串行执行有限子任务；只有最后合并答案进入用户可见输出。"""
        t0 = time.perf_counter()
        tasks = split_subtasks(state.get("question_normalized") or state["question"])
        if len(tasks) < 2:
            return {"path": ["subtasks_skipped"], "trace": [
                _event("subtasks", "program", "未识别到可安全拆分的复合问题，走单轮链路", {}, t0)]}

        all_hits: list[dict] = []
        all_raw: list[dict] = []
        blocks: list[str] = []
        sections: list[str] = []
        unanswered: list[str] = []
        retrieved_task_count = 0
        sub_trace: list[TraceEvent] = []
        context_text = (state.get("context_text") or "")[:self.cfg.thresholds.max_context_chars]
        style = self.llm.prompt_style
        for i, task in enumerate(tasks, 1):
            sub_t0 = time.perf_counter()
            try:
                hits, detail = search_with_trace(
                    self.index, task + (" " + state["retrieval_hint"][:160]
                                        if state.get("retrieval_hint") else ""),
                    k=self.cfg.thresholds.top_k_chunks,
                    doc_filter=state.get("doc_filter"),
                    hybrid=self.cfg.flags.enable_hybrid_retrieval,
                    pool=self.cfg.thresholds.hybrid_pool,
                    rrf_k=self.cfg.thresholds.rrf_k,
                    fusion=self.cfg.thresholds.hybrid_fusion,
                    vector_weight=self.cfg.thresholds.hybrid_vector_weight)
            except Exception as exc:
                return {"error": make_error("RETRIEVE_ERROR", "subtasks", exc),
                        "path": ["subtasks"], "trace": sub_trace + [
                            _event("subtasks", "program", "子任务检索失败", {"task": task}, sub_t0)]}
            good = [h for h in hits if h.get("score", 0.0) >= self.cfg.thresholds.min_chunk_score
                    or h.get("lexical_coverage", 0.0) >= self.cfg.thresholds.min_lexical_coverage]
            all_raw.extend(hits)
            if not good:
                unanswered.append(task)
                sub_trace.append(_event("subtask_retrieve", "program", "子任务 %d 无足够相关片段" % i,
                                        {"task": task, "hits": detail.get("hits", 0)}, sub_t0))
                continue
            all_hits.extend(good)
            retrieved_task_count += 1
            local_blocks = [self._context_for_hit(h, n) for n, h in enumerate(good, 1)]
            all_blocks = ["[子任务 %d：%s]\n%s" % (i, task, b) for b in local_blocks]
            blocks.extend(all_blocks)
            prompt = build_prompt(task, all_blocks, style=style, strict=True,
                                  context_text=context_text)
            model_t0 = time.perf_counter()
            try:
                raw = self.llm.generate(prompt)
                answer = clean_answer(raw, enabled=bool(
                    self.cfg.flags.clean_answer_by_model.get(style, False)))
            except Exception as exc:
                return {"error": make_error("GENERATE_ERROR", "subtasks", exc),
                        "path": ["subtasks"], "trace": sub_trace + [
                            _event("subtask_generate", "model", "子任务生成失败", {"task": task}, model_t0)]}
            sections.append("### %d. %s\n%s" % (i, task, answer.strip()))
            sub_trace.append(_event("subtask_retrieve", "program", "子任务 %d 检索完成" % i,
                                    {"task": task, "hits": len(good)}, sub_t0))
            sub_trace.append(_event("subtask_generate", "model", "子任务 %d 严格生成完成" % i,
                                    {"task": task, "prompt_chars": len(prompt),
                                     "raw_chars": len(raw)}, model_t0))

        if not all_hits:
            return {"raw_chunks": all_raw, "chunks": [], "error": make_error(
                "NO_RELEVANT_CHUNK", "subtasks", "所有子任务均未命中相关片段"),
                "path": ["subtasks"], "trace": sub_trace}
        return {
            "raw_chunks": all_raw, "chunks": all_hits, "context_blocks": blocks,
            "answer": "\n\n".join(sections), "error": ok_error(),
            "unanswered_tasks": unanswered,
            "path": ["subtasks"], "trace": sub_trace + [
                _event("subtasks", "program", "串行子任务完成并合并答案",
                       {"task_count": len(tasks), "retrieved_tasks": retrieved_task_count,
                        "unanswered_tasks": len(unanswered)}, t0)],
        }

    def _validate_input(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        q = (state.get("question") or "").strip()
        q = unicodedata.normalize("NFKC", q)
        if not q:
            return {
                "error": make_error("EMPTY_QUESTION", "validate_input", "空问题"),
                "path": ["validate_input"], "route": ["reject:empty"],
                "trace": [_event("validate_input", "program", "空问题，直接兜底", {}, t0)],
            }
        return {
            "question_normalized": q,
            "error": ok_error(),
            "path": ["validate_input"],
            "trace": [_event("validate_input", "program", "输入校验通过",
                             {"len": len(q)}, t0)],
        }

    def _rewrite_query(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        q = state.get("question_normalized") or state.get("question", "")
        before = q
        for a, b in SYNONYMS.items():
            q = q.replace(a, b)
        df = state.get("doc_filter") or []
        if df:
            q += " " + " ".join(df)
        return {
            "question_normalized": q,
            "path": ["rewrite_query"],
            "trace": [_event("rewrite_query", "program", "规则改写查询",
                             {"before": before, "after": q}, t0)],
        }

    def _retrieve(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        th = self.cfg.thresholds
        try:
            q = state.get("question_normalized") or state.get("question", "")
            if state.get("retrieval_hint"):
                q += " " + state["retrieval_hint"][:160]
            hits, detail = search_with_trace(
                self.index, q,
                k=th.top_k_chunks, doc_filter=state.get("doc_filter"),
                hybrid=self.cfg.flags.enable_hybrid_retrieval,
                pool=th.hybrid_pool, rrf_k=th.rrf_k,
                fusion=th.hybrid_fusion,
                vector_weight=th.hybrid_vector_weight)
            return {
                "raw_chunks": hits, "path": ["retrieve"],
                "trace": [_event("retrieve", "program",
                                 "检索到 %d 个片段" % len(hits), detail, t0)],
            }
        except Exception as e:
            return {
                "raw_chunks": [], "chunks": [],
                "error": make_error("RETRIEVE_ERROR", "retrieve", e),
                "path": ["retrieve"],
                "trace": [_event("retrieve", "program", "检索失败",
                                 {"error": str(e)[:200]}, t0)],
            }

    def _grade(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        th = self.cfg.thresholds
        if (state.get("error") or {}).get("code") not in (None, "OK"):
            return {"path": ["grade"], "quality": ""}
        raw = state.get("raw_chunks") or []
        # top1 取全部 raw 的最大值（不能用已过滤列表）
        top1 = max((h.get("score", 0.0) for h in raw), default=0.0)
        # 双条件门控：余弦够 或 词面覆盖够（混合排序后的门控判据与融合方式解耦）
        good = [h for h in raw
                if h.get("score", 0.0) >= th.min_chunk_score
                or h.get("lexical_coverage", 0.0) >= th.min_lexical_coverage]
        lex_hits = sum(1 for h in good if h.get("score", 0.0) < th.min_chunk_score)
        if len(good) < th.min_chunks:
            quality = "low"
            blocks: list[str] = []
            err = make_error("NO_RELEVANT_CHUNK", "grade",
                             "top1=%.3f < %.3f" % (top1, th.min_chunk_score))
        else:
            quality = "high" if top1 >= th.medium_chunk_score else "medium"
            blocks = [self._context_for_hit(h, i) for i, h in enumerate(good, 1)]
            err = ok_error()
        return {
            "chunks": good, "context_blocks": blocks, "top1_score": top1,
            "quality": quality, "error": err, "path": ["grade"],
            "trace": [_event("grade", "program", "召回分档 %s" % quality,
                             {"top1": top1, "threshold": th.min_chunk_score,
                              "medium": th.medium_chunk_score, "kept": len(good),
                              "lexical_only": lex_hits,
                              "lexical_threshold": th.min_lexical_coverage}, t0)],
        }

    # ---------------- 模型节点 ----------------

    def _generate(self, state: AgentState, strict: bool = False) -> dict:
        t0 = time.perf_counter()
        style = self.llm.prompt_style
        context_text = (state.get("context_text") or "")[:self.cfg.thresholds.max_context_chars]
        prompt = build_prompt(state["question"], state.get("context_blocks") or [],
                              style=style, strict=strict, context_text=context_text)
        # enabled 必须在 try 外定义：模型抛异常时也要写 trace，
        # 否则这里会 UnboundLocalError 覆盖原始生成错误（实测 Qwen3 踩到）。
        enabled = bool(self.cfg.flags.clean_answer_by_model.get(style, False))
        try:
            raw = self.llm.generate(prompt)
            answer = clean_answer(raw, enabled=enabled)
            err = ok_error()
        except Exception as e:
            raw, answer = "", ""
            err = make_error("GENERATE_ERROR", "generate", e)
        node = "generate_strict" if strict else "generate"
        return {
            "answer": answer, "answer_raw": raw, "prompt_style": style,
            "strict": strict, "error": err, "path": [node],
            "trace": [_event(node, "model",
                             "模型生成答案%s" % ("（严格档）" if strict else ""),
                             {"prompt_chars": len(prompt), "raw_chars": len(raw),
                              "cleaned": enabled, "style": style}, t0)],
        }

    def _generate_normal(self, state: AgentState) -> dict:
        return self._generate(state, strict=False)

    def _generate_strict(self, state: AgentState) -> dict:
        return self._generate(state, strict=True)

    # ---------------- 校验与兜底 ----------------

    def _verify_citation(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        if not self.cfg.flags.enable_verify:
            return {"path": ["verify_citation"],
                    "self_check": {"passed": True, "mode": "pass", "coverage": 1.0,
                                   "unsupported_lines": [], "foreign_numbers": [],
                                   "reason": "校验已关闭"},
                    "trace": [_event("verify_citation", "program", "校验已关闭", {}, t0)]}
        sc = verify_citation(state.get("answer", ""),
                             state.get("context_blocks") or [],
                             self.cfg.thresholds)
        err = dict(state.get("error") or {})
        if err.get("code") == "GENERATE_ERROR":
            pass
        elif not sc["passed"]:
            err = make_error("CITATION_CHECK_FAILED", "verify_citation", sc["reason"])
        return {
            "self_check": sc, "error": err, "path": ["verify_citation"],
            "trace": [_event("verify_citation", "program",
                             "启发式核查：%s" % sc["reason"],
                             {"mode": sc["mode"], "coverage": sc["coverage"],
                              "foreign_numbers": sc["foreign_numbers"]}, t0)],
        }

    def _extractive_fallback(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        text = extractive_answer(state["question"], state.get("chunks") or [])
        return {
            "answer": text, "final_reply": text,
            "error": make_error("CITATION_CHECK_FAILED", "extractive_fallback", "摘录兜底"),
            "path": ["extractive_fallback"],
            "trace": [_event("extractive_fallback", "program", "改用手册原文摘录",
                             {"chars": len(text)}, t0)],
        }

    def _retrieve_images(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        th = self.cfg.thresholds
        hits = state.get("chunks") or []
        if not hits:
            return {"path": ["retrieve_images"], "figures": [], "figure_ids": [],
                    "trace": [_event("retrieve_images", "program", "无命中片段，不配图", {}, t0)]}
        try:
            query = "问题：%s\n答案：%s" % (
                state["question"],
                (state.get("answer") or "")[:th.answer_query_chars])
            # 每个产品文档单独建候选池和精排，避免复合问句跨产品时串图。
            by_doc: dict[str, list[dict]] = {}
            for hit in sorted(hits, key=lambda h: h.get("score", 0), reverse=True):
                by_doc.setdefault(hit.get("doc_id", ""), []).append(hit)
            picked = []
            pool_sizes: dict[str, int] = {}
            for doc_id, doc_hits in list(by_doc.items())[:3]:
                if not doc_id:
                    continue
                cand = self.index.collect_candidates(doc_hits, min_pool=th.figure_pool_min)
                pool_sizes[doc_id] = len(cand)
                ranked = self.index.rerank_figures(
                    query, cand, top_k=th.top_k_figures, threshold=th.figure_score)
                picked.extend(ranked)
            picked.sort(key=lambda f: f.get("score", 0), reverse=True)
            picked = picked[:th.top_k_figures * min(len(by_doc), 3)]
            import os as _os
            src_root = getattr(self.index, "source_root", None)
            figs = [f for f in (abs_figure_path(fg, source_root=src_root) for fg in picked)
                    if f.get("abs_path") and _os.path.isfile(f["abs_path"])]
            return {
                "figures": figs, "figure_ids": [f["figure_id"] for f in figs],
                "path": ["retrieve_images"],
                "trace": [_event("retrieve_images", "program",
                                 "配图 %d 张（锁定 %s）" % (
                                     len(figs), hits[0].get("doc_id", "")),
                                 {"pools_by_doc": pool_sizes, "threshold": th.figure_score,
                                  "scores": [f.get("score") for f in figs]}, t0)],
            }
        except Exception as e:
            return {
                "figures": [], "figure_ids": [], "path": ["retrieve_images"],
                "note": "图片检索异常：%s" % str(e)[:120],
                "trace": [_event("retrieve_images", "program", "图片检索失败，不阻断答案",
                                 {"error": str(e)[:200]}, t0)],
            }

    def _fallback(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        code = (state.get("error") or {}).get("code") or "NO_RELEVANT_CHUNK"
        msg = self.cfg.replies.get(code, self.cfg.replies["NO_RELEVANT_CHUNK"])
        return {
            "answer": msg, "final_reply": msg, "figures": [], "figure_ids": [],
            "path": ["fallback"],
            "trace": [_event("fallback", "program", "兜底：%s" % code,
                             {"code": code}, t0)],
        }

    def _assemble(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        final = (state.get("final_reply") or state.get("answer") or
                 self.cfg.replies["NO_RELEVANT_CHUNK"])
        missing = state.get("unanswered_tasks") or []
        if missing:
            final += "\n\n以下子问题未能从手册中找到足够依据，暂不作答：\n" + "\n".join(
                "- %s" % task for task in missing)
        return {
            "final_reply": final, "path": ["assemble"],
            "trace": [_event("assemble", "program", "输出组装完成",
                             {"chars": len(final)}, t0)],
        }

    # ---------------- 条件边 ----------------

    def _route_after_validate(self, state: AgentState) -> str:
        """空输入直接兜底，不进检索（避免无意义的向量查询）。"""
        code = (state.get("error") or {}).get("code")
        if code == "EMPTY_QUESTION":
            return "fallback"
        tasks = split_subtasks(state.get("question_normalized") or state.get("question", ""))
        return "multi" if len(tasks) >= 2 else "proceed"

    def _route_after_subtasks(self, state: AgentState) -> str:
        code = (state.get("error") or {}).get("code")
        return "fallback" if code not in (None, "OK") else "verify"

    def _route_after_grade(self, state: AgentState) -> str:
        code = (state.get("error") or {}).get("code")
        if code in ("EMPTY_QUESTION", "RETRIEVE_ERROR", "NO_RELEVANT_CHUNK"):
            return "fallback"
        return "generate_strict" if state.get("quality") == "medium" else "generate"

    def _route_after_verify(self, state: AgentState) -> str:
        if (state.get("error") or {}).get("code") in (
                "GENERATE_ERROR", "RETRIEVE_ERROR", "NO_RELEVANT_CHUNK"):
            return "fallback"
        sc = state.get("self_check")
        if sc and sc.get("mode") == "extractive":
            return "extractive"
        return "retrieve_images"

    # ---------------- 建图 ----------------

    def _build(self):
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(AgentState)
        nodes = {
            "validate_input": self._validate_input,
            "rewrite_query": self._rewrite_query,
            "subtasks": self._run_subtasks,
            "retrieve": self._retrieve,
            "grade": self._grade,
            "generate": self._generate_normal,
            "generate_strict": self._generate_strict,
            "verify_citation": self._verify_citation,
            "extractive_fallback": self._extractive_fallback,
            "retrieve_images": self._retrieve_images,
            "fallback": self._fallback,
            "assemble": self._assemble,
        }
        for name, fn in nodes.items():
            g.add_node(name, fn)

        first_real_node = "rewrite_query" if self.cfg.flags.enable_query_rewrite else "retrieve"
        g.add_conditional_edges("validate_input", self._route_after_validate, {
            "fallback": "fallback",
            "multi": "subtasks",
            "proceed": first_real_node,
        })
        g.add_conditional_edges("subtasks", self._route_after_subtasks, {
            "verify": "verify_citation", "fallback": "fallback",
        })
        if self.cfg.flags.enable_query_rewrite:
            g.add_edge("rewrite_query", "retrieve")
        g.add_edge(START, "validate_input")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._route_after_grade, {
            "generate": "generate",
            "generate_strict": "generate_strict",
            "fallback": "fallback",
        })
        g.add_edge("generate", "verify_citation")
        g.add_edge("generate_strict", "verify_citation")
        g.add_conditional_edges("verify_citation", self._route_after_verify, {
            "retrieve_images": "retrieve_images",
            "extractive": "extractive_fallback",
            "fallback": "fallback",
        })
        g.add_edge("retrieve_images", "assemble")
        # 摘录兜底也要配图：兜底文本来自真实 chunk，按图注关联仍能给出手册原图。
        # 直接跳到 assemble 会让兜底回答一张图都没有，违反「回答必须带手册原图」。
        g.add_edge("extractive_fallback", "retrieve_images")
        g.add_edge("fallback", "assemble")
        g.add_edge("assemble", END)
        return g.compile()

    # ---------------- 对外 ----------------

    def ask(self, question: str, doc_filter: list[str] | None = None,
            context_text: str = "", retrieval_hint: str = "") -> AgentState:
        return self.graph.invoke({
            "question": question,
            "doc_filter": doc_filter,
            "context_text": (context_text or "")[:self.cfg.thresholds.max_context_chars],
            "retrieval_hint": (retrieval_hint or "")[:160],
            "path": [], "route": [], "trace": [],
        })
