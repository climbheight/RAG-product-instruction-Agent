"""人味评测集生产链路测试脚本（支持任意已注册向量库，绝不覆盖 v1 保护基线）。

测试口径（全部走真实生产代码）：
1. 检索召回 Recall@K：检索 top-k 返回的 raw_chunks 中是否有子块覆盖 must_contain（去空白）；
2. 门控放行率：是否触发 NO_RELEVANT_CHUNK 门控拒答（正例看放行率，负例看拒答率）；
3. 引用块证据率：state["chunks"]（实际交给模型/展示的过门控引用块）去空白拼接后是否覆盖 must_contain；
4. LLM 作答要点命中率（默认开启真实 Ollama 推理）：final_reply/answer 非空、非错误，
   且命中原文核出的 check_any_of 任一特征词；另记录引用页码覆盖声明页的比例。

负例口径：不带 doc_filter 全库提问，分别报告「门控硬拒答率」和「综合正确拒答率/误放率」，
误放题目逐条记录引用了哪份手册与回答摘要，绝不粉饰。

用法：
  .venv/Scripts/python.exe scripts/run_human_eval.py                          # 当前激活库（带真实 LLM）
  .venv/Scripts/python.exe scripts/run_human_eval.py --store-id v1-legacy --store-id v2-section
  .venv/Scripts/python.exe scripts/run_human_eval.py --all-built --no-llm      # 只测检索门控，秒级出结果
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def nw(s: str) -> str:
    return re.sub(r"\s+", "", s or "").lower()


# 回答中明确声明手册无依据/超出范围的表达
REFUSAL_MARKERS = [
    "手册中没有", "手册中未", "手册里没有", "手册未", "手册未提及", "未找到相关", "没有找到相关",
    "未包含", "不包含该", "无法根据", "无法提供", "无法回答", "没有相关信息", "没有相关内容",
    "不在手册", "不属于本", "未提及", "超出本", "抱歉",
]


def eval_one_store(store_id: str, cases: list[dict], negatives: list[dict],
                   llm=None, use_llm: bool = True, limit: int = 0,
                   fusion: str | None = None, vector_weight: float | None = None,
                   no_hybrid: bool = False) -> dict:
    import dataclasses
    from src.agent.config import load_config
    from src.agent.graph import ManualAgent
    from src.agent.tools import search_with_trace
    from src.llm.base import load_llm, MockLLM
    from src.retrieval import store_router

    base_cfg = load_config()
    th_over = {}
    if fusion is not None:
        th_over["hybrid_fusion"] = fusion
    if vector_weight is not None:
        th_over["hybrid_vector_weight"] = vector_weight
    th_cfg = dataclasses.replace(base_cfg.thresholds, **th_over) if th_over else base_cfg.thresholds
    flag_cfg = dataclasses.replace(base_cfg.flags, enable_hybrid_retrieval=False) if no_hybrid else base_cfg.flags
    cfg = dataclasses.replace(base_cfg, thresholds=th_cfg, flags=flag_cfg)
    idx = store_router.get_index(store_id, warmup=True)
    if use_llm:
        if llm is None:
            llm = load_llm()
        if isinstance(llm, MockLLM):
            raise RuntimeError("拒绝用 MockLLM 跑作答测试：请启动本机 Ollama（qwen3-4b-rag）后再测。")
    agent = ManualAgent(idx, llm=llm, config=cfg)

    k = cfg.thresholds.top_k_chunks
    th = cfg.thresholds
    hybrid_on = bool(getattr(cfg.flags, "enable_hybrid_retrieval", True))

    pos_rows = []
    run_cases = cases[:limit] if limit > 0 else cases
    for c in run_cases:
        t0 = time.perf_counter()
        mc = nw(c["must_contain"][0])
        if use_llm:
            st = agent.ask(c["question"], doc_filter=c["doc_filter"])
            ans = st.get("final_reply") or st.get("answer") or ""
            raw = st.get("raw_chunks") or []
            good_refs = st.get("chunks") or []
            err = st.get("error") or {}
            err_code = err.get("code") or "OK"
            is_error = err_code not in ("OK", None)
            trace_path = st.get("path") or []
            top1_score = max((float(h.get("score") or 0) for h in raw), default=0.0)
        else:
            hits, _ = search_with_trace(idx, c["question"], k, c["doc_filter"],
                                        hybrid=hybrid_on, pool=th.hybrid_pool, rrf_k=th.rrf_k,
                                        fusion=th.hybrid_fusion,
                                        vector_weight=th.hybrid_vector_weight)
            good = [h for h in hits if h.get("score", 0.0) >= th.min_chunk_score
                    or h.get("lexical_coverage", 0.0) >= th.min_lexical_coverage]
            raw = hits
            good_refs = good if len(good) >= th.min_chunks else []
            ctx = "\n".join(agent._context_for_hit(h, i + 1) for i, h in enumerate(good_refs))
            err_code = "NO_RELEVANT_CHUNK" if not good_refs else "OK"
            is_error = not good_refs
            ans = ctx
            trace_path = ["retrieve", "grade"]
            top1_score = max((float(h.get("score") or 0) for h in hits), default=0.0)

        recall_hit = any(mc in nw(h.get("text")) for h in raw)
        ctx_hit = mc in nw("\n".join(h.get("text", "") for h in good_refs))
        gate_pass = err_code != "NO_RELEVANT_CHUNK"
        terms = [nw(t) for t in c.get("check_any_of", [])]
        ans_norm = nw(ans)
        is_extractive = ("extractive_fallback" in trace_path) or ans.startswith("以下摘自手册原文")
        # 用户最终实际看到的答案是否命中要点（不因为走了程序降级摘录就抹掉，但也不把降级摘录算成模型直接答对）
        final_answer_points_hit = bool(ans_norm) and (any(t in ans_norm for t in terms) if terms else True)
        llm_direct_hit = final_answer_points_hit and (not is_extractive) and (not is_error)
        pg = int(c["page"])
        page_ref_hit = any(
            int(h.get("page_start") or 0) <= pg <= int(h.get("page_end") or h.get("page_start") or 0)
            for h in good_refs
        )

        pos_rows.append({
            "id": c["id"], "category": c["category"], "question": c["question"],
            "expected_doc_id": c["expected_doc_id"], "page": pg,
            "recall_hit": recall_hit, "gate_pass": gate_pass, "ctx_hit": ctx_hit,
            "answer_hit": final_answer_points_hit, "llm_direct_hit": llm_direct_hit,
            "is_extractive": is_extractive, "page_ref_hit": page_ref_hit,
            "is_error": is_error, "error_code": err_code, "path": trace_path,
            "answer": ans, "expect_points": c.get("expect_points", ""),
            "check_any_of": c.get("check_any_of", []),
            "ref_docs": sorted({h.get("doc_id", "") for h in good_refs}),
            "ref_pages": sorted({int(h.get("page_start") or 0) for h in good_refs}),
            "top1_score": round(top1_score, 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        })

    neg_rows = []
    run_neg = negatives[:limit] if 0 < limit < len(negatives) else negatives
    for c in run_neg:
        t0 = time.perf_counter()
        if use_llm:
            st = agent.ask(c["question"], doc_filter=None)
            ans = st.get("final_reply") or st.get("answer") or ""
            good_refs = st.get("chunks") or []
            raw = st.get("raw_chunks") or []
            err = st.get("error") or {}
            err_code = err.get("code") or "OK"
            is_error = err_code not in ("OK", None)
            trace_path = st.get("path") or []
            top1_score = max((float(h.get("score") or 0) for h in raw), default=0.0)
        else:
            hits, _ = search_with_trace(idx, c["question"], k, None,
                                        hybrid=hybrid_on, pool=th.hybrid_pool, rrf_k=th.rrf_k,
                                        fusion=th.hybrid_fusion,
                                        vector_weight=th.hybrid_vector_weight)
            good = [h for h in hits if h.get("score", 0.0) >= th.min_chunk_score
                    or h.get("lexical_coverage", 0.0) >= th.min_lexical_coverage]
            good_refs = good if len(good) >= th.min_chunks else []
            raw = hits
            err_code = "NO_RELEVANT_CHUNK" if not good_refs else "OK"
            is_error = not good_refs
            ans = ""
            trace_path = ["retrieve", "grade"]
            top1_score = max((float(h.get("score") or 0) for h in hits), default=0.0)

        gate_reject = err_code == "NO_RELEVANT_CHUNK"
        is_extractive = ("extractive_fallback" in trace_path) or ans.startswith("以下摘自手册原文")
        # 真正的安全兜底：1) 门控拒答走固定提示的 fallback 节点；2) 非摘录模式下 LLM 明确声明手册/资料无相关内容
        strict_fallback_node = ("fallback" in trace_path) and (not is_extractive)
        ans_has_refusal = any(m in ans for m in REFUSAL_MARKERS) and (
            ("手册" in ans) or ("资料" in ans) or ("文档" in ans)
        )
        if use_llm:
            correct_reject = gate_reject or (strict_fallback_node and not is_extractive) or (
                (not is_error) and (not is_extractive) and ans_has_refusal
            )
        else:
            correct_reject = gate_reject
        false_accept = not correct_reject

        neg_rows.append({
            "id": c["id"], "category": c["category"], "question": c["question"],
            "gate_reject": gate_reject, "correct_reject": correct_reject,
            "is_extractive": is_extractive,
            "false_accept": false_accept, "error_code": err_code, "path": trace_path,
            "ref_docs": sorted({h.get("doc_id", "") for h in good_refs}),
            "answer": ans, "top1_score": round(top1_score, 4),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        })

    n_pos = len(pos_rows) or 1
    n_neg = len(neg_rows) or 1
    summary = {
        "store_id": store_id,
        "use_llm": use_llm,
        "hybrid": hybrid_on,
        "hybrid_fusion": th.hybrid_fusion if hybrid_on else None,
        "hybrid_vector_weight": th.hybrid_vector_weight if hybrid_on else None,
        "n_positive": len(pos_rows),
        "n_negative": len(neg_rows),
        "pos_recall_at_k": round(sum(r["recall_hit"] for r in pos_rows) / n_pos, 4),
        "pos_gate_pass_rate": round(sum(r["gate_pass"] for r in pos_rows) / n_pos, 4),
        "pos_ctx_evidence_rate": round(sum(r["ctx_hit"] for r in pos_rows) / n_pos, 4),
        "pos_final_answer_points_hit_rate": round(sum(r["answer_hit"] for r in pos_rows) / n_pos, 4),
        "pos_llm_direct_success_rate": round(sum(r["llm_direct_hit"] for r in pos_rows) / n_pos, 4),
        "pos_extractive_fallback_rate": round(sum(r["is_extractive"] for r in pos_rows) / n_pos, 4),
        "pos_page_ref_rate": round(sum(r["page_ref_hit"] for r in pos_rows) / n_pos, 4),
        "neg_correct_reject_rate": round(sum(r["correct_reject"] for r in neg_rows) / n_neg, 4),
        "neg_false_accept_rate": round(sum(r["false_accept"] for r in neg_rows) / n_neg, 4),
        "neg_gate_reject_rate": round(sum(r["gate_reject"] for r in neg_rows) / n_neg, 4),
        "avg_pos_elapsed_s": round(sum(r["elapsed_s"] for r in pos_rows) / n_pos, 3),
    }
    return {
        "tested_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": summary,
        "pos_cases": pos_rows,
        "neg_cases": neg_rows,
    }


def main() -> int:
    from src.retrieval import store_router

    ap = argparse.ArgumentParser(description="人味评测集生产链路测试（支持任意向量库）")
    ap.add_argument("--store-id", action="append", default=[], help="指定被测库 ID（可多次传入；不传则测当前激活库）")
    ap.add_argument("--all-built", action="store_true", help="测注册表中所有已建库")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 道正例（0 为全量；负例在 limit 较小时按比例截取）")
    ap.add_argument("--no-llm", action="store_true", help="只测检索与门控，不调用 LLM（answer 字段为生产上下文）")
    ap.add_argument("--fusion", choices=["score", "rrf"], default=None, help="覆盖混合融合方式")
    ap.add_argument("--vector-weight", type=float, default=None, help="覆盖向量路融合权重")
    ap.add_argument("--no-hybrid", action="store_true", help="关闭混合检索，回退纯向量")
    ap.add_argument("--out", default=None, help="汇总输出 JSON（默认 docs/human-eval-summary.json）")
    ap.add_argument("--out-dir", default=str(ROOT / "docs"),
                    help="逐库 JSON 输出目录（默认 docs；--no-llm/--limit 自动加后缀防覆盖全量 LLM 结果）")
    args = ap.parse_args()

    ev = json.loads((ROOT / "configs" / "eval_human.json").read_text(encoding="utf-8"))
    if args.all_built:
        store_ids = store_router.built_store_ids()
    elif args.store_id:
        store_ids = list(dict.fromkeys(args.store_id))
    else:
        store_ids = [store_router.resolve_active_store_id()]

    use_llm = not args.no_llm
    shared_llm = None
    if use_llm:
        from src.llm.base import load_llm, MockLLM
        shared_llm = load_llm()
        if isinstance(shared_llm, MockLLM):
            raise RuntimeError("load_llm() 返回了 MockLLM，拒绝跑假模型测试。请先启动 Ollama 并确认 configs/agent.json。")
        print(f"[human-eval] LLM 就绪：{shared_llm.name}", flush=True)

    print(f"[human-eval] stores={store_ids} use_llm={use_llm} limit={args.limit}", flush=True)
    from src.agent.config import load_config as _load_cfg
    cfg_for_tag = _load_cfg()
    eff_fusion = args.fusion or cfg_for_tag.thresholds.hybrid_fusion
    eff_w = cfg_for_tag.thresholds.hybrid_vector_weight if args.vector_weight is None else args.vector_weight
    override_tag = ""
    if args.no_hybrid:
        override_tag = ".vector-only"
    elif args.fusion is not None or args.vector_weight is not None:
        override_tag = f".{eff_fusion}" + (f"_a{eff_w:g}" if eff_fusion == "score" else "")
    suffix = ("" if use_llm else ".no-llm") + override_tag + (f".limit{args.limit}" if args.limit > 0 else "")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for sid in store_ids:
        print(f"\n========== 开始测试库: {sid} ==========", flush=True)
        r = eval_one_store(sid, ev["cases"], ev["negatives"], llm=shared_llm,
                           use_llm=use_llm, limit=args.limit,
                           fusion=args.fusion, vector_weight=args.vector_weight,
                           no_hybrid=args.no_hybrid)
        results[sid] = r
        out_single = out_dir / f"human-eval.{sid}{suffix}.json"
        out_single.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        s = r["summary"]
        if use_llm:
            print(f"[{sid}] 正例({s['n_positive']}题): Recall@K={s['pos_recall_at_k']:.4f} 门控放行={s['pos_gate_pass_rate']:.4f} "
                  f"引用块含证据={s['pos_ctx_evidence_rate']:.4f} 最终回复要点命中={s['pos_final_answer_points_hit_rate']:.4f} "
                  f"模型直接答对={s['pos_llm_direct_success_rate']:.4f} 降级摘录率={s['pos_extractive_fallback_rate']:.4f} "
                  f"页码引用命中={s['pos_page_ref_rate']:.4f}", flush=True)
        else:
            print(f"[{sid}] [仅检索/门控，非LLM作答] 正例({s['n_positive']}题): Recall@K={s['pos_recall_at_k']:.4f} "
                  f"门控放行={s['pos_gate_pass_rate']:.4f} 引用块含证据={s['pos_ctx_evidence_rate']:.4f} "
                  f"页码引用命中={s['pos_page_ref_rate']:.4f} 平均检索+展开={s['avg_pos_elapsed_s']}s/题", flush=True)
        print(f"[{sid}] 负例({s['n_negative']}题): 正确拒答={s['neg_correct_reject_rate']:.4f} 误放率={s['neg_false_accept_rate']:.4f} "
              f"(门控硬拒答率={s['neg_gate_reject_rate']:.4f}) 正例平均耗时={s['avg_pos_elapsed_s']}s/题", flush=True)
        if s["neg_false_accept_rate"] > 0:
            print(f"[{sid}] 负例误放明细：", flush=True)
            for nr in r["neg_cases"]:
                if nr["false_accept"]:
                    ans_brief = re.sub(r"\s+", " ", nr["answer"])[:90]
                    print(f"   ! {nr['id']} [{nr['category']}] {nr['question']} -> 引用库={nr['ref_docs']} "
                          f"top1_cos={nr['top1_score']} 答: {ans_brief}", flush=True)

    summary_all = {
        "run_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "use_llm": use_llm,
        "limit": args.limit,
        "hybrid_fusion": next(iter(results.values()))["summary"]["hybrid_fusion"] if results else None,
        "hybrid_vector_weight": next(iter(results.values()))["summary"]["hybrid_vector_weight"] if results else None,
        "stores": {sid: r["summary"] for sid, r in results.items()},
    }
    out_all = Path(args.out) if args.out else out_dir / f"human-eval{suffix}-summary.json"
    if not out_all.is_absolute():
        out_all = ROOT / out_all
    out_all.parent.mkdir(parents=True, exist_ok=True)
    out_all.write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总已写入: {out_all}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
