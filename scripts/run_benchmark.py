"""端到端基准（独立脚本，直接 python 运行，不用 -m）。

用法：
    python scripts/run_benchmark.py                          # MockLLM 链路基准
    python scripts/run_benchmark.py qwen3-4b                  # Ollama qwen3-4b-rag 真实问答
    python scripts/run_benchmark.py qwen3-4b --fusion score --vector-weight 0.5 --out docs/my-e2e.json

保护基线：未显式传 --out 时，若目标文件已存在（例如 v1 基线 docs/e2e-result.json），
自动改写到带融合参数后缀的新文件；只有显式 --overwrite 才覆盖已有目标。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 说明：DualIndex 会把含中文的绝对路径自动转成 ASCII 相对写法
# （见 src/retrieval/vectorstore.py::_ascii_safe_path），所以传绝对路径也安全。
from src.agent.config import load_config
from src.agent.graph import ManualAgent
from src.llm.base import MockLLM, load_llm
from src.retrieval import store_router
from src.retrieval.vectorstore import DualIndex  # noqa: F401 (兼容旧导入)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="mock")
    ap.add_argument("limit", nargs="?", type=int, default=0)
    ap.add_argument("--store-id", default=None)
    ap.add_argument("--fusion", choices=["score", "rrf"], default=None)
    ap.add_argument("--vector-weight", type=float, default=None)
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sid = args.store_id
    index = store_router.get_index(sid)
    _active_sid = sid or store_router.resolve_active_store_id()

    llm = MockLLM() if args.model == "mock" else load_llm(model_name=args.model)
    base_cfg = load_config()
    th_overrides = {}
    if args.fusion is not None:
        th_overrides["hybrid_fusion"] = args.fusion
    if args.vector_weight is not None:
        th_overrides["hybrid_vector_weight"] = args.vector_weight
    th = dataclasses.replace(base_cfg.thresholds, **th_overrides) if th_overrides else base_cfg.thresholds
    flag_overrides = {"enable_hybrid_retrieval": False} if args.no_hybrid else {}
    cfg = dataclasses.replace(
        base_cfg, thresholds=th,
        flags=dataclasses.replace(base_cfg.flags, **flag_overrides) if flag_overrides else base_cfg.flags,
    )
    agent = ManualAgent(index, llm, config=cfg)

    with open(os.path.join(ROOT, "configs", "eval_questions.json"), encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]
    if args.limit:
        cases = cases[:args.limit]

    lat, details = [], []
    hit_doc = total_retrieval = fallback = blocked = model_generated = 0
    for c in cases:
        t0 = time.perf_counter()
        state = agent.ask(c["question"], doc_filter=c.get("doc_filter") or None)
        dt = (time.perf_counter() - t0) * 1000
        lat.append(dt)
        path = state.get("path") or []
        err = state.get("error") or {}
        if "fallback" in path:
            fallback += 1
        sc = state.get("self_check") or {}
        if sc.get("mode") == "extractive":
            blocked += 1
        if "generate" in path or "generate_strict" in path:
            if not sc.get("mode") == "extractive" and err.get("code") in ("OK", None):
                model_generated += 1
        chunks = state.get("chunks") or []
        if chunks:
            total_retrieval += 1
            if c.get("expected_doc_id") and chunks[0].get("doc_id") == c["expected_doc_id"]:
                hit_doc += 1
        details.append({
            "id": c["id"], "category": c["category"], "ms": round(dt, 1),
            "path": " → ".join(path),
            "error": err.get("code", ""),
            "top_doc": chunks[0].get("doc_id") if chunks else "",
            "figures": len(state.get("figures") or []),
            "self_check": sc.get("mode", ""),
        })
        print("[%s] %7.1fms  err=%-20s top=%-24s figs=%d  %s" % (
            c["id"], dt, err.get("code", ""),
            (chunks[0].get("doc_id") if chunks else "-"),
            len(state.get("figures") or []), " → ".join(path[:4])))

    report = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "model": llm.name,
        "store_id": _active_sid,
        "retrieval_config": {
            "enable_hybrid_retrieval": cfg.flags.enable_hybrid_retrieval,
            "hybrid_fusion": th.hybrid_fusion,
            "hybrid_vector_weight": th.hybrid_vector_weight,
            "top_k_chunks": th.top_k_chunks,
            "hybrid_pool": th.hybrid_pool,
            "rrf_k": th.rrf_k,
        },
        "cases": len(cases),
        "retrieval_hit_rate": round(hit_doc / max(1, len(cases)), 3),
        "retrieval_with_chunks": total_retrieval,
        "fallback_count": fallback,
        "hallucination_blocked": blocked,
        "model_generated_count": model_generated,
        "p50_ms": round(statistics.median(lat), 1) if lat else 0,
        "p95_ms": round(sorted(lat)[int(len(lat) * 0.95) - 1], 1) if lat else 0,
        "max_ms": round(max(lat), 1) if lat else 0,
        "details": details,
    }

    default_out = store_router.out_path_for_store(
        os.path.join(ROOT, "docs", "e2e-result.json"), _active_sid)
    if args.out:
        out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    elif os.path.exists(default_out) and not args.overwrite:
        stem, ext = os.path.splitext(default_out)
        tag = th.hybrid_fusion if cfg.flags.enable_hybrid_retrieval else "vector"
        if cfg.flags.enable_hybrid_retrieval and th.hybrid_fusion == "score":
            tag += f"_a{th.hybrid_vector_weight:g}"
        out = f"{stem}.{tag}{ext}"
        print("目标已存在，保护基线不覆盖，改写至:", out)
    else:
        out = default_out
    out_dir = os.path.dirname(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n=== SUMMARY ===")
    for k in ("date", "model", "cases", "retrieval_hit_rate", "fallback_count",
              "hallucination_blocked", "model_generated_count", "p50_ms", "p95_ms"):
        print("%-24s %s" % (k, report[k]))
    print("WROTE", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
