"""端到端基准（独立脚本，直接 python 运行，不用 -m）。

用法：
    python scripts/run_benchmark.py                    # MockLLM 链路基准
    python scripts/run_benchmark.py minimind2          # MiniMind2 真实问答
    python scripts/run_benchmark.py qwen3-0.6b         # Qwen3（需完整权重）

【为什么独立脚本】实测 `python -m scripts.bench_e2e` 在本环境会触发
chromadb HNSW 加载冲突（检索静默返回空）；同样代码以独立脚本运行正常。
推测与 -m 模式的模块导入顺序有关。此脚本用与验证一致的启动方式。
"""
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 说明：DualIndex 会把含中文的绝对路径自动转成 ASCII 相对写法
# （见 src/retrieval/vectorstore.py::_ascii_safe_path），所以传绝对路径也安全。
from src.retrieval.vectorstore import DualIndex  # noqa: F401 (兼容旧导入)
from src.retrieval import store_router
from src.agent.graph import ManualAgent
from src.llm.base import MockLLM, load_llm

index = store_router.get_index(store_router.pop_store_id_arg())
_active_sid = store_router.resolve_active_store_id()

model = sys.argv[1] if len(sys.argv) > 1 else "mock"
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
llm = MockLLM() if model == "mock" else load_llm(model_name=model)
agent = ManualAgent(index, llm)

cases = json.load(open(os.path.join(ROOT, "configs", "eval_questions.json"),
                       encoding="utf-8"))["cases"]
if limit:
    cases = cases[:limit]

lat, details = [], []
hit_doc = total_retrieval = fallback = blocked = 0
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
    "cases": len(cases),
    "retrieval_hit_rate": round(hit_doc / max(1, len(cases)), 3),
    "retrieval_with_chunks": total_retrieval,
    "fallback_count": fallback,
    "hallucination_blocked": blocked,
    "p50_ms": round(statistics.median(lat), 1),
    "p95_ms": round(sorted(lat)[int(len(lat) * 0.95) - 1], 1) if lat else 0,
    "max_ms": round(max(lat), 1) if lat else 0,
    "details": details,
}
out = store_router.out_path_for_store(os.path.join(ROOT, "docs", "e2e-result.json"), _active_sid)
report["store_id"] = _active_sid
with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("\n=== SUMMARY ===")
for k in ("date", "model", "cases", "retrieval_hit_rate", "fallback_count",
          "hallucination_blocked", "p50_ms", "p95_ms"):
    print("%-24s %s" % (k, report[k]))
print("WROTE", out)
