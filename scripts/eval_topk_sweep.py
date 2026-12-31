"""top-k 与混合检索优化空间实测（只读，不动库、不写文件）。

回答两个问题：
1. 单纯把 top_k_chunks 调大/调小，能不能改善纯向量锚点命中？
2. 当前生产混合检索（configs/agent.json 的 hybrid_fusion / hybrid_vector_weight，
   默认向量余弦 + 二元组 BM25 分数融合）在 k=3/4/6/8... 下的表现如何？

口径：16 道操作题带 doc_filter；与生产 graph 一致「先取融合 top-k，再在 top-k 内做双条件门控」：
门控 score >= min_chunk_score 或 lexical_coverage >= min_lexical_coverage（默认 0.56 / 0.25）。

用法：.venv/Scripts/python.exe scripts/eval_topk_sweep.py [--store-id v1-legacy]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from src.agent.config import load_config
from src.retrieval.fusion import fused_scores, rrf_fuse

EVAL = os.path.join(ROOT, "configs", "eval_questions.json")
KS = (3, 4, 6, 8, 10, 12, 16, 20)


def main() -> int:
    with open(EVAL, encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]
    th = load_config().thresholds
    min_cos, min_lex = float(th.min_chunk_score), float(th.min_lexical_coverage)
    pool_size, rrf_k = int(th.hybrid_pool), int(th.rrf_k)
    fusion_mode, vweight = th.hybrid_fusion, float(th.hybrid_vector_weight)

    ap = argparse.ArgumentParser()
    ap.add_argument("--store-id", default=None)
    args = ap.parse_args()

    from src.retrieval import store_router
    idx = store_router.get_index(args.store_id)
    lex, E, doc_arr = idx._ensure_hybrid_cache()[:3]
    ids = lex.ids
    n = len(ids)

    def fuse_order(cos, bm, pool_idx):
        if fusion_mode == "rrf":
            vo = sorted(pool_idx, key=lambda i: (-float(cos[i]), i))[:pool_size]
            lo = sorted(pool_idx, key=lambda i: (-float(bm[i]), i))[:pool_size]
            fused = rrf_fuse(vo, lo, n, vweight, rrf_k)
        else:
            mask = np.zeros(n, dtype=bool)
            mask[pool_idx] = True
            fused = fused_scores(cos, bm, mask, vweight)
        return sorted(pool_idx, key=lambda i: (-float(fused[i]), i))

    op_cases = [c for c in cases if c["category"] == "操作步骤" and c["question"].strip()]
    neg_cases = [c for c in cases if c["category"] == "无关问题"]

    print(f"store={store_router.store_id_for_index(idx)}  混合模式={fusion_mode} a={vweight} "
          f"pool={pool_size} rrf_k={rrf_k} 门控 cos>={min_cos} or cov>={min_lex}")
    print("=" * 78)
    per_case = []
    for c in op_cases:
        q = c["question"].strip()
        anchors = c["must_contain"]
        doc = c["expected_doc_id"]
        pool_idx = np.where(doc_arr == doc)[0].tolist()
        qv = np.asarray(idx.embedder.embed_query(q), dtype=np.float32)
        qv = qv / (float(np.linalg.norm(qv)) + 1e-9)
        cos = E @ qv
        bm = lex.bm25(q)
        cv = lex.coverage(q)
        order_v = sorted(pool_idx, key=lambda i: (-float(cos[i]), i))
        order_h = fuse_order(cos, bm, pool_idx)
        good = {i for i in pool_idx if all(a in (idx._lex_texts[i] or "") for a in anchors)}
        vranks = [r + 1 for r, i in enumerate(order_v) if i in good]
        per_case.append({"c": c, "pool_idx": pool_idx, "order_v": order_v, "order_h": order_h,
                         "cos": cos, "cv": cv, "good": good,
                         "v_rank": min(vranks) if vranks else 0})

    def print_rows(label, order_key, dual_gate=True):
        print(label)
        print("%-4s %-10s %-10s %-10s %-12s %-12s" % (
            "k", "锚点入前k", "锚点过门控", "锚点MRR", "平均通过数", "平均块字符"))
        for k in KS:
            in_top = passed = 0
            mrr = 0.0
            npass = chars = 0
            for p in per_case:
                topk = p[order_key][:k]
                if dual_gate:
                    kept = [i for i in topk if p["cos"][i] >= min_cos or p["cv"][i] >= min_lex]
                else:
                    kept = [i for i in topk if p["cos"][i] >= min_cos]
                in_top += any(i in p["good"] for i in topk)
                passed += any(i in p["good"] for i in kept)
                fr = next((r + 1 for r, i in enumerate(p[order_key]) if i in p["good"]), 0)
                mrr += (1.0 / fr) if fr and fr <= k else 0.0
                npass += len(kept)
                chars += sum(len(idx._lex_texts[i] or "") for i in kept)
            m = len(per_case)
            print("%-4d %-10s %-10s %-10.3f %-12.2f %-12.0f" % (
                k, "%d/%d" % (in_top, m), "%d/%d" % (passed, m), mrr / m,
                npass / m, chars / m))

    print_rows("A) 纯向量：top_k 扫描（16 道操作题，带 doc_filter，cos>=min_cos 单门控）", "order_v", dual_gate=False)
    print()
    print("=" * 78)
    print_rows(f"B) 生产混合检索（{fusion_mode}, a={vweight}, BM25）+ 双条件门控", "order_h")

    print()
    print("=" * 78)
    print("C) 无关题（跨全库、无 doc_filter）在纯向量与词面覆盖下的最大分数")
    for c in neg_cases:
        q = c["question"].strip()
        qv = np.asarray(idx.embedder.embed_query(q), dtype=np.float32)
        qv = qv / (float(np.linalg.norm(qv)) + 1e-9)
        cos, cv = E @ qv, lex.coverage(q)
        top, topc = int(np.argmax(cos)), int(np.argmax(cv))
        print("%s 向量max=%.3f @%s (%s) | 词面max=%.3f @%s (%s)" % (
            c["id"], cos[top], ids[top], doc_arr[top], cv[topc], ids[topc], doc_arr[topc]))

    print()
    print("D) Q07/Q08 在纯向量与生产混合下的排名/分数/覆盖")
    for p in per_case:
        if p["c"]["id"] not in ("Q07", "Q08"):
            continue
        cos, cv = p["cos"], p["cv"]
        gi = min(p["good"], key=lambda i: p["order_v"].index(i)) if p["good"] else None
        if gi is None:
            continue
        rank_h = p["order_h"].index(gi) + 1
        print("%s 正确块 %s: 向量rank=%s cos=%.3f cov=%.3f | 混合rank=%s" % (
            p["c"]["id"], ids[gi], p["v_rank"] or "-", cos[gi], cv[gi], rank_h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
