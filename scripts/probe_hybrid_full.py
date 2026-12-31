"""扩展探查：全库（无 doc_filter）下混合检索的收益与误放行风险（只读，不写文件）。

三个检查：
1. 16 道操作题在「全部产品（doc_filter=None）」下，纯向量 vs 生产混合：top-1 文档正确率；
   锚点是否进 top-4。
2. 库外问题（含 README 提到的「量子计算机怎么搭建」）在双条件门控下是否可被误放行。
3. Q20（跨产品歧义）在全库混合下的结果。

排序与门控直接复用生产缓存矩阵、LexicalIndex 和 fusion.py（按 configs/agent.json 的
hybrid_fusion / hybrid_vector_weight / hybrid_pool / rrf_k / min_chunk_score / min_lexical_coverage）。

用法：.venv/Scripts/python.exe scripts/probe_hybrid_full.py [--store-id v1-legacy]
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
from src.retrieval.fusion import fused_scores, rrf_fuse, top_k

EVAL = os.path.join(ROOT, "configs", "eval_questions.json")

EXTRA_NEG = [
    "量子计算机怎么搭建？",
    "iPhone 15 怎么截屏？",
    "红烧肉怎么做？",
    "明天武汉天气怎么样？",
    "如何给汽车换机油？",
]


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

    def embed_cos(q):
        qv = np.asarray(idx.embedder.embed_query(q), dtype=np.float32)
        qv = qv / (float(np.linalg.norm(qv)) + 1e-9)
        return E @ qv

    def hybrid_order(q, doc_filter=None, k=None):
        cos = embed_cos(q)
        cv = lex.coverage(q)
        bm = lex.bm25(q)
        mask = np.isin(doc_arr, list(doc_filter)) if doc_filter else np.ones(n, dtype=bool)
        pool = np.where(mask)[0]
        if not len(pool):
            return cos, cv, []
        if fusion_mode == "rrf":
            vo = sorted(pool.tolist(), key=lambda i: (-float(cos[i]), i))[:pool_size]
            lo = sorted(pool.tolist(), key=lambda i: (-float(bm[i]), i))[:pool_size]
            fused = rrf_fuse(vo, lo, n, vweight, rrf_k)
        else:
            fused = fused_scores(cos, bm, mask, vweight)
        order = (sorted(pool.tolist(), key=lambda i: (-float(fused[i]), i)) if k is None
                 else top_k(fused, mask, k))
        return cos, cv, order

    print(f"store={store_router.store_id_for_index(idx)}  混合={fusion_mode} a={vweight} 门控 cos>={min_cos} or cov>={min_lex}")
    print("=" * 76)
    print("1) 全库（无 doc_filter）：16 题纯向量 vs 混合（top-1 文档正确 / 锚点入 top-4）")
    print("%-4s %-8s %-8s %-14s %-14s" % ("id", "向量ok", "混合ok", "向量锚点@4", "混合锚点@4"))
    v_ok = h_ok = v_a = h_a = 0
    for c in cases:
        if c["category"] != "操作步骤" or not c["question"].strip():
            continue
        q = c["question"].strip()
        doc = c["expected_doc_id"]
        anchors = c["must_contain"]
        cos = embed_cos(q)
        vidx = int(np.argmax(cos))
        v_ok1 = doc_arr[vidx] == doc
        _, _, horder = hybrid_order(q)
        h_ok1 = bool(horder and doc_arr[horder[0]] == doc)
        good = {i for i in range(n) if doc_arr[i] == doc and all(a in (idx._lex_texts[i] or "") for a in anchors)}
        v_anchor = any(int(i) in good for i in np.argsort(-cos)[:4])
        h_anchor = any(i in good for i in horder[:4])
        v_ok += v_ok1
        h_ok += h_ok1
        v_a += v_anchor
        h_a += h_anchor
        flag = "" if (v_ok1 and h_ok1) else "  ←"
        print("%-4s %-8s %-8s %-14s %-14s%s" % (
            c["id"], "是" if v_ok1 else "否", "是" if h_ok1 else "否",
            "是" if v_anchor else "否", "是" if h_anchor else "否", flag))
    print("top-1 文档正确：向量 %d/16，混合 %d/16；锚点进 top-4：向量 %d/16，混合 %d/16"
          % (v_ok, h_ok, v_a, h_a))

    print()
    print("=" * 76)
    print("2) 库外问题：全库最大余弦 / 最大词面覆盖 / 是否被双条件门控放行")
    for q in EXTRA_NEG + [c["question"] for c in cases if c["category"] == "无关问题"]:
        cos = embed_cos(q)
        cv = lex.coverage(q)
        ci, li = int(np.argmax(cos)), int(np.argmax(cv))
        passed = int(((cos >= min_cos) | (cv >= min_lex)).sum())
        print("%-22s cos_max=%.3f(%s) cov_max=%.3f(%s) 全库过门控块数=%d" % (
            q[:20], cos[ci], doc_arr[ci], cv[li], doc_arr[li], passed))

    print()
    print("=" * 76)
    print("3) Q20（跨产品歧义）全库混合 top-8：")
    q20 = next(c["question"] for c in cases if c["id"] == "Q20")
    cos, cv, order = hybrid_order(q20, k=8)
    for r, i in enumerate(order, 1):
        print("  %d. cos=%.3f cov=%.3f  %s  %s" % (r, cos[i], cv[i], ids[i], doc_arr[i]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
