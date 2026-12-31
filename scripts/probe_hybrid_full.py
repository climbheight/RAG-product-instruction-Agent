"""扩展探查：全库（无 doc_filter）下混合检索的收益与误放行风险（只读）。

三个检查：
1. 16 道操作题在「全部产品（doc_filter=None）」下，纯向量 vs 混合：top-1 文档正确率；
   锚点是否进 top-k（k=4/6）。
2. 库外问题（含 README 提到的「量子计算机怎么搭建」）在双条件门控下是否可被误放行。
3. Q20（跨产品歧义）在全库混合下的结果。

用法：.venv/Scripts/python.exe scripts/probe_hybrid_full.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

EVAL = os.path.join(ROOT, "configs", "eval_questions.json")
MIN_COS = 0.56
MIN_LEX = 0.25
RRF_K = 60
POOL = 20

EXTRA_NEG = [
    "量子计算机怎么搭建？",
    "iPhone 15 怎么截屏？",
    "红烧肉怎么做？",
    "明天武汉天气怎么样？",
    "如何给汽车换机油？",
]


def grams(text: str) -> list[str]:
    t = "".join(ch for ch in text if ch.isalnum())
    if len(t) < 2:
        return [t] if t else []
    return [t[i:i + 2] for i in range(len(t) - 1)]


def main() -> int:
    cases = json.load(open(EVAL, encoding="utf-8"))["cases"]
    from src.retrieval import store_router
    _sid = store_router.pop_store_id_arg()
    idx = store_router.get_index(_sid)
    _active_sid = _sid or store_router.resolve_active_store_id()
    col = idx.client.get_collection("manual_chunks")
    got = col.get(include=["embeddings", "documents", "metadatas"])
    ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
    E = np.asarray(got["embeddings"], dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    n = len(ids)
    toks = [grams(t) for t in docs]
    df = Counter()
    for d in toks:
        df.update(set(d))
    idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
    cap = max(idf.values())
    sets = [set(t) for t in toks]

    def cov_all(qg) -> np.ndarray:
        uniq = list(dict.fromkeys(qg))
        w = [idf.get(t, cap) for t in uniq]
        total = sum(w)
        if not total:
            return np.zeros(n, dtype=np.float32)
        out = np.zeros(n, dtype=np.float32)
        for t, wt in zip(uniq, w):
            out += wt * np.fromiter((1.0 if t in s else 0.0 for s in sets),
                                    dtype=np.float32, count=n)
        return out / total

    def embed(q):
        qv = idx.embedder.embed_query(q)
        return qv / (np.linalg.norm(qv) + 1e-9)

    def hybrid_order(q, doc_filter=None):
        cos = E @ embed(q)
        cv = cov_all(grams(q))
        mask = np.ones(n, dtype=bool)
        if doc_filter:
            mask = np.array([m["doc_id"] in doc_filter for m in metas])
        pool = np.where(mask)[0]
        vo = pool[np.argsort(-cos[pool])][:POOL]
        lo = pool[np.argsort(-cv[pool])][:POOL]
        fused: dict[int, float] = {}
        for r, i in enumerate(vo):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
        for r, i in enumerate(lo):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
        order = [int(i) for i, _ in sorted(fused.items(), key=lambda t: -t[1])]
        return cos, cv, order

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
        cos = E @ embed(q)
        vidx = int(np.argmax(cos))
        v_ok1 = metas[vidx]["doc_id"] == doc
        cres, cvec, horder = hybrid_order(q)
        hidx = horder[0]
        h_ok1 = metas[hidx]["doc_id"] == doc
        good = {i for i in range(n)
                if metas[i]["doc_id"] == doc and all(a in (docs[i] or "") for a in anchors)}
        v_anchor = any(int(i) in good for i in np.argsort(-cos)[:4])
        h_anchor = any(i in good for i in horder[:4])
        v_ok += v_ok1
        h_ok += h_ok1
        v_a += v_anchor
        h_a += h_anchor
        flag = "" if (v_ok1 and h_ok1) else "  ←" if not h_ok1 else ""
        print("%-4s %-8s %-8s %-14s %-14s%s" % (
            c["id"], "是" if v_ok1 else "否", "是" if h_ok1 else "否",
            "是" if v_anchor else "否", "是" if h_anchor else "否", flag))
    print("top-1 文档正确：向量 %d/16，混合 %d/16；锚点进 top-4：向量 %d/16，混合 %d/16"
          % (v_ok, h_ok, v_a, h_a))

    print()
    print("=" * 76)
    print("2) 库外问题：全库最大余弦 / 最大词面覆盖 / 是否被双条件门控放行")
    for q in EXTRA_NEG + [c["question"] for c in cases if c["category"] == "无关问题"]:
        cos = E @ embed(q)
        cv = cov_all(grams(q))
        ci, li = int(np.argmax(cos)), int(np.argmax(cv))
        passed = int(((cos >= MIN_COS) | (cv >= MIN_LEX)).sum())
        print("%-22s cos_max=%.3f(%s) cov_max=%.3f(%s) 通过门控块数=%d" % (
            q[:20], cos[ci], metas[ci]["doc_id"], cv[li], metas[li]["doc_id"], passed))

    print()
    print("=" * 76)
    print("3) Q20（跨产品歧义）全库混合 top-8：")
    q20 = next(c["question"] for c in cases if c["id"] == "Q20")
    cos, cv, order = hybrid_order(q20)
    for r, i in enumerate(order[:8], 1):
        print("  %d. %.3f / %.3f  %s  %s" % (
            r, cos[i], cv[i], ids[i], metas[i]["doc_id"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
