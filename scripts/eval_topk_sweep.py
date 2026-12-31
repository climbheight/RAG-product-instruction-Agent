"""top-k 与混合检索优化空间实测（只读，不动库）。

回答两个问题：
1. 单纯把 top_k_chunks（当前 6）调大/调小，能不能救回 Q07/Q08、改善锚点命中？
2. RRF（向量+词面覆盖）+ 双条件门控（cos>=0.56 or 词面覆盖>=0.25）在 k=4/6/8 下表现如何？

口径：16 道操作题带 doc_filter（与 run_benchmark.py 一致）；锚点命中 =
「同时含全部 must_contain 的 chunk」出现在返回的 top-k 且通过门控（score>=0.56）。

用法：.venv/Scripts/python.exe scripts/eval_topk_sweep.py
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
KS = (3, 4, 6, 8, 10, 12, 16, 20)
MIN_COS = 0.56
MIN_LEX = 0.25
RRF_K = 60
POOL = 20          # 两路融合时的候选深度（与 probe_final_sim 一致）


def grams(text: str) -> list[str]:
    t = "".join(ch for ch in text if ch.isalnum())
    if len(t) < 2:
        return [t] if t else []
    return [t[i:i + 2] for i in range(len(t) - 1)]


def build_lexical(docs):
    n = len(docs)
    toks = [grams(t) for t in docs]
    df = Counter()
    for d in toks:
        df.update(set(d))
    idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
    cap = max(idf.values())
    sets = [set(d) for d in toks]

    def cov(qg) -> np.ndarray:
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

    return cov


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
    doc_arr = np.array([m["doc_id"] for m in metas])
    cov_all = build_lexical(docs)

    op_cases = [c for c in cases if c["category"] == "操作步骤" and c["question"].strip()]
    neg_cases = [c for c in cases if c["category"] == "无关问题"]

    print("=" * 78)
    print("A) 纯向量：top_k 扫描（16 道操作题，带 doc_filter）")
    print("%-4s %-10s %-10s %-10s %-12s %-12s" % (
        "k", "锚点入前k", "锚点过门控", "锚点MRR", "平均通过数", "平均块字符"))
    # 预先算每题的全库排序（doc_filter 内）与锚点位置
    per_case = []
    for c in op_cases:
        q = c["question"].strip()
        anchors = c["must_contain"]
        doc = c["expected_doc_id"]
        pool_idx = np.where(doc_arr == doc)[0]
        qv = idx.embedder.embed_query(q)
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        cos = E @ qv
        order = pool_idx[np.argsort(-cos[pool_idx])]
        good = {int(i) for i in range(len(ids))
                if metas[i]["doc_id"] == doc and all(a in (docs[i] or "") for a in anchors)}
        ranks = [r + 1 for r, i in enumerate(order) if int(i) in good]
        rank = min(ranks) if ranks else 0
        per_case.append({"c": c, "order": order, "cos": cos, "good": good,
                         "rank": rank, "cov": cov_all(grams(q))})

    for k in KS:
        in_top = passed = 0
        mrr = 0.0
        npass = 0
        chars = 0
        for p in per_case:
            top = p["order"][:k]
            top_ids = [int(i) for i in top]
            ok_in = any(i in p["good"] for i in top_ids)
            good_kept = [i for i in top_ids if p["cos"][i] >= MIN_COS]
            passed_case = any(i in p["good"] for i in good_kept)
            in_top += ok_in
            passed += passed_case
            mrr += (1.0 / p["rank"]) if p["rank"] and p["rank"] <= k else 0.0
            npass += len(good_kept)
            chars += sum(len(docs[i]) for i in good_kept)
        n = len(per_case)
        print("%-4d %-10s %-10s %-10.3f %-12.2f %-12.0f" % (
            k, "%d/%d" % (in_top, n), "%d/%d" % (passed, n), mrr / n,
            npass / n, chars / n))

    print()
    print("=" * 78)
    print("B) RRF（向量 top20 + 词面 top20 融合）+ 双条件门控（cos>=0.56 or cov>=0.25）")
    print("%-4s %-10s %-10s %-10s %-12s %-12s" % (
        "k", "锚点入前k", "锚点过门控", "锚点MRR", "平均通过数", "平均块字符"))
    for k in KS:
        in_top = passed = 0
        mrr = 0.0
        npass = chars = 0
        for p in per_case:
            pool_idx = np.where(doc_arr == p["c"]["expected_doc_id"])[0]
            cos, cv = p["cos"], p["cov"]
            vo = pool_idx[np.argsort(-cos[pool_idx])][:POOL]
            lo = pool_idx[np.argsort(-cv[pool_idx])][:POOL]
            fused: dict[int, float] = {}
            for r, i in enumerate(vo):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
            for r, i in enumerate(lo):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
            order = [int(i) for i, _ in sorted(fused.items(), key=lambda t: -t[1])]
            kept = [i for i in order if cos[i] >= MIN_COS or cv[i] >= MIN_LEX]
            topk = kept[:k]
            ok_in = any(i in p["good"] for i in topk)
            ok_pass = ok_in
            in_top += ok_in
            passed += ok_pass
            fr = next((r + 1 for r, i in enumerate(order) if i in p["good"]), 0)
            mrr += (1.0 / fr) if fr and fr <= len(topk) else 0.0
            npass += len(topk)
            chars += sum(len(docs[i]) for i in topk)
        n = len(per_case)
        print("%-4d %-10s %-10s %-10.3f %-12.2f %-12.0f" % (
            k, "%d/%d" % (in_top, n), "%d/%d" % (passed, n), mrr / n,
            npass / n, chars / n))

    print()
    print("=" * 78)
    print("C) 无关题（跨全库、无 doc_filter）在纯向量与词面覆盖下的最大分数")
    for c in neg_cases:
        q = c["question"].strip()
        qv = idx.embedder.embed_query(q)
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        cos = E @ qv
        cv = cov_all(grams(q))
        top = int(np.argmax(cos))
        topc = int(np.argmax(cv))
        print("%s 向量max=%.3f @%s (%s) | 词面max=%.3f @%s (%s)" % (
            c["id"], cos[top], ids[top], metas[top]["doc_id"],
            cv[topc], ids[topc], metas[topc]["doc_id"]))

    print()
    print("D) Q07/Q08 在纯向量与融合下的排名/分数/覆盖")
    for p in per_case:
        if p["c"]["id"] not in ("Q07", "Q08"):
            continue
        cos, cv = p["cos"], p["cv"]
        pool_idx = np.where(doc_arr == p["c"]["expected_doc_id"])[0]
        vo = pool_idx[np.argsort(-cos[pool_idx])]
        lo = pool_idx[np.argsort(-cv[pool_idx])]
        rank_v = next((r + 1 for r, i in enumerate(vo) if int(i) in p["good"]), 0)
        fused: dict[int, float] = {}
        for r, i in enumerate(vo[:POOL]):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
        for r, i in enumerate(lo[:POOL]):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
        order = [int(i) for i, _ in sorted(fused.items(), key=lambda t: -t[1])]
        rank_f = next((r + 1 for r, i in enumerate(order) if i in p["good"]), 0)
        gi = next(iter(p["good"]))
        print("%s 正确块 %s: 向量rank=%s cos=%.3f cov=%.3f | 融合rank=%s" % (
            p["c"]["id"], ids[gi], rank_v or "-", cos[gi], cv[gi], rank_f or "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
