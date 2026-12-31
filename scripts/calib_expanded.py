"""在扩充标定集上重标阈值（只读，不改任何索引/数据）。

输入：configs/eval_expanded.json（正例来自真实 chunk 的生成问句+逐字依据；负例人工编写）
输出：docs/calib-expanded.json + 终端表格

判定口径与生产一致：
  doc_filter 内 向量 top20 + 词面覆盖 top20 → RRF(k=60) 融合 → 取 top_k=8
  门控：cos >= T_cos  OR  lexical_coverage >= T_lex
正例命中 = 源 chunk 在融合后 top_k 内且过门控。
负例误放行 = 全库融合后 top_k 内存在过门控的 chunk。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

EVAL = os.path.join(ROOT, "configs", "eval_expanded.json")
OUT = os.path.join(ROOT, "docs", "calib-expanded.json")
RRF_K = 60
POOL = 20
TOP_K = 8


def pct(a, q):
    return float(np.percentile(np.asarray(a, dtype=np.float64), q))


def main() -> int:
    data = json.load(open(EVAL, encoding="utf-8"))
    pos = data["cases"]
    neg = data["negatives"]
    amb = data.get("ambiguous", [])

    from src.retrieval import store_router
    _sid = store_router.pop_store_id_arg()
    idx = store_router.get_index(_sid)
    _active_sid = _sid or store_router.resolve_active_store_id()
    col = idx.client.get_collection("manual_chunks")
    got = col.get(include=["embeddings", "documents", "metadatas"])
    ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
    E = np.asarray(got["embeddings"], dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    index_of = {cid: i for i, cid in enumerate(ids)}
    doc_arr = np.array([m["doc_id"] for m in metas])
    lex = idx._ensure_lexical()

    def query_vectors(q):
        qv = idx.embedder.embed_query(q)
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        return E @ qv, lex.coverage(q)

    def fuse(cos, cov, pool_start_mask, doc_filter):
        if doc_filter:
            pool = np.where(np.isin(doc_arr, doc_filter))[0]
        else:
            pool = np.arange(len(ids))
        vo = pool[np.argsort(-cos[pool])][:POOL]
        lo = pool[np.argsort(-cov[pool])][:POOL]
        fused = {}
        for r, i in enumerate(vo):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
        for r, i in enumerate(lo):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
        order = [i for i, _ in sorted(fused.items(), key=lambda t: -t[1])]
        return pool, vo, lo, order

    # ---------- 正例逐条 ----------
    pos_rows = []
    for c in pos:
        cos, cov = query_vectors(c["question"])
        pool, vo, lo, order = fuse(cos, cov, None, c["doc_filter"])
        src = index_of[c["source_chunk"]]
        vr = next((r + 1 for r, i in enumerate(vo) if int(i) == src), 0)
        lr = next((r + 1 for r, i in enumerate(lo) if int(i) == src), 0)
        fr = next((r + 1 for r, i in enumerate(order) if i == src), 0)
        pos_rows.append({
            "id": c["id"], "doc": c["expected_doc_id"], "src": c["source_chunk"],
            "cos_src": round(float(cos[src]), 4), "cov_src": round(float(cov[src]), 4),
            "vec_rank": vr, "lex_rank": lr, "fused_rank": fr,
            "in_topk": fr > 0 and fr <= TOP_K,
            "top1_cos": round(float(cos[pool].max()), 4),
            "top1_is_src": int(np.argmax(cos[pool])) == int(np.where(pool == src)[0][0]) if src in pool else False,
        })

    # ---------- 负例/歧义逐条 ----------
    def eval_neg(items):
        rows = []
        for c in items:
            cos, cov = query_vectors(c["question"])
            _, _, _, order = fuse(cos, cov, None, None)
            top = order[:TOP_K]
            top1 = int(np.argmax(cos))
            rows.append({
                "id": c["id"], "category": c["category"], "question": c["question"],
                "max_cos": round(float(cos[top1]), 4),
                "max_cov": round(float(cov.max()), 4),
                "top8": [(ids[i], round(float(cos[i]), 4), round(float(cov[i]), 4)) for i in top],
            })
        return rows

    neg_rows = eval_neg(neg)
    amb_rows = eval_neg(amb)

    def hit_at(T, L):
        return sum(1 for r in pos_rows if r["in_topk"] and
                   (r["cos_src"] >= T or r["cov_src"] >= L))

    def false_accept(rows, T, L):
        return sum(1 for r in rows if any(c >= T or v >= L for _, c, v in r["top8"]))

    n_pos = len(pos_rows)
    in_topk = sum(r["in_topk"] for r in pos_rows)
    print("=" * 78)
    print("扩充标定集：正例 %d 条 | 负例 %d 条（无关 %d + 库外产品 %d） | 歧义 %d 条"
          % (n_pos, len(neg_rows),
             sum(r["category"] == "无关问题" for r in neg_rows),
             sum(r["category"] == "库外产品" for r in neg_rows), len(amb_rows)))
    print("正例源 chunk 进入融合 top8：%d / %d (%.1f%%)" % (in_topk, n_pos, 100 * in_topk / max(n_pos, 1)))
    print("源 chunk 余弦分布：min=%.3f p10=%.3f p25=%.3f p50=%.3f p75=%.3f max=%.3f"
          % (min(r["cos_src"] for r in pos_rows), pct([r["cos_src"] for r in pos_rows], 10),
             pct([r["cos_src"] for r in pos_rows], 25), pct([r["cos_src"] for r in pos_rows], 50),
             pct([r["cos_src"] for r in pos_rows], 75), max(r["cos_src"] for r in pos_rows)))
    print("正例 top1 余弦：min=%.3f p10=%.3f p50=%.3f max=%.3f"
          % (min(r["top1_cos"] for r in pos_rows), pct([r["top1_cos"] for r in pos_rows], 10),
             pct([r["top1_cos"] for r in pos_rows], 50), max(r["top1_cos"] for r in pos_rows)))
    print("源 chunk 词面覆盖：min=%.3f p10=%.3f p25=%.3f p50=%.3f p75=%.3f max=%.3f"
          % (min(r["cov_src"] for r in pos_rows), pct([r["cov_src"] for r in pos_rows], 10),
             pct([r["cov_src"] for r in pos_rows], 25), pct([r["cov_src"] for r in pos_rows], 50),
             pct([r["cov_src"] for r in pos_rows], 75), max(r["cov_src"] for r in pos_rows)))

    neg_cos = sorted(r["max_cos"] for r in neg_rows)
    neg_cov = sorted(r["max_cov"] for r in neg_rows)
    print("负例全库最大余弦：min=%.3f p50=%.3f p95=%.3f max=%.3f"
          % (neg_cos[0], pct(neg_cos, 50), pct(neg_cos, 95), neg_cos[-1]))
    print("负例全库最大词面覆盖：min=%.3f p50=%.3f p95=%.3f max=%.3f"
          % (neg_cov[0], pct(neg_cov, 50), pct(neg_cov, 95), neg_cov[-1]))
    print("\n负例中最大余弦 >= 0.56 的（会被余弦放行）：")
    for r in sorted(neg_rows, key=lambda x: -x["max_cos"]):
        if r["max_cos"] >= 0.56:
            print("  %s %.3f cov_max=%.3f  %s" % (r["id"], r["max_cos"], r["max_cov"], r["question"]))
    print("负例中最大词面覆盖 >= 0.25 的（会被词面门放行）：")
    for r in sorted(neg_rows, key=lambda x: -x["max_cov"]):
        if r["max_cov"] >= 0.25:
            print("  %s cov_max=%.3f cos_max=%.3f  %s" % (r["id"], r["max_cov"], r["max_cos"], r["question"]))

    print("\n" + "=" * 78)
    print("余弦阈值扫描（词面门关闭）：正例命中 / 负例误放 / 歧义误放")
    for T in (0.42, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68):
        print("  T=%.2f  正例 %3d/%d (%.1f%%)  负例误放 %2d/%d  歧义 %d/%d"
              % (T, hit_at(T, float("inf")), n_pos, 100 * hit_at(T, float("inf")) / n_pos,
                 false_accept(neg_rows, T, float("inf")), len(neg_rows),
                 false_accept(amb_rows, T, float("inf")), len(amb_rows)))

    print("\n" + "=" * 78)
    print("词面阈值扫描（余弦固定 0.56）：正例命中 / 负例误放 / 歧义误放")
    for L in (0.20, 0.22, 0.25, 0.28, 0.30, 0.33, 0.36, 0.40, 0.45):
        print("  L=%.2f  正例 %3d/%d (%.1f%%)  负例误放 %2d/%d  歧义 %d/%d"
              % (L, hit_at(0.56, L), n_pos, 100 * hit_at(0.56, L) / n_pos,
                 false_accept(neg_rows, 0.56, L), len(neg_rows),
                 false_accept(amb_rows, 0.56, L), len(amb_rows)))

    print("\n" + "=" * 78)
    print("现行配置 T=0.56 / L=0.25：")
    print("  正例命中 %d/%d (%.1f%%)；负例误放 %d/%d；歧义误放 %d/%d"
          % (hit_at(0.56, 0.25), n_pos, 100 * hit_at(0.56, 0.25) / n_pos,
             false_accept(neg_rows, 0.56, 0.25), len(neg_rows),
             false_accept(amb_rows, 0.56, 0.25), len(amb_rows)))
    print("正例未命中的原因：")
    for r in pos_rows:
        if not (r["in_topk"] and (r["cos_src"] >= 0.56 or r["cov_src"] >= 0.25)):
            why = []
            if not r["in_topk"]:
                why.append("融合rank=%s(未进top8)" % (r["fused_rank"] or "-"))
            if r["cos_src"] < 0.56 and r["cov_src"] < 0.25:
                why.append("cos=%.3f<0.56 且 cov=%.3f<0.25" % (r["cos_src"], r["cov_src"]))
            elif not r["in_topk"]:
                why.append("cos=%.3f cov=%.3f" % (r["cos_src"], r["cov_src"]))
            print("  %s %s | %s" % (r["id"], r["src"], "; ".join(why)))

    # 联合网格：在正例命中最大、负例误放=0 的条件下
    best = None
    grid = []
    for T in (0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65):
        for L in (0.25, 0.28, 0.30, 0.33, 0.36, 0.40, 0.45, 0.50):
            h = hit_at(T, L)
            fa = false_accept(neg_rows, T, L)
            faa = false_accept(amb_rows, T, L)
            grid.append({"T_cos": T, "T_lex": L, "pos_hit": h, "pos_rate": round(h / n_pos, 4),
                         "neg_false_accept": fa, "amb_false_accept": faa})
            if fa == 0 and (best is None or h > best["pos_hit"] or
                            (h == best["pos_hit"] and L > best["T_lex"])):
                best = grid[-1]
    print("\n网格中负例误放=0 且正例命中最大的最保守配置：", best)
    print("现行配置在网格中：", next((g for g in grid if g["T_cos"] == 0.56 and g["T_lex"] == 0.25), None))

    out = {
        "date": "2026-12-28",
        "dataset": {"positives": n_pos, "negatives": len(neg_rows),
                    "ambiguous": len(amb_rows), "in_top8": in_topk},
        "positive_dist": {
            "cos_src": {"min": min(r["cos_src"] for r in pos_rows),
                        "p10": pct([r["cos_src"] for r in pos_rows], 10),
                        "p50": pct([r["cos_src"] for r in pos_rows], 50),
                        "max": max(r["cos_src"] for r in pos_rows)},
            "cov_src": {"min": min(r["cov_src"] for r in pos_rows),
                        "p10": pct([r["cov_src"] for r in pos_rows], 10),
                        "p50": pct([r["cov_src"] for r in pos_rows], 50),
                        "max": max(r["cov_src"] for r in pos_rows)},
            "top1_cos": {"min": min(r["top1_cos"] for r in pos_rows),
                         "p10": pct([r["top1_cos"] for r in pos_rows], 10),
                         "p50": pct([r["top1_cos"] for r in pos_rows], 50),
                         "max": max(r["top1_cos"] for r in pos_rows)},
        },
        "negative_dist": {
            "max_cos": {"min": neg_cos[0], "p50": pct(neg_cos, 50),
                        "p95": pct(neg_cos, 95), "max": neg_cos[-1]},
            "max_cov": {"min": neg_cov[0], "p50": pct(neg_cov, 50),
                        "p95": pct(neg_cov, 95), "max": neg_cov[-1]},
        },
        "current": {"T_cos": 0.56, "T_lex": 0.25,
                    "pos_hit": hit_at(0.56, 0.25), "pos_rate": round(hit_at(0.56, 0.25) / n_pos, 4),
                    "neg_false_accept": false_accept(neg_rows, 0.56, 0.25),
                    "amb_false_accept": false_accept(amb_rows, 0.56, 0.25)},
        "grid": grid,
        "best_zero_false_accept": best,
        "pos_rows": pos_rows,
        "neg_rows": [{k: v for k, v in r.items() if k != "top8"} for r in neg_rows],
        "amb_rows": [{k: v for k, v in r.items() if k != "top8"} for r in amb_rows],
    }
    out["store_id"] = _active_sid
    _out_path = store_router.out_path_for_store(OUT, _active_sid)
    with open(_out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nWROTE", _out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
