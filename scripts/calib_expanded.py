"""在扩充标定集上重标阈值（只读向量库/数据；默认不覆盖已存在的报告）。

输入：configs/eval_expanded.json（正例来自真实 chunk 的生成问句+逐字依据；负例人工编写）
默认输出：
  - docs/calib-expanded.json 不存在或显式 --overwrite：写该路径（非 v1 库经 out_path_for_store 加后缀）
  - 目标已存在且未传 --overwrite：改写 docs/calib-expanded.<fusion>_a<weight>.json，保护 v1 基线文件

判定口径与生产一致（先截 top_k 再过双条件门控）：
  排序：doc_filter 内按 th.hybrid_fusion（默认 score）融合向量余弦与二元组 BM25，
        vector_weight / pool / rrf_k / top_k 取 configs/agent.json（可用 --fusion/--vector-weight 覆盖）
  门控：cos >= T_cos OR lexical_coverage >= T_lex
正例命中 = 源 chunk 在 top_k 内且过门控。
负例误放行 = 全库 top_k 内存在过门控的 chunk。

用法：
  .venv/Scripts/python.exe -X utf8 scripts/calib_expanded.py [--fusion score --vector-weight 0.5] [--out PATH] [--overwrite]
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from src.agent.config import load_config
from src.retrieval.fusion import fused_scores, rrf_fuse

EVAL = os.path.join(ROOT, "configs", "eval_expanded.json")
OUT = os.path.join(ROOT, "docs", "calib-expanded.json")


def pct(a, q):
    return float(np.percentile(np.asarray(a, dtype=np.float64), q))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-id", default=None)
    ap.add_argument("--fusion", choices=["score", "rrf"], default=None)
    ap.add_argument("--vector-weight", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="允许覆盖已存在的目标 JSON（docs/calib-expanded.json 为 v1 基线，慎用）")
    args = ap.parse_args()

    th = load_config().thresholds
    fusion = args.fusion or th.hybrid_fusion
    vector_weight = float(th.hybrid_vector_weight if args.vector_weight is None else args.vector_weight)
    pool_size = int(th.hybrid_pool)
    rrf_k = int(th.rrf_k)
    top_k_n = int(th.top_k_chunks)
    t_cos0, t_lex0 = float(th.min_chunk_score), float(th.min_lexical_coverage)

    with open(EVAL, encoding="utf-8") as fh:
        data = json.load(fh)
    pos = data["cases"]
    neg = data["negatives"]
    amb = data.get("ambiguous", [])

    from src.retrieval import store_router
    _sid = args.store_id
    idx = store_router.get_index(_sid)
    _active_sid = _sid or store_router.resolve_active_store_id()
    lex, E, doc_arr, _, _ = idx._ensure_hybrid_cache()
    ids = lex.ids
    index_of = lex.index_of

    def query_vectors(q):
        qv = np.asarray(idx.embedder.embed_query(q), dtype=np.float32)
        qv = qv / (float(np.linalg.norm(qv)) + 1e-9)
        return E @ qv, lex.coverage(q), lex.bm25(q)

    def fuse(cos, bm, doc_filter):
        mask = np.isin(doc_arr, list(doc_filter)) if doc_filter else np.ones(len(ids), dtype=bool)
        pool = np.where(mask)[0]
        if not len(pool):
            return pool, [], [], []
        vo = sorted(pool.tolist(), key=lambda i: (-float(cos[i]), int(i)))
        lo = sorted(pool.tolist(), key=lambda i: (-float(bm[i]), int(i)))
        if fusion == "rrf":
            fused = rrf_fuse(vo[:pool_size], lo[:pool_size], len(ids), vector_weight, rrf_k)
        else:
            fused = fused_scores(cos, bm, mask, vector_weight)
        order = sorted(pool.tolist(), key=lambda i: (-float(fused[i]), int(i)))
        return pool, vo, lo, order

    pos_rows = []
    for c in pos:
        cos, cov, bm = query_vectors(c["question"])
        pool, vo, lo, order = fuse(cos, bm, c["doc_filter"])
        src = index_of[c["source_chunk"]]
        vr = vo.index(src) + 1 if src in vo else 0
        lr = lo.index(src) + 1 if src in lo else 0
        fr = order.index(src) + 1 if src in order else 0
        pos_rows.append({
            "id": c["id"], "doc": c["expected_doc_id"], "src": c["source_chunk"],
            "cos_src": round(float(cos[src]), 4), "cov_src": round(float(cov[src]), 4),
            "bm25_src": round(float(bm[src]), 4),
            "vec_rank": vr, "lex_rank": lr, "fused_rank": fr,
            "in_topk": 0 < fr <= top_k_n,
            "top1_cos": round(float(cos[pool].max()), 4),
            "top1_is_src": bool(vo and vo[0] == src),
        })

    def eval_neg(items):
        rows = []
        for c in items:
            cos, cov, bm = query_vectors(c["question"])
            _, _, _, order = fuse(cos, bm, None)
            top = order[:top_k_n]
            top1 = int(np.argmax(cos)) if len(cos) else 0
            rows.append({
                "id": c["id"], "category": c["category"], "question": c["question"],
                "max_cos": round(float(cos[top1]), 4) if len(cos) else 0.0,
                "max_cov": round(float(cov.max()), 4) if len(cov) else 0.0,
                "topk": [(ids[i], round(float(cos[i]), 4), round(float(cov[i]), 4)) for i in top],
            })
        return rows

    neg_rows = eval_neg(neg)
    amb_rows = eval_neg(amb)

    def hit_at(T, L):
        return sum(1 for r in pos_rows if r["in_topk"] and
                   (r["cos_src"] >= T or r["cov_src"] >= L))

    def false_accept(rows, T, L):
        return sum(1 for r in rows if any(c >= T or v >= L for _, c, v in r["topk"]))

    n_pos = len(pos_rows) or 1
    in_topk = sum(r["in_topk"] for r in pos_rows)
    print("检索配置：fusion=%s vector_weight=%.2f top_k=%d pool=%d rrf_k=%d | 门控 T=%.2f L=%.2f"
          % (fusion, vector_weight, top_k_n, pool_size, rrf_k, t_cos0, t_lex0))
    print("=" * 78)
    print("扩充标定集：正例 %d 条 | 负例 %d 条（无关 %d + 库外产品 %d） | 歧义 %d 条"
          % (len(pos_rows), len(neg_rows),
             sum(r["category"] == "无关问题" for r in neg_rows),
             sum(r["category"] == "库外产品" for r in neg_rows), len(amb_rows)))
    print("正例源 chunk 进入融合 top%d：%d / %d (%.1f%%)" % (top_k_n, in_topk, len(pos_rows), 100 * in_topk / n_pos))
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
    print(f"\n负例中最大余弦 >= {t_cos0:.2f} 的（会被余弦放行）：")
    for r in sorted(neg_rows, key=lambda x: -x["max_cos"]):
        if r["max_cos"] >= t_cos0:
            print("  %s %.3f cov_max=%.3f  %s" % (r["id"], r["max_cos"], r["max_cov"], r["question"]))
    print(f"负例中最大词面覆盖 >= {t_lex0:.2f} 的（会被词面门放行）：")
    for r in sorted(neg_rows, key=lambda x: -x["max_cov"]):
        if r["max_cov"] >= t_lex0:
            print("  %s cov_max=%.3f cos_max=%.3f  %s" % (r["id"], r["max_cov"], r["max_cos"], r["question"]))

    print("\n" + "=" * 78)
    print("余弦阈值扫描（词面门关闭）：正例命中 / 负例误放 / 歧义误放")
    for T in (0.42, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68):
        print("  T=%.2f  正例 %3d/%d (%.1f%%)  负例误放 %2d/%d  歧义 %d/%d"
              % (T, hit_at(T, float("inf")), len(pos_rows), 100 * hit_at(T, float("inf")) / n_pos,
                 false_accept(neg_rows, T, float("inf")), len(neg_rows),
                 false_accept(amb_rows, T, float("inf")), len(amb_rows)))

    print("\n" + "=" * 78)
    print(f"词面阈值扫描（余弦固定 {t_cos0:.2f}）：正例命中 / 负例误放 / 歧义误放")
    for L in (0.20, 0.22, 0.25, 0.28, 0.30, 0.33, 0.36, 0.40, 0.45):
        print("  L=%.2f  正例 %3d/%d (%.1f%%)  负例误放 %2d/%d  歧义 %d/%d"
              % (L, hit_at(t_cos0, L), len(pos_rows), 100 * hit_at(t_cos0, L) / n_pos,
                 false_accept(neg_rows, t_cos0, L), len(neg_rows),
                 false_accept(amb_rows, t_cos0, L), len(amb_rows)))

    print("\n" + "=" * 78)
    print(f"现行配置 T={t_cos0:.2f} / L={t_lex0:.2f}：")
    print("  正例命中 %d/%d (%.1f%%)；负例误放 %d/%d；歧义误放 %d/%d"
          % (hit_at(t_cos0, t_lex0), len(pos_rows), 100 * hit_at(t_cos0, t_lex0) / n_pos,
             false_accept(neg_rows, t_cos0, t_lex0), len(neg_rows),
             false_accept(amb_rows, t_cos0, t_lex0), len(amb_rows)))
    print("正例未命中的原因：")
    for r in pos_rows:
        if not (r["in_topk"] and (r["cos_src"] >= t_cos0 or r["cov_src"] >= t_lex0)):
            why = []
            if not r["in_topk"]:
                why.append("融合rank=%s(未进top%d)" % (r["fused_rank"] or "-", top_k_n))
            if r["cos_src"] < t_cos0 and r["cov_src"] < t_lex0:
                why.append("cos=%.3f<%.2f 且 cov=%.3f<%.2f" % (r["cos_src"], t_cos0, r["cov_src"], t_lex0))
            print("  %s %s | %s" % (r["id"], r["src"], "; ".join(why)))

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
    print("现行配置在网格中：", next((g for g in grid if g["T_cos"] == t_cos0 and g["T_lex"] == t_lex0), None))

    if args.out:
        out_path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    else:
        default_path = store_router.out_path_for_store(OUT, _active_sid)
        out_path = default_path
        if os.path.exists(default_path) and not args.overwrite:
            stem, ext = os.path.splitext(default_path)
            out_path = f"{stem}.{fusion}_a{vector_weight:g}{ext}"
            print(f"\n保护已存在的基线文件不覆盖：{default_path}\n本次结果改写至：{out_path}")

    out = {
        "date": datetime.date.today().isoformat(),
        "store_id": _active_sid,
        "fusion": fusion,
        "vector_weight": vector_weight,
        "lexical_metric": "bm25",
        "retrieval_config": {
            "top_k": top_k_n, "hybrid_pool": pool_size, "rrf_k": rrf_k,
            "T_cos": t_cos0, "T_lex": t_lex0,
        },
        "dataset": {"positives": len(pos_rows), "negatives": len(neg_rows),
                    "ambiguous": len(amb_rows), "in_topk": in_topk,
                    "in_top8": in_topk},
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
        "current": {"T_cos": t_cos0, "T_lex": t_lex0,
                    "pos_hit": hit_at(t_cos0, t_lex0), "pos_rate": round(hit_at(t_cos0, t_lex0) / n_pos, 4),
                    "neg_false_accept": false_accept(neg_rows, t_cos0, t_lex0),
                    "amb_false_accept": false_accept(amb_rows, t_cos0, t_lex0)},
        "grid": grid,
        "best_zero_false_accept": best,
        "pos_rows": pos_rows,
        "neg_rows": [{k: v for k, v in r.items() if k != "topk"} for r in neg_rows],
        "amb_rows": [{k: v for k, v in r.items() if k != "topk"} for r in amb_rows],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nWROTE", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
