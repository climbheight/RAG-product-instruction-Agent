"""混合检索离线 A/B 评测（只读向量库，不调 LLM）。

目的：在不跑模型的前提下，比较「词面打分方式 × 融合权重 × 候选池」对检索层的影响，
给 src/retrieval 的改动提供前后对比数字。

生产同口径约束：
- 词面 coverage / BM25 直接用 `src.retrieval.lexical.LexicalIndex`，不再在本脚本复制实现；
- mode="score" / mode="rrf" 直接调用 `src.retrieval.fusion` 的 `fused_scores` / `rrf_fuse` /
  `top_k`，与 `DualIndex.search_chunks_hybrid` 完全一致；
- 余弦为 L2 归一化向量矩阵精确内积 E @ qv（生产 score 模式同样用该矩阵，非 ANN 近似）。
- 门控：cos>=min_chunk_score or coverage>=min_lexical_coverage（阈值/top_k 取 configs/agent.json）。

zscore / max / seatN 仅作离线探索对照，不是 `DualIndex.search_chunks_hybrid` 支持的生产模式。

数据集（configs/）：
- eval_questions.json  16 正例（操作题，带 doc_filter）+ 2 无关负例
- eval_human.json      64 正例（带 doc_filter）+ 14 负例（全库）
- eval_expanded.json   127 正例（带 doc_filter）+ 30 负例 + 10 歧义（歧义不计入本表负例）

用法：
  .venv/Scripts/python.exe -X utf8 scripts/eval_retrieval_ab.py [--store v1-legacy]
默认输出：docs/retrieval-ab.json（非 v1 库自动插入 store_id 后缀）；
若自定义了非默认 --alpha/--pool 且未显式 --out，写入 *.partial.json，避免覆盖全量基准。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from src.agent.config import load_config  # noqa: E402
from src.retrieval.fusion import fused_scores, rrf_fuse, top_k  # noqa: E402
from src.retrieval.lexical import BM25_B, BM25_K1, LexicalIndex  # noqa: E402


def nw(s: str) -> str:
    """与 scripts/run_human_eval.py 同口径：去全部空白 + 小写，再判锚点是否逐字命中。"""
    return re.sub(r"\s+", "", s or "").lower()


def load_json(name: str) -> dict:
    with open(os.path.join(ROOT, "configs", name), encoding="utf-8") as f:
        return json.load(f)


def build_sets() -> tuple[list[dict], list[dict]]:
    pos, neg = [], []
    for c in load_json("eval_questions.json")["cases"]:
        q = (c.get("question") or "").strip()
        if c.get("category") == "操作步骤" and q:
            pos.append({"id": c["id"], "q": q, "doc": c["expected_doc_id"],
                        "filter": c.get("doc_filter"), "anchors": c["must_contain"]})
        elif c.get("category") == "无关问题":
            neg.append({"id": c["id"], "q": q, "set": "20题集"})
    h = load_json("eval_human.json")
    for c in h["cases"]:
        pos.append({"id": c["id"], "q": c["question"], "doc": c["expected_doc_id"],
                    "filter": c.get("doc_filter"), "anchors": c["must_contain"], "set": "64人味"})
    for c in h["negatives"]:
        neg.append({"id": c["id"], "q": c["question"], "set": "64人味"})
    e = load_json("eval_expanded.json")
    for c in e["cases"]:
        pos.append({"id": c["id"], "q": c["question"], "doc": c["expected_doc_id"],
                    "filter": c.get("doc_filter"), "anchors": c["must_contain"], "set": "127扩充"})
    for c in e["negatives"]:
        neg.append({"id": c["id"], "q": c["question"], "set": "127扩充"})
    for c in pos:
        c.setdefault("set", "20题集")
    return pos, neg


def _zscore(v: np.ndarray) -> np.ndarray:
    sd = float(v.std())
    return (v - float(v.mean())) / sd if sd > 1e-9 else np.zeros_like(v)


def fuse(cos: np.ndarray, lex: np.ndarray, mask: np.ndarray, pool: int,
         vector_weight: float = 0.5, mode: str = "rrf",
         k: int = 8, rrf_k: int = 60) -> list[int]:
    """返回前 k 个候选下标。score / rrf 走生产函数；zscore / max / seatN 仅离线对照。"""
    idx_pool = np.where(mask)[0]
    if not len(idx_pool) or k <= 0:
        return []
    if mode == "score":
        fused = fused_scores(cos, lex, mask, vector_weight)
        return top_k(fused, mask, k)
    if mode == "rrf":
        vo = sorted(idx_pool.tolist(), key=lambda i: (-float(cos[i]), int(i)))[:pool]
        lo = sorted(idx_pool.tolist(), key=lambda i: (-float(lex[i]), int(i)))[:pool]
        fused = rrf_fuse(vo, lo, len(cos), vector_weight, rrf_k)
        return top_k(fused, mask, k)

    # ---- 以下为离线探索变体，非生产接口 ----
    from src.retrieval.fusion import minmax_normalize
    cn = np.zeros_like(cos)
    ln = np.zeros_like(lex)
    norm = _zscore if mode == "zscore" else minmax_normalize
    cn[idx_pool] = norm(cos[idx_pool])
    ln[idx_pool] = norm(lex[idx_pool])
    fused = np.maximum(cn, ln) if mode == "max" else vector_weight * cn + (1.0 - vector_weight) * ln
    order_all = sorted(idx_pool.tolist(), key=lambda i: (-float(fused[i]), int(i)))
    if mode in ("zscore", "max"):
        return order_all[:k]
    if mode.startswith("seat"):
        n = int(mode[4:])
        top = order_all[:k]
        forced = [int(i) for i in idx_pool[np.argsort(-cos[idx_pool], kind="stable")[:n]]]
        forced += [int(i) for i in idx_pool[np.argsort(-lex[idx_pool], kind="stable")[:n]]]
        for f in dict.fromkeys(forced):
            if f in top:
                continue
            victim = next((i for i in reversed(top) if i not in forced), None)
            if victim is not None:
                top[top.index(victim)] = f
        return top
    raise ValueError(f"未知融合模式: {mode}")


class Variants:
    """所有问题预先算好 cos / coverage / bm25，各变体只做融合。"""

    def __init__(self, embedder, E, metas, docs, lex: LexicalIndex, th):
        self.E, self.metas, self.docs = E, metas, docs
        self.th = th
        self.min_cos = float(th.min_chunk_score)
        self.min_lex = float(th.min_lexical_coverage)
        self.k = int(th.top_k_chunks)
        self.doc_ids = [m["doc_id"] for m in metas]
        self.docs_nw = [nw(t) for t in docs]
        self.lex = lex
        self.cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.embedder = embedder
        self.misses: list[dict] = []

    def _get(self, q: str):
        if q not in self.cache:
            qv = self.embedder.embed_query(q)
            qv = qv / (float(np.linalg.norm(qv)) + 1e-9)
            self.cache[q] = (self.E @ qv, self.lex.coverage(q), self.lex.bm25(q))
        return self.cache[q]

    def _has_anchor(self, i: int, anchors: list[str]) -> bool:
        t = self.docs_nw[i]
        return all(nw(a) in t for a in anchors)

    def _pass_gate(self, i: int, cos, cv) -> bool:
        return bool(cos[i] >= self.min_cos or cv[i] >= self.min_lex)

    def run(self, subset_pos: list[dict], subset_neg: list[dict], *, rank: str,
            pool: int, a_vec: float, mode: str = "rrf",
            record_misses: bool = False) -> dict:
        th = self.th
        top1 = rec = gate = 0
        mrr = 0.0
        if record_misses:
            self.misses = []
        for c in subset_pos:
            cos, cv, bm = self._get(c["q"])
            lex_rank = cv if rank == "cov" else bm
            if c.get("filter"):
                allowed = set(c["filter"])
                mask = np.array([d in allowed for d in self.doc_ids])
            else:
                mask = np.ones(len(self.metas), bool)
            order = fuse(cos, lex_rank, mask, pool, a_vec, mode, self.k, th.rrf_k)
            if order and self.doc_ids[order[0]] == c["doc"]:
                top1 += 1
            hit_rank = 0
            for r, i in enumerate(order, 1):
                if self._has_anchor(i, c["anchors"]):
                    hit_rank = r
                    break
            if hit_rank:
                rec += 1
                mrr += 1.0 / hit_rank
            elif record_misses:
                self.misses.append(self._diagnose(c, cos, cv, bm, mask))
            if any(self._pass_gate(i, cos, cv) for i in order):
                gate += 1
        n = max(1, len(subset_pos))
        fa = 0
        for c in subset_neg:
            cos, cv, bm = self._get(c["q"])
            order = fuse(cos, cv if rank == "cov" else bm, np.ones(len(self.metas), bool),
                         pool, a_vec, mode, self.k, th.rrf_k)
            if any(self._pass_gate(i, cos, cv) for i in order):
                fa += 1
        return {"top1_doc": round(top1 / n, 4), f"recall@{self.k}": round(rec / n, 4),
                "mrr": round(mrr / n, 4), "gate_pass": round(gate / n, 4),
                "false_accept": round(fa / max(1, len(subset_neg)), 4),
                "n_pos": len(subset_pos), "n_neg": len(subset_neg)}

    def _diagnose(self, c: dict, cos, cv, bm, mask) -> dict:
        """漏召回诊断：锚点块在过滤范围内按余弦 / BM25 各排第几，带多少分。"""
        cand = np.where(mask)[0].tolist()
        anchors = [i for i in cand if self._has_anchor(i, c["anchors"])]
        if not anchors:
            return {"id": c["id"], "q": c["q"][:28], "doc": c["doc"], "anchor_in_store": False}
        v_rank = sorted(cand, key=lambda i: (-float(cos[i]), int(i)))
        l_rank = sorted(cand, key=lambda i: (-float(bm[i]), int(i)))
        best = min(anchors, key=lambda i: v_rank.index(i))
        return {"id": c["id"], "q": c["q"][:28], "doc": c["doc"], "anchor_in_store": True,
                "n_anchor_chunks": len(anchors), "vec_rank": v_rank.index(best) + 1,
                "bm25_rank": l_rank.index(best) + 1, "cos": round(float(cos[best]), 3),
                "cov": round(float(cv[best]), 3), "pool_size": int(mask.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", "--store-id", dest="store", default=None)
    ap.add_argument("--pool", nargs="*", type=int, default=[20, 40])
    ap.add_argument("--alpha", nargs="*", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--out", default=None, help="自定义输出 JSON 路径")
    ap.add_argument("--debug", action="store_true", help="打印指定变体的逐条漏召回诊断")
    ap.add_argument("--debug-mode", default="score",
                    choices=["rrf", "score", "zscore", "max", "seat2", "seat3"])
    ap.add_argument("--debug-a", type=float, default=0.5)
    args = ap.parse_args()

    from src.retrieval import store_router
    th = load_config().thresholds
    k = int(th.top_k_chunks)
    rec_key = f"recall@{k}"
    sid = args.store or store_router.resolve_active_store_id()
    idx = store_router.get_index(sid)
    lex = idx._ensure_lexical()
    col = idx.client.get_collection("manual_chunks")
    got = col.get(include=["embeddings", "documents", "metadatas"])
    ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
    E = np.asarray(got["embeddings"], dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    pos, neg = build_sets()
    V = Variants(idx.embedder, E, metas, docs, lex, th)
    print(f"store={sid}  chunks={len(ids)}  正例={len(pos)}  负例={len(neg)}  (k={k}, rrf_k={th.rrf_k}, "
          f"bm25 k1={BM25_K1} b={BM25_B}, min_cos={th.min_chunk_score}, min_lex={th.min_lexical_coverage})")
    t0 = time.time()

    specs = []
    for pool in args.pool:
        specs.append((f"cov_rrf/pool{pool}", dict(rank="cov", pool=pool, a_vec=0.5, mode="rrf")))
        specs.append((f"bm25_rrf/pool{pool}", dict(rank="bm25", pool=pool, a_vec=0.5, mode="rrf")))
        for a in args.alpha:
            specs.append((f"bm25_wrrf_a{a}/pool{pool}",
                          dict(rank="bm25", pool=pool, a_vec=a, mode="rrf")))
        if pool == args.pool[0]:
            for a in args.alpha:
                specs.append((f"bm25_score_a{a}",
                              dict(rank="bm25", pool=pool, a_vec=a, mode="score")))
                specs.append((f"bm25_zscore_a{a}",
                              dict(rank="bm25", pool=pool, a_vec=a, mode="zscore")))
            specs.append(("bm25_max", dict(rank="bm25", pool=pool, a_vec=0.5, mode="max")))
            specs.append(("bm25_seat2_a0.4", dict(rank="bm25", pool=pool, a_vec=0.4, mode="seat2")))
            specs.append(("bm25_seat3_a0.4", dict(rank="bm25", pool=pool, a_vec=0.4, mode="seat3")))
    overall = {name: V.run(pos, neg, **kw) for name, kw in specs}
    sets = ["20题集", "64人味", "127扩充"]
    by_set = {}
    for name, kw in specs:
        by_set[name] = {s: V.run([c for c in pos if c["set"] == s],
                                 [c for c in neg if c["set"] == s], **kw) for s in sets}
    elapsed = time.time() - t0

    print()
    print("%-26s %8s %9s %7s %9s %10s" % ("变体", "top1文档", rec_key, "mrr", "门控放行", "负例误放"))
    for name, v in overall.items():
        print("%-26s %8.4f %9.4f %7.4f %9.4f %10.4f" % (
            name, v["top1_doc"], v[rec_key], v["mrr"], v["gate_pass"], v["false_accept"]))
    print()
    print(f"分数据集（{rec_key} / top1 / 负例误放）：")
    print("%-26s %-22s %-22s %-22s" % ("变体", "20题集(16+2)", "64人味(64+14)", "127扩充(127+30)"))
    for name in overall:
        row = by_set[name]
        print("%-26s %-22s %-22s %-22s" % (
            name,
            "%.3f / %.3f / %.2f" % (row["20题集"][rec_key], row["20题集"]["top1_doc"], row["20题集"]["false_accept"]),
            "%.3f / %.3f / %.2f" % (row["64人味"][rec_key], row["64人味"]["top1_doc"], row["64人味"]["false_accept"]),
            "%.3f / %.3f / %.2f" % (row["127扩充"][rec_key], row["127扩充"]["top1_doc"], row["127扩充"]["false_accept"])))
    print(f"\n耗时 {elapsed:.1f}s（含 {len(V.cache)} 次查询嵌入）")

    prod_mode = th.hybrid_fusion
    prod_a = float(th.hybrid_vector_weight)
    prod_metrics = V.run(pos, neg, rank="bm25", pool=int(th.hybrid_pool),
                         a_vec=prod_a, mode=prod_mode)
    print(f"\n当前生产配置（fusion={prod_mode}, vector_weight={prod_a}）：{prod_metrics}")

    if args.debug:
        V.run(pos, neg, rank="bm25", pool=args.pool[0], a_vec=args.debug_a, mode=args.debug_mode,
              record_misses=True)
        print(f"\n漏召回诊断（bm25 {args.debug_mode} a={args.debug_a}，共 {len(V.misses)} 条）：")
        for m in V.misses:
            if not m["anchor_in_store"]:
                print("  %-5s 库内无块含锚点  %s  %s" % (m["id"], m["doc"], m["q"]))
            else:
                print("  %-5s 向量名次%-4d bm25名次%-4d cos=%.3f cov=%.3f 锚点块%d/范围%d  %s  %s" % (
                    m["id"], m["vec_rank"], m["bm25_rank"], m["cos"], m["cov"],
                    m["n_anchor_chunks"], m["pool_size"], m["doc"], m["q"]))

    if args.out:
        out_path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    else:
        base_out = os.path.join(ROOT, "docs", "retrieval-ab.json")
        out_path = store_router.out_path_for_store(base_out, sid)
        if args.pool != [20, 40] or args.alpha != [0.3, 0.4, 0.5, 0.6, 0.7]:
            stem, ext = os.path.splitext(out_path)
            out_path = stem + ".partial" + ext
            print("非默认扫描范围，为避免覆盖全量基准改写至", out_path)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "store": sid, "chunks": len(ids), "k": k, "rrf_k": int(th.rrf_k),
        "min_cos": float(th.min_chunk_score), "min_lex": float(th.min_lexical_coverage),
        "bm25": {"k1": BM25_K1, "b": BM25_B},
        "production_config": {"hybrid_fusion": prod_mode, "hybrid_vector_weight": prod_a,
                              "top_k_chunks": k},
        "production_default_metrics": prod_metrics,
        "elapsed_sec": round(elapsed, 1), "overall": overall, "by_dataset": by_set,
    }
    if args.debug:
        payload[f"misses_{args.debug_mode}_a{args.debug_a}"] = V.misses
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("已写入", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
