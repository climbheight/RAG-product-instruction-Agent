"""混合检索离线 A/B 评测（只读向量库，不调 LLM）。

目的：在不跑模型的前提下，比较「词面打分方式 × 融合权重 × 候选池」对检索层的影响，
给 src/retrieval 的改动提供前后对比数字。所有变体共用同一份向量余弦与同一份词面索引，
只换「词面候选怎么排」和「两路怎么融合」。

数据集（configs/）：
- eval_questions.json  20 题（16 操作题带 doc_filter + 2 无关 + 1 空 + 1 歧义）
- eval_human.json      64 正例（带 doc_filter）+ 14 负例（全库）
- eval_expanded.json   127 正例（带 doc_filter）+ 30 负例 + 10 歧义（全库）

指标（正例，在 doc_filter 内检索，k=8）：
- top1_doc   top-1 块所属文档 == expected_doc_id
- recall@8   top-8 里存在一个块逐字包含全部 must_contain
- mrr        第一个锚点块名次的倒数（没召回记 0）
- gate_pass  top-8 里至少一块过双条件门控（cos>=0.56 or coverage>=0.25），否则整题走兜底
指标（负例，全库检索）：
- false_accept  top-8 里至少一块过门控（越低越好；这是「门控误放」的检索层代理，不含模型行为）

变体：
- cov_rrf            现行：词面按二值覆盖排序，等权 RRF
- bm25_rrf           词面按二元组 BM25 排序，等权 RRF
- bm25_wrrf_a{α}     向量权重 α、词面权重 1-α 的加权 RRF（门控仍用 coverage）

用法：
  .venv/Scripts/python.exe -X utf8 scripts/eval_retrieval_ab.py [--store v1-legacy] [--pool 20 40] [--alpha 0.3 0.5 0.7]
输出：docs/retrieval-ab.json + 终端表格
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from src.retrieval.lexical import LexicalIndex, bigrams  # noqa: E402


def nw(s: str) -> str:
    """与 scripts/run_human_eval.py 同口径：去全部空白 + 小写，再判锚点是否逐字命中。"""
    return re.sub(r"\s+", "", s or "").lower()


MIN_COS = 0.56
MIN_LEX = 0.25
RRF_K = 60
K = 8
BM25_K1 = 1.5
BM25_B = 0.75


# ---------------- BM25（二元组） ----------------

class BM25Index:
    """字符二元组 BM25：TF 饱和 + 文档长度归一，词表与 LexicalIndex 共用。"""

    def __init__(self, docs: list[str]):
        self.n = len(docs)
        self.tfs: list[Counter] = [Counter(bigrams(t)) for t in docs]
        self.len = np.array([sum(tf.values()) for tf in self.tfs], dtype=np.float32)
        self.avg = float(self.len.mean()) if self.n else 1.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log((self.n - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}
        postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self.tfs):
            for t in tf:
                postings.setdefault(t, []).append(i)
        self.postings = {t: np.asarray(v, dtype=np.int32) for t, v in postings.items()}

    def score(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for t in dict.fromkeys(bigrams(query)):
            idx = self.postings.get(t)
            if idx is None or not len(idx):
                continue
            idf = self.idf.get(t, 0.0)
            tf = np.fromiter((self.tfs[i][t] for i in idx), dtype=np.float32, count=len(idx))
            norm = 1.0 - BM25_B + BM25_B * self.len[idx] / (self.avg + 1e-9)
            out[idx] += idf * tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * norm)
        return out


# ---------------- 数据集 ----------------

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


# ---------------- 融合 ----------------

def _minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)


def _zscore(v: np.ndarray) -> np.ndarray:
    sd = float(v.std())
    return (v - float(v.mean())) / sd if sd > 1e-9 else np.zeros_like(v)


def fuse(cos: np.ndarray, lex: np.ndarray, mask: np.ndarray, pool: int,
         w_vec: float = 1.0, w_lex: float = 1.0, mode: str = "rrf") -> list[int]:
    """mode=rrf：两路各取 top-pool 做加权 RRF。
    mode=score：范围内余弦与 BM25 各自 min-max 归一后凸组合（不再依赖名次）。
    mode=zscore：范围内各自 z-score 归一后凸组合（单路极端强不会被压缩）。
    mode=max：取两路归一分的最大值（任一路强即入选）。"""
    idx_pool = np.where(mask)[0]
    if not len(idx_pool):
        return []
    if mode != "rrf":
        norm = _zscore if mode == "zscore" else _minmax
        cn = np.zeros_like(cos)
        ln = np.zeros_like(lex)
        cn[idx_pool] = norm(cos[idx_pool])
        ln[idx_pool] = norm(lex[idx_pool])
        fused = np.maximum(cn, ln) if mode == "max" else w_vec * cn + w_lex * ln
        order_all = sorted(idx_pool.tolist(), key=lambda i: (-float(fused[i]), i))
        if mode.startswith("seat"):
            # 保证席：融合排序取 top-k 后，向量 top-n / 词面 top-n 未入选的补到末尾
            n = int(mode[4:])
            top = order_all[:K]
            forced = [int(i) for i in idx_pool[np.argsort(-cos[idx_pool], kind="stable")[:n]]]
            forced += [int(i) for i in idx_pool[np.argsort(-lex[idx_pool], kind="stable")[:n]]]
            for f in dict.fromkeys(forced):
                if f in top:
                    continue
                victim = next((i for i in reversed(top) if i not in forced), None)
                if victim is not None:
                    top[top.index(victim)] = f
            return top
        return order_all[:K]
    vo = idx_pool[np.argsort(-cos[idx_pool], kind="stable")[:pool]]
    lo = idx_pool[np.argsort(-lex[idx_pool], kind="stable")[:pool]]
    fused: dict[int, float] = {}
    for r, i in enumerate(vo):
        fused[int(i)] = fused.get(int(i), 0.0) + w_vec / (RRF_K + r + 1)
    for r, i in enumerate(lo):
        fused[int(i)] = fused.get(int(i), 0.0) + w_lex / (RRF_K + r + 1)
    return [i for i, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))][:K]


class Variants:
    """所有问题预先算好 cos / coverage / bm25，各变体只做融合。"""

    def __init__(self, embedder, E, metas, docs, lex: LexicalIndex, bm25: BM25Index):
        self.E, self.metas, self.docs = E, metas, docs
        self.doc_ids = [m["doc_id"] for m in metas]
        self.docs_nw = [nw(t) for t in docs]
        self.lex, self.bm25 = lex, bm25
        self.cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.embedder = embedder
        self.misses: list[dict] = []

    def _get(self, q: str):
        if q not in self.cache:
            qv = self.embedder.embed_query(q)
            qv = qv / (np.linalg.norm(qv) + 1e-9)
            self.cache[q] = (self.E @ qv, self.lex.coverage(q), self.bm25.score(q))
        return self.cache[q]

    def _has_anchor(self, i: int, anchors: list[str]) -> bool:
        t = self.docs_nw[i]
        return all(nw(a) in t for a in anchors)

    def run(self, subset_pos: list[dict], subset_neg: list[dict], *, rank: str,
            pool: int, a_vec: float, mode: str = "rrf",
            record_misses: bool = False) -> dict:
        top1 = rec = gate = 0
        mrr = 0.0
        if record_misses:
            self.misses = []
        for c in subset_pos:
            cos, cv, lx = self._get(c["q"])
            lex_rank = cv if rank == "cov" else lx
            if c.get("filter"):
                allowed = set(c["filter"])
                mask = np.array([d in allowed for d in self.doc_ids])
            else:
                mask = np.ones(len(self.metas), bool)
            order = fuse(cos, lex_rank, mask, pool, a_vec, 1.0 - a_vec, mode)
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
                self.misses.append(self._diagnose(c, cos, cv, lx, mask))
            if any(cos[i] >= MIN_COS or cv[i] >= MIN_LEX for i in order):
                gate += 1
        n = max(1, len(subset_pos))
        fa = 0
        for c in subset_neg:
            cos, cv, lx = self._get(c["q"])
            order = fuse(cos, cv if rank == "cov" else lx, np.ones(len(self.metas), bool),
                         pool, a_vec, 1.0 - a_vec, mode)
            if any(cos[i] >= MIN_COS or cv[i] >= MIN_LEX for i in order):
                fa += 1
        return {"top1_doc": round(top1 / n, 4), "recall@8": round(rec / n, 4),
                "mrr": round(mrr / n, 4), "gate_pass": round(gate / n, 4),
                "false_accept": round(fa / max(1, len(subset_neg)), 4),
                "n_pos": len(subset_pos), "n_neg": len(subset_neg)}

    def _diagnose(self, c: dict, cos, cv, lx, mask) -> dict:
        """漏召回诊断：锚点块在过滤范围内按余弦 / 词面各排第几，带多少分。"""
        cand = np.where(mask)[0]
        anchors = [i for i in cand if self._has_anchor(i, c["anchors"])]
        if not anchors:
            return {"id": c["id"], "q": c["q"][:28], "doc": c["doc"], "anchor_in_store": False}
        v_rank = sorted(cand, key=lambda i: -cos[i])
        l_rank = sorted(cand, key=lambda i: -lx[i])
        best = min(anchors, key=lambda i: v_rank.index(i))
        return {"id": c["id"], "q": c["q"][:28], "doc": c["doc"], "anchor_in_store": True,
                "n_anchor_chunks": len(anchors), "vec_rank": v_rank.index(best) + 1,
                "bm25_rank": l_rank.index(best) + 1, "cos": round(float(cos[best]), 3),
                "cov": round(float(cv[best]), 3), "pool_size": int(mask.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=None)
    ap.add_argument("--pool", nargs="*", type=int, default=[20, 40])
    ap.add_argument("--alpha", nargs="*", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--debug", action="store_true", help="打印指定变体的逐条漏召回诊断")
    ap.add_argument("--debug-mode", default="score",
                    choices=["rrf", "score", "zscore", "max", "seat2", "seat3"])
    ap.add_argument("--debug-a", type=float, default=0.4)
    args = ap.parse_args()

    from src.retrieval import store_router
    sid = args.store or store_router.pop_store_id_arg() or store_router.resolve_active_store_id()
    idx = store_router.get_index(sid)
    col = idx.client.get_collection("manual_chunks")
    got = col.get(include=["embeddings", "documents", "metadatas"])
    ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
    E = np.asarray(got["embeddings"], dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    lex = LexicalIndex(ids, docs)
    bm25 = BM25Index(docs)
    pos, neg = build_sets()
    V = Variants(idx.embedder, E, metas, docs, lex, bm25)
    print(f"store={sid}  chunks={len(ids)}  正例={len(pos)}  负例={len(neg)}  (k={K}, rrf_k={RRF_K}, "
          f"bm25 k1={BM25_K1} b={BM25_B})")
    t0 = time.time()

    specs = []
    for pool in args.pool:
        specs.append((f"cov_rrf/pool{pool}", dict(rank="cov", pool=pool, a_vec=0.5)))
        specs.append((f"bm25_rrf/pool{pool}", dict(rank="bm25", pool=pool, a_vec=0.5)))
        for a in args.alpha:
            specs.append((f"bm25_wrrf_a{a}/pool{pool}", dict(rank="bm25", pool=pool, a_vec=a)))
        if pool == args.pool[0]:
            for a in args.alpha:
                specs.append((f"bm25_score_a{a}", dict(rank="bm25", pool=pool, a_vec=a, mode="score")))
                specs.append((f"bm25_zscore_a{a}", dict(rank="bm25", pool=pool, a_vec=a, mode="zscore")))
            specs.append(("bm25_max", dict(rank="bm25", pool=pool, a_vec=0.5, mode="max")))
            specs.append(("bm25_seat2_a0.4", dict(rank="bm25", pool=pool, a_vec=0.4, mode="seat2")))
            specs.append(("bm25_seat3_a0.4", dict(rank="bm25", pool=pool, a_vec=0.4, mode="seat3")))
    overall = {name: V.run(pos, neg, **kw) for name, kw in specs}
    # 预热后再分数据集（embedding 已缓存）
    sets = ["20题集", "64人味", "127扩充"]
    by_set = {}
    for name, kw in specs:
        by_set[name] = {s: V.run([c for c in pos if c["set"] == s],
                                 [c for c in neg if c["set"] == s], **kw) for s in sets}
    elapsed = time.time() - t0

    print()
    print("%-26s %8s %9s %7s %9s %10s" % ("变体", "top1文档", "recall@8", "mrr", "门控放行", "负例误放"))
    for name, v in overall.items():
        print("%-26s %8.4f %9.4f %7.4f %9.4f %10.4f" % (
            name, v["top1_doc"], v["recall@8"], v["mrr"], v["gate_pass"], v["false_accept"]))
    print()
    print("分数据集（recall@8 / top1 / 负例误放）：")
    print("%-26s %-22s %-22s %-22s" % ("变体", "20题集(16+2)", "64人味(64+14)", "127扩充(127+30)"))
    for name in overall:
        row = by_set[name]
        print("%-26s %-22s %-22s %-22s" % (
            name,
            "%.3f / %.3f / %.2f" % (row["20题集"]["recall@8"], row["20题集"]["top1_doc"], row["20题集"]["false_accept"]),
            "%.3f / %.3f / %.2f" % (row["64人味"]["recall@8"], row["64人味"]["top1_doc"], row["64人味"]["false_accept"]),
            "%.3f / %.3f / %.2f" % (row["127扩充"]["recall@8"], row["127扩充"]["top1_doc"], row["127扩充"]["false_accept"])))
    print(f"\n耗时 {elapsed:.1f}s（含 {len(V.cache)} 次查询嵌入）")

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

    out_path = os.path.join(ROOT, "docs", "retrieval-ab.json")
    payload = {"store": sid, "chunks": len(ids), "k": K, "rrf_k": RRF_K,
               "min_cos": MIN_COS, "min_lex": MIN_LEX, "bm25": {"k1": BM25_K1, "b": BM25_B},
               "elapsed_sec": round(elapsed, 1), "overall": overall, "by_dataset": by_set}
    if args.debug:
        payload[f"misses_{args.debug_mode}_a{args.debug_a}"] = V.misses
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("已写入", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
