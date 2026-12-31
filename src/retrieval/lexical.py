"""词面索引：字符二元组，两套打分（不依赖 jieba）。

1) coverage(query)  二值 IDF 加权覆盖：查询的每个二元组「在不在」块里，按 IDF 占比求和。
   保留它作门控第二判据（cos >= 0.56 or coverage >= 0.25），阈值标定见
   scripts/calib_threshold.py / docs/chunking-strategy.md §七。
   20 题集 2 道无关题的全库最大覆盖为 0.156 / 0.163（Q17/Q18），低于 0.25；
   但扩充 30 负例（含库外品牌）最大覆盖可达 0.418，不能单靠词面门控拦库外题（§七）。

2) bm25(query)      二元组 BM25：在 coverage 的 IDF 之上加入 TF 饱和（k1）与块长归一（b）。
   用于混合检索的词面候选排序。coverage 是二值的（出现 1 次与 20 次同分，长块短块同分），
   排序时大量并列只能按 chunk_id 破平；BM25 把「该块围绕这个词讲了很多」与「短块精准命中」
   都体现出来。2026-12-31 在 207 正例/46 负例实测：bm25_rrf 的 MRR 为 0.8239，
   BM25 配合分数融合（a=0.5）把 MRR 从 coverage+RRF 的 0.7895 提到 0.8480
   （scripts/eval_retrieval_ab.py → docs/retrieval-ab.json）。

算法依据： Robertson & Spärck Jones, 1976；k1=1.5 / b=0.75 为常用默认值。
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np


_FIG_MARK_RE = re.compile(r"\[\[FIG:[^\]]+\]\]")

BM25_K1 = 1.5
BM25_B = 0.75


def bigrams(text: str) -> list[str]:
    """字符二元组；先剥掉 [[FIG:...]] 占位符，再剔标点/空白。"""
    clean_t = _FIG_MARK_RE.sub("", text or "")
    t = "".join(ch for ch in clean_t if ch.isalnum())
    if len(t) < 2:
        return [t] if t else []
    return [t[i:i + 2] for i in range(len(t) - 1)]


class LexicalIndex:
    """全库词面索引（内存常驻，1833 chunk 约 2MB）。

    coverage(query) -> ndarray[n]：查询的每个二元组在 chunk 中出现的 IDF 权重占比（门控用）。
    bm25(query)     -> ndarray[n]：二元组 BM25 得分（候选排序用）。
    """

    def __init__(self, ids: list[str], docs: list[str]):
        self.ids = list(ids)
        self.n = len(self.ids)
        self.index_of = {cid: i for i, cid in enumerate(self.ids)}
        self.grams = [bigrams(t) for t in docs]
        self.tfs: list[Counter] = [Counter(g) for g in self.grams]
        term_sets = [set(tf.keys()) for tf in self.tfs]
        df = Counter()
        for s in term_sets:
            df.update(s)
        # coverage 的 IDF：log((N+1)/(df+0.5))，未登录词取最大值（视为最稀有）
        self.idf = {t: math.log((self.n + 1) / (c + 0.5)) for t, c in df.items()}
        self.cap = max(self.idf.values(), default=1.0)
        # BM25 的 IDF：log((N-df+0.5)/(df+0.5)+1)，非负，常用项权重平滑下降
        self.bm25_idf = {t: math.log((self.n - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}
        # 倒排：term -> 含该 term 的 chunk 下标数组（查询 O(命中词)）
        postings: dict[str, list[int]] = {}
        for i, s in enumerate(term_sets):
            for t in s:
                postings.setdefault(t, []).append(i)
        self.postings = {t: np.asarray(v, dtype=np.int32) for t, v in postings.items()}
        # 块长（二元组个数）与均值，BM25 长度归一用
        self.doc_len = np.asarray([sum(tf.values()) for tf in self.tfs], dtype=np.float32)
        self.avg_len = float(self.doc_len.mean()) if self.n else 1.0

    def coverage(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        uniq = list(dict.fromkeys(bigrams(query)))
        weights = [(t, self.idf.get(t, self.cap)) for t in uniq]
        total = sum(w for _, w in weights)
        if total <= 0:
            return out
        for t, w in weights:
            idx = self.postings.get(t)
            if idx is not None and len(idx):
                out[idx] += w
        return out / total

    def bm25(self, query: str) -> np.ndarray:
        """二元组 BM25：Σ_t idf(t) · tf·(k1+1) / (tf + k1·(1-b+b·len/avg))。

        查询里重复出现的二元组只算一次（查询侧 TF 不加权，避免长问句把某个词刷高）。
        """
        out = np.zeros(self.n, dtype=np.float32)
        for t in dict.fromkeys(bigrams(query)):
            idx = self.postings.get(t)
            if idx is None or not len(idx):
                continue
            idf = self.bm25_idf.get(t, 0.0)
            tf = np.fromiter((self.tfs[i][t] for i in idx), dtype=np.float32, count=len(idx))
            norm = 1.0 - BM25_B + BM25_B * self.doc_len[idx] / (self.avg_len + 1e-9)
            out[idx] += idf * tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * norm)
        return out
