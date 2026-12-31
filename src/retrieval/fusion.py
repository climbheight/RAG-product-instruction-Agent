"""混合检索两路分数融合（纯函数，不依赖向量库，便于单测）。

两路分数量纲不同：向量路是余弦（0~1），词面路是 BM25（无上界、重尾），
所以不能直接相加，要先在「本次检索的候选范围」内各自做 min-max 归一，再凸组合：

    fused = a * cos_norm + (1 - a) * bm25_norm          a = 向量权重（默认 0.5）

为什么不用 RRF（名次倒数融合）：RRF 只看名次不看分差，在 doc_filter 把候选缩到几十块时，
两路 top-pool 几乎覆盖全部候选，「同时出现在两路」的块天然拿双份分，
单路极强（向量第 2 但词面零重叠 / 词面第 1 但向量第 28）的块反而被挤出 top-k。
2026-12-31 实测（scripts/eval_retrieval_ab.py，207 正例 / 46 负例，v1-legacy）：
    等权 RRF + 二值覆盖   recall@8 0.9662  mrr 0.7895
    等权 RRF + BM25       recall@8 0.9710  mrr 0.8239
    等权分数融合 + BM25   recall@8 0.9807  mrr 0.8480
    a=0.4 分数融合 + BM25 recall@8 0.9855  mrr 0.8515（a 在 0.3~0.5 内均 ≥0.98，取等权为默认）
"""
from __future__ import annotations

import numpy as np


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    """按候选范围内的最小/最大值归一到 0~1；全相同（无区分度）时返回全 0。"""
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values.copy()
    lo, hi = float(values.min()), float(values.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def fused_scores(cos: np.ndarray, lex: np.ndarray, mask: np.ndarray,
                 vector_weight: float = 0.5) -> np.ndarray:
    """返回与候选等长的融合分（mask 之外为 0）。

    cos / lex 与候选等长；mask 为布尔数组标记本次允许的候选（doc_filter 之内）。
    归一化只在 mask 内做，所以 doc_filter 改变会改变归一刻度——这是有意的：
    融合只回答「在当前产品范围内谁更相关」。
    """
    vector_weight = float(vector_weight)
    if not 0.0 <= vector_weight <= 1.0:
        raise ValueError("vector_weight 必须在 [0, 1] 内")
    if len(cos) != len(lex) or len(cos) != len(mask):
        raise ValueError("cos / lex / mask 长度必须一致")
    fused = np.zeros(len(cos), dtype=np.float32)
    idx_pool = np.where(mask)[0]
    if not len(idx_pool):
        return fused
    cn = minmax_normalize(cos[idx_pool])
    ln = minmax_normalize(lex[idx_pool])
    fused[idx_pool] = vector_weight * cn + (1.0 - vector_weight) * ln
    return fused


def top_k(fused: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
    """融合分从高到低的前 k 个候选下标；并列按 chunk 下标升序，保证可复现。"""
    idx_pool = np.where(mask)[0]
    order = sorted(idx_pool.tolist(), key=lambda i: (-float(fused[i]), int(i)))
    return [int(i) for i in order[:k]]


def rrf_fuse(vec_order: list[int], lex_order: list[int], n: int,
             vector_weight: float = 0.5, rrf_k: int = 60) -> np.ndarray:
    """名次倒数融合（保留作对照 / 回退）：每路按名次累加 w / (rrf_k + rank)，返回等长分数。"""
    vector_weight = float(vector_weight)
    if not 0.0 <= vector_weight <= 1.0:
        raise ValueError("vector_weight 必须在 [0, 1] 内")
    if rrf_k <= 0:
        raise ValueError("rrf_k 必须为正整数")
    fused = np.zeros(n, dtype=np.float32)
    for r, i in enumerate(vec_order):
        fused[int(i)] += vector_weight / (rrf_k + r + 1)
    for r, i in enumerate(lex_order):
        fused[int(i)] += (1.0 - vector_weight) / (rrf_k + r + 1)
    return fused
