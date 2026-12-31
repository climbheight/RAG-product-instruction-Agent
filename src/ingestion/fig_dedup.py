"""插图哈希去重（正式业务模块，供新向量库构建流水线调用，只读输入图片）。

算法与判据沿用 scripts/dedup_figures.py 的实测标定口径（不改动原脚本与 v1 数据）：
  1. dHash（差分哈希 8×8）汉明距离 ≤ 3；
  2. aHash（均值哈希 8×8）汉明距离 ≤ 2；
  3. 64×64 缩放后逐像素灰度差 >25 的像素占比（pixel_mismatch）≤ 0.002（0.2%）。

为什么哈希之外还要第三道 pixel_mismatch（原脚本实测标定依据）：
  - ETC 设备照真重复：mismatch=0.0000 → 收；
  - 安全带箭头一上一下：mismatch=0.0044 → 拒（方向不同、语义不同）；
  - 侧气帘（整片蓝色高亮）vs 侧气囊（箭头指座椅侧面）：mismatch=0.0403 → 拒。
  只过哈希不过像素关，会把改箭头/换高亮的不同功能图误判成重复。

本模块只计算映射，不删除/修改任何 v1 文件；是否剔除由建库流水线决定。
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image

DEFAULT_DHASH_MAX = 3
DEFAULT_AHASH_MAX = 2
DEFAULT_MISMATCH_MAX = 0.002


def dhash(path: str, size: int = 8) -> np.ndarray | None:
    try:
        im = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    except Exception:
        return None
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def ahash(path: str, size: int = 8) -> np.ndarray | None:
    try:
        im = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    except Exception:
        return None
    a = np.asarray(im, dtype=np.float32)
    return (a > a.mean()).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def pixel_mismatch(path_a: str, path_b: str, size: int = 64, tol: int = 25) -> float:
    try:
        a = Image.open(path_a).convert("L").resize((size, size), Image.LANCZOS)
        b = Image.open(path_b).convert("L").resize((size, size), Image.LANCZOS)
    except Exception:
        return 1.0
    aa = np.asarray(a, dtype=np.int16)
    bb = np.asarray(b, dtype=np.int16)
    return float((np.abs(aa - bb) > tol).mean())


def compute_duplicate_map(
    items: Iterable[tuple[str, str]],
    *,
    dhash_max: int = DEFAULT_DHASH_MAX,
    ahash_max: int = DEFAULT_AHASH_MAX,
    mismatch_max: float = DEFAULT_MISMATCH_MAX,
) -> tuple[dict[str, str], list[list[str]]]:
    """计算重复图映射。

    参数 items: [(figure_id, 图片绝对路径), ...]
    返回 (dup_of, groups)：
      - dup_of: {被去重的重复 figure_id: 代表 figure_id}（不含代表自身）；
      - groups: 大小 >1 的重复组（每组按 [(page 无关), figure_id] 字典序最小者为代表——
        figure_id 形如 <doc_id>_pXXX_fXX，字典序最小即同文档页码靠前的那张）。
    """
    # 过滤在同一 doc 内的重复 / 跨 doc 近似重复；统一按 (figure_id) 全局聚类
    # 为避免跨产品共用占位图被误判（跨产品图通常内容确实相同，但保留各产品自己的代表更安全），
    # 只在**同一 doc_id** 内合并重复图：key 用 figure_id 本身，doc_id 从元组路径外推？
    # items 传入时保证 figure_id 前缀即 doc_id（schema 约定 figure_id = f"{doc_id}_p..."）。
    hashes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    paths: dict[str, str] = {}
    for fid, p in items:
        dh = dhash(p)
        ah = ahash(p)
        if dh is not None and ah is not None:
            hashes[fid] = (dh, ah)
            paths[fid] = p

    parent = {fid: fid for fid in hashes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    ids = sorted(hashes.keys())
    # 按 (前缀 doc 部分, id) 只与同前缀比较：绝大多数重复同文档，同时保留跨文档完全不合并的保守性
    # doc_id 提取：去掉末尾 _pXXX_fXX 或 _pXXX_rXX / _pXXX_scan
    import re
    doc_of = {fid: re.sub(r"_p\d+_(f\d+|r\d+|scan)$", "", fid) for fid in ids}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if doc_of.get(a) != doc_of.get(b):
                continue
            if hamming(hashes[a][0], hashes[b][0]) > dhash_max:
                continue
            if hamming(hashes[a][1], hashes[b][1]) > ahash_max:
                continue
            if pixel_mismatch(paths[a], paths[b]) > mismatch_max:
                continue
            union(a, b)

    buckets: dict[str, list[str]] = {}
    for fid in ids:
        buckets.setdefault(find(fid), []).append(fid)

    dup_of: dict[str, str] = {}
    groups: list[list[str]] = []
    for members in buckets.values():
        if len(members) <= 1:
            continue
        members.sort()      # 字典序最小（即同文档页码/序号最靠前）为代表
        rep = members[0]
        groups.append(members)
        for m in members[1:]:
            dup_of[m] = rep
    return dup_of, groups
