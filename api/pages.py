"""手册原页渲染：doc_id + 页码 → JPEG 字节。

为什么按需渲染而不是预生成全部页：
  16 份共 1242 页，140dpi JPEG 约 6~9 MB/页? 不，约 180~260 KB/页，
  全量预生成约 250 MB 且建库阶段要多跑几分钟；而实际演示最多点开十几页。
  所以走「首次请求渲染 + 磁盘缓存」，第二次起直接读缓存。

页码约定：全项目（chunks/figure 的 page 字段）都是 **1 起**，这里对外也只收 1 起。
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache

from src.retrieval import store_router

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PDFS = os.path.join(ROOT, "data", "raw_pdfs")
CACHE_DIR = os.path.join(ROOT, "data", "pages_cache")
MANUALS = os.path.join(ROOT, "configs", "manuals.json")

DPI = 140
JPEG_QUALITY = 82

_render_lock = threading.Lock()


@lru_cache(maxsize=1)
def doc_id_to_pdf() -> dict[str, str]:
    """doc_id → PDF 绝对路径。manuals.json 的键是 PDF 文件名。"""
    if not os.path.exists(MANUALS):
        return {}
    with open(MANUALS, encoding="utf-8") as fh:
        manuals = json.load(fh)
    mapping: dict[str, str] = {}
    for pdf_name, meta in manuals.items():
        doc_id = (meta or {}).get("doc_id")
        path = os.path.join(RAW_PDFS, pdf_name)
        if doc_id and os.path.exists(path):
            mapping[doc_id] = path
    return mapping


def has_pdf(doc_id: str) -> bool:
    return doc_id in doc_id_to_pdf()


def page_count(doc_id: str) -> int:
    import pymupdf

    path = doc_id_to_pdf().get(doc_id)
    if not path:
        return 0
    with pymupdf.open(path) as doc:
        return doc.page_count


def render_page(doc_id: str, page: int) -> bytes:
    """渲染第 page 页（1 起）为 JPEG。命中缓存直接返回。"""
    path = doc_id_to_pdf().get(doc_id)
    if not path:
        raise FileNotFoundError("未找到该产品的 PDF：%s" % doc_id)
    if page < 1:
        raise ValueError("页码从 1 开始")

    out_dir = os.path.join(CACHE_DIR, doc_id)
    out_path = os.path.join(out_dir, "p%04d.jpg" % page)
    if os.path.exists(out_path):
        with open(out_path, "rb") as fh:
            return fh.read()

    import pymupdf

    with _render_lock:                      # pymupdf 打开同一文件不保证线程安全
        if os.path.exists(out_path):        # 双检：别的线程刚写完
            with open(out_path, "rb") as fh:
                return fh.read()
        with pymupdf.open(path) as doc:
            if page > doc.page_count:
                raise ValueError("页码超出范围：%d > %d" % (page, doc.page_count))
            pdf_page = doc.load_page(page - 1)
            pix = pdf_page.get_pixmap(dpi=DPI)
            data = pix.tobytes("jpeg", jpg_quality=JPEG_QUALITY)
        os.makedirs(out_dir, exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, out_path)
    return data


def figure_path(doc_id: str, rel: str, source_root: str | None = None) -> str:
    """插图相对路径（含 images 前缀）→ 绝对路径，并防目录穿越。

    多库隔离规则：严格只在调用方给定的 source_root 下解析图片（服务端带 ?store= 时传入该库 source_root）。
    不跨库回退 data/extracted——避免 v2 缺某图时悄悄返回 v1 的不同图片造成串图误导。
    """
    default_root = store_router.LEGACY_SOURCE_ROOT
    root_dir = source_root or default_root
    if not os.path.isabs(root_dir):
        root_dir = os.path.join(ROOT, root_dir)
    base = os.path.abspath(os.path.join(root_dir, doc_id))
    norm_rel = rel.replace("\\", "/")
    target = os.path.abspath(os.path.join(base, norm_rel))
    if not target.startswith(base + os.sep):
        raise ValueError("非法路径")
    return target
