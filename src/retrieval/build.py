"""从 data/extracted 汇总产物，建立双索引向量库。

用法：
    python -m src.retrieval.build
    python -m src.retrieval.build --persist vectorstore --reset
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .embed import BgeEmbedder
from .vectorstore import DualIndex
from . import store_router

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTRACTED = store_router.LEGACY_SOURCE_ROOT


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def collect() -> tuple[list[dict], list[dict]]:
    """汇总所有 doc 的 chunks 与 figures。

    图片侧会剔除两类：
      1. VLM 标注时判定为「无效图块」的（页眉线残片、二维码、品牌 Logo、
         以及被误判成图的纯文字块）——标注本身就是一次质量审查；
      2. search_text 为空的（没有任何可检索信号，进库只会污染召回）。
    """
    chunks: list[dict] = []
    figures: list[dict] = []
    if not os.path.isdir(EXTRACTED):
        return chunks, figures
    for name in sorted(os.listdir(EXTRACTED)):
        d = os.path.join(EXTRACTED, name)
        if not os.path.isdir(d) or name.startswith("_"):
            continue
        chunks.extend(load_jsonl(os.path.join(d, "chunks.jsonl")))
        for f in load_jsonl(os.path.join(d, "figures.jsonl")):
            cap = (f.get("vlm_caption") or "")
            if cap.startswith("无效图块"):
                continue
            if (f.get("duplicate_of") or "").strip():
                continue                      # 重复图只留代表，避免同一张图占多个召回位
            if not (f.get("search_text") or "").strip():
                continue
            figures.append(f)
    return chunks, figures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="建立文本 + 图片双索引")
    ap.add_argument("--persist", default=store_router.LEGACY_PERSIST_DIR)
    ap.add_argument("--model", default=None, help="覆盖默认 BGE 模型路径")
    ap.add_argument("--no-reset", action="store_true", help="增量追加，不清空旧库")
    ap.add_argument("--allow-overwrite-legacy", action="store_true",
                    help="显式允许覆盖 v1 原向量库 vectorstore/（默认禁止）")
    args = ap.parse_args(argv)

    persist_abs = os.path.abspath(args.persist)
    legacy_vs = os.path.normcase(store_router.LEGACY_PERSIST_DIR)
    if os.path.normcase(persist_abs) == legacy_vs and not args.allow_overwrite_legacy:
        print("拒绝执行：目标目录是 v1-legacy 原向量库 vectorstore/（受保护保留）。如需覆盖须显式加 --allow-overwrite-legacy。")
        print("新建其他切分策略的向量库请用：python -m src.ingestion.build_store --store-id <新库ID> --reparse")
        return 2
    if os.path.normcase(persist_abs) != legacy_vs:
        print("注意：src.retrieval.build 读取的是 v1 data/extracted 切分产物（非 v2 切分）。"
              "将只为新目录写入指向 data/extracted 的 source_root 配置。")

    chunks, figures = collect()
    print("chunks: %d   figures: %d" % (len(chunks), len(figures)))
    if not chunks and not figures:
        print("没有可建库的数据，先跑 python -m src.ingestion.build_index")
        return 1

    with_cap = sum(1 for f in figures if f.get("vlm_caption"))
    print("已标注图片: %d / %d (%.0f%%)"
          % (with_cap, len(figures), 100.0 * with_cap / max(len(figures), 1)))

    embedder = BgeEmbedder(args.model) if args.model else BgeEmbedder()
    print("加载嵌入模型:", embedder.model_name)
    idx = DualIndex(args.persist, embedder)
    os.makedirs(persist_abs, exist_ok=True)
    import datetime
    manifest_path = os.path.join(persist_abs, "manifest.json")
    if os.path.normcase(persist_abs) != legacy_vs or not os.path.isfile(manifest_path):
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump({
                "store_id": "custom-legacy-jsonl",
                "strategy": "v1-sentence-pack",
                "source_root": store_router.to_rel_path(store_router.LEGACY_SOURCE_ROOT),
                "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "note": "由 src.retrieval.build 读取 v1 data/extracted 建立",
            }, mf, ensure_ascii=False, indent=2)
        idx.source_root = store_router.LEGACY_SOURCE_ROOT
    stat = idx.build(chunks, figures, reset=not args.no_reset)
    store_router.invalidate_index_cache(persist_dir=persist_abs)
    print("入库完成:", stat)
    print("库内统计:", idx.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
