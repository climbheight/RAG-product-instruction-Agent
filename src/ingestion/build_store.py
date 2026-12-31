"""通用向量库构建流水线（供多库路由体系使用，默认绝不触碰 v1 原库）。

支持：
1. 新建任意多个向量库：只要给一个新 --store-id（自动注册到 configs/vectorstores.json），
   所有产物写入该库专属目录：
     <persist_dir>/
       ├── chroma.sqlite3 / ...       Chroma 双集合（manual_chunks / manual_figures）
       ├── parent_index.jsonl         本库父块索引（自包含，切库不串）
       ├── manifest.json              切分参数、图处理统计、source_root、构建时间
       └── extracted/                 本库 source_root（默认 <persist_dir>/extracted）
             ├── <doc_id>/chunks.jsonl / figures.jsonl / parents.jsonl / images/*.png
             ├── <doc_id>/elements.jsonl   清洗后解析元素缓存（便于换参数秒级重建）
             └── index_summary.json
2. 原有库保护：v1-legacy（vectorstore/ 与 data/extracted/）只读。脚本强制调用
   store_router.assert_writable_target()，禁止向 vectorstore/ 或 data/extracted/ 写入。

图片与 VLM 图注来源说明（诚实可审计，不凭空生成）：
- VLM 图注：按 figure_id 从 v1 已落盘的 data/extracted/<doc_id>/figures.jsonl 查找已标注图注，
  并逐张用 pixel_mismatch ≤ 0.002 做像素一致性校验，确认与 v1 确为同一张图后才继承；
  v2 新增图或同 id 但内容不一致的图，vlm_caption 保持空字符串，绝不编造、绝不张冠李戴。
  「无效图块」剔除标记同样只在像素确认是同一张图时才沿用。
- 去重：使用 src/ingestion/fig_dedup.py 的 dHash/aHash/pixel_mismatch 三判据，只在本库内部
  同文档去重，把重复图映射到代表图，chunk/parent 中的占位符与 figure_ids 同步改写，
  保证 chunk.figure_ids 与正文中实际出现的占位符 100% 闭合、且都在 manual_figures 中存在。
- 图片文件：把保留代表图的 png 复制到本库 source_root/<doc_id>/images/，不改动 v1 任何图片。

命令行：
  python -m src.ingestion.build_store --store-id v2-section --reparse --set-default
  # 复用已解析好的 elements 目录快速重建（改切分参数无需重跑 OCR）：
  python -m src.ingestion.build_store --store-id v3-small --reuse-elements var/v2_preview \
      --chunk-min 200 --chunk-max 360 --overlap 50
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import asdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.ingestion.schema import Element, Figure
import dataclasses
_FIG_FIELDS = {f.name for f in dataclasses.fields(Figure)}
from src.ingestion.search_text import (
    build_figure_search_text, clean, strip_fig_marks,
)
from src.retrieval import store_router

MANUALS_JSON = os.path.join(ROOT, "configs", "manuals.json")
V1_EXTRACTED = store_router.LEGACY_SOURCE_ROOT

FIG_MARK_RE = re.compile(r"\[\[FIG:([^\]]+)\]\]")


def _load_manuals() -> dict:
    with open(MANUALS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


def _load_v1_figures(doc_id: str) -> dict[str, dict]:
    p = os.path.join(V1_EXTRACTED, doc_id, "figures.jsonl")
    out: dict[str, dict] = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["figure_id"]] = r
    return out


def _remap_text_figs(text: str, map_fn) -> str:
    """改写文本中的 [[FIG:...]] 占位符（无效图移除、重复图映射到代表图），并去掉相邻重复占位行。"""
    def _sub(m):
        new_id = map_fn(m.group(1))
        return ("[[FIG:%s]]" % new_id) if new_id else ""

    out = FIG_MARK_RE.sub(_sub, text)
    # 清理相邻重复占位符（如两个重复图映射成同一代表图后出现两行相同 [[FIG:x]]）
    lines = out.split("\n")
    clean_lines: list[str] = []
    last_nonblank_was_fig: str | None = None
    for ln in lines:
        s = ln.strip()
        m = re.fullmatch(r"\[\[FIG:([^\]]+)\]\]", s)
        if m:
            if last_nonblank_was_fig == m.group(1):
                continue
            last_nonblank_was_fig = m.group(1)
            clean_lines.append(s)
        else:
            if s:
                last_nonblank_was_fig = None
            clean_lines.append(ln)
    out = "\n".join(clean_lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _fig_ids_from_text(text: str) -> list[str]:
    out: list[str] = []
    for m in FIG_MARK_RE.finditer(text):
        fid = m.group(1)
        if fid not in out:
            out.append(fid)
    return out


def _find_source_png(doc_id: str, fid: str, fig_path_rel: str,
                     search_roots: list[str], allow_v1_fallback: bool = False) -> str | None:
    """按候选根目录顺序找图片 png（内部自动拼 <root>/<doc_id>/<rel>，调用方须传根目录而非 <doc_id> 目录）。

    默认不从 v1 目录取图片实体顶替，确保本库入库图 100% 来自本库解析/归档文件（allow_v1_fallback 仅供显式调试）。
    """
    rel_candidates = [fig_path_rel, f"images/{fid}.png"]
    for root_dir in search_roots:
        for rel in rel_candidates:
            cand = os.path.join(root_dir, doc_id, rel)
            if os.path.isfile(cand):
                return cand
    if allow_v1_fallback:
        for rel in rel_candidates:
            cand = os.path.join(V1_EXTRACTED, doc_id, rel)
            if os.path.isfile(cand):
                return cand
    return None



EMBED_TOKEN_SAFE_LIMIT = 496  # 512 窗口留 16 token 安全余量


def _measure_embed_tokens(chunks: list[dict], tokenizer, max_seq: int = 512) -> dict:
    lens = sorted(len(tokenizer.encode(strip_fig_marks(c["text"]).strip(), add_special_tokens=True))
                  for c in chunks)
    n = len(lens) or 1
    over = sum(1 for x in lens if x > max_seq)
    return {
        "method": "BAAI/bge-small-zh-v1.5 tokenizer.encode(strip_fig_marks(text).strip(), add_special_tokens=True)，与 vectorstore.build 嵌入文本一致",
        "n_chunks": len(lens),
        "max_seq_length": max_seq,
        "max_tokens": lens[-1] if lens else 0,
        "p95_tokens": lens[min(len(lens) - 1, int(len(lens) * 0.95))] if lens else 0,
        "p99_tokens": lens[min(len(lens) - 1, int(len(lens) * 0.99))] if lens else 0,
        "mean_tokens": round(sum(lens) / n, 1) if lens else 0,
        "over_max_seq_count": over,
        "over_max_seq_ratio": round(over / n, 6),
    }


def _enforce_embed_token_budget(chunks: list[dict], parents: list[dict],
                                tokenizer, max_tokens: int = EMBED_TOKEN_SAFE_LIMIT) -> tuple[int, int]:
    """若某子块真实嵌入 token 数超 max_tokens，按行边界二分（两半均保留原 header）。"""
    work = list(chunks)
    split_count = 0
    max_tok = 0

    def _n(tok_text: str) -> int:
        return len(tokenizer.encode(tok_text, add_special_tokens=True))

    for c in work:
        max_tok = max(max_tok, _n(strip_fig_marks(c["text"]).strip()))

    for _round in range(5):
        next_work: list[dict] = []
        changed = False
        for c in work:
            plain = strip_fig_marks(c["text"]).strip()
            if _n(plain) <= max_tokens:
                next_work.append(c)
                continue
            lines = c["text"].split("\n")
            body_lines = lines[1:] if len(lines) > 1 and lines[0].startswith("【") else lines
            header_line = lines[0] if len(lines) > 1 and lines[0].startswith("【") else ""
            if len(body_lines) < 2:
                half = max(1, len(c["text"]) // 2)
                parts_txt = [c["text"][:half], c["text"][half:]]
            else:
                running = 0
                cut = 1
                tot = sum(_n(ln) for ln in body_lines)
                for idx, ln in enumerate(body_lines):
                    running += _n(ln)
                    cut = idx + 1
                    if running >= tot / 2:
                        break
                cut = min(max(1, cut), len(body_lines) - 1)
                p1 = (header_line + "\n" if header_line else "") + "\n".join(body_lines[:cut])
                p2 = (header_line + "\n" if header_line else "") + "\n".join(body_lines[cut:])
                parts_txt = [p1, p2]
            for t in parts_txt:
                if not t.strip():
                    continue
                nc = dict(c)
                nc["text"] = t
                nc["figure_ids"] = FIG_MARK_RE.findall(t)
                nc["char_count"] = len(strip_fig_marks(t).strip())
                next_work.append(nc)
            changed = True
            split_count += 1
        work = next_work
        if not changed:
            break
    for c in work:
        max_tok = max(max_tok, _n(strip_fig_marks(c["text"]).strip()))
    chunks[:] = work
    return split_count, max_tok


def effective_strategy_desc(parent_max: int, h2_flush_threshold: int) -> str:
    """与真实切分参数同步的策略说明，避免注册表/manifest 文案写死数值后与代码脱节。"""
    return (f"语义小节切分：H1硬边界+H2<{h2_flush_threshold}字小节阈值合并（同级显式分隔）+三级标题路径头"
            f"+版面降噪（目录/页眉页脚/图内标签/套话）+图片dHash/aHash像素去重+嵌入430字/496token护栏；"
            f"同H1父块≤{parent_max}字")


def build_store(
    store_id: str,
    *,
    reparse: bool = True,
    reuse_elements_dir: str | None = None,
    persist_dir: str | None = None,
    source_root: str | None = None,
    label: str = "",
    chunk_min: int | None = None,
    chunk_max: int | None = None,
    overlap: int | None = None,
    parent_max: int = 1100,
    h2_flush_threshold: int = 140,
    limit_docs: int = 0,
    set_default: bool = False,
    doc_ids: list[str] | None = None,
) -> dict:
    from src.retrieval import store_router
    from src.retrieval.vectorstore import DualIndex
    from src.ingestion.chunker_v2 import chunk_document_v2
    from src.ingestion.fig_dedup import compute_duplicate_map

    manuals = _load_manuals()
    selected = [(k, v) for k, v in manuals.items()
                if (not doc_ids or v["doc_id"] in doc_ids)]
    if limit_docs and limit_docs > 0:
        selected = selected[:limit_docs]

    # ---- 1. 注册/解析目标规格（未注册的新 store_id 自动注册） ----
    reg = store_router.load_registry()
    is_new_store = store_id not in reg["stores"]
    if is_new_store:
        auto_pdir = persist_dir or os.path.join("vectorstores", store_id)
        auto_sroot = source_root or os.path.join(auto_pdir, "extracted")
        store_router.register_store(
            store_id,
            auto_pdir,
            label=label or f"{store_id}（自定义切分库）",
            source_root=auto_sroot,
            strategy="v2-section-aware",
            strategy_desc="语义小节切分：H1硬边界+H2阈值合并+标题路径头+版面降噪+图哈希去重",
            chunk_min=chunk_min if chunk_min is not None else 240,
            chunk_max=chunk_max if chunk_max is not None else 400,
            overlap=overlap if overlap is not None else 60,
            set_default=set_default,
        )
    elif label or persist_dir or source_root or chunk_min is not None or set_default:
        cur = store_router.get_store_spec(store_id)
        store_router.register_store(
            store_id,
            persist_dir or cur.persist_dir,
            label=label or cur.label,
            source_root=source_root or cur.source_root,
            strategy=cur.strategy,
            strategy_desc=cur.strategy_desc,
            chunk_min=chunk_min if chunk_min is not None else cur.chunk_min,
            chunk_max=chunk_max if chunk_max is not None else cur.chunk_max,
            overlap=overlap if overlap is not None else cur.overlap,
            readonly=cur.readonly,
            set_default=set_default,
        )
    elif set_default:
        store_router.set_default_store(store_id)

    spec = store_router.get_store_spec(store_id)
    # ---- 硬性只读保护：严禁写 v1 原库与 data/extracted ----
    store_router.assert_writable_target(spec.persist_dir)
    if os.path.normcase(os.path.abspath(spec.source_root)) == os.path.normcase(V1_EXTRACTED):
        raise PermissionError("source_root 禁止指向 v1 的 data/extracted（只读），请用本库专属目录。")

    p_min = chunk_min if chunk_min is not None else (spec.chunk_min or 240)
    p_max = chunk_max if chunk_max is not None else (spec.chunk_max or 400)
    p_ov = overlap if overlap is not None else (spec.overlap if spec.overlap is not None else 60)

    os.makedirs(spec.persist_dir, exist_ok=True)
    os.makedirs(spec.source_root, exist_ok=True)

    # 若指定 --reuse-elements-dir，且显式给了相对 ROOT 路径则转换
    if reuse_elements_dir and not os.path.isabs(reuse_elements_dir):
        reuse_elements_dir = os.path.abspath(os.path.join(ROOT, reuse_elements_dir))

    t_all = time.time()
    from src.retrieval.embed import BgeEmbedder, MAX_SEQ_LEN as BGE_MAX_SEQ_LEN
    _emb = BgeEmbedder()
    _emb._ensure()
    bge_tokenizer = _emb._model.tokenizer
    parser_ocr = None
    all_chunks: list[dict] = []
    all_parents: list[dict] = []
    all_kept_figs: list[dict] = []
    per_doc_stats: list[dict] = []

    tot_raw_figs = 0
    tot_invalid_removed = 0
    tot_dup_removed = 0
    tot_caption_inherited = 0
    n_tok_split_total = 0
    doc_max_tokens: list[int] = []

    for pdf_name, meta in selected:
        t_doc = time.time()
        doc_id = meta["doc_id"]
        short_prod = meta["product"]
        doc_title = f"{meta['brand']} {short_prod}"
        doc_out_dir = os.path.join(spec.source_root, doc_id)
        os.makedirs(doc_out_dir, exist_ok=True)
        els_cache_path = os.path.join(doc_out_dir, "elements.jsonl")

        local_png_roots: list[str] = []
        els: list[Element] = []
        figs: list[Figure] = []
        page_reports: list[dict] = []

        # 尝试从缓存元素读取（当不强制重解析时）
        cached_els_file = None
        if not reparse:
            if reuse_elements_dir and os.path.exists(os.path.join(reuse_elements_dir, doc_id, "elements.jsonl")):
                cached_els_file = os.path.join(reuse_elements_dir, doc_id, "elements.jsonl")
            elif os.path.exists(els_cache_path):
                cached_els_file = els_cache_path

        need_parse_figs = True
        if cached_els_file:
            with open(cached_els_file, encoding="utf-8") as fh:
                els = [Element(**json.loads(line)) for line in fh if line.strip()]
            # 图元数据尝试从预览目录 figures.jsonl 读取
            cand_fig_jsonl = None
            if reuse_elements_dir:
                local_png_roots.append(reuse_elements_dir)
                # 若复用来源是某个库的 extracted/ 目录，其原始未去重图 png 归档在同级的 ../raw_images/
                parent_of_reuse = os.path.dirname(os.path.abspath(reuse_elements_dir.rstrip("/\\")))
                raw_root_of_reuse = os.path.join(parent_of_reuse, "raw_images")
                if os.path.isdir(raw_root_of_reuse):
                    local_png_roots.append(raw_root_of_reuse)
                # 原始图元数据优先取 figures_raw.jsonl（未去重未剔无效），避免把去重后 figures.jsonl 当原始抽图统计
                raw_cand = os.path.join(reuse_elements_dir, doc_id, "figures_raw.jsonl")
                plain_cand = os.path.join(reuse_elements_dir, doc_id, "figures.jsonl")
                if os.path.exists(raw_cand):
                    cand_fig_jsonl = raw_cand
                elif os.path.exists(plain_cand):
                    cand_fig_jsonl = plain_cand
            local_png_roots.append(os.path.join(spec.persist_dir, "raw_images"))
            if os.path.exists(os.path.join(doc_out_dir, "figures_raw.jsonl")) and not cand_fig_jsonl:
                cand_fig_jsonl = os.path.join(doc_out_dir, "figures_raw.jsonl")
            if cand_fig_jsonl:
                with open(cand_fig_jsonl, encoding="utf-8") as fh:
                    figs = [Figure(**{k: v for k, v in json.loads(line).items() if k in _FIG_FIELDS}) for line in fh if line.strip()]
                # 若缓存图 png 齐全则无需重解析 PDF 抽图
                missing = [f for f in figs if not _find_source_png(doc_id, f.figure_id, f.path, local_png_roots + [spec.source_root])]
                need_parse_figs = bool(missing)
            rep_file = None
            local_rep = os.path.join(doc_out_dir, "reports.json")
            if os.path.exists(local_rep):
                rep_file = local_rep
            elif reuse_elements_dir and os.path.exists(os.path.join(reuse_elements_dir, doc_id, "reports.json")):
                rep_file = os.path.join(reuse_elements_dir, doc_id, "reports.json")
            if rep_file:
                with open(rep_file, encoding="utf-8") as fh:
                    page_reports = json.load(fh)

        if not cached_els_file or need_parse_figs:
            from src.ingestion.ocr import OcrEngine
            from src.ingestion.parser_v2 import PdfParserV2
            if parser_ocr is None:
                parser_ocr = OcrEngine()
            # 本库解析出的原始图 png 直接归档到本库专属 raw_images/<doc_id>/images/（保留不删，供审计与复用）
            tmp_parse_root = os.path.join(spec.persist_dir, "raw_images")
            tmp_doc_dir = os.path.join(tmp_parse_root, doc_id)
            os.makedirs(tmp_doc_dir, exist_ok=True)
            parser = PdfParserV2(
                doc_id=doc_id, doc_title=doc_title, product=short_prod,
                out_dir=tmp_doc_dir, ocr=parser_ocr,
            )
            els_new, figs_new, reports_new = parser.parse(os.path.join(ROOT, "data", "raw_pdfs", pdf_name))
            if not cached_els_file:
                els = els_new
            figs = figs_new
            page_reports = [asdict(r) for r in reports_new]
            # _find_source_png 内部拼 <root>/<doc_id>/<rel>，故这里传根目录 tmp_parse_root（不能再传含 doc_id 的 tmp_doc_dir！）
            local_png_roots = [tmp_parse_root]

        # 缓存清洗后的元素与原始图元数据（仅本库目录）
        with open(els_cache_path, "w", encoding="utf-8") as fh:
            for e in els:
                fh.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")
        with open(os.path.join(doc_out_dir, "figures_raw.jsonl"), "w", encoding="utf-8") as fh:
            for fg in figs:
                fh.write(json.dumps(fg.to_dict(), ensure_ascii=False) + "\n")
        with open(os.path.join(doc_out_dir, "reports.json"), "w", encoding="utf-8") as fh:
            json.dump(page_reports, fh, ensure_ascii=False, indent=2)

        # ---- 切分 v2 ----
        chunks, parents = chunk_document_v2(
            els, doc_id=doc_id, doc_title=doc_title, product=short_prod,
            min_size=p_min, max_size=p_max, overlap=p_ov,
            parent_max=parent_max, h2_flush_threshold=h2_flush_threshold,
        )

        # ---- 图处理：继承 VLM 图注 / 剔除无效图 / 哈希去重 ----
        from src.ingestion.fig_dedup import pixel_mismatch
        v1_fig_map = _load_v1_figures(doc_id)
        fig_png_map: dict[str, str] = {}
        candidates_for_dedup: list[tuple[str, str]] = []
        fig_objs: dict[str, Figure] = {}
        invalid_ids: set[str] = set()
        n_invalid, n_cap_inh, n_fid_img_mismatch = 0, 0, 0
        n_missing_png = 0
        missing_png_ids: list[str] = []
        fid_mismatch_samples: list[str] = []

        # 先把同 id 的图去重（理论无重复）；继承 v1 图注前必须像素复核「同 fid 确为同一张图」
        for fg in figs:
            fid = fg.figure_id
            v1r = v1_fig_map.get(fid)
            png_abs = _find_source_png(doc_id, fid, fg.path, local_png_roots + [spec.source_root])
            if not png_abs or not os.path.isfile(png_abs):
                # 找不到对应图片实体则不纳入图库（保证入库的图 100% 有文件）
                invalid_ids.add(fid)
                n_missing_png += 1
                missing_png_ids.append(fid)
                continue

            same_as_v1 = False
            if v1r:
                v1_png = os.path.join(V1_EXTRACTED, doc_id, (v1r.get("path") or "").replace("\\", "/"))
                if os.path.isfile(v1_png) and pixel_mismatch(png_abs, v1_png) <= 0.002:
                    same_as_v1 = True
                else:
                    n_fid_img_mismatch += 1
                    if len(fid_mismatch_samples) < 20:
                        fid_mismatch_samples.append(fid)

            cap = (v1r.get("vlm_caption") or "") if (v1r and same_as_v1) else ""
            if cap.startswith("无效图块"):
                # 只有确认与 v1 为同一张图时，才沿用 v1 人工/多模态判定的「无效图块」标记
                invalid_ids.add(fid)
                n_invalid += 1
                continue
            if cap:
                fg.vlm_caption = cap
                n_cap_inh += 1
            else:
                fg.vlm_caption = ""
            # 规范化 path 为相对 images/xxx.png
            fg.path = "images/" + os.path.basename(png_abs)
            fig_png_map[fid] = png_abs
            fig_objs[fid] = fg
            candidates_for_dedup.append((fid, png_abs))

        dup_of, dup_groups = compute_duplicate_map(candidates_for_dedup)
        n_dup = len(dup_of)

        def map_fid(fid: str) -> str | None:
            if fid in invalid_ids:
                return None
            rep = dup_of.get(fid, fid)
            if rep not in fig_objs:
                return None
            return rep

        # 改写 chunk 与 parent 的占位符和 figure_ids（保证占位符与 figure_ids 闭合）
        for c in chunks:
            c["text"] = _remap_text_figs(c["text"], map_fid)
            c["figure_ids"] = _fig_ids_from_text(c["text"])
            c["char_count"] = len(strip_fig_marks(c["text"]).strip())

        for p in parents:
            p["text"] = _remap_text_figs(p["text"], map_fid)
            p["figure_ids"] = _fig_ids_from_text(p["text"])
            p["char_count"] = len(strip_fig_marks(p["text"]))
            # 同步过滤 parent.chunk_ids（若未来有父子调整）
            valid_cids = {c["chunk_id"] for c in chunks}
            p["chunk_ids"] = [cid for cid in p["chunk_ids"] if cid in valid_cids]

        # ---- 真实 BGE tokenizer 硬护栏：确保每个入库块嵌入文本 token 数 ≤ EMBED_TOKEN_SAFE_LIMIT ----
        n_tok_split, max_tok_doc = _enforce_embed_token_budget(chunks, parents, bge_tokenizer)
        n_tok_split_total += n_tok_split
        doc_max_tokens.append(max_tok_doc)
        # 统一重编号 chunk_id 并以 parent_id 反查重建 parent.chunk_ids（杜绝拆块后 id 残留不一致）
        for ci, c in enumerate(chunks, start=1):
            c["chunk_id"] = f"{doc_id}_c{ci:04d}"
            c["char_count"] = len(strip_fig_marks(c["text"]).strip())
            c["est_tokens"] = int(len(strip_fig_marks(c["text"])) * 0.7)
        by_pid: dict[str, list[str]] = {}
        for c in chunks:
            by_pid.setdefault(c["parent_id"], []).append(c["chunk_id"])
        parent_id_set = {p["parent_id"] for p in parents}
        for p in parents:
            p["chunk_ids"] = by_pid.get(p["parent_id"], [])
            assert p["chunk_ids"], f"父块 {p['parent_id']} 没有任何子块"
        assert len(by_pid) == len(parents) and all(pid in parent_id_set for pid in by_pid), "父子引用未闭合"
        assert len({c["chunk_id"] for c in chunks}) == len(chunks), "chunk_id 存在重复"

        # 补充保留图的 nearby_text 与 section（取自本库清洗后的真实原文，不编造）
        kept_figs: list[Figure] = []
        for fid, fg in fig_objs.items():
            if dup_of.get(fid, fid) != fid:
                continue      # 被去重的图不入库
            # nearby_text 清洗套话；若为空或过短，用引用它的 chunk 正文前 100 字补
            nb = clean(fg.nearby_text or "").strip()
            # 确定该图所在 chunk 的小节作为 section
            related = [c for c in chunks if fid in c["figure_ids"]]
            if related:
                fg.section = related[0].get("section") or fg.section or "正文"
                if len(nb) < 8:
                    first_body = strip_fig_marks(related[0]["text"]).split("\n", 1)[-1]
                    nb = clean(first_body).strip()[:100] or nb
            fg.nearby_text = nb[:160]
            fg.search_text = build_figure_search_text(fg)
            # 反向连接：引用该图的 chunk_ids
            fg.chunk_ids = [c["chunk_id"] for c in chunks if fid in c["figure_ids"]]
            fg.embedding_ref = f"manual_figures:{fid}"
            fg_dict = fg.to_dict()
            fg_dict.pop("embedding_ref", None)   # 与 v1 figures.jsonl 字段对齐（embedding_ref 非检索必需）
            kept_figs.append(fg_dict)

            # 复制代表图 png 到本库自包含 source_root/<doc_id>/images/ 下（不覆盖已存在同名文件以外的任何东西）
            dst_dir = os.path.join(doc_out_dir, "images")
            os.makedirs(dst_dir, exist_ok=True)
            dst_png = os.path.join(dst_dir, os.path.basename(fg.path))
            src_png = fig_png_map[fid]
            if os.path.abspath(src_png) != os.path.abspath(dst_png):
                shutil.copy2(src_png, dst_png)

        # 写分文档 jsonl（自包含、可逐条核查）
        with open(os.path.join(doc_out_dir, "chunks.jsonl"), "w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        with open(os.path.join(doc_out_dir, "parents.jsonl"), "w", encoding="utf-8") as fh:
            for p in parents:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        with open(os.path.join(doc_out_dir, "figures.jsonl"), "w", encoding="utf-8") as fh:
            for f in kept_figs:
                fh.write(json.dumps(f, ensure_ascii=False) + "\n")

        all_chunks.extend(chunks)
        all_parents.extend(parents)
        all_kept_figs.extend(kept_figs)
        tot_raw_figs += len(figs)
        tot_invalid_removed += n_invalid + n_missing_png
        tot_dup_removed += n_dup
        tot_caption_inherited += sum(1 for f in kept_figs if (f.get("vlm_caption") or "").strip())

        dstats = {
            "doc_id": doc_id,
            "pages": len(page_reports),
            "chunks": len(chunks),
            "parents": len(parents),
            "figures_extracted": len(figs),
            "invalid_figures_removed": n_invalid + n_missing_png,
            "invalid_caption_figures_removed": n_invalid,
            "missing_png_figures_removed": n_missing_png,
            "missing_png_figure_ids": missing_png_ids,
            "duplicate_figures_removed": n_dup,
            "figures_kept": len(kept_figs),
            "vlm_captions_inherited": sum(1 for f in kept_figs if (f.get("vlm_caption") or "").strip()),
            "vlm_captions_inherited_before_dedup": n_cap_inh,
            "fid_same_id_but_image_diff": n_fid_img_mismatch,
            "fid_image_diff_samples": fid_mismatch_samples,
            "toc_pages_filtered": [r.get("page") for r in page_reports if r.get("page_kind") == "toc"],
            "ocr_pages": sum(1 for r in page_reports if r.get("ocr_used")),
            "elapsed_s": round(time.time() - t_doc, 1),
        }
        # 强制对账恒等式：抽图数 = 入库图 + 重复去重 + (无效标记 + 文件缺失)
        assert len(figs) == len(kept_figs) + n_dup + n_invalid + n_missing_png, (
            f"{doc_id} 图数量对账不平: total={len(figs)} kept={len(kept_figs)} dup={n_dup} inv={n_invalid} miss={n_missing_png}")
        per_doc_stats.append(dstats)
        print(f"[build_store] {doc_id}: chunks={len(chunks)} parents={len(parents)} figs={len(kept_figs)}/{len(figs)} "
              f"(无效剔 {n_invalid}、缺文件 {n_missing_png}、重复去 {n_dup}、入库图注 {dstats['vlm_captions_inherited']}) {dstats['elapsed_s']}s", flush=True)

    # ---- 汇总写父块自包含索引（写 persist_dir/parent_index.jsonl 与 source_root 下一份） ----
    for p_path in (os.path.join(spec.persist_dir, "parent_index.jsonl"),
                   os.path.join(spec.source_root, "parent_index.jsonl")):
        with open(p_path, "w", encoding="utf-8") as fh:
            for p in all_parents:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary_obj = {
        "store_id": store_id,
        "strategy": "v2-section-aware",
        "total": {
            "manuals": len({c['doc_id'] for c in all_chunks}),
            "chunks": len(all_chunks),
            "parents": len(all_parents),
            "figures_extracted_total": tot_raw_figs,
            "invalid_figures_removed": tot_invalid_removed,
            "invalid_caption_figures_removed": sum(d["invalid_caption_figures_removed"] for d in per_doc_stats),
            "missing_png_figures_removed": sum(d["missing_png_figures_removed"] for d in per_doc_stats),
            "duplicate_figures_removed": tot_dup_removed,
            "figures": len(all_kept_figs),
            "chunks_with_figures": sum(1 for c in all_chunks if c["figure_ids"]),
            "vlm_captions_inherited": tot_caption_inherited,
            "toc_pages_filtered": sum(len(d["toc_pages_filtered"]) for d in per_doc_stats),
            "ocr_pages": sum(d["ocr_pages"] for d in per_doc_stats),
        },
        "per_manual": per_doc_stats,
    }
    with open(os.path.join(spec.source_root, "index_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary_obj, fh, ensure_ascii=False, indent=2)

    # 原始图归档目录 raw_images/ 有意保留：便于审计查看去重前原图、以及下次修改切分参数时零重解析离线复用

    # ---- 写 manifest.json（在 build 前先写好 source_root，确保 build/检索读到正确插图根） ----
    manifest_rel_src = store_router.to_rel_path(spec.source_root)
    manifest = {
        "store_id": store_id,
        "label": spec.label,
        "strategy": "v2-section-aware",
        "strategy_desc": effective_strategy_desc(parent_max, h2_flush_threshold),
        "chunk_min": p_min,
        "chunk_max": p_max,
        "overlap": p_ov,
        "parent_max": parent_max,
        "h2_flush_threshold": h2_flush_threshold,
        "source_root": manifest_rel_src,
        "embedder": "BAAI/bge-small-zh-v1.5（项目本地 models/bge-small-zh-v1.5）",
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "build_elapsed_s": round(time.time() - t_all, 1),
        "figure_provenance": {
            "vlm_caption": "按 figure_id 从 v1 data/extracted/<doc_id>/figures.jsonl 查找候选图注，并逐张做像素一致性复核（64x64 缩放灰度差>25像素占比 ≤0.002）确认确为同一张图后才继承；新增图或内容不一致图一律留空，不编造、不错配",
            "invalid_filter": "仅当与 v1 同 fid 且像素一致确认是同一张图时，才沿用 v1 vlm_caption 以『无效图块』开头的剔除标记",
            "dedup_rule": f"同文档内 dHash≤3 且 aHash≤2 且 pixel_mismatch≤0.002 合并为代表图，代表取 figure_id 字典序最小者；chunk/parent 占位符与 figure_ids 同步重写闭合",
        },
        "embed_token_stats": _measure_embed_tokens(all_chunks, bge_tokenizer, BGE_MAX_SEQ_LEN),
        "embed_token_splits_applied": n_tok_split_total,
        "stats": {
            "manual_chunks": len(all_chunks),
            "manual_figures": len(all_kept_figs),
            "parents": len(all_parents),
        },
        "totals": summary_obj["total"],
        "per_doc": per_doc_stats,
    }
    with open(os.path.join(spec.persist_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    # ---- 建 Chroma 双集合（仅写本库 persist_dir） ----
    idx = DualIndex(spec.persist_dir)
    idx.source_root = spec.source_root
    build_res = idx.build(all_chunks, all_kept_figs, reset=True)
    manifest["stats"]["manual_chunks"] = build_res["chunks"]
    manifest["stats"]["manual_figures"] = build_res["figures"]
    manifest["build_elapsed_s"] = round(time.time() - t_all, 1)
    with open(os.path.join(spec.persist_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    # ---- 注册/同步到路由注册表 ----
    store_router.register_store(
        store_id,
        store_router.to_rel_path(spec.persist_dir),
        label=spec.label if not is_new_store else (label or store_id),
        source_root=manifest_rel_src,
        strategy="v2-section-aware",
        strategy_desc=effective_strategy_desc(parent_max, h2_flush_threshold),
        chunk_min=p_min, chunk_max=p_max, overlap=p_ov,
        set_default=set_default,
    )
    print(f"[build_store] DONE store={store_id} chunks={build_res['chunks']} figures={build_res['figures']} "
          f"persist={spec.persist_dir} 用时 {time.time() - t_all:.1f}s default={set_default or store_router.load_registry().get('default')}", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="构建并注册新向量库（保护原有 vectorstore/ 不被修改）")
    ap.add_argument("--store-id", default=None,
                    help="向量库 ID（必填；或设置环境变量 %s；未注册时自动注册，支持任意多个）" % store_router.ENV_BUILD_STORE_KEY)
    ap.add_argument("--persist-dir", default=None, help="Chroma 持久化目录（默认取注册表或 vectorstores/<id>）")
    ap.add_argument("--source-root", default=None, help="插图与 jsonl 根目录（默认 <persist_dir>/extracted）")
    ap.add_argument("--label", default="", help="库显示名称")
    ap.add_argument("--reparse", action="store_true", help="强制重新解析 PDF（默认在有元素缓存时复用）")
    ap.add_argument("--reuse-elements", default=None, metavar="DIR", help="复用指定目录下已有的 <doc_id>/elements.jsonl 缓存（跳过 PDF/OCR）")
    ap.add_argument("--chunk-min", type=int, default=None)
    ap.add_argument("--chunk-max", type=int, default=None)
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument("--parent-max", type=int, default=1100)
    ap.add_argument("--h2-flush-threshold", type=int, default=140)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--set-default", action="store_true", help="建库后设为路由默认库")
    args = ap.parse_args()
    store_id = (args.store_id or os.environ.get(store_router.ENV_BUILD_STORE_KEY, "")).strip()
    if not store_id:
        ap.error("必须通过 --store-id <目标库ID> 指定，或设置环境变量 %s（不再提供写死的默认库）" % store_router.ENV_BUILD_STORE_KEY)

    build_store(
        store_id,
        reparse=args.reparse,
        reuse_elements_dir=args.reuse_elements,
        persist_dir=args.persist_dir,
        source_root=args.source_root,
        label=args.label,
        chunk_min=args.chunk_min,
        chunk_max=args.chunk_max,
        overlap=args.overlap,
        parent_max=args.parent_max,
        h2_flush_threshold=args.h2_flush_threshold,
        limit_docs=args.limit_docs,
        set_default=args.set_default,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
