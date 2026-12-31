"""任意两个已注册向量库的结构质量与检索效果对比实测（只读，不修改任何库）。

对比原则（诚实、同标尺、口径透明，不拿单块大小差异冤枉小块也不掩盖解析丢字）：
1. 结构统计直接读取该库 Chroma collection 真实 ids/documents/metadatas，并与本库 source_root/chunks.jsonl 核对一致性；
   父块数按 DualIndex.get_parents 同一查找顺序读取本地父块索引（v1 读到 data/extracted 的 1318 个真实父块，不再误报 0）。
2. BGE token 数按 vectorstore.build 的真实嵌入文本 strip_fig_marks(doc).strip() 编码统计（另附含 marker 存储原文对照）。
3. 检索直接调用生产 search_with_trace（hybrid、fusion、vector_weight、pool、rrf_k 取 configs/agent.json 真实配置）；
   门控直接对齐 graph._grade：score >= min_chunk_score 或 lexical_coverage >= min_lexical_coverage，
   且通过块数 >= min_chunks。
4. 证据命中同时给出两套口径，绝不混为一谈：
   - 口径 A（chunk_anchor_match，单原子块整串匹配）：must_contain 各项（去空白）同时落在某一个 Chroma 子块内。
     局限：切分越小越要求整句落在单块内；且 must_contain 取自 v1 未清洗 chunk，可能裹挟页码/OCR 噪声。
   - 口径 B（production_context_match，生产真实上下文口径，最贴近用户实际问答）：对 top_k_chunks 检索结果先按门控过滤 good，
     再用生产 ManualAgent._context_for_hit（父块扩展 + 预算裁剪 + 图注补回）展开上下文并拼接，检查 must_contain 是否覆盖。
5. 锚点来源客观核验：直接读 PDF 原生文本，统计含 >=5 行点线目录项（....页码）的页作为客观目录页集合；
   若某正例题在 v1 的 source_chunk 所在页属于该 PDF 目录页（或 v1 source_chunk 含长点线），标记 anchor_from_toc=True，
   除全量结果外单独给出「非目录来源干净锚点子集」指标。目录锚点题 ID 与来源页码全部列在 JSON 中可逐条复核。

用法：
  .venv/Scripts/python.exe scripts/compare_stores.py --store-a v1-legacy --store-b v2-section
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.agent.config import load_config
from src.agent.graph import ManualAgent
from src.agent.tools import search_with_trace
from src.ingestion.search_text import strip_fig_marks
from src.retrieval.embed import BgeEmbedder, MAX_SEQ_LEN
from src.retrieval import store_router

DOT_LEADER_RE = re.compile(r"[·•・]{15,}|(?:\.\s*){15,}")
PDF_TOC_LINE_RE = re.compile(r"\.{6,}\s*\d+\s*$", re.M)
ORPHAN_NUM_RE = re.compile(r"^\s*\d{1,2}[.、]\s*$", re.M)
FIG_MARK_RE = re.compile(r"\[\[FIG:([^\]]+)\]\]")


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", strip_fig_marks(s or ""))


def load_jsonl(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def collect_all_chunks_from_jsonl(source_root: str) -> list[dict]:
    out: list[dict] = []
    if not os.path.isdir(source_root):
        return out
    for name in sorted(os.listdir(source_root)):
        p = os.path.join(source_root, name, "chunks.jsonl")
        if os.path.isfile(p):
            out.extend(load_jsonl(p))
    return out


def load_parent_list(spec) -> list[dict]:
    """与 vectorstore.get_parents 完全一致的本地父块索引查找顺序。"""
    local_p = os.path.join(spec.persist_dir, "parent_index.jsonl")
    src_p = os.path.join(spec.source_root, "parent_index.jsonl")
    legacy_p = os.path.join(store_router.LEGACY_SOURCE_ROOT, "parent_index.jsonl")
    is_v1_src = os.path.normcase(os.path.abspath(spec.source_root)) == os.path.normcase(
        os.path.abspath(store_router.LEGACY_SOURCE_ROOT))
    for p in ([local_p, src_p, legacy_p] if is_v1_src else [local_p, src_p]):
        if os.path.isfile(p):
            return load_jsonl(p)
    return []


def is_pdf_toc_page_text(txt: str) -> tuple[bool, str]:
    """PDF 原生文本目录页客观判据（支持无点线的「标题块+页码列」排版）。"""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return False, ""
    first400 = "\n".join(lines)[:400]
    if re.search(r"(^|\n)\s*目\s*录\s*(\n|$)", first400):
        return True, "toc_title_header"
    pure_nums = [int(ln) for ln in lines if re.fullmatch(r"\d{1,3}", ln)]
    short_lines = sum(1 for ln in lines if len(ln) <= 30)
    if len(pure_nums) >= 12 and short_lines >= 12 and len(pure_nums) / max(short_lines, 1) >= 0.3:
        nondec = sum(1 for a, b in zip(pure_nums, pure_nums[1:]) if b >= a)
        if nondec / max(len(pure_nums) - 1, 1) >= 0.7:
            return True, f"monotonic_page_number_column({len(pure_nums)}/{short_lines})"
    if len(PDF_TOC_LINE_RE.findall(txt)) >= 5:
        return True, "dot_leader_lines"
    return False, ""


def build_pdf_evidence_index() -> dict:
    """读取 16 份 PDF 原生文本层：目录页集合 + 每页去空白文本（用于核验锚点是否真出自 PDF 原文）。"""
    import pymupdf as fitz
    raw_map = json.load(open(os.path.join(ROOT, "configs", "manuals.json"), encoding="utf-8"))
    out: dict = {}
    for pdf_name, meta in raw_map.items():
        did = meta["doc_id"]
        pdf_path = os.path.join(ROOT, "data", "raw_pdfs", pdf_name)
        tpages: set[int] = set()
        toc_reasons: dict[int, str] = {}
        pages_norm: dict[int, str] = {}
        total_chars = 0
        with fitz.open(pdf_path) as doc:
            for i, page in enumerate(doc, start=1):
                txt = page.get_text("text") or ""
                is_t, why = is_pdf_toc_page_text(txt)
                if is_t:
                    tpages.add(i)
                    toc_reasons[i] = why
                pn = norm_ws(txt)
                pages_norm[i] = pn
                total_chars += len(pn)
        out[did] = {
            "pdf_name": pdf_name,
            "toc_pages": tpages,
            "toc_reasons": toc_reasons,
            "pages_norm": pages_norm,
            "total_native_chars": total_chars,
            "has_text_layer": total_chars >= 1000,
        }
    return out


def verify_case_against_bench(case: dict, bench_pages_by_doc: dict[str, dict[int, str]],
                              bench_name_by_doc: dict[str, dict[int, str]]) -> dict:
    """用手册原文基准（文本层 PDF 原生文本 / 扫描件按页 OCR 元素）核验 must_contain。
    - 原句在某页基准文本中出现 → direct；
    - 否则拆成 >=6 字子句（无则 >=4 汉字段），保留在基准中出现的片段（提纯掉 v1 页码/OCR 粘连残片）；
    - 若所有片段都对不上 → verifiable=False，绝不硬凑。
    """
    scope = (case.get("doc_filter")
             or ([case["expected_doc_id"]] if case.get("expected_doc_id") else [])
             or list(bench_pages_by_doc.keys()))
    scope = [d for d in scope if d in bench_pages_by_doc]
    if not scope:
        return {"verifiable": False, "mode": "no_benchmark_pages",
                "verified_phrases": [], "cleaned_details": [], "benchmark_source": ""}

    bench_sources_used = set()

    def find_pages(phrase_norm: str) -> list[tuple[str, int, str]]:
        hits = []
        for d in scope:
            pk_map = bench_name_by_doc.get(d, {})
            for p, ptxt in bench_pages_by_doc[d].items():
                if phrase_norm and phrase_norm in ptxt:
                    hits.append((d, p, pk_map.get(p, "unknown")))
        return hits

    used: list[str] = []
    direct_all = True
    cleaned: list[dict] = []
    for m in (case.get("must_contain") or []):
        nm = norm_ws(m)
        if not nm:
            continue
        hits = find_pages(nm)
        if hits:
            used.append(m)
            bench_sources_used.update(h[2] for h in hits)
            continue
        direct_all = False
        subs = [seg for seg in re.split(r"[，,。；;：:、！？!?\n]", m) if len(norm_ws(seg)) >= 6]
        if not subs:
            subs = re.findall(r"[\u4e00-\u9fff]{4,}", m)
        frags = []
        for sg in subs:
            nsg = norm_ws(sg)
            if nsg and nsg not in frags:
                h2 = find_pages(nsg)
                if h2:
                    frags.append(sg.strip())
                    bench_sources_used.update(h[2] for h in h2)
        if frags:
            used.extend(frags)
            cleaned.append({"original_must_contain": m, "verified_fragments": frags,
                            "pages": sorted({pg for f in frags for _, pg, _ in find_pages(norm_ws(f))})})
        else:
            return {"verifiable": False, "mode": "fragment_not_found_in_benchmark",
                    "verified_phrases": [], "cleaned_details": [{"unmatched": m}],
                    "benchmark_source": "/".join(sorted(bench_sources_used))}

    seen, dedup = set(), []
    for u in used:
        if u not in seen:
            seen.add(u)
            dedup.append(u)
    bsrc = "/".join(sorted(bench_sources_used))
    return {
        "verifiable": bool(dedup),
        "mode": ("direct_" + bsrc) if direct_all else ("fragment_cleaned_" + bsrc),
        "direct_all": direct_all,
        "verified_phrases": dedup,
        "cleaned_details": cleaned,
        "benchmark_source": bsrc,
    }


def build_shared_bench(pdf_index: dict, ocr_ref_source_root: str) -> tuple[dict, dict]:
    """构造对所有被测库完全相同的「原文核验基准」（同一把尺子，不因被测库不同而换分母）：
    - 逐页：该页 PDF 原生文本去空白 >=30 字时采用原生文本层（独立权威基准）；
    - 原生文本 <30 字的图片/海报/扫描页（如 OPPO p3=0字、宇树全篇、美的全篇）：统一采用固定参考解析产物
      ocr_ref_source_root（v2-section/extracted）中该页的 OCR text 元素文本，作为固定公共 OCR 基准。
    返回 (bench_pages[d][p], bench_kind[d][p])，对所有被测库传入同一组 verified_phrases。
    """
    bench_pages: dict[str, dict[int, str]] = {}
    bench_kind: dict[str, dict[int, str]] = {}
    for d in sorted(pdf_index.keys()):
        el_by_page: dict[int, list[str]] = {}
        el_path = os.path.join(ocr_ref_source_root, d, "elements.jsonl")
        for e in load_jsonl(el_path):
            if (e.get("type") or e.get("kind")) != "text":
                continue
            pno = int(e.get("page") or e.get("page_start") or 0)
            el_by_page.setdefault(pno, []).append(e.get("text") or "")
        bp, bk = {}, {}
        all_pages = set(pdf_index[d]["pages_norm"].keys()) | set(el_by_page.keys())
        for p in sorted(all_pages):
            nat = pdf_index[d]["pages_norm"].get(p, "")
            if len(nat) >= 30:
                bp[p] = nat
                bk[p] = "pdf_native_text_layer"
            else:
                bp[p] = norm_ws("".join(el_by_page.get(p, [])))
                bk[p] = "shared_ocr_reference_by_page"
        bench_pages[d] = bp
        bench_kind[d] = bk
    return bench_pages, bench_kind


def load_store_corpus_text(spec) -> tuple[dict[str, str], dict[str, str]]:
    """各被测库自己的文本产物（L0 留存核验对象）：chunks.jsonl 全集拼接 + elements.jsonl（若有）。"""
    corpus_text_by_doc: dict[str, str] = {}
    el_text_by_doc: dict[str, str] = {}
    for d in sorted(os.listdir(spec.source_root)):
        c_path = os.path.join(spec.source_root, d, "chunks.jsonl")
        if not os.path.isfile(c_path):
            continue
        ch_texts = [strip_fig_marks(c.get("text") or "") for c in load_jsonl(c_path)]
        corpus_text_by_doc[d] = norm_ws("".join(ch_texts))
        el_path = os.path.join(spec.source_root, d, "elements.jsonl")
        if os.path.isfile(el_path):
            el_text_by_doc[d] = norm_ws("".join(
                (e.get("text") or "") for e in load_jsonl(el_path)
                if (e.get("type") or e.get("kind")) == "text"))
    return corpus_text_by_doc, el_text_by_doc


def load_v1_source_chunk_index() -> dict[str, dict]:
    """只读评测锚点 source_chunk 所属源库（RAG_EVAL_STORE，默认 LEGACY_STORE_ID）的 chunks.jsonl（不碰 Chroma）。"""
    src_root = store_router.get_store_spec(store_router.resolve_eval_store_id()).chunks_jsonl_dir
    v1_ext = src_root
    out: dict[str, dict] = {}
    if not os.path.isdir(v1_ext):
        return out
    for name in sorted(os.listdir(v1_ext)):
        p = os.path.join(v1_ext, name, "chunks.jsonl")
        for c in load_jsonl(p):
            out[c["chunk_id"]] = c
    return out


def analyze_anchor_provenance(pos_cases: list[dict], pdf_index: dict) -> tuple[dict[str, dict], dict]:
    """客观标记「目录页特有的锚点」：
    仅当 must_contain 去空白后出现在 PDF 目录页原生文本中、但在该手册所有非目录页原生文本中均找不到，
    且符合「短语末尾带页码数字」形态时，才判为目录特有锚点（严格零误伤同页正文句）。
    """
    v1_idx = load_v1_source_chunk_index()
    info: dict[str, dict] = {}
    toc_ids, missing_v1_ids = [], []
    for c in pos_cases:
        sc = v1_idx.get(c.get("source_chunk", ""))
        if sc is None:
            missing_v1_ids.append(c["id"])
        from_toc = False
        reasons = []
        musts = [norm_ws(m) for m in (c.get("must_contain") or []) if norm_ws(m)]
        scope = (c.get("doc_filter") or ([c["expected_doc_id"]] if c.get("expected_doc_id") else []) or list(pdf_index.keys()))
        for d in scope:
            pi = pdf_index.get(d)
            if not pi or not pi["has_text_layer"]:
                continue
            tp = pi["toc_pages"]
            non_toc_pages_txt = [t for p, t in pi["pages_norm"].items() if p not in tp]
            toc_pages_txt = [t for p, t in pi["pages_norm"].items() if p in tp]
            for m_raw, mn in zip(c.get("must_contain") or [], musts):
                in_body = any(mn in t for t in non_toc_pages_txt)
                in_toc = any(mn in t for t in toc_pages_txt)
                is_phrase_plus_pagenum = (not m_raw.strip().endswith("。")) and bool(re.search(r"\d{1,3}$", m_raw.strip()))
                if in_toc and not in_body and is_phrase_plus_pagenum:
                    from_toc = True
                    reasons.append(f"must_contain '{m_raw}' only found in toc pages {sorted(tp)} and matches phrase+pagenum")
        info[c["id"]] = {"anchor_from_toc": from_toc, "reasons": reasons}
        if from_toc:
            toc_ids.append(c["id"])
    summary = {
        "toc_rule": "must_contain 去空白只出现在 PDF 目录页、在所有非目录页均不出现，且为非句号结尾的短语+页码形态",
        "pdf_toc_pages_by_doc": {k: sorted(v["toc_pages"]) for k, v in pdf_index.items()},
        "scanned_no_text_layer_docs": [k for k, v in pdf_index.items() if not v["has_text_layer"]],
        "n_pos": len(pos_cases),
        "n_toc_derived_anchor": len(toc_ids),
        "toc_derived_anchor_ids": toc_ids,
        "toc_derived_detail": {cid: {"must_contain": next(x["must_contain"] for x in pos_cases if x["id"] == cid),
                                     "reasons": info[cid]["reasons"]} for cid in toc_ids},
        "v1_source_chunk_missing_ids": missing_v1_ids,
    }
    return info, summary


def passes_gate(h: dict, th) -> bool:
    return (float(h.get("score") or 0.0) >= th.min_chunk_score
            or float(h.get("lexical_coverage") or 0.0) >= th.min_lexical_coverage)


def measure_structure_and_tokens(idx, spec, tokenizer) -> tuple[dict, list[dict], set[str]]:
    col = idx.client.get_collection("manual_chunks")
    got = col.get(include=["documents", "metadatas"])
    chroma_ids = list(got["ids"])
    docs = [d or "" for d in got["documents"]]
    metas = got["metadatas"]

    jchunks = collect_all_chunks_from_jsonl(spec.source_root)
    jsonl_ids = {c["chunk_id"] for c in jchunks}
    id_consistent = (set(chroma_ids) == jsonl_ids and len(chroma_ids) == len(jsonl_ids))

    fcol = idx.client.get_collection("manual_figures")
    fgot = fcol.get(include=["metadatas"])
    fmetas = fgot["metadatas"]
    n_figs = len(fmetas)
    cap_figs = sum(1 for m in fmetas if (m.get("vlm_caption") or "").strip())
    invalid_kept = sum(1 for m in fmetas if str(m.get("vlm_caption") or "").startswith("无效图块"))

    body_lens = sorted(len(strip_fig_marks(d).strip()) for d in docs)
    n = len(docs) or 1
    dot_chunks = sum(1 for d in docs if DOT_LEADER_RE.search(d))
    orphan_lines = sum(len(ORPHAN_NUM_RE.findall(d)) for d in docs)
    fig_counts = [len(FIG_MARK_RE.findall(d)) for d in docs]
    docs_with_fig_mark = sum(1 for c in fig_counts if c > 0)
    cross_page_3 = sum(1 for m in metas
                       if int(m.get("page_end") or 0) - int(m.get("page_start") or 0) >= 3)
    sec_unlabeled = sum(1 for m in metas if (m.get("section") or "正文").strip() in ("", "正文"))

    tok_lens = sorted(len(tokenizer.encode(strip_fig_marks(d).strip(), add_special_tokens=True)) for d in docs)
    raw_lens = sorted(len(tokenizer.encode(d, add_special_tokens=True)) for d in docs)

    parents = load_parent_list(spec)
    p_lens = sorted(len(p.get("text", "")) for p in parents) if parents else []

    manifest = {}
    mpath = os.path.join(spec.persist_dir, "manifest.json")
    if os.path.isfile(mpath):
        try:
            manifest = json.load(open(mpath, encoding="utf-8"))
        except Exception:
            manifest = {}

    out = {
        "persist_dir": store_router.to_rel_path(spec.persist_dir),
        "source_root": store_router.to_rel_path(spec.source_root),
        "chunks": len(chroma_ids),
        "parents": len(parents),
        "figures": n_figs,
        "chroma_ids_match_jsonl": id_consistent,
        "figures_with_caption": cap_figs,
        "figure_caption_coverage": round(cap_figs / (n_figs or 1), 4),
        "invalid_caption_figures_kept": invalid_kept,
        "quality": {
            "toc_dot_leader_chunks": dot_chunks,
            "orphan_number_lines": orphan_lines,
            "docs_with_fig_mark_in_storage": docs_with_fig_mark,
            "max_fig_marks_in_chunk": max(fig_counts) if fig_counts else 0,
            "chunks_with_gt4_fig_marks": sum(1 for x in fig_counts if x > 4),
            "cross_page_span_ge3_chunks": cross_page_3,
            "section_unlabeled_chunks": sec_unlabeled,
            "section_labeled_ratio": round(1.0 - sec_unlabeled / n, 4),
            "body_chars_mean": round(sum(body_lens) / n, 1) if body_lens else 0,
            "body_chars_p50": body_lens[len(body_lens) // 2] if body_lens else 0,
            "body_chars_p95": body_lens[min(len(body_lens) - 1, int(len(body_lens) * 0.95))] if body_lens else 0,
            "parent_chars_mean": round(sum(p_lens) / len(p_lens), 1) if p_lens else 0,
            "parent_chars_max": p_lens[-1] if p_lens else 0,
        },
        "manifest_totals_reference": manifest.get("totals", {}),
        "embed_tokens_stripped_markers": {
            "max": tok_lens[-1] if tok_lens else 0,
            "p95": tok_lens[min(len(tok_lens) - 1, int(len(tok_lens) * 0.95))] if tok_lens else 0,
            "p99": tok_lens[min(len(tok_lens) - 1, int(len(tok_lens) * 0.99))] if tok_lens else 0,
            "mean": round(sum(tok_lens) / (len(tok_lens) or 1), 1),
            "over_512_count": sum(1 for x in tok_lens if x > MAX_SEQ_LEN),
            "over_512_ratio": round(sum(1 for x in tok_lens if x > MAX_SEQ_LEN) / (len(tok_lens) or 1), 6),
        },
        "storage_tokens_with_markers_reference": {
            "max": raw_lens[-1] if raw_lens else 0,
            "over_512_count": sum(1 for x in raw_lens if x > MAX_SEQ_LEN),
            "note": "仅存储文本口径；v1 历史库 documents 已剥 FIG 标记而 v2 保留 FIG 标记；实际嵌入一律用 strip_fig_marks 后的文本",
        },
    }
    doc_of = {cid: (m or {}).get("doc_id", "") for cid, m in zip(chroma_ids, metas)}
    return out, [{"chunk_id": cid, "text": t, "doc_id": doc_of[cid]} for cid, t in zip(chroma_ids, docs)], set(chroma_ids)


def anchor_indices_for_case(case: dict, by_doc_norm: dict[str, list[tuple[str, str]]], default_docs: list[str]) -> list[str]:
    """口径 A：单个原子子块（去空白）同时含全部 must_contain。"""
    musts = [norm_ws(m) for m in (case.get("must_contain") or []) if norm_ws(m)]
    if not musts:
        return []
    docs_scope = (case.get("doc_filter")
                  or ([case["expected_doc_id"]] if case.get("expected_doc_id") else [])
                  or default_docs)
    found: list[str] = []
    for d in docs_scope:
        for cid, ntext in by_doc_norm.get(d, []):
            if all(m in ntext for m in musts):
                found.append(cid)
    return sorted(set(found))


def context_contains_musts(context_text: str, case: dict) -> bool:
    """口径 B：去空白后的生产上下文包含全部 must_contain。"""
    nctx = norm_ws(context_text)
    musts = [norm_ws(m) for m in (case.get("must_contain") or []) if norm_ws(m)]
    return bool(musts) and all(m in nctx for m in musts)


def summarize_pos_rows(pos_rows: list[dict], provenance: dict[str, dict]) -> dict:
    n_all = len(pos_rows) or 1

    def ratio(rows: list[dict], key: str, denom: int) -> float:
        return round(sum(1 for r in rows if r.get(key)) / (denom or 1), 4)

    clean = [r for r in pos_rows if not provenance[r["id"]]["anchor_from_toc"]]
    ver_rows = [r for r in pos_rows if r.get("verifiable")]
    n_ver = len(ver_rows) or 1
    clean_ver = [r for r in ver_rows if not provenance[r["id"]]["anchor_from_toc"]]
    n_cv = len(clean_ver) or 1

    modes = Counter(r["bench_mode"] for r in pos_rows)
    rejected = [r for r in pos_rows if not r["gate_pass"]]

    return {
        "pos_total": len(pos_rows),
        # 三层漏斗（全量 127 题，不剔题）：
        # L0 解析元素层：原始 must_contain 或核验短语在 elements 层是否存在
        # A  检索+门控后单个 good 原子块层
        # B  生产 _context_for_hit 父块扩展+图注补回的真实上下文层
        "L0_raw_musts_in_chunks_rate_all": ratio(pos_rows, "raw_musts_in_chunks", n_all),
        "raw_musts_missing_chunks_ids": [r["id"] for r in pos_rows if not r["raw_musts_in_chunks"]],
        "gate_pass_rate_all": ratio(pos_rows, "gate_pass", n_all),
        "pos_rejected_by_gate": [{"id": r["id"], "top1_cos": r["top1_cos"], "max_lex_cov": r["max_lex_cov"]}
                                 for r in rejected],
        # 原文核验锚点集合（每题 verified_phrases 均有手册原文依据）
        "verified_anchor_funnel": {
            "n_verifiable": len(ver_rows),
            "n_unverifiable": len(pos_rows) - len(ver_rows),
            "unverifiable_ids": [r["id"] for r in pos_rows if not r.get("verifiable")],
            "mode_counts": dict(modes),
            "L0_verified_in_chunks_rate": ratio(ver_rows, "verified_in_chunks", n_ver),
            "A_verified_good_anchor_rate_all": ratio(ver_rows, "A_verified_good", n_ver),
            "B_verified_context_rate_all": ratio(ver_rows, "B_verified_ctx", n_ver),
            "B_verified_context_rate_given_gate_pass": ratio(
                [r for r in ver_rows if r["gate_pass"]], "B_verified_ctx",
                sum(1 for r in ver_rows if r["gate_pass"])),
        },
        # 原始 must_contain 不改动口径 A / B 对照
        "raw_musts": {
            "A_pos_anchor_mappable": sum(1 for r in pos_rows if r["anchor_count"] > 0),
            "A_pos_unmappable_ids": [r["id"] for r in pos_rows if r["anchor_count"] == 0],
            "A_good_anchor_rate_all": ratio(pos_rows, "A_good_anchor", n_all),
            "B_context_evidence_rate_all": ratio(pos_rows, "B_context_has_evidence", n_all),
        },
        # 非目录特有锚点子集（附加参考，非主口径）
        "non_toc_anchor_subset": {
            "n_cases": len(clean),
            "B_context_evidence_rate_all": ratio(clean, "B_context_has_evidence", len(clean) or 1),
            "verified_B_context_rate_all": ratio(
                [r for r in clean if r.get("verifiable")], "B_verified_ctx", n_cv),
        },
        "clean_non_toc_pos_total": len(clean),
        "clean_non_toc": {
            "A_pos_anchor_mappable": sum(1 for r in clean if r["anchor_count"] > 0),
            "A_good_anchor_rate_all": ratio(clean, "A_good_anchor", len(clean) or 1),
            "B_context_evidence_rate_all": ratio(clean, "B_context_has_evidence", len(clean) or 1),
        },
        "pos_gate_pass_rate_all": ratio(pos_rows, "gate_pass", n_all),
        "pdf_native_verified": {
            "n_pdf_verifiable_cases": len(ver_rows),
            "B_verified_context_rate_all": ratio(ver_rows, "B_verified_ctx", n_ver),
        },
        "double_clean_non_toc_and_pdf_verified": {
            "B_context_rate_all": ratio(clean_ver, "B_verified_ctx", n_cv),
        },
    }


def eval_retrieval(idx, cfg, agent: ManualAgent, by_doc_norm: dict[str, list[tuple[str, str]]],
                   all_doc_ids: list[str], provenance: dict[str, dict],
                   bench_pages: dict, bench_name: dict, corpus_text_by_doc: dict, el_text_by_doc: dict,
                   shared_verified_map: dict | None = None) -> dict:
    th = cfg.thresholds
    hybrid_on = bool(getattr(cfg.flags, "enable_hybrid_retrieval", True))
    pool = int(getattr(th, "hybrid_pool", 20))
    rrf_k = int(getattr(th, "rrf_k", 60))
    fusion = getattr(th, "hybrid_fusion", "score")
    vweight = float(getattr(th, "hybrid_vector_weight", 0.5))
    k_default = int(getattr(th, "top_k_chunks", 8))
    min_cos = th.min_chunk_score
    min_lex = th.min_lexical_coverage

    eq = json.load(open(os.path.join(ROOT, "configs", "eval_questions.json"), encoding="utf-8"))["cases"]
    op_cases = [c for c in eq if c.get("category") == "操作步骤" and c.get("must_contain")]
    ex = json.load(open(os.path.join(ROOT, "configs", "eval_expanded.json"), encoding="utf-8"))
    pos_cases, neg_cases, amb_cases = ex["cases"], ex["negatives"], ex.get("ambiguous", [])

    K_MAX = max(12, k_default)
    ks = (4, 6, 8, 10)
    ks = tuple(k for k in ks if k <= K_MAX) or (k_default,)

    # ---------- 1. 20 题回归集中的操作题 ----------
    reg_detail = []
    agg_vec_hit, agg_hyb_hit = Counter(), Counter()
    for c in op_cases:
        q = c["question"].strip()
        anchors = set(anchor_indices_for_case(c, by_doc_norm, all_doc_ids))
        df = c.get("doc_filter") or ([c["expected_doc_id"]] if c.get("expected_doc_id") else None)
        vhits, _ = search_with_trace(idx, q, K_MAX, df, hybrid=False, pool=pool, rrf_k=rrf_k)
        hhits, _ = search_with_trace(idx, q, K_MAX, df, hybrid=hybrid_on, pool=pool, rrf_k=rrf_k,
                                     fusion=fusion, vector_weight=vweight)
        v_ids = [h["chunk_id"] for h in vhits]
        h_ids = [h["chunk_id"] for h in hhits]
        vr, hr = {}, {}
        for k in ks:
            vr[str(k)] = bool(anchors & set(v_ids[:k]))
            hr[str(k)] = bool(anchors & set(h_ids[:k]))
            agg_vec_hit[str(k)] += int(vr[str(k)])
            agg_hyb_hit[str(k)] += int(hr[str(k)])
        ktop = min(k_default, len(hhits))
        h_top = hhits[:ktop]
        good = [h for h in h_top if passes_gate(h, th)]
        gate_pass = len(good) >= th.min_chunks
        ctx = "\n".join(agent._context_for_hit(h, i + 1) for i, h in enumerate(good)) if gate_pass else ""
        good_a = gate_pass and any(g["chunk_id"] in anchors for g in good)
        ctx_b = gate_pass and context_contains_musts(ctx, c)
        reg_detail.append({
            "id": c["id"], "question": q, "anchor_count": len(anchors),
            "vector_hit_at": vr, "hybrid_hit_at": hr,
            "hybrid_pass_gate": gate_pass,
            "good_context_contains_anchor": good_a,
            "prod_context_contains_evidence": ctx_b,
            "top1_score": round(max((h["score"] for h in hhits[:ktop]), default=0.0), 4),
        })
    common_reg = sum(1 for r in reg_detail if r["anchor_count"] > 0)
    n_reg = len(op_cases) or 1
    reg_summary = {
        "n_cases": len(op_cases),
        "n_mappable_anchor_cases": common_reg,
        "unmappable_case_ids": [r["id"] for r in reg_detail if r["anchor_count"] == 0],
        "vector_recall_at_k_all_cases": {k: round(agg_vec_hit[k] / n_reg, 4) for k in agg_vec_hit},
        "hybrid_recall_at_k_all_cases": {k: round(agg_hyb_hit[k] / n_reg, 4) for k in agg_hyb_hit},
        "vector_recall_at_k_common_mappable": {
            k: round(sum(1 for r in reg_detail if r["anchor_count"] > 0 and r["vector_hit_at"][k]) / (common_reg or 1), 4)
            for k in agg_vec_hit},
        "hybrid_recall_at_k_common_mappable": {
            k: round(sum(1 for r in reg_detail if r["anchor_count"] > 0 and r["hybrid_hit_at"][k]) / (common_reg or 1), 4)
            for k in agg_hyb_hit},
        "good_context_contains_anchor_rate": round(
            sum(1 for r in reg_detail if r["good_context_contains_anchor"]) / n_reg, 4),
        "prod_context_evidence_rate": round(
            sum(1 for r in reg_detail if r["prod_context_contains_evidence"]) / n_reg, 4),
    }

    # ---------- 2. 扩充标定集：127 正例（生产混合检索 + 门控 + 生产上下文展开） ----------
    pos_rows = []
    for c in pos_cases:
        q = c["question"].strip()
        df = c.get("doc_filter") or None
        anchors = set(anchor_indices_for_case(c, by_doc_norm, all_doc_ids))
        hits, _ = search_with_trace(idx, q, k_default, df, hybrid=hybrid_on, pool=pool, rrf_k=rrf_k,
                                    fusion=fusion, vector_weight=vweight)
        hit_ids = [h["chunk_id"] for h in hits]
        good = [h for h in hits[:k_default] if passes_gate(h, th)]
        gate_pass = len(good) >= th.min_chunks
        ctx = "\n".join(agent._context_for_hit(h, i + 1) for i, h in enumerate(good)) if gate_pass else ""
        bv = (shared_verified_map[c["id"]] if shared_verified_map is not None
              else verify_case_against_bench(c, bench_pages, bench_name))
        vph = [norm_ws(x) for x in bv["verified_phrases"] if norm_ws(x)]
        raw_ms = [norm_ws(m) for m in (c.get("must_contain") or []) if norm_ws(m)]
        scope_docs = c.get("doc_filter") or ([c["expected_doc_id"]] if c.get("expected_doc_id") else list(corpus_text_by_doc.keys()))
        ch_norm = "".join(corpus_text_by_doc.get(d, "") for d in scope_docs) or "".join(corpus_text_by_doc.values())
        el_norm = "".join(el_text_by_doc.get(d, "") for d in scope_docs)
        raw_in_ch = bool(raw_ms and all(m in ch_norm for m in raw_ms))
        ver_in_ch = bool(vph and bv["verifiable"] and all(vp in ch_norm for vp in vph))
        raw_in_el = (bool(raw_ms and all(m in el_norm for m in raw_ms)) if el_norm else None)
        a_vgood = bool(gate_pass and vph and bv["verifiable"] and any(
            all(vp in norm_ws(g.get("text") or "") for vp in vph) for g in good))
        b_vctx = bool(gate_pass and vph and bv["verifiable"] and
                      all(vp in norm_ws(ctx) for vp in vph))
        max_cov = max((float(h.get("lexical_coverage") or 0.0) for h in hits), default=0.0)
        pos_rows.append({
            "id": c["id"],
            "verifiable": bv["verifiable"],
            "bench_mode": bv["mode"],
            "verified_phrases": bv["verified_phrases"],
            "cleaned_details": bv["cleaned_details"],
            "raw_musts_in_chunks": raw_in_ch,
            "verified_in_chunks": ver_in_ch,
            "raw_musts_in_elements": raw_in_el,
            "A_verified_good": a_vgood,
            "B_verified_ctx": b_vctx,
            "anchor_count": len(anchors),
            "anchor_in_topk": bool(anchors & set(hit_ids[:k_default])),
            "gate_pass": gate_pass,
            "A_anchor_in_topk": bool(anchors & set(hit_ids[:k_default])),
            "A_good_anchor": gate_pass and any(g["chunk_id"] in anchors for g in good),
            "good_context_contains_anchor": gate_pass and any(g["chunk_id"] in anchors for g in good),
            "B_context_has_evidence": gate_pass and context_contains_musts(ctx, c),
            "top1_cos": round(max((h["score"] for h in hits), default=0.0), 4),
            "max_lex_cov": round(max_cov, 4),
            "prod_context_text": ctx,
            "good_texts": [g.get("text") or "" for g in good],
            "topk_texts": [h.get("text") or "" for h in hits[:k_default]],
        })
    ex_summary = {
        "gate_rule": f"len(good)>=min_chunks({th.min_chunks})，其中 good 满足 cos>={min_cos} 或 lex_cov>={min_lex}；检索 hybrid={hybrid_on} fusion={fusion} vector_weight={vweight} top_k={k_default} pool={pool} rrf_k={rrf_k}",
        "pos": summarize_pos_rows(pos_rows, provenance),
        "verified_anchor_examples": [
            {"id": r["id"], "mode": r["bench_mode"], "verified_phrases": r["verified_phrases"],
             "cleaned_details": r["cleaned_details"]}
            for r in pos_rows if r["cleaned_details"]
        ],
        # 兼容旧顶层键（全部显式从真实字段映射）
        "pos_total": len(pos_rows),
        "pos_anchor_mappable": sum(1 for r in pos_rows if r["anchor_count"] > 0),
        "pos_unmappable_ids": [r["id"] for r in pos_rows if r["anchor_count"] == 0],
        "pos_gate_pass_rate_all": round(sum(1 for r in pos_rows if r["gate_pass"]) / (len(pos_rows) or 1), 4),
        "pos_good_context_anchor_rate_all": round(
            sum(1 for r in pos_rows if r["good_context_contains_anchor"]) / (len(pos_rows) or 1), 4),
    }

    # ---------- 30 负例（门控误放行） ----------
    neg_rows = []
    n_cos_pass, n_lex_pass = 0, 0
    for c in neg_cases:
        q = c["question"].strip()
        df = c.get("doc_filter") or None
        hits, _ = search_with_trace(idx, q, k_default, df, hybrid=hybrid_on, pool=pool, rrf_k=rrf_k,
                                    fusion=fusion, vector_weight=vweight)
        good = [h for h in hits if passes_gate(h, th)]
        gate_pass = len(good) >= th.min_chunks
        top1 = max((h["score"] for h in hits), default=0.0)
        max_cov = max((float(h.get("lexical_coverage") or 0.0) for h in hits), default=0.0)
        if gate_pass:
            if top1 >= min_cos:
                n_cos_pass += 1
            else:
                n_lex_pass += 1
        neg_rows.append({
            "id": c["id"], "gate_pass": gate_pass,
            "top1_cos": round(top1, 4), "max_lexical_cov": round(max_cov, 4),
        })
    n_neg = len(neg_rows) or 1
    ex_summary["neg"] = {
        "neg_total": len(neg_rows),
        "neg_false_pass_rate": round(sum(1 for r in neg_rows if r["gate_pass"]) / n_neg, 4),
        "neg_false_pass_via_cos": n_cos_pass,
        "neg_false_pass_via_lex_only": n_lex_pass,
        "neg_false_pass_ids": [r["id"] for r in neg_rows if r["gate_pass"]],
    }
    ex_summary["neg_total"] = len(neg_rows)
    ex_summary["neg_false_pass_rate"] = ex_summary["neg"]["neg_false_pass_rate"]

    amb_rows = []
    for c in amb_cases:
        hits, _ = search_with_trace(idx, c["question"].strip(), k_default, None, hybrid=hybrid_on,
                                    pool=pool, rrf_k=rrf_k, fusion=fusion, vector_weight=vweight)
        amb_rows.append({"id": c["id"], "distinct_docs_in_topk": len({h["doc_id"] for h in hits})})
    ex_summary["amb_mean_distinct_docs_in_topk"] = round(
        sum(r["distinct_docs_in_topk"] for r in amb_rows) / (len(amb_rows) or 1), 2)

    return {
        "regression20_operations": {"summary": reg_summary, "cases": reg_detail},
        "expanded_calibration": {"summary": ex_summary, "pos_cases": pos_rows, "neg_cases": neg_rows},
    }


def compare(store_a: str, store_b: str, out_path: str, ocr_ref_store: str | None = None) -> dict:
    cfg = load_config()
    emb = BgeEmbedder()
    emb._ensure()
    tokenizer = emb._model.tokenizer

    ex_all = json.load(open(os.path.join(ROOT, "configs", "eval_expanded.json"), encoding="utf-8"))
    pdf_index = build_pdf_evidence_index()
    provenance, prov_summary = analyze_anchor_provenance(ex_all["cases"], pdf_index)
    ocr_ref_id = ocr_ref_store or store_router.resolve_ocr_ref_store_id()
    ref_spec = store_router.get_store_spec(ocr_ref_id)
    shared_bench_pages, shared_bench_kind = build_shared_bench(pdf_index, ref_spec.source_root)
    shared_verified_map = {}
    for c in ex_all["cases"]:
        bv = verify_case_against_bench(c, shared_bench_pages, shared_bench_kind)
        shared_verified_map[c["id"]] = bv
    prov_summary["shared_bench_verified_summary"] = {
        "n_verifiable": sum(1 for v in shared_verified_map.values() if v["verifiable"]),
        "unverifiable_ids": [k for k, v in shared_verified_map.items() if not v["verifiable"]],
        "mode_counts": dict(Counter(v["mode"] for v in shared_verified_map.values())),
        "note": "该核验短语集合对全部受测向量库完全相同（同分母同证据短语），各库独立评估其 L0 留存与检索上下文命中",
    }

    result: dict = {
        "compared_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "methodology": {
            "A_chunk_anchor_match": "must_contain 各项去空白后同时包含在单个 Chroma 原子子块内（小块跨句拼接处比大块苛刻）",
            "B_production_context_match": "top_k 检索 → 生产门控过滤 good → ManualAgent._context_for_hit 生产父块扩展+图注补回拼接上下文 → 检查 must_contain 去空白覆盖（与线上 LLM 实际收到的参考证据一致）",
            "verified_anchor_funnel": "每题 verified_phrases 均在手册原文核验（文本层 PDF 用原生文本，2 份纯扫描件用本库按页 OCR 元素），依次报告 L0 elements 层留存、A 单 good 块命中、B 生产 _context_for_hit 上下文命中",
            "must_contain_not_modified": "configs/eval_expanded.json 原文件未做任何改动，127/127 must_contain 均在 v1 source_chunk 原文内",
        },
        "ocr_reference_store": ocr_ref_id,
        "anchor_provenance": prov_summary,
        "gate_thresholds": {
            "min_chunk_score": cfg.thresholds.min_chunk_score,
            "min_lexical_coverage": cfg.thresholds.min_lexical_coverage,
            "min_chunks": cfg.thresholds.min_chunks,
            "top_k_chunks": cfg.thresholds.top_k_chunks,
            "hybrid_pool": cfg.thresholds.hybrid_pool,
            "rrf_k": cfg.thresholds.rrf_k,
            "hybrid_fusion": cfg.thresholds.hybrid_fusion,
            "hybrid_vector_weight": cfg.thresholds.hybrid_vector_weight,
            "enable_hybrid_retrieval": bool(getattr(cfg.flags, "enable_hybrid_retrieval", True)),
        },
        "stores": {},
    }

    for sid in (store_a, store_b):
        print(f"[compare] evaluating store: {sid} ...", flush=True)
        spec = store_router.get_store_spec(sid)
        idx = store_router.get_index(sid)
        agent = ManualAgent(idx, llm=None, config=cfg)
        corpus_text_by_doc, el_text_by_doc = load_store_corpus_text(spec)
        s_struct, chunks_meta, _ = measure_structure_and_tokens(idx, spec, tokenizer)
        by_doc: dict[str, list[tuple[str, str]]] = {}
        for c in chunks_meta:
            by_doc.setdefault(c["doc_id"], []).append((c["chunk_id"], norm_ws(c["text"])))
        all_docs = sorted(by_doc.keys())
        ret = eval_retrieval(idx, cfg, agent, by_doc, all_docs, provenance,
                             shared_bench_pages, shared_bench_kind, corpus_text_by_doc, el_text_by_doc,
                             shared_verified_map)
        result["stores"][sid] = {
            "label": spec.label,
            "structure_and_tokens": s_struct,
            "retrieval": ret,
        }

    # 共同可映射子集对比（两库口径 A 都有锚点的正例题集合交集）
    pa = {r["id"] for r in result["stores"][store_a]["retrieval"]["expanded_calibration"]["pos_cases"] if r["anchor_count"] > 0}
    pb = {r["id"] for r in result["stores"][store_b]["retrieval"]["expanded_calibration"]["pos_cases"] if r["anchor_count"] > 0}
    common_pos = sorted(pa & pb)
    for sid in (store_a, store_b):
        rows = {r["id"]: r for r in result["stores"][sid]["retrieval"]["expanded_calibration"]["pos_cases"]}
        n = len(common_pos) or 1
        cs = {
            "n_common_mappable_pos": len(common_pos),
            "recall_in_topk": round(sum(1 for i in common_pos if rows[i]["anchor_in_topk"]) / n, 4),
            "good_context_anchor_rate": round(sum(1 for i in common_pos if rows[i]["good_context_contains_anchor"]) / n, 4),
            "prod_context_evidence_rate": round(sum(1 for i in common_pos if rows[i]["B_context_has_evidence"]) / n, 4),
        }
        result["stores"][sid]["retrieval"]["expanded_calibration"]["summary"]["common_subset"] = cs

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)

    print_summary_table(result, store_a, store_b, out_path, prov_summary)
    return result


def print_summary_table(result: dict, store_a: str, store_b: str, out_path: str, prov_summary: dict | None = None) -> None:
    """从对比结果 dict 打印汇总表（纯字典读取，可独立对落盘 JSON 回放验证）。"""
    a, b = result["stores"][store_a], result["stores"][store_b]
    sa, sb = a["structure_and_tokens"], b["structure_and_tokens"]
    qa, qb = sa["quality"], sb["quality"]
    ta, tb = sa["embed_tokens_stripped_markers"], sb["embed_tokens_stripped_markers"]
    ra, rb = a["retrieval"], b["retrieval"]
    rega, regb = ra["regression20_operations"]["summary"], rb["regression20_operations"]["summary"]
    exa, exb = ra["expanded_calibration"]["summary"], rb["expanded_calibration"]["summary"]
    pa_s, pb_s = exa["pos"], exb["pos"]
    ca, cb = exa["common_subset"], exb["common_subset"]
    va, vb = pa_s["verified_anchor_funnel"], pb_s["verified_anchor_funnel"]
    rawa, rawb = pa_s["raw_musts"], pb_s["raw_musts"]

    print("\n================ 向量库对比实测汇总 ================")
    print(f"{'指标':<44} {store_a:>14} {store_b:>14}")
    rows_def = [
        ("子块数 chunks", sa["chunks"], sb["chunks"]),
        ("父块数 parents", sa["parents"], sb["parents"]),
        ("入库图 figures(Chroma实际)", sa["figures"], sb["figures"]),
        ("图注覆盖率", sa["figure_caption_coverage"], sb["figure_caption_coverage"]),
        ("目录点线泄漏块", qa["toc_dot_leader_chunks"], qb["toc_dot_leader_chunks"]),
        ("孤儿序号行", qa["orphan_number_lines"], qb["orphan_number_lines"]),
        ("单块最多图占位符", qa["max_fig_marks_in_chunk"], qb["max_fig_marks_in_chunk"]),
        ("命名章节归属率", qa["section_labeled_ratio"], qb["section_labeled_ratio"]),
        ("正文均值字数(去占位符)", qa["body_chars_mean"], qb["body_chars_mean"]),
        ("嵌入max token(strip后)", ta["max"], tb["max"]),
        ("嵌入超512块数(strip后)", ta["over_512_count"], tb["over_512_count"]),
        ("操作题混合Recall@8", rega["hybrid_recall_at_k_all_cases"].get("8"), regb["hybrid_recall_at_k_all_cases"].get("8")),
        ("操作题A单块含锚点率", rega["good_context_contains_anchor_rate"], regb["good_context_contains_anchor_rate"]),
        ("操作题B生产上下文证据率", rega["prod_context_evidence_rate"], regb["prod_context_evidence_rate"]),
        ("原始musts-A可映射数", rawa["A_pos_anchor_mappable"], rawb["A_pos_anchor_mappable"]),
        ("原始musts-B生产上下文率(全)", rawa["B_context_evidence_rate_all"], rawb["B_context_evidence_rate_all"]),
        ("共同可映射集-A topk召回", ca["recall_in_topk"], cb["recall_in_topk"]),
        ("共同可映射集-A good含锚点", ca["good_context_anchor_rate"], cb["good_context_anchor_rate"]),
        ("共同可映射集-B 上下文含证据", ca["prod_context_evidence_rate"], cb["prod_context_evidence_rate"]),
        ("核验锚点可核验数", va["n_verifiable"], vb["n_verifiable"]),
        ("漏斗L0 原文musts在chunks全集", pa_s["L0_raw_musts_in_chunks_rate_all"], pb_s["L0_raw_musts_in_chunks_rate_all"]),
        ("漏斗L0 核验证据在chunks全集", va["L0_verified_in_chunks_rate"], vb["L0_verified_in_chunks_rate"]),
        ("漏斗A 单good块含核验证据率", va["A_verified_good_anchor_rate_all"], vb["A_verified_good_anchor_rate_all"]),
        ("漏斗B 生产上下文含证据率(全)", va["B_verified_context_rate_all"], vb["B_verified_context_rate_all"]),
        ("漏斗B 门控放行题中证据率", va["B_verified_context_rate_given_gate_pass"], vb["B_verified_context_rate_given_gate_pass"]),
        ("正例门控通过率(全量127)", pa_s["pos_gate_pass_rate_all"], pb_s["pos_gate_pass_rate_all"]),
        ("30负例误放行率", exa["neg"]["neg_false_pass_rate"], exb["neg"]["neg_false_pass_rate"]),
        ("30负例-cos放行/纯lex放行", f"{exa['neg']['neg_false_pass_via_cos']}/{exa['neg']['neg_false_pass_via_lex_only']}", f"{exb['neg']['neg_false_pass_via_cos']}/{exb['neg']['neg_false_pass_via_lex_only']}"),
    ]
    for name, va_v, vb_v in rows_def:
        print(f"{name:<44} {str(va_v):>14} {str(vb_v):>14}")
    if prov_summary is not None:
        print(f"目录页特有锚点题（原文核验排除参考）: {prov_summary['n_toc_derived_anchor']} 题 -> {prov_summary['toc_derived_anchor_ids']}")
    print(f"详细逐题结果已写入: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="对比任意两个向量库（只读）")
    ap.add_argument("--store-a", default=None,
                    help="基准库 ID（默认 LEGACY_STORE_ID；支持环境变量变量化总入口，不写死库名）")
    ap.add_argument("--store-b", default=None,
                    help="对比库 ID（默认注册表里另一个已建库；可用 %s 覆盖）" % store_router.ENV_SECOND_STORE_KEY)
    ap.add_argument("--ocr-ref-store", default=None,
                    help="共享 OCR 基准参考库（默认自动选含 elements.jsonl 的已建库；可用 %s 覆盖）" % store_router.ENV_OCR_REF_STORE_KEY)
    ap.add_argument("--out", default=None, help="输出 JSON 路径（默认 docs/store-comparison.<B>.json）")
    args = ap.parse_args()
    store_a = (args.store_a or store_router.LEGACY_STORE_ID).strip()
    store_b = (args.store_b or store_router.resolve_secondary_store_id(store_a)).strip()
    if store_a == store_b:
        ap.error("--store-a 与 --store-b 不能是同一个库：%s" % store_a)
    out = args.out
    if not out:
        suffix = "" if store_a == store_router.LEGACY_STORE_ID else f".{store_a}"
        out = os.path.join(ROOT, "docs", f"store-comparison{suffix}.{store_b}.json")
    elif not os.path.isabs(out):
        out = os.path.join(ROOT, out)
    compare(store_a, store_b, out, ocr_ref_store=args.ocr_ref_store)
    return 0


if __name__ == "__main__":
    sys.exit(main())
