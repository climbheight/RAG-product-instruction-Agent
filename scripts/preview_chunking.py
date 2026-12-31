"""切分策略预览与质量体检脚本（不入库、不碰 vectorstore/ 与 data/extracted/）。

在正式调用 src.ingestion.build_store 建库前，先用本脚本跑一遍 16 份手册的解析+切分，
输出每份文档的块数、正文长度分布、标题命名率、目录/套话/孤儿序号泄漏、图占位符绑定率、
父块闭合性等指标，并缓存 elements.jsonl 供快速重建。

用法（PowerShell）：
  .\\.venv\\Scripts\\python.exe scripts/preview_chunking.py --out var/v2_preview
  .\\.venv\\Scripts\\python.exe scripts/preview_chunking.py --out var/v3_preview --max-size 340 --overlap 50
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from dataclasses import asdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> int:
    ap = argparse.ArgumentParser(description="16 份手册解析+切分预览体检")
    ap.add_argument("--out", default="var/v2_preview", help="预览产物输出目录")
    ap.add_argument("--min-size", type=int, default=240)
    ap.add_argument("--max-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=60)
    ap.add_argument("--parent-max", type=int, default=1100)
    ap.add_argument("--h2-threshold", type=int, default=140)
    ap.add_argument("--reuse", action="store_true", help="若输出目录已有 elements/figures/reports 缓存则跳过解析")
    ap.add_argument("--docs", default="", help="只跑指定 doc_id（逗号分隔），默认全部 16 份")
    args = ap.parse_args()

    from src.ingestion.parser_v2 import PdfParserV2
    from src.ingestion.chunker_v2 import chunk_document_v2
    from src.ingestion.schema import Element, Figure
    from src.ingestion.search_text import strip_fig_marks

    manuals = json.load(open(os.path.join(ROOT, "configs", "manuals.json"), encoding="utf-8"))
    only_docs = {d.strip() for d in args.docs.split(",") if d.strip()}
    out_root = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(out_root, exist_ok=True)
    log_path = os.path.join(out_root, "progress.log")
    logf = open(log_path, "w", encoding="utf-8", buffering=1)

    def log(msg: str):
        logf.write(msg + "\n")
        print(msg, flush=True)

    ocr = None
    summary, errors = [], []
    t_all = time.time()
    for pdf_name, meta in manuals.items():
        doc_id = meta["doc_id"]
        if only_docs and doc_id not in only_docs:
            continue
        t0 = time.time()
        short_prod = meta["product"]
        log(f"START {doc_id} {time.strftime('%H:%M:%S')}")
        try:
            out_dir = os.path.join(out_root, doc_id)
            os.makedirs(out_dir, exist_ok=True)
            els_file = os.path.join(out_dir, "elements.jsonl")
            fig_file = os.path.join(out_dir, "figures.jsonl")
            rep_file = os.path.join(out_dir, "reports.json")

            if args.reuse and all(os.path.exists(p) for p in (els_file, fig_file, rep_file)):
                with open(els_file, encoding="utf-8") as f:
                    els = [Element(**json.loads(line)) for line in f if line.strip()]
                with open(fig_file, encoding="utf-8") as f:
                    figs = [Figure(**json.loads(line)) for line in f if line.strip()]
                with open(rep_file, encoding="utf-8") as f:
                    reports_raw = json.load(f)
                toc_pages = [r["page"] for r in reports_raw if r.get("page_kind") == "toc"]
                ocr_pages = sum(1 for r in reports_raw if r.get("ocr_used"))
                doc_title = f"{meta['brand']} {short_prod}"
            else:
                if ocr is None:
                    from src.ingestion.ocr import OcrEngine
                    ocr = OcrEngine()
                parser = PdfParserV2(
                    doc_id=doc_id, doc_title=f"{meta['brand']} {short_prod}",
                    product=short_prod, out_dir=out_dir, ocr=ocr)
                els, figs, reports = parser.parse(os.path.join(ROOT, "data", "raw_pdfs", pdf_name))
                with open(els_file, "w", encoding="utf-8") as f:
                    for e in els:
                        f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")
                with open(fig_file, "w", encoding="utf-8") as f:
                    for fg in figs:
                        f.write(json.dumps(fg.to_dict(), ensure_ascii=False) + "\n")
                with open(rep_file, "w", encoding="utf-8") as f:
                    json.dump([asdict(r) for r in reports], f, ensure_ascii=False, indent=1)
                toc_pages = [r.page for r in reports if r.page_kind == "toc"]
                ocr_pages = sum(1 for r in reports if r.ocr_used)
                doc_title = parser.doc_title

            chunks, parents = chunk_document_v2(
                els, doc_id=doc_id, doc_title=doc_title, product=short_prod,
                min_size=args.min_size, max_size=args.max_size, overlap=args.overlap,
                parent_max=args.parent_max, h2_flush_threshold=args.h2_threshold)

            v1_fpath = os.path.join(ROOT, "data", "extracted", doc_id, "figures.jsonl")
            v1_fids, v1_caps = set(), {}
            if os.path.exists(v1_fpath):
                with open(v1_fpath, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            j = json.loads(line)
                            v1_fids.add(j["figure_id"])
                            v1_caps[j["figure_id"]] = j.get("vlm_caption", "")
            v2_fids = {fg.figure_id for fg in figs}

            with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
                for c in chunks:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            with open(os.path.join(out_dir, "parents.jsonl"), "w", encoding="utf-8") as f:
                for p in parents:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")

            body_lens, real_body_lens, orphan_num, toc_leak, boiler_leak, max_figs, named = [], [], 0, 0, 0, 0, 0
            used_figs: set[str] = set()
            pids = {p["parent_id"] for p in parents}
            orphan_parent_ref = 0
            for c in chunks:
                txt = strip_fig_marks(c["text"])
                lines = [l for l in txt.split("\n") if l.strip()]
                body_txt = "\n".join(lines[1:]) if lines and lines[0].startswith("【") else txt
                plain_body = body_txt.replace("▎", "").replace("\n", "").strip()
                body_lens.append(len(plain_body))
                real_body_lens.append(sum(len(t) for t in body_txt.split("\n") if not t.startswith("▎")))
                if any(re.fullmatch(r"\s*\d{1,2}[.、]\s*", l) for l in lines):
                    orphan_num += 1
                if "··" in txt or c["section"] == "目录":
                    toc_leak += 1
                if "画面仅供参考" in txt or "用户手册" in txt and len(c["text"]) < 30:
                    boiler_leak += 1
                max_figs = max(max_figs, len(c["figure_ids"]))
                used_figs.update(c["figure_ids"])
                if c["section"] != "正文":
                    named += 1
                if not c.get("parent_ids") or any(pid not in pids for pid in c.get("parent_ids", [])):
                    orphan_parent_ref += 1

            dt = time.time() - t0
            row = {
                "doc_id": doc_id, "sec": round(dt, 1),
                "chunks": len(chunks), "parents": len(parents),
                "avg_body": round(sum(body_lens) / max(len(body_lens), 1), 1),
                "min_body": min(body_lens) if body_lens else 0,
                "max_body": max(body_lens) if body_lens else 0,
                "max_pure_unit_body": max(real_body_lens) if real_body_lens else 0,
                "figs_v2": len(figs), "figs_v1": len(v1_fids),
                "fig_id_common": len(v1_fids & v2_fids),
                "figs_used_in_chunks": len(used_figs),
                "cap_inherit_hit": sum(1 for fid in v2_fids if v1_caps.get(fid)),
                "orphan_num_chunks": orphan_num, "toc_leak": toc_leak,
                "boiler_leak": boiler_leak, "max_figs_per_chunk": max_figs,
                "orphan_parent_refs": orphan_parent_ref,
                "named_section_ratio": round(named / max(len(chunks), 1), 3),
                "toc_pages": toc_pages, "ocr_pages": ocr_pages,
                "sample_sections": [c["section"] for c in chunks[:5]],
            }
            summary.append(row)
            log(f'{doc_id:24s} {dt:5.1f}s ch={row["chunks"]:3d} par={row["parents"]:3d} '
                f'body={row["avg_body"]}/{row["min_body"]}/{row["max_body"]} '
                f'figs={row["figs_v2"]}/{row["figs_v1"]}(same {row["fig_id_common"]}, used {len(used_figs)}) '
                f'sec%={row["named_section_ratio"]} orp={orphan_num} toc={toc_leak} boil={boiler_leak} '
                f'maxF={max_figs} pBad={orphan_parent_ref} tocP={toc_pages} sec样例={row["sample_sections"][:3]}')
        except Exception:
            tb = traceback.format_exc()
            errors.append({"doc_id": doc_id, "tb": tb})
            log(f"ERROR {doc_id}:\n{tb}")

    with open(os.path.join(out_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_root, "errors.json"), "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    log(f"TOTAL {time.time()-t_all:.1f}s docs_ok={len(summary)} errors={len(errors)} "
        f"chunks={sum(r['chunks'] for r in summary)} parents={sum(r['parents'] for r in summary)} "
        f"figs_v2={sum(r['figs_v2'] for r in summary)} used_figs={sum(r['figs_used_in_chunks'] for r in summary)}")
    log("DONE")
    logf.close()
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
