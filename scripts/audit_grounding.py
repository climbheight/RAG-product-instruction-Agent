"""验收审计：评测集逐题对真实数据核验 + 库规模统计（只读，不改任何数据）。

用法：.venv/Scripts/python.exe scripts/audit_grounding.py
输出：stdout（可重定向存档）

核验三件事：
1. eval_questions.json 每题的 must_contain / numbers_must_appear 是否逐字存在于
   _source_chunk 指向的 chunks.jsonl 真实片段；锚点 chunk 是否还在库里。
2. 同一锚点片段是否真实写进了 Chroma 向量库（sqlite 直查，不加载模型）。
3. README 宣称的库规模（1833 chunks / 849 figures / 1242 页等）与落盘数据是否一致。
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED = os.path.join(ROOT, "data", "extracted")
CONFIGS = os.path.join(ROOT, "configs")
VS = os.path.join(ROOT, "vectorstore", "chroma.sqlite3")

FIG_RE = re.compile(r"\[\[FIG:[^\]]+\]\]")


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    manuals = json.load(open(os.path.join(CONFIGS, "manuals.json"), encoding="utf-8"))
    doc_ids = [v["doc_id"] for v in manuals.values()]
    ev = json.load(open(os.path.join(CONFIGS, "eval_questions.json"), encoding="utf-8"))

    # ---------- 1. 全库统计 ----------
    print("=" * 72)
    print("1) 落盘数据统计（data/extracted/*/chunks.jsonl / figures.jsonl / report.json）")
    total_chunks = total_figs = total_pages = 0
    over480 = with_fig = 0
    maxlen = 0
    per_doc = {}
    all_chunks = {}
    for d in doc_ids:
        cp = os.path.join(EXTRACTED, d, "chunks.jsonl")
        fp = os.path.join(EXTRACTED, d, "figures.jsonl")
        rp = os.path.join(EXTRACTED, d, "report.json")
        chunks = load_jsonl(cp) if os.path.exists(cp) else []
        figs = load_jsonl(fp) if os.path.exists(fp) else []
        rep = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else {}
        stats = rep.get("stats", {})
        pages = stats.get("pages") or 0
        if not pages and chunks:
            pages = max(c.get("page_end", 0) for c in chunks)
        total_chunks += len(chunks)
        total_figs += len(figs)
        total_pages += pages
        for c in chunks:
            t = c.get("text", "")
            maxlen = max(maxlen, len(t))
            if len(t) > 480:
                over480 += 1
            if c.get("figure_ids"):
                with_fig += 1
        per_doc[d] = (len(chunks), len(figs), pages)
        all_chunks[d] = {c.get("chunk_id"): c for c in chunks}
    print("%-28s %8s %8s %6s" % ("doc_id", "chunks", "figures", "pages"))
    for d, (nc, nf, pg) in per_doc.items():
        print("%-28s %8d %8d %6d" % (d, nc, nf, pg))
    print("TOTAL chunks=%d figures=%d pages=%d | maxlen=%d over480=%d with_fig=%d"
          % (total_chunks, total_figs, total_pages, maxlen, over480, with_fig))
    print("report.json 字段样例:", list(rep.keys()))

    # 剥掉 FIG 占位符后的长度（README 宣称的 ≤480 硬不变量口径）
    smax = sover = 0
    over_examples = []
    for d in doc_ids:
        for c in all_chunks[d].values():
            n = len(FIG_RE.sub("", c.get("text", "")))
            smax = max(smax, n)
            if n > 480:
                sover += 1
                if len(over_examples) < 5:
                    over_examples.append((c.get("chunk_id"), n))
    print("剥FIG后: maxlen=%d over480=%d 示例=%s" % (smax, sover, over_examples))

    # 图片去重/无效标记是否真的落盘
    dup = invalid = empty_st = 0
    for d in doc_ids:
        for f in load_jsonl(os.path.join(EXTRACTED, d, "figures.jsonl")):
            if (f.get("duplicate_of") or "").strip():
                dup += 1
            if (f.get("vlm_caption") or "").startswith("无效图块"):
                invalid += 1
            if not (f.get("search_text") or "").strip():
                empty_st += 1
    print("figures.jsonl 标记: duplicate_of=%d 无效图块=%d 空search_text=%d → 预期入库=%d"
          % (dup, invalid, empty_st, total_figs - dup - invalid - empty_st))

    # 前置页过滤统计（目录/封面是否真被剔除）
    print("%-28s %6s %6s %6s" % ("doc_id", "toc页", "cover页", "ocr页"))
    for d in doc_ids:
        rp = os.path.join(EXTRACTED, d, "report.json")
        s = json.load(open(rp, encoding="utf-8")).get("stats", {}) if os.path.exists(rp) else {}
        print("%-28s %6s %6s %6s" % (d, s.get("toc_pages"), s.get("cover_pages"), s.get("ocr_pages")))

    # ---------- 2. Chroma 向量库直查 ----------
    print("=" * 72)
    print("2) Chroma sqlite 直查（vectorstore/chroma.sqlite3）")
    con = sqlite3.connect(VS)
    cur = con.cursor()
    try:
        rows = cur.execute(
            "SELECT c.name, COUNT(e.id) FROM collections c "
            "JOIN segments s ON s.collection=c.id "
            "JOIN embeddings e ON e.segment_id=s.id "
            "WHERE s.scope='VECTOR' GROUP BY c.name").fetchall()
        if not rows:
            print("VECTOR join 无结果，segments scope 分布:",
                  cur.execute("SELECT scope, COUNT(*) FROM segments GROUP BY scope").fetchall())
            rows = cur.execute(
                "SELECT c.name, COUNT(e.id) FROM collections c "
                "JOIN segments s ON s.collection=c.id "
                "JOIN embeddings e ON e.segment_id=s.id GROUP BY c.name").fetchall()
        for name, n in rows:
            print("collection %-20s embeddings=%d" % (name, n))
    except sqlite3.Error as e:
        print("join 查询失败(%s)，回退逐表计数:" % e)
        for (name,) in cur.execute("SELECT name FROM collections").fetchall():
            print("collection:", name)
        print("embeddings total:", cur.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])

    # 锚点 chunk 是否真在向量库里，文本是否与 chunks.jsonl 一致（剥 FIG 占位符后比）
    print("-" * 72)
    print("锚点 chunk 在向量库中的存在性与文本一致性：")
    store_docs = {}
    try:
        for eid, doc in cur.execute(
                "SELECT e.embedding_id, em.string_value FROM embeddings e "
                "JOIN embedding_metadata em ON em.id=e.id "
                "WHERE em.key='chroma:document'"):
            store_docs[eid] = doc
    except sqlite3.Error as e:
        print("读取 chroma:document 失败:", e)
    print("向量库中带正文的条目数:", len(store_docs))

    # ---------- 3. 评测集逐题核验 ----------
    print("=" * 72)
    print("3) 评测集逐题核验（must_contain / numbers_must_appear / 锚点存在性）")
    problems = []
    for c in ev["cases"]:
        cid = c["id"]
        anchor = c.get("_source_chunk")
        if not anchor:
            print("[%s] 边界题（无锚点）route=%s" % (cid, c.get("expect_route", c.get("expect_single_doc_lock"))))
            continue
        d = c["expected_doc_id"]
        ch = all_chunks.get(d, {}).get(anchor)
        if ch is None:
            problems.append("%s 锚点 %s 不在 chunks.jsonl" % (cid, anchor))
            print("[%s] !! 锚点缺失 %s" % (cid, anchor))
            continue
        text = ch.get("text", "")
        miss = [a for a in c["must_contain"] if a not in text]
        nums = c.get("numbers_must_appear") or []
        nmiss = [n for n in nums if n not in text]
        in_store = anchor in store_docs
        store_match = None
        if in_store:
            expect = FIG_RE.sub("", text)
            store_match = (store_docs[anchor] or "").strip() == expect.strip()
        status = "OK" if not miss and not nmiss and in_store and store_match else "!!"
        print("[%s] %s sec=%r page=%s len=%d in_store=%s text_match=%s"
              % (cid, status, ch.get("section", ""), ch.get("page_start"), len(text), in_store, store_match))
        if miss:
            problems.append("%s must_contain 缺失 %s" % (cid, miss))
            print("    缺失片段:", miss)
        if nmiss:
            problems.append("%s numbers_must_appear 缺失 %s" % (cid, nmiss))
            print("    缺失数字:", nmiss)
        # 数字上下文：看自动抓的数字与问题是否相关
        for n in nums:
            i = text.find(n)
            if i >= 0:
                print("    数字上下文: …%s…" % text[max(0, i - 30):i + len(n) + 30].replace("\n", " "))
        # 同锚点候选有多少（gen 脚本取 matched[0]）
        matched = [k for k, v in all_chunks[d].items()
                   if all(a in (v.get("text") or "") for a in c["must_contain"])]
        if len(matched) > 1:
            print("    同含全部片段的 chunk 共 %d 个，锚点取第一个: %s" % (len(matched), matched[:5]))
        # 全文打印供人工判断语义相关性
        print("    锚点全文: %s" % text.replace("\n", " ")[:400])

    print("=" * 72)
    print("问题汇总:", problems if problems else "无（全部锚点逐字命中且与向量库一致）")
    con.close()


if __name__ == "__main__":
    main()