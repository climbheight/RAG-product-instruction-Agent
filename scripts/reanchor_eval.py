"""重锚评测集 _source_chunk：切分重建后 chunk_id 会重编号，锚点需重新定位。

用法：python scripts/reanchor_eval.py [--dry-run]
规则：在 expected_doc_id 的新 chunks.jsonl 里找**包含全部 must_contain 词**的块，
跳过目录页（section=目录，目录里的关键词不是操作依据），
取第一个命中块更新 _source_chunk/_source_section；找不到则报告并不改动（不编造锚点）。
numbers_must_appear 若不在锚点原文中则清空（2026-12-28：Q15 的「30 秒」无依据被清）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "configs", "eval_questions.json")
EXTRACTED = os.path.join(ROOT, "data", "extracted")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(EVAL, encoding="utf-8") as f:
        data = json.load(f)

    changed, missing = [], []
    for c in data["cases"]:
        terms = c.get("must_contain") or []
        doc = c.get("expected_doc_id")
        if not terms or not doc:
            continue
        path = os.path.join(EXTRACTED, doc, "chunks.jsonl")
        if not os.path.exists(path):
            missing.append((c["id"], "chunks.jsonl 不存在"))
            continue
        with open(path, encoding="utf-8") as f:
            chunks = [json.loads(l) for l in f if l.strip()]
        hit = next((ch for ch in chunks
                    if ch.get("section") != "目录"
                    and all(t in ch["text"] for t in terms)), None)
        if hit is None:
            missing.append((c["id"], "无块包含全部 must_contain"))
            continue
        if hit["chunk_id"] != c.get("_source_chunk") or hit.get("section", "") != c.get("_source_section"):
            changed.append((c["id"], c.get("_source_chunk"), hit["chunk_id"]))
            c["_source_chunk"] = hit["chunk_id"]
            c["_source_section"] = hit.get("section", "")
        # 数字断言必须逐字出现在锚点里；不满足就清空（旧值多为正则抓的无关数字）
        bad_nums = [n for n in (c.get("numbers_must_appear") or []) if n not in hit["text"]]
        if bad_nums:
            c["numbers_must_appear"] = [n for n in (c.get("numbers_must_appear") or [])
                                        if n in hit["text"]]
            print("%s 清空无依据数字断言: %s" % (c["id"], bad_nums))

    for cid, old, new in changed:
        print("%s: %s -> %s" % (cid, old, new))
    for cid, why in missing:
        print("MISSING %s: %s" % (cid, why))
    if not args.dry_run and changed:
        with open(EVAL, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print("已写回 %s（%d 处更新）" % (EVAL, len(changed)))
    print("changed=%d missing=%d" % (len(changed), len(missing)))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())