"""标定 min_chunk_score：列出 20 题各自的 top-1 相似度，看相关/无关的分界在哪。"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.retrieval import store_router

idx = store_router.get_index(store_router.pop_store_id_arg())
cases = json.load(open(os.path.join(ROOT, "configs", "eval_questions.json"),
                       encoding="utf-8"))["cases"]

rel, irr, amb = [], [], []
print("%-5s %-38s %-8s %s" % ("id", "question", "top1", "top1 文档"))
for c in cases:
    q = (c["question"] or "").strip()
    if not q:
        print("%-5s %-38s %-8s %s" % (c["id"], "(空输入)", "-", "-"))
        continue
    hits = idx.search_chunks(q, k=6, doc_filter=c.get("doc_filter") or None)
    if not hits:
        print("%-5s %-38s %-8s %s" % (c["id"], q[:36], "无", "-"))
        continue
    top = hits[0]
    flag = ""
    if c.get("expected_doc_id"):
        ok = top["doc_id"] == c["expected_doc_id"]
        flag = "" if ok else "  ← 文档不对"
        rel.append(top["score"])
    elif c.get("category") == "无关问题":
        irr.append(top["score"])
    else:
        # Q20 跨产品歧义题（无 expected_doc_id、也不是无关题）：单列，不参与分界
        amb.append(top["score"])
        flag = "  （歧义题，不计入分界）"
    print("%-5s %-38s %.3f    %s%s" % (c["id"], q[:36], top["score"], top["doc_id"], flag))

print()
print("相关题 top-1：min=%.3f  max=%.3f  n=%d" % (min(rel), max(rel), len(rel)))
if irr:
    print("无关题 top-1：min=%.3f  max=%.3f  n=%d" % (min(irr), max(irr), len(irr)))
    gap_lo, gap_hi = max(irr), min(rel)
    print("分界区间：(%.3f, %.3f)  建议阈值 = %.2f" % (gap_lo, gap_hi, (gap_lo + gap_hi) / 2))
if amb:
    print("歧义题 top-1（单列）：%s" % ", ".join("%.3f" % s for s in amb))
