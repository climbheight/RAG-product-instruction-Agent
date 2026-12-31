"""扩充标定集完整性测试：防编造（每条正例的依据必须逐字来自原文）。

tests/test_hybrid_retrieval.py 已覆盖检索算法；这里守住“扩充样例本身是真的”：
  - 127 条正例、30 条负例、10 条歧义，来自评测源库（默认 v1-legacy，RAG_EVAL_STORE 可覆盖）的真实 chunk；
  - 正例的 evidence 去空白后必须是 source_chunk 原文的子串；
  - source_chunk 必须存在且属于 expected_doc_id；
  - 与 20 题回归集、彼此之间不重复。
"""
import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EXPANDED = os.path.join(ROOT, "configs", "eval_expanded.json")
EVAL = os.path.join(ROOT, "configs", "eval_questions.json")

from src.retrieval import store_router  # noqa: E402
from tests.store_test_config import EVAL_SOURCE_STORE_ID, chunks_dir_for  # noqa: E402
EXTRACTED = chunks_dir_for(EVAL_SOURCE_STORE_ID)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _qkey(s: str) -> str:
    return re.sub(r"[\s？?。，,]", "", s or "")


class TestExpandedEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.load(open(EXPANDED, encoding="utf-8"))
        cls.pos = cls.data["cases"]
        cls.neg = cls.data["negatives"]

    def test_size(self):
        self.assertGreaterEqual(len(self.pos), 100)
        self.assertGreaterEqual(len(self.neg), 25)
        self.assertGreaterEqual(len(self.data.get("ambiguous", [])), 10)

    def test_evidence_verbatim_from_source_chunk(self):
        cache = {}
        for c in self.pos:
            doc = c["expected_doc_id"]
            self.assertEqual(c["doc_filter"], [doc])
            if doc not in cache:
                path = os.path.join(EXTRACTED, doc, "chunks.jsonl")
                cache[doc] = {}
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            row = json.loads(line)
                            cache[doc][row["chunk_id"]] = row["text"]
            text = cache[doc].get(c["source_chunk"])
            self.assertIsNotNone(text, "%s 的 source_chunk 不存在" % c["id"])
            self.assertIn(_norm(c["evidence"]), _norm(text),
                          "%s 的 evidence 不在原文 chunk 中" % c["id"])

    def test_no_duplicate_questions(self):
        with open(EVAL, encoding="utf-8") as fh:
            old = {_qkey(c["question"]) for c in json.load(fh)["cases"]}
        seen = set()
        for c in self.pos:
            k = _qkey(c["question"])
            self.assertNotIn(k, old, "正例与 20 题回归集重复: %s" % c["id"])
            self.assertNotIn(k, seen, "正例内部重复: %s" % c["id"])
            seen.add(k)


if __name__ == "__main__":
    unittest.main()