"""人味针对性评测集（configs/eval_human.json）真实性与质量测试（纯本地核验，不加载模型）。"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_human_eval import nw, verify_phrase_in_page  # noqa: E402

EV_HUMAN = ROOT / "configs" / "eval_human.json"


def load_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


class TestHumanEvalGrounding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(EV_HUMAN.read_text(encoding="utf-8"))
        cls.cases = cls.data["cases"]
        cls.neg = cls.data["negatives"]
        manuals = json.loads((ROOT / "configs" / "manuals.json").read_text(encoding="utf-8"))
        cls.doc_ids = {v["doc_id"] for v in manuals.values()}
        cls.pdf_by_doc = {v["doc_id"]: ROOT / "data" / "raw_pdfs" / k for k, v in manuals.items()}

        # 预载页元素与各库单块
        cls.page_cache: dict[tuple[str, int], tuple[list[str], str]] = {}
        cls.chunks_v1: dict[str, list[str]] = {}
        cls.chunks_v2: dict[str, list[str]] = {}
        import pymupdf
        for doc_id in cls.doc_ids:
            v2_els = [e for e in load_jsonl(ROOT / "vectorstores" / "v2_section" / "extracted" / doc_id / "elements.jsonl")
                      if (e.get("type") or e.get("kind")) == "text"]
            cls.chunks_v1[doc_id] = [nw(c.get("text")) for c in load_jsonl(ROOT / "data" / "extracted" / doc_id / "chunks.jsonl")]
            cls.chunks_v2[doc_id] = [nw(c.get("text")) for c in load_jsonl(ROOT / "vectorstores" / "v2_section" / "extracted" / doc_id / "chunks.jsonl")]
            with pymupdf.open(cls.pdf_by_doc[doc_id]) as pdf:
                cls._native_pages = {}
                for pg in {int(c["page"]) for c in cls.cases if c["expected_doc_id"] == doc_id}:
                    cls._native_pages[(doc_id, pg)] = pdf[pg - 1].get_text("text") if 1 <= pg <= pdf.page_count else ""
            for pg in {int(c["page"]) for c in cls.cases if c["expected_doc_id"] == doc_id}:
                ordered = [(e.get("text") or "") for e in v2_els if (e.get("page") or e.get("page_start")) == pg]
                nat = cls._native_pages[(doc_id, pg)]
                ocr_join = "".join(ordered)
                bench = nat if len(nw(nat)) >= 30 else ocr_join
                cls.page_cache[(doc_id, pg)] = (ordered, bench)

    def test_size_and_full_16_docs_coverage(self):
        self.assertGreaterEqual(len(self.cases), 60)
        self.assertGreaterEqual(len(self.neg), 12)
        self.assertEqual({c["expected_doc_id"] for c in self.cases}, self.doc_ids,
                         "人味正例必须覆盖全部 16 份手册")

    def test_every_anchor_verified_in_declared_page_window(self):
        for c in self.cases:
            ordered, bench = self.page_cache[(c["expected_doc_id"], int(c["page"]))]
            mc = c["must_contain"][0]
            in_win, in_bench = verify_phrase_in_page(mc, ordered, bench)
            self.assertTrue(in_win, f"{c['id']} must_contain 不在连续相邻正文窗口（或混入了页码）: {mc}")
            self.assertTrue(in_bench, f"{c['id']} must_contain 不在声明页基准: {mc}")

    def test_recorded_in_single_chunk_flags_match_actual_chunks(self):
        """文件里记录的 in_v1/v2_single_chunk 字段必须与实际 chunks.jsonl 一致（防造假元数据）。"""
        for c in self.cases:
            mc = nw(c["must_contain"][0])
            real_v1 = any(mc in t for t in self.chunks_v1[c["expected_doc_id"]])
            real_v2 = any(mc in t for t in self.chunks_v2[c["expected_doc_id"]])
            self.assertEqual(c["in_v1_single_chunk"], real_v1, f"{c['id']} v1 单块记录不实")
            self.assertEqual(c["in_v2_single_chunk"], real_v2, f"{c['id']} v2 单块记录不实")

    def test_check_terms_core_word_from_page_text(self):
        for c in self.cases:
            self.assertTrue(c.get("check_any_of"), f"{c['id']} 缺评分特征词")
            verbatim = c.get("check_verbatim_from_source") or []
            self.assertGreaterEqual(len(verbatim), 1, f"{c['id']} 没有逐字出自原文的评分词")
            _, bench = self.page_cache[(c["expected_doc_id"], int(c["page"]))]
            for vw in verbatim:
                self.assertIn(nw(vw).lower(), nw(bench).lower(), f"{c['id']} 评分核心词 {vw} 不在页原文中")

    def test_no_overlap_with_old_sets_and_natural_diversity(self):
        def qk(s):
            return re.sub(r"[\s？?。，,！!啊呀呢吧嘛]", "", s or "")

        old_keys = set()
        for fn in ("eval_questions.json", "eval_expanded.json"):
            d = json.loads((ROOT / "configs" / fn).read_text(encoding="utf-8"))
            for arr in ("cases", "negatives", "ambiguous"):
                for it in d.get(arr, []):
                    old_keys.add(qk(it["question"]))
        own_keys = set()
        for c in self.cases + self.neg:
            k = qk(c["question"])
            self.assertNotIn(k, old_keys, f"与旧评测集重复: {c['id']} {c['question']}")
            self.assertNotIn(k, own_keys, f"自身内部重复: {c['id']}")
            own_keys.add(k)

        # 人味多样性：以书面模板词「如何」开头的比例应明显低于机械生成题库（<25%）
        starts_how = sum(1 for c in self.cases if c["question"].startswith("如何"))
        self.assertLess(starts_how / len(self.cases), 0.25)
        avg_len = sum(len(c["question"]) for c in self.cases) / len(self.cases)
        self.assertGreater(avg_len, 22, "问题过短，不像真实场景提问")


if __name__ == "__main__":
    unittest.main()
