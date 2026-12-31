"""混合检索（词面覆盖 + 双条件门控）的纯逻辑测试，不依赖向量库/模型。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.retrieval.lexical import LexicalIndex  # noqa: E402
from src.agent.graph import ManualAgent         # noqa: E402
from src.llm.base import MockLLM                # noqa: E402
from src.agent.config import load_config        # noqa: E402


class TestLexicalIndex(unittest.TestCase):
    def setUp(self):
        self.ids = ["d1", "d2", "d3"]
        self.docs = [
            "首次使用请先移除云台保护锁扣，再展开飞行器。",
            "高级智能返航会在电量不足时自动触发。",
            "充电盒可为发射器和接收器充电并自动配对。",
        ]
        self.lex = LexicalIndex(self.ids, self.docs)

    def test_relevant_doc_ranks_first(self):
        cov = self.lex.coverage("无人机首次使用需要移除什么？")
        top = int(cov.argmax())
        self.assertEqual(self.ids[top], "d1")
        self.assertGreater(float(cov[top]), 0.25)

    def test_unrelated_query_stays_below_gate(self):
        cov = self.lex.coverage("红楼梦里贾宝玉为什么出家？")
        self.assertLess(float(cov.max()), 0.25)

    def test_empty_query_is_all_zero(self):
        cov = self.lex.coverage("")
        self.assertEqual(float(cov.max()), 0.0)


class _FakeIndex:
    def __init__(self, hits):
        self.hits = hits
        self.called_hybrid = False

    def search_chunks(self, query, k=6, doc_filter=None):
        return self.hits

    def collect_candidates(self, hits, min_pool=12):
        return []

    def rerank_figures(self, *a, **k):
        return []


class TestDualGate(unittest.TestCase):
    def test_low_cosine_high_lexical_passes_gate(self):
        hit = {"chunk_id": "c1", "doc_id": "d1", "product": "测试产品",
               "section": "使用", "page_start": 1, "score": 0.47,
               "lexical_coverage": 0.34, "text": "首次使用请移除云台保护锁扣。",
               "figure_ids": []}
        st = ManualAgent(_FakeIndex([hit]), MockLLM()).ask("首次使用需要移除什么？")
        self.assertIn("generate_strict", st["path"])
        self.assertNotIn("fallback", st["path"])

    def test_low_cosine_low_lexical_still_falls_back(self):
        hit = dict({"chunk_id": "c1", "doc_id": "d1", "product": "测试产品",
                    "section": "使用", "page_start": 1, "score": 0.47,
                    "lexical_coverage": 0.10,
                    "text": "首次使用请移除云台保护锁扣。", "figure_ids": []})
        st = ManualAgent(_FakeIndex([hit]), MockLLM()).ask("首次使用需要移除什么？")
        self.assertIn("fallback", st["path"])
        self.assertEqual(st["error"]["code"], "NO_RELEVANT_CHUNK")

    def test_hybrid_flag_default_on(self):
        cfg = load_config()
        self.assertTrue(cfg.flags.enable_hybrid_retrieval)
        self.assertAlmostEqual(cfg.thresholds.min_lexical_coverage, 0.25)


if __name__ == "__main__":
    unittest.main()
