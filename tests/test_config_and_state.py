"""配置与状态结构测试（不依赖真实模型/向量库）。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.agent.config import load_config, Thresholds, REPLIES  # noqa: E402
from src.agent.state import AgentState, make_error, ok_error  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = load_config()
        self.assertAlmostEqual(cfg.thresholds.min_chunk_score, 0.56)
        self.assertAlmostEqual(cfg.thresholds.figure_score, 0.42)
        self.assertEqual(cfg.model.default, "qwen3-4b")
        self.assertFalse(cfg.model.enable_thinking)
        self.assertFalse(cfg.flags.clean_answer_by_model.get("qwen3-0.6b", True))

    def test_thresholds_order(self):
        cfg = load_config()
        self.assertLess(cfg.thresholds.min_chunk_score,
                        cfg.thresholds.medium_chunk_score)

    def test_replies_cover_all_codes(self):
        for code in ("EMPTY_QUESTION", "RETRIEVE_ERROR", "GENERATE_ERROR",
                     "NO_RELEVANT_CHUNK", "CITATION_CHECK_FAILED"):
            self.assertIn(code, REPLIES)
            self.assertTrue(REPLIES[code])


class TestState(unittest.TestCase):
    def test_error_structure(self):
        e = make_error("RETRIEVE_ERROR", "retrieve", ValueError("boom"))
        self.assertEqual(e["code"], "RETRIEVE_ERROR")
        self.assertEqual(e["stage"], "retrieve")
        self.assertIn("boom", e["message"])
        self.assertEqual(ok_error()["code"], "OK")

    def test_reducer_channels(self):
        # Annotated[list, operator.add] 必须能被 LangGraph 识别
        fields = AgentState.__annotations__
        for key in ("path", "route", "trace"):
            self.assertIn(key, fields)


if __name__ == "__main__":
    unittest.main()
