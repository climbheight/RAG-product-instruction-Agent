"""状态契约与条件边测试（纯逻辑，不需要 langgraph 之外的重依赖）。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.agent.config import load_config          # noqa: E402
from src.agent.state import make_error, ok_error  # noqa: E402
from src.agent.verify import verify_citation      # noqa: E402


class TestConfig(unittest.TestCase):
    def test_defaults(self):
        c = load_config()
        self.assertAlmostEqual(c.thresholds.min_chunk_score, 0.56)
        self.assertAlmostEqual(c.thresholds.figure_score, 0.42)
        self.assertEqual(c.model.default, "qwen3-4b")
        self.assertFalse(c.flags.enable_query_rewrite)

    def test_qwen3_no_clean(self):
        c = load_config()
        self.assertFalse(c.flags.clean_answer_by_model.get("qwen3-0.6b"))


class TestState(unittest.TestCase):
    def test_error_struct(self):
        e = make_error("EMPTY_QUESTION", "validate_input", "空")
        self.assertEqual(e["code"], "EMPTY_QUESTION")
        self.assertEqual(e["stage"], "validate_input")
        self.assertEqual(ok_error()["code"], "OK")


class TestVerify(unittest.TestCase):
    def test_numbers_guard(self):
        """答案里出现手册外数值 → 硬失败。"""
        cfg = load_config().thresholds
        blocks = ["[1] （产品 / 章节 / 第2页）\n长按电源键 3 秒开机。"]
        answer = "长按电源键 9 秒开机。"
        r = verify_citation(answer, blocks, cfg)
        self.assertFalse(r["passed"])
        self.assertTrue(r["foreign_numbers"])

    def test_pass(self):
        cfg = load_config().thresholds
        blocks = ["[1] （产品 / 章节 / 第2页）\n长按电源键 3 秒开机。"]
        answer = "长按电源键 3 秒开机。"
        r = verify_citation(answer, blocks, cfg)
        self.assertTrue(r["passed"])
        self.assertEqual(r["foreign_numbers"], [])


if __name__ == "__main__":
    unittest.main()
