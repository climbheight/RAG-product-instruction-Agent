"""clean_answer 相邻去重测试（修掉全局 seen 误删合法重复的问题）。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.llm.base import clean_answer  # noqa: E402


class TestCleanAnswer(unittest.TestCase):
    def test_adjacent_duplicate_removed(self):
        text = "1. 按下电源键\n2. 按下电源键\n3. 选择语言"
        self.assertEqual(clean_answer(text), "1. 按下电源键\n3. 选择语言")

    def test_non_adjacent_duplicate_kept(self):
        """修掉的核心 bug：不同步骤文字相同但被中间内容隔开，必须保留。"""
        text = "1. 按下确认键\n2. 长按电源键\n3. 按下确认键"
        self.assertEqual(clean_answer(text), text)

    def test_bare_number_removed(self):
        text = "1. 开机\n2.\n3. 关机"
        self.assertEqual(clean_answer(text), "1. 开机\n3. 关机")

    def test_disabled(self):
        text = "1. 开机\n2. 开机"
        self.assertEqual(clean_answer(text, enabled=False), text)

    def test_empty(self):
        self.assertEqual(clean_answer(""), "")


if __name__ == "__main__":
    unittest.main()
