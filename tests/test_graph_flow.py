"""编排图流转测试：用假 index + MockLLM，不依赖嵌入/向量库。

验证：
- 10 节点图能编译
- 四类输入走对路径（空问题 / 无关 / 正常 / 数值守卫触发）
- ErrorInfo 结构化，不再靠字符串匹配
- trace 区分 program / model
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.agent.graph import ManualAgent          # noqa: E402
from src.agent.graph import split_subtasks        # noqa: E402
from src.llm.base import MockLLM                 # noqa: E402


class FakeIndex:
    """按问题返回可控的检索结果。"""

    def __init__(self, hits=None, with_figures=False, source_root=None):
        self.hits = hits or []
        self.with_figures = with_figures
        if source_root is not None:
            self.source_root = source_root

    def search_chunks(self, query, k=6, doc_filter=None):
        return self.hits

    def collect_candidates(self, hits, min_pool=12):
        return ["f1"] if self.with_figures else []

    def rerank_figures(self, query, cand_ids, top_k=2, threshold=0.42):
        return [{"figure_id": "f1", "path": "x.png", "doc_id": "d1",
                 "score": 0.9, "doc_title": "测试"}] if cand_ids else []


GOOD_HITS = [{
    "chunk_id": "c1", "doc_id": "d1", "product": "测试产品",
    "section": "使用", "page_start": 1, "score": 0.85,
    "text": "长按电源键 3 秒开机。", "figure_ids": [],
}]


class TestGraphFlow(unittest.TestCase):
    def test_empty_question(self):
        agent = ManualAgent(FakeIndex(), MockLLM())
        st = agent.ask("   ")
        self.assertEqual(st["error"]["code"], "EMPTY_QUESTION")
        self.assertIn("fallback", st["path"])
        self.assertIn("请先输入问题", st["final_reply"])

    def test_no_relevant(self):
        agent = ManualAgent(FakeIndex([]), MockLLM())
        st = agent.ask("红楼梦里贾宝玉为什么出家？")
        self.assertEqual(st["error"]["code"], "NO_RELEVANT_CHUNK")
        self.assertIn("fallback", st["path"])

    def test_normal_path(self):
        agent = ManualAgent(FakeIndex(GOOD_HITS), MockLLM())
        st = agent.ask("怎么开机？")
        self.assertIn("generate", st["path"])
        self.assertIn("verify_citation", st["path"])
        self.assertTrue(st.get("final_reply"))
        kinds = {t["kind"] for t in st["trace"]}
        self.assertEqual(kinds, {"program", "model"})

    def test_medium_uses_strict(self):
        hits = [dict(GOOD_HITS[0], score=0.60)]
        agent = ManualAgent(FakeIndex(hits), MockLLM())
        st = agent.ask("怎么开机？")
        self.assertIn("generate_strict", st["path"])

    def test_figures_included(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "d1"), exist_ok=True)
            with open(os.path.join(td, "d1", "x.png"), "wb") as fh:
                fh.write(b"\x89PNG\r\n\x1a\n")
            agent = ManualAgent(FakeIndex(GOOD_HITS, with_figures=True, source_root=td), MockLLM())
            st = agent.ask("怎么开机？")
            self.assertIn("retrieve_images", st["path"])
            self.assertEqual(len(st["figures"]), 1)
            self.assertTrue(os.path.isfile(st["figures"][0]["abs_path"]))

    def test_missing_figure_file_not_returned_as_broken_link(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            # 空目录：磁盘上不存在 x.png，不得返回不存在的坏链路径
            agent = ManualAgent(FakeIndex(GOOD_HITS, with_figures=True, source_root=td), MockLLM())
            st = agent.ask("怎么开机？")
            self.assertIn("retrieve_images", st["path"])
            self.assertEqual(len(st["figures"]), 0)

    def test_context_text_is_passed_to_generation(self):
        from src.agent.config import AgentConfig, Flags
        cfg = AgentConfig(flags=Flags(enable_query_rewrite=False))

        class CapturingLLM(MockLLM):
            seen_prompt = ""

            def generate(self, prompt, max_new_tokens=512):
                self.seen_prompt = prompt
                return super().generate(prompt, max_new_tokens)

        llm = CapturingLLM()
        agent = ManualAgent(FakeIndex(GOOD_HITS), llm, config=cfg)
        agent.ask("它怎么开机？", context_text="它指测试产品")
        self.assertIn("【补充上下文", llm.seen_prompt)
        self.assertIn("它指测试产品", llm.seen_prompt)

    def test_query_rewrite_flag_compiles(self):
        from src.agent.config import AgentConfig, Flags
        agent = ManualAgent(FakeIndex(GOOD_HITS), MockLLM(),
                            config=AgentConfig(flags=Flags(enable_query_rewrite=True)))
        state = agent.ask("怎么开机？")
        self.assertIn("rewrite_query", state["path"])

    def test_compound_question_runs_hidden_serial_subtasks(self):
        question = "G10S Pro基座怎么搬运、加水、清洗滤网"
        tasks = split_subtasks(question)
        self.assertEqual(len(tasks), 3)

        class CountingLLM(MockLLM):
            calls = 0

            def generate(self, prompt, max_new_tokens=512):
                self.calls += 1
                return super().generate(prompt, max_new_tokens)

        llm = CountingLLM()
        agent = ManualAgent(FakeIndex(GOOD_HITS), llm)
        state = agent.ask(question)
        self.assertEqual(llm.calls, 3)
        self.assertIn("subtasks", state["path"])
        summary = next(e for e in state["trace"] if e["node"] == "subtasks")
        self.assertEqual(summary["detail"]["task_count"], 3)
        self.assertEqual(state["final_reply"].count("###"), 3)

    def test_figure_caption_is_inserted_at_chunk_marker(self):
        class FigureIndex(FakeIndex):
            def get_figures(self, ids):
                return {"f1": {"vlm_caption": "滤网清洗示意图"}}

        agent = ManualAgent(FigureIndex(), MockLLM())
        block = agent._context_for_hit(
            dict(GOOD_HITS[0], text="步骤 [[FIG:f1]] 清洗滤网。", figure_ids=["f1"]), 1)
        self.assertIn("【图示上下文：滤网清洗示意图】", block)
        self.assertNotIn("[[FIG:f1]]", block)

    def test_unsafe_compound_query_uses_normal_path(self):
        self.assertEqual(split_subtasks("请比较 G10 和 G20"), [])

    def test_partial_multitask_result_discloses_missing_subtask(self):
        class PartialIndex(FakeIndex):
            def search_chunks(self, query, k=6, doc_filter=None):
                return [] if "搬运" in query else GOOD_HITS

        agent = ManualAgent(PartialIndex(), MockLLM())
        state = agent.ask("G10S Pro基座怎么搬运、加水、清洗滤网")
        self.assertIn("未能从手册中找到足够依据", state["final_reply"])
        self.assertIn("搬运", state["final_reply"])


if __name__ == "__main__":
    unittest.main()
