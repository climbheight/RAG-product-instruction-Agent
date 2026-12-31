"""切分策略测试：前置页过滤 / 章节父子索引 / 尺寸不变量。

全部用合成元素，不依赖 PDF / 嵌入模型 / 向量库，可进 CI。
对应 docs/chunking-strategy.md 的设计断言。
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ingestion.chunker import (  # noqa: E402
    build_units, chunk_units, parents_from_units,
)
from src.ingestion.frontmatter import (  # noqa: E402
    classify_page, is_copyright_block,
)
from src.ingestion.schema import Element  # noqa: E402


def _el(text, page=1, heading=False, kind="text", fid=""):
    return Element(kind=kind, page=page, bbox=(0.0, 0.0, 100.0, 100.0),
                   text=text, is_heading=heading, figure_id=fid or None)


class TestFrontmatter(unittest.TestCase):
    def test_toc_spaced_dot_leaders(self):
        """联想实测形态：单点+空格交替、span 拼接无换行、页码不在行尾。"""
        block = ("计算机电池放电很快. . . . . . . . . 57"
                 "电池校准问题.............57"
                 "计算机没有电. . . . . . . . . 58"
                 "显示问题.............59蓝屏.................59"
                 "黑屏.................60")
        self.assertEqual(classify_page(5, [(block, 10.0)], 10.0), "toc")

    def test_toc_title_with_page_numbers(self):
        block = "目录\n第一章 概述\n第二章 安装"
        nums = "1\n5\n12\n18"
        self.assertEqual(classify_page(2, [(block, 14.0), (nums, 10.0)], 10.0), "toc")

    def test_body_not_misclassified(self):
        body = ("首次使用前请充满电。充电时指示灯闪烁，充满后常亮。"
                "若长时间不使用，请每三个月补充一次电量以保护电池。")
        self.assertEqual(classify_page(8, [(body, 10.0)], 10.0), "body")

    def test_cover_first_page(self):
        cover = "Roborock G10S Pro\n扫地机器人\n使用说明书"
        self.assertEqual(classify_page(1, [(cover, 24.0)], 10.0), "cover")
        # 同样内容出现在正文深处不算封面
        self.assertEqual(classify_page(9, [(cover, 24.0)], 10.0), "body")

    def test_copyright_block(self):
        self.assertTrue(is_copyright_block("版权所有 © 2024 某某公司。侵权必究。"))
        self.assertTrue(is_copyright_block("有限权利声明：依照 GSA 合同提供……"))
        # 长正文含"保修"字样不应被整块剔除
        long_policy = "保修政策说明。" * 60
        self.assertFalse(is_copyright_block(long_policy))


class TestParentChild(unittest.TestCase):
    def _elements(self):
        els = [_el("快速入门", page=3, heading=True)]
        els += [_el("开箱后请核对清单。" * 6, page=3)]
        els += [_el("充电座摆放", page=4, heading=True)]
        els += [_el("充电座应靠墙放置，前方预留一米空间。" * 5, page=4)]
        return els

    def test_every_chunk_has_valid_parent(self):
        units = build_units(self._elements())
        parents = parents_from_units(units, "d1", "测试手册", "测试产品")
        chunks = chunk_units(units, "d1", "测试手册", "测试产品")
        # 反向连接回填（与 build_index.run_one 同逻辑）
        pmap = {p.parent_id: p for p in parents}
        for c in chunks:
            for pid in (c.parent_ids or [c.parent_id]):
                if pid in pmap and c.chunk_id not in pmap[pid].chunk_ids:
                    pmap[pid].chunk_ids.append(c.chunk_id)
        pids = set(pmap)
        self.assertTrue(chunks)
        for c in chunks:
            self.assertIn(c.parent_id, pids, "chunk 必须挂在存在的父块上")
        # 反向连接完整
        connected = {cid for p in parents for cid in p.chunk_ids}
        self.assertEqual(connected, {c.chunk_id for c in chunks})

    def test_parent_contains_child_core(self):
        """small-to-big 的前提：子块触碰的全部父块并集包含子块正文。"""
        import re
        units = build_units(self._elements())
        parents = {p.parent_id: p for p in
                   parents_from_units(units, "d1", "测试手册", "测试产品")}
        chunks = chunk_units(units, "d1", "测试手册", "测试产品")
        fig = re.compile(r"\[\[FIG:[^\]]+\]\]")
        for c in chunks:
            self.assertTrue(c.parent_ids)
            union = "".join(fig.sub("", parents[pid].text).replace("\n", "")
                            for pid in c.parent_ids)
            core = fig.sub("", c.text).replace("\n", "")
            self.assertIn(core, union)

    def test_oversized_section_split_into_parts(self):
        els = [_el("超长小节", heading=True)]
        els += [_el("这是小节里的一句正常说明文字。" * 8, page=i) for i in range(1, 17)]
        units = build_units(els)
        parents = parents_from_units(units, "d1", "t", "p", max_parent=1500)
        self.assertGreater(len(parents), 1)
        for p in parents:
            self.assertLessEqual(p.char_count, 1500 + 60)  # 单元边界容忍一句


class TestSizeInvariant(unittest.TestCase):
    def test_no_chunk_exceeds_max_even_for_toc_like_block(self):
        """无逗号点线长块：二级切分+硬截兜底，任何 chunk 不超 max_size。"""
        toc_like = "".join("问题%d. . . . . . . . . %d" % (i, i) for i in range(120))
        els = [_el(toc_like, page=6)]
        units = build_units(els)
        parents_from_units(units, "d1", "t", "p")
        chunks = chunk_units(units, "d1", "t", "p", min_size=300, max_size=480, overlap=80)
        self.assertTrue(chunks)
        for c in chunks:
            self.assertLessEqual(c.char_count, 480)

    def test_figure_atomicity_kept(self):
        els = [_el("步骤一", heading=True),
               _el("", kind="figure", fid="f1"),
               _el("按下图所示连接电源。" * 10)]
        units = build_units(els)
        parents_from_units(units, "d1", "t", "p")
        chunks = chunk_units(units, "d1", "t", "p")
        with_fig = [c for c in chunks if "f1" in c.figure_ids]
        self.assertEqual(len(with_fig), 1, "图必须原子绑定在唯一 chunk")
        self.assertIn("[[FIG:f1]]", with_fig[0].text)


class TestParentExpansion(unittest.TestCase):
    """图内 small-to-big 回退：并集 → 多数父块优先贪心累加 → 子块。"""

    def _agent(self, parents):
        from src.agent.graph import ManualAgent
        from src.llm.base import MockLLM

        class Idx:
            def search_chunks(self, query, k=6, doc_filter=None):
                return [{"chunk_id": "c1", "doc_id": "d1", "product": "p",
                         "section": "s", "page_start": 1, "score": 0.85,
                         "text": "子块正文。" * 40, "figure_ids": [],
                         "parent_id": "p2", "parent_ids": ["p1", "p2", "p3"]}]

            def get_parents(self, ids):
                return {i: parents[i] for i in ids if i in parents}

            def collect_candidates(self, hits, min_pool=12):
                return []

            def rerank_figures(self, *a, **k):
                return []

        return ManualAgent(Idx(), MockLLM())

    @staticmethod
    def _par(pid, n):
        return {"parent_id": pid, "text": "父块%s内容。" % pid * n,
                "figure_ids": []}

    def test_union_within_budget(self):
        pars = {"p1": self._par("p1", 10), "p2": self._par("p2", 10),
                "p3": self._par("p3", 10)}
        st = self._agent(pars).ask("测试问题")
        block = st["context_blocks"][0]
        self.assertIn("父块p1内容", block)
        self.assertIn("父块p3内容", block)

    def test_union_over_budget_greedy_majority_first(self):
        # 并集 1200 超 1000 预算；多数父块 p2 优先，再按触碰顺序累加 p1，p3 装不下
        pars = {"p1": self._par("p1", 80), "p2": self._par("p2", 60),
                "p3": self._par("p3", 60)}
        st = self._agent(pars).ask("测试问题")
        block = st["context_blocks"][0]
        self.assertIn("父块p2内容", block)   # 多数父块（事实所在）必须在
        self.assertIn("父块p1内容", block)
        self.assertNotIn("父块p3内容", block)

    def test_no_parent_falls_back_to_child(self):
        st = self._agent({}).ask("测试问题")
        self.assertIn("子块正文", st["context_blocks"][0])


if __name__ == "__main__":
    unittest.main()