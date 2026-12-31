"""切分器 v2 与解析清洗纯函数单元测试（不依赖向量库/OCR，秒级运行）。"""
from __future__ import annotations

import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.ingestion.schema import Element
from src.ingestion.chunker_v2 import heading_level, build_units, chunk_document_v2
from src.ingestion.parser_v2 import _is_toc_v2, PURE_LEADER_RE
from src.ingestion.layout import Rect
from src.ingestion.search_text import strip_fig_marks


class TestHeadingLevelV2(unittest.TestCase):
    def test_junk_and_half_sentences_not_heading(self):
        for bad in ["5.", "ll 100", "Fll 100", "字太小看不清、", "新手机拿到手里，",
                    "前往设置 > 隐私 > 权限管理", "1.5米", "19:30", "+12L+12R", "安全隐私篇"]:
            lvl = heading_level(bad, 12.0, 12.0, False)
            self.assertEqual(lvl, 0, f"{bad!r} 不应判为标题，得到 {lvl}")

    def test_small_font_corner_label_not_heading(self):
        # size=8 的「安全隐私篇」相对正文 12pt 是页眉角标，不当标题
        self.assertEqual(heading_level("安全隐私篇", 8.0, 12.0, False), 0)

    def test_large_font_title_beats_generic_short_rule(self):
        # 14 字大标题含 AI 字母，必须走大字号规则判 H1 而非被通用 4~20 字规则降为 H2
        self.assertEqual(heading_level("AI 路人消除及 AI 超清像素", 19.0, 12.0, False), 1)
        self.assertEqual(heading_level("一键屏蔽骚扰电话/短信", 19.0, 12.0, False), 1)

    def test_real_section_keywords(self):
        self.assertEqual(heading_level("注意事项", 12.0, 12.0, False), 1)
        self.assertEqual(heading_level("1.2 安装步骤", 12.0, 12.0, False), 2)


class TestTocDetectionV2(unittest.TestCase):
    def test_ender_style_toc_lines_detected(self):
        leader = "·" * 104
        blocks = [
            (Rect(28, 16, 60, 28), "目录", 12.4),
            (Rect(28, 43, 500, 55), f"1. 设备简介\n01-01\n{leader}", 12.5),
            (Rect(28, 59, 500, 71), f"2. 零件清单\n02-02\n{leader}", 12.5),
            (Rect(28, 75, 500, 87), f"3. 组装步骤\n03-06\n{leader}", 12.5),
            (Rect(28, 91, 500, 103), f"3.1 龙门架\n03-03\n{leader}", 12.5),
        ]
        self.assertTrue(_is_toc_v2(4, blocks, 10.0))

    def test_normal_step_text_not_toc(self):
        blocks = [
            (Rect(30, 50, 500, 70), "1. 打开电源开关，长按 3 秒直到指示灯亮起。", 10.0),
            (Rect(30, 75, 500, 95), "2. 连接电源线，将另一端插入插座。", 10.0),
            (Rect(30, 100, 500, 120), "3. 按屏幕提示完成初始设置。", 10.0),
        ]
        self.assertFalse(_is_toc_v2(15, blocks, 10.0))


class TestChunkDocumentV2(unittest.TestCase):
    def _make_doc_elements(self):
        els = []
        order = 0

        def add_text(t, size=12.0, page=1):
            nonlocal order
            els.append(Element(kind="text", page=page, bbox=(30, 10 + order, 500, 20 + order),
                               text=t, font_size=size, order=float(order)))
            order += 1

        def add_fig(fid, page=1):
            nonlocal order
            els.append(Element(kind="figure", page=page, bbox=(50, 10 + order, 200, 150 + order),
                               figure_id=fid, order=float(order)))
            order += 1

        add_text("第一章 开箱与安装", 18.0)
        add_fig("docA_p001_f01")
        add_text("1.1 开箱检查", 14.0)
        add_text("请检查包装箱内是否包含主机一台、电源适配器一个、说明书一份。若有缺失或损坏，请联系售后服务中心进行处理。")
        add_text("5.")
        add_text("安装前请确认桌面平整干燥，避免机器在运转过程中发生滑动或倾倒。")
        for k in range(6):
            add_text(f"安装注意事项第{k+1}条：请按照说明书的指示连接线缆，确保接口插紧，不要在通电状态下拔插信号线，以免损坏接口芯片。")
        add_text("第二章 日常使用与维护", 18.0, page=2)
        add_text("2.1 日常清洁", 14.0, page=2)
        for k in range(4):
            add_text(f"日常清洁步骤{k+1}：请先关闭电源并拔掉电源线，使用柔软干布擦拭机身表面灰尘，切勿使用酒精等腐蚀性溶剂。", page=2)
        return els

    def test_chunks_h1_boundary_parent_closure_and_fig_consistency(self):
        els = self._make_doc_elements()
        chunks, parents = chunk_document_v2(
            els, doc_id="testdoc", doc_title="测试手册", product="测试产品",
            min_size=120, max_size=380, overlap=40, parent_max=700, h2_flush_threshold=80)
        self.assertGreater(len(chunks), 1)
        self.assertGreater(len(parents), 0)
        parent_ids = {p["parent_id"] for p in parents}
        all_figs = set()
        for c in chunks:
            # 1. 每个子块只属于一个父块且父块存在
            self.assertEqual(len(c["parent_ids"]), 1)
            self.assertIn(c["parent_ids"][0], parent_ids)
            # 2. figure_ids 与正文实际 [[FIG:...]] 占位符 100% 一致
            marks = re.findall(r"\[\[FIG:([^\]]+)\]\]", c["text"])
            self.assertEqual(c["figure_ids"], list(dict.fromkeys(marks)))
            self.assertLessEqual(len(c["figure_ids"]), 4)
            all_figs.update(c["figure_ids"])
            # 3. 正文不含孤儿编号行
            for line in c["text"].split("\n"):
                self.assertIsNone(re.fullmatch(r"\s*\d{1,2}[.、]\s*", line), f"出现孤儿编号: {c['text']}")
            # 4. 非空块必须有实质正文
            self.assertTrue(strip_fig_marks(c["text"]).strip())
        # 本测试数据里的图应被关联到块
        self.assertIn("docA_p001_f01", all_figs)
        # 一级标题「第二章 日常使用与维护」相关块的 h1 不得混入第一章
        ch2_chunks = [c for c in chunks if "日常清洁" in c["text"]]
        self.assertTrue(ch2_chunks)
        for c in ch2_chunks:
            self.assertIn("第二章", c["section_path"] + c["text"][:120] + c["h1"] if "h1" in c else c["text"])

    def test_decimal_and_step_numbers_not_broken_at_period(self):
        els = [
            Element(kind="text", page=1, bbox=(0, i * 12, 400, i * 12 + 10),
                    text=t, font_size=12.0, order=float(i))
            for i, t in enumerate([
                "连接参数说明", "无线频段为2.4GHz，请勿在强干扰环境下使用。", "注意事项",
            ])
        ]
        units = build_units(els)
        texts = [u.text for u in units if u.kind == "text"]
        self.assertTrue(any("2.4GHz" in t for t in texts), f"小数被句点错误切开: {texts}")


if __name__ == "__main__":
    unittest.main()
