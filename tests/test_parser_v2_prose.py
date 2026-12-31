"""parser_v2 正文保护、跨库父块/插图隔离单元测试（纯内存/临时目录，不加载模型与 OCR）。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.ingestion.parser_v2 import _estimate_scan_h_main, _looks_like_prose_step
from src.ingestion.schema import TextBox


class TestProseStepClassifier(unittest.TestCase):
    def test_real_prose_steps_kept(self):
        cases = [
            "找到 “太阳” 图标，",
            "点击【AI 消除】，",
            "一键消除路人，还原景区之美。",
            "③ 确定喷嘴直径",
            "④ 接通电源",
            "3.4 设备接线",
            "5.2 调平操作",
            "① 先将喷头线插入喷头转接板，再用排线固定扣组件锁紧；",
            "预热喷嘴后，将耗材往前推进一下后，迅速抽出耗材，将新耗材送入。",
            "如何更换耗材？",
            "本产品为民用机器人产品，请各位用户不要危险性改造和使用机器人。",
        ]
        for s in cases:
            self.assertTrue(_looks_like_prose_step(s), msg=f"应保留正文句却判为标签: {s}")

    def test_pure_part_labels_and_noise_dropped(self):
        cases = ["1 打印平台", "2 X轴组件", "喷嘴", "剪钳", "电源线", "①", "！ 。", "", "13"]
        for s in cases:
            self.assertFalse(_looks_like_prose_step(s), msg=f"零件标签/噪声误判为正文: {s}")


class TestScanMainHeightEstimator(unittest.TestCase):
    def test_immune_to_large_artistic_watermark_boxes(self):
        boxes = [
            TextBox(0, 0, 300, 335, "bbotics", 0.8),
            TextBox(0, 0, 300, 300, "Unitree", 0.85),
            TextBox(10, 0, 200, 45, "使用手册", 0.8),
            TextBox(10, 0, 450, 18, "本产品为民用机器人产品，请各位用户不要危险性改造和使用机器人。", 0.93),
            TextBox(10, 0, 450, 18, "请访问宇树科技官网了解更多产品相关条款与政策，请遵守各地区法律法规。", 0.91),
        ]
        h_main = _estimate_scan_h_main(boxes)
        self.assertLess(h_main, 50.0, f"h_main 不应被艺术水印拉高: {h_main}")
        self.assertGreaterEqual(h_main, 12.0)


class TestCrossStoreIsolation(unittest.TestCase):
    def test_abs_figure_path_does_not_fallback_to_v1(self):
        from src.agent.tools import abs_figure_path
        with tempfile.TemporaryDirectory() as td:
            v1_dir = Path(td) / "v1"
            v2_dir = Path(td) / "v2"
            (v1_dir / "docA" / "images").mkdir(parents=True)
            (v2_dir / "docA" / "images").mkdir(parents=True)
            # 只在 v1 存在的同名图
            (v1_dir / "docA" / "images" / "f1.png").write_bytes(b"v1-png-bytes")
            fig = {"figure_id": "f1", "doc_id": "docA", "path": "images/f1.png"}
            with mock.patch("src.agent.tools.EXTRACTED", str(v1_dir)):
                out = abs_figure_path(fig, source_root=str(v2_dir))
            # 严格留在 v2 路径下，绝不返回 v1 文件路径顶替
            self.assertTrue(out["abs_path"].startswith(str(v2_dir)))
            self.assertFalse(os.path.exists(out["abs_path"]))

    def test_api_figure_path_no_cross_store_fallback(self):
        import api.pages as page_mod
        with tempfile.TemporaryDirectory() as td:
            v1_dir = Path(td) / "v1"
            v2_dir = Path(td) / "v2"
            (v1_dir / "docA" / "images").mkdir(parents=True)
            (v2_dir / "docA" / "images").mkdir(parents=True)
            (v1_dir / "docA" / "images" / "f1.png").write_bytes(b"v1-only")
            p = page_mod.figure_path("docA", "images/f1.png", source_root=str(v2_dir))
            self.assertTrue(os.path.abspath(p).startswith(os.path.abspath(str(v2_dir))))
            self.assertFalse(os.path.isfile(p))
            # 目录穿越防护仍然生效
            with self.assertRaises(ValueError):
                page_mod.figure_path("docA", "../../etc/passwd", source_root=str(v2_dir))

    def test_get_parents_non_v1_store_never_reads_v1_table(self):
        from src.retrieval.vectorstore import DualIndex
        with tempfile.TemporaryDirectory() as td:
            v1_ext = Path(td) / "v1_extracted"
            v3_persist = Path(td) / "v3_persist"
            v3_src = Path(td) / "v3_extracted"
            v1_ext.mkdir(parents=True)
            v3_persist.mkdir(parents=True)
            v3_src.mkdir(parents=True)
            # v1 全局父块表里有 parent_id=p_shared
            (v1_ext / "parent_index.jsonl").write_text(
                json.dumps({"parent_id": "p_shared", "text": "V1_PARENT_SHOULD_NOT_LEAK"}) + "\n",
                encoding="utf-8",
            )
            idx = DualIndex.__new__(DualIndex)
            idx.persist_dir = str(v3_persist)
            idx.source_root = str(v3_src)
            idx._parents = None
            idx._parents_cache_key = None
            with mock.patch("src.retrieval.vectorstore.EXTRACTED", str(v1_ext)):
                got = idx.get_parents(["p_shared"])
            self.assertEqual(got, {}, "非 v1 库缺少本地父块索引时不得串读 v1 父块表")

            # 当本库 source_root/parent_index.jsonl 存在时优先读本库 source_root 下的索引
            (v3_src / "parent_index.jsonl").write_text(
                json.dumps({"parent_id": "p_shared", "text": "V3_OWN_PARENT"}) + "\n",
                encoding="utf-8",
            )
            with mock.patch("src.retrieval.vectorstore.EXTRACTED", str(v1_ext)):
                got2 = idx.get_parents(["p_shared"])
            self.assertEqual(got2["p_shared"]["text"], "V3_OWN_PARENT")


if __name__ == "__main__":
    unittest.main()
