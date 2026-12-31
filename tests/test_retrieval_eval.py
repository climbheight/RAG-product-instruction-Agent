"""检索层与 20 题基准结构测试。


需要 chromadb / sentence-transformers / 已建好的向量库，
所以标记 slow —— 无向量库时跳过，不让 CI 假失败。
"""
import json
import os
import sys
import unittest

def _load_json(path: str):
    """读 JSON 并确保文件句柄关闭。"""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EVAL = os.path.join(ROOT, "configs", "eval_questions.json")
MANUALS = os.path.join(ROOT, "configs", "manuals.json")

from src.retrieval import store_router  # noqa: E402
from tests.store_test_config import (  # noqa: E402
    EVAL_SOURCE_STORE_ID, TEST_STORE_ID, chunks_dir_for, store_is_built,
)
EVAL_SOURCE_DIR = chunks_dir_for(EVAL_SOURCE_STORE_ID)


class TestEvalSet(unittest.TestCase):
    def test_case_count_and_coverage(self):
        with open(EVAL, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(len(data["cases"]), 20)
        with open(MANUALS, encoding="utf-8") as fh:
            manuals = json.load(fh)
        doc_ids = {v["doc_id"] for v in manuals.values()}
        covered = {c["expected_doc_id"] for c in data["cases"]
                   if c["expected_doc_id"]}
        self.assertEqual(covered, doc_ids, "20 题必须覆盖全部 16 个产品")

    def test_terms_from_source(self):
        """must_contain 必须真的能在原文 chunk 里找到（防编造测试基准）。"""
        with open(EVAL, encoding="utf-8") as fh:
            data = json.load(fh)
        checked = 0
        for c in data["cases"]:
            src = c.get("_source_chunk")
            if not src or not c["must_contain"]:
                continue
            doc = c["expected_doc_id"]
            path = os.path.join(EVAL_SOURCE_DIR, doc, "chunks.jsonl")
            if not os.path.exists(path):
                continue
            chunks = {}
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        j = json.loads(line)
                        chunks[j["chunk_id"]] = j["text"]
            text = chunks.get(src, "")
            for term in c["must_contain"]:
                self.assertIn(term, text, "%s 的 must_contain 不在原文" % c["id"])
            checked += 1
        self.assertGreater(checked, 0)


@unittest.skipUnless(
    store_is_built(TEST_STORE_ID),
    "向量库 %s 尚未建成，跳过真实检索测试" % TEST_STORE_ID)
class TestRetrieval(unittest.TestCase):
    def test_search_returns_expected_doc(self):
        """16 题真实检索；top-1 必须命中对应产品。

        历史：2026-11-29 之前这里挂了 skip，理由是「unittest 进程里多实例
        导致 HNSW 加载失败」。那个判断是错的——真因是 chromadb 1.5.9 在
        Windows 上打不开含中文的绝对路径（见 vectorstore._ascii_safe_path）。
        路径归一化后本测试稳定通过，skip 已撤掉。
        """
        from src.retrieval import store_router
        with open(EVAL, encoding="utf-8") as fh:
            data = json.load(fh)
        idx = store_router.get_index(TEST_STORE_ID)
        for c in data["cases"]:
            if c["category"] != "操作步骤" or not c["doc_filter"]:
                continue
            hits = idx.search_chunks(c["question"], k=6,
                                     doc_filter=c["doc_filter"])
            self.assertTrue(hits, "%s 无检索结果" % c["id"])
            self.assertEqual(hits[0]["doc_id"], c["expected_doc_id"],
                             "%s top-1 文档错误" % c["id"])

    def test_hybrid_finds_anchor_for_all_16(self):
        """混合检索（向量 + 二元组 BM25 融合）+ 双条件门控：16 题锚点片段全部可召回。

        2026-12-28 落地：修复纯向量下 Q07（anchor rank 9）与 Q08（score 0.529）被 0.56 误拒。
        2026-12-31 升级为 BM25 + score 分数融合（fusion/weight 取生产配置）。
        """
        from src.retrieval import store_router
        from src.agent.config import load_config
        cfg = load_config()
        with open(EVAL, encoding="utf-8") as fh:
            data = json.load(fh)
        idx = store_router.get_index(TEST_STORE_ID)
        for c in data["cases"]:
            if c["category"] != "操作步骤" or not c["must_contain"]:
                continue
            hits = idx.search_chunks_hybrid(
                c["question"], k=cfg.thresholds.top_k_chunks,
                doc_filter=c["doc_filter"], pool=cfg.thresholds.hybrid_pool,
                rrf_k=cfg.thresholds.rrf_k,
                fusion=cfg.thresholds.hybrid_fusion,
                vector_weight=cfg.thresholds.hybrid_vector_weight)
            kept = [h for h in hits
                    if h.get("score", 0.0) >= cfg.thresholds.min_chunk_score
                    or h.get("lexical_coverage", 0.0) >= cfg.thresholds.min_lexical_coverage]
            ok = any(all(t in (h.get("text") or "") for t in c["must_contain"])
                     for h in kept)
            self.assertTrue(ok, "%s 混合检索未召回锚点片段" % c["id"])


if __name__ == "__main__":
    unittest.main()
