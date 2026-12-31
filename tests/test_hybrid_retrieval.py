"""混合检索（BM25/coverage、score/RRF 融合、缓存、工具透传与双条件门控）测试。"""
import dataclasses
import json
import math
import os
import sys
import tempfile
import threading
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.retrieval.lexical import LexicalIndex, BM25_K1, BM25_B, bigrams  # noqa: E402
from src.retrieval.fusion import minmax_normalize, fused_scores, top_k, rrf_fuse  # noqa: E402
from src.retrieval.vectorstore import DualIndex  # noqa: E402
from src.agent.graph import ManualAgent         # noqa: E402
from src.agent.tools import search_with_trace  # noqa: E402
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
        self.assertEqual(cfg.thresholds.hybrid_fusion, "score")
        self.assertAlmostEqual(cfg.thresholds.hybrid_vector_weight, 0.5)


class TestBm25AndFusion(unittest.TestCase):
    def test_bm25_formula_and_tf_saturation(self):
        docs = ["首次使用移除保护锁扣", "首次首次使用使用说明", "完全无关内容"]
        lex = LexicalIndex(["a", "b", "c"], docs)
        bm = lex.bm25("首次使用")
        self.assertGreater(bm[0], 0.0)
        self.assertEqual(bm[2], 0.0)
        self.assertEqual(bm[1], lex.bm25("首次使用")[1])
        # 重复同一个二元组查询不重复累加（查询侧 TF 不加权）
        self.assertTrue(np.allclose(bm, lex.bm25("首次使用首次使用")))
        # 单字/单 gram 路径不报错；空查询全零
        self.assertTrue(np.all(lex.bm25("") == 0.0))
        # 手算 BM25 核对公式常数与长度归一
        terms = set(bigrams(docs[0]))
        avg_len = lex.avg_len
        manual = 0.0
        for t in set(bigrams("首次使用")):
            df = sum(1 for tf in lex.tfs if t in tf)
            idf = math.log((3 - df + 0.5) / (df + 0.5) + 1.0)
            tf = lex.tfs[0][t]
            norm = 1.0 - BM25_B + BM25_B * lex.doc_len[0] / avg_len
            manual += idf * tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * norm)
        self.assertAlmostEqual(float(bm[0]), manual, places=4)
        self.assertEqual(set(bigrams("云台[[FIG:f1]]保护")), {"云台", "台保", "保护"})

    def test_minmax_and_fused_scores_mask_scope(self):
        self.assertEqual(minmax_normalize(np.array([])).size, 0)
        self.assertTrue(np.all(minmax_normalize(np.array([2.0, 2.0])) == 0))
        cos = np.array([0.9, 0.5, 100.0], dtype=np.float32)
        bm = np.array([10.0, 0.0, 100.0], dtype=np.float32)
        mask = np.array([True, True, False])
        fused = fused_scores(cos, bm, mask, 0.5)
        self.assertAlmostEqual(float(fused[0]), 1.0, places=5)
        self.assertAlmostEqual(float(fused[1]), 0.0, places=5)
        self.assertEqual(float(fused[2]), 0.0)
        # 极端权重退化为纯向量或纯词面排序
        self.assertEqual(top_k(fused_scores(cos, bm, mask, 1.0), mask, 1), [0])
        self.assertEqual(top_k(fused_scores(cos, np.array([0, 5, 9]), mask, 0.0), mask, 1), [1])

    def test_top_k_tie_break_and_rrf_weights(self):
        fused = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        mask = np.array([True, True, False])
        self.assertEqual(top_k(fused, mask, 2), [0, 1])
        self.assertEqual(top_k(fused, mask, 0), [])
        rrf = rrf_fuse([2, 0], [1, 2], 3, vector_weight=1.0, rrf_k=60)
        self.assertGreater(float(rrf[2]), float(rrf[0]))
        self.assertEqual(float(rrf[1]), 0.0)
        for bad_w in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                fused_scores(np.array([1.0]), np.array([1.0]), np.array([True]), bad_w)
        with self.assertRaises(ValueError):
            rrf_fuse([0], [0], 1, rrf_k=0)


class _FakeHybridCollection:
    def __init__(self, ids, docs, metas, embs):
        self._ids, self._docs, self._metas, self._embs = ids, docs, metas, embs
        self.get_calls = []

    def get(self, include=None, ids=None, where=None):
        self.get_calls.append({"include": include, "ids": ids})
        if ids is None:
            return {"ids": list(self._ids), "documents": list(self._docs),
                    "metadatas": list(self._metas), "embeddings": self._embs.copy()}
        pos = [self._ids.index(i) for i in ids]
        return {"ids": [self._ids[i] for i in pos],
                "documents": [self._docs[i] for i in pos],
                "metadatas": [self._metas[i] for i in pos],
                "embeddings": self._embs[pos].copy()}

    def query(self, *a, **kw):
        raise AssertionError("score 混合检索应走精确矩阵内积，不应调 Chroma ANN query")


class _FakeHybridClient:
    def __init__(self, col):
        self._col = col

    def get_collection(self, name):
        return self._col


class _FakeEmbedder:
    def __init__(self, qv):
        self.qv = np.asarray(qv, dtype=np.float32)

    def embed_query(self, query):
        return self.qv.copy()


def _make_hybrid_index():
    ids = ["a1", "a2", "a3", "b1"]
    docs = [
        "移除云台保护锁扣后再展开飞行器",
        "云台保护锁扣",
        "完全无关的其他说明文字",
        "移除云台保护锁扣的另一份手册",
    ]
    metas = [{"chunk_id": cid, "doc_id": "docA" if cid.startswith("a") else "docB",
              "figure_ids": "[]", "parent_ids": "[]"} for cid in ids]
    # 单位正交向量，便于精确断言余弦
    embs = np.array([
        [1.0, 0.0],
        [0.8, 0.6],
        [0.0, 1.0],
        [1.0, 0.0],
    ], dtype=np.float32)
    col = _FakeHybridCollection(ids, docs, metas, embs)
    idx = DualIndex.__new__(DualIndex)
    idx.client = _FakeHybridClient(col)
    idx.embedder = _FakeEmbedder([1.0, 0.0])
    idx._hybrid_cache = None
    idx._lexical = None
    idx._lex_doc = {}
    idx._lex_embs = None
    idx._lex_doc_arr = None
    idx._lex_texts = ()
    idx._lex_metas = ()
    idx._hybrid_lock = threading.Lock()
    return idx, col


class TestHybridSearchAndWiring(unittest.TestCase):
    def test_search_hybrid_exact_cosine_cache_and_filter(self):
        idx, col = _make_hybrid_index()
        hits = idx.search_chunks_hybrid("云台保护锁扣", k=3, doc_filter=["docA"],
                                        fusion="score", vector_weight=0.5)
        self.assertEqual(len(hits), 3)
        self.assertTrue(all(h["doc_id"] == "docA" for h in hits))
        for h in hits:
            self.assertIn("lexical_bm25", h)
            self.assertIn("lexical_coverage", h)
            self.assertIn("hybrid_score", h)
        # score 与 cosine 分开保留：每条 hit 的 score 是该块自身余弦，而非融合分
        self.assertEqual(sorted(round(h["score"], 4) for h in hits), [0.0, 0.8, 1.0])
        self.assertGreaterEqual(hits[0]["hybrid_score"], hits[-1]["hybrid_score"])
        # 缓存只拉一次全量 embeddings；多次检索不再访问 collection.get
        before = len(col.get_calls)
        idx.search_chunks_hybrid("云台保护锁扣", k=2, fusion="rrf", vector_weight=0.4)
        idx.search_chunks_hybrid("云台保护锁扣", k=2, fusion="score", vector_weight=1.0)
        self.assertEqual(len(col.get_calls), before)
        # vector_weight=1.0 纯余弦：a3（cos 0）不应排在 a2（cos 0.8）前
        pure_vec = idx.search_chunks_hybrid("云台保护锁扣", k=2, doc_filter=["docA"],
                                            fusion="score", vector_weight=1.0)
        self.assertEqual(pure_vec[0]["chunk_id"], "a1")
        self.assertNotEqual(pure_vec[1]["chunk_id"], "a3")

    def test_hybrid_edge_cases_and_invalidate(self):
        idx, col = _make_hybrid_index()
        self.assertEqual(idx.search_chunks_hybrid("云台", k=0), [])
        self.assertEqual(idx.search_chunks_hybrid("云台", k=3, doc_filter=["不存在"]), [])
        for kw in ({"fusion": "bad"}, {"vector_weight": 1.5}, {"pool": 0}, {"rrf_k": 0}):
            with self.assertRaises(ValueError):
                idx.search_chunks_hybrid("云台", k=3, **kw)
        idx.search_chunks_hybrid("云台", k=1)
        self.assertEqual(len(col.get_calls), 1)
        idx.invalidate_hybrid_cache()
        idx.search_chunks_hybrid("云台", k=1)
        self.assertEqual(len(col.get_calls), 2)

    def test_search_with_trace_forwards_fusion(self):
        calls = []

        class FakeHybrid:
            def search_chunks_hybrid(self, query, k=6, doc_filter=None, pool=20, rrf_k=60,
                                     fusion="score", vector_weight=0.5):
                calls.append({"k": k, "pool": pool, "rrf_k": rrf_k,
                              "fusion": fusion, "vector_weight": vector_weight})
                return [{"chunk_id": "x", "score": 0.9}]

            def search_chunks(self, query, k=6, doc_filter=None):
                return [{"chunk_id": "v", "score": 0.8}]

        hits, detail = search_with_trace(FakeHybrid(), "q", k=4, doc_filter=["d"], hybrid=True,
                                         pool=30, rrf_k=80, fusion="rrf", vector_weight=0.35)
        self.assertEqual(detail["mode"], "hybrid")
        self.assertEqual(detail["args"]["fusion"], "rrf")
        self.assertEqual(detail["args"]["vector_weight"], 0.35)
        self.assertEqual(detail["args"]["rrf_k"], 80)
        self.assertEqual(calls[0]["vector_weight"], 0.35)
        _, vdetail = search_with_trace(FakeHybrid(), "q", k=4, doc_filter=None, hybrid=False,
                                       fusion="score", vector_weight=0.5)
        self.assertEqual(vdetail["mode"], "vector")
        self.assertNotIn("fusion", vdetail["args"])

    def test_graph_passes_configured_fusion_to_normal_and_subtasks(self):
        seen = []

        class FakeGraphIndex:
            def search_chunks_hybrid(self, query, k=6, doc_filter=None, pool=20, rrf_k=60,
                                     fusion="score", vector_weight=0.5):
                seen.append((fusion, vector_weight, pool, rrf_k))
                return [{"chunk_id": "c1", "doc_id": "d1", "product": "P", "section": "S",
                         "page_start": 1, "score": 0.85, "text": "长按电源键开机。",
                         "figure_ids": []}]

            def collect_candidates(self, *a, **kw):
                return []

            def rerank_figures(self, *a, **kw):
                return []

        base = load_config()
        cfg = dataclasses.replace(
            base,
            thresholds=dataclasses.replace(base.thresholds, hybrid_fusion="rrf",
                                           hybrid_vector_weight=0.35, hybrid_pool=25, rrf_k=70))
        agent = ManualAgent(FakeGraphIndex(), MockLLM(), config=cfg)
        st = agent.ask("怎么开机？")
        self.assertTrue(seen and all(s == ("rrf", 0.35, 25, 70) for s in seen))
        self.assertIn("hybrid", [e["detail"].get("mode") for e in st["trace"] if e["node"] == "retrieve"])
        seen.clear()
        agent.ask("路由器怎么设置上网，打印机怎么连接 Wi-Fi")
        self.assertGreaterEqual(len(seen), 2)

    def test_load_config_overrides_fusion_fields(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "agent.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({"thresholds": {"hybrid_fusion": "rrf", "hybrid_vector_weight": 0.4}}, fh)
            cfg = load_config(p)
        self.assertEqual(cfg.thresholds.hybrid_fusion, "rrf")
        self.assertAlmostEqual(cfg.thresholds.hybrid_vector_weight, 0.4)

    def test_store_router_cache_invalidation(self):
        from src.retrieval import store_router
        target_dir = os.path.join(ROOT, "var", "test-hybrid-cache-invalidate")
        other_key = os.path.normcase(os.path.abspath(os.path.join(ROOT, "var", "other-store")))
        key = os.path.normcase(os.path.abspath(target_dir))
        sentinel = object()
        try:
            with store_router._LOCK:
                store_router._INDEX_CACHE[key] = sentinel
                store_router._INDEX_CACHE[other_key] = sentinel
            store_router.invalidate_index_cache(persist_dir=target_dir)
            self.assertNotIn(key, store_router._INDEX_CACHE)
            self.assertIn(other_key, store_router._INDEX_CACHE)
        finally:
            with store_router._LOCK:
                store_router._INDEX_CACHE.pop(key, None)
                store_router._INDEX_CACHE.pop(other_key, None)


if __name__ == "__main__":
    unittest.main()