"""双索引向量库：文本 chunk 一个 collection，图片一个 collection。

【任务归属说明】
本文件分两部分，验收时要说清楚：

  ┌─ 任务一（离线建库）────────────────────────────────┐
  │  DualIndex.build()          写入两个 collection      │
  │  DualIndex.stats()          统计入库量               │
  │  DualIndex.search_chunks()  任务一验收点「用固定问题  │
  │                             检查检索结果」所需       │
  └──────────────────────────────────────────────────────┘

  ┌─ 任务二：答案生成后的图片二次检索（已接入图）────────┐
  │  DualIndex.figures_of_docs()                         │
  │  DualIndex.collect_candidates()                      │
  │  DualIndex.rerank_figures()                          │
  │  已接入 src/agent/graph.py 的 retrieve_images 节点； │
  │  配图时按文档分池，避免跨产品串图（见 collect_       │
  │  candidates 的注释）。                               │
  └──────────────────────────────────────────────────────┘

图片侧的关键设计：二次检索**不做全库搜索**，只在第一轮命中 chunk 的 figure_ids 里精排。
"""
from __future__ import annotations

import json
import os
import threading

import numpy as np

from .embed import BgeEmbedder
from . import store_router

CHUNK_COL = "manual_chunks"
FIGURE_COL = "manual_figures"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTRACTED = store_router.LEGACY_SOURCE_ROOT


def _meta(v) -> str | int | float | bool:
    """Chroma 的 metadata 只接受标量，list/dict 一律转 JSON 字符串。"""
    if isinstance(v, (str, int, float, bool)):
        return v
    return json.dumps(v, ensure_ascii=False)


def _ascii_safe_path(path: str) -> str:
    """把 chromadb 的持久化目录换成 hnswlib 能打开的写法。

    【为什么需要】chromadb 1.5.9 在 Windows 上加载 HNSW 段时，会把路径按
    窄字符交给 hnswlib 的 open()。路径里带中文（本项目目录就叫「软件课设
    智能体」）时打不开，报：

        Error loading hnsw index: Error constructing hnsw segment reader

    实测对照（2026-11-29，同一份 33MB index，只改路径写法）：

        "vectorstore"                         → OK（相对路径，全是 ASCII）
        "E:/code/软件课设智能体/vectorstore"  → 报错（绝对路径含中文）
        "E:/tmp/vs_ascii"                     → OK（绝对路径但纯 ASCII）

    所以：绝对路径含非 ASCII 时，退化成相对当前工作目录的写法；相对写法
    仍然含非 ASCII（比如从别的盘启动），就切到父目录再用目录名，保证交给
    chromadb 的字符串是纯 ASCII。E: 盘没开 8.3 短名，GetShortPathName 拿不到
    纯 ASCII 别名，这条路走不通，只能这么绕。
    """
    abspath = os.path.abspath(path)
    if abspath.isascii():
        return abspath

    # 多库路由场景优先用目录联接（Junction）映射为纯 ASCII 绝对路径：
    # 不调用 os.chdir、不返回相对路径，避免切库/跨目录后 HNSW 懒加载找不到段文件。
    link = _junction_for(abspath)
    if link:
        return link

    rel = os.path.relpath(abspath, os.getcwd())
    if rel.isascii():
        return rel

    # 相对写法也带中文：切到父目录，用纯 ASCII 的目录名（通常是 "vectorstore"）
    parent, name = os.path.split(abspath)
    if parent.isascii() or name.isascii():
        os.chdir(parent)
        return name
    return rel  # 实在绕不开，原样返回，让错误在检索时暴露而不是静默


def _junction_for(abspath: str) -> str | None:
    """Windows 下为含非 ASCII 字符的目录创建纯 ASCII Junction（免管理员权限）。"""
    if os.name != "nt":
        return None
    import hashlib
    import subprocess
    try:
        abspath = os.path.abspath(abspath)
        os.makedirs(abspath, exist_ok=True)
        drive = os.path.splitdrive(abspath)[0]
        if not drive:
            return None
        link_root = drive + os.sep + ".vs_links"
        os.makedirs(link_root, exist_ok=True)
        digest = hashlib.sha1(abspath.lower().encode("utf-8")).hexdigest()[:12]
        link = os.path.join(link_root, "vs_" + digest)
        if os.path.isdir(link):
            try:
                if os.path.normcase(os.path.realpath(link)) == os.path.normcase(abspath):
                    return link
            except OSError:
                pass
            # 已存在但不是指向当前目录（陈旧联接）：只删联接本身，不删真实目录
            subprocess.run(["cmd", "/c", "rmdir", link], capture_output=True, timeout=10)
        r = subprocess.run(["cmd", "/c", "mklink", "/J", link, abspath],
                           capture_output=True, timeout=10)
        if r.returncode == 0 and os.path.isdir(link):
            return link
    except Exception:
        return None
    return None


class DualIndex:
    def __init__(self, persist_dir: str, embedder: BgeEmbedder | None = None):
        import chromadb
        abs_persist = os.path.abspath(persist_dir)
        os.makedirs(abs_persist, exist_ok=True)
        client_path = _ascii_safe_path(abs_persist)
        # self.persist_dir 始终指向真实目录绝对路径（manifest / parent_index 从这里读）；
        # self.client_path 是传给 chromadb 的纯 ASCII 路径（可能是 Junction）。
        self.persist_dir = abs_persist
        self.client_path = client_path
        self.client = chromadb.PersistentClient(path=client_path)
        self.embedder = embedder or BgeEmbedder()
        self._parents: dict[str, dict] | None = None   # 父块懒加载缓存
        self._parents_cache_key: tuple[str, float] | None = None
        self._hybrid_cache = None                      # 原子发布的不可变缓存 bundle（唯一真源）
        self._lexical = None                           # 以下为兼容外部只读引用的镜像属性
        self._lex_doc: dict[str, str] = {}
        self._lex_embs: np.ndarray | None = None       # 与 _lexical.ids 对齐的 L2 归一化向量矩阵
        self._lex_doc_arr: np.ndarray | None = None    # 与 _lexical.ids 对齐的 doc_id 数组
        self._lex_texts: tuple[str, ...] = ()
        self._lex_metas: tuple[dict, ...] = ()
        self._hybrid_lock = threading.Lock()
        # 插图根目录：默认 data/extracted；新库由 <persist_dir>/manifest.json 的 source_root 指定
        self.source_root = os.path.join(EXTRACTED)
        mf = os.path.join(abs_persist, "manifest.json")
        if os.path.exists(mf):
            try:
                with open(mf, encoding="utf-8") as fh:
                    sr = (json.load(fh) or {}).get("source_root")
                if sr:
                    self.source_root = sr if os.path.isabs(sr) else os.path.abspath(os.path.join(ROOT, sr))
            except (OSError, ValueError):
                pass

    # ---------------- 建库 ----------------

    def build(self, chunks: list[dict], figures: list[dict], reset: bool = True,
              batch: int = 256) -> dict:
        self.invalidate_hybrid_cache()
        if reset:
            for name in (CHUNK_COL, FIGURE_COL):
                try:
                    self.client.delete_collection(name)
                except Exception:
                    pass

        ccol = self.client.get_or_create_collection(
            CHUNK_COL, metadata={"hnsw:space": "cosine"})
        fcol = self.client.get_or_create_collection(
            FIGURE_COL, metadata={"hnsw:space": "cosine"})

        # 文本：剥掉图片占位符再嵌入（占位符不是自然语言，会污染向量）
        from ..ingestion.search_text import strip_fig_marks
        texts = [strip_fig_marks(c["text"]).strip() for c in chunks]
        for i in range(0, len(chunks), batch):
            sl = slice(i, i + batch)
            sub_t = texts[sl]
            emb = self.embedder.embed_documents(sub_t)
            ccol.add(
                ids=[c["chunk_id"] for c in chunks[sl]],
                embeddings=emb.tolist(),
                # documents 保留原 [[FIG:...]] 占位符：检索命中后由 graph 替换为图注上下文。
                # 嵌入向量仍用上面剥掉占位符的 texts 计算，词面索引也单独 strip，互不影响。
                documents=[c["text"].strip() for c in chunks[sl]],
                metadatas=[{
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "doc_title": _meta(c.get("doc_title", "")),
                    "product": _meta(c.get("product", "")),
                    "section": _meta(c.get("section", "")),
                    "page_start": int(c.get("page_start", 0)),
                    "page_end": int(c.get("page_end", 0)),
                    "figure_ids": _meta(c.get("figure_ids", [])),
                    "char_count": int(c.get("char_count", 0)),
                    "parent_id": _meta(c.get("parent_id", "")),
                    "parent_ids": _meta(c.get("parent_ids", [])),
                } for c in chunks[sl]],
            )

        # 图片：用 search_text 嵌入
        figs = [f for f in figures if (f.get("search_text") or "").strip()]
        for i in range(0, len(figs), batch):
            sl = slice(i, i + batch)
            sub_f = figs[sl]
            emb = self.embedder.embed_documents([f["search_text"] for f in sub_f])
            fcol.add(
                ids=[f["figure_id"] for f in sub_f],
                embeddings=emb.tolist(),
                documents=[f["search_text"] for f in sub_f],
                metadatas=[{
                    "figure_id": f["figure_id"],
                    "doc_id": f["doc_id"],
                    "doc_title": _meta(f.get("doc_title", "")),
                    "page": int(f.get("page", 0)),
                    "path": _meta(f.get("path", "")),
                    "source": _meta(f.get("source", "")),
                    "region_kind": _meta(f.get("region_kind", "")),
                    "section": _meta(f.get("section", "")),
                    "nearby_text": _meta((f.get("nearby_text") or "")[:300]),
                    "vlm_caption": _meta((f.get("vlm_caption") or "")[:300]),
                    "chunk_ids": _meta(f.get("chunk_ids", [])),
                    "width": int(f.get("width", 0)),
                    "height": int(f.get("height", 0)),
                } for f in sub_f],
            )

        self.invalidate_hybrid_cache()
        return {"chunks": len(chunks), "figures": len(figs)}

    # ---------------- 检索 ----------------

    def search_chunks(self, query: str, k: int = 6,
                      doc_filter: list[str] | None = None) -> list[dict]:
        col = self.client.get_collection(CHUNK_COL)
        qv = self.embedder.embed_query(query)
        where = {"doc_id": {"$in": doc_filter}} if doc_filter else None
        res = col.query(query_embeddings=[qv.tolist()], n_results=k,
                        where=where,
                        include=["documents", "metadatas", "distances"])
        out = []
        for i in range(len(res["ids"][0])):
            m = res["metadatas"][0][i]
            out.append({
                "chunk_id": m["chunk_id"],
                "doc_id": m["doc_id"],
                "doc_title": m.get("doc_title", ""),
                "product": m.get("product", ""),
                "section": m.get("section", ""),
                "page_start": m.get("page_start", 0),
                "page_end": m.get("page_end", 0),
                "figure_ids": json.loads(m.get("figure_ids", "[]")),
                "parent_id": m.get("parent_id", ""),
                "parent_ids": json.loads(m.get("parent_ids", "[]")),
                "text": res["documents"][0][i],
                "score": 1.0 - float(res["distances"][0][i]),   # cosine 距离 → 相似度
            })
        return out

    # ---------------- 混合检索：向量余弦 + 二元组 BM25 分数融合（兼容 RRF） ----------------

    def invalidate_hybrid_cache(self) -> None:
        """清空词面/BM25 与向量矩阵缓存；本实例重建后下一次混合检索会重建。"""
        with self._hybrid_lock:
            self._hybrid_cache = None
            self._lexical = None
            self._lex_doc = {}
            self._lex_embs = None
            self._lex_doc_arr = None
            self._lex_texts = ()
            self._lex_metas = ()

    def _ensure_hybrid_cache(self):
        """懒建并原子返回 (lex, 归一化向量矩阵, doc_id 数组, metas 元组, texts 元组)，全部对齐 lex.ids 顺序。"""
        bundle = getattr(self, "_hybrid_cache", None)
        if bundle is None:
            with self._hybrid_lock:
                bundle = getattr(self, "_hybrid_cache", None)
                if bundle is None:
                    from .lexical import LexicalIndex
                    col = self.client.get_collection(CHUNK_COL)
                    got = col.get(include=["documents", "metadatas", "embeddings"])
                    ids = list(got["ids"])
                    docs = got["documents"]
                    metas = got["metadatas"]
                    lex = LexicalIndex(ids, docs)
                    embs = np.asarray(got["embeddings"], dtype=np.float32)
                    if embs.size:
                        norms = np.linalg.norm(embs, axis=1, keepdims=True)
                        embs = embs / np.where(norms > 0, norms, 1.0)
                    else:
                        embs = np.zeros((0, 0), dtype=np.float32)
                    doc_arr = np.asarray([(m or {}).get("doc_id", "") for m in metas])
                    metas_t = tuple(m or {} for m in metas)
                    texts_t = tuple(docs)
                    bundle = (lex, embs, doc_arr, metas_t, texts_t)
                    self._lex_doc = {cid: doc for cid, doc in zip(ids, doc_arr.tolist())}
                    self._lex_doc_arr = doc_arr
                    self._lex_embs = embs
                    self._lex_texts = texts_t
                    self._lex_metas = metas_t
                    self._lexical = lex
                    self._hybrid_cache = bundle
        return bundle

    def _ensure_lexical(self):
        """懒建全库词面索引（二元组 coverage + BM25）。"""
        return self._ensure_hybrid_cache()[0]

    @staticmethod
    def _hit_from_row(chunk_id: str, m: dict, text: str, score: float) -> dict:
        return {
            "chunk_id": m.get("chunk_id", chunk_id),
            "doc_id": m.get("doc_id", ""),
            "doc_title": m.get("doc_title", ""),
            "product": m.get("product", ""),
            "section": m.get("section", ""),
            "page_start": m.get("page_start", 0),
            "page_end": m.get("page_end", 0),
            "figure_ids": json.loads(m.get("figure_ids", "[]")),
            "parent_id": m.get("parent_id", ""),
            "parent_ids": json.loads(m.get("parent_ids", "[]")),
            "text": text,
            "score": score,
        }

    def search_chunks_hybrid(self, query: str, k: int = 6,
                             doc_filter: list[str] | None = None,
                             pool: int = 20, rrf_k: int = 60,
                             fusion: str = "score",
                             vector_weight: float = 0.5) -> list[dict]:
        """混合检索：向量余弦 + 二元组 BM25，在 doc_filter 候选范围内融合取 top-k。

        fusion="score"（默认）：候选范围内两路各自 min-max 归一后凸组合，
            vector_weight 给向量路（0.5 即等权）；不依赖名次，单路极强不会被挤掉。
        fusion="rrf"：向量 top-pool 与 BM25 top-pool 做加权名次倒数融合（回退/对照），
            此时 pool 与 rrf_k 生效；score 模式下对范围内全部候选精确计算，不用 pool。

        向量分直接由缓存的 L2 归一化嵌入矩阵做精确内积（与离线评测 E @ qv 同口径），
        不再每次从 Chroma 补取全候选向量，避免 ANN 近似与离线精确余弦口径漂移。
        每条 hit 的 `score` 仍为余弦相似度（0.56 门控与 quality 刻度不变），
        另附 `lexical_coverage`（门控第二判据）、`lexical_bm25`、`hybrid_score`。
        门控由 graph._grade 双条件判断：cos >= 0.56 or lexical_coverage >= 0.25。
        """
        from .fusion import fused_scores, rrf_fuse, top_k

        if fusion not in ("score", "rrf"):
            raise ValueError("fusion 只能是 'score' 或 'rrf'")
        if not 0.0 <= float(vector_weight) <= 1.0:
            raise ValueError("vector_weight 必须在 [0, 1] 内")
        if pool < 1:
            raise ValueError("pool 必须 >= 1")
        if rrf_k <= 0:
            raise ValueError("rrf_k 必须为正整数")
        if k <= 0:
            return []

        lex, embs, doc_arr, metas, texts = self._ensure_hybrid_cache()
        if lex.n == 0:
            return []
        if doc_filter:
            mask = np.isin(doc_arr, list(doc_filter))
        else:
            mask = np.ones(lex.n, dtype=bool)
        if not mask.any():
            return []

        qv = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        qn = float(np.linalg.norm(qv))
        if qn > 0:
            qv = qv / qn
        cos_all = embs @ qv
        bm = lex.bm25(query)

        if fusion == "rrf":
            pool_idx = np.where(mask)[0]
            vec_order = pool_idx[np.argsort(-cos_all[pool_idx], kind="stable")[:pool]].tolist()
            lex_order = pool_idx[np.argsort(-bm[pool_idx], kind="stable")[:pool]].tolist()
            fused = rrf_fuse(vec_order, lex_order, lex.n, vector_weight, rrf_k)
        else:
            fused = fused_scores(cos_all, bm, mask, vector_weight)
        order_idx = top_k(fused, mask, k)
        if not order_idx:
            return []

        cov = lex.coverage(query)
        out: list[dict] = []
        for i in order_idx:
            cid = lex.ids[i]
            h = self._hit_from_row(cid, metas[i], texts[i], float(cos_all[i]))
            h["lexical_coverage"] = round(float(cov[i]), 4)
            h["lexical_bm25"] = round(float(bm[i]), 4)
            h["hybrid_score"] = round(float(fused[i]), 6)
            out.append(h)
        return out

    def get_figures(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        col = self.client.get_collection(FIGURE_COL)
        res = col.get(ids=ids, include=["metadatas", "documents", "embeddings"])
        out: dict[str, dict] = {}
        for i, fid in enumerate(res["ids"]):
            m = res["metadatas"][i]
            out[fid] = {
                "figure_id": fid,
                "doc_id": m.get("doc_id", ""),
                "doc_title": m.get("doc_title", ""),
                "page": m.get("page", 0),
                "path": m.get("path", ""),
                "source": m.get("source", ""),
                "region_kind": m.get("region_kind", ""),
                "section": m.get("section", ""),
                "nearby_text": m.get("nearby_text", ""),
                "vlm_caption": m.get("vlm_caption", ""),
                "chunk_ids": json.loads(m.get("chunk_ids", "[]")),
                "width": m.get("width", 0),
                "height": m.get("height", 0),
                "search_text": res["documents"][i] if res.get("documents") else "",
                # 内部向量放在独立字典里返回，避免外泄到编排层/界面
            }
            out[fid]["_emb"] = np.asarray(res["embeddings"][i], dtype=np.float32)
        return out

    def get_parents(self, ids: list[str]) -> dict[str, dict]:
        """按 parent_id 取章节父块（small-to-big 上下文扩展用）。

        父块不嵌入、不进 Chroma，从本库目录懒加载：
        1) <persist_dir>/parent_index.jsonl；2) <source_root>/parent_index.jsonl。
        仅当本库本身就是 v1 库（source_root == data/extracted）且上述文件缺失时，才读 data/extracted/parent_index.jsonl；
        非 v1 新库绝不回退读 v1 父块表，彻底杜绝跨库串父块。
        """
        if not ids:
            return {}
        local_p = os.path.join(self.persist_dir, "parent_index.jsonl")
        src_root = getattr(self, "source_root", "") or ""
        src_p = os.path.join(src_root, "parent_index.jsonl") if src_root else ""
        legacy_p = os.path.join(EXTRACTED, "parent_index.jsonl")
        is_v1_src = bool(src_root) and os.path.normcase(os.path.abspath(src_root)) == os.path.normcase(os.path.abspath(EXTRACTED))
        if os.path.exists(local_p):
            p = local_p
        elif src_p and os.path.exists(src_p):
            p = src_p
        elif is_v1_src:
            p = legacy_p
        else:
            return {}
        mtime = os.path.getmtime(p) if os.path.exists(p) else 0.0
        key = (p, mtime)
        if self._parents is None or self._parents_cache_key != key:
            cache: dict[str, dict] = {}
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            row = json.loads(line)
                            cache[row["parent_id"]] = row
            self._parents = cache
            self._parents_cache_key = key
        return {i: self._parents[i] for i in ids if i in self._parents}

    def figures_of_docs(self, doc_ids: list[str]) -> list[str]:
        """某个文档下的全部 figure_id。用于给候选池兜底。"""
        if not doc_ids:
            return []
        col = self.client.get_collection(FIGURE_COL)
        res = col.get(where={"doc_id": {"$in": list(doc_ids)}}, include=[])
        return list(res["ids"])

    def collect_candidates(self, chunk_hits: list[dict], min_pool: int = 12) -> list[str]:
        """组装图片候选池，**严格锁定单个产品**。

        先定目标文档 = top-1 命中 chunk 的 doc_id，再只在该文档内取图。
        为什么不用所有命中文档：实测「怎么把机器人从充电座上搬起来」这类问题
        会同时命中石头和宇树，若把两个文档的图都放进池子，精排就会把宇树的充电图
        配给扫地机——这正是要杜绝的配图幻觉。

        池子优先用命中 chunk 绑定的 figure_ids（原文证据最强）；
        太小就放宽到该文档的全部图（仍然同一产品）。
        """
        if not chunk_hits:
            return []
        target_doc = chunk_hits[0].get("doc_id")
        if not target_doc:
            return []

        ids: list[str] = []
        for h in chunk_hits:
            if h.get("doc_id") != target_doc:
                continue
            for fid in h.get("figure_ids", []):
                if fid not in ids:
                    ids.append(fid)

        if len(ids) < min_pool:
            for fid in self.figures_of_docs([target_doc]):
                if fid not in ids:
                    ids.append(fid)
        return ids

    def rerank_figures(self, query_text: str, cand_ids: list[str],
                       top_k: int = 2, threshold: float = 0.42) -> list[dict]:
        """在候选池内按语义相似度精排图片。

        候选池来自第一轮命中 chunk 的 figure_ids —— 天然落在命中的 doc 内，
        不会跨产品配图。低于阈值宁可不返回，避免「每问必凑图」。
        """
        figs = self.get_figures(list(dict.fromkeys(cand_ids)))
        if not figs:
            return []
        qv = self.embedder.embed_query(query_text)
        scored = []
        for f in figs.values():
            emb = f.pop("_emb")   # f 是 get_figures 内部副本，不会改到上层对象
            scored.append((float(np.dot(qv, emb)), f))
        scored.sort(key=lambda t: t[0], reverse=True)
        picked = []
        for s, f in scored:
            if s < threshold:
                break
            f["score"] = round(s, 4)
            picked.append(f)
            if len(picked) >= top_k:
                break
        return picked

    def stats(self) -> dict:
        out = {}
        for name in (CHUNK_COL, FIGURE_COL):
            try:
                out[name] = self.client.get_collection(name).count()
            except Exception:
                out[name] = 0
        return out
