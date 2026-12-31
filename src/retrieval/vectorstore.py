"""双索引向量库：文本 chunk 一个 collection，图片一个 collection。

【任务归属说明】
本文件分两部分，验收时要说清楚：

  ┌─ 任务一（离线建库）────────────────────────────────┐
  │  DualIndex.build()          写入两个 collection      │
  │  DualIndex.stats()          统计入库量               │
  │  DualIndex.search_chunks()  任务一验收点「用固定问题  │
  │                             检查检索结果」所需       │
  └──────────────────────────────────────────────────────┘

  ┌─ 任务二预研（Agent 链路的检索环节，提前写了）───────┐
  │  DualIndex.figures_of_docs()                         │
  │  DualIndex.collect_candidates()                      │
  │  DualIndex.rerank_figures()                          │
  │                                                       │
  │  这三个是「答案生成后再检索图片」的实现，属于任务二。 │
  │  任务一阶段只是提前验证可行性，并借此暴露了           │
  │  「跨产品配图」这个真问题（详见 collect_candidates    │
  │  的注释）。正式接入在 LangGraph 的 retrieve_images    │
  │  节点里。                                              │
  └──────────────────────────────────────────────────────┘

图片侧的关键设计：二次检索**不做全库搜索**，只在第一轮命中 chunk 的 figure_ids 里精排。
"""
from __future__ import annotations

import json
import os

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
        self._lexical = None                           # 词面覆盖索引（hybrid 首次使用时懒建）
        self._lex_doc: dict[str, str] = {}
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

    # ---------------- 混合检索：向量 + 词面覆盖 RRF ----------------

    def _ensure_lexical(self):
        """懒建全库词面覆盖索引（二元组 + IDF）；进程内只建一次。"""
        if self._lexical is None:
            from .lexical import LexicalIndex
            col = self.client.get_collection(CHUNK_COL)
            got = col.get(include=["documents", "metadatas"])
            self._lexical = LexicalIndex(got["ids"], got["documents"])
            self._lex_doc = {cid: (m or {}).get("doc_id", "")
                             for cid, m in zip(got["ids"], got["metadatas"])}
        return self._lexical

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
        """混合检索：向量余弦 + 二元组 BM25，融合后返回 top-k。

        fusion="score"（默认）：在本次候选范围内两路各自 min-max 归一后凸组合，
            vector_weight 给向量路（0.5 即等权）；不依赖名次，单路极强不会挤不进来。
        fusion="rrf"：两路各取 top-pool 做名次倒数融合（旧实现，留作对照回退）。

        每条 hit 仍带余弦 `score`（沿用 0.56 余弦刻度，quality/阈值不变），
        另加 `lexical_coverage`（门控第二判据，二值覆盖）、`lexical_bm25`、`hybrid_score`。
        门控不在这里做——由 graph.grade 用双条件判断：cos >= 0.56 or coverage >= 0.25。
        融合只在 doc_filter 内进行（评测口径一致，产品路由不受影响）。
        """
        from .fusion import fused_scores, rrf_fuse, top_k

        col = self.client.get_collection(CHUNK_COL)
        qv = self.embedder.embed_query(query)
        where = {"doc_id": {"$in": doc_filter}} if doc_filter else None
        res = col.query(query_embeddings=[qv.tolist()], n_results=pool,
                        where=where,
                        include=["documents", "metadatas", "distances"])
        vec_hits: dict[str, dict] = {}
        for i, cid in enumerate(res["ids"][0]):
            m = res["metadatas"][0][i] or {}
            vec_hits[cid] = self._hit_from_row(
                cid, m, res["documents"][0][i],
                1.0 - float(res["distances"][0][i]))

        lex = self._ensure_lexical()
        cov = lex.coverage(query)
        bm = lex.bm25(query)
        mask = np.array([not doc_filter or self._lex_doc.get(cid) in doc_filter
                         for cid in lex.ids], dtype=bool)

        # 向量分：top-pool 已查到；范围内其余候选从库取嵌入补算，保证两路在
        # 同一候选集合上归一/融合（只补 mask 内的，doc_filter 外的不算）。
        cos_all = np.zeros(lex.n, dtype=np.float32)
        for cid, h in vec_hits.items():
            cos_all[lex.index_of[cid]] = float(h["score"])
        missing = [lex.ids[i] for i in np.where(mask)[0] if lex.ids[i] not in vec_hits]
        for start in range(0, len(missing), 512):
            batch = missing[start:start + 512]
            got = col.get(ids=batch, include=["embeddings"])
            for j, cid in enumerate(got["ids"]):
                emb = np.asarray(got["embeddings"][j], dtype=np.float32)
                cos_all[lex.index_of[cid]] = float(np.dot(qv, emb))

        if fusion == "rrf":
            vec_order = sorted(np.where(mask)[0].tolist(), key=lambda i: -cos_all[i])[:pool]
            lex_order = sorted(np.where(mask)[0].tolist(), key=lambda i: -bm[i])[:pool]
            fused = rrf_fuse(vec_order, lex_order, lex.n, vector_weight, rrf_k)
        else:
            fused = fused_scores(cos_all, bm, mask, vector_weight)
        order_idx = top_k(fused, mask, k)

        out: list[dict] = []
        for i in order_idx:
            cid = lex.ids[i]
            if cid not in vec_hits:
                got = col.get(ids=[cid], include=["documents", "metadatas"])
                m = got["metadatas"][0] or {}
                vec_hits[cid] = self._hit_from_row(cid, m, got["documents"][0], float(cos_all[i]))
            h = vec_hits[cid]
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
