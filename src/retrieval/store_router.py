"""多向量库路由与注册表（所有脚本 / API / Gradio 的唯一入口）。

设计目标（对应课设要求）：
1. 原有向量库 vectorstore/ 完整保留（readonly=True，任何建库/删除逻辑不得覆盖它）。
2. 不限于两个库：任何新建向量库目录都可注册进 configs/vectorstores.json，
   之后按 store_id 切换路由；无需改任何业务代码。
3. 每个库目录自包含：
   - <persist_dir>/chroma.sqlite3          Chroma 向量与文档
   - <persist_dir>/parent_index.jsonl       该库自己的父块表（不共享全局文件，避免切库串父块）
   - <persist_dir>/manifest.json           该库的切分参数、source_root（插图根目录）、构建统计
4. 切换优先级（高 → 低）：
   进程内 switch_store() 设置的活动库  >  环境变量 VECTOR_STORE  >  注册表 default 字段。
   switch_store(..., persist=True) 会把选择写回注册表 default，重启后仍生效。

注意：本模块依赖 vectorstore.DualIndex，vectorstore 不反向依赖本模块（无循环导入）。
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGISTRY_PATH = os.path.join(ROOT, "configs", "vectorstores.json")
# ===== 总变量：库 ID、路径与环境变量键的唯一出处 =====
# 业务代码、脚本与测试一律引用这里，不写死 "v1-legacy" / "data/extracted" / "vectorstore"。
LEGACY_STORE_ID = "v1-legacy"
LEGACY_PERSIST_DIR = os.path.join(ROOT, "vectorstore")
LEGACY_SOURCE_ROOT = os.path.join(ROOT, "data", "extracted")
DEFAULT_SOURCE_ROOT = LEGACY_SOURCE_ROOT

ENV_STORE_KEY = "VECTOR_STORE"              # 运行时激活库总开关（优先级：进程内覆盖 > 本变量 > default）
ENV_EVAL_STORE_KEY = "RAG_EVAL_STORE"       # 评测锚点(source_chunk)所属源库（默认 LEGACY_STORE_ID）
ENV_SECOND_STORE_KEY = "RAG_SECOND_STORE"   # 双库对比/测试的第二库（默认自动选注册表里另一个已建库）
ENV_OCR_REF_STORE_KEY = "RAG_OCR_REF_STORE" # 共享 OCR 基准参考库（默认自动选含 elements.jsonl 的已建库）
ENV_BUILD_STORE_KEY = "RAG_BUILD_STORE_ID"  # 建库脚本未传 --store-id 时的兜底目标库

_LOCK = threading.RLock()
_INDEX_CACHE: dict[str, Any] = {}      # key: normcase(persist_dir) -> DualIndex
_ACTIVE_OVERRIDE: str | None = None    # 进程内激活库（优先于环境变量与注册表 default）


@dataclass
class StoreSpec:
    store_id: str
    label: str
    persist_dir: str                   # 绝对路径（解析后）
    source_root: str                   # 绝对路径（插图根目录，内含 <doc_id>/images/...）
    strategy: str = "unknown"
    strategy_desc: str = ""
    chunk_min: int | None = None
    chunk_max: int | None = None
    overlap: int | None = None
    readonly: bool = False
    created_at: str = ""
    meta: dict = field(default_factory=dict)

    @staticmethod
    def _safe_rel(p: str) -> str:
        try:
            if os.path.commonpath([os.path.normcase(p), os.path.normcase(ROOT)]) == os.path.normcase(ROOT):
                return os.path.relpath(p, ROOT).replace("\\", "/")
        except ValueError:
            pass
        return p

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.persist_dir, "manifest.json")

    @property
    def parent_index_path(self) -> str:
        local = os.path.join(self.persist_dir, "parent_index.jsonl")
        if os.path.exists(local):
            return local
        return os.path.join(self.source_root, "parent_index.jsonl")

    @property
    def chunks_jsonl_dir(self) -> str:
        """该库切分产物（chunks.jsonl 所在根）所在目录。

        v1 兼容旧目录 data/extracted；v2 及后续新库默认放在各自 persist_dir/extracted。
        """
        local = os.path.join(self.persist_dir, "extracted")
        if os.path.isdir(local):
            return local
        return self.source_root

    def manifest(self) -> dict:
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, encoding="utf-8") as fh:
                    return json.load(fh)
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def _chroma_collection_counts(self) -> tuple[int | None, int | None]:
        """只读 sqlite 统计本库 Chroma 中 manual_chunks / manual_figures 实际条数；异常返回 (None, None)。"""
        import sqlite3
        db = os.path.join(self.persist_dir, "chroma.sqlite3")
        if not os.path.isfile(db):
            return None, None
        try:
            uri = "file:" + os.path.abspath(db).replace("\\", "/") + "?mode=ro"
            con = sqlite3.connect(uri, uri=True, timeout=2.0)
            try:
                rows = con.execute(
                    "SELECT c.name, COUNT(e.id) FROM embeddings e "
                    "JOIN segments s ON e.segment_id = s.id "
                    "JOIN collections c ON s.collection = c.id "
                    "WHERE c.name IN ('manual_chunks','manual_figures') GROUP BY c.name"
                ).fetchall()
            finally:
                con.close()
            m = {r[0]: int(r[1]) for r in rows}
            return m.get("manual_chunks"), m.get("manual_figures")
        except Exception:
            return None, None

    def is_built(self) -> bool:
        db = os.path.join(self.persist_dir, "chroma.sqlite3")
        if not os.path.isfile(db) or os.path.getsize(db) < 8192:
            return False
        mf = self.manifest()
        stats = mf.get("stats") or {}
        if "manual_chunks" in stats:
            return int(stats.get("manual_chunks") or 0) > 0
        return True

    def summary(self, active_id: str, default_id: str) -> dict[str, Any]:
        mf = self.manifest()
        stats = mf.get("stats") or {}
        n_chunks = stats.get("manual_chunks", stats.get("chunks"))
        n_figs = stats.get("manual_figures", stats.get("figures"))
        if n_chunks is None or n_figs is None:
            # 老库（如 v1 无 manifest.json）从真实落盘的 index_summary.json 读取
            idx_sum = os.path.join(self.source_root, "index_summary.json")
            if os.path.exists(idx_sum):
                try:
                    with open(idx_sum, encoding="utf-8") as fh:
                        tot = (json.load(fh) or {}).get("total") or {}
                    if n_chunks is None:
                        n_chunks = tot.get("chunks")
                    if n_figs is None:
                        n_figs = tot.get("figures")
                except (OSError, ValueError):
                    pass
        extracted_figs_total = None
        try:
            idx_sum = os.path.join(self.source_root, "index_summary.json")
            if os.path.exists(idx_sum):
                with open(idx_sum, encoding="utf-8") as fh:
                    extracted_figs_total = ((json.load(fh) or {}).get("total") or {}).get("figures")
        except Exception:
            extracted_figs_total = None
        # 展示口径以 Chroma 实际入库集合计数为准（只读 sqlite 毫秒级查询，不加载嵌入模型），
        # 避免把解析抽图总数（如 v1 的 874）误当入库图数（v1 实际入库 849）展示给前端。
        c_chunks, c_figs = self._chroma_collection_counts()
        if c_chunks is not None:
            n_chunks = c_chunks
        if c_figs is not None:
            n_figs = c_figs
        return {
            "id": self.store_id,
            "label": self.label,
            "figures_extracted_total": extracted_figs_total,
            "strategy": self.strategy,
            "strategy_desc": self.strategy_desc,
            "persist_dir": self._safe_rel(self.persist_dir),
            "source_root": self._safe_rel(self.source_root),
            "chunk_min": self.chunk_min,
            "chunk_max": self.chunk_max,
            "overlap": self.overlap,
            "readonly": self.readonly,
            "built": self.is_built(),
            "chunks": n_chunks if n_chunks is not None else mf.get("chunk_count"),
            "figures": n_figs if n_figs is not None else mf.get("figure_count"),
            "is_active": self.store_id == active_id,
            "is_default": self.store_id == default_id,
        }


def _abs(path: str) -> str:
    return os.path.abspath(path if os.path.isabs(path) else os.path.join(ROOT, path))


def _fallback_registry() -> dict:
    return {
        "version": 1,
        "default": LEGACY_STORE_ID,
        "stores": {
            LEGACY_STORE_ID: {
                "label": "v1 原始库（兼容默认）",
                "persist_dir": os.path.relpath(LEGACY_PERSIST_DIR, ROOT).replace("\\", "/"),
                "source_root": os.path.relpath(LEGACY_SOURCE_ROOT, ROOT).replace("\\", "/"),
                "strategy": "v1-sentence-pack",
                "readonly": True,
            }
        },
    }


def load_registry(path: str | None = None) -> dict:
    p = path or REGISTRY_PATH
    if not os.path.exists(p):
        return _fallback_registry()
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return _fallback_registry()
    if not isinstance(data, dict) or not isinstance(data.get("stores"), dict) or not data["stores"]:
        return _fallback_registry()
    return data


def _save_registry(data: dict, path: str | None = None) -> None:
    p = path or REGISTRY_PATH
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, p)


def _spec_from_entry(store_id: str, entry: dict) -> StoreSpec:
    known = {
        "label", "persist_dir", "source_root", "strategy", "strategy_desc",
        "chunk_min", "chunk_max", "overlap", "readonly", "created_at",
    }
    extra = {k: v for k, v in entry.items() if k not in known}
    pdir = _abs(entry.get("persist_dir") or os.path.join("vectorstores", store_id))
    sroot = _abs(entry.get("source_root") or DEFAULT_SOURCE_ROOT)
    readonly = bool(entry.get("readonly", False)) or os.path.normcase(pdir) == os.path.normcase(LEGACY_PERSIST_DIR)
    return StoreSpec(
        store_id=store_id,
        label=str(entry.get("label") or store_id),
        persist_dir=pdir,
        source_root=sroot,
        strategy=str(entry.get("strategy") or "unknown"),
        strategy_desc=str(entry.get("strategy_desc") or ""),
        chunk_min=entry.get("chunk_min"),
        chunk_max=entry.get("chunk_max"),
        overlap=entry.get("overlap"),
        readonly=readonly,
        created_at=str(entry.get("created_at") or ""),
        meta=extra,
    )


def list_stores() -> list[StoreSpec]:
    reg = load_registry()
    return [_spec_from_entry(sid, ent or {}) for sid, ent in reg["stores"].items()]


def get_store_spec(store_id: str | None = None) -> StoreSpec:
    reg = load_registry()
    sid = store_id or resolve_active_store_id()
    if sid not in reg["stores"]:
        avail = ", ".join(sorted(reg["stores"].keys()))
        raise KeyError("未注册的向量库 '%s'（可用：%s）。请先在 configs/vectorstores.json 注册或用 register_store()。" % (sid, avail))
    return _spec_from_entry(sid, reg["stores"][sid] or {})


def store_id_for_index(idx) -> str:
    """根据 DualIndex 实例反查其在注册表中对应的 store_id（按 persist_dir 优先、source_root 次之）。"""
    if idx is None:
        return resolve_active_store_id()
    pdir = os.path.normcase(os.path.abspath(getattr(idx, "persist_dir", "") or ""))
    sroot = os.path.normcase(os.path.abspath(getattr(idx, "source_root", "") or ""))
    specs = list_stores()
    if pdir:
        for sp in specs:
            if os.path.normcase(os.path.abspath(sp.persist_dir)) == pdir:
                return sp.store_id
    if sroot:
        for sp in specs:
            if os.path.normcase(os.path.abspath(sp.source_root)) == sroot:
                return sp.store_id
    return resolve_active_store_id()


def resolve_active_store_id() -> str:
    """当前进程实际路由到的 store_id。"""
    with _LOCK:
        if _ACTIVE_OVERRIDE:
            reg = load_registry()
            if _ACTIVE_OVERRIDE in reg["stores"]:
                return _ACTIVE_OVERRIDE
        env_id = os.environ.get(ENV_STORE_KEY, "").strip()
        reg = load_registry()
        if env_id and env_id in reg["stores"]:
            return env_id
        default_id = reg.get("default")
        if default_id in reg["stores"]:
            return default_id
        return next(iter(reg["stores"].keys()))


def built_store_ids() -> list[str]:
    """按注册表顺序返回所有已建成（is_built）的 store_id。"""
    reg = load_registry()
    out: list[str] = []
    for sid, ent in reg["stores"].items():
        if _spec_from_entry(sid, ent or {}).is_built():
            out.append(sid)
    return out


def resolve_eval_store_id() -> str:
    """评测集锚点(source_chunk)所属源库 ID：RAG_EVAL_STORE > LEGACY_STORE_ID（默认 v1 基线）。"""
    env_id = os.environ.get(ENV_EVAL_STORE_KEY, "").strip()
    if env_id:
        return env_id
    reg = load_registry()
    if LEGACY_STORE_ID in reg["stores"]:
        return LEGACY_STORE_ID
    built = built_store_ids()
    return built[0] if built else LEGACY_STORE_ID


def resolve_secondary_store_id(primary: str | None = None) -> str:
    """给双库对比/测试选第二库：RAG_SECOND_STORE > 注册表里另一个已建库（优先非 legacy 库）。"""
    env_id = os.environ.get(ENV_SECOND_STORE_KEY, "").strip()
    if env_id:
        return env_id
    primary_id = primary or resolve_active_store_id()
    built = built_store_ids()
    others = [s for s in built if s != primary_id]
    non_legacy = [s for s in others if s != LEGACY_STORE_ID]
    if non_legacy:
        return non_legacy[0]
    if others:
        return others[0]
    reg = load_registry()
    for sid in reg["stores"]:
        if sid != primary_id:
            return sid
    return primary_id


def resolve_ocr_ref_store_id() -> str:
    """共享 OCR 原文基准参考库：RAG_OCR_REF_STORE > 注册表里含 elements.jsonl 的非 legacy 已建库 > 任意已建库。"""
    env_id = os.environ.get(ENV_OCR_REF_STORE_KEY, "").strip()
    if env_id:
        return env_id
    reg = load_registry()
    entries = list(reg["stores"].items())

    def _built_spec(sid: str, ent: dict):
        sp = _spec_from_entry(sid, ent or {})
        return sp if sp.is_built() else None

    def _has_elements(sp) -> bool:
        root = sp.chunks_jsonl_dir
        try:
            for name in os.listdir(root):
                if os.path.isfile(os.path.join(root, name, "elements.jsonl")):
                    return True
        except OSError:
            pass
        return False

    built_specs = [(sid, sp) for sid, ent in entries for sp in [_built_spec(sid, ent)] if sp is not None]
    ordered = [x for x in built_specs if x[0] != LEGACY_STORE_ID] + [x for x in built_specs if x[0] == LEGACY_STORE_ID]
    for _sid, sp in ordered:
        if _has_elements(sp):
            return sp.store_id
    if ordered:
        return ordered[0][0]
    for sid, _ent in entries:
        return sid
    return LEGACY_STORE_ID


def _warm_index(idx) -> None:
    try:
        idx.search_chunks("预热", k=1)
        if hasattr(idx, "search_chunks_hybrid"):
            idx.search_chunks_hybrid("预热", k=1)
    except Exception:
        # 预热失败不阻断建库/切换流程，首次真实查询会暴露具体问题
        pass


def invalidate_index_cache(store_id: str | None = None,
                           persist_dir: str | None = None) -> None:
    """重建或覆写 Chroma 后清理进程内缓存的 DualIndex，避免下次 get_index 返回旧索引缓存。

    只从缓存移除引用，不置空 cached.client，避免打断正在使用旧实例的在途请求。
    不带参数时清空全部缓存。
    """
    keys: set[str] = set()
    if persist_dir:
        keys.add(os.path.normcase(os.path.abspath(persist_dir)))
    if store_id:
        try:
            spec = get_store_spec(store_id)
            keys.add(os.path.normcase(os.path.abspath(spec.persist_dir)))
        except KeyError:
            pass
    with _LOCK:
        if not keys:
            _INDEX_CACHE.clear()
        else:
            for k in keys:
                _INDEX_CACHE.pop(k, None)


def get_index(store_id: str | None = None, warmup: bool = True):
    """按 store_id 获取 DualIndex（进程内按 persist_dir 缓存，切换库无需重新加载嵌入模型）。"""
    from .vectorstore import DualIndex

    spec = get_store_spec(store_id)
    if not spec.is_built():
        raise FileNotFoundError(
            "向量库 '%s' 尚未建库（%s 下没有 chroma.sqlite3）" % (spec.store_id, spec.persist_dir))
    key = os.path.normcase(spec.persist_dir)
    with _LOCK:
        idx = _INDEX_CACHE.get(key)
        if idx is None:
            idx = DualIndex(spec.persist_dir)
            # 以注册表配置为准（manifest 缺省时的兜底）
            if spec.source_root and os.path.isdir(spec.source_root):
                idx.source_root = spec.source_root
            if warmup:
                _warm_index(idx)
            _INDEX_CACHE[key] = idx
        return idx


def switch_store(store_id: str, persist: bool = False, warmup: bool = True) -> dict[str, Any]:
    """切换当前进程路由到的向量库；persist=True 时同时写回注册表 default。"""
    global _ACTIVE_OVERRIDE
    spec = get_store_spec(store_id)
    get_index(store_id, warmup=warmup)      # 先确认库能正常打开并预热，失败则不改路由
    with _LOCK:
        if persist:
            reg = load_registry()
            reg["default"] = store_id
            _save_registry(reg)
            _ACTIVE_OVERRIDE = None
        else:
            _ACTIVE_OVERRIDE = store_id
    return status_payload()


def set_default_store(store_id: str) -> dict[str, Any]:
    """修改注册表默认库（同时影响重启后的服务与未指定 --store 的脚本）。"""
    spec = get_store_spec(store_id)
    if not spec.is_built():
        raise FileNotFoundError(f"向量库 '{store_id}' 尚未建成（{spec.persist_dir} 无有效 Chroma 数据），不能设为默认库。")
    reg = load_registry()
    reg["default"] = store_id
    _save_registry(reg)
    return status_payload()


def register_store(
    store_id: str,
    persist_dir: str,
    *,
    label: str = "",
    source_root: str | None = None,
    strategy: str = "",
    strategy_desc: str = "",
    chunk_min: int | None = None,
    chunk_max: int | None = None,
    overlap: int | None = None,
    readonly: bool | None = None,
    set_default: bool = False,
    extra: dict | None = None,
) -> StoreSpec:
    """注册（或更新）一个向量库到 configs/vectorstores.json。

    以后新建第 3、4…N 个向量库，只要调用本函数（或 scripts/store_cli.py register），
    立刻就能被路由到，无需修改任何业务代码。
    注意：更新已有条目时，未显式传入（空字符串/None）的字段保留原值，防止误覆盖 label/source_root。
    """
    if not store_id or not store_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("store_id 只能包含字母、数字、下划线、短横线，且不能为空")
    pdir = _abs(persist_dir)
    reg = load_registry()
    existing = reg["stores"].get(store_id, {}) or {}
    is_legacy = (os.path.normcase(pdir) == os.path.normcase(LEGACY_PERSIST_DIR)
                 or store_id == LEGACY_STORE_ID)
    if is_legacy and existing:
        # 原库注册项保护：不允许把 v1-legacy 指向其他目录，也不允许改插图根或解除只读
        req_pdir = os.path.normcase(os.path.abspath(pdir))
        if req_pdir != os.path.normcase(LEGACY_PERSIST_DIR):
            raise PermissionError("不允许修改 v1-legacy 的 persist_dir（必须保持指向原 vectorstore/）。")
        if source_root is not None:
            req_sroot = os.path.normcase(os.path.abspath(_abs(source_root)))
            if req_sroot != os.path.normcase(os.path.abspath(LEGACY_SOURCE_ROOT)):
                raise PermissionError("不允许修改 v1-legacy 的 source_root。")
        pdir = LEGACY_PERSIST_DIR
        source_root = existing.get("source_root", to_rel_path(LEGACY_SOURCE_ROOT))

    def _rel(p: str) -> str:
        try:
            if os.path.commonpath([os.path.normcase(p), os.path.normcase(ROOT)]) == os.path.normcase(ROOT):
                return os.path.relpath(p, ROOT).replace("\\", "/")
        except ValueError:
            pass
        return p

    sroot = _abs(source_root) if source_root else (
        _abs(existing["source_root"]) if existing.get("source_root")
        else os.path.join(pdir, "extracted"))

    entry: dict[str, Any] = {
        "label": label or existing.get("label") or store_id,
        "persist_dir": _rel(pdir),
        "source_root": _rel(sroot),
        "strategy": strategy or existing.get("strategy") or "custom",
        "strategy_desc": strategy_desc if strategy_desc != "" else (existing.get("strategy_desc") or ""),
        "chunk_min": chunk_min if chunk_min is not None else existing.get("chunk_min"),
        "chunk_max": chunk_max if chunk_max is not None else existing.get("chunk_max"),
        "overlap": overlap if overlap is not None else existing.get("overlap"),
        "readonly": True if is_legacy else (bool(readonly) if readonly is not None else bool(existing.get("readonly", False))),
        "created_at": existing.get("created_at") or time.strftime("%Y-%m-%d"),
    }
    # 继承已有 extra 字段（非标准键）
    for k, v in existing.items():
        if k not in entry:
            entry[k] = v
    if extra:
        entry.update(extra)

    old_entry = existing
    if old_entry.get("persist_dir"):
        old_pdir = _abs(old_entry["persist_dir"])
        with _LOCK:
            _INDEX_CACHE.pop(os.path.normcase(old_pdir), None)
    reg["stores"][store_id] = entry
    if set_default:
        spec_tmp = _spec_from_entry(store_id, entry)
        if not spec_tmp.is_built():
            raise FileNotFoundError(f"向量库 '{store_id}' 尚未建成，不能设为默认库。")
        reg["default"] = store_id
    _save_registry(reg)
    invalidate_index_cache(store_id=store_id)
    return _spec_from_entry(store_id, entry)


def unregister_store(store_id: str, delete_files: bool = False) -> None:
    """从注册表注销一个向量库。默认绝不删除磁盘文件；v1-legacy 原库禁止注销；readonly 库禁止删文件。"""
    global _ACTIVE_OVERRIDE
    if store_id == LEGACY_STORE_ID:
        raise PermissionError("v1-legacy 为课设要求完整保留的原始向量库，不允许从路由注册表注销。")
    spec = get_store_spec(store_id)
    if os.path.normcase(spec.persist_dir) == os.path.normcase(LEGACY_PERSIST_DIR):
        raise PermissionError("指向 vectorstore/ 的注册项受保护，不允许注销。")
    if delete_files:
        assert_writable_target(spec.persist_dir)
        protected_dirs = [
            ROOT, os.path.join(ROOT, "data"), LEGACY_SOURCE_ROOT,
            os.path.join(ROOT, "vectorstores"), LEGACY_PERSIST_DIR,
            os.path.dirname(ROOT),
        ]
        target_norm = os.path.normcase(os.path.abspath(spec.persist_dir))
        if any(target_norm == os.path.normcase(os.path.abspath(pd)) for pd in protected_dirs):
            raise PermissionError(f"目标目录 {spec.persist_dir} 属于受保护目录，禁止递归删除。")

    reg = load_registry()
    del reg["stores"][store_id]
    if reg.get("default") == store_id:
        # 原默认被注销时回落到第一个已建成的非只读/保留库
        built_fallback = None
        for sid, ent in reg["stores"].items():
            sp = _spec_from_entry(sid, ent or {})
            if sp.is_built():
                built_fallback = sid
                break
        reg["default"] = built_fallback or next(iter(reg["stores"].keys()), LEGACY_STORE_ID)
    _save_registry(reg)
    with _LOCK:
        if _ACTIVE_OVERRIDE == store_id:
            _ACTIVE_OVERRIDE = None
        cached = _INDEX_CACHE.pop(os.path.normcase(spec.persist_dir), None)
    if cached is not None:
        cached.client = None
        import gc
        gc.collect()
    if delete_files and not spec.readonly:
        import shutil
        if os.path.isdir(spec.persist_dir):
            shutil.rmtree(spec.persist_dir)


def assert_writable_target(persist_dir: str, allow_overwrite: bool = False) -> None:
    """保护 v1 原库与 readonly 注册库不被重建脚本误清空/覆盖。"""
    pdir = _abs(persist_dir)
    if os.path.normcase(pdir) == os.path.normcase(LEGACY_PERSIST_DIR):
        if not allow_overwrite:
            raise PermissionError(
                "禁止覆盖/清空原有向量库 vectorstore/（课设要求完整保留）。"
                "新库请使用 vectorstores/<store_id>/ 目录。")
        return
    for spec in list_stores():
        if os.path.normcase(spec.persist_dir) == os.path.normcase(pdir) and spec.readonly and not allow_overwrite:
            raise PermissionError("目标库 '%s' 标记为 readonly，禁止覆盖写入。" % spec.store_id)


def status_payload() -> dict[str, Any]:
    reg = load_registry()
    active = resolve_active_store_id()
    default_id = reg.get("default")
    items = [_spec_from_entry(sid, ent or {}).summary(active, default_id)
             for sid, ent in reg["stores"].items()]
    cur = next((it for it in items if it["id"] == active), None)
    return {
        "active": active,
        "default": default_id,
        "active_label": cur["label"] if cur else active,
        "env_override": os.environ.get(ENV_STORE_KEY, "") or None,
        "items": items,
    }
def to_rel_path(p: str) -> str:
    """相对 ROOT 的路径（使用正斜杠）；跨盘符等无法相对表示时返回绝对路径（绝不抛 ValueError）。"""
    ap = os.path.abspath(p)
    try:
        if os.path.commonpath([os.path.normcase(ap), os.path.normcase(ROOT)]) == os.path.normcase(ROOT):
            return os.path.relpath(ap, ROOT).replace("\\", "/")
    except ValueError:
        pass
    return ap


def pop_store_id_arg(argv: list[str] | None = None) -> str | None:
    """从命令行参数中提取并移除 --store-id <id>（或 --store-id=<id>），不干扰脚本原有位置参数。"""
    import sys
    target = sys.argv if argv is None else argv
    sid = None
    i = 1
    while i < len(target):
        a = target[i]
        if a == "--store-id" and i + 1 < len(target):
            sid = target[i + 1]
            del target[i:i + 2]
            continue
        if a.startswith("--store-id="):
            sid = a.split("=", 1)[1]
            del target[i]
            continue
        i += 1
    return sid


def out_path_for_store(default_path: str, store_id: str | None = None) -> str:
    """评测报告路径隔离：非 v1-legacy 库自动在文件名中插入 .<store_id> 后缀，绝不覆盖 v1 报告。"""
    active = store_id or resolve_active_store_id()
    if active == LEGACY_STORE_ID:
        return default_path
    stem, ext = os.path.splitext(default_path)
    return f"{stem}.{active}{ext or '.json'}"

