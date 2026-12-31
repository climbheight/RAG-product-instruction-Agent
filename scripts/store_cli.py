"""多向量库路由统一管理 CLI（配合 scripts/*.ps1 一键调用）。

通用路由说明：
- 路由表保存在 configs/vectorstores.json，不是写死的两个库；以后新建任意第 N 个向量库，
  既可用 `build` 子命令一键切分建库并自动注册，也可用 `register` 把任何已建好的外部 Chroma 库目录注册进来。
- 原有 vectorstore/ 注册为 v1-legacy（readonly），永远保留、不可注销、不可被覆盖写。

子命令：
  list       列出所有注册向量库与当前激活/默认库
  switch     切换向量库（--persist 写注册表默认库；默认尝试同步热切本地运行中的 FastAPI）
  register   把一个已有 Chroma 目录注册进路由（支持任意目录、任意来源）
  unregister 从路由注销一个非保留库（--delete-files 才删磁盘目录，默认绝不删文件）
  build      调 src.ingestion.build_store 新建/重建向量库并注册
  protect    设置/取消某库 readonly 写保护标记（v1-legacy 始终只读不可解除）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.retrieval import store_router


def _try_live_api_switch(api_base: str, store_id: str, persist: bool) -> str:
    url = api_base.rstrip("/") + "/api/stores/active"
    body = json.dumps({"store_id": store_id, "persist": persist}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return f"本地 API 已同步切换（{url}）：active={data.get('active')} stats={data.get('stats')}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return f"本地 API（{api_base}）当前未运行或不可达（{type(e).__name__}），不影响磁盘配置；启动服务时将使用新的默认库。"


def cmd_list(args) -> int:
    st = store_router.status_payload()
    if args.json:
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0
    print(f"路由默认库 default = {st['default']}   当前解析激活库 active = {st['active']}   "
          f"环境变量 VECTOR_STORE 覆盖 = {st.get('env_override') or '(未设置)'}")
    print("-" * 96)
    for it in st["items"]:
        mark = ("[激活]" if it["is_active"] else "      ") + ("[默认]" if it["is_default"] else "")
        built = "已建库" if it["built"] else "未建库"
        ro = "只读" if it["readonly"] else "可写"
        ch, fg = it.get("chunks"), it.get("figures")
        cnt = f"{ch} 片段/{fg} 图" if ch is not None else "规模未知"
        cm = f"{it.get('chunk_min') or '-'}~{it.get('chunk_max') or '-'}(重叠{it.get('overlap') or '-'})"
        print(f"{mark} {it['id']:14s} {built}/{ro}  {cnt:22s} 切分 {cm:18s} 目录 {it['persist_dir']}")
        print(f"       策略: {it['strategy']} | 名称: {it['label']} | 插图根: {it['source_root']}")
    return 0


def cmd_switch(args) -> int:
    st = store_router.switch_store(args.store_id, persist=args.persist, warmup=True)
    print(f"进程内切换成功：active={st['active']}  default={st['default']}  "
          f"persisted_default={'是' if args.persist else '否（仅本次，下次启动仍用注册表默认库）'}")
    if not args.no_live_api:
        msg = _try_live_api_switch(args.api_base, args.store_id, args.persist)
        print(msg)
    return 0


def cmd_register(args) -> int:
    spec = store_router.register_store(
        args.store_id, args.persist_dir,
        label=args.label or "",
        source_root=args.source_root or None,
        strategy=args.strategy or "external-custom",
        strategy_desc=args.strategy_desc or "外部注册向量库（通过 scripts/store_cli.py register 注册）",
        chunk_min=args.chunk_min, chunk_max=args.chunk_max, overlap=args.overlap,
        readonly=True if args.readonly else None,
        set_default=args.set_default,
    )
    built_note = "已检测到有效 Chroma 库" if spec.is_built() else "警告：该目录暂未检测到有效 Chroma 数据（is_built=False，建成后自动可切）"
    print(f"注册成功：{spec.store_id} -> {spec.persist_dir}（插图根 {spec.source_root}）｜{built_note}")
    return 0


def cmd_unregister(args) -> int:
    store_router.unregister_store(args.store_id, delete_files=args.delete_files)
    print(f"已从路由注销 {args.store_id}（{'已同步删除其 persist_dir 目录' if args.delete_files else '磁盘文件完整保留，仅移出路由表'}）")
    return 0


def cmd_protect(args) -> int:
    spec = store_router.get_store_spec(args.store_id)
    if spec.store_id == store_router.LEGACY_STORE_ID and not args.readonly:
        raise PermissionError("%s 原始库必须保持只读保护，不能解除。" % store_router.LEGACY_STORE_ID)
    store_router.register_store(
        spec.store_id, spec.persist_dir, readonly=bool(args.readonly))
    print(f"{spec.store_id} 只读保护已设为 {bool(args.readonly)}")
    return 0


def cmd_build(args) -> int:
    from src.ingestion.build_store import build_store
    mf = build_store(
        args.store_id,
        reparse=args.reparse,
        reuse_elements_dir=args.reuse_elements,
        persist_dir=args.persist_dir,
        source_root=args.source_root,
        label=args.label or "",
        chunk_min=args.chunk_min,
        chunk_max=args.chunk_max,
        overlap=args.overlap,
        parent_max=args.parent_max,
        h2_flush_threshold=args.h2_flush_threshold,
        limit_docs=args.limit_docs,
        set_default=args.set_default,
    )
    print(json.dumps({"store_id": mf["store_id"], "stats": mf["stats"],
                      "source_root": mf["source_root"]}, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="多向量库路由管理 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="列出所有向量库")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(fn=cmd_list)

    p_sw = sub.add_parser("switch", help="切换向量库")
    p_sw.add_argument("store_id", help="目标向量库 ID（需在注册表中且已建成）")
    p_sw.add_argument("--persist", action="store_true", help="同时写入注册表 default（重启后生效）")
    p_sw.add_argument("--no-live-api", action="store_true", help="不尝试同步切换本地运行中的 FastAPI")
    p_sw.add_argument("--api-base", default="http://127.0.0.1:8000")
    p_sw.set_defaults(fn=cmd_switch)

    p_rg = sub.add_parser("register", help="注册已有 Chroma 目录")
    p_rg.add_argument("store_id")
    p_rg.add_argument("persist_dir")
    p_rg.add_argument("--source-root", default=None)
    p_rg.add_argument("--label", default="")
    p_rg.add_argument("--strategy", default="")
    p_rg.add_argument("--strategy-desc", default="")
    p_rg.add_argument("--chunk-min", type=int, default=None)
    p_rg.add_argument("--chunk-max", type=int, default=None)
    p_rg.add_argument("--overlap", type=int, default=None)
    p_rg.add_argument("--readonly", action="store_true")
    p_rg.add_argument("--set-default", action="store_true")
    p_rg.set_defaults(fn=cmd_register)

    p_ur = sub.add_parser("unregister", help="从路由注销")
    p_ur.add_argument("store_id")
    p_ur.add_argument("--delete-files", action="store_true")
    p_ur.set_defaults(fn=cmd_unregister)

    p_pt = sub.add_parser("protect", help="设置/解除只读保护")
    p_pt.add_argument("store_id")
    p_pt.add_argument("--readonly", action="store_true", help="加只读保护")
    p_pt.add_argument("--no-readonly", dest="readonly", action="store_false", help="解除只读保护")
    p_pt.set_defaults(fn=cmd_protect, readonly=True)

    p_bd = sub.add_parser("build", help="切分并构建新向量库并注册")
    p_bd.add_argument("store_id")
    p_bd.add_argument("--persist-dir", default=None)
    p_bd.add_argument("--source-root", default=None)
    p_bd.add_argument("--label", default="")
    p_bd.add_argument("--reparse", action="store_true")
    p_bd.add_argument("--reuse-elements", default=None)
    p_bd.add_argument("--chunk-min", type=int, default=None)
    p_bd.add_argument("--chunk-max", type=int, default=None)
    p_bd.add_argument("--overlap", type=int, default=None)
    p_bd.add_argument("--parent-max", type=int, default=1100)
    p_bd.add_argument("--h2-flush-threshold", type=int, default=140)
    p_bd.add_argument("--limit-docs", type=int, default=0)
    p_bd.add_argument("--set-default", action="store_true")
    p_bd.set_defaults(fn=cmd_build)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
