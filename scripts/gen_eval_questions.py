"""生成 20 题回归集（v2）。

【v1 为什么废掉】v1 用单字集合匹配选 chunk：

    qchars = set(re.findall(r"[\u4e00-\u9fff]", q))          # 单字！
    best = max(chunks, key=lambda c: len(qchars & set(c["text"])))

任何含「手/机/用/何」的段落都会高分，于是「长辈如何拨打电话」被配到了
「控制中心」那一段，must_contain 又是从那段开头抓的词，跟问题毫无关系。
结果 7 道题的「标准答案」压根不在对应手册里，跑出来的 0.75 命中率毫无意义。

【v2 做法】
1. 题目按手册**真实章节**出（先 dump 章节标题再人工定题），保证答案一定在库里；
2. must_contain 由人工选定为原文**逐字片段**（不是分词结果）；
3. 生成时强制断言：所有片段必须同时出现在**同一个 chunk** 里，
   否则直接抛错，不允许静默产出坏题。

用法：.venv/Scripts/python.exe -m scripts.gen_eval_questions
输出：configs/eval_questions.json
"""
from __future__ import annotations

import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED = os.path.join(ROOT, "data", "extracted")
MANUALS = os.path.join(ROOT, "configs", "manuals.json")
OUT = os.path.join(ROOT, "configs", "eval_questions.json")

# doc_id -> (问题, [必须逐字出现在同一 chunk 的原文片段])
# 每条都对着 data/extracted/<doc_id>/chunks.jsonl 的章节人工核过
SPEC = {
    "oppo_coloros_guide": (
        "如何调节手机屏幕亮度？", ["太阳", "拖动即可调节亮度"]),
    "tplink_wifi6_router": (
        "如何进入路由器管理页面？", ["输入tplogin.cn"]),
    "creality_ender3_v3se": (
        "3D 打印机如何进行打印预热？", ["打印预热"]),
    "huawei_pura70_ultra": (
        "手机如何隔空截屏？", ["隔空截屏", "快捷启动和手势"]),
    "huawei_watch_gt4": (
        "手表如何与手机配对连接？", ["华为运动健康", "配对成功"]),
    "dji_mic2": (
        "发射器和接收器如何配对？", ["充电盒", "自动配对"]),
    "dji_mini4pro": (
        "无人机首次使用需要移除什么？", ["云台保护锁扣"]),
    "dji_osmo_action5pro": (
        "运动相机如何开机？", ["长按快速切换按键"]),
    "dji_osmo_pocket3": (
        "如何安装 microSD 卡？", ["microSD 卡槽", "轻推"]),
    "pantum_p3300": (
        "打印机如何装入纸张？", ["完全抽出自动进纸盒"]),
    "unitree_g1": (
        "G1 机器人充电前有什么注意事项？", ["电池包温度降至室温", "官方充电器"]),
    "roborock_g10s_pro": (
        "给扫地机器人水箱加水有什么注意事项？", ["请勿过量添加石头官方清洁液"]),
    "midea_mb_fb40e551": (
        "电饭煲如何拆下内盖板清洗？", ["白色按钮", "卸下盖板"]),
    "lenovo_thinkpad_x1c_g12": (
        "笔记本如何连接 Wi-Fi 网络？", ["单击显示屏右下角的网络图标"]),
    "aito_m9_cockpit": (
        "如何开启巨幕投影？", ["巨幕投影", "前排座椅"]),
    "aito_m9_adas": (
        "如何开启或关闭自动驻车？", ["自动驻车", "踏板控制"]),
}


def main() -> None:
    with open(MANUALS, encoding="utf-8") as fh:
        manuals = json.load(fh)
    doc_ids = [v["doc_id"] for v in manuals.values()]

    missing = [d for d in doc_ids if d not in SPEC]
    if missing:
        raise SystemExit("SPEC 缺这些文档的题：%s" % missing)
    extra = [d for d in SPEC if d not in doc_ids]
    if extra:
        raise SystemExit("SPEC 里有不存在的 doc_id：%s" % extra)

    cases: list[dict] = []
    for i, doc_id in enumerate(doc_ids, 1):
        path = os.path.join(EXTRACTED, doc_id, "chunks.jsonl")
        with open(path, encoding="utf-8") as fh:
            chunks = [json.loads(l) for l in fh if l.strip()]
        question, anchors = SPEC[doc_id]

        # 找同时包含全部 anchors 的非目录 chunk（目录页的章节名不是操作依据）
        matched = [c for c in chunks
                   if c.get("section") != "目录"
                   and all(a in (c.get("text") or "") for a in anchors)]
        if not matched:
            detail = {a: sum(1 for c in chunks if a in (c.get("text") or ""))
                      for a in anchors}
            raise SystemExit(
                "%s 找不到同时包含 %s 的 chunk；各片段命中数：%s"
                % (doc_id, anchors, detail))
        best = matched[0]
        text = best.get("text", "")
        # 2026-12-28：放弃 pick_number 自动抓数字——正则抓的是 chunk 里第一个带单位数字，
        # 与问题语义无关（Q15 曾因此留下「30 秒」这种锚点原文里根本没有的断言）。
        # 数字断言统一留空；锚点正确性由 must_contain + _source_chunk 保证。
        num = None

        cases.append({
            "id": "Q%02d" % i,
            "question": question,
            "doc_filter": [doc_id],
            "expected_doc_id": doc_id,
            "must_contain": list(anchors),
            "forbidden": [],
            "numbers_must_appear": [num] if num else [],
            "expect_images": True,
            "min_score": 0.56,
            "category": "操作步骤",
            "_source_chunk": best.get("chunk_id", ""),
            "_source_section": best.get("section", ""),
        })

    # 4 道边界题（与 v1 相同，未改动）
    cases += [
        {"id": "Q17", "question": "红楼梦里贾宝玉为什么出家？",
         "doc_filter": [], "expected_doc_id": "", "must_contain": [], "forbidden": [],
         "numbers_must_appear": [], "expect_images": False, "min_score": 0.56,
         "category": "无关问题", "expect_route": "fallback"},
        {"id": "Q18", "question": "今天股市大盘走势如何？",
         "doc_filter": [], "expected_doc_id": "", "must_contain": [], "forbidden": [],
         "numbers_must_appear": [], "expect_images": False, "min_score": 0.56,
         "category": "无关问题", "expect_route": "fallback"},
        {"id": "Q19", "question": "   ",
         "doc_filter": [], "expected_doc_id": "", "must_contain": [], "forbidden": [],
         "numbers_must_appear": [], "expect_images": False, "min_score": 0.56,
         "category": "空输入", "expect_route": "fallback"},
        {"id": "Q20", "question": "怎么把机器人从充电座上搬起来？",
         "doc_filter": [], "expected_doc_id": "", "must_contain": [], "forbidden": [],
         "numbers_must_appear": [], "expect_images": False, "min_score": 0.56,
         "category": "跨产品歧义", "expect_single_doc_lock": True},
    ]

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"version": "2.0", "generated_by": "scripts/gen_eval_questions.py",
                   "note": "v2：题目按手册真实章节出，must_contain 为人工选定的原文逐字片段，"
                           "并断言全部片段同现于一个 chunk；v1 已作废（单字匹配导致题目与依据不匹配）。",
                   "cases": cases}, f, ensure_ascii=False, indent=2)
    print("WROTE", OUT, "cases:", len(cases))


if __name__ == "__main__":
    main()
