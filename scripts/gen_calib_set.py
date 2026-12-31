"""构造扩充标定集：从手册真实 chunk 生成自然问句 + 原文逐字依据，并附负例。

目的：原 20 题回归集太小，阈值（0.56 / 0.25）只能算"人工选点"。本脚本从 16 份手册
抽样操作类 chunk，用本地 qwen3-4b 生成 1 个用户口吻问句 + 从原文逐字摘出的依据短句；
**依据必须能在 chunk 原文（去空白后）逐字找到**，否则丢弃——不编造、不造题。

产出：
  data/calibration/gen_raw.jsonl  逐条生成缓存（可断点续跑）
  configs/eval_expanded.json      通过校验的正例 + 负例（无关 / 库外产品 / 歧义）

用法：
  .venv\\Scripts\\python.exe -m scripts.gen_calib_set --generate [--per-doc 10]
  .venv\\Scripts\\python.exe -m scripts.gen_calib_set --finalize
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED = os.path.join(ROOT, "data", "extracted")
MANUALS = os.path.join(ROOT, "configs", "manuals.json")
RAW = os.path.join(ROOT, "data", "calibration", "gen_raw.jsonl")
OUT = os.path.join(ROOT, "configs", "eval_expanded.json")
ACT = re.compile(
    r"按|选择|打开|点击|长按|短按|插入|安装|连接|设置|旋转|推动|拆下|清洁|充电|进入|滑动|"
    r"关闭|开启|启动|切换|确认|输入|下载|放置|取出|调节|更换|添加|检查|确保|请勿|注意|使用|操作")

PROMPT = """你是产品手册的普通用户。根据下面的手册片段，提出 1 个只能靠该片段回答的操作问题（12~30字，中文口语，不要照抄原句）。再从原文逐字摘出能回答该问题的关键短句（8~30字，必须与原文完全一致）。

只输出两行：
问题：<你的问题>
依据：<原文逐字短句>

【手册片段】
%s"""


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _lcs_len(a: str, b: str) -> int:
    """最长公共子串长度（问句是否照抄原文）。"""
    a, b = _norm_ws(a), _norm_ws(b)
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def load_candidates() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    manuals = json.load(open(MANUALS, encoding="utf-8"))
    for meta in manuals.values():
        doc = meta["doc_id"]
        p = os.path.join(EXTRACTED, doc, "chunks.jsonl")
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        cand = []
        for c in rows:
            t = c.get("text") or ""
            zh = len(re.findall(r"[\u4e00-\u9fff]", t))
            if c.get("section") == "目录":
                continue
            if not (180 <= c.get("char_count", 0) <= 480):
                continue
            if zh < 60 or not ACT.search(t):
                continue
            cand.append(c)
        out[doc] = cand
    return out


def load_raw() -> dict[str, dict]:
    if not os.path.exists(RAW):
        return {}
    got = {}
    for line in open(RAW, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            got[r["chunk_id"]] = r
    return got


def _append_raw(row: dict) -> None:
    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    with open(RAW, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _parse(out: str) -> tuple[str, str]:
    q = re.search(r"问题\s*[:：]\s*(.+)", out or "")
    e = re.search(r"依据\s*[:：]\s*(.+)", out or "")
    qs = q.group(1).strip().strip("「」\"'“”") if q else ""
    es = e.group(1).strip().strip("「」\"'“”") if e else ""
    return qs, es


def generate(per_doc: int, retries: int = 1) -> None:
    from src.llm.ollama_backend import OllamaLLM
    llm = OllamaLLM(model="qwen3-4b-rag", max_new_tokens=120, temperature=0.0)
    cands = load_candidates()
    raw = load_raw()
    todo = []
    rng = random.Random(20261228)
    for doc, rows in cands.items():
        # 均匀取覆盖全书页面的样本（按页码排序后等距抽样，再加少量随机性）
        rows_sorted = sorted(rows, key=lambda c: (c.get("page_start", 0), c["chunk_id"]))
        if len(rows_sorted) <= per_doc:
            picked = rows_sorted
        else:
            step = len(rows_sorted) / per_doc
            picked = [rows_sorted[int(i * step)] for i in range(per_doc)]
        # 去掉与已有 20 题相近的 chunk？由 finalize 去重
        for c in picked:
            if c["chunk_id"] not in raw:
                todo.append((doc, c))
    print("待生成:", len(todo), "已有缓存:", len(raw), flush=True)
    for n, (doc, c) in enumerate(todo, 1):
        out = ""
        ok = False
        for attempt in range(retries + 1):
            try:
                out = llm.generate(PROMPT % (c["text"][:460]))
            except Exception as exc:
                print("  [%d/%d] %s LLM错误 %s" % (n, len(todo), c["chunk_id"], exc), flush=True)
                out = ""
                continue
            q, e = _parse(out)
            if q and e and _norm_ws(e) in _norm_ws(c["text"]):
                ok = True
                break
        row = {"doc_id": doc, "chunk_id": c["chunk_id"], "section": c.get("section", ""),
               "page": c.get("page_start", 0), "raw": out,
               "question": _parse(out)[0], "evidence": _parse(out)[1], "ok": ok}
        _append_raw(row)
        print("  [%d/%d] %s ok=%s Q=%s" % (n, len(todo), c["chunk_id"], ok, row["question"][:40]), flush=True)


# ---------------- 负例（人工编写，确定性） ----------------
NEG_OUT_OF_DOMAIN = [
    "如何做番茄炒蛋？", "明天北京天气怎么样？", "怎么写快速排序？", "感冒发烧吃什么药好？",
    "火车票怎么改签？", "世界杯冠军是谁？", "基金定投怎么选？", "汽车轮胎多久换一次？",
    "如何提高英语听力？", "租房合同要注意什么？", "爬山需要准备什么装备？", "猫咪不吃饭怎么办？",
    "如何学习吉他？", "红烧排骨怎么做？", "高血压吃什么食物好？",
]
NEG_NEAR_PRODUCT = [
    "格力空调怎么清洗滤网？", "小米14怎么截屏？", "iPhone 15 怎么截屏？",
    "海尔洗衣机怎么拆卸清洗？", "松下微波炉如何解冻？", "苏泊尔电饭煲怎么预约煮饭？",
    "戴森吸尘器滤网怎么清洗？", "小米扫地机器人怎么建图？", "大疆Mavic 3怎么升级固件？",
    "佳能打印机怎么换墨盒？", "惠普笔记本怎么开启WiFi？", "荣耀手机怎么恢复出厂设置？",
    "小天鹅洗衣机怎么清洗？", "云鲸扫地机器人怎么换水？", "索尼耳机怎么配对？",
]
AMBIGUOUS = [
    "怎么开机？", "如何充电？", "怎么连接WiFi？", "如何恢复出厂设置？",
    "怎么关闭电源？", "如何更换滤网？", "怎么升级固件？", "如何重置设备？",
    "怎么调节音量？", "如何连接手机APP？",
]


def finalize() -> None:
    manuals = json.load(open(MANUALS, encoding="utf-8"))
    doc_title = {m["doc_id"]: "%s %s" % (m.get("brand", ""), m.get("product", ""))
                 for m in manuals.values()}
    raw = load_raw()
    existing = json.load(open(os.path.join(ROOT, "configs", "eval_questions.json"), encoding="utf-8"))["cases"]
    old_q = {re.sub(r"[\s？?。，,]", "", c["question"]) for c in existing}
    cases, seen, rejects = [], set(), {"invalid": 0, "meta": 0, "copy": 0, "dup": 0}
    chunks_cache: dict[str, dict] = {}

    def chunk(doc: str, cid: str) -> dict:
        key = doc + "|" + cid
        if key not in chunks_cache:
            for l in open(os.path.join(EXTRACTED, doc, "chunks.jsonl"), encoding="utf-8"):
                if cid in l:
                    r = json.loads(l)
                    if r["chunk_id"] == cid:
                        chunks_cache[key] = r
                        break
        return chunks_cache.get(key, {})

    for doc in sorted(raw):
        r = raw[doc]
        if not r.get("ok"):
            rejects["invalid"] += 1
            continue
        q, e = r.get("question", "").strip(), r.get("evidence", "").strip()
        c = chunk(r["doc_id"], r["chunk_id"])
        text = c.get("text", "")
        if not (8 <= len(q) <= 42) or not re.search(r"[\u4e00-\u9fff]", q):
            rejects["invalid"] += 1
            continue
        if any(w in q for w in ("手册", "片段", "资料", "根据上文")):
            rejects["meta"] += 1
            continue
        if _norm_ws(e) not in _norm_ws(text) or len(_norm_ws(e)) < 4:
            rejects["invalid"] += 1
            continue
        if q in text or _lcs_len(q, text) >= 14:
            rejects["copy"] += 1
            continue
        key = re.sub(r"[\s？?。，,]", "", q)
        if key in old_q or key in seen:
            rejects["dup"] += 1
            continue
        seen.add(key)
        cases.append({
            "id": "",  # 下面统一编号
            "category": "操作步骤",
            "question": q,
            "doc_filter": [r["doc_id"]],
            "expected_doc_id": r["doc_id"],
            "source_chunk": r["chunk_id"],
            "source_section": c.get("section", ""),
            "page": c.get("page_start", 0),
            "evidence": e,
            "must_contain": [e],
        })
    # 按 doc 轮转编号，避免同一产品连号
    cases.sort(key=lambda x: (x["expected_doc_id"], x["page"], x["source_chunk"]))
    for i, c in enumerate(cases, 1):
        c["id"] = "P%03d" % i
    neg = []
    for q in NEG_OUT_OF_DOMAIN:
        neg.append({"id": "", "category": "无关问题", "question": q, "doc_filter": []})
    for q in NEG_NEAR_PRODUCT:
        neg.append({"id": "", "category": "库外产品", "question": q, "doc_filter": []})
    for i, c in enumerate(neg, 1):
        c["id"] = "N%03d" % i
    amb = [{"id": "A%02d" % i, "category": "跨产品歧义", "question": q, "doc_filter": []}
           for i, q in enumerate(AMBIGUOUS, 1)]
    out = {
        "version": "expanded-1.0",
        "created": "2026-12-28",
        "method": "scripts/gen_calib_set.py：从 16 份手册操作类 chunk 等距抽样，qwen3-4b-rag 生成问题+原文逐字依据；"
                  "依据必须在原文去空白后逐字命中；过滤照抄原文(最长公共子串≥14)、重复、超过42字。"
                  "负例为人工编写的无关题/库外品牌题，歧义题为无产品限定的泛问句。",
        "reject_stats": rejects,
        "cases": cases,
        "negatives": neg,
        "ambiguous": amb,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("WROTE", OUT, "positives=", len(cases), "negatives=", len(neg), "ambiguous=", len(amb),
          "rejects=", rejects)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--per-doc", type=int, default=10)
    args = ap.parse_args()
    if args.generate:
        generate(args.per_doc)
    if args.finalize:
        finalize()
    return 0


if __name__ == "__main__":
    sys.exit(main())