"""答案引用校验（防幻觉的程序化守卫）。

【诚实边界】这是**启发式词面核查**，不是语义蕴含判定（没有 NLI 模型）。
它能拦住最致命的"编造手册外参数/数值"——课程评分重点；
但释义性改写可能被误判，所以阈值保守，且界面必须标明"启发式核查"。

四道检查：
1. 引用覆盖：答案每行与 [i] 资料块做字符 n-gram 重叠，取最大值。
2. 无支撑行：重叠为 0 的非连接词行占比。
3. 数值/型号守卫：正则抽答案里的数值+单位、按键名，逐个在原文找，
   出现 1 个手册外数值即硬失败。
4. 重复退化：相邻同内容行 / 纯编号残行（只记录，按模型 gating 清理）。
"""
from __future__ import annotations

import re
from typing import Any

from .config import Thresholds
from .state import SelfCheckResult

# 数值 + 单位/量词。覆盖手册里常见的参数表达。
NUM_UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|℃|°C|°|W|V|A|mAh|GHz|MHz|GB|MB|KB|"
    r"分钟|秒|小时|次|档|级|米|厘米|毫米|kg|g|mL|L|度)"
)
# 行首步骤编号（不是参数）
STEP_PREFIX_RE = re.compile(r"^\s*\d+\s*[.、)）]\s*")
# 纯编号残行
BARE_NUM_RE = re.compile(r"^\s*\d+\s*[.、)）]?\s*$")
# 连接词/套话（无信息量，不算无支撑）
FILLER = {"", "回答", "答案", "如下", "以下是", "根据资料", "综上所述", "谢谢", "。", "，"}


def _ngrams(s: str, n: int) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def _strip_step(s: str) -> str:
    return STEP_PREFIX_RE.sub("", s).strip()


def _overlap(a: set[str], b: set[str]) -> float:
    if not a:
        return 0.0
    return len(a & b) / len(a)


def verify_citation(answer: str, context_blocks: list[str],
                    cfg: Thresholds) -> SelfCheckResult:
    """校验答案是否被资料支撑。返回结构化的 SelfCheckResult。"""
    blocks = [_strip_step(re.sub(r"\[\[FIG:[^\]]+\]\]", "", b))
              for b in (context_blocks or []) if (b or "").strip()]
    corpus = "\n".join(blocks)
    block_grams = [_ngrams(b, cfg.check_ngram) for b in blocks]

    lines = [_strip_step(x) for x in (answer or "").splitlines() if x.strip()]
    content_lines = [ln for ln in lines if ln not in FILLER and not BARE_NUM_RE.match(ln)]

    # 1) 引用覆盖 + 2) 无支撑行
    coverages = [_overlap(_ngrams(ln, cfg.check_ngram), bg)
                 for ln in content_lines for bg in block_grams] if content_lines else []
    per_line_best: dict[str, float] = {}
    for ln in content_lines:
        per_line_best[ln] = max(
            (_overlap(_ngrams(ln, cfg.check_ngram), bg) for bg in block_grams),
            default=0.0)
    overall = sum(per_line_best.values()) / len(per_line_best) if per_line_best else 0.0
    unsupported = [ln for ln, c in per_line_best.items() if c == 0.0]
    unsupported_ratio = len(unsupported) / len(content_lines) if content_lines else 1.0

    # 3) 数值守卫：答案里的每个"数值+单位"必须在原文出现
    answer_numbers = [m.group(0).strip() for m in NUM_UNIT_RE.finditer(answer or "")]
    foreign_numbers = []
    for num in answer_numbers:
        # 归一空白后做子串匹配（原文可能有全角/半角差异，保守处理）
        norm = re.sub(r"\s+", "", num)
        if norm not in re.sub(r"\s+", "", corpus):
            foreign_numbers.append(num)

    # 4) 重复退化检测（相邻同内容）
    stripped = 0
    prev_key = None
    for ln in content_lines:
        key = re.sub(r"^\d+\s*[.、)）]?\s*", "", ln)
        if prev_key is not None and key == prev_key:
            stripped += 1
        prev_key = key
    has_degenerate = stripped > 0 or any(BARE_NUM_RE.match(x) for x in lines)

    hard_fail = (
        (overall < cfg.min_citation_coverage) or
        (unsupported_ratio > cfg.max_unsupported_ratio) or
        bool(foreign_numbers)
    )
    if hard_fail:
        mode = "extractive"
        reason = []
        if overall < cfg.min_citation_coverage:
            reason.append("引用覆盖不足(%.2f<%.2f)" % (overall, cfg.min_citation_coverage))
        if unsupported_ratio > cfg.max_unsupported_ratio:
            reason.append("无支撑行占比过高(%.2f>%.2f)" % (
                unsupported_ratio, cfg.max_unsupported_ratio))
        if foreign_numbers:
            reason.append("检出手册外数值: %s" % ", ".join(foreign_numbers[:5]))
        r = "; ".join(reason)
    elif has_degenerate:
        mode = "strip"
        r = "检出重复退化，按模型策略清理"
    else:
        mode = "pass"
        r = "数值 %d/%d 命中原文，引用覆盖 %.2f" % (
            len(answer_numbers) - len(foreign_numbers), len(answer_numbers), overall)

    return {
        "passed": not hard_fail,
        "mode": mode,
        "coverage": round(overall, 4),
        "unsupported_lines": unsupported[:10],
        "foreign_numbers": foreign_numbers[:10],
        "reason": r,
    }


def extractive_answer(question: str, chunks: list[dict], max_sentences: int = 3) -> str:
    """硬失败时的程序兜底：从高分 chunk 抽与问题最相关的完整句子，照抄原文。"""
    if not chunks:
        return ""
    q_grams = _ngrams(question, 2)
    candidates: list[tuple[float, int, str]] = []
    for ci, ch in enumerate(chunks[:3]):
        text = re.sub(r"\[\[FIG:[^\]]+\]\]", "", ch.get("text", ""))
        for sent in re.split(r"(?<=[。！？；\n])", text):
            s = sent.strip()
            # 跳过 v2 的【产品｜章节路径】标题头行（避免把章节名当答案摘录）
            if s.startswith("【") and s.endswith("】") and "。" not in s:
                continue
            if len(s) < 8:
                continue
            score = _overlap(_ngrams(s, 2), q_grams)
            candidates.append((score, ci, s))
    candidates.sort(key=lambda t: (-t[0], t[1]))
    picked = [s for _, _, s in candidates[:max_sentences]]
    if not picked:
        picked = [chunks[0].get("text", "")[:300]]
    return "以下摘自手册原文（程序摘录，未经模型改写）：\n\n" + "\n".join(
        "%d. %s" % (i, s) for i, s in enumerate(picked, 1))
