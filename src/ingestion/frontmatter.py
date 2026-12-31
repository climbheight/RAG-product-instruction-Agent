"""前置页识别：封面 / 目录 / 版权保修卡，文本层页面的"噪声页"过滤。

【为什么需要】实测两类污染（docs/web-frontend.md §五、README §切分缺陷）：
  1. 石头 G10S Pro 提问 top1 命中第 1 页封面/前言——封面文字（产品名+slogan）
     与任何该产品问题都"弱相关"，纯向量检索里经常挤掉正文；
  2. 联想 ThinkPad 目录页带点线引导符（"计算机电池放电很快..........57"），
     逗号数为 0，_split_long_unit 切不动，整段 2495 字落库，超 BGE 512 窗口被截断。

扫描页已有 toc/footer 分类（scan_layout.py），但**文本层页面此前没有任何
前置页检测**——本模块补上这个缺口。

判定全部是确定性规则（可逐条复核，验收能讲清"凭什么"）：
  - 目录：点线引导符行占比，或"目录/Contents"标题 + 页码行；
  - 封面：前 2 页 + 文本量低 / 大字号占比高 + 无正文句式；
  - 版权/保修卡：块级关键词（只剔块，不剔整页，避免误伤保修政策正文）。

被剔除的内容不进 chunk/向量库，但页码与分类写进 PageReport 留审计痕迹。
"""
from __future__ import annotations

import re

# 点线引导符 + 页码：..........57 / . . . . . .65 / ………… 12
# 注意两点实测教训：① 联想目录的点线是"单点+空格"交替，不是连续点；
# ② parser 拼接 span 不带换行，页码不在行尾——所以不锚定 $，按出现次数计。
DOT_LEADER = re.compile(r"(?:[.·…]\s*){3,}\d{1,3}")
# 目录标题行
TOC_TITLE = re.compile(r"^\s*(目\s*录| contents | table of contents )\s*$", re.I)
# 纯页码行（目录右侧列单独成块时）
PAGE_NUM_LINE = re.compile(r"^\s*\d{1,3}\s*$")

# 版权/保修卡/有害物质声明等"卡片式" boilerplate 块（块级剔除）
COPYRIGHT_BLOCK = re.compile(
    r"版权所有|©|copyright|保修卡|三包凭证|有害物质|RoHS|免责声明|权利声明|侵权必究", re.I)

COVER_MAX_CHARS = 260      # 前2页文本量低于此 → 封面候选
COVER_BIG_FONT_RATIO = 0.5 # 大字号块占比高于此 → 封面候选


def classify_page(page_no: int, blocks: list[tuple[str, float]],
                  body_size: float) -> str:
    """文本层页面分类：cover / toc / body。

    blocks: [(块文本, 块主字号)]，已按阅读顺序。
    """
    texts = [t for t, _ in blocks if t.strip()]
    if not texts:
        return "body"
    full = "\n".join(texts)
    n_chars = sum(len(t) for t in texts)

    # ---- 目录 ----
    # 按"点线+页码"出现次数判定：正文页极少出现 5 次以上该模式
    leaders = sum(len(DOT_LEADER.findall(t)) for t in texts)
    if leaders >= 5:
        return "toc"
    lines = [ln.strip() for t in texts for ln in t.splitlines() if ln.strip()]
    if lines:
        has_title = any(TOC_TITLE.match(ln) for ln in lines[:4])
        if has_title and (leaders >= 2 or
                          sum(1 for ln in lines if PAGE_NUM_LINE.match(ln)) >= 3):
            return "toc"

    # ---- 封面（仅前 2 页）----
    if page_no <= 2:
        big = sum(1 for _, sz in blocks if sz >= body_size * 1.3)
        big_ratio = big / max(len(blocks), 1)
        # 封面特征：字少 或 大字占比高；且没有正文句式（无句末标点的长段落）
        prose = sum(1 for t in texts if len(t) > 60 and re.search(r"[。；]", t))
        if prose == 0 and (n_chars < COVER_MAX_CHARS or big_ratio >= COVER_BIG_FONT_RATIO):
            return "cover"
    return "body"


def is_copyright_block(text: str) -> bool:
    """块级版权/保修卡 boilerplate。限短块，避免误伤含关键词的长正文。"""
    t = (text or "").strip()
    return bool(t) and len(t) <= 400 and bool(COPYRIGHT_BLOCK.search(t))