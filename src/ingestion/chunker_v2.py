"""切分策略 v2：语义小节切分（Section-aware Semantic Chunking）+ 自顶向下两级索引。

与 v1（chunker.py，保留不动）的核心差异：
1. 自顶向下切分：先按一级标题（H1）硬边界切出章节段，再在每段内按父块预算（≤1200 字）
   划出父块，最后在父块内切子块。→ 子块与父块都绝不跨一级标题，且每个子块只属于一个父块。
2. 标题层级与语境头：维护 H1/H2/H3 标题栈，每个子块文本首行写入
   `【产品｜一级标题 > 二级标题】`（嵌入向量包含标题语境；父块不带重复子块头）。
   父块内合并多个短小节时，正文用 `▎小节标题` 显式分隔，不再无声跨节拼凑。
3. 步骤编号保护：绝不在英文句点 `.` 后断句（修复 v1 把 `5. 升级完成后` 切成 `5.` + `升级...`
   导致孤编号泛滥的问题）；步骤/列表项（`1.`、`①`、`•` 等）作为原子单元，overlap 按整单元回退。
4. 图与正文绑定：图挂在紧邻其后（或前文末尾）的正文原子单元上，**不生成空文本图单元**，
   单个原子单元挂图数上限 3 张（避免 v1 单块挂 13 张图，占位符淹没正文）。
5. 字数预算：子块正文目标 260~450 字、overlap 70 字；加标题头后总长通常 ≤500 字，适配 BGE 512 窗口。

所有阈值均可由建库脚本 / 注册表（configs/vectorstores.json）传入覆盖。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .search_text import strip_fig_marks

DEFAULT_MIN_SIZE = 240
DEFAULT_MAX_SIZE = 400
DEFAULT_OVERLAP = 60
DEFAULT_PARENT_MAX = 1100
EMBED_CHAR_LIMIT = 430  # 无占位符嵌入文本字符上限（中文 BGE 512 token 窗口留安全余量）

# 不在英文句点后断句！只在中文句末标点断句
_SENT_END_RE = re.compile(r"(?<=[。！？；])")
_CLAUSE_RE = re.compile(r"(?<=[，,])")

# 列表/步骤起始标志
_LIST_START_RE = re.compile(r"^\s*(?:\d{1,2}[.、．)](?!\d)|[①-⑳]|[（(]\d{1,2}[)）]|[•●▪◦]|[-*]\s)")
_ORPHAN_NUM_RE = re.compile(r"^\s*\d{1,2}[.、．)]\s*$")
_END_PUNCT_RE = re.compile(r"[。！？；!?]$")
_UNFINISHED_END_RE = re.compile(r"[，,、：:（(\[【—\-]$")

# 章节名词词典（对无字号的扫描件尤为关键）
SECTION_KW_RE = re.compile(
    r"^(使用须知|安全信息|安全须知|注意事项|产品概述|产品介绍|装箱清单|配件清单|部件介绍|"
    r"部件名称|设备简介|零件清单|功能说明|功能介绍|规格参数|技术参数|参数规格|常见问题|"
    r"故障排除|故障诊断|故障现象|清洁保养|清洁与保养|维护保养|日常维护|保养维护|保修信息|"
    r"售后服务|快速入门|使用说明|操作说明|安装步骤|安装指南|准备工作|开机与关机|开关机|"
    r"充电说明|连接方法|配网说明|智能互联|语音控制|指示灯说明|指示灯信息|特别提示|温馨提示|"
    r"拆卸与安装|产品结构|工作原理|基本操作|进阶操作|连接设备|网络设置|系统设置)"
    r"[\s（(：:].{0,18}$"
)
SECTION_KW_EXACT = {
    "使用须知", "安全信息", "安全须知", "注意事项", "产品概述", "产品介绍", "装箱清单",
    "配件清单", "部件介绍", "部件名称", "设备简介", "零件清单", "功能说明", "功能介绍",
    "规格参数", "技术参数", "参数规格", "常见问题", "故障排除", "故障诊断", "清洁保养",
    "清洁与保养", "维护保养", "日常维护", "保养维护", "保修信息", "售后服务", "快速入门",
    "使用说明", "操作说明", "安装步骤", "安装指南", "准备工作", "充电说明", "连接方法",
    "指示灯信息", "温馨提示", "特别提示",
}

# 以这些动作词开头的一律视为操作步骤，不当标题（文本层 "1. 在中控屏..." vs "1.设备简介"）
_ACTION_PREFIX = (
    "打开", "按下", "按一下", "按", "将", "把", "请", "点击", "点按", "选择", "连接",
    "长按", "短按", "旋转", "插入", "拔出", "拆下", "取下", "关闭", "开启", "移动",
    "拉出", "推入", "撕下", "贴上", "放置", "放在", "倒入", "加入", "装入", "取出",
    "确保", "检查", "确认", "在中控", "在屏幕", "用", "使用", "拿起", "抬起", "向下",
    "向上", "向左", "向右", "直接", "轻轻", "缓慢",
)

_CN_NUM_RE = re.compile(r"^[一二三四五六七八九十]{1,3}[、．.]\s*\S.{0,26}$")
_H1_NUM_RE = re.compile(r"^\d{1,2}[、．](?!\d)\s*\S.{0,26}$")          # 1、xxx（中文点）
_H1_DOT_RE = re.compile(r"^\d{1,2}\.(?!\d)\s*\S.{0,26}$")             # 1. xxx / 1.设备简介
_H2_DOT_RE = re.compile(r"^\d{1,2}\.\d{1,2}(?!\.\d)(?:\s+|\s*(?=[\u4e00-\u9fff（(【]))\S.{0,24}$")
_H3_DOT_RE = re.compile(r"^\d{1,2}\.\d{1,2}\.\d{1,2}(?!\.\d|\.\d)\s*\S.{0,24}$")
_IP_LIKE_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
_MEASURE_RE = re.compile(
    r"^\d+(?:\.\d+)?\s*(米|厘米|毫米|m|cm|mm|kg|g|mg|V|W|A|Ah|mAh|Hz|GHz|MHz|kHz|℃|°C|"
    r"小时|分钟|秒|次|个|页|%|％|人|档|级|阶|倍|MPa|Pa|bar)$", re.I)
# 图内参数标签特征：数字字母混排 token ≥2 个，或含 + 的数字字母串（如 12S+12A7S3TX、+12L+12R）
_ALNUM_TAG_RE = re.compile(r"[A-Za-z]*\d+[A-Za-z]+")
_MIXED_TAG_CHARS_RE = re.compile(r"^[\dA-Za-z+\-/%.:]+$")


@dataclass
class V2Unit:
    kind: str                 # "text" | "marker"（marker 表示合并块内的二级/三级小节分隔行）
    text: str                 # 纯文本（不含 FIG 占位符）
    page: int
    page_end: int
    level: int = 0            # marker 时的标题级别（1/2/3）
    figs_before: list[str] = field(default_factory=list)
    figs_after: list[str] = field(default_factory=list)
    h1: str = ""
    h2: str = ""
    h3: str = ""

    def plain_len(self) -> int:
        return len(self.text.strip())


@dataclass
class _ChunkBuild:
    text: str
    body: str
    section: str
    section_path: str
    h1_key: str
    page_start: int
    page_end: int
    figure_ids: list[str]
    unit_indices: list[int]


def estimate_body_size(elements) -> float:
    """按字数统计正文字号（只统计有真实字号 font_size>0 的文本元素）。"""
    from collections import Counter
    hist: Counter = Counter()
    for el in elements:
        if el.kind == "text" and el.font_size and el.font_size > 0:
            t = (el.text or "").strip()
            if len(t) >= 6:
                hist[round(el.font_size, 1)] += min(len(t), 80)
    if not hist:
        return 10.0
    return float(hist.most_common(1)[0][0])


def _looks_like_step(text: str) -> bool:
    t = text.strip()
    if _MEASURE_RE.match(t):
        return True
    if len(t) >= 22 and any(t.startswith(p) for p in _ACTION_PREFIX):
        return True
    # "1. 在中控屏进入设置，选择..." 含逗号的长句也是步骤
    if len(t) >= 16 and ("，" in t or "," in t) and any(t.split()[0].endswith(x) if t.split() else False for x in (".", "、")):
        return True
    return False


def heading_level(text: str, size: float, body_size: float, is_ocr: bool) -> int:
    """判定单行文本的标题级别（1/2/3），非标题返回 0。

    规则优先级：垃圾/半句/参数串排除 → 词典与编号 → 显著大字号（先于通用短句，防 H1 被降级 H2）→ 通用短标题。
    """
    t = (text or "").strip()
    if not t or len(t) < 2 or len(t) > 34 or "\n" in t:
        return 0
    if t in ("目录", "目 录"):
        return 0
    # 信号栏/电量图标残片（ll 100、Fll 100）
    if not re.search(r"[\u4e00-\u9fff]", t) and re.fullmatch(r"[lIFf|]{2,4}\s*\d{0,3}", t):
        return 0
    if _MEASURE_RE.match(t) or _IP_LIKE_RE.match(t):
        return 0
    if _MIXED_TAG_CHARS_RE.match(t) and not re.search(r"[\u4e00-\u9fff]", t):
        if re.search(r"[\d+]", t) or len(t) <= 4:
            return 0
    alnum_tags = _ALNUM_TAG_RE.findall(t)
    if len(alnum_tags) >= 2 or ("+" in t and len(alnum_tags) >= 1):
        return 0
    # 以连接/未完标点结尾必是半句或正文（顿号「、」、逗号、冒号、括号、破折号、>）
    if t[-1] in ("，", "、", "：", ",", ":", "；", ";", "（", "(", "【", "[", "《", "—", "-", ">"):
        return 0
    if t.endswith(("。", "；", ".")) and not re.match(r"^\d+\.", t):
        return 0
    if "。" in t or (len(t) > 20 and ("，" in t or "," in t)):
        return 0
    # 明显小于正文的字号是页眉角标/图注/脚注（如 size=8 的「安全隐私篇」，正文 12），不当标题
    if size > 0 and body_size > 0 and size < body_size * 0.88:
        return 0
    # 篇章栏目角标（XX篇）不当作统领多页的一级标题（由 build_units 直接滤除）
    if re.fullmatch(r"[\u4e00-\u9fff]{2,6}篇", t):
        return 0
    # 操作路径（含 > / → 路径符）属于正文步骤，不是章节标题（如「前往设置 > 隐私 > 权限管理」）
    is_path_like = (">" in t or "→" in t) and not re.match(r"^\d+(\.\d+)*\s", t)

    # 1) 章节名词词典
    stripped_colon = t.rstrip("：:").strip()
    if stripped_colon in SECTION_KW_EXACT:
        return 1
    if SECTION_KW_RE.match(t) and len(t) <= 24:
        return 1

    # 2) 中文序号标题：一、使用须知
    if _CN_NUM_RE.match(t) and not _looks_like_step(t.split("、", 1)[1] if "、" in t else t):
        return 1

    # 3) 数字多级编号
    if not _IP_LIKE_RE.match(t):
        if _H3_DOT_RE.match(t) and len(t) <= 28:
            return 3
        if _H2_DOT_RE.match(t):
            rest = re.split(r"\s+", t, maxsplit=1)
            tail = rest[1] if len(rest) > 1 else t[3:]
            if tail and not re.match(r"^(GHz|MHz|kHz|Hz|kg|km|cm|mm|mAh|Ah|ml|L)\b", tail, re.I):
                return 2
        if _H1_NUM_RE.match(t) and not _looks_like_step(t.split("、", 1)[-1]):
            return 0 if is_ocr else 1
        if _H1_DOT_RE.match(t):
            body_part = re.sub(r"^\d{1,2}\.(?!\d)\s*", "", t)
            if _looks_like_step(body_part) or _looks_like_step(t):
                return 0
            if is_ocr:
                return 1 if (len(t) <= 12 and "，" not in t and "。" not in t
                             and not body_part.startswith(_ACTION_PREFIX)) else 0
            has_space_after_dot = bool(re.match(r"^\d{1,2}\.\s", t))
            if not has_space_after_dot or size >= body_size * 1.08:
                return 1
            if size >= body_size * 0.98 and len(t) <= 18 and not body_part.startswith(_ACTION_PREFIX):
                return 1

    # 4) 显著大字号（放在通用 4~20 字短句之前！避免画册 19pt 大标题被当成普通 H2）
    #    OCR 的 size 是 build_units 按页内正文中位框高换算的等效字号（正文≈body_size）
    if body_size > 0 and size > 0 and not is_path_like:
        if size >= body_size * 1.28 and 2 <= len(t) <= 30:
            if not _LIST_START_RE.match(t) and not _looks_like_step(t) and not t.startswith(_ACTION_PREFIX):
                return 1
        if size >= body_size * 1.14 and 2 <= len(t) <= 26:
            if (not t.startswith(("•", "●", "-", "·", "*", "（", "("))
                    and not _looks_like_step(t) and not t.startswith(_ACTION_PREFIX)):
                return 2

    # 5) 通用短标题补充：4~20 字、无标点（不含顿号）、非路径、非步骤、非列表
    if 4 <= len(t) <= 20 and not is_path_like and not re.search(r"[，,、。！？；!?：:]", t):
        if (not _LIST_START_RE.match(t) and not t.startswith(("-", "—", "·"))
                and not re.match(r"^\d+\s+\D", t)
                and not t.startswith(_ACTION_PREFIX)):
            # OCR 页框高与正文相当的普通短标签不轻易判标题，减少按钮菜单文字误判
            if is_ocr and size > 0 and size < body_size * 1.05:
                return 0
            return 2
    return 0


def _split_into_sentences(text: str) -> list[str]:
    """按中文句末标点断句（绝不在英文句点断），过长句按逗号二级切分，拼接孤序号。"""
    raw_lines = [ln.strip() for ln in (text or "").split("\n") if ln.strip()]
    segs: list[str] = []
    for ln in raw_lines:
        parts = [p.strip() for p in _SENT_END_RE.split(ln) if p.strip()]
        for p in parts:
            if len(p) > 115:
                sub = [s.strip() for s in _CLAUSE_RE.split(p) if s.strip()]
                # 把过碎的子句合到 ≤95 字
                cur = ""
                for s in sub:
                    if cur and len(cur) + len(s) > 95:
                        segs.append(cur)
                        cur = s
                    else:
                        cur += s
                if cur:
                    segs.append(cur)
            else:
                segs.append(p)

    # 合并孤儿序号（如 "5."、"12、"）到后一条
    merged: list[str] = []
    pending_prefix = ""
    for s in segs:
        if _ORPHAN_NUM_RE.match(s):
            pending_prefix = (pending_prefix + " " + s).strip() if pending_prefix else s
            continue
        if pending_prefix:
            # 如果 s 本身以步骤号开头，则孤儿前缀直接丢弃（它是前一个标题残留的编号）
            if not _LIST_START_RE.match(s):
                s = pending_prefix + (" " if pending_prefix[-1].isascii() and s[0].isascii() else "") + s
            pending_prefix = ""
        merged.append(s)
    if pending_prefix and merged:
        merged[-1] = merged[-1] + " " + pending_prefix
    elif pending_prefix:
        merged.append(pending_prefix)
    return merged


def _hard_split_unit_text(text: str, limit: int = 260) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts = [p.strip() for p in _CLAUSE_RE.split(text) if p.strip()]
    out, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) > limit:
            out.append(cur)
            cur = p
        else:
            cur += p
        while len(cur) > limit:
            out.append(cur[:limit])
            cur = cur[limit:]
    if cur:
        out.append(cur)
    return out or [text[:limit]]


def build_units(elements) -> list[V2Unit]:
    """把解析后的有序元素流转成标题感知的原子单元流（图挂在正文单元上）。"""
    units: list[V2Unit] = []
    cur_h = {1: "", 2: "", 3: ""}
    pending_figs: list[tuple[str, int]] = []   # (figure_id, page) 待绑定到后续正文的图
    deferred_figs: list[tuple[str, int]] = []  # 积压溢出的图，末尾按页就近分配不丢弃

    # 先算 body_size，保证标题阈值基于真实正文字号
    from collections import Counter
    hist: Counter = Counter()
    for el in elements:
        if el.kind == "text" and el.font_size and el.font_size > 0:
            t = (el.text or "").strip()
            if len(t) >= 6:
                hist[round(el.font_size, 1)] += min(len(t), 80)
    body_size = float(hist.most_common(1)[0][0]) if hist else 10.0
    # OCR 页每页正文中位框高（font_size==0 的文本框 bbox 高），用于把 OCR 框高换算成相对字号
    import statistics as _stats
    page_ocr_hs: dict[int, list[float]] = {}
    for el in elements:
        if el.kind == "text" and (not el.font_size or el.font_size <= 0):
            bh = float(el.bbox[3] - el.bbox[1])
            if bh > 4:
                page_ocr_hs.setdefault(el.page, []).append(bh)
    ocr_h_med: dict[int, float] = {p: _stats.median(v) for p, v in page_ocr_hs.items() if v}

    # 当前未完成的句子缓冲：(text, page, page_end)
    sent_buf: list = []

    def _push_figs_to_last_text(fig_list: list[str]):
        for u in reversed(units):
            if u.kind == "text":
                for fid in fig_list:
                    if fid not in u.figs_after and fid not in u.figs_before and len(u.figs_after) < 3:
                        u.figs_after.append(fid)
                return

    def _emit_text_segment(seg: str, p_start: int, p_end: int):
        nonlocal pending_figs
        seg = seg.strip()
        if not seg or len(re.sub(r"[\s\W_]", "", seg)) < 2:
            return
        figs_here: list[str] = []
        if pending_figs:
            figs_here = [fid for fid, _ in pending_figs[-2:]]
            pending_figs = []
        u = V2Unit(
            kind="text", text=seg, page=p_start, page_end=p_end,
            figs_before=figs_here, h1=cur_h[1], h2=cur_h[2], h3=cur_h[3],
        )
        units.append(u)

    def _flush_sent_buf(force: bool = False):
        nonlocal sent_buf
        if not sent_buf:
            return
        if not force and len(sent_buf) == 1:
            # 单条未闭合缓冲先留着等下一行续接（除非它足够长像完整句）
            txt = sent_buf[0][0]
            if not _END_PUNCT_RE.search(txt) and len(txt) < 16 and not _UNFINISHED_END_RE.search(txt[-1]):
                # 名词短语类（部件名等）：独立成句即可，不无限等待
                pass
        combined = ""
        p0 = sent_buf[0][1]
        p1 = sent_buf[-1][2]
        for txt, _, _ in sent_buf:
            if combined and combined[-1].isascii() and combined[-1].isalnum() and txt[0].isascii() and txt[0].isalnum():
                combined += " "
            combined += txt
        sent_buf = []
        for piece in _hard_split_unit_text(combined, limit=260):
            _emit_text_segment(piece, p0, p1)

    for el in elements:
        if el.kind == "figure":
            if el.figure_id:
                pending_figs.append((el.figure_id, el.page))
                # 队列积压超过 4 张：把最旧的图转入 deferred_figs，稍后按页就近分配给正文单元（绝不静默丢弃）
                while len(pending_figs) > 4:
                    deferred_figs.append(pending_figs.pop(0))
            continue
        if el.kind != "text":
            continue

        raw_txt = el.text or ""
        is_ocr = not (el.font_size and el.font_size > 0)
        h_med = ocr_h_med.get(el.page, 24.0)
        box_h = max(1.0, float(el.bbox[3] - el.bbox[1]))
        eff_size = (body_size * box_h / max(h_med, 1.0)) if is_ocr else (el.font_size or body_size)
        lines = [ln.strip() for ln in raw_txt.split("\n") if ln.strip()]
        for ln in lines:
            # 垃圾箱词/页眉角标直接丢弃：不进标题也不混入正文
            if (re.fullmatch(r"[lIFf|]{2,4}\s*\d{0,3}", ln)
                    or re.fullmatch(r"[\u4e00-\u9fff]{2,6}篇", ln)
                    or re.fullmatch(r"(?:[.·…]\s*){10,}", ln)):
                continue
            lvl = heading_level(ln, eff_size, body_size, is_ocr)
            if lvl > 0:
                # 标题不清空 pending_figs：排在标题前的图交给本节紧随其后的正文单元绑定，
                # 避免「标题 -> 插图 -> 正文」版式中插图因位于标题前而被清空丢失。
                _flush_sent_buf(force=True)
                h_txt = ln.strip().rstrip("：:")
                cur_h[lvl] = h_txt
                for deeper in range(lvl + 1, 4):
                    cur_h[deeper] = ""
                # 一级标题硬边界用 level 字段；二级/三级在父块内作为分隔候选
                mk = V2Unit(
                    kind="marker", text=h_txt, page=el.page, page_end=el.page,
                    level=lvl, h1=cur_h[1], h2=cur_h[2], h3=cur_h[3],
                )
                units.append(mk)
                continue

            # 正文行：按句末切分，处理跨行半句续接
            segs = _split_into_sentences(ln)
            for si, seg in enumerate(segs):
                # 若已有未闭合缓冲（以逗号等结尾或很长无句号），把当前段拼入
                if sent_buf:
                    prev_txt = sent_buf[-1][0]
                    prev_unfinished = (
                        bool(_UNFINISHED_END_RE.search(prev_txt))
                        or (not _END_PUNCT_RE.search(prev_txt) and len(prev_txt) >= 16)
                    )
                    cur_is_new_step = bool(_LIST_START_RE.match(seg))
                    if prev_unfinished and not cur_is_new_step:
                        sent_buf.append((seg, el.page, el.page))
                        # 当前段以句末标点收尾则落盘
                        if _END_PUNCT_RE.search(seg) or len("".join(x[0] for x in sent_buf)) >= 90:
                            _flush_sent_buf(force=True)
                        continue
                    else:
                        _flush_sent_buf(force=True)
                # 新句：若以句末标点结尾且不太短则直接成 unit，否则入缓冲看下一行是否续接
                if _END_PUNCT_RE.search(seg):
                    _emit_text_segment(seg, el.page, el.page)
                else:
                    sent_buf.append((seg, el.page, el.page))
                    # 短名词项（如装箱清单项）且下一行以新列表号开头时在下轮 flush；控制缓冲长度防过度合并
                    if len(seg) >= 60:
                        _flush_sent_buf(force=True)

    _flush_sent_buf(force=True)
    # 文档末尾剩余待绑定图：挂到最后一个正文单元（最多 2 张）
    if pending_figs and units:
        tail_figs = [fid for fid, _ in pending_figs]
        last_txt = next((u for u in reversed(units) if u.kind == "text"), None)
        if last_txt is not None:
            for f in tail_figs[-2:]:
                if f not in last_txt.figs_before and f not in last_txt.figs_after:
                    last_txt.figs_after.append(f)
        else:
            units.append(V2Unit(kind="text", text="手册插图", page=pending_figs[0][1],
                                page_end=pending_figs[-1][1], figs_before=tail_figs[:4]))
    elif pending_figs and not units:
        units.append(V2Unit(kind="text", text="手册插图", page=pending_figs[0][1],
                            page_end=pending_figs[-1][1], figs_before=[f for f, _ in pending_figs]))

    # 溢出图二次就近分配：确保每张抽出的图都能挂到「同页或相邻页最近」的正文单元（每单元 figs_after ≤3）
    if deferred_figs and units:
        text_units = [u for u in units if u.kind == "text"]
        for fid, fpage in deferred_figs:
            if not text_units:
                break
            best = min(text_units, key=lambda u: (abs(u.page - fpage), 0 if u.page >= fpage else 1))
            if fid not in best.figs_before and fid not in best.figs_after and len(best.figs_after) < 3:
                best.figs_after.append(fid)

    # 清理 figs_before 与 figs_after 的重复
    for u in units:
        u.figs_after = [f for f in u.figs_after if f not in u.figs_before]
    return units


def _render_units(units: list[V2Unit], indices: list[int], for_parent: bool = False) -> str:
    """按原子单元索引渲染文本（子块含 overlap，父块用并集索引故无 overlap 重复）。"""
    seen_figs: set[str] = set()
    lines: list[str] = []
    max_marks = 8 if for_parent else 4
    marks_emitted = 0
    for i in indices:
        u = units[i]
        if u.kind == "marker":
            if for_parent:
                # 父块里：一级标题作为章标题（正文不重复 H1 名，靠章节语境），二/三级小节用 ▎ 分隔
                if u.level in (2, 3):
                    lines.append("▎" + u.text)
                continue
            # 子块内：非开头的 marker 用 ▎ 明确分隔小节，开头的直接并入语境（避免与 header 重复）
            if lines:
                lines.append("▎" + u.text)
            continue

        # 正文单元：只输出有限数量占位符（每图仅一次，子块≤4 个、父块≤8 个），正文保持清爽
        emit_b = []
        for fid in u.figs_before:
            if fid not in seen_figs and marks_emitted < max_marks:
                seen_figs.add(fid)
                marks_emitted += 1
                emit_b.append(fid)
        emit_a = []
        for fid in u.figs_after:
            if fid not in seen_figs and marks_emitted < max_marks:
                seen_figs.add(fid)
                marks_emitted += 1
                emit_a.append(fid)
        before_str = "".join("[[FIG:%s]]\n" % f for f in emit_b)
        after_str = "".join("\n[[FIG:%s]]" % f for f in emit_a)
        line = before_str + u.text + after_str
        lines.append(line)
        prev_was_text = True

    text = "\n".join(l for l in lines if l and l.strip())
    # 清理过密空行
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_FIG_ID_IN_TEXT_RE = re.compile(r"\[\[FIG:([^\]]+)\]\]")


def _chunk_figure_ids(units: list[V2Unit], indices: list[int]) -> list[str]:
    fids: list[str] = []
    for i in indices:
        u = units[i]
        for fid in list(u.figs_before) + list(u.figs_after):
            if fid not in fids:
                fids.append(fid)
    return fids


def _fig_ids_from_text(text: str) -> list[str]:
    """从文本中实际出现的 [[FIG:...]] 占位符提取 figure_ids（顺序去重）。"""
    out: list[str] = []
    for m in _FIG_ID_IN_TEXT_RE.finditer(text):
        fid = m.group(1)
        if fid not in out:
            out.append(fid)
    return out


def _body_len(units: list[V2Unit], indices: list[int]) -> int:
    total = 0
    for i in indices:
        u = units[i]
        if u.kind == "text":
            total += len(u.text)
        else:
            total += min(len(u.text), 12)
    return total


def _format_header(product: str, h1s_u: list[str], h2s_u: list[str]) -> tuple[str, str]:
    """返回 (section_path, 带产品名的头部行)。"""
    h1_label = h1s_u[0] if h1s_u else ""
    if not h1_label:
        path_label = (" > ".join(h2s_u[:2]) + (" 等" if len(h2s_u) > 2 else "")) if h2s_u else "正文"
    elif len(h2s_u) <= 1:
        path_label = h1_label + (" > " + h2s_u[0] if h2s_u and h2s_u[0] != h1_label else "")
    else:
        path_label = f"{h1_label}（{h2s_u[0]} 等 {len(h2s_u)} 节）"
    if len(path_label) > 28:
        path_label = path_label[:27] + "…"
    prod_short = product if len(product) <= 20 else product[:19] + "…"
    return path_label, f"【{prod_short}｜{path_label}】"


def _build_path_label_header(units: list[V2Unit], ind_list: list[int], product: str) -> tuple[str, str]:
    h1s_u = list(dict.fromkeys(units[i].h1 for i in ind_list if units[i].h1))
    h2s_u = list(dict.fromkeys(units[i].h2 for i in ind_list if units[i].h2))
    if not h1s_u and not h2s_u:
        mk = next((units[i].text for i in ind_list if units[i].kind == "marker"), "")
        if mk:
            h2s_u = [mk]
    return _format_header(product, h1s_u, h2s_u)


def _make_build_from_indices(units: list[V2Unit], cur: list[int], product: str):
    """从给定单元索引构造一个子块（_pack_subchunks 与超长再拆分共用同一实现，保证 header/body 规则完全一致）。"""
    if not cur:
        return None
    real_text_units = [i for i in cur if units[i].kind == "text"]
    if not real_text_units:
        return None
    path_label, header = _build_path_label_header(units, cur, product)
    body = _render_units(units, cur, for_parent=False)
    if not strip_fig_marks(body).strip():
        return None
    full_text = header + "\n" + body
    pages = [units[i].page for i in cur] + [units[i].page_end for i in cur]
    h2s_u = list(dict.fromkeys(units[i].h2 for i in cur if units[i].h2))
    h1s_u = list(dict.fromkeys(units[i].h1 for i in cur if units[i].h1))
    sec_name = h2s_u[0] if h2s_u else (h1s_u[0] if h1s_u else "正文")
    return _ChunkBuild(
        text=full_text, body=body, section=sec_name[:40], section_path=path_label,
        h1_key=h1s_u[0] if h1s_u else "",
        page_start=min(pages), page_end=max(pages),
        figure_ids=_fig_ids_from_text(full_text), unit_indices=list(cur),
    )


def cap_subchunk_embed_chars(units: list[V2Unit], builds: list[_ChunkBuild],
                             product: str = "", max_chars: int = EMBED_CHAR_LIMIT) -> list[_ChunkBuild]:
    """把无占位符全文（header+正文+子标题）超过 max_chars 的子块，在原子正文单元边界二分。

    同一原块拆出的多个新子块共享同一个父块 parent_id（符合父子检索：小窗口召回、父块扩展上下文）。
    """
    out: list[_ChunkBuild] = []

    def _rec(b: _ChunkBuild):
        if len(strip_fig_marks(b.text).strip()) <= max_chars or len(b.unit_indices) <= 1:
            out.append(b)
            return
        t_idx = [i for i in b.unit_indices if units[i].kind == "text"]
        if len(t_idx) <= 1:
            out.append(b)
            return
        split_pos = t_idx[max(0, len(t_idx) // 2 - 1)]
        pos_in_list = b.unit_indices.index(split_pos)
        left_inds = b.unit_indices[:pos_in_list + 1]
        right_inds = b.unit_indices[pos_in_list + 1:]
        b_left = _make_build_from_indices(units, left_inds, product)
        b_right = _make_build_from_indices(units, right_inds, product)
        if b_left is None or b_right is None:
            out.append(b)
            return
        if len(left_inds) < len(b.unit_indices) and len(right_inds) < len(b.unit_indices):
            _rec(b_left)
            _rec(b_right)
        else:
            out.append(b)

    for b in builds:
        _rec(b)
    return out


def _pack_subchunks(
    units: list[V2Unit], indices: list[int],
    min_size: int, max_size: int, overlap: int,
    h2_flush_threshold: int, product: str = "",
) -> list[_ChunkBuild]:
    """在给定的单个父块组 indices 内切分子块（绝不越出 indices，故不跨父块/一级标题）。"""
    builds: list[_ChunkBuild] = []
    cur: list[int] = []

    def _build_path(ind_list: list[int]) -> tuple[str, str, str]:
        h1s: list[str] = []
        h2s: list[str] = []
        for i in ind_list:
            u = units[i]
            if u.h1 and u.h1 not in h1s:
                h1s.append(u.h1)
            if u.h2 and u.h2 not in h2s:
                h2s.append(u.h2)
        # 若全是 marker 前的引导段（h1/h2 可能来自组内第一个 marker），用组的标题兜底
        return (" > ".join(h1s), h2s[0] if h2s else (h1s[0] if h1s else ""), " > ".join(x for x in (h1s[0] if h1s else "", h2s[0] if h2s else "") if x))

    def _flush_with_overlap():
        nonlocal cur
        if not cur:
            return
        # 剔除纯 marker 结尾的空块
        real_text_units = [i for i in cur if units[i].kind == "text"]
        if not real_text_units:
            cur = []
            return

        # 标题路径：优先取块内首个正文单元所属小节（overlap 单元属于前一小节末尾，但也算语境）
        _, sec_name, _ = _build_path(cur)
        if not sec_name:
            h1s = [units[i].h1 for i in cur if units[i].h1]
            sec_name = h1s[0] if h1s else "正文"
        h1_key = next((units[i].h1 for i in cur if units[i].h1), "")
        h1s_unique = list(dict.fromkeys(units[i].h1 for i in cur if units[i].h1))
        h2s_unique = list(dict.fromkeys(units[i].h2 for i in cur if units[i].h2))

        nb = _make_build_from_indices(units, cur, product)
        if nb is not None:
            builds.append(nb)

        # 同组内 overlap：只保留有完整语义的句尾单元（跳过 <20 字碎片），总字数 <30 时不带 overlap
        if overlap > 0:
            back: list[int] = []
            acc = 0
            for i in reversed(cur):
                u = units[i]
                if u.kind != "text":
                    break
                if not back and len(u.text.strip()) < 20:
                    continue
                if back and acc + len(u.text) > overlap:
                    break
                back.insert(0, i)
                acc += len(u.text)
                if acc >= int(overlap * 0.65):
                    break
            cur = list(back) if acc >= 30 else []
        else:
            cur = []

    for pos, idx in enumerate(indices):
        u = units[idx]
        if u.kind == "marker":
            if u.level == 1:
                # 一级标题：父块边界已经在外面处理，组内遇到新 H1 说明是组首，直接记录语境不进正文
                if cur:
                    _flush_with_overlap()
                    cur = []
                continue
            # 二级/三级标题：当前 buf 正文已够长则另起新子块，否则插入 ▎ 分隔合并
            if cur and _body_len(units, cur) >= h2_flush_threshold and u.level == 2:
                _flush_with_overlap()
                cur = []
            elif cur and _body_len(units, cur) >= h2_flush_threshold + 50 and u.level >= 3:
                _flush_with_overlap()
                cur = []
            # marker 放入当前 buf 末尾，自然跟后续正文走（块首 marker 在渲染时不重复 ▎）
            cur.append(idx)
            continue

        # 正文单元：装箱预判——加入后会超 max_size 且当前组已具规模则先切再入新组，保证单块正文 ≤ max_size
        new_len = len(u.text)
        cur_real = sum(len(units[i].text) for i in cur if units[i].kind == "text")
        if cur and cur_real >= int(min_size * 0.7) and (cur_real + new_len) > max_size:
            _flush_with_overlap()
        cur.append(idx)

    if cur:
        _flush_with_overlap()

    # 合并过短块：只按真实正文 unit 字数（不含标题/▎ 符号）判定，按文档索引有序并集去重渲染
    merged: list[_ChunkBuild] = []
    short_limit = max(int(min_size * 0.62), 150)
    for b in builds:
        real_chars = sum(len(units[i].text) for i in b.unit_indices if units[i].kind == "text")
        prev_chars = (sum(len(units[i].text) for i in merged[-1].unit_indices if units[i].kind == "text")
                      if merged else 0)
        if (merged and real_chars < short_limit
                and prev_chars + real_chars <= max(max_size * 1.2, 460)):
            prev = merged[-1]
            new_inds = sorted(set(prev.unit_indices) | set(b.unit_indices))
            new_body = _render_units(units, new_inds, for_parent=False)
            h2s_u = list(dict.fromkeys(units[i].h2 for i in new_inds if units[i].h2))
            h1s_u = list(dict.fromkeys(units[i].h1 for i in new_inds if units[i].h1))
            path_label, header = _format_header(product, h1s_u, h2s_u)
            prev.text = header + "\n" + new_body
            prev.body = new_body
            prev.section_path = path_label
            if prev.section == "正文" and h2s_u:
                prev.section = h2s_u[0]
            prev.unit_indices = new_inds
            prev.page_start = min(prev.page_start, b.page_start)
            prev.page_end = max(prev.page_end, b.page_end)
            prev.figure_ids = _fig_ids_from_text(prev.text)
            prev.char_count = len(strip_fig_marks(prev.text).strip())
        else:
            merged.append(b)
    return merged


def chunk_document_v2(
    elements,
    *,
    doc_id: str,
    doc_title: str,
    product: str,
    min_size: int = DEFAULT_MIN_SIZE,
    max_size: int = DEFAULT_MAX_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    parent_max: int = DEFAULT_PARENT_MAX,
    h2_flush_threshold: int = 140,
) -> tuple[list[dict], list[dict]]:
    """文档级自顶向下切分：一级章段 → 父块（≤parent_max）→ 子块（min~max）。

    返回 (chunks, parents)：
    - chunks[i] 包含 Chunk 全部标准字段 + section_path + strategy 标记；
    - parents[i] 包含 Parent 全部字段，且每个 parent_id 全局唯一（doc_id_pXXXX）。
    """
    units = build_units(elements)
    if not units:
        return [], []

    # 第一步：按一级标题（marker.level == 1）切章段；同章内若正文超 parent_max 再按 H2/长度二次切父块组
    parent_groups: list[list[int]] = []
    group: list[int] = []

    def _close_group():
        nonlocal group
        # 去掉纯 marker 空组
        if any(units[i].kind == "text" for i in group):
            parent_groups.append(group)
        group = []

    for idx, u in enumerate(units):
        if u.kind == "marker" and u.level == 1:
            _close_group()
            group.append(idx)
            continue
        group.append(idx)
        # 同一一级标题内，累计正文达到 parent_max 附近且当前是 H2 边界或正文足够长时切父块
        g_text_len = sum(len(units[i].text) for i in group if units[i].kind == "text")
        if g_text_len >= parent_max:
            if u.kind == "marker" and u.level in (2, 3):
                # marker 应属于下一个父块，把刚加入的 marker 挪出
                group.pop()
                _close_group()
                group.append(idx)
            elif u.kind == "text":
                _close_group()
    _close_group()

    all_chunks: list[dict] = []
    all_parents: list[dict] = []
    p_global = 0

    for g in parent_groups:
        # 父块正文（无 overlap 重复，子块索引后续回填）
        p_global += 1
        parent_id = f"{doc_id}_p{p_global:04d}"

        # 父块语境标题：取组内第一个非空 h1 / h2
        h1_title = next((units[i].h1 for i in g if units[i].h1), "")
        h2_title = next((units[i].h2 for i in g if units[i].h2), "")
        if not h1_title:
            h1_title = next((units[i].text for i in g if units[i].kind == "marker" and units[i].level == 1), "")

        sub_builds = _pack_subchunks(
            units, g, min_size=min_size, max_size=max_size,
            overlap=overlap, h2_flush_threshold=h2_flush_threshold, product=product,
        )
        sub_builds = cap_subchunk_embed_chars(units, sub_builds, product=product, max_chars=EMBED_CHAR_LIMIT)
        # 父块只包含本父块对应子块用到的原子单元并集（理论等于 g，保持精确）
        used_inds: list[int] = []
        for b in sub_builds:
            for i in b.unit_indices:
                if i not in used_inds:
                    used_inds.append(i)
        used_inds.sort()

        p_text = _render_units(units, used_inds, for_parent=True)
        p_figs = _fig_ids_from_text(p_text)
        pages = [units[i].page for i in used_inds] + [units[i].page_end for i in used_inds]
        p_sec = h2_title or h1_title or (sub_builds[0].section if sub_builds else "正文")
        p_path = (h1_title + (" > " + h2_title if h2_title and h2_title != h1_title else "")) if h1_title else p_sec

        p_chunk_ids = [f"{doc_id}_c{len(all_chunks) + j + 1:04d}" for j in range(len(sub_builds))]
        parent_rec = {
            "parent_id": parent_id,
            "doc_id": doc_id,
            "doc_title": doc_title,
            "product": product,
            "section": p_sec[:40],
            "section_path": p_path or p_sec,
            "page_start": min(pages) if pages else 1,
            "page_end": max(pages) if pages else 1,
            "text": p_text,
            "figure_ids": p_figs,
            "char_count": len(strip_fig_marks(p_text)),
            "chunk_ids": p_chunk_ids,
        }
        all_parents.append(parent_rec)

        for j, b in enumerate(sub_builds):
            cid = p_chunk_ids[j]
            all_chunks.append({
                "chunk_id": cid,
                "doc_id": doc_id,
                "doc_title": doc_title,
                "product": product,
                "section": b.section,
                "section_path": b.section_path,
                "page_start": b.page_start,
                "page_end": b.page_end,
                "text": b.text,
                "figure_ids": _fig_ids_from_text(b.text),
                "char_count": len(strip_fig_marks(b.text).strip()),
                "est_tokens": int(len(strip_fig_marks(b.text)) * 0.7),
                "parent_id": parent_id,
                "parent_ids": [parent_id],
            })

    return all_chunks, all_parents
