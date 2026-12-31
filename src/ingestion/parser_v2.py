"""解析层 v2：面向 16 份手册版面的清洗增强（不改 v1 parser.py）。

与 v1 保持一致的部分：
- 图提取（位图 / 矢量图合并 / 页扫描区块 / 图 ID 规则 / 渲染 DPI）完全沿用 PdfParser，
  保证同一文档的 figure_id 与 v1 一致，从而可直接继承已审定的 VLM 图注；
- 传给 _collect_figures 的 text_rects 与 v1 完全一致（不在图提取前删图内文字），
  保证矢量图识别结果不变。

v2 增强点（全部确定性规则，可复核、可写进验收材料）：
1. 目录漏滤补齐：Ender3 目录格式为「标题 / 01-01 / 纯点线块」，页码带连字符且在点线之前，
   v1 的「点线+页码」正则为 0 命中；v2 补「纯点线块计数 ≥4」规则识别整页目录。
2. 跨页重复页眉/手册名剔除：如「DJI Mic 2 用户手册」反复出现在每页正文流。
3. 图内标签文字剔除：中心点落在 figure bbox 内部且块长 <45 字的文本块，
   是图上部件标注（如「尘盒升降震动擦地模组」），不进正文句流（图注/OCR 仍保留）。
4. 扫描页截图 UI 小字剥离：OPPO 画册中手机屏幕截图内的 UI 文字（框高 ~11-20px）
   混在讲解正文（框高 ~26-29px）里；v2 以「本页长句主框高 h_main」为基准，
   中位框高 <0.78×h_main 的纯小字文本区并入相邻插图 ocr_text，不进入正文元素流，
   也不单独切成碎图。
5. OCR 视觉行排序与套话/页脚清洗：按 (视觉行 y, x) 重排 OCR 框，避免左右栏交错乱序。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np
import pymupdf

from .frontmatter import classify_page, is_copyright_block
from .layout import Rect, order_elements
from .parser import MIN_TEXT_CHARS, PdfParser
from .schema import Element, Figure, PageReport, Region, TextBox  # noqa: F401
from .scan_layout import (
    DEFAULT_CFG, associate_text, binarize, classify_region, detect_border_boxes,
    drop_tiny, merge_regions, projection_split, region_stats, render_page,
)
from .search_text import clean, is_boilerplate

# 独立成块的长点线（≥12 个连续点/间隔号；正文省略号最多 2~6 个字符，不会误中）
PURE_LEADER_RE = re.compile(r"^(?:[.·…]\s*){12,}$")

# 重复出现的页眉手册名（如 "DJI Mic 2 用户手册"）
HEADER_DOCNAME_RE = re.compile(r"(用户手册|使用手册|使用说明书|说明书)$")

# 扫描件常见章节标题关键词（用于识别无字号信息的 OCR 文本块）
SECTION_KW_RE = re.compile(
    r"^(使用须知|安全信息|安全须知|注意事项|产品概述|产品介绍|装箱清单|配件清单|部件介绍|"
    r"部件名称|设备简介|零件清单|功能说明|功能介绍|规格参数|技术参数|参数规格|常见问题|"
    r"故障排除|故障诊断|故障现象|清洁保养|清洁与保养|维护保养|日常维护|保养维护|保修信息|"
    r"售后服务|快速入门|使用说明|操作说明|安装步骤|安装指南|准备工作|开机与关机|开关机|"
    r"充电说明|连接方法|配网说明|智能互联|语音控制|指示灯说明|指示灯信息|特别提示|温馨提示)"
)

# OCR 页眉（跨页重复出现的画册名）
RUNNING_HEADER_RE = re.compile(r"^(给长辈的玩机指南|玩机指南)\S*$")
TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}$")


def _is_pure_page_num(txt: str) -> bool:
    t = txt.strip()
    return len(t) <= 8 and bool(re.fullmatch(r"[\d\s\-–—/•·.]+", t))


def _join_ocr_lines(in_boxes: list[TextBox], h_main: float) -> list[str]:
    """把 region 内的 OCR 文本框拆成独立视觉行（防双栏/图标网格横向串拼）。

    规则：
    - 先按 y 聚类视觉行（纵向差 < min(框高)*0.45）；
    - 同一视觉行内按 x 排序，相邻两框水平间隙 > 2.0*h_main 时断成两行
      （左右分栏、表格不同列之间间隙很大，绝不能用无空格字符串硬拼在一起）；
    - 图标/按钮栏行（≥2 个独立框且每框 ≤7 个汉字/字符）不输出为正文行；
    - 丢弃纯数字/符号短噪点（如电量 ll 100、信号 100、时间 19:30）和页眉套话。
    """
    valid = [b for b in in_boxes if b.score >= 0.45 and b.text.strip()]
    valid.sort(key=lambda b: (round(b.y0 / max(8.0, h_main * 0.5)), b.x0))
    groups: list[list[TextBox]] = []
    for b in valid:
        placed = False
        for g in reversed(groups[-4:]):
            ref = g[0]
            if abs(b.y0 - ref.y0) <= max(6.0, min(b.height, ref.height) * 0.45):
                g.append(b)
                placed = True
                break
            if b.y0 - ref.y0 > h_main * 1.2:
                break
        if not placed:
            groups.append([b])

    out_lines: list[str] = []
    for g in groups:
        g.sort(key=lambda b: b.x0)
        clusters: list[list[TextBox]] = [[g[0]]]
        for b in g[1:]:
            prev = clusters[-1][-1]
            gap = b.x0 - prev.x1
            # 水平间隙超过 2 倍主框高 → 属于另一栏/另一按钮，拆成独立行
            if gap > max(28.0, h_main * 2.0):
                clusters.append([b])
            else:
                clusters[-1].append(b)

        for cl in clusters:
            texts = [b.text.strip() for b in cl if b.text.strip()]
            if not texts:
                continue
            # 图标/按钮网格行：≥2 个短框（每框 ≤7 字符），判为界面标签栏，不进正文
            if len(texts) >= 2 and all(len(re.sub(r"\s+", "", t)) <= 7 for t in texts):
                continue
            buf = ""
            for t in texts:
                t2 = RUNNING_HEADER_RE.sub("", t).strip()
                if not t2 or TIME_ONLY_RE.match(t2):
                    continue
                if not re.search(r"[\u4e00-\u9fff]", t2) and len(t2) <= 8 and not re.search(r"[a-zA-Z]{2,}", t2):
                    continue
                if buf and buf[-1].isascii() and buf[-1].isalnum() and t2[0].isascii() and t2[0].isalnum():
                    buf += " "
                buf += t2
            buf = clean(buf).strip()
            if not buf or is_boilerplate(buf):
                continue
            if re.fullmatch(r"[\d\s:./%\-]{1,10}", buf):
                continue
            # 手机状态栏信号/电量残片（如 "ll 100"、"Fll 100"、"Fll"），无汉字且纯 l/I/F 字母+数字
            compact_sig = re.sub(r"\s+", "", buf)
            if not re.search(r"[\u4e00-\u9fff]", compact_sig) and re.fullmatch(r"[lIFf|]{2,4}\d{0,3}", compact_sig):
                continue
            # 单行孤立超短界面标签（≤4 字、无标点无序号非章节词），如「智能圈选」「辅助功能」
            core = re.sub(r"\s+", "", buf)
            if (len(core) <= 4 and not re.search(r"[。！？，、「」【】]", buf)
                    and not re.match(r"^[①-⑳\d]", buf)
                    and not any(core in kw or kw in core for kw in ("设置", "充电", "开机", "关机", "复位"))):
                # 若该行宽框是正常短句（带步骤含义），保留；纯名词短标签过滤
                if not buf.startswith(("请", "按", "将", "用")):
                    continue
            out_lines.append(buf)
    return out_lines


def split_scan_page_v2(page, ocr, doc_id: str, doc_title: str, pno: int,
                       save_figure, cfg: dict | None = None,
                       ) -> tuple[list[Element], list[Figure], dict]:
    """扫描页版面切分 v2：与 v1 同框架，增加截图小字剥离与视觉行排序。"""
    import cv2

    cfg = {**DEFAULT_CFG, **(cfg or {})}
    dpi = cfg["render_dpi"]
    rgb = render_page(page, dpi)
    H, W = rgb.shape[:2]
    scale = 72.0 / dpi
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bw = binarize(rgb)

    info = {"regions": 0, "figures": 0, "texts": 0, "toc": 0, "footer": 0,
            "fallback": False, "borders": 0, "ui_small_merged": 0, "h_main": 0.0}

    boxes: list[TextBox] = ocr.ocr_boxes(rgb) if ocr is not None else []
    # 本页讲解主框高：优先取长句（≥8 字）框高的中位数，避免截图里大量小标签拉低基准
    h_main = _estimate_scan_h_main(boxes)
    info["h_main"] = round(h_main, 1)

    borders = detect_border_boxes(bw, cfg)
    info["borders"] = len(borders)

    bw_masked = bw.copy()
    for b in borders:
        cv2.rectangle(bw_masked, (int(b.x0), int(b.y0)), (int(b.x1), int(b.y1)), 0, -1)

    free = projection_split(bw_masked, cfg)
    regions = merge_regions(free + borders, cfg)
    regions = drop_tiny(regions, cfg, W * H)

    if len(regions) > cfg["max_regions"]:
        # 安全阀：切分太碎退回整页 OCR（仍清洗套话与小字）
        from .scan_layout import _fallback_whole_page
        return _fallback_whole_page(page, ocr, doc_id, doc_title, pno, save_figure, cfg, info)

    def _inside(r: Region) -> list[TextBox]:
        out = []
        for b in boxes:
            cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
            if r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1:
                out.append(b)
        return out

    for i, r in enumerate(regions, 1):
        st = region_stats(r, gray, boxes)
        r.kind = classify_region(r, st, H, cfg)
        r.region_no = i
        r.ocr_text = "\n".join(_join_ocr_lines(_inside(r), h_main))
        # 截图 UI 小字区重分类：标记为 small_ui，稍后并入相邻插图，不进正文也不单独成碎图
        if r.kind == "text":
            ib = [b for b in _inside(r) if b.score >= 0.45 and len(b.text.strip()) >= 1]
            if ib and r.ocr_text:
                h_med = float(np.median([b.height for b in ib]))
                is_heading_like = any(SECTION_KW_RE.match(ln.strip()) for ln in r.ocr_text.splitlines())
                # 例外：含完整句意的自然语言句（≥10汉字且含句读标点，或动作句式）不当 UI 小字，防止安全警示被吞
                is_prose_like = (
                    (len(re.sub(r"\s+", "", r.ocr_text)) >= 10
                     and re.search(r"[。，！？!?]", r.ocr_text) and h_med >= 0.65 * h_main)
                    or (_looks_like_prose_step(r.ocr_text) and h_med >= 0.60 * h_main)
                )
                if h_med < 0.78 * h_main and not is_heading_like and not is_prose_like:
                    r.kind = "small_ui"

    # 把 small_ui 区归并到垂直/水平最近的 figure（并掉它的文字，不生成新图）
    fig_regions = [r for r in regions if r.kind == "figure"]
    for r in regions:
        if r.kind != "small_ui":
            continue
        best_f, best_score = None, None
        for f in fig_regions:
            vgap = max(0.0, max(r.y0 - f.y1, f.y0 - r.y1))
            hgap = max(0.0, max(r.x0 - f.x1, f.x0 - r.x1))
            # 优先选包得住它或紧邻它的截图
            score = vgap + 1.5 * hgap
            if vgap > H * 0.20:
                continue
            if best_score is None or score < best_score:
                best_f, best_score = f, score
        if best_f is not None and r.ocr_text:
            best_f.ocr_text = (best_f.ocr_text + " " + r.ocr_text.replace("\n", " ")).strip()
            # 防蒸发双保险：若该区域 OCR 文本含句读标点且 ≥8 汉字（可能是图注/短正文而非纯界面碎片），
            # 除写入 figure 辅助描述外，仍保留为正文 text 元素进入 chunk（不进正文才会随图片去重彻底蒸发）。
            if _count_han(r.ocr_text) >= 8 and re.search(r"[。！？，,]", r.ocr_text):
                r.kind = "text"
                info.setdefault("small_prose_kept_in_text", 0)
                info["small_prose_kept_in_text"] = info["small_prose_kept_in_text"] + 1
            else:
                r.kind = "skip_ui"
            info["ui_small_merged"] += 1
        else:
            # 附近没有插图：说明是独立的小字正文/表格注释，保留为正文但保守不丢
            r.kind = "text"
            info.setdefault("small_text_kept", 0)
            info["small_text_kept"] = info.get("small_text_kept", 0) + 1

    texts = [r for r in regions if r.kind == "text"]
    figs = [r for r in regions if r.kind == "figure"]
    for r in regions:
        if r.kind not in ("small_ui", "skip_ui") and r.ocr_text:
            # 清掉可能残留的页眉行
            lines = [ln for ln in r.ocr_text.splitlines()
                     if not RUNNING_HEADER_RE.match(ln.strip()) and not TIME_ONLY_RE.match(ln.strip())]
            r.ocr_text = "\n".join(lines).strip()

    for f in figs:
        f.nearby_text = associate_text(f, texts, cfg)

    info["regions"] = len(regions)
    info["texts"] = len(texts)
    info["toc"] = sum(1 for r in regions if r.kind == "toc")
    info["footer"] = sum(1 for r in regions if r.kind == "footer")

    elements: list[Element] = []
    figures: list[Figure] = []
    for r in regions:
        if r.kind in ("footer", "skip_ui", "small_ui"):
            continue
        bbox_pdf = (round(r.x0 * scale, 1), round(r.y0 * scale, 1),
                    round(r.x1 * scale, 1), round(r.y1 * scale, 1))
        if r.kind in ("text", "toc"):
            if r.ocr_text:
                lines = [ln.strip() for ln in r.ocr_text.splitlines() if ln.strip()]
                n_ln = max(len(lines), 1)
                band_h = max(r.height, 10.0)
                for li, ln_txt in enumerate(lines):
                    # 该行在 PDF 坐标系中的近似 bbox（按行序均分区域高度，供后续溯源/几何参考）
                    y0_pdf = round(r.y0 * scale + (band_h * li / n_ln) * scale, 1)
                    y1_pdf = round(r.y0 * scale + (band_h * (li + 1) / n_ln) * scale, 1)
                    el_bbox = (bbox_pdf[0], y0_pdf, bbox_pdf[2], y1_pdf)
                    is_h = r.kind == "toc" or bool(SECTION_KW_RE.match(ln_txt))
                    elements.append(Element(
                        kind="text", page=pno, bbox=el_bbox, text=ln_txt,
                        font_size=0.0, is_heading=is_h, order=float(r.region_no) + li * 1e-3))
            continue

        fid = "%s_p%03d_r%02d" % (doc_id, pno, r.region_no)
        rel, w, h = save_figure(
            (r.x0 * scale, r.y0 * scale, r.x1 * scale, r.y1 * scale), fid)
        figures.append(Figure(
            figure_id=fid, doc_id=doc_id, page=pno, bbox=bbox_pdf,
            path=rel, width=w, height=h, source="page-scan",
            region_kind="figure", region_no=r.region_no,
            ocr_text=r.ocr_text, nearby_text=r.nearby_text,
            doc_title=doc_title,
        ))
        elements.append(Element(
            kind="figure", page=pno, bbox=bbox_pdf,
            figure_id=fid, order=float(r.region_no)))

    info["figures"] = len(figures)
    return elements, figures, info


# ---------------- 正文句识别与扫描行高估算（防误删核心正文） ----------------

_PROSE_STEP_VERB_RE = re.compile(
    r"点击|选择|打开|关闭|按下|短按|长按|轻触|按一下|插入|连接|接通|预热|推进|抽出|送入|"
    r"拖动|滑动|进入|设置|找到|安装|调节|拨动|对准|取下|装回|拧紧|锁紧|导出|保存|剪下|"
    r"求助|切换|开启|启用|禁用|确定|拨号|拨打"
)


def _count_han(s: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", s or ""))


def _looks_like_prose_step(txt: str, body_size: float = 10.0) -> bool:
    """判断文本块是否为「自然语言正文句/操作步骤」而非图内纯名词零件标签。

    设计依据（16 份手册实测归因）：
    - 零件标签形如 '1 打印平台'、'喷嘴'、'剪钳'（整数编号+名词，无标点，无动词）；
    - 正文步骤形如 '3.4 设备接线'（带小数点子标题）、'找到“太阳”图标，'（含标点）、
      '④ 接通电源'（圆圈序号+动作动词）、'③ 确定喷嘴直径'。
    宁可少删个别界面档位短词，也绝不能漏掉完整操作句。
    """
    s = (txt or "").strip()
    if not s:
        return False
    compact = re.sub(r"\s+", "", s)
    han = _count_han(compact)
    if han < 4:
        return False
    if PURE_LEADER_RE.match(s) or _is_pure_page_num(s):
        return False
    # 1. 带小数点的子章节编号标题（如 3.4 设备接线、5.2 调平操作），不匹配 '1 打印平台'
    if re.match(r"^\d+\.\d+(?:\.\d+)?\s*[^\d]", s) and han >= 3:
        return True
    # 2. 完整疑问标题（如 如何更换耗材？）
    if ("如何" in s or "怎么" in s) and ("？" in s or "?" in s):
        return True
    # 3. 带逗号/句号/分号/问号/叹号的句子（排除单独装饰标点块）
    if re.search(r"[，,。；;！!？?]", s):
        return True
    # 4. 含明确动作动词且汉字 ≥5（如 选择语言与服务器、连接Z轴电机）
    if han >= 5 and _PROSE_STEP_VERB_RE.search(s):
        return True
    # 5. 步骤序号（圆圈数字/编号点）引导且（含动词或汉字 ≥6）（如 ④ 接通电源、③ 确定喷嘴直径）
    if re.match(r"^\s*(?:[①-⑳]|\d+[.、)])\s*", s) and (han >= 6 or _PROSE_STEP_VERB_RE.search(s)):
        return True
    return False


def _estimate_scan_h_main(boxes) -> float:
    """稳健估算扫描页正文 OCR 行高 h_main（像素）。

    旧实现缺陷：当 ≥8 字长句框 <3 个时回退取所有 height>=12 的框中位数，
    把封面艺术大字/斜向英文水印外接高框（如高 335px）算成正文基准，导致正常 18px 正文被判 small_ui。
    修复：只统计「含 ≥4 个汉字、横向宽高比 ≥1.2、高度在合理范围 [10, 120]」的正文候选框，
    取其高度 P40（第 40 百分位，偏正文行高且对少量大标题稳健）；无合格候选时才温和回退。
    """
    import numpy as np
    cand_h: list[float] = []
    fallback_h: list[float] = []
    for b in boxes:
        if getattr(b, "score", 1.0) < 0.45:
            continue
        t = (b.text or "").strip()
        if _count_han(t) < 4:
            continue
        h = float(b.height)
        w = float(b.width)
        if h < 10 or h > 120:
            continue
        fallback_h.append(h)
        if w / max(h, 1.0) >= 1.2:
            cand_h.append(h)
    pool = cand_h if cand_h else fallback_h
    if not pool:
        return 20.0
    return max(12.0, float(np.percentile(pool, 40)))


def _is_toc_v2(pno: int, text_blocks: list[tuple[Rect, str, float]], body_size: float) -> bool:
    """目录页判定：v1 规则 OR 块内长点线行计数（兼容 Ender3『标题 / 01-01 / 104个点线』行结构）。"""
    if classify_page(pno, [(t, s) for _, t, s in text_blocks], body_size) == "toc":
        return True
    leader_lines = 0
    dash_nums = 0
    for _, t, _ in text_blocks:
        for ln in t.split("\n"):
            s = ln.strip()
            if PURE_LEADER_RE.match(s) or len(re.findall(r"[.·…]{15,}", s)) >= 1:
                leader_lines += 1
            if re.fullmatch(r"\d{1,2}-\d{1,2}", s):
                dash_nums += 1
    has_toc_title = False
    for _, t, _ in text_blocks[:6]:
        for ln in t.split("\n"):
            if ln.strip() in ("目录", "目 录", "Contents", "CONTENTS"):
                has_toc_title = True
    if leader_lines >= 4:
        return True
    if has_toc_title and leader_lines >= 2:
        return True
    if leader_lines >= 2 and dash_nums >= 2:
        return True
    # 整页多个『标题+连字符页码』型目录项且位于前 12 页（目录集中在前置页）
    if pno <= 12 and dash_nums >= 5 and has_toc_title:
        return True
    return False


class PdfParserV2(PdfParser):
    """16 份产品手册解析器 v2（只覆盖 parse，图采集与渲染沿用父类）。"""

    def parse(self, pdf_path: str) -> tuple[list[Element], list[Figure], list[PageReport]]:
        doc = pymupdf.open(pdf_path)
        elements: list[Element] = []
        figures: list[Figure] = []
        reports: list[PageReport] = []

        body_size = self._body_font_size(doc)
        page_heights: dict[int, float] = {}

        for pno, page in enumerate(doc, 1):
            report = PageReport(page=pno)
            raw = page.get_text("text")
            reports.append(report)
            page_heights[pno] = page.rect.height

            # --- 扫描页：版面切分 v2 + OCR ---
            if len(raw.strip()) < MIN_TEXT_CHARS:
                if self._visual_ratio(page) < 0.30:
                    report.note = "空白/装饰页，跳过"
                    report.page_kind = "blank"
                    continue
                report.ocr_used = True
                report.page_kind = "scan"
                page_els, page_figs, info = split_scan_page_v2(
                    page, self.ocr, self.doc_id, self.doc_title, pno,
                    lambda bbox, fid, _p=page: self._save_region_pdf(_p, bbox, fid),
                    self.scan_cfg)
                report.n_text_blocks = info.get("texts", 0)
                report.n_figures = len(page_figs)
                report.chars = sum(len(e.text) for e in page_els if e.kind == "text")
                report.note = "scan_v2: regions=%d figs=%d ui_small_merged=%d h_main=%s%s" % (
                    info.get("regions", 0), info.get("figures", 0),
                    info.get("ui_small_merged", 0), info.get("h_main", 0),
                    " FALLBACK" if info.get("fallback") else "")
                elements.extend(page_els)
                figures.extend(page_figs)
                continue

            # --- 正常页（文本层） ---
            d = page.get_text("dict")
            raw_blocks: list[tuple[Rect, str, float]] = []
            for blk in d["blocks"]:
                if blk["type"] != 0:
                    continue
                # 按 PDF 视觉行用 \n 拼接：避免 v1 直接 "" 拼接把「标题行+正文首行」粘成一行
                line_texts = []
                for line in blk.get("lines", []):
                    lt = "".join(s["text"] for s in line.get("spans", [])).strip()
                    if lt:
                        line_texts.append(lt)
                raw_txt = "\n".join(line_texts).strip()
                if not raw_txt:
                    continue
                if _is_pure_page_num(raw_txt):
                    continue
                if is_copyright_block(raw_txt):
                    report.n_copyright_dropped += 1
                    continue
                sizes = [s["size"] for line in blk.get("lines", []) for s in line.get("spans", [])]
                size = Counter([round(s, 1) for s in sizes]).most_common(1)[0][0] if sizes else body_size
                raw_blocks.append((Rect(*blk["bbox"]), raw_txt, size))

            # 先判目录（必须在删点线行之前，否则点线特征被洗掉）
            if _is_toc_v2(pno, raw_blocks, body_size):
                report.page_kind = "toc"
                report.note = "目录页(v2 识别)，整页不进元素流"
                continue

            # 非目录页：行级清洗长点线残留、纯页码行、免责套话（按行 clean，防跨行误吞）
            text_blocks: list[tuple[Rect, str, float]] = []
            for r, raw_txt, size in raw_blocks:
                if any(PURE_LEADER_RE.match(ln.strip()) or len(re.findall(r"[.·…]{20,}", ln)) >= 1
                       for ln in raw_txt.split("\n")):
                    kept_lines = [
                        ln for ln in raw_txt.split("\n")
                        if not PURE_LEADER_RE.match(ln.strip())
                        and not len(re.findall(r"[.·…]{20,}", ln))
                        and not re.fullmatch(r"\s*\d{1,3}(?:-\d{1,3})?\s*", ln)
                    ]
                    raw_txt = "\n".join(kept_lines).strip()
                if not raw_txt:
                    continue
                cleaned_lines = []
                for ln in raw_txt.split("\n"):
                    cl = clean(ln).strip()
                    if cl and not _is_pure_page_num(cl):
                        cleaned_lines.append(cl)
                if not cleaned_lines:
                    continue
                txt = "\n".join(cleaned_lines)
                text_blocks.append((r, txt, size))

            report.n_text_blocks = len(text_blocks)
            report.chars = sum(len(t) for _, t, _ in text_blocks)
            text_rects = [r for r, _, _ in text_blocks]

            if pno <= 2 and classify_page(pno, [(t, s) for _, t, s in text_blocks], body_size) == "cover":
                report.page_kind = "cover"

            fig_regions, page_figs = self._collect_figures(
                page, pno, text_rects, report, text_blocks)
            report.n_figures = len(page_figs)
            figures.extend(page_figs)
            fig_rects = [r for r, _ in fig_regions]

            def _in_figure(r: Rect, txt: str) -> bool:
                """中心点落在 figure bbox 内的纯名词短标签 = 图上零件标签，不进正文。

                重要修正：原规则「len<45 且中心点落框内即删」会把印在底框/多图合并缝隙上的
                操作步骤（如 3.4 设备接线、点击【AI 消除】、① 先将喷头线插入…）整批误删。
                现在对带编号标题/句读标点/操作动词的完整句显式豁免保留；纯名词标签仍剔除。
                """
                if len(txt) >= 45:
                    return False
                if _looks_like_prose_step(txt, body_size):
                    return False
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                return any(fr.x0 - 1 <= cx <= fr.x1 + 1 and fr.y0 - 1 <= cy <= fr.y1 + 1 for fr in fig_rects)

            items: list[tuple[Rect, Element]] = []
            is_cover = (report.page_kind == "cover")
            for r, txt, size in text_blocks:
                if _is_pure_page_num(txt):
                    continue
                if is_cover:
                    # 封面默认只保留带句末标点（。！？）的完整安全警示/正文句（如「请勿改装…。」），
                    # 纯产品名/型号/目录式导读列表仍不提取，避免把封面宣传短语塞进正文。
                    if not (re.search(r"[。！？!?]$", txt.strip()) and _looks_like_prose_step(txt, body_size)):
                        continue
                if txt.strip() in ("目录", "目 录"):
                    continue
                if _in_figure(r, txt):
                    continue
                sub_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in txt.split("\n") if ln.strip()]
                if not sub_lines:
                    continue
                # 窄列竖排文字合并（如石头 p24 宽5pt高53pt内含 ['三','包','卡'...] 8 行单字）：
                # 若不合并会被拆成 8 个单字 Element 并在切分层 len<2 全丢。
                short_ln_ratio = sum(1 for ln in sub_lines if _count_han(ln) <= 2) / len(sub_lines)
                if len(sub_lines) >= 3 and short_ln_ratio >= 0.6 and r.width <= max(size * 2.5, 16.0):
                    merged_v = re.sub(r"\s+", "", "".join(sub_lines)).strip()
                    if _count_han(merged_v) >= 3:
                        items.append((r, Element(
                            kind="text", page=pno, bbox=(r.x0, r.y0, r.x1, r.y1),
                            text=merged_v, font_size=size, is_heading=False)))
                        continue
                step_h = max(1.0, (r.y1 - r.y0)) / len(sub_lines)
                for li, one_line in enumerate(sub_lines):
                    sub_r = Rect(r.x0, r.y0 + li * step_h, r.x1, r.y0 + (li + 1) * step_h)
                    items.append((sub_r, Element(
                        kind="text", page=pno, bbox=(sub_r.x0, sub_r.y0, sub_r.x1, sub_r.y1),
                        text=one_line, font_size=size, is_heading=False)))

            for (r, _src), fig in zip(fig_regions, page_figs):
                items.append((r, Element(
                    kind="figure", page=pno, bbox=(r.x0, r.y0, r.x1, r.y1),
                    figure_id=fig.figure_id)))

            order, n_cols = order_elements(
                [r for r, _ in items], page.rect.width, page.rect.height)
            report.n_columns = n_cols
            for oi, idx in enumerate(order):
                el = items[idx][1]
                el.order = float(oi)
                elements.append(el)

        doc.close()

        # 跨页重复页眉/手册名剔除：同一文本在 ≥3 页出现且短（≤32字），剔除正文中的重复行
        page_set_of: dict[str, set[int]] = defaultdict(set)
        for el in elements:
            if el.kind == "text" and el.text.strip():
                key = re.sub(r"\s+", "", el.text.strip())
                page_set_of[key].add(el.page)

        filtered: list[Element] = []
        n_running_removed = 0
        for el in elements:
            if el.kind == "text":
                key = re.sub(r"\s+", "", el.text.strip())
                pages_hit = len(page_set_of.get(key, ()))
                is_header = (
                    len(key) <= 32 and pages_hit >= 3
                    and (HEADER_DOCNAME_RE.search(el.text.strip())
                         or el.bbox[1] < page_heights.get(el.page, 842) * 0.08
                         or el.bbox[3] > page_heights.get(el.page, 842) * 0.93)
                )
                # 画册篇标签（如「①微信篇」）保留作章节语境，不算页眉删掉
                if RUNNING_HEADER_RE.match(key):
                    is_header = True
                if is_header:
                    n_running_removed += 1
                    continue
            filtered.append(el)

        # 记录剔除数到最后一条有页的报告（审计可见）
        if reports and n_running_removed:
            reports[-1].note = (reports[-1].note + " " if reports[-1].note else "") + \
                f"running_headers_removed={n_running_removed}"

        return filtered, figures, reports
