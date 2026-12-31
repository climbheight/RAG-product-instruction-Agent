"""切分：结构化 + 原子图组绑定。

核心问题（老板问的）：图片上下连接的文字怎么切，才不会出现「图注在 A chunk、
图片在 B chunk」或者「图在 A、说明在 B」。

工业成熟做法是 **element-based chunking**（Unstructured.io / LlamaParse / Azure DI 的路子），
不是按字符硬切。具体到这里：

1. 先把元素流拆成**句子**；
2. 每个图元素挂到它**后面那一句**上（图是给下面这段做说明的），句尾无内容则挂前一句；
3. 「图 + 那一句」构成一个**原子单元**，切分时绝不从中间断开；
4. chunk 由若干个原子单元打包而成，因此图永远和它的说明同框；
5. overlap 以**句子边界**为锚（不是硬字符位置），且图片占位符不重复计入 overlap。

这样既满足 300~600 字符 + 50~100 重合的要求，又不会把图文拆散。
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .schema import Chunk, Element, Parent

FIG_MARK = "[[FIG:%s]]"
FIG_RE = re.compile(r"\[\[FIG:([^\]]+)\]\]")

# 中文断句：句末标点后切；英文句点后必须跟空格，避免切开 4.5V / 1.2.3
SENT_SPLIT = re.compile(r"(?<=[。！？；…])|(?<=[!?;])\s+|(?<=\.)\s+(?=[A-Z\u4e00-\u9fff])")


@dataclass
class Unit:
    """原子单元：若干图 + 一句文本。切分的最小粒度。"""
    text: str
    figures: list[str] = field(default_factory=list)
    page: int = 0
    section: str = ""
    parent_idx: int = 0     # 标题分组序号（build_units 内部用）
    parent_id: str = ""     # 最终章节大块 id（parents_from_units 回填）

    @property
    def size(self) -> int:
        # 只算文本长度：图片占位符在送嵌入前会被剥掉，不该占用字符预算
        return len(self.text)

    @property
    def advance(self) -> int:
        # 打包时的实际消耗：文本 + 1 个 "\n" 拼接符
        return len(self.text) + 1


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENT_SPLIT.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def build_units(elements: list[Element]) -> list[Unit]:
    """把元素流变成原子单元序列，同时按标题边界打 parent_idx 分组标记。"""
    units: list[Unit] = []
    section = ""
    pending_figs: list[str] = []
    last_page = 0
    parent_idx = 0      # 0 = 首个标题之前的内容

    for el in elements:
        last_page = el.page or last_page
        if el.kind == "figure":
            if el.figure_id:
                pending_figs.append(el.figure_id)
            continue

        if el.is_heading and el.text:
            # 标题单独成单元，并更新章节；标题开启新的父块分组
            section = el.text.strip()
            if pending_figs:
                units.append(Unit(text="", figures=pending_figs, page=el.page,
                                  section=section, parent_idx=parent_idx))
                pending_figs = []
            parent_idx += 1
            units.append(Unit(text=el.text.strip(), page=el.page, section=section,
                              parent_idx=parent_idx))
            continue

        for s in split_sentences(el.text):
            units.append(Unit(
                text=s,
                figures=pending_figs,
                page=el.page,
                section=section or "正文",
                parent_idx=parent_idx,
            ))
            pending_figs = []

    # 结尾悬空的图，挂到最后一句上
    if pending_figs:
        if units:
            units[-1].figures.extend(pending_figs)
        else:
            units.append(Unit(text="", figures=pending_figs, page=last_page,
                              section="正文", parent_idx=parent_idx))
    return units


def parents_from_units(units: list[Unit], doc_id: str, doc_title: str,
                       product: str, max_parent: int = 1500) -> list[Parent]:
    """按标题分组聚合章节大块（父块），并把最终 parent_id 回填到每个 Unit。

    父块不送嵌入（超 BGE 512 窗口），只做检索命中子块后的上下文扩展：
    子块负责召回精度，父块负责给模型完整的小节依据（small-to-big）。
    超过 max_parent 的小节按单元边界切成 _a/_b… 多个父块，不硬截句子。
    """
    parents: list[Parent] = []
    buf: list[Unit] = []
    buf_idx: list[int] = []
    acc = 0
    cur_g: int | None = None
    part_no = 0

    def flush() -> None:
        nonlocal buf, buf_idx, acc, part_no
        if not buf:
            return
        g = buf[0].parent_idx
        sec = next((u.section for u in buf if u.section), "正文")
        pid = "%s_s%03d%s" % (doc_id, g, chr(97 + part_no) if part_no else "")
        text = "\n".join(p for p in (_render(u) for u in buf) if p.strip())
        figs = list(dict.fromkeys(f for u in buf for f in u.figures))
        pages = [u.page for u in buf if u.page]
        parents.append(Parent(
            parent_id=pid, doc_id=doc_id, doc_title=doc_title, product=product,
            section=sec,
            page_start=min(pages) if pages else 0,
            page_end=max(pages) if pages else 0,
            text=text, figure_ids=figs,
            char_count=len(FIG_RE.sub("", text)),
        ))
        for i in buf_idx:
            units[i].parent_id = pid
        buf, buf_idx, acc = [], [], 0
        part_no += 1

    for i, u in enumerate(units):
        if cur_g is not None and u.parent_idx != cur_g:
            flush()
            part_no = 0
        cur_g = u.parent_idx
        if acc + u.advance > max_parent and buf:
            flush()
        buf.append(u)
        buf_idx.append(i)
        acc += u.advance
    flush()
    return parents


def _render(u: Unit) -> str:
    marks = "".join(FIG_MARK % f for f in u.figures)
    return (marks + u.text) if u.text else marks


def chunk_units(units: list[Unit], doc_id: str, doc_title: str, product: str,
                min_size: int = 300, max_size: int = 600,
                overlap: int = 80) -> list[Chunk]:
    """把原子单元打包成 chunk。参数按课程要求：300~600 字符，overlap 50~100。

    每个 chunk 携带 parent_id（取块内单元的多数父块），供检索后做
    small-to-big 上下文扩展。父块由 parents_from_units 先行构建并回填。
    """
    chunks: list[Chunk] = []
    buf: list[Unit] = []
    buf_len = 0

    def flush() -> list[Unit]:
        nonlocal buf, buf_len
        if not buf:
            return []
        text_parts = [_render(u) for u in buf]
        body = "\n".join(p for p in text_parts if p.strip())
        fig_ids: list[str] = []
        for u in buf:
            for f in u.figures:
                if f not in fig_ids:
                    fig_ids.append(f)
        pages = [u.page for u in buf if u.page]
        sec = next((u.section for u in buf if u.section), "正文")
        body_chars = len(FIG_RE.sub("", body))
        touched = list(dict.fromkeys(u.parent_id for u in buf if u.parent_id))
        parent_id = Counter(u.parent_id for u in buf if u.parent_id).most_common(1)
        chunks.append(Chunk(
            chunk_id="%s_c%04d" % (doc_id, len(chunks) + 1),
            doc_id=doc_id, doc_title=doc_title, product=product,
            section=sec,
            page_start=min(pages) if pages else 0,
            page_end=max(pages) if pages else 0,
            text=body,
            figure_ids=fig_ids,
            char_count=body_chars,
            est_tokens=body_chars,   # 中文约 1 字 1 token，嵌入时再精确计数
            parent_id=parent_id[0][0] if parent_id else "",
            parent_ids=touched,
        ))
        # 计算 overlap 回退单元：从尾部往前累加，不超过 overlap 预算
        carry: list[Unit] = []
        acc = 0
        for u in reversed(buf):
            if acc + u.advance > overlap and carry:
                break
            carry.insert(0, u)
            acc += u.advance
        buf = []
        buf_len = 0
        return carry

    for u in units:
        # 单个单元超长（长段落），先强行切开
        if u.size > max_size:
            for sub in _split_long_unit(u, max_size):
                if buf and buf_len + sub.advance > max_size:
                    buf = flush()
                    buf_len = sum(x.advance for x in buf)
                    if buf_len + sub.advance > max_size:
                        buf, buf_len = [], 0   # 重叠尾巴装不下就丢，保证上界
                buf.append(sub)
                buf_len += sub.advance
            continue

        # 硬上限：超了就先落盘，不看 min_size（否则会冲过 max_size）
        if buf and buf_len + u.advance > max_size:
            buf = flush()
            buf_len = sum(x.advance for x in buf)
            if buf_len + u.advance > max_size:
                buf, buf_len = [], 0
        buf.append(u)
        buf_len += u.advance

    # 收尾
    if buf:
        tail_chars = sum(u.advance for u in buf)
        if chunks and buf_len < min_size and chunks[-1].char_count + tail_chars <= max_size:
            # 尾巴太短，并入上一块（前提是不超过 max_size）
            tail = "\n".join(_render(u) for u in buf)
            prev = chunks[-1]
            extra_figs = [f for u in buf for f in u.figures if f not in prev.figure_ids]
            prev.text = prev.text + "\n" + tail
            prev.figure_ids.extend(extra_figs)
            prev.char_count = len(FIG_RE.sub("", prev.text))
            prev.est_tokens = prev.char_count
            prev.page_end = max(prev.page_end, max((u.page for u in buf), default=prev.page_end))
            prev.parent_ids = list(dict.fromkeys(
                prev.parent_ids + [u.parent_id for u in buf if u.parent_id]))
        else:
            flush()

    return _repair_short_chunks(chunks, doc_id, min_size, max_size)


def _repair_short_chunks(chunks: list[Chunk], doc_id: str,
                         min_size: int, max_size: int) -> list[Chunk]:
    """修短块：小于 min_size 的块尽量并入前一块（前提是不超 max_size），并重编号。"""
    out: list[Chunk] = []
    for c in chunks:
        if out and c.char_count < min_size and \
                out[-1].char_count + c.char_count + 1 <= max_size:
            p = out[-1]
            p.text = p.text + "\n" + c.text
            for f in c.figure_ids:
                if f not in p.figure_ids:
                    p.figure_ids.append(f)
            p.char_count = len(FIG_RE.sub("", p.text))
            p.est_tokens = p.char_count
            p.page_end = max(p.page_end, c.page_end)
            p.parent_ids = list(dict.fromkeys(p.parent_ids + c.parent_ids))
        else:
            out.append(c)
    for i, c in enumerate(out, 1):
        c.chunk_id = "%s_c%04d" % (doc_id, i)
    return out


def _fine_split(p: str, max_size: int) -> list[str]:
    """无逗号病态块的二级切分：换行 → 点线引导符行尾 → 硬截兜底。"""
    out: list[str] = []
    for line in p.split("\n"):
        if len(line) <= max_size:
            if line:
                out.append(line)
            continue
        segs = re.split(r"((?:[.·…]\s*){3,}\d{1,3})", line)
        cur = ""
        for j, seg in enumerate(segs):
            if j % 2 == 1:          # 捕获到的点线+页码，回填到前一段尾部
                cur += seg
                continue
            if len(cur) + len(seg) > max_size and cur:
                out.append(cur)
                cur = seg
            else:
                cur += seg
        if cur:
            out.append(cur)
    final: list[str] = []
    for s in out:
        while len(s) > max_size:    # 最后兜底：硬截，保证不超 BGE 窗口
            final.append(s[:max_size])
            s = s[max_size:]
        if s:
            final.append(s)
    return final


def _split_long_unit(u: Unit, max_size: int) -> list[Unit]:
    """把一个超长句子按逗号/分号二次切开，图只挂第一段。

    无逗号的病态块（点线引导符目录行等）按点线/换行再切；仍超长则硬截兜底，
    **保证任何 chunk 不超 max_size**（BGE 512 token 窗口，超了尾部静默丢失）。
    """
    if u.size <= max_size:
        return [u]
    pieces = re.split(r"(?<=[，,、])", u.text)
    refined: list[str] = []
    for p in pieces:
        if len(p) <= max_size:
            refined.append(p)
            continue
        # 二级：点线引导符行尾 / 换行（目录式文本逗号数为 0，一级切不动）
        # 注意：Python re 的 lookbehind 必须定宽，点线长度不定，用捕获组切后回填
        refined.extend(_fine_split(p, max_size))
    out: list[Unit] = []
    cur = ""
    first = True
    for p in refined:
        if len(cur) + len(p) > max_size and cur:
            out.append(Unit(text=cur, figures=u.figures if first else [],
                            page=u.page, section=u.section,
                            parent_idx=u.parent_idx, parent_id=u.parent_id))
            first = False
            cur = p
        else:
            cur += p
    if cur.strip():
        out.append(Unit(text=cur, figures=u.figures if first else [],
                        page=u.page, section=u.section,
                        parent_idx=u.parent_idx, parent_id=u.parent_id))
    return out
