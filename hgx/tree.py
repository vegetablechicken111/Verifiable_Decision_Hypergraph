# -*- coding: utf-8 -*-
"""把一份指南文档变成一棵「章节树」，供按树切块使用（只读，不调用模型）。

为什么需要它
------------
旧的切法只看长度：攒够 3000 字符就落一个块。于是出现两个后果：

1. 块边界常常落在论证中间——一条推荐的前件可能被切到相邻的两个块里；
2. ``Unit.section`` 会被「最近出现的小标题」覆盖成 ``Synopsis`` /
   ``Recommendation-Specific Supportive Text``，实测 AF 的 111 个局部单元里
   只有 12 个的 section 是真编号标题，下游 ``contextualize`` 按章节分组因此失效。

本模块把 MinerU 的版面块流按**标题编号**组织成树（``1.`` → ``1.1.`` → ``1.1.1.``），
块的归属由树决定，而不是由字数决定。切多大仍然由字数上下界兜底（见 ``chunk.py``）。

两个输入源都要支持
------------------
* **MinerU JSON**：有页码、有块类型（title/text/table/ref_text），表格可识别；
* **MinerU Markdown**：只有 ``##`` 标题和 ``<table>``，没有页码。

两者先归一成同一种「块流」（类型 + 文本 + 页码），后面的建树逻辑完全共用。
这不是写两套实现：Markdown 走的是同一条建树路径，所以不会出现「JSON 能对齐、
Markdown 漏掉」的情况。

本模块不写磁盘、不读配置、不调用模型；它只返回内存里的树。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# 复用 corpus 里已有的判定，避免「同一规则两处实现，改一处漏一处」。
from .corpus import (
    HEADING_RE, NOISE_SECTION_RE, SKIP_BLOCK_TYPES, STRENGTH_TABLE_RE,
    _block_table_html, _block_text,
)

# 标题编号。比 corpus.NUMBERED_HEADING_RE 宽松：
#   * 允许 "6.3" 后面没有句点（"4.1 Risk"）；
#   * 允许标题小写开头（"4.1. risk" 也认）；
#   * 每级最多两位数字，避免把 "2023 ACC/AHA..." 这种年份当编号。
TREE_NUM_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)[\.\s]\s*(\S.{0,158})$")

# 没有任何编号的一级节点（正文开始前的东西）的兜底标题。
FRONT_TITLE = "(front matter)"

# 同一个编号在多远之内再次出现时，视为「同一节的续页」而不是新的一节。
# 超过这个距离就新建节点：实测指南里 "8.3.3." 会在第 90 页和第 150 页各出现
# 一次（后者是重复的小标题），若一律复用，第 150 页之后的正文会被算进第一节。
DUPLICATE_WINDOW = 120

# 无编号的**样板小标签**：它们属于上一节，不构成新的节。
# 这些标题在每个推荐后面都会出现，如果拿它们当节，章节会被切成一两百字的碎片。
BOILERPLATE_TITLES = {
    "synopsis",
    "recommendation",
    "recommendations",
    "recommendation-specific supportive text",
    "recommendation specific supportive text",
    "suggested phrases for writing recommendations",
}
BOILERPLATE_PREFIX = (
    "recommendation to ",
    "class ",
    "level ",
    "suggested phrases",
)

# 「无编号但确实是整节」的标题（ABSTRACT / PREAMBLE / TOP 10 TAKE-HOME MESSAGES ...）。
# 它们必须单独成节：Top 10 里写的是真正的临床要点，如果被并进上一节（常常是目录），
# 会被目录的 noise 过滤一起丢掉——实测因此丢掉过 431 个引文槽位。
MAJOR_UNNUMBERED = {
    "abstract",
    "preamble",
    "top 10 take-home messages",
    "top take-home messages",
    "what is new",
    "what is new?",
    "key points",
}

# 树模式专用的噪声标题正则：在 corpus.NOISE_SECTION_RE 之上再加几条
# 「只在这类文档里出现」的模式（文档大标题、封面页、利益冲突声明）。
# 单独定义而不是改 corpus 的正则，是为了不动 legacy 全局单元的切分结果。
TREE_NOISE_RE = re.compile(
    NOISE_SECTION_RE.pattern
    + r"|^20\d{2}\b"
    + r"|^clinical practice guideline"
    + r"|^a report of"
    + r"|^developed in collaboration"
    + r"|^relationships? with"
    + r"|^disclosures?\b"
    + r"|^funding\b",
    re.I,
)


@dataclass
class Node:
    """树上的一个节点，对应一个编号标题（或一个无编号的一级块）。"""

    num: str                       # "6.3"；无编号节点为 ""
    title: str                     # 原始标题文本（含编号）
    depth: int                     # 按编号点数推断的层级，1 = 章
    page_start: int = -1
    page_end: int = -1
    parent: "Node | None" = None
    children: list["Node"] = field(default_factory=list)
    block_idx: list[int] = field(default_factory=list)   # 本节点直属的全局块序号
    chars: int = 0                                       # 直属正文长度
    is_root: bool = False                                # 只有合成的根节点为 True

    # ------------------------------ 便捷属性 ------------------------------
    @property
    def chapter(self) -> "Node":
        """一路向上走到最顶层节点（跳过合成根）。"""
        n = self
        while n.parent is not None and not n.parent.is_root:
            n = n.parent
        return n

    @property
    def path(self) -> list[str]:
        """从最顶层到本节点的标题链（不含合成根的占位名）。"""
        out: list[str] = []
        n: Node | None = self
        while n is not None:
            if not n.is_root:
                out.append(n.title)
            n = n.parent
        return list(reversed(out))

    def walk(self) -> Iterator["Node"]:
        yield self
        for c in self.children:
            yield from c.walk()

    def subtree_chars(self) -> int:
        """含全部子孙节点的正文长度。"""
        return self.chars + sum(c.subtree_chars() for c in self.children)


@dataclass
class DocTree:
    doc: str                          # 文档名（不含扩展名）
    guideline: str
    guideline_short: str
    root: Node                        # 合成根节点，本身不放内容
    block_text: dict[int, str]        # 全局块序号 → 文本
    block_kind: dict[int, str]        # 全局块序号 → title / text / table
    block_page: dict[int, int]
    block_node: dict[int, Node]       # 全局块序号 → 所属节点
    source: str = "json"              # json | markdown
    meta: dict = field(default_factory=dict)

    def chapters(self) -> list[Node]:
        """一级节点：编号章 + 无编号的前置小节。"""
        return list(self.root.children)

    def nodes(self) -> list[Node]:
        """全部节点（深度优先，文档顺序）。"""
        return list(self.root.walk())[1:] if self.root.children else []

    def numbered_nodes(self) -> list[Node]:
        return [n for n in self.nodes() if n.num]

    def text_of(self, idx: list[int]) -> str:
        """把若干块拼成纯文本；标题块用【】包起来，保持和旧切法一致的形态。"""
        parts: list[str] = []
        for i in idx:
            t = self.block_text.get(i, "")
            if not t:
                continue
            if self.block_kind.get(i, "text").startswith("title"):
                parts.append(f"【{t}】")
            else:
                parts.append(t)
        return re.sub(r"\s+", " ", " ".join(parts)).strip()


# --------------------------------------------------------------------------- #
# 块流：把两种输入源归一成 (类型, 文本, 页码)
# --------------------------------------------------------------------------- #
def _stream_json(path: Path) -> Iterator[tuple[str, str, int]]:
    """MinerU JSON → 块流。跳过图片/图表/参考文献，表格单独标记。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for page in data.get("pdf_info") or []:
        page_idx = int(page.get("page_idx") or 0)
        for block in page.get("para_blocks") or []:
            btype = str(block.get("type") or "")
            if btype in SKIP_BLOCK_TYPES:
                continue
            if btype == "table":
                # 表格正文由推荐表解析专门处理，不进入局部抽取；
                # 但这里要把它记成 table 块，方便统计「跳过了多少表」。
                yield ("table", _block_table_html(block), page_idx)
                continue
            text = _block_text(block)
            if not text:
                continue
            yield ("title" if btype == "title" else "text", text, page_idx)


_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_TAG_RE = re.compile(r"<(?!/?(?:table|tr|td)\b)[^>]+>")
_EQ_RE = re.compile(r"<eq>(.*?)</eq>", re.S)


def _clean_inline(text: str) -> str:
    """清掉 Markdown 行内的图片、公式标记和无关标签。

    只做**不改变词序**的清理：图片换成 [图]，公式保留内容去掉修饰符，
    其它标签直接剥掉。表格标签保留，因为后面要按 table 块整体跳过。
    """
    t = _IMAGE_RE.sub("[图]", text)
    t = _EQ_RE.sub(lambda m: re.sub(r"[\^_{}$\\]", "", m.group(1)), t)
    t = _TAG_RE.sub("", t)
    return t.replace("\u00a0", " ").strip()


def _stream_markdown(path: Path) -> Iterator[tuple[str, str, int]]:
    """MinerU Markdown → 块流。

    三条规则：
    * ``#`` / ``##`` 开头的行是标题块；
    * ``<table>``（可能跨行）是表格块，整块跳过；
    * 其它行按空行分段，一段是一个正文块。

    注意 MinerU 导出的 Markdown 里几乎全是 ``##``（实测 335 个标题里 333 个是
    二级），所以**不能靠井号数量判断层级**，层级仍然由标题里的编号决定。
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    buf: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        stripped = lines[i].strip()

        if "<table>" in stripped:
            if buf:
                yield ("text", " ".join(buf).strip(), -1)
                buf = []
            html = [stripped]
            while "</table>" not in html[-1] and i + 1 < n:
                i += 1
                html.append(lines[i].strip())
            yield ("table", "\n".join(html), -1)
            i += 1
            continue

        m = HEADING_RE.match(stripped)
        if m:
            if buf:
                yield ("text", " ".join(buf).strip(), -1)
                buf = []
            yield ("title", m.group(2).strip(), -1)
            i += 1
            continue

        if not stripped:
            if buf:
                yield ("text", " ".join(buf).strip(), -1)
                buf = []
            i += 1
            continue

        cleaned = _clean_inline(stripped)
        if cleaned:
            buf.append(cleaned)
        i += 1

    if buf:
        yield ("text", " ".join(buf).strip(), -1)


# --------------------------------------------------------------------------- #
# 建树
# --------------------------------------------------------------------------- #
def _numbered(text: str) -> str | None:
    """从标题文本里取出编号，取不到返回 None。"""
    t = (text or "").strip()
    m = TREE_NUM_RE.match(t)
    if not m:
        return None
    num = m.group(1)
    rest = m.group(2).strip()
    if not rest:
        return None
    # 排除年份（"2023 ACC/AHA..."）和纯数字尾巴（"12 345"）
    if len(num) == 4 and "." not in num:
        return None
    if re.fullmatch(r"[\d\.\s]+", rest):
        return None
    # 排除「数字 + 单位」这类量值（"24 h"、"30 mg"、"<130 mm Hg"），
    # 它们偶尔会被 MinerU 误标成 title。
    if re.fullmatch(
        r"(?:h|hr|hrs|hour|hours|min|mins|minute|minutes|d|day|days|wk|week|weeks"
        r"|mo|month|months|y|yr|year|years|mg|g|ml|mmhg|%|bpm)",
        rest.lower(),
    ):
        return None
    return num


def _is_boilerplate(text: str) -> bool:
    t = (text or "").strip().lower().rstrip(":").rstrip(".")
    if t in BOILERPLATE_TITLES:
        return True
    return any(t.startswith(p) for p in BOILERPLATE_PREFIX)


def _new_node(num: str, title: str, page: int, parent: Node) -> Node:
    depth = num.count(".") + 1 if num else 1
    return Node(num=num, title=title.strip(), depth=depth,
                page_start=page, parent=parent)


def _build(
    stream: Iterator[tuple[str, str, int]],
    *,
    doc: str,
    guideline: str,
    guideline_short: str,
    source: str,
) -> DocTree:
    """块流 → 章节树。"""
    root = Node(num="", title="<root>", depth=0, page_start=-1, is_root=True)
    by_num: dict[str, Node] = {}
    last_seen: dict[str, int] = {}      # 编号 → 最近一次出现时的块序号

    block_text: dict[int, str] = {}
    block_kind: dict[int, str] = {}
    block_page: dict[int, int] = {}
    block_node: dict[int, Node] = {}

    cur: Node = root
    gid = 0
    skipped_tables = 0
    skipped_strength = 0

    def attach(kind: str, text: str, page: int) -> None:
        """把一个块挂到当前节点上，并推进全局块序号。"""
        nonlocal gid, cur
        if cur is root:
            # 正文出现在任何标题之前：造一个前置节点，避免块丢失。
            cur = _front_node(root)
        block_text[gid] = text
        block_kind[gid] = kind
        block_page[gid] = page
        block_node[gid] = cur
        cur.block_idx.append(gid)
        cur.chars += len(text)
        if cur.page_start < 0:
            cur.page_start = page
        if page >= 0:
            cur.page_end = max(cur.page_end, page)
        gid += 1

    for kind, raw_text, page in stream:
        text = (raw_text or "").strip()
        if kind == "table":
            skipped_tables += 1
            continue
        if not text:
            continue
        if STRENGTH_TABLE_RE.match(text):
            # 推荐强度对照表的标题：表格本体已由表格路处理，这里跳过，
            # 否则会留下大量「只有一行标题」的碎片块。
            skipped_strength += 1
            continue

        if kind == "title":
            num = _numbered(text)
            if num:
                node = by_num.get(num)
                reuse = node is not None and (gid - last_seen.get(num, -10 ** 9)) <= DUPLICATE_WINDOW
                if node is not None and reuse:
                    cur = node
                else:
                    # 同名编号在很远的地方又出现：保留老节点，新建同号节点，
                    # 两者都挂到同一个父节点上（父子关系按编号推）。
                    parent_num = ".".join(num.split(".")[:-1])
                    parent = by_num.get(parent_num) if parent_num else root
                    if parent is None:
                        parent = root
                    cur = _new_node(num, text, page, parent)
                    parent.children.append(cur)
                    by_num[num] = cur
                last_seen[num] = gid
                attach("title", text, page)
                continue

            if _is_boilerplate(text):
                # 样板小标签（Synopsis / Recommendation）：记录成块，但不改变当前章节。
                attach("title_boiler", text, page)
                continue

            if TREE_NOISE_RE.search(text):
                # APPENDIX / REFERENCES / 目录 / 封面 这类无编号整节：单独成一级节点，
                # 这样 chunk_local 的 noise 过滤才能把它们整节丢掉，
                # 否则它们会变成上一章（常常是「未来研究方向」）的尾巴。
                cur = _new_node("", text, page, root)
                root.children.append(cur)
                attach("title", text, page)
                continue

            key = text.strip().lower().rstrip(":.").strip()
            if key in MAJOR_UNNUMBERED or cur is root or not cur.num:
                # 无编号的整节（ABSTRACT / PREAMBLE / TOP 10）或正文最开头：
                # 当成一级节点。注意前置页里的各个小标题也会落到这里，
                # 但它们大多命中 noise（Methodology / Writing Committee 等），会被过滤掉。
                cur = _new_node("", text, page, root)
                root.children.append(cur)
                attach("title", text, page)
                continue

            # 编号节里的无编号小标题（例如 "ANS triggers AF"）：只当标记块，
            # 因为它是本节的一个分论点，不是与新的一节并列的内容。
            attach("title", text, page)
            continue

        # 普通正文块
        if _is_boilerplate(text) and len(text) < 120:
            attach("title_boiler", text, page)
            continue
        attach("text", text, page)

    pruned = _reparent_and_prune(root, by_num, block_text, block_kind, block_page, block_node)
    _sort_children(root)

    return DocTree(
        doc=doc,
        guideline=guideline,
        guideline_short=guideline_short,
        root=root,
        block_text=block_text,
        block_kind=block_kind,
        block_page=block_page,
        block_node=block_node,
        source=source,
        meta={
            "blocks": len(block_text),
            "chars": sum(len(t) for t in block_text.values()),
            "skipped_tables": skipped_tables,
            "skipped_strength_titles": skipped_strength,
            "chapters": len(root.children),
            "numbered_nodes": len([n for n in root.walk() if n.num]),
            **pruned,
        },
    )


def _reparent_and_prune(
    root: Node,
    by_num: dict[str, Node],
    block_text: dict[int, str],
    block_kind: dict[int, str],
    block_page: dict[int, int],
    block_node: dict[int, Node],
) -> dict:
    """两件收尾工作：补父子关系、剪掉「只有一行标题」的空节点。

    1. **补父子**：指南的编号偶尔乱序（实测 AF 里 ``6.6.1.`` 出现在 ``6.6.``
       之前），建树那一刻找不到父节点，节点就被顶到了一级。这里按编号再挂一次，
       让 ``6.6.1`` 回到 ``6.6`` 下面。

    2. **剪空节点**：同一份文档里常出现重复的孤立小标题（实测 ``8.3.3.`` 在第 90 页
       和 150 页各出现一次，后者后面没有任何正文）。这种节点如果留着，
       切块时会变成一个只有标题的 30 字符碎片，白白浪费一次模型调用。
       判定条件故意收得很紧：没有子节点、且全部块都是标题、且总长 ≤ 200 字符。
    """
    reparented = 0
    for node in list(root.children):
        if not node.num:
            continue
        parent_num = ".".join(node.num.split(".")[:-1])
        if not parent_num:
            continue
        parent = by_num.get(parent_num)
        if parent is None or parent is node:
            continue
        if parent is node.parent:
            continue
        root.children.remove(node)
        node.parent = parent
        parent.children.append(node)
        reparented += 1

    pruned_nodes = 0
    pruned_blocks = 0
    for node in [n for n in root.walk() if n is not root]:
        if node.children or not node.block_idx:
            continue
        if any(block_kind.get(i, "text") == "text" for i in node.block_idx):
            continue
        if node.chars > 200:
            continue
        for i in node.block_idx:
            block_text.pop(i, None)
            block_kind.pop(i, None)
            block_page.pop(i, None)
            block_node.pop(i, None)
        pruned_blocks += len(node.block_idx)
        node.block_idx = []
        node.chars = 0
        pruned_nodes += 1
        if node.parent is not None and node in node.parent.children:
            node.parent.children.remove(node)

    return {
        "reparented_nodes": reparented,
        "pruned_empty_nodes": pruned_nodes,
        "pruned_empty_blocks": pruned_blocks,
    }


def _sort_children(node: Node) -> None:
    """按首个块的序号给兄弟节点排序，保证切块时块的先后与文档一致。

    为什么需要：补父子关系以后，节点可能被挂到一个「页码更靠后」的父节点下，
    列表里的插入顺序就不再等于文档顺序。切块本身按块序号收集，所以这只影响
    块的边界落点，不影响内容；但排好序能让 A/B 对比稳定可复现。
    """
    def first_idx(n: Node) -> int:
        if n.block_idx:
            return n.block_idx[0]
        idx = [c.block_idx[0] for c in n.children if c.block_idx]
        return min(idx) if idx else 1 << 30

    node.children.sort(key=first_idx)
    for c in node.children:
        _sort_children(c)


def _front_node(root: Node) -> Node:
    """取（或创建）正文开始前的兜底节点。"""
    if root.children and root.children[0].title == FRONT_TITLE and not root.children[0].num:
        return root.children[0]
    node = _new_node("", FRONT_TITLE, -1, root)
    root.children.insert(0, node)
    return node


# --------------------------------------------------------------------------- #
# 对外入口
# --------------------------------------------------------------------------- #
def from_doc(
    json_path: Path, guideline: str, guideline_short: str,
) -> DocTree:
    """从 MinerU JSON 建树。"""
    p = Path(json_path)
    return _build(
        _stream_json(p),
        doc=p.stem, guideline=guideline, guideline_short=guideline_short, source="json",
    )


def from_markdown(
    md_path: Path, guideline: str, guideline_short: str,
) -> DocTree:
    """从 MinerU Markdown 建树。"""
    p = Path(md_path)
    return _build(
        _stream_markdown(p),
        doc=p.stem, guideline=guideline, guideline_short=guideline_short, source="markdown",
    )


def from_source(
    path: Path, guideline: str, guideline_short: str,
) -> DocTree:
    """按扩展名自动选择解析方式。"""
    p = Path(path)
    if p.suffix.lower() == ".json":
        return from_doc(p, guideline, guideline_short)
    if p.suffix.lower() in {".md", ".markdown"}:
        return from_markdown(p, guideline, guideline_short)
    raise ValueError(f"不支持的文档类型：{p}")
