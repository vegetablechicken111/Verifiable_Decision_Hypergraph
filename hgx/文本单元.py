# -*- coding: utf-8 -*-
"""第一阶段的前置工作：把整本指南切成两类可抽取单元。

为什么需要它
------------
旧流程只从 Markdown 的推荐表格里取数，660 条推荐只覆盖了全书约 16.5% 的
字符，剩下 83.5% 的自然语言（背景、机制、定义、证据讨论、亚组说明）从来
没有进入抽取。这个模块负责把那 83.5% 也变成可抽取的输入。

两类单元
--------
**局部单元（local）**：来自 MinerU JSON 的 ``para_blocks``，逐块抽取。
每个块是版面上一个完整的语义单元（一个标题、一段正文、一个列表），
带页码和块编号，所以抽出来的知识能精确回溯到"第几页第几块"。
相邻小块会合并到目标长度，避免把一句话拆得太碎。

**全局单元（global）**：来自 Markdown，按一级/二级标题切章节，整章作为一个
单元。章节通常只有几条到十几条推荐，既完整又不会长到让模型"忽略中间"。
超长章节会滑窗切分并保留重叠。

为什么两路都要
--------------
局部单元看得细、能溯源，但看不到论证脉络；全局单元看得全、能理解"这一节
在讲什么任务"，但定位粗。两路并行抽取，随后在融合阶段互相印证。

没有独立命令；它在 extract 阶段被调用：

    python main.py extract --source all
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import 配置 as config

# 局部单元的合并目标长度（字符）。约三千字，够放下一个小节的完整论证，
# 又不会长到让模型把注意力分散到无关段落。
LOCAL_TARGET_CHARS = 3000

# 全局单元的目标长度：相邻小节先合并到这个量级，再判断是否需要滑窗。
GLOBAL_TARGET_CHARS = 9000

# 全局单元超过这个长度就滑窗切分。一万六千字符约等于好几节，是"整章视角"的粒度。
GLOBAL_MAX_CHARS = 16000

# 窗口重叠约 10%，保证跨窗口的论证不会被切断。
GLOBAL_OVERLAP_CHARS = 1600

# 这些章节不产生临床规则，跳过可以省掉大量模型调用。
# 注意 ``TOP 10 TAKE-HOME MESSAGES`` 这类摘要不算噪声，保留。
NOISE_SECTION_RE = re.compile(
    r"table of contents|^references?\b|^appendix|^supplement|"
    r"disclosure|abbreviation|^preamble|methodology|evidence review|"
    r"writing committee|^reviewer|peer review|author relationship|"
    r"^acronyms?\b|^glossary\b",
    re.I,
)

# 推荐强度/证据等级的对照表标题。这些标题后面紧跟的就是表格，
# 表格本体已经由表格路处理；如果把它们留在局部单元里，只会产生大量
# “只有一行标题”的碎片，实测占短单元的近三分之一。
STRENGTH_TABLE_RE = re.compile(
    r"^(CLASS\s+[123]|LEVEL\s+[ABC]|Suggested phrases|"
    r"Applying (the )?Class of Recommendation|COR\s*$|LOE\s*$)",
    re.I,
)

# 这些块类型不进局部抽取：
# table 已经由推荐表解析专门处理；ref_text 是参考文献列表，基本是噪声；
# image/chart 没有可读正文（图注会作为独立 text 块保留）。
SKIP_BLOCK_TYPES = {"image", "chart", "ref_text"}

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+([A-Z][^\n]{2,120})$")
TABLE_RE = re.compile(r"<table>(.*?)</table>", re.S)
CELL_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S)


@dataclass
class Unit:
    """一个可抽取的文本单元。"""

    uid: str
    kind: str  # local | global
    guideline: str
    guideline_short: str
    section: str
    text: str
    char_start: int = -1
    char_end: int = -1
    page: int = -1
    block_ids: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class UnitGroup:
    """若干个连续局部单元组成的一个"全局窗口"。

    新架构里全局文本不再单独切分，而是由 8 个相邻局部单元拼接而成。
    这样全局窗口和局部单元是一一对应的包含关系：全局抽完以后可以精确地
    说"这 8 个块里漏了哪条规则"，而不是拿两段对不上的文本互相猜。
    """

    gid: str
    guideline: str
    guideline_short: str
    section: str
    local_units: list[Unit]
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def uids(self) -> list[str]:
        return [u.uid for u in self.local_units]

    def to_dict(self) -> dict:
        return {
            "gid": self.gid,
            "guideline": self.guideline,
            "guideline_short": self.guideline_short,
            "section": self.section,
            "uids": self.uids,
            "char_count": len(self.text),
            "meta": self.meta,
        }


# --------------------------------------------------------------------------- #
# JSON 侧：块级局部单元
# --------------------------------------------------------------------------- #
def _span_text(span: dict) -> str:
    return str(span.get("content") or "")


def _block_text(block: dict) -> str:
    """从 title/text/list 块里取出纯文本。"""
    parts: list[str] = []
    for line in block.get("lines") or []:
        for span in line.get("spans") or []:
            parts.append(_span_text(span))
    # list 等块的内容可能放在子 blocks 里
    for sub in block.get("blocks") or []:
        for line in sub.get("lines") or []:
            for span in line.get("spans") or []:
                parts.append(_span_text(span))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _block_table_html(block: dict) -> str:
    """把 table 块的 HTML 抽出来，供融合阶段对照。"""
    for sub in block.get("blocks") or []:
        for line in sub.get("lines") or []:
            for span in line.get("spans") or []:
                html = span.get("html")
                if html:
                    return str(html)
    return ""


def _is_heading(text: str, block_type: str) -> bool:
    """判断一个块是不是**一级**章节标题（决定局部单元在哪里断开）。

    只在一级标题处断开，二级及更深的标题当作普通文本累加。原因是指南里
    小标题非常密集（几乎每个推荐表格前都有一个），如果每个都断开，局部单元
    会被切成一两百字的小碎片，反而看不到完整论证；实测中位数会从 2500 掉到 1300。

    判定规则：

    * ``5. Treatment`` → 一级标题，断开；
    * ``4.1. Risk`` / ``4.1 Risk`` → 多级编号（编号后面还是数字），不断开；
    * 无编号但被 MinerU 标成 title 的短块（如 ``Abstract``）→ 断开；
    * ``24 h`` / ``1999 年`` 这类数值表达 → 不是标题。
    """
    if not text or len(text) > 160:
        return False
    # 句子结尾有标点的，基本是正文列表项（"1. Patients with AF ... ."），不是标题。
    if text.rstrip().endswith((".", "。", ",", "，", ";", "；", ":")):
        return False

    m = re.match(r"^([1-9]\d?)[\.\s]\s*(.+)$", text)
    if m:
        rest = m.group(2).strip()
        if not rest:
            return False
        # 编号后面还是数字，说明是 4.1 这种多级编号，不是一级章节
        if rest[0].isdigit():
            return False
        # 数值/时间表达不是标题
        if rest[:1] in "年月日hHmM":
            return False
        # 不是 MinerU 标出来的 title，就要求短；否则容易把正文列表项误判成标题。
        if block_type != "title" and len(text) > 80:
            return False
        return True

    if block_type == "title" and len(text) <= 60:
        return True
    return False


def build_local_units(
    json_path: Path,
    guideline: str,
    guideline_short: str,
    *,
    mode: str | None = None,
    source: str | None = None,
) -> list[Unit]:
    """从 MinerU 文档构造局部单元。

    两种模式，默认 ``legacy``，旧行为一个字节都不变：

    * ``legacy``：按页遍历 ``para_blocks``，把相邻正文块合并到目标长度，
      遇到标题就更新 ``section``。块边界由字数决定。
    * ``章节树``：先建章节树，只在**节/小节边界**切块（见 ``章节树.py`` / ``章节切分.py``）。
      块边界由结构决定，字数只做上下界兜底。

    ``source`` 只在 ``章节树`` 模式下有意义：``auto``（默认，JSON 优先、缺失时用
    Markdown）/ ``json`` / ``markdown``。
    """
    mode = mode or getattr(config, "CHUNK_MODE", "legacy")
    if mode == "章节树":
        return build_local_units_章节树(
            json_path, guideline, guideline_short, source=source,
        )

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    pages = data.get("pdf_info") or []

    units: list[Unit] = []
    counter = 0

    buf: list[str] = []
    buf_len = 0
    buf_page = -1
    buf_blocks: list[str] = []
    buf_section = ""
    section = ""

    def flush() -> None:
        nonlocal buf, buf_len, buf_page, buf_blocks, counter
        text = re.sub(r"\s+", " ", " ".join(buf)).strip()
        if len(text) >= 60:  # 太短的碎片没有抽取价值
            counter += 1
            units.append(
                Unit(
                    uid=f"L-{counter:05d}",
                    kind="local",
                    guideline=guideline,
                    guideline_short=guideline_short,
                    section=buf_section,
                    text=text,
                    page=buf_page,
                    block_ids=list(buf_blocks),
                    meta={"char_count": len(text)},
                )
            )
        buf, buf_len, buf_page, buf_blocks = [], 0, -1, []

    for page in pages:
        page_idx = int(page.get("page_idx") or 0)
        for block in page.get("para_blocks") or []:
            btype = block.get("type")
            if btype in SKIP_BLOCK_TYPES:
                continue
            if btype == "table":
                # 表格正文由推荐表解析专门处理，这里只切章节，不并入正文。
                continue

            text = _block_text(block)
            if not text:
                continue

            block_id = str(block.get("index") or "")

            # 推荐强度对照表的标题：表格本体已被表格路处理，这里直接跳过，
            # 否则会留下大量只有一行标题的碎片单元。
            if STRENGTH_TABLE_RE.match(text):
                continue

            if _is_heading(text, str(btype)):
                # 标题只作为分隔标记，不强制断开缓冲区。
                # 指南一级标题非常密集（几乎每页都有），逐个断开会把单元切成
                # 一两百字的碎片；保留标题文本能让模型知道自己读到了哪个小节。
                section = text
                if not buf:
                    buf_section = section
                    buf_page = page_idx
                buf.append(f"【{text}】")
                buf_len += len(text)
                buf_blocks.append(block_id)
                if buf_len >= LOCAL_TARGET_CHARS:
                    flush()
                continue

            if not buf:
                buf_section = section
                buf_page = page_idx

            buf.append(text)
            buf_len += len(text)
            buf_blocks.append(block_id)

            if buf_len >= LOCAL_TARGET_CHARS:
                flush()

    flush()
    return units


# --------------------------------------------------------------------------- #
# 树对齐模式：局部单元按章节树切
# --------------------------------------------------------------------------- #
def _doc_key(path: Path) -> str:
    """把 MinerU 的文件名压成一个可比的键，用来配对 JSON 和 Markdown。

    ``MinerU_2023Atrial_Fibrillation__20260701123344.json`` 和
    ``MinerU_markdown_2023Atrial_Fibrillation_2072297612720832512.md``
    其实是同一份文档的两种导出，但文件名里的流水号不同。把前缀和尾部流水号
    去掉、统一小写并只保留字母数字以后，两者都变成 ``2023atrialfibrillation``。
    """
    stem = path.stem
    stem = re.sub(r"^mineru[_-]?(markdown[_-]?)?", "", stem, flags=re.I)
    stem = re.sub(r"[_\-]+\d{6,}$", "", stem)
    return re.sub(r"[^a-z0-9]+", "", stem.lower())


def _pick_source_doc(
    folder: Path, mode_source: str,
) -> list[tuple[Path, str]]:
    """列出某本指南下要切分的文档，返回 ``[(路径, 数据源), ...]``。

    配对规则：同名的 JSON 和 Markdown 只取一份（JSON 优先，因为带页码和块类型）；
    落单的 Markdown 也会被切——这就是「不能漏 Markdown」的落点。
    """
    json_by_key: dict[str, Path] = {}
    md_by_key: dict[str, Path] = {}
    for p in sorted(folder.glob("*.json")):
        json_by_key[_doc_key(p)] = p
    for p in sorted(folder.glob("MinerU_markdown_*.md")):
        md_by_key[_doc_key(p)] = p

    out: list[tuple[Path, str]] = []
    for key in sorted(set(json_by_key) | set(md_by_key)):
        jp = json_by_key.get(key)
        mp = md_by_key.get(key)
        if mode_source == "markdown":
            if mp is not None:
                out.append((mp, "markdown"))
            continue
        if jp is not None:
            out.append((jp, "json"))
        elif mode_source in {"auto", "markdown"} and mp is not None:
            out.append((mp, "markdown"))
    return out


def _legacy_section(章节树, 章节切分) -> str:
    """复刻旧切法的 ``section`` 值：落块前最后一个标题文本。

    为什么需要：``section`` 会流进 ``edge.section`` → ``section_key`` →
    ``上下文`` / ``fusion`` / Neo4j。树模式想换成真实章节名，但这属于
    「切换下游口径」，必须单独开关（``SECTION_SOURCE=章节树``）。
    在开关打开之前，这里尽量还原旧值，保证 A/B 只差切分、不差下游分组。
    """
    for i in reversed(章节切分.block_idx):
        if str(章节树.block_kind.get(i, "text")).startswith("title"):
            return 章节树.block_text.get(i, 章节切分.section)
    return 章节切分.section


def build_local_units_章节树(
    json_path: Path,
    guideline: str,
    guideline_short: str,
    *,
    source: str | None = None,
) -> list[Unit]:
    """按章节树切局部单元（``mode=章节树`` 时由 ``build_local_units`` 调用）。

    与旧切法的三点区别：

    1. 块的边界落在节/小节上，不落在句子中间；
    2. 块内块序号连续，所以 ``quote`` 能逐字回到原文；
    3. 每条单元额外带 ``meta.chapter`` / ``meta.section_path``，
       供分组、prompt 上下文和溯源使用（``build.py`` 不读这些字段）。
    """
    from . import 章节切分 as 章节切分_mod, 章节树 as 章节树_mod

    path = Path(json_path)
    source = (source or getattr(config, "CHUNK_SOURCE", "auto") or "auto").lower()
    if source not in {"auto", "json", "markdown"}:
        source = "auto"

    if source == "markdown":
        章节树 = 章节树_mod.from_markdown(path, guideline, guideline_short)
    else:
        章节树 = 章节树_mod.from_source(path, guideline, guideline_short)

    章节切分s = 章节切分_mod.章节切分_local(章节树)
    section_mode = getattr(config, "SECTION_SOURCE", "legacy")
    out: list[Unit] = []
    for k, c in enumerate(章节切分s, 1):
        text = 章节树.text_of(c.block_idx)
        if len(text) < 60:      # 太短的碎片没有抽取价值，与旧切法保持一致
            continue
        section = c.section if section_mode == "章节树" else _legacy_section(章节树, c)
        out.append(
            Unit(
                uid=f"L-{k:05d}",
                kind="local",
                guideline=guideline,
                guideline_short=guideline_short,
                section=section,
                text=text,
                page=c.page,
                block_ids=[str(i) for i in c.block_idx],
                meta={
                    "char_count": len(text),
                    "document": 章节树.doc,
                    # ↓ 新增字段，全部只进 meta，build 不读
                    "chapter": c.chapter,
                    "section_path": c.path,
                    "章节切分_mode": "章节树",
                    "章节切分_source": 章节树.source,
                    "章节树_node": c.section,
                    "merged_children": c.meta.get("merged_children", 0),
                },
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Markdown 侧：章节级全局单元
# --------------------------------------------------------------------------- #
def _table_to_text(html: str) -> str:
    """把 HTML 表格压成用 ``|`` 分隔的纯文本。

    全局单元要覆盖整章，如果直接塞 HTML，模型要花注意力解析标签；
    压成 ``单元格 | 单元格`` 更省 token，也保留行列语义。
    """
    lines: list[str] = []
    for row in re.findall(r"<tr>(.*?)</tr>", html, re.S):
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in CELL_RE.findall(row)]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _md_clean(text: str) -> str:
    """把 Markdown 章节正文清洗成适合喂模型的纯文本。"""
    # 表格替换成纯文本行
    text = TABLE_RE.sub(lambda m: "\n" + _table_to_text(m.group(1)) + "\n", text)
    # 图片链接换成占位词，避免 CDN URL 占 token
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "[图]", text)
    # 公式标记清理
    text = re.sub(r"<eq>(.*?)</eq>", lambda m: re.sub(r"[\^_{}$\\]", "", m.group(1)), text, flags=re.S)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\u00a0", " ")
    # 压缩多余空行，但保留段落分隔
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_by_heading(md: str) -> list[tuple[str, str, int, int]]:
    """按一级/二级标题切 Markdown，返回 ``(标题, 正文, 起, 止)``。

    三级及更深的标题不切分，留在父级正文里。
    """
    lines = md.splitlines()
    line_starts = [0]
    for ln in lines:
        line_starts.append(line_starts[-1] + len(ln) + 1)

    sections: list[tuple[str, str, int, int]] = []
    current_title = "前言与指南说明"
    current_start = 0
    current_lines: list[str] = []

    def close(end_offset: int) -> None:
        body = "\n".join(current_lines).strip()
        sections.append((current_title, body, current_start, end_offset))

    for i, raw in enumerate(lines):
        m = HEADING_RE.match(raw.strip())
        if not m:
            current_lines.append(raw)
            continue
        level = len(m.group(1))
        title = m.group(2).strip()
        # 只按一级、二级标题切分
        if level > 2:
            current_lines.append(raw)
            continue
        # 跳过明显的表格标题行（"TABLE 3 ..."）
        if title.lower().startswith("table"):
            current_lines.append(raw)
            continue
        close(line_starts[i])
        current_title = title
        current_start = line_starts[i]
        current_lines = []

    close(len(md))
    return [s for s in sections if s[1].strip()]


def _window(text: str, max_chars: int, overlap: int) -> list[tuple[str, int, int]]:
    """把超长章节滑窗切分，返回 ``(片段, 相对起, 相对止)``。

    优先在段落边界（空行）处断开，找不到再按字符硬切，保证不把句子切碎太多。
    """
    if len(text) <= max_chars:
        return [(text, 0, len(text))]

    out: list[tuple[str, int, int]] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            # 尽量在段落或句号处断开
            cut = text.rfind("\n\n", start + max_chars // 2, end)
            if cut < 0:
                cut = text.rfind("。", start + max_chars // 2, end)
            if cut < 0:
                cut = text.rfind(". ", start + max_chars // 2, end)
            if cut > start:
                end = cut + 1
        out.append((text[start:end], start, end))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


def build_global_units(md_path: Path, guideline: str, guideline_short: str) -> list[Unit]:
    """从 Markdown 构造章节级全局单元。

    流程：按一级/二级标题切章 → 丢掉目录/参考文献/披露声明这类噪声章节 →
    把相邻小章节合并到目标长度 → 仍然超长的再做滑窗。

    为什么要合并：原始章节切出来有 1300 多个碎片，每个碎片调一次模型
    要跑十几个小时；合并到 3000 字符左右后单元数大幅下降，而且相邻小节
    本来就属于同一个论证链，合在一起反而更容易理解。
    """
    md = Path(md_path).read_text(encoding="utf-8", errors="replace")
    units: list[Unit] = []
    counter = 0

    sections = [
        (title, _md_clean(body), start, end)
        for title, body, start, end in _split_by_heading(md)
        if not NOISE_SECTION_RE.search(title)
    ]

    # 合并相邻小章节，减少调用次数。
    merged: list[tuple[str, str, int, int]] = []
    buf_parts: list[str] = []
    buf_title = ""
    buf_start = 0
    buf_end = 0
    buf_len = 0
    for title, body, start, end in sections:
        if len(body) < 120:
            continue
        piece = f"## {title}\n{body}"
        if not buf_parts:
            buf_title, buf_start = title, start
        buf_parts.append(piece)
        buf_end = end
        buf_len += len(piece)
        if buf_len >= GLOBAL_TARGET_CHARS:
            merged.append((buf_title, "\n\n".join(buf_parts), buf_start, buf_end))
            buf_parts, buf_len = [], 0
    if buf_parts:
        merged.append((buf_title, "\n\n".join(buf_parts), buf_start, buf_end))

    for title, body, start, _end in merged:
        for 章节切分, cs, ce in _window(body, GLOBAL_MAX_CHARS, GLOBAL_OVERLAP_CHARS):
            counter += 1
            units.append(
                Unit(
                    uid=f"G-{counter:05d}",
                    kind="global",
                    guideline=guideline,
                    guideline_short=guideline_short,
                    section=title,
                    text=章节切分,
                    char_start=start + cs,
                    char_end=start + ce,
                    meta={"char_count": len(章节切分), "section_title": title},
                )
            )
    return units


# --------------------------------------------------------------------------- #
# 全局窗口：8 个连续局部单元拼一个
# --------------------------------------------------------------------------- #
GROUP_SIZE = 8


def build_groups(
    local_units: list[Unit],
    size: int = GROUP_SIZE,
    max_chars: int = 48000,
    min_units_before_split: int | None = None,
) -> list[UnitGroup]:
    """把局部单元拼成全局窗口（审计窗口）。

    章节树模式下：一个小章节 = 局部块，一个大章节 = 一个全局审计块。
    legacy 模式下才回退到按 size 个局部块拼窗口。

    这里有三条规则，优先级从硬到软：

    1. **不跨书**（旧行为，硬约束）；
    2. **块数不超过 ``size``、字符数不超过 ``max_chars``**（硬约束）；
    3. **尽量不把一个章拆到两个窗口**（软约束）：
       走到章边界时，如果当前窗口已经攒够 ``min_units_before_split`` 个单元
       （默认就是 ``size``，也就是「攒满才落盘」），就落盘；否则让这一章把
       下一章「带上来」。

    第 3 条为什么用软约束而不是「一章一个窗口」：实测一章一个窗口会把窗口数从
    54 涨到 110（章平均只有 2–3 个单元），等于把审计阶段的模型调用翻倍。四档
    实测对比（264 个局部块）：

    | min_units | 窗口数 | 含多章的窗口 | 被拆开的章 |
    |---|---|---|---|
    | 1（一章一窗） | 110 | 0 | 17 |
    | 4 | 61 | 40 | 34 |
    | 8（默认） | 48 | 28 | 25 |

    取默认值 8：窗口数与旧行为（54）同量级，审计成本不倒退。

    没有 ``meta.chapter`` 时（legacy 模式），全书只有一个章标签，第 3 条永不触发，
    行为与旧版逐字节一致。

    ``config.MERGE_TINY_GROUPS`` 打开时，一本书最后一个不足 3 个单元的小窗口会
    并进上一窗口（仍受 ``max_chars`` 限制）。
    """
    groups: list[UnitGroup] = []
    counter = 0

    # 章节树模式：局部块按“顶层大章节”归组，一个大章节 = 一个全局审计块。
    # 子节（5.2 / 8.3.2）并回顶层章；前置页/脚注等非章节内容归为每本书的 front 组。
    if any(str(u.meta.get("chapter") or "") for u in local_units):
        import re as _re

        def _top_chapter(ch: str) -> str:
            s = (ch or "").strip()
            m = _re.match(r"^(\d+)(?:\.\d+)*", s)
            if m:
                return m.group(1)
            return "_front"

        by_chapter: dict[tuple[str, str], list[Unit]] = {}
        for u in local_units:
            ch = str(u.meta.get("chapter") or u.section or "")
            by_chapter.setdefault((u.guideline_short, _top_chapter(ch)), []).append(u)

        def _add_chapter(units: list[Unit]) -> UnitGroup:
            nonlocal counter
            counter += 1
            parts = [
                f"=== BLOCK {u.uid} [page {u.page if u.page >= 0 else '-'}] ===\n{u.text}"
                for u in units
            ]
            chapters = []
            for u in units:
                ch = str(u.meta.get("chapter") or "")
                if ch and ch not in chapters:
                    chapters.append(ch)
            return UnitGroup(
                gid=f"G-{counter:04d}",
                guideline=units[0].guideline,
                guideline_short=units[0].guideline_short,
                section=units[0].section,
                local_units=units,
                text="\n\n".join(parts),
                meta={
                    "char_count": sum(len(u.text) for u in units),
                    "block_count": len(units),
                    "chapter": chapters[0] if len(chapters) == 1 else "",
                    "chapters": chapters,
                },
            )

        return [_add_chapter(us) for _, us in by_chapter.items()]

    merge_tiny = bool(getattr(config, "MERGE_TINY_GROUPS", False))
    min_units = size if min_units_before_split is None else max(1, min_units_before_split)

    by_book: dict[str, list[Unit]] = defaultdict(list)
    for u in local_units:
        by_book[u.guideline_short].append(u)

    def add_group(章节切分: list[Unit]) -> UnitGroup:
        nonlocal counter
        counter += 1
        parts = [
            f"=== BLOCK {u.uid} [page {u.page if u.page >= 0 else '-'}] ===\n{u.text}"
            for u in 章节切分
        ]
        chapters: list[str] = []
        for u in 章节切分:
            ch = str(u.meta.get("chapter") or "")
            if ch and ch not in chapters:
                chapters.append(ch)
        return UnitGroup(
            gid=f"G-{counter:04d}",
            guideline=章节切分[0].guideline,
            guideline_short=章节切分[0].guideline_short,
            section=章节切分[0].section,
            local_units=章节切分,
            text="\n\n".join(parts),
            meta={
                "char_count": sum(len(u.text) for u in 章节切分),
                "block_count": len(章节切分),
                "chapter": chapters[0] if len(chapters) == 1 else "",
                "chapters": chapters,
            },
        )

    for book in sorted(by_book):
        buf: list[Unit] = []
        buf_chars = 0
        buf_chapter = ""
        for u in by_book[book]:
            chapter = str(u.meta.get("chapter") or "")
            if buf:
                crossed = chapter != buf_chapter
                if crossed and (len(buf) >= min_units or buf_chars >= max_chars // 2):
                    groups.append(add_group(buf))
                    buf, buf_chars = [], 0
                elif len(buf) >= size or buf_chars + len(u.text) > max_chars:
                    groups.append(add_group(buf))
                    buf, buf_chars = [], 0
            if not buf:
                buf_chapter = chapter
            buf.append(u)
            buf_chars += len(u.text)
        if not buf:
            continue
        if merge_tiny and len(buf) < 3 and groups:
            prev = groups[-1]
            if (prev.guideline_short == buf[0].guideline_short
                    and prev.meta.get("char_count", 0) + buf_chars <= max_chars):
                extra = "\n\n".join(
                    f"=== BLOCK {u.uid} [page {u.page if u.page >= 0 else '-'}] ===\n{u.text}"
                    for u in buf
                )
                prev.local_units.extend(buf)
                prev.text += "\n\n" + extra
                prev.meta["block_count"] += len(buf)
                prev.meta["char_count"] += buf_chars
                prev.meta["chapter"] = ""
                merged = list(prev.meta.get("chapters") or [])
                for ch in (u.meta.get("chapter") for u in buf):
                    if ch and ch not in merged:
                        merged.append(ch)
                prev.meta["chapters"] = merged
                continue
        groups.append(add_group(buf))
    return groups


# --------------------------------------------------------------------------- #
# 汇总与落盘
# --------------------------------------------------------------------------- #
def build_all(
    limit_docs: int | None = None,
    *,
    mode: str | None = None,
    source: str | None = None,
) -> tuple[list[Unit], list[Unit], dict]:
    """为所有指南构造局部单元和全局单元，返回 ``(local, global, stats)``。

    ``mode=章节树`` 时局部单元按章节树切；每份文档优先用 MinerU JSON，
    落单的 Markdown 也会被切（不会因为「只有 Markdown」就漏掉一篇文档）。
    """
    mode = mode or getattr(config, "CHUNK_MODE", "legacy")
    source = (source or getattr(config, "CHUNK_SOURCE", "auto") or "auto").lower()

    locals_: list[Unit] = []
    globals_: list[Unit] = []
    stats: dict = {
        "documents": [], "local_units": 0, "global_units": 0,
        "章节切分_mode": mode, "章节切分_source": source,
    }

    from .指南解析 import GUIDELINE_META

    json_files = sorted(config.PARSED_DIR.glob("*/*.json"))
    md_files = sorted(config.PARSED_DIR.glob("*/MinerU_markdown_*.md"))

    # 按指南目录配对 JSON 和 Markdown
    json_by_doc: dict[str, list[Path]] = {}
    for p in json_files:
        json_by_doc.setdefault(p.parent.name, []).append(p)

    md_by_doc: dict[str, list[Path]] = {}
    for p in md_files:
        md_by_doc.setdefault(p.parent.name, []).append(p)

    docs = sorted(set(json_by_doc) | set(md_by_doc))
    if limit_docs:
        docs = docs[:limit_docs]

    # 单元编号必须**跨文档全局唯一**。
    # build_local_units / build_global_units 各自从 00001 开始计数，而一个文件夹
    # 可能有多个文档（CAD 就有慢性冠脉 + 急性冠脉两本），直接拼接会让 L-00004
    # 这类编号出现 4~5 次，抽出来的超边 ID 也会重复，最终 Neo4j 的 MERGE 把
    # 节点合并掉——这就是“CSV 1841 条、库里只有 1763 条”的原因。
    local_counter = 0
    global_counter = 0

    for folder in docs:
        meta = GUIDELINE_META.get(folder, {"short": folder[:3].upper(), "title": folder})
        short = meta["short"]
        folder_path = config.PARSED_DIR / folder

        # 一个文件夹可能有多个文档（CAD 有慢性冠脉 + 急性冠脉）
        if mode == "章节树":
            picked = _pick_source_doc(folder_path, source)
        else:
            picked = [(p, "json") for p in json_by_doc.get(folder, [])]

        for doc_path, doc_source in picked:
            doc_name = doc_path.stem
            units = build_local_units(
                doc_path, folder, short, mode=mode, source=doc_source,
            )
            for u in units:
                local_counter += 1
                u.uid = f"L-{local_counter:05d}"
                u.meta["document"] = doc_name
            locals_.extend(units)
            stats["documents"].append({
                "folder": folder, "doc": doc_name, "source": doc_source,
                "units": len(units),
                "chars": sum(len(u.text) for u in units),
            })

        for mp in md_by_doc.get(folder, []):
            doc_name = mp.stem
            units = build_global_units(mp, folder, short)
            for u in units:
                global_counter += 1
                u.uid = f"G-{global_counter:05d}"
                u.meta["document"] = doc_name
            globals_.extend(units)
            stats["documents"].append({
                "folder": folder, "doc": doc_name, "source": "markdown",
                "units": len(units),
            })

    stats["local_units"] = len(locals_)
    stats["global_units"] = len(globals_)
    stats["local_chars"] = sum(len(u.text) for u in locals_)
    stats["global_chars"] = sum(len(u.text) for u in globals_)
    return locals_, globals_, stats


def params_fingerprint(mode: str | None = None, source: str | None = None) -> str:
    """切分参数的指纹。

    单元文件里记下这个指纹，下次加载时比对；参数变了就自动重建，
    免得改了粒度却还在用旧切片。

    指纹里必须带 ``mode``：legacy 和 章节树 切出来的单元完全不同，如果只比字数参数，
    切回 章节树 时会误用旧的 legacy 单元文件。
    """
    mode = mode or getattr(config, "CHUNK_MODE", "legacy")
    source = (source or getattr(config, "CHUNK_SOURCE", "auto") or "auto").lower()
    if mode == "章节树":
        from . import 章节切分 as 章节切分_mod
        return (
            f"mode=章节树;source={source};"
            f"lmin={章节切分_mod.LOCAL_MIN_CHARS};lmax={章节切分_mod.LOCAL_MAX_CHARS};"
            f"section={getattr(config, 'SECTION_SOURCE', 'legacy')};"
            f"dupe={_章节树_duplicate_window()}"
        )
    return (
        f"local={LOCAL_TARGET_CHARS};"
        f"gtarget={GLOBAL_TARGET_CHARS};"
        f"gmax={GLOBAL_MAX_CHARS};"
        f"goverlap={GLOBAL_OVERLAP_CHARS}"
    )


def _章节树_duplicate_window() -> int:
    from . import 章节树 as 章节树_mod
    return 章节树_mod.DUPLICATE_WINDOW


def units_are_current(path: Path, mode: str | None = None, source: str | None = None) -> bool:
    """判断已存在的单元文件是否与当前切分参数一致。"""
    if not Path(path).exists():
        return False
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return data.get("params") == params_fingerprint(mode, source)


def save_windows(
    local_units: list[Unit],
    path: Path | None = None,
    size: int = GROUP_SIZE,
    mode: str | None = None,
    source: str | None = None,
) -> Path:
    """把「8 个局部单元拼成的全局窗口」写到磁盘，供两个对照基线读取。

    为什么单独导出这个文件：CPGPrompt 和 NICE2ASP 原本只读
    ``data/recommendations.json``（只有表格推荐，约占全文 16.5%），
    和本项目“读全文”的口径不一致，对比不公平。导出统一窗口后，
    三个项目的输入覆盖范围就对齐了。
    """
    path = path or (config.DATA_DIR / "global_windows.json")
    groups = build_groups(local_units, size)
    payload = {
        "params": params_fingerprint(mode, source),
        "group_size": size,
        "count": len(groups),
        "windows": [
            {
                "gid": g.gid,
                "book": g.guideline_short,
                "guideline": g.guideline,
                "section": g.section,
                "uids": g.uids,
                "text": g.text,
                "char_count": g.meta.get("char_count", len(g.text)),
                "block_count": g.meta.get("block_count", len(g.local_units)),
            }
            for g in groups
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_windows(path: Path | None = None) -> list[dict]:
    """读取全局窗口文件。"""
    path = path or (config.DATA_DIR / "global_windows.json")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("windows", [])


def save_units(
    local: list[Unit],
    glob: list[Unit],
    stats: dict,
    *,
    local_path: Path | None = None,
    global_path: Path | None = None,
    mode: str | None = None,
    source: str | None = None,
) -> tuple[Path, Path]:
    """把两路单元分别写到磁盘。

    默认仍写 ``data/local_units.json`` / ``data/global_units.json``；
    树模式由调用方（``cli``）传 ``local_path=config.LOCAL_UNITS_TREE_JSON``，
    旧文件不会被覆盖，随时可以回退或做 A/B。
    """
    p1 = local_path or (config.DATA_DIR / "local_units.json")
    p2 = global_path or (config.DATA_DIR / "global_units.json")
    p1.parent.mkdir(parents=True, exist_ok=True)
    params = params_fingerprint(mode, source)
    p1.write_text(
        json.dumps(
            {"count": len(local), "params": params, "stats": stats,
             "units": [u.to_dict() for u in local]},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    p2.write_text(
        json.dumps(
            {"count": len(glob), "params": params, "stats": stats,
             "units": [u.to_dict() for u in glob]},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    return p1, p2


def load_units(path: Path) -> list[Unit]:
    """读取单元文件。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Unit(**u) for u in data.get("units", [])]
