# -*- coding: utf-8 -*-
"""第一阶段：把 MinerU 转出的 Markdown 解析成结构化推荐记录。

AHA/ACC 指南把每条推荐放在一个 HTML 表格里：

    <table>
      <tr><td colspan="3">Recommendations for <section> ...</td></tr>
      <tr><td>COR</td><td>LOE</td><td>RECOMMENDATIONS</td></tr>
      <tr><td>1</td><td>A</td><td>1. Patients with ... should ...</td></tr>
    </table>

这个表格是后续所有阶段锚点：它提供了稳定的文本单位、COR/LOE 证据等级和章节标题。
本模块还记录表格在原文中的位置，后面就可以把大模型给出的引文回查到原文。

命令行用法：

    python main.py parse
    python -m hgx.parse_guidelines

两种写法等价，结果都写入 ``data/recommendations.json``。
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config

# 这些正则负责从 Markdown 里“捞”出 HTML 表格、表格行和单元格。
# re.S 让点号可以跨行匹配；CELL_RE 还保留 <td> 的属性，用于识别 colspan 标题行。
TABLE_RE = re.compile(r"<table>(.*?)</table>", re.S)
ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.S)
CELL_RE = re.compile(r"<td([^>]*)>(.*?)</td>", re.S)

# 两种章节标题：Markdown 的 "# xxx"，以及指南正文常见的 "4. Atrial Fibrillation"。
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+([A-Z][^\n]{2,120})$")

GUIDELINE_META = {
    "Atrial_Fibrillation": {
        "short": "AF",
        "title": "2023 ACC/AHA/ACCP/HRS Guideline for the Diagnosis and Management of Atrial Fibrillation",
    },
    "Heart_Failure": {
        "short": "HF",
        "title": "2022 AHA/ACC/HFSA Guideline for the Management of Heart Failure",
    },
    "Hypertension": {
        "short": "HTN",
        "title": "2025 AHA/ACC Guideline for the Prevention, Detection, Evaluation and Management of High Blood Pressure",
    },
    "Coronary_Artery_Disease": {
        "short": "CAD",
        "title": "2023 Chronic Coronary Disease / 2025 Acute Coronary Syndromes Guidelines",
    },
}

COR_VALUES = {"1", "2a", "2b", "3", "3: no benefit", "3: harm", "3:no benefit", "3:harm"}


@dataclass
class Recommendation:
    id: str
    guideline: str
    guideline_short: str
    guideline_title: str
    document: str
    source_file: str
    line: int
    table_index: int
    section: str
    table_title: str
    cor: str
    loe: str
    text: str
    text_raw: str
    support_text: str
    order: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_inline(text: str) -> str:
    """Normalise MinerU inline markup into readable plain text."""
    text = re.sub(r"<eq>(.*?)</eq>", lambda m: _clean_eq(m.group(1)), text, flags=re.S)
    text = re.sub(r"<sup>(.*?)</sup>", "", text, flags=re.S)
    text = re.sub(r"<sub>(.*?)</sub>", lambda m: m.group(1), text, flags=re.S)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clean_eq(expr: str) -> str:
    expr = re.sub(r"\^\{([^{}]*)\}", r"\1", expr)
    expr = re.sub(r"_\{([^{}]*)\}", r"\1", expr)
    expr = expr.replace("$", "").replace("\\", "")
    return expr


def _strip_refs(text: str) -> str:
    """清掉正文里的参考文献编号和开头序号。

    MinerU 对不同指南的脚注标记方式不一样：HF 那本是上标形式 ``^{1,2}``，
    而 AF/CAD/HTN 是直接把编号粘在正文后面，例如 ``... BP monitoring.9-12``。
    后一种以前没有被清掉，结果参考文献数字被一起喂给了大模型，属于噪声。

    这里分四步，从最保守到最宽松，尽量避免误伤正文数字：

    1. 原有规则：去掉上标引用 ``^{1,2}`` 和 ``{^1,2}``；
    2. 句末引用：句号后面只剩一串编号，例如 ``monitoring.9-12``；
    3. 句中引用：``.9-12 `` 后面紧跟一个新句子（大写字母开头）；
    4. 开头的推荐序号，例如 ``3. In adults with ...`` 里的 ``3. ``。

    第 2、3 步都用 ``(?<=[A-Za-z\\)\\]])`` 做前置断言，要求句号前面是字母或
    右括号。这样 ``1.5 mg``、``Table 3.5`` 这类数字小数点不会被误删。
    """
    text = re.sub(r"\^\{[\d,\-\s]+\}", "", text)
    text = re.sub(r"\{\^[\d,\-\s]+\}", "", text)
    # 句末：monitoring.9-12  ->  monitoring.
    text = re.sub(r"(?<=[A-Za-z\)\]])\.\s*\d+(?:\s*[,–-]\s*\d+)*\s*$", ".", text)
    # 句中：monitoring.9-12 In adults  ->  monitoring. In adults
    text = re.sub(r"(?<=[A-Za-z\)\]])\.\s*\d+(?:\s*[,–-]\s*\d+)*(?=\s+[A-Z])", ". ", text)
    # 句号也没有、编号直接粘在字母后：echocardiogram1-4  ->  echocardiogram
    # 只处理“小写字母 + 数字-数字”这种范围写法，避免误伤 CHA2DS2-VASc、
    # SBP130 这类真实数值：它们要么数字夹在字母中间，要么没有连字符。
    text = re.sub(r"(?<=[a-z])\d+\s*[-–]\s*\d+(?=[\s.,;)]|$)", "", text)
    # 两个小数的尾巴：INR 2.0 to 3.0.1  ->  INR 2.0 to 3.0
    # 医学正文里不会出现三段小数，最后一段基本是粘上来的引用编号。
    text = re.sub(r"(?<=\d\.\d)\.\d+\s*$", "", text)
    # 句号后跟脚注星号再跟编号：BP control.*13,18  ->  BP control.
    text = re.sub(r"\.\s*[*†‡]+\s*\d+(?:\s*[,–-]\s*\d+)*\s*$", ".", text)
    # 尾部孤立的脚注星号
    text = re.sub(r"\.\s*[*†‡]+\s*$", ".", text)
    # 开头的序号：3. In adults  ->  In adults
    text = re.sub(r"^\s*\d{1,3}\.\s+", "", text)
    text = re.sub(r"\s*\.\s*$", ".", text)
    return text.strip()


def _section_at(lines: list[str], line_no: int) -> str:
    """Nearest heading above a table, preferring numbered guideline headings."""
    best = ""
    for i in range(min(line_no - 1, len(lines) - 1), max(-1, line_no - 400), -1):
        raw = lines[i].strip()
        if not raw or len(raw) > 160:
            continue
        m = HEADING_RE.match(raw)
        if m:
            title = _clean_inline(m.group(2))
            if title and not title.lower().startswith("table"):
                return title
        m = NUMBERED_HEADING_RE.match(raw)
        if m and not raw.endswith("."):
            return f"{m.group(1)}. {m.group(2)}".strip()
    return best


def _support_text(text: str, table_end: int, limit: int = 2600) -> str:
    """Text right after a recommendation table: the supportive-text paragraph."""
    tail = text[table_end : table_end + limit]
    cut = tail.find("<table>")
    if cut > 0:
        tail = tail[:cut]
    tail = re.sub(r"^#+\s*.*$", "", tail, flags=re.M)
    return _clean_inline(tail)


def parse_document(path: Path) -> list[Recommendation]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    folder = path.parent.name
    meta = GUIDELINE_META.get(folder, {"short": folder[:3].upper(), "title": folder})
    # 先记录每一行开头的字符位置，之后可以用二分查找把字符偏移换算成行号。
    line_starts = [0]
    for ln in lines:
        line_starts.append(line_starts[-1] + len(ln) + 1)

    def line_of(offset: int) -> int:
        lo, hi = 0, len(line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    out: list[Recommendation] = []
    for t_idx, m in enumerate(TABLE_RE.finditer(text)):
        body = m.group(1)
        if "<td>COR</td>" not in body or "<td>LOE</td>" not in body:
            continue
        rows = ROW_RE.findall(body)
        if not rows:
            continue
        # 通常第一行是跨列的表格标题，第二行是 COR/LOE 表头，后面才是数据行。
        title = ""
        first_cells = CELL_RE.findall(rows[0])
        if first_cells and "colspan" in first_cells[0][0]:
            title = _clean_inline(first_cells[0][1])
            title = re.split(r"Referenced studies", title)[0].strip()
        line_no = line_of(m.start())
        section = _section_at(lines, line_no)
        support = _support_text(text, m.end())

        for r in rows:
            cells = CELL_RE.findall(r)
            if len(cells) < 3:
                continue
            cor = _clean_inline(cells[0][1]).lower()
            loe = _clean_inline(cells[1][1])
            body_html = cells[2][1]
            if cor not in COR_VALUES:
                continue
            if not re.fullmatch(r"[ABC](-[A-Z]{1,2})?\*?", loe.strip()):
                continue
            raw_text = _clean_inline(body_html)
            clean = _strip_refs(raw_text)
            if len(clean) < 20:
                continue
            out.append(
                Recommendation(
                    id="",
                    guideline=folder,
                    guideline_short=meta["short"],
                    guideline_title=meta["title"],
                    document=path.stem,
                    source_file=config.display_path(path),
                    line=line_no,
                    table_index=t_idx,
                    section=section,
                    table_title=title,
                    cor=cor.replace(" ", ""),
                    loe=loe.strip(),
                    text=clean,
                    text_raw=raw_text,
                    support_text=support,
                )
            )
    return out


def parse_all() -> list[Recommendation]:
    recs: list[Recommendation] = []
    for path in config.guideline_files():
        recs.extend(parse_document(path))
    # 按指南分组生成稳定编号，例如 AF-R001、HF-R001，编号顺序与文档顺序一致。
    counters: dict[str, int] = {}
    for i, rec in enumerate(recs):
        counters[rec.guideline] = counters.get(rec.guideline, 0) + 1
        rec.order = i
        rec.id = f"{rec.guideline_short}-R{counters[rec.guideline]:03d}"
    return recs


def save(recs: list[Recommendation], path: Path | None = None) -> Path:
    path = path or config.RECOMMENDATIONS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "count": len(recs),
        "by_guideline": _count_by(recs, "guideline"),
        "by_cor": _count_by(recs, "cor"),
        "recommendations": [r.to_dict() for r in recs],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load(path: Path | None = None) -> list[Recommendation]:
    path = path or config.RECOMMENDATIONS_JSON
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Recommendation(**r) for r in data["recommendations"]]


def _count_by(recs: list[Recommendation], attr: str) -> dict:
    out: dict[str, int] = {}
    for r in recs:
        k = getattr(r, attr)
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    recs = parse_all()
    p = save(recs)
    print(f"parsed {len(recs)} recommendations -> {p}")
    for k, v in _count_by(recs, "guideline").items():
        print(f"  {k}: {v}")
