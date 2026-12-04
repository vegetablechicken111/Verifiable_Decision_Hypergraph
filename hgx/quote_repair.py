# -*- coding: utf-8 -*-
"""在构建阶段修复“引文改写导致偏移找不到”的原子。

大模型有时会把原文的 ``with ICH`` 改写成 ``with AF and ICH``，或者把
``may be effective`` 写成 ``may beeffective``。这些原子在原文里其实有对应片段，
只是字面不完全一致，直接按字符串查找会返回 -1，I1 证据闭包就会误判为未锚定。

本模块做一个保守的确定性修复：

* 先按原逻辑尝试精确定位；
* 失败后按“词元顺序 + 模糊词匹配”在原文中找最短窗口；
* 只有窗口不超过 260 个字符、且至少覆盖 80% 的引文词元时才替换；
* 替换后的引文一定是原文的真实子串，并保留原引文到 ``atom.meta``。

它不是语义支持判断，也不能把完全幻觉的引文变成有出处。修复统计会单独报告。
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .extract import locate_quote

TOKEN_RE = re.compile(r"[a-z0-9]+")

# 指南里反复出现的缩写展开写法。左边是模型爱写的“标准全称”，右边是原文真正写的缩写。
# 这属于**确定性回填**：只有引文完整等于左边、且原文里确实出现右边，才替换。
# 它不能处理语义脑补（例如原文根本没提“急性缺血性卒中”却冒出这个引文），那种必须转人工。
EXPANSIONS = {
    "hf with improved ejection fraction": "HFimpEF",
    "hf with preserved ejection fraction": "HFpEF",
    "hf with reduced ejection fraction": "HFrEF",
    "heart failure with improved ejection fraction": "HFimpEF",
    "heart failure with preserved ejection fraction": "HFpEF",
    "heart failure with reduced ejection fraction": "HFrEF",
}


def _expansion_window(text: str, quote: str) -> tuple[int, int] | None:
    """把模型展开的缩写引文回填成原文里的缩写。"""
    key = re.sub(r"\s+", " ", (quote or "").strip().lower()).rstrip(".")
    canonical = EXPANSIONS.get(key)
    if not canonical:
        return None
    idx = (text or "").lower().find(canonical.lower())
    if idx < 0:
        return None
    return idx, idx + len(canonical)


def _tokens(text: str) -> list[tuple[str, int, int]]:
    """把文本切成小写字母/数字词元，并保留它们在原文中的起止位置。"""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer((text or "").lower())]


def _same_token(a: str, b: str) -> bool:
    """判断两个词元是否足够相似，容忍少空格、词形轻微变化。"""
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.78


def _acronym_window(text: str, quote: str) -> tuple[int, int] | None:
    """处理“缩写展开”引文：原文只写 AHRE，引文却写了完整短语。

    例如引文 ``device-detected atrial high-rate episode (AHRE)``，原文只有
    ``device-detected AHRE``。这里尝试用“前缀词 + 括号内缩写”的候选短语匹配。
    """
    m = re.match(r"^(.*?)\s*\(([A-Z]{2,})\)\s*$", (quote or "").strip())
    if not m:
        return None
    prefix_words = m.group(1).split()
    acronym = m.group(2)
    for k in range(1, len(prefix_words) + 1):
        candidate = " ".join(prefix_words[:k] + [acronym])
        idx = text.lower().find(candidate.lower())
        if idx >= 0:
            return idx, idx + len(candidate)
    return None


def _despaced_window(text: str, quote: str, max_chars: int = 260) -> tuple[int, int] | None:
    """忽略所有非字母数字字符后找连续子串，专门处理少空格/连字符的情况。

    例如 ``may be effective`` 与原文 ``may beeffective`` 在去掉空格后完全一致。
    """
    hay_chars: list[str] = []
    hay_pos: list[int] = []
    for i, ch in enumerate(text.lower()):
        if ch.isalnum():
            hay_chars.append(ch)
            hay_pos.append(i)
    needle = "".join(ch.lower() for ch in quote if ch.isalnum())
    if len(needle) < 6 or not hay_chars:
        return None
    hay = "".join(hay_chars)
    idx = hay.find(needle)
    if idx < 0:
        return None
    start = hay_pos[idx]
    end = hay_pos[min(idx + len(needle) - 1, len(hay_pos) - 1)] + 1
    return (start, end) if end - start <= max_chars else None


def best_window(text: str, quote: str, max_chars: int = 400) -> tuple[int, int] | None:
    """在 ``text`` 中找最可能对应 ``quote`` 的最短片段。

    依次尝试：

    1. 已知缩写全称回填（``HF With Improved Ejection Fraction`` → ``HFimpEF``）；
    2. 引文带括号缩写、原文只用缩写（``... (AHRE)`` → ``AHRE``）；
    3. 去掉空格/标点后的连续匹配；
    4. 词元顺序模糊匹配，允许中间插入原文有的词。

    窗口从 260 放宽到 400，是因为推荐表里常有“检查项目列举”这类长插入语，
    引文两端相距 300 多字符但语义是连续的一句话。仍然要求覆盖 80% 词元。
    """
    expansion = _expansion_window(text, quote)
    if expansion is not None:
        return expansion

    acronym = _acronym_window(text, quote)
    if acronym is not None:
        return acronym

    despaced = _despaced_window(text, quote, max_chars)
    if despaced is not None:
        return despaced

    qt = _tokens(quote)
    tt = _tokens(text)
    if not qt or not tt:
        return None

    need = max(1, int(len(qt) * 0.8 + 0.999))
    best: tuple[int, int] | None = None

    for start in range(len(tt)):
        if not _same_token(qt[0][0], tt[start][0]):
            continue
        qi = 1
        last = start
        for j in range(start + 1, len(tt)):
            if qi < len(qt) and _same_token(qt[qi][0], tt[j][0]):
                last = j
                qi += 1
        if qi < need:
            continue
        s, e = tt[start][1], tt[last][2]
        if e - s > max_chars:
            continue
        if best is None or (e - s) < (best[1] - best[0]):
            best = (s, e)
    return best


def repair_edge_quotes(edges) -> dict:
    """就地把可修复的引文换成原文真实子串，返回修复统计。

    只处理带原文的抽取/回退/安全出口超边；接口层超边的 ``citation`` 是人工出处，
    不属于“推荐原文”，不能拿来套用本函数。
    """
    checked = repaired = unresolved = 0
    examples: list[dict] = []

    for e in edges:
        if e.origin == "interface" or not e.text:
            continue
        for atom in list(e.tail) + [e.head]:
            if not atom.quote:
                continue
            checked += 1
            start, end = locate_quote(atom.quote, e.text)
            if start >= 0 and e.text[start:end]:
                # 已经能定位，只补齐偏移，不改引文。
                atom.quote_start, atom.quote_end = start, end
                continue

            window = best_window(e.text, atom.quote)
            if window is None:
                unresolved += 1
                if len(examples) < 12:
                    examples.append({"rule": e.id, "var": atom.var, "quote": atom.quote[:80]})
                continue

            start, end = window
            original = atom.quote
            atom.quote = e.text[start:end]
            atom.quote_start, atom.quote_end = start, end
            atom.meta = dict(atom.meta or {})
            atom.meta["quote_repaired_from"] = original
            repaired += 1

    return {
        "checked": checked,
        "repaired": repaired,
        "unresolved": unresolved,
        "examples_unresolved": examples,
    }
