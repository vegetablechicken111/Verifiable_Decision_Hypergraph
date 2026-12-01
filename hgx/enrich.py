# -*- coding: utf-8 -*-
"""用确定性规则补回大模型漏掉的临床修饰条件。

小模型常把“房颤、年龄大于等于 75、eGFR<30、高出血风险”压成一个 ``af_present``。
本模块用正则从推荐原文里找这些修饰条件，并补成新的前件原子。

这里不是“再猜一遍”，因为每个补出来的原子都带原文引文和字符位置，可以人工回查。
为避免误伤，只在推荐文本开头（默认前 260 个字符，通常是人群描述）里查找，
而且只有当这条规则还没有同名变量时才补。

没有独立命令；它在 build 阶段被调用：

    python main.py build
"""
from __future__ import annotations

import re

from .extract import locate_quote
from .schema import Atom, Hyperedge

# 每条规则是： (匹配原文的正, 标准变量名, 比较运算符, 取值来源, 是否检查否定词)
# value_kind 为 "num" 时从正则捕获组取整数；"group" 时取捕获的文本；
# 其他情况（True、"high" 等）直接把 value_kind 当作取值。
PATTERNS = [
    (r"\bage\s*(?:>=|≥|of at least|over)\s*(\d{1,3})\b", "age", "gte", "num", True),
    (r"\b(\d{1,3})\s*years?\s*(?:of age|old)\b", "age", "gte", "num", True),
    (r"\bLVEF\s*(?:<=|≤|<|of)\s*(\d{1,3})\s*%?", "lvef", "lte", "num", True),
    (r"\bejection fraction\s*(?:<=|≤|<|of)\s*(\d{1,3})\s*%?", "lvef", "lte", "num", True),
    (r"\beGFR\s*(?:<=|≤|<|of)\s*(\d{1,3})\b", "egfr", "lte", "num", True),
    (r"\beGFR\s*(?:>=|≥)\s*(\d{1,3})\b", "egfr", "gte", "num", True),
    (r"\bcreatinine clearance\s*(?:<=|≤|<)\s*(\d{1,3})\b", "egfr", "lte", "num", True),
    (r"\bNYHA\s*(?:functional\s*)?class\s*(I{1,3}V?|IV|I|II|III|IV)\b", "nyha_class", "eq", "group", True),
    (r"\bCHA2DS2-?VASc\s*(?:score\s*)?(?:>=|≥|of)\s*(\d{1,2})\b", "cha2ds2_vasc", "gte", "num", True),
    (r"\bHAS-?BLED\s*(?:score\s*)?(?:>=|≥)\s*(\d{1,2})\b", "has_bled", "gte", "num", True),
    (r"\bhigh (?:annual )?(?:risk of )?(?:stroke|thromboembolic)\b", "stroke_risk", "eq", "high", True),
    (r"\bhigh bleeding risk\b", "bleeding_risk", "eq", "high", True),
    (r"\bprior (?:stroke|TIA|stroke or TIA|ischemic stroke)\b", "stroke_history", "eq", True, True),
    (r"\bprevious (?:major )?bleeding\b", "bleeding_history", "eq", True, True),
    (r"\bchronic kidney disease\b|\bCKD\b", "ckd", "eq", True, True),
    (r"\bdiabetes mellitus\b|\bdiabetes\b", "diabetes", "eq", True, True),
    (r"\bheart failure\b|\bCHF\b", "hf_present", "eq", True, True),
    (r"\bHFrEF\b|heart failure with reduced ejection fraction", "hf_type", "eq", "HFrEF", True),
    (r"\bhypertension\b|\bHTN\b", "hypertension", "eq", True, True),
    (r"\bpregnan(?:t|cy)\b", "pregnant", "eq", True, True),
    (r"\bacute coronary syndrome\b|\bACS\b", "acs_present", "eq", True, True),
    (r"\bchronic coronary disease\b|\bCCD\b|\bcoronary artery disease\b", "ccd_present", "eq", True, True),
    (r"\batrial fibrillation\b|\bAF\b", "af_present", "eq", True, True),
    (r"\bascvd\b|atherosclerotic cardiovascular disease", "ascvd", "eq", True, True),
]

NEGATORS = re.compile(r"\b(?:without|no|absence of|not|free of)\s+$", re.I)


def _negated(text: str, start: int) -> bool:
    prefix = text[max(0, start - 32):start]
    return bool(NEGATORS.search(prefix))


def enrich(edges: list[Hyperedge], population_chars: int = 260) -> dict:
    """就地把补出来的原子追加到每条规则的前件里，返回增补统计。

    只处理 ``origin='guideline'`` 且带原文的规则；只扫描前 ``population_chars``
    个字符；如果同名变量已经出现过，就跳过。返回字典包含补了几个原子、
    影响了几条规则。
    """
    added = 0
    touched = 0
    for e in edges:
        if e.origin != "guideline" or not e.text:
            continue
        clause = e.text[:population_chars]
        existing = {a.var for a in e.tail} | {e.head.var}
        new_atoms: list[Atom] = []
        for pattern, var, op, value_kind, negatable in PATTERNS:
            if var in existing:
                continue
            for m in re.finditer(pattern, clause, re.I):
                quote = m.group(0)
                if value_kind == "num":
                    value = int(m.group(1))
                elif value_kind == "group":
                    value = m.group(1)
                elif value_kind == "high":
                    value = "high"
                elif value_kind in {"num", "group"}:
                    value = int(m.group(1)) if value_kind == "num" else m.group(1)
                else:
                    # 取值已经写在规则表里（如 True、"high"），直接使用。
                    value = value_kind
                neg = _negated(clause, m.start()) if negatable else False
                start, end = locate_quote(quote, e.text)
                if start < 0:
                    continue
                new_atoms.append(
                    Atom(var=var, op=op, value=value, negated=neg,
                         quote=quote, quote_start=start, quote_end=end)
                )
                existing.add(var)
                break
        if new_atoms:
            e.tail.extend(new_atoms)
            added += len(new_atoms)
            touched += 1
    return {"atoms_added": added, "rules_touched": touched}
