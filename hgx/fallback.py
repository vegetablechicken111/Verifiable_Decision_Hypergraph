# -*- coding: utf-8 -*-
"""为“大模型没有返回规则”的推荐补一条保守的审计型超边。

抽取阶段有 34 条推荐没有拿到任何模型规则（例如 CAD 的再血管化、HTN 的
肾脏动脉狭窄段落）。静默丢掉会让“推荐覆盖率”看起来比实际高，也会让下游
误以为这些推荐不存在。

这里的 fallback 不是临床决策规则，而是一个**显式的待人工复核节点**：

    clinical_recommendation_pending -> clinician_review_required

它的作用是保留推荐、保留引文、进入统计和安全出口流程，并明确标记
``origin="fallback"``。统计时必须与真正从文本抽取的规则分开。
"""
from __future__ import annotations

from .extract import locate_quote
from .schema import Atom, Guard, Hyperedge

FALLBACK_TAIL = "clinical_recommendation_pending"
FALLBACK_HEAD = "clinician_review_required"

# 只用于优先级，避免把 3 类“有害”降成和 1 类一样。
PRIORITY_BY_COR = {
    "1": 5, "2a": 4, "2b": 3, "3:nobenefit": 2, "3:harm": 7,
}


def _quote_for(text: str, limit: int = 180) -> str:
    """取推荐开头作为真实引文，确保偏移可以回查。"""
    q = (text or "").strip()[:limit].strip()
    return q


def make_fallback(rec) -> Hyperedge | None:
    """把一条未抽取的推荐转成保守的 ``fallback`` 超边。"""
    text = (rec.text or "").strip()
    if not text:
        return None
    quote = _quote_for(text)
    start, end = locate_quote(quote, text)
    if start < 0:
        quote = text[: min(120, len(text))]
        start, end = 0, len(quote)
    if not quote:
        return None

    return Hyperedge(
        id=f"{rec.id}-fallback",
        recommendation_id=rec.id,
        guideline=rec.guideline_short,
        section=rec.section,
        cor=rec.cor,
        loe=rec.loe,
        tail=[
            Atom(
                var=FALLBACK_TAIL, op="eq", value=True,
                quote=quote, quote_start=start, quote_end=end,
                meta={"fallback": True},
            )
        ],
        head=Atom(
            var=FALLBACK_HEAD, op="eq", value=True,
            quote=quote, quote_start=start, quote_end=end,
            meta={"fallback": True},
        ),
        guard=Guard(priority=PRIORITY_BY_COR.get(rec.cor, 3)),
        kind="follow_up",
        population="recommendation pending manual review",
        risk_level="high",
        rationale="大模型未返回规则；保留推荐并转人工复核，避免静默丢失。",
        origin="fallback",
        license="generated fallback for an unmapped recommendation",
        citation=text[:500],
        source_file=rec.source_file,
        source_line=rec.line,
        text=text,
        support_text=rec.support_text,
        meta={"fallback": True, "reason": "llm_no_rule_returned"},
    )


def complete_missing(recs, edges) -> tuple[list[Hyperedge], list[Hyperedge]]:
    """为没有被 ``origin=guideline`` 覆盖的推荐生成 fallback。

    返回 ``(新增的 fallback 列表, 仍未覆盖的推荐列表)``。通常第二个列表为空，
    除非推荐本身连非空正文都没有。
    """
    covered = {
        e.recommendation_id
        for e in edges
        if e.origin in {"guideline", "fallback"}
    }
    added: list[Hyperedge] = []
    unresolved = []
    for rec in recs:
        if rec.id in covered:
            continue
        edge = make_fallback(rec)
        if edge is None:
            unresolved.append(rec)
        else:
            added.append(edge)
            covered.add(rec.id)
    return added, unresolved
