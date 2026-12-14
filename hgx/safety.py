# -*- coding: utf-8 -*-
"""结构化的安全出口补全。

老师初稿 Algorithm 4 的最后一步是：对每个高风险动作，如果 ``HasSafeExit`` 为假，
就补一条“停药 / 减量 / 转诊”的出口。本模块把这一步落成可审计的代码。

重要边界：生成的出口超边不是从指南正文抽出的临床知识，而是**结构性安全兜底**。
因此它们统一标记 ``origin="safety_exit"``，并保留 ``source_rule`` 指回原规则。
验证器会同时报告“原始抽取覆盖率”和“补全后覆盖率”，避免把自动补边说成 100% 抽取得分。
"""
from __future__ import annotations

from .schema import Atom, Guard, Hyperedge

HIGH_RISK_KINDS = {"treatment", "dose", "procedure"}
EXIT_HEADS = {"referral", "hospitalization"}


def _has_exit(edge: Hyperedge, exits: list[Hyperedge]) -> bool:
    """与 verify.check_safe_exit 保持同一判定：尾集包含，或读取该动作本身。"""
    for ex in exits:
        if set(ex.tail_vars) <= set(edge.tail_vars):
            return True
        if edge.head.var in ex.tail_vars:
            return True
    return False


def complete_safe_exits(edges: list[Hyperedge]) -> tuple[list[Hyperedge], list[Hyperedge]]:
    """为缺少出口的高风险规则补一条转诊出口。

    返回 ``(全部出口超边, 新生成的出口超边)``。已有出口的规则不会重复补。
    """
    exits = [e for e in edges if e.head.var in EXIT_HEADS]
    generated: list[Hyperedge] = []

    for e in list(edges):
        # 以前这里只放行 guideline / fallback，导致局部抽取和全局校验产生的
        # 高风险规则（约占高风险规则的三分之二）从来没被补过出口，
        # I4 覆盖率因此从 100% 掉到 64%。两路规则同样是抽取来的知识，必须一起兜。
        if e.origin not in {"guideline", "fallback", "local", "global", "global_audit"}:
            continue
        if e.risk_level != "high" or e.kind not in HIGH_RISK_KINDS:
            continue
        if _has_exit(e, exits):
            continue

        quote = (e.text or e.citation or e.head.quote or "").strip()[:180]
        if not quote:
            continue
        start, end = 0, len(quote)
        exit_edge = Hyperedge(
            id=f"SAFE-{e.id}",
            recommendation_id=e.recommendation_id,
            guideline=e.guideline,
            section=e.section,
            cor=e.cor,
            loe=e.loe,
            tail=[Atom.from_dict(a.to_dict()) for a in e.tail],
            head=Atom(
                var="referral", op="eq", value=True,
                quote=quote, quote_start=start, quote_end=end,
                meta={"safety_exit": True},
            ),
            guard=Guard(priority=e.guard.priority),
            kind="follow_up",
            population=e.population,
            risk_level="high",
            rationale="系统补全的保守出口：先由专科复核，不直接执行高风险动作。",
            origin="safety_exit",
            license="generated safe-exit, not extracted from guideline text",
            citation=e.citation or e.text[:300],
            source_file=e.source_file,
            source_line=e.source_line,
            text=e.text,
            support_text=e.support_text,
            meta={
                "safety_exit": True,
                "source_rule": e.id,
                "reason": "no_anchored_safe_exit",
            },
        )
        generated.append(exit_edge)
        exits.append(exit_edge)

    return exits, generated
