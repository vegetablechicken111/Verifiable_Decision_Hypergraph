# -*- coding: utf-8 -*-
"""真正的 LLM 工具调用 Agent 循环。

每个超边：
  1. LLM 读当前四项状态 + 可用工具；
  2. LLM 输出 {"tool": "...", "args": {...}}；
  3. 代码执行工具（embedding/rerank/decision/符号检查）；
  4. 结果写回超边，进入下一轮；
  5. LLM 认为完成或预算耗尽 → 结束。
"""
from __future__ import annotations

from typing import Any

from .中间表示 import Atom, HyperedgeIR
from .工具 import (check_quote, check_scope, decide, find_exit, probe_engine,
                   scan_conflicts)

def _as_dict(x):
    if hasattr(x, "to_dict"):
        return x.to_dict()
    if hasattr(x, "__dict__"):
        return dict(vars(x))
    return x


def load_edges(path: str):
    import json
    from pathlib import Path

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for e in raw.get("edges") or raw.get("hyperedges") or []:
        base_path = [str(e.get("guideline") or ""), str(e.get("section") or "")]
        tail = [Atom(var=a.get("var") or "", role=a.get("role") or "condition",
                     op=a.get("op") or "eq", value=a.get("value", True),
                     quote=a.get("quote") or "",
                     section_path=a.get("section_path") or base_path,
                     status=a.get("status") or "unverified")
               for a in e.get("tail") or []]
        h = e.get("head") or {}
        head = Atom(var=h.get("var") or "", role="action", op=h.get("op") or "eq",
                    value=h.get("value", True), quote=h.get("quote") or "",
                    section_path=h.get("section_path") or base_path,
                    status=h.get("status") or "unverified")
        exits = []
        for x in e.get("exit_actions") or []:
            exits.append(Atom(var=x.get("var") or "", role="action",
                              value=x.get("value"), quote=x.get("quote") or "",
                              section_path=x.get("section_path") or [],
                              status=x.get("status") or "unverified"))
        edge = HyperedgeIR(
            edge_id=e.get("edge_id") or e.get("id") or "",
            source_id=e.get("source_id") or e.get("recommendation_id") or "",
            guideline=e.get("guideline") or "", tail=tail, head=head,
            risk=str(e.get("risk") or e.get("risk_level") or "low"),
            source_text=str(e.get("source_text") or e.get("text")
                            or e.get("support_text") or ""),
            exit_actions=exits, conflicts=list(e.get("conflicts") or []),
            status=e.get("status") or "unverified",
        )
        out.append(edge)
    return out


def dump_edges(edges):
    from dataclasses import asdict

    return {"edges": [asdict(e) for e in edges], "errors": []}


def _edge_brief(edge: HyperedgeIR) -> str:
    flags = invariant_flags(edge)
    lines = [
        f"EDGE {edge.edge_id}",
        f"FLAGS: {flags}",
        f"RISK: {edge.risk}",
        "TAIL: " + "; ".join(f"[{i}] {a.var} {a.op} {a.value} [{a.status}]"
                             for i, a in enumerate(edge.tail)),
        f"HEAD: {edge.head.var} [{edge.head.status}]",
        f"EXITS: {len(edge.exit_actions)}  CONFLICTS: {len(edge.conflicts)}",
        f"SOURCE: {edge.source_text[:600]}",
    ]
    return "\n".join(lines)


def _run_tool(edge: HyperedgeIR, edges: list[HyperedgeIR], tool: str, args: dict) -> dict:
    if tool == "audit_evidence":
        bad = 0
        for atom in edge.tail + [edge.head]:
            ok = bool(atom.quote) and check_quote(atom.quote, edge.source_text)["found"]
            atom.status = "supported" if ok else "not_mentioned"
            if not ok:
                bad += 1
        return {"unsupported": bad}
    if tool == "audit_scope":
        scope = check_scope(edge)
        if scope["cross"]:
            ans = decide("Is this cross-section read licensed?",
                         {"licensed": "same guideline allows it",
                          "unlicensed": "cannot read across"},
                         str(scope), instructions="只依据原文判断。")
            if ans.get("label") == "licensed":
                quote = next((a.quote for a in edge.tail if a.quote), "")
                edge.tail.append(Atom(var="license", role="license", op="eq",
                                      value=True, quote=quote,
                                      section_path=scope.get("base") or [],
                                      status="supported"))
                return {"licensed": True, "evidence": quote}
            return {"licensed": False}
        return {"cross": False}
    if tool == "scan_conflicts":
        res = scan_conflicts(edge, edges)
        added = 0
        for cand in res["candidates"]:
            other = next((e for e in edges if e.edge_id == cand["edge_id"]), None)
            if other is None:
                continue
            probe = probe_engine(edge, other)
            if not probe["both_fire"]:
                resolver = "disjoint_population"
            else:
                ans = decide(
                    "How should the conflict be resolved?",
                    {"priority_a": "A is more specific", "priority_b": "B is more specific",
                     "population_split": "different populations",
                     "temporality": "time order resolves it",
                     "no_resolver": "cannot be resolved from text"},
                    f"A: {edge.source_text[:500]}\nB: {other.source_text[:500]}",
                    instructions="只依据两段原文，不要猜。")
                resolver = ans.get("label") or "no_resolver"
            ev = next((a.quote for a in edge.tail
                       if a.quote and a.quote in other.source_text), "")
            edge.conflicts.append({"edge_id": other.edge_id, "resolver": resolver,
                                   "resolver_evidence": ev, "both_fire": probe["both_fire"]})
            added += 1
        return {"candidates": len(res["candidates"]), "added": added}
    if tool == "find_exit":
        got = find_exit(edge, scope=args.get("scope") or "section")
        if not got.get("exit") and (args.get("scope") or "section") != "guideline":
            got = find_exit(edge, scope="guideline")
        if got.get("exit"):
            ex = got["exit"]
            ex.status = "supported" if check_quote(ex.quote, edge.source_text)["found"] else "unverified"
            edge.exit_actions.append(ex)
            return {"found": True, "action": ex.var, "evidence": ex.quote}
        return {"found": False}
    if tool == "finish":
        return {"done": True}
    return {"error": f"unknown tool: {tool}"}


def invariant_flags(edge: HyperedgeIR) -> dict[str, bool]:
    tail_ok = bool(edge.tail) and all(a.status == "supported" for a in edge.tail)
    head_ok = edge.head.status == "supported"
    cross = any(a.section_path and a.section_path != edge.section_path()
                for a in edge.tail)
    licensed = any(a.role == "license" and a.status == "supported" for a in edge.tail)
    conflicts = getattr(edge, "conflicts", []) or []
    return {
        "I1": tail_ok and head_ok,
        "I2": (not cross) or licensed,
        # 必须先扫描过冲突；未扫描不能空真通过
        "I3": bool(getattr(edge, "conflict_checked", False))
              and all(c.get("resolver") for c in conflicts),
        # 非低风险（high + moderate）都需要寻找安全出口；只有 low 免检
        "I4": str(edge.risk or "").lower() == "low" or bool(edge.exit_actions),
    }
