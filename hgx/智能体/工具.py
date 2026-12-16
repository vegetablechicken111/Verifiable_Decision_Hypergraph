# -*- coding: utf-8 -*-
"""超边级工具：本地 embedding / rerank / decision 只作为工具被 Agent 调用。"""
from __future__ import annotations

import json
import re
from typing import Any

from .. import 配置
from .中间表示 import Atom, HyperedgeIR

_services = None
_recs = None


def _svc():
    global _services
    if _services is None:
        from ..本地模型 import Services

        _services = Services()
    return _services


def _all_recs() -> list[dict]:
    global _recs
    if _recs is None:
        raw = json.loads(配置.RECOMMENDATIONS_JSON.read_text(encoding="utf-8"))
        _recs = raw["recommendations"] if isinstance(raw, dict) else raw
    return _recs


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 3}


_vec_index = None


def _vector_index():
    """惰性建立全文向量索引：推荐文本 → embedding，供检索/出口使用。"""
    global _vec_index
    if _vec_index is None:
        rows = _all_recs()
        texts = [r.get("text") or "" for r in rows]
        vecs = _svc().embed.embed(texts) if texts else []
        _vec_index = (rows, vecs)
    return _vec_index


def _cos(a, b) -> float:
    import math

    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def search_evidence(query: str, scope: str = "local", path: list[str] | None = None,
                    k: int = 24) -> dict:
    """按 scope 召回：local=同节，section=同章，guideline=同指南，all=全书。

    优先用本地 embedding 向量检索；失败时退回词重叠。
    scope=guideline 返回整章/整本指南的全局块（每条推荐原文）。
    """
    rows, vecs = _vector_index()
    path = path or []
    if scope == "local" and path:
        sec = path[-1]
        keep = [i for i, r in enumerate(rows) if sec and sec in (r.get("section") or "")]
    elif scope == "section" and path:
        chap = path[1] if len(path) > 1 else ""
        keep = [i for i, r in enumerate(rows) if chap and chap in (r.get("section") or "")]
    elif scope == "guideline" and path:
        gl = path[0]
        keep = [i for i, r in enumerate(rows) if gl and gl in (r.get("guideline") or "")]
    else:
        keep = list(range(len(rows)))
    try:
        qv = _svc().embed.embed_one(query)
        scored = sorted(((i, _cos(qv, vecs[i])) for i in keep), key=lambda x: -x[1])
    except Exception:  # noqa: BLE001 - embedding 不可用时退回词重叠
        q = _tokens(query)
        scored = sorted(((i, len(q & _tokens(rows[i].get("text") or ""))) for i in keep),
                        key=lambda x: -x[1])
    picked = [rows[i] for i, _ in scored[:k]]
    return {"passages": [r.get("text") or "" for r in picked],
            "meta": [{"id": r.get("id"), "guideline": r.get("guideline"),
                      "section": r.get("section"),
                      "score": round(float(s), 4)} for (_, s), r in zip(scored[:k], picked)],
            "scope": scope, "path": path}


def rerank_passages(query: str, passages: list[str], top_n: int = 5) -> dict:
    ranked = _svc().rerank.rerank(query, passages, top_n=top_n)
    return {"ranked": ranked}


def decide(question: str, options: dict[str, str], context: str,
           instructions: str = "") -> dict:
    ans = _svc().decision.choose(context, question, options,
                                 instructions=instructions)
    return {"label": ans.get("label"), "confidence": ans.get("confidence"),
            "probabilities": ans.get("probabilities") or {}}


def check_quote(span: str, source: str) -> dict:
    s = (span or "").strip()
    if not s:
        return {"found": False, "offset": -1, "reason": "empty"}
    pos = (source or "").find(s)
    return {"found": pos >= 0, "offset": pos,
            "reason": "" if pos >= 0 else "not_found"}


def check_scope(edge: HyperedgeIR) -> dict:
    """跨节 atom 的 section_path 与 head 不一致 → 需要 license。"""
    base = edge.section_path()
    cross = [a for a in edge.tail if a.section_path and a.section_path != base]
    return {"cross": bool(cross), "atoms": [a.var for a in cross],
            "base": base}


def scan_conflicts(edge: HyperedgeIR, edges: list[HyperedgeIR]) -> dict:
    """tail 重叠 ≥2 且 head 冲突的候选边。"""
    tail_vars = {(a.var, str(a.value)) for a in edge.tail}
    out = []
    for other in edges:
        if other.edge_id == edge.edge_id or other.head.var != edge.head.var:
            continue
        overlap = tail_vars & {(a.var, str(a.value)) for a in other.tail}
        if len(overlap) >= 1 and (other.head.value != edge.head.value
                                  or other.head.negated != edge.head.negated):
            out.append({"edge_id": other.edge_id, "overlap": len(overlap),
                        "head": other.head.value})
    return {"candidates": out}


def probe_engine(edge_a: HyperedgeIR, edge_b: HyperedgeIR) -> dict:
    """符号检查：同一变量取值互斥则两条边不能同时触发。"""
    a = {(x.var, str(x.value)) for x in edge_a.tail}
    b = {(x.var, str(x.value)) for x in edge_b.tail}
    for var, val in a:
        for var2, val2 in b:
            if var == var2 and val != val2:
                return {"both_fire": False, "reason": f"{var} 互斥"}
    return {"both_fire": True, "reason": "可同时满足"}


def find_exit(edge: HyperedgeIR, scope: str = "section") -> dict:
    """假设出口动作 → 向量检索（本节/同章/同指南/全书）→ rerank → decision 验证。"""
    head = edge.head.var or edge.head.value
    query = f"{head} hold withhold discontinue reduce dose refer admit reassess"
    if scope == "section":
        hits = search_evidence(query, scope="section", path=edge.section_path(), k=24)["passages"]
        if not hits:
            hits = search_evidence(query, scope="guideline", path=edge.section_path(), k=24)["passages"]
    else:
        hits = search_evidence(query, scope=scope, path=edge.section_path(), k=32)["passages"]
    if not hits:
        return {"exit": None, "reason": "no_passage"}
    ranked = rerank_passages(query, hits, top_n=10).get("ranked") or []
    for r in ranked:
        sent = hits[int(r["index"])]
        ans = decide(
            "Does this sentence state an executable exit for the recommendation?",
            {"explicit_exit": "hold/reduce/stop/refer/admit/reassess",
             "monitoring_only": "only monitoring/follow-up",
             "unclear": "not an executable exit"},
            sent,
            instructions="只按句子的字面意思判断，不要用外部知识。",
        )
        if ans.get("label") == "explicit_exit":
            action = ""
            for name in ("hold", "withhold", "reduce", "stop", "discontinue",
                         "refer", "admit", "reassess"):
                if name in sent.lower():
                    action = {"withhold": "hold", "discontinue": "stop"}.get(name, name)
                    break
            if not action:
                continue  # 只收可执行动作，不收“考虑/监测”类句子
            src = next((r for r in _all_recs()
                        if sent in (r.get("text") or "")), {})
            return {"exit": Atom(var=action, role="action", quote=sent,
                                 section_path=[str(src.get("guideline") or ""),
                                               str(src.get("section") or "")],
                                 value={"trigger": edge.head.var or "",
                                        "source_rec": src.get("id") or "",
                                        "source_text": src.get("text") or ""}),
                    "confidence": ans.get("confidence")}
    return {"exit": None, "reason": "not_supported"}


def validate_schema(edge: HyperedgeIR) -> dict:
    errors = []
    if not edge.edge_id:
        errors.append("missing edge_id")
    if not edge.head.var and not edge.head.value:
        errors.append("missing head")
    for a in edge.tail:
        if not a.quote:
            errors.append(f"condition {a.var} missing quote")
    return {"ok": not errors, "errors": errors}


def tool_table() -> dict[str, Any]:
    return {
        "search_evidence": search_evidence,
        "rerank_passages": rerank_passages,
        "decide": decide,
        "check_quote": check_quote,
        "check_scope": check_scope,
        "scan_conflicts": scan_conflicts,
        "probe_engine": probe_engine,
        "find_exit": find_exit,
        "validate_schema": validate_schema,
    }


HEAD_CLASSES = {
    "anticoagulation": ("anticoag", "doac", "warfarin", "heparin"),
    "antiplatelet": ("antiplatelet", "aspirin", "clopidogrel", "ticagrelor"),
    "rate_control": ("rate control", "beta blocker", "diltiazem", "digoxin"),
    "rhythm_control": ("rhythm control", "amiodarone", "cardioversion", "ablation"),
    "procedure": ("pci", "stent", "surgery", "implant", "device", "bypass"),
    "imaging": ("ct", "mri", "echo", "ultrasound", "imaging"),
    "monitoring": ("monitor", "follow-up", "reassess", "surveillance"),
    "referral": ("refer", "consult", "admit", "transfer"),
    "lifestyle": ("diet", "exercise", "smoking", "alcohol", "weight"),
}


def normalize_head(var: str) -> str:
    text = (var or "").lower()
    for name, words in HEAD_CLASSES.items():
        if any(w in text for w in words):
            return name
    return "other"


def as_dict(x):
    if hasattr(x, "to_dict"):
        return x.to_dict()
    if hasattr(x, "__dict__"):
        return dict(vars(x))
    return x


def to_ir(raw) -> HyperedgeIR:
    r = as_dict(raw)
    rid = str(r.get("recommendation_id") or r.get("id") or "")
    path = [str(r.get("guideline") or ""), str(r.get("section") or "")]
    tail = []
    for a in r.get("tail") or []:
        a = as_dict(a)
        tail.append(Atom(var=str(a.get("var") or ""), op=str(a.get("op") or "eq"),
                         value=a.get("value", True), quote=str(a.get("quote") or ""),
                         section_path=a.get("section_path") or path,
                         status="supported"))
    h = as_dict(r.get("head") or {})
    head = Atom(var=normalize_head(str(h.get("var") or "")), role="action",
                value=h.get("value", True), quote=str(h.get("quote") or ""),
                section_path=h.get("section_path") or path, status="supported")
    return HyperedgeIR(
        edge_id=str(r.get("id") or rid), source_id=rid,
        guideline=str(r.get("guideline") or ""), tail=tail, head=head,
        risk=str(r.get("risk_level") or "low"),
        source_text=str(r.get("text") or r.get("support_text") or ""),
    )
