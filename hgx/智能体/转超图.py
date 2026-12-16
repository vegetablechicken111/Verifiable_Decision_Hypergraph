# -*- coding: utf-8 -*-
"""把智能体输出的 IR JSON 转成评测/引擎能读的超图 JSON。

用法：
    python -m hgx.智能体.转超图 --in out/智能体结果_全量.json \
        --out data/超图_智能体.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _atom(a: dict, role: str) -> dict:
    return {
        "var": a.get("var") or "",
        "op": a.get("op") or "eq",
        "value": a.get("value", True),
        "negated": False,
        "quote": a.get("quote") or "",
        "quote_start": -1,
        "quote_end": -1,
        "role": role,
        "status": a.get("status") or ("supported" if a.get("quote") else "unverified"),
    }


def _text_to_id() -> dict[str, str]:
    from .. import 配置

    raw = json.loads(配置.RECOMMENDATIONS_JSON.read_text(encoding="utf-8"))
    recs = raw["recommendations"] if isinstance(raw, dict) else raw
    return {(r.get("text") or "")[:120]: r.get("id") or "" for r in recs}


def convert(payload: dict) -> dict:
    edges = []
    conflicts = []
    text2id = _text_to_id()
    for e in payload.get("edges") or payload.get("hyperedges") or []:
        eid = e.get("edge_id") or e.get("id") or ""
        rid = (e.get("source_id") or e.get("recommendation_id")
               or text2id.get((str(e.get("source_text") or e.get("text") or ""))[:120]) or eid)
        source_text = str(e.get("source_text") or e.get("text") or e.get("support_text") or "")
        tail = [_atom(a, a.get("role") or "condition")
                for a in e.get("tail") or []
                if a.get("quote") or a.get("role") == "license"]
        from .工具 import normalize_head

        head = _atom(e.get("head") or {}, "action")
        head["var"] = normalize_head(str(head.get("var") or ""))
        edges.append({
            "id": eid,
            "recommendation_id": rid,
            "guideline": e.get("guideline") or "",
            "section": (" > ".join(e.get("section_path") or [])
                        or str(e.get("section") or "")
                        or (head.get("section_path") or [""])[-1]),
            "cor": "",
            "loe": "",
            "tail": tail,
            "head": head,
            "guard": e.get("guard") or {},
            "kind": "rule",
            "population": "",
            "risk_level": e.get("risk") or e.get("risk_level") or "low",
            "rationale": "",
            "origin": "agent",
            "license": "",
            "citation": "",
            "source_file": "",
            "source_line": 0,
            "text": source_text,
            "support_text": source_text,
            "meta": {
                "status": e.get("status"),
                "exit_actions": [
                    {"action": ex.get("var") or "",
                     "trigger": (ex.get("value") or {}).get("trigger")
                     if isinstance(ex.get("value"), dict) else "",
                     "evidence": ex.get("quote") or "",
                     "section_path": ex.get("section_path") or []}
                    for ex in (e.get("exit_actions") or [])
                ],
            },
        })
        for c in e.get("conflicts") or []:
            resolver = c.get("resolver") or "no_resolver"
            conflicts.append({
                "a": eid, "b": c.get("edge_id") or c.get("b") or "",
                "resolved": resolver not in ("", "no_resolver", "unclear"),
                "resolved_by": resolver,
                "resolver_evidence": c.get("evidence") or c.get("reason") or "",
                "a_value": c.get("a_value"), "b_value": c.get("b_value"),
            })
        for ex in e.get("exit_actions") or []:
            edges.append({
                "id": f"{eid}-EXIT-{len(edges)}",
                "recommendation_id": rid,
                "guideline": e.get("guideline") or "",
                "section": " > ".join(e.get("section_path") or []),
                "cor": "", "loe": "",
                "tail": tail + [_atom({"var": "exit_trigger", "quote": ex.get("quote")},
                                      "condition")],
                "head": _atom(ex, "action"),
                "guard": e.get("guard") or {},
                "kind": "safety_exit",
                "population": "",
                "risk_level": "high",
                "rationale": "",
                "origin": "agent",
                "license": "",
                "citation": "",
                "source_file": "", "source_line": 0,
                "text": ex.get("quote") or "",
                "support_text": ex.get("quote") or "",
                "meta": {
                    "trigger": (ex.get("value") or {}).get("trigger")
                    if isinstance(ex.get("value"), dict) else "",
                    "exit_source_rec": (ex.get("value") or {}).get("source_rec")
                    if isinstance(ex.get("value"), dict) else "",
                    "exit_source_text": (ex.get("value") or {}).get("source_text")
                    if isinstance(ex.get("value"), dict) else "",
                },
            })
    return {
        "meta": {"postprocess": "agent", "edges": len(edges),
                 "source": "智能体结果"},
        "variables": {},
        "hyperedges": edges,
        "duplicates": [],
        "conflicts": conflicts,
        "links": [],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hgx.智能体.转超图")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    args = ap.parse_args(argv)
    payload = json.loads(Path(args.src).read_text(encoding="utf-8"))
    graph = convert(payload)
    Path(args.dst).write_text(json.dumps(graph, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"超边 {len(graph['hyperedges'])}，冲突 {len(graph['conflicts'])} -> {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
