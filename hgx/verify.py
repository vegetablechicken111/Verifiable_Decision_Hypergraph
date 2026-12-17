# -*- coding: utf-8 -*-
"""第四阶段：用确定性计算检查四条不变量和反事实必要性。

这里不会再问大模型“这条规则靠不靠谱”。所有判断都是对图和原文的计算：

* **I1 证据闭包**：每个前件和结论都有引文，且引文能在记录的字符偏移处回查到原文。
* **I2 上下文合法性**：跨域读取派生变量时，必须有接口层桥接或显式许可；患者事实不受限。
* **I3 冲突可消解**：同变量、不同取值且适用人群重叠时，优先级或例外情况要能决出胜负。
* **I4 安全退出**：高风险动作要有退出超边，退出条件要么包含于触发条件，要么直接读取该动作。

另外还有反事实必要性审计：为一个规则造一个刚好满足其前件的“见证患者”，
然后遮掉其中一个前件变量重新推理。如果结论仍成立，说明这个前件是冗余的。

命令行用法：

    python main.py verify
    python main.py verify --minimality-limit 100   # 反事实审计只查前 100 条
    python -m hgx.verify

结果写入 ``out/invariants.json``；它不会写 Neo4j。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from . import config, graph, registry
from .engine import FALSE, TRUE, eval_atom, solve, witness
from .schema import Hyperedge, dump_json

EXIT_HEADS = {"referral", "hospitalization"}
HIGH_RISK_KINDS = {"treatment", "dose", "procedure"}


def _norm(s: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def check_evidence(edges: list[Hyperedge], semantic: dict | None = None) -> dict:
    per_rule = []
    slot_total = slot_ok = 0
    offset_ok = offset_total = 0
    for e in edges:
        if e.origin == "interface":
            continue
        slots = list(e.tail) + [e.head]
        bad = []
        for atom in slots:
            slot_total += 1
            if atom.quote:
                slot_ok += 1
            else:
                bad.append({"var": atom.var, "reason": "empty_quote"})
                continue
            offset_total += 1
            if atom.quote_start >= 0 and e.text:
                got = e.text[atom.quote_start : atom.quote_end]
                if _norm(got) == _norm(atom.quote):
                    offset_ok += 1
                else:
                    bad.append({"var": atom.var, "reason": "offset_mismatch"})
            elif atom.quote and _norm(atom.quote) in _norm(e.text):
                offset_ok += 1
            else:
                bad.append({"var": atom.var, "reason": "quote_not_in_source"})
        per_rule.append(
            {"rule": e.id, "guideline": e.guideline, "slots": len(slots), "bad": bad,
             "closed": not bad}
        )
    closed = sum(1 for r in per_rule if r["closed"])
    iface = [e for e in edges if e.origin == "interface"]
    iface_cited = sum(1 for e in iface if e.citation.strip())
    return {
        "rules": len(per_rule),
        "rules_closed": closed,
        "closure_rate": round(closed / max(1, len(per_rule)), 4),
        "slots": slot_total,
        "slots_quoted": slot_ok,
        "slot_rate": round(slot_ok / max(1, slot_total), 4),
        "offsets_checked": offset_total,
        "offsets_verified": offset_ok,
        "offset_rate": round(offset_ok / max(1, offset_total), 4),
        "interface_rules": len(iface),
        "interface_cited": iface_cited,
        "interface_citation_rate": round(iface_cited / max(1, len(iface)), 4),
        "violations": [r for r in per_rule if not r["closed"]][:60],
    }


def check_semantic(edges: list[Hyperedge], semantic: dict | None) -> dict | None:
    """把语义层的四档状态汇总成一条"语义证据闭包"不变量。

    与 ``check_evidence`` 的区别：那边只问"引文能不能按字符找到"，这里问"原子是否被原文
    语义支持"。两者分开统计，不互相覆盖——抽象变量（basis=lexical）单独计数。
    """
    if not semantic or "rules" not in semantic:
        return None
    per_rule, status_counts, basis_counts = [], {}, {}
    short_status = {}
    with_cui = 0
    closed = 0
    for e in edges:
        if e.origin == "interface":
            continue
        rec = semantic["rules"].get(e.id)
        if not rec:
            continue
        statuses = [a.get("status") for a in rec.get("anchor", [])]
        bases = [a.get("basis", "semantic") for a in rec.get("anchor", [])]
        for s in statuses:
            status_counts[s] = status_counts.get(s, 0) + 1
        for b in bases:
            basis_counts[b] = basis_counts.get(b, 0) + 1
        for a in rec.get("anchor", []):
            if a.get("quote_short"):
                st = a.get("status")
                short_status[st] = short_status.get(st, 0) + 1
        with_cui += sum(1 for a in rec.get("anchor", []) if a.get("cui"))
        ok = all(s in ("pass", "pass_paraphrase") for s in statuses) and bool(statuses)
        if ok:
            closed += 1
        elif any(s == "reject" for s in statuses):
            per_rule.append({
                "rule": e.id,
                "guideline": e.guideline,
                "rejected": [a.get("var") for a in rec.get("anchor", []) if a.get("status") == "reject"][:5],
            })
    scored = sum(status_counts.values())
    return {
        "rules": len([1 for e in edges if e.origin != "interface" and e.id in semantic["rules"]]),
        "rules_closed": closed,
        "closure_rate": round(closed / max(1, len([1 for e in edges if e.origin != "interface" and e.id in semantic["rules"]])), 4),
        "atom_status": status_counts,
        "atom_basis": basis_counts,
        "quote_short_status": short_status,
        "atoms_scored": scored,
        "atoms_with_cui": with_cui,
        "cui_rate": round(with_cui / max(1, scored), 4),
        "thresholds": (semantic.get("config") or {}).get("thresholds_applied"),
        "nli_model": (semantic.get("config") or {}).get("nli_model"),
        "rejected_rules": per_rule[:60],
        "note": "basis=lexical 的原子只做了词面判断，不计入语义支持率",
    }


def check_context(edges: list[Hyperedge], variables: list[dict]) -> dict:
    """检查跨指南读取是否被接口层或显式许可授权。

    旧口径只统计“非患者事实的派生变量”，样本可能只有个位数，却报告 100%，
    容易造成指标假象。新口径同时报告：

    * ``total_cross_domain_reads``：所有跨指南读取；
    * ``patient_fact_exempt``：患者事实白名单，直接豁免；
    * ``audited_reads``：真正进入合法性检查的派生读取；
    * ``interface_bridged`` / ``explicit_license``：合法路径；
    * ``sample_warning``：审计样本太小，提醒不要过度解读百分比。
    """
    domain = {v["name"]: v.get("domain", "") for v in variables}
    bridge_vars = {e.head.var for e in edges if e.origin == "interface"}
    producers = defaultdict(set)
    for e in edges:
        producers[e.head.var].add(e.guideline)

    violations = []
    total_cross = patient_exempt = audited = bridge_licensed = explicit_license = 0

    for e in edges:
        if e.origin == "interface":
            continue
        for atom in e.tail:
            v = atom.var
            vd = domain.get(v, "")
            if not vd or vd == "shared" or "+" in vd or vd == e.guideline:
                continue

            total_cross += 1
            if v in registry.PATIENT_FACTS:
                patient_exempt += 1
                continue

            audited += 1
            if v in bridge_vars:
                bridge_licensed += 1
                continue
            if e.license.strip():
                explicit_license += 1
                continue
            if e.guideline in producers.get(v, set()):
                # 同一指南内部产生并读取，不构成跨域传递。
                continue
            violations.append(
                {
                    "rule": e.id,
                    "guideline": e.guideline,
                    "var": v,
                    "var_domain": vd,
                    "reason": "cross_domain_derived_variable_without_bridge",
                }
            )

    return {
        "total_cross_domain_reads": total_cross,
        "patient_fact_exempt": patient_exempt,
        "audited_reads": audited,
        "interface_bridged": bridge_licensed,
        "explicit_license": explicit_license,
        "cross_domain_reads": total_cross,
        "violations": len(violations),
        "legality_rate": round(1 - len(violations) / max(1, audited), 4),
        "sample_warning": audited < 10,
        "examples": violations[:40],
    }


def check_conflicts(edges: list[Hyperedge], conflicts: list[dict]) -> dict:
    total = len(conflicts)
    resolved = sum(1 for c in conflicts if c["resolved"])
    by_var = defaultdict(lambda: {"conflicts": 0, "resolved": 0})
    for c in conflicts:
        slot = by_var[c["var"]]
        slot["conflicts"] += 1
        slot["resolved"] += 1 if c["resolved"] else 0
    unresolved = [c for c in conflicts if not c["resolved"]]
    return {
        "candidate_pairs": total,
        "resolved": resolved,
        "resolvability_rate": round(resolved / max(1, total), 4),
        "groups": len(by_var),
        "by_variable": dict(sorted(by_var.items(), key=lambda kv: -kv[1]["conflicts"])[:25]),
        "unresolved_examples": unresolved[:30],
        "naive_pairs": len(edges) * (len(edges) - 1) // 2,
        "pruning_factor": round(
            (len(edges) * (len(edges) - 1) // 2) / max(1, total), 1
        ),
    }


def check_semantic_necessity(edges: list, semantic: dict | None, delta: float | None = None) -> dict | None:
    """I5：用「遮掉原文片段后蕴含下降多少」判条件是否必要。

    与 check_minimality（遮变量、重跑符号引擎）互补：
    符号版回答"删掉这个变量结论还成立吗"，语义版回答"删掉这段原文依据还成立吗"。
    ``delta`` 缺省时从语义分文件的 config 里读（由 calibrate 校准的阈值）。
    """
    if not semantic or "rules" not in semantic:
        return None
    if delta is None:
        cfgd = semantic.get("config") or {}
        delta = float((cfgd.get("thresholds_applied") or {}).get("delta_necessity")
                      or cfgd.get("delta_necessity") or 0.18)
    checked = necessary = 0
    per_rule = []
    for e in edges:
        rec = semantic["rules"].get(e.id)
        if not rec:
            continue
        nec = rec.get("necessity") or {}
        if not nec:
            continue
        vals = [v.get("delta", 0.0) for v in nec.values()]
        checked += len(vals)
        necessary += sum(1 for d in vals if d >= delta)
        per_rule.append({
            "rule": e.id,
            "atoms": len(vals),
            "necessary": sum(1 for d in vals if d >= delta),
            "redundant": [k for k, v in nec.items() if v.get("delta", 0.0) < delta][:5],
        })
    if not checked:
        return None
    return {
        "rules": len(per_rule),
        "atoms_checked": checked,
        "necessary": necessary,
        "necessity_rate": round(necessary / checked, 4),
        "delta_threshold": delta,
        "redundant_examples": [r for r in per_rule if r["redundant"]][:20],
        "note": "遮原文 span 后蕴含下降 ≥ delta 视为必要；与 counterfactual_necessity（遮变量）互补",
    }


def check_conflicts_decision(edges: list) -> dict:
    """I3b：按「决策对象」判定冲突，与 check_conflicts（按 head 分桶）并列。

    冲突的定义收紧为：同一结论变量 + 布尔取值相反 + 前件交集占比 ≥ 0.5。
    整数/数值互斥归为 mutually_exclusive（不是冲突）。
    """
    from itertools import combinations

    from . import semantic

    cfg = semantic.SemanticConfig()
    pool = [e for e in edges if e.origin != "interface"]
    reasons: dict[str, int] = {}
    conflicts = []
    for a, b in combinations(pool, 2):
        r = semantic.score_conflict(a.to_dict(), b.to_dict(), None, cfg)
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        if r["conflict"]:
            conflicts.append({"a": a.id, "b": b.id, "head": a.head.var,
                              "overlap": r["overlap"], "shared": r.get("shared")})
    total = sum(reasons.values())
    return {
        "pairs": total,
        "conflicts": len(conflicts),
        "conflict_rate": round(len(conflicts) / max(1, total), 6),
        "by_reason": dict(sorted(reasons.items(), key=lambda x: -x[1])),
        "min_population_overlap": cfg.min_population_overlap,
        "examples": conflicts[:30],
    }


def check_safe_exit(edges: list[Hyperedge]) -> dict:
    """检查高风险动作是否有安全出口，并区分原始出口和系统补全出口。"""
    exits = [e for e in edges if e.head.var in EXIT_HEADS]
    generated_exits = [e for e in exits if e.origin == "safety_exit"]

    covered = []
    uncovered = []
    for e in edges:
        if e.origin in {"interface", "safety_exit"}:
            continue
        if e.risk_level != "high" or e.kind not in HIGH_RISK_KINDS:
            continue
        hit = None
        for ex in exits:
            if set(ex.tail_vars) <= set(e.tail_vars) or e.head.var in ex.tail_vars:
                hit = {
                    "exit": ex.id,
                    "mode": "tail_subset" if set(ex.tail_vars) <= set(e.tail_vars) else "guards_action",
                    "generated": ex.origin == "safety_exit",
                }
                break
        if hit:
            covered.append({"rule": e.id, "guideline": e.guideline, **hit})
        else:
            uncovered.append(
                {"rule": e.id, "guideline": e.guideline, "head": e.head.var,
                 "tail": [a.text() for a in e.tail]}
            )

    denom = len(covered) + len(uncovered)
    generated_covered = sum(1 for c in covered if c.get("generated"))
    extracted_covered = len(covered) - generated_covered
    return {
        "high_risk_rules": denom,
        "covered": len(covered),
        "coverage_rate": round(len(covered) / max(1, denom), 4),
        "extracted_covered": extracted_covered,
        "extracted_coverage_rate": round(extracted_covered / max(1, denom), 4),
        "generated_covered": generated_covered,
        "generated_exits": len(generated_exits),
        "exit_rules": len(exits),
        "uncovered": uncovered[:40],
        "covered_examples": covered[:10],
    }


def _perturb(state: dict, atom) -> dict:
    """Change one variable so that this atom becomes false."""
    out = dict(state)
    v = atom.value
    if atom.op in {"gte", "gt"}:
        delta = 1 if atom.negated else -1
        out[atom.var] = (float(v) + delta) if isinstance(v, (int, float)) else delta
    elif atom.op in {"lte", "lt"}:
        delta = -1 if atom.negated else 1
        out[atom.var] = (float(v) + delta) if isinstance(v, (int, float)) else delta
    elif atom.op == "in":
        opts = v if isinstance(v, (list, tuple)) else [v]
        if atom.negated:
            out[atom.var] = opts[0] if opts else True
        else:
            out[atom.var] = "__other__" if "__other__" not in opts else "__other2__"
    elif atom.op == "exists":
        out[atom.var] = True if atom.negated else None
    elif atom.op == "not_exists":
        out[atom.var] = None if atom.negated else True
    elif isinstance(v, bool):
        out[atom.var] = v if atom.negated else not v
    elif isinstance(v, (int, float)):
        out[atom.var] = v if atom.negated else v + 1
    else:
        out[atom.var] = v if atom.negated else "__other__"
    return out


def check_minimality(edges: list[Hyperedge], limit: int | None = None) -> dict:
    """Counterfactual necessity: mask one tail variable and recompute."""
    sample = [e for e in edges if e.origin != "interface"]
    if limit:
        sample = sample[:limit]
    necessary = redundant = 0
    rows = []
    for e in sample:
        base = witness(e)
        full = solve(edges, base, max_iter=40)
        derived = full.derivations.get(e.head.var)
        ok = derived is not None and str(derived.value).lower() == str(e.head.value).lower()
        row = {"rule": e.id, "head": e.head.var, "reproduced": ok, "atoms": []}
        for atom in e.tail:
            masked = _perturb(base, atom)
            res = solve(edges, masked, max_iter=40)
            d = res.derivations.get(e.head.var)
            survives = d is not None and str(d.value).lower() == str(e.head.value).lower()
            if survives:
                redundant += 1
                row["atoms"].append({"atom": atom.text(), "necessary": False,
                                     "survives_via": d.rule})
            else:
                necessary += 1
                row["atoms"].append({"atom": atom.text(), "necessary": True})
        rows.append(row)
    total = necessary + redundant
    return {
        "rules_checked": len(sample),
        "atoms_checked": total,
        "necessary": necessary,
        "redundant": redundant,
        "necessity_rate": round(necessary / max(1, total), 4),
        "redundant_examples": [
            {"rule": r["rule"], **a} for r in rows for a in r["atoms"] if not a["necessary"]
        ][:30],
        "not_reproduced": [r["rule"] for r in rows if not r["reproduced"]][:20],
    }


def coverage(edges: list[Hyperedge], recs: list[dict]) -> dict:
    """统计推荐覆盖率，并把“真正抽取”和“fallback 兜底”分开。"""
    extracted = {
        e.recommendation_id for e in edges
        if e.origin == "guideline"
    }
    fallback = {
        e.recommendation_id for e in edges
        if e.origin == "fallback"
    }
    covered = extracted | fallback
    total = len(recs)
    by_guideline = defaultdict(lambda: [0, 0, 0])
    for r in recs:
        g = r["guideline_short"]
        by_guideline[g][1] += 1
        if r["id"] in extracted:
            by_guideline[g][0] += 1
        if r["id"] in fallback:
            by_guideline[g][2] += 1
    return {
        "recommendations": total,
        "covered": len(covered),
        "coverage_rate": round(len(covered) / max(1, total), 4),
        "extracted_covered": len(extracted),
        "extraction_coverage_rate": round(len(extracted) / max(1, total), 4),
        "fallback_covered": len(fallback - extracted),
        "fallback_rate": round(len(fallback - extracted) / max(1, total), 4),
        "uncovered": total - len(covered),
        "by_guideline": {
            g: {
                "covered": a,
                "total": b,
                "rate": round((a + c) / max(1, b), 4),
                "extracted": a,
                "fallback": c,
            }
            for g, (a, b, c) in sorted(by_guideline.items())
        },
    }


def verify(graph_data: dict | None = None, recs: list[dict] | None = None,
           minimality_limit: int | None = None,
           semantic_path: str | Path | None = None) -> dict:
    data = graph_data or json.loads(config.GRAPH_JSON.read_text(encoding="utf-8"))
    edges = [Hyperedge.from_dict(d) for d in data["hyperedges"]]
    variables = data["variables"]
    if recs is None:
        recs = json.loads(config.RECOMMENDATIONS_JSON.read_text(encoding="utf-8"))["recommendations"]

    adj, via = graph.build_dependency(edges)
    scc = graph.scc_stats(edges, adj, via)

    result = {
        "graph_id": data["meta"]["graph_id"],
        "size": {
            "hyperedges": len(edges),
            "variables": len(variables),
            "dependency_arcs": scc["arcs"],
            "tail_atoms": sum(len(e.tail) for e in edges),
            "mean_tail": round(sum(len(e.tail) for e in edges) / max(1, len(edges)), 3),
        },
        "scc": {k: v for k, v in scc.items() if k != "giant"},
        "variable_scc": {k: v for k, v in graph.variable_scc(edges).items() if k != "giant"},
        "I1_evidence_closure": check_evidence(edges),
        "I2_context_legality": check_context(edges, variables),
        "I3_conflict_resolvability": check_conflicts(edges, data.get("conflicts", [])),
        "I3b_conflict_decision": check_conflicts_decision(edges),
        "I4_safe_exit": check_safe_exit(edges),
        "counterfactual_necessity": check_minimality(edges, minimality_limit),
        "coverage": coverage(edges, recs),
    }
    sem = None
    if semantic_path:
        sem = json.loads(Path(semantic_path).read_text(encoding="utf-8"))
    elif config.OUT_DIR.joinpath("semantic_scores.json").exists():
        sem = json.loads(config.OUT_DIR.joinpath("semantic_scores.json").read_text(encoding="utf-8"))
    semantic_block = check_semantic(edges, sem)
    if semantic_block:
        result["I1b_semantic_support"] = semantic_block
    necessity_block = check_semantic_necessity(edges, sem)
    if necessity_block:
        result["I5_semantic_necessity"] = necessity_block
    dump_json(config.INVARIANTS_JSON, result)
    return result


def summary_line(v: dict) -> str:
    i1 = v["I1_evidence_closure"]
    i2 = v["I2_context_legality"]
    i3 = v["I3_conflict_resolvability"]
    i4 = v["I4_safe_exit"]
    cf = v["counterfactual_necessity"]
    sem = v.get("I1b_semantic_support")
    sem_txt = f"  I1b {sem['closure_rate']:.1%} ({sem['rules_closed']}/{sem['rules']})" if sem else ""
    return (
        f"I1 {i1['closure_rate']:.1%} ({i1['rules_closed']}/{i1['rules']})  "
        f"I2 {i2['legality_rate']:.1%} (audited {i2.get('audited_reads', i2['cross_domain_reads'])})  "
        f"I3 {i3['resolvability_rate']:.1%} ({i3['candidate_pairs']} pairs)  "
        f"I4 {i4['coverage_rate']:.1%} (extracted {i4.get('extracted_coverage_rate', 0):.1%})  "
        f"necessity {cf['necessity_rate']:.1%}" + sem_txt
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    v = verify()
    print(json.dumps({k: v[k] for k in ("size", "scc")}, ensure_ascii=False, indent=2))
    print(summary_line(v))
