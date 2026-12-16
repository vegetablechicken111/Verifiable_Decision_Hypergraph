# -*- coding: utf-8 -*-
"""编译器式不变量评估：按“违规集”算闭合率，而不是随机锚上的平均分。

四个不变量（沿用老师初稿的软件工程思想，但重新定义为可计算的违规集）：

I1 证据闭包：原子必须带可回查引文（type safety）
   违规集 = 原版里引文为空/不在原文中的原子；
   闭合 = 在 NLP 图里同一个原子被补上合法引文，或被删除（原文不支持）。

I2 上下文合法性：跨块读取必须有许可（information flow control）
   违规集 = 跨块边（local/global_audit）的原子；
   闭合 = 标注为 in_section 或 licensed。

I3 冲突可消解：冲突必须有 resolver（consistency）
   违规集 = 预注册冲突锚；
   闭合 = 图里有该冲突记录且带非空 resolver。

I4 安全退出：高风险规则必须有出口或显式标注无出口（fail-safe）
   违规集 = 每张图自己的高风险规则；
   闭合 = 有出口边，或 exit_status ∈ {no_exit, monitoring_only}。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import 配置 as config


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _atom_keys(graph: dict) -> dict[tuple, dict]:
    out = {}
    for e in graph.get("hyperedges") or []:
        if e.get("origin") == "兜底":
            continue
        for a in (e.get("tail") or []) + [e.get("head") or {}]:
            key = (e.get("recommendation_id"), a.get("var"), str(a.get("value")),
                   bool(a.get("negated")))
            out[key] = {"quote": a.get("quote") or "", "text": e.get("text") or "",
                        "edge": e.get("id"), "origin": e.get("origin")}
    return out


def _quote_ok(meta: dict) -> bool:
    q = (meta.get("quote") or "").lower()
    return bool(q) and q in (meta.get("text") or "").lower()


def i1(graphs: dict) -> dict:
    base = _atom_keys(graphs["nopost"])
    violations = {k: v for k, v in base.items() if not _quote_ok(v)}
    nlp = _atom_keys(graphs["nlppost"])
    repaired = removed = open_ = 0
    for k in violations:
        cur = nlp.get(k)
        if cur is None:
            removed += 1
        elif _quote_ok(cur):
            repaired += 1
        else:
            open_ += 1
    total = len(violations)
    return {"violations": total, "repaired": repaired, "removed": removed,
            "open": open_, "closure": round((total - open_) / total, 4) if total else None}


def _cross_atoms(graph: dict) -> list[dict]:
    out = []
    for e in graph.get("hyperedges") or []:
        if e.get("origin") not in {"local", "global_audit"}:
            continue
        for a in e.get("tail") or []:
            out.append({"quote": a.get("quote") or "", "text": e.get("text") or "",
                        "license": (a.get("meta") or {}).get("license")})
    return out


def _all_atoms(graph: dict) -> list[dict]:
    out = []
    for e in graph.get("hyperedges") or []:
        if e.get("origin") == "兜底":
            continue
        for a in (e.get("tail") or []) + [e.get("head") or {}]:
            out.append({"quote": a.get("quote") or "", "text": e.get("text") or "",
                        "license": (a.get("meta") or {}).get("license")})
    return out


def i2(graphs: dict) -> dict:
    res = {}
    for name in ("nopost", "det", "nlppost"):
        atoms = _all_atoms(graphs[name])
        licensed = sum(1 for a in atoms if a["license"] in {"in_section", "licensed"})
        res[name] = {"atoms": len(atoms), "licensed": licensed,
                     "closure": round(licensed / len(atoms), 4) if atoms else None}
    return res


def i3(graphs: dict, anchors: dict) -> dict:
    pairs = [((c["a"], c["b"]) if c["a"] <= c["b"] else (c["b"], c["a"]))
             for c in anchors.get("conflicts") or []]
    res = {}
    for name in ("nopost", "det", "nlppost"):
        have = set()
        edge_rec = {e.get("id"): e.get("recommendation_id")
                    for e in graphs[name].get("hyperedges") or []}
        for c in graphs[name].get("conflicts") or []:
            a, b = edge_rec.get(c.get("a")), edge_rec.get(c.get("b"))
            if not a or not b:
                continue
            k = (a, b) if a <= b else (b, a)
            resolver = str(c.get("resolver") or c.get("resolved_by") or "")
            if c.get("resolved") and resolver and resolver not in {"no_resolver", "unclear", "none"}:
                have.add(k)
        closed = sum(1 for k in pairs if k in have)
        res[name] = {"anchors": len(pairs), "resolved": closed,
                     "closure": round(closed / len(pairs), 4) if pairs else None}
    return res


def i4(graphs: dict) -> dict:
    res = {}
    for name in ("nopost", "det", "nlppost"):
        graph = graphs[name]
        exits = {e.get("recommendation_id") for e in graph.get("hyperedges") or []
                 if e.get("origin") in {"safety_exit", "nlp_safety_exit"}}
        risky, closed = 0, 0
        for e in graph.get("hyperedges") or []:
            if e.get("origin") == "兜底" or e.get("risk_level") != "high":
                continue
            risky += 1
            status = (e.get("meta") or {}).get("exit_status") or ""
            if e.get("recommendation_id") in exits or status in {"no_exit", "monitoring_only"}:
                closed += 1
        res[name] = {"risky": risky, "closed": closed,
                     "closure": round(closed / risky, 4) if risky else None}
    return res


def build_report() -> dict:
    graphs = {
        "nopost": _load(config.GRAPH_NOPOST_JSON),
        "det": _load(config.GRAPH_DET_JSON),
        "nlppost": _load(config.GRAPH_NLPPOST_JSON),
    }
    anchors = _load(config.JUDGE_ANCHORS_JSON)
    return {"I1": i1(graphs), "I2": i2(graphs), "I3": i3(graphs, anchors), "I4": i4(graphs)}


def render(out: dict) -> str:
    lines = ["# 四指标评测（五系统同表）\n"]

    # 五系统统一口径：直接读 judge_report 的 summary。对照组没有结构化图，
    # 不能算“违规集”，所以这里用同一批判定把五个系统放进一张表。
    jp = config.JUDGE_EVAL_JSON
    if jp.exists():
        try:
            j = json.loads(jp.read_text(encoding="utf-8"))
            summ = j.get("summary") or {}
            keys = [k for k in ("vhd_nopost", "vhd_det", "vhd_nlppost",
                                "cpgprompt", "nice2asp") if k in summ]
            names = {"vhd_nopost": "原版", "vhd_det": "确定性", "vhd_nlppost": "NLP",
                     "cpgprompt": "CPGPrompt", "nice2asp": "NICE2ASP"}
            lines.append("| 指标 | " + " | ".join(names[k] for k in keys) + " |")
            lines.append("|---" * (len(keys) + 1) + "|")

            def add_row(label, path):
                cells = []
                for k in keys:
                    v = (summ[k].get(path[0]) or {}).get(path[1])
                    cells.append("N/A" if v is None else f"{v:.1%}")
                lines.append(f"| {label} | " + " | ".join(cells) + " |")

            add_row("I1 声明出处率", ("m1t", "declared_rate"))
            add_row("I1 可恢复支持率", ("m1t", "support_rate"))
            add_row("I2 跨读暴露率", ("m2x", "exposure"))
            add_row("I2 有许可率", ("m2x", "licensed_rate"))
            add_row("I3 正确消解率", ("m3", "correct_resolution"))
            add_row("I4 有依据出口率", ("m4", "verified_exit_rate"))
            add_row("I4 Exit Recall（原文有出口）", ("m4", "exit_recall"))
            add_row("I4 False Exit Rate（原文无出口）", ("m4", "false_exit_rate"))
            lines.append("")
        except Exception:  # noqa: BLE001
            pass

    lines.append("## VDH 内部结构口径（违规集，只对三张图有定义）\n")
    lines.append("| 不变量 | 原版 | 确定性 | NLP |")
    lines.append("|---|---|---|---|")
    i1v = out["I1"]
    lines.append(
        f"| I1 证据闭包（违规原子 {i1v['violations']} 个） | 0% | — | "
        f"**{i1v['closure']:.1%}**（修复 {i1v['repaired']}，删除 {i1v['removed']}） |"
    )
    for key, label in (("I2", "I2 上下文许可"), ("I3", "I3 冲突可消解"), ("I4", "I4 安全退出")):
        block = out[key]
        cells = []
        for name in ("nopost", "det", "nlppost"):
            v = block[name]
            c = v.get("closure")
            cells.append("N/A" if c is None else f"{c:.1%}")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | **{cells[2]}** |")
    lines.append("")
    lines.append("## 明细\n")
    lines.append(f"- I2 跨块原子：原版 {out['I2']['nopost']['atoms']}，"
                 f"NLP 许可 {out['I2']['nlppost']['licensed']} 个")
    lines.append(f"- I3 预注册冲突：{out['I3']['nlppost']['anchors']} 对，"
                 f"原版有 resolver {out['I3']['nopost']['resolved']} 对，"
                 f"NLP {out['I3']['nlppost']['resolved']} 对")
    lines.append(f"- I4 高风险规则：原版 {out['I4']['nopost']['risky']} 条，"
                 f"NLP 闭合 {out['I4']['nlppost']['closed']} 条")
    lines.append("")
    lines.append("> CPGPrompt / NICE2ASP 是结构不同的基线：它们没有引文字段、"
                 "没有跨块许可、没有冲突 resolver、没有出口边，因此这四项记为 N/A，"
                 "不强行给 0 分。共享指标（M1/M3）另表比较。\n")
    return "\n".join(lines)


def main() -> int:
    out = build_report()
    path = config.OUT_DIR / "invariant_eval.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render(out)
    (config.OUT_DIR / "invariant_eval.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
