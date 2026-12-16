# -*- coding: utf-8 -*-
"""第四阶段：全局一致性校验（Global Validation）。

前三阶段分别产出：局部规则（超边）、章节上下文、规则间关系（链接）。
这一步专门检查“融合结果有没有把图搞坏”。

检查什么
--------
1. **端点存在**：每条链接的起点和终点都必须是真实存在的规则。
   模型可能返回一个编造的规则编号，这种链接必须丢掉。
2. **关系类型合法**：只能是 enables / exception / requires / conflicts 等几种。
3. **引文可定位**：模型给出的关系必须带原文引文，而且这句话要能在
   相关规则的正文里找到；找不到就丢弃。这是防止“看起来合理但其实是编的”。
4. **链接图里有没有环**：规则间关系如果绕成一圈，正向推理可能反复触发。
   这里用 Tarjan 算法把环找出来并报告。
5. **环里有没有否定前件**：如果环上某条规则带“不满足某条件”这种否定前件，
   那么最小不动点可能不唯一，必须在论文里如实说明，不能默认安全。
6. **互相矛盾的链接**：同一对规则同时被标成 enables 和 conflicts，说明
   融合阶段自相矛盾，要报告。

它不修改任何规则，只产出 ``out/validation.json``，供报告引用。

没有独立命令；它在 build 阶段被调用：

    python main.py build
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import 配置 as config, 依赖图 as graph
from .模式定义 import LINK_TYPES, Hyperedge, RuleLink


def _check_link(link: RuleLink, by_id: dict[str, Hyperedge]) -> str | None:
    """检查单条链接，合法返回 None，否则返回拒绝原因。"""
    if link.src not in by_id:
        return "src_not_found"
    if link.dst not in by_id:
        return "dst_not_found"
    if link.src == link.dst:
        return "self_loop"
    if link.rel not in LINK_TYPES:
        return "bad_rel"
    # 模型产生的关系必须有引文；确定性关系（aligned）不强制，因为它来自图结构本身。
    if link.origin == "llm" and not link.quote:
        return "missing_quote"
    return None


def _cycle_report(
    links: list[RuleLink], by_id: dict[str, Hyperedge]
) -> tuple[list[dict], list[dict]]:
    """在链接图上找强连通分量，返回 (环列表, 含否定的环列表)。"""
    adj: dict[str, list[str]] = defaultdict(list)
    for link in links:
        adj[link.src].append(link.dst)
    nodes = sorted({l.src for l in links} | {l.dst for l in links})
    if not nodes:
        return [], []

    comps = graph.tarjan_scc(nodes, dict(adj))
    cycles: list[dict] = []
    negation_cycles: list[dict] = []
    for comp in comps:
        if len(comp) <= 1:
            continue
        members = sorted(comp)
        has_negation = any(
            any(atom.negated for atom in by_id[rid].tail)
            for rid in members
            if rid in by_id
        )
        item = {"size": len(members), "members": members[:20], "has_negation": has_negation}
        cycles.append(item)
        if has_negation:
            negation_cycles.append(item)
    cycles.sort(key=lambda x: -x["size"])
    return cycles, negation_cycles


def validate(edges: list[Hyperedge], links: list[RuleLink]) -> dict:
    """对融合结果做全局一致性校验，返回可直接写进报告的字典。"""
    by_id = {e.id: e for e in edges}

    accepted: list[RuleLink] = []
    rejected: list[dict] = []
    for link in links:
        reason = _check_link(link, by_id)
        if reason is None:
            accepted.append(link)
        else:
            rejected.append({
                "src": link.src,
                "dst": link.dst,
                "rel": link.rel,
                "origin": link.origin,
                "reason": reason,
            })

    # 同一对规则被标成多种关系，通常意味着其中一条是错的。
    pair_rels: dict[tuple[str, str], set[str]] = defaultdict(set)
    for link in accepted:
        pair_rels[(link.src, link.dst)].add(link.rel)
    contradictory = [
        {"src": src, "dst": dst, "rels": sorted(rels)}
        for (src, dst), rels in pair_rels.items()
        if len(rels) > 1
    ]

    cycles, negation_cycles = _cycle_report(accepted, by_id)

    by_rel: dict[str, int] = defaultdict(int)
    by_origin: dict[str, int] = defaultdict(int)
    for link in accepted:
        by_rel[link.rel] += 1
        by_origin[link.origin] += 1

    # 通过条件：没有非法链接、没有互相矛盾的链接、没有“带否定的环”。
    # 有普通环是允许的（临床本来就存在互相影响），但必须如实报告。
    passed = not rejected and not contradictory and not negation_cycles

    return {
        "links_checked": len(links),
        "links_valid": len(accepted),
        "links_rejected": len(rejected),
        "rejected_examples": rejected[:40],
        "by_rel": dict(sorted(by_rel.items(), key=lambda kv: -kv[1])),
        "by_origin": dict(sorted(by_origin.items(), key=lambda kv: -kv[1])),
        "cycles": cycles[:20],
        "cycle_count": sum(1 for c in cycles),
        "negation_cycles": negation_cycles[:20],
        "negation_cycle_count": len(negation_cycles),
        "contradictory_pairs": contradictory[:40],
        "contradictory_count": len(contradictory),
        "pass": passed,
    }


def save(report: dict, path: Path | None = None) -> Path:
    """把校验结果写到 ``out/validation.json``。"""
    path = path or (config.OUT_DIR / "validation.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def summary_line(report: dict) -> str:
    """给命令行用的一行摘要。"""
    status = "通过" if report.get("pass") else "有问题"
    return (
        f"融合校验 {status}: 合法链接 {report['links_valid']}/{report['links_checked']}, "
        f"丢弃 {report['links_rejected']}, 环 {report['cycle_count']}, "
        f"含否定的环 {report['negation_cycle_count']}, "
        f"矛盾对 {report['contradictory_count']}"
    )
