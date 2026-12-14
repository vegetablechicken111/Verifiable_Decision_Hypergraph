# -*- coding: utf-8 -*-
"""第三阶段：组装可验证的决策超图。

输入是第二阶段生成的超边。本阶段依次做：

1. 用确定性规则补回被大模型漏掉的前件（``enrich``）；
2. 把模型自造的决策名折叠到受控词表（``ontology``）；
3. 加入人工整理的跨指南接口超边（``linkage``）；
4. 去掉前件和结论完全相同的重复超边；
5. 计算变量表、规则依赖图、强连通分量和结论冲突索引。

命令行用法：

    python main.py build
    python -m hgx.build

结果写入 ``data/hypergraph.json``，后续 verify/export/run 都读这个文件。
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from . import (
    config, contextualize, deep_extract, edits as edits_mod, enrich, extract, fallback,
    fusion, graph, linkage, ontology, parse_guidelines, quote_repair, registry, safety,
)
from . import validate as validate_mod
from .schema import Hyperedge, dump_json


def signature(e: Hyperedge) -> str:
    tail = sorted(f"{a.var}|{a.op}|{a.value}|{a.negated}" for a in e.tail)
    fact = " & ".join(tail) + " => " + f"{e.head.var}={e.head.value}"
    # fallback 的结构天然相同（同一对占位变量），不能按规则签名去重，
    # 否则几十条待复核推荐会被折叠成一条；这里用 recommendation_id 区分。
    if e.origin == "fallback":
        return f"fallback|{e.recommendation_id}|{fact}"
    return fact


def dedupe(edges: list[Hyperedge]) -> tuple[list[Hyperedge], list[dict]]:
    """按“规则签名”去重，同时保证 ID 唯一。

    ID 唯一这件事必须显式保证：两种来源的超边可能撞 ID（例如不同文档的单元
    编号重复），而 Neo4j 的 MERGE 是按 id 合并节点的，撞 ID 会让 CSV 有
    1841 条、库里却只有 1763 条。签名不同但 ID 相同的边，这里自动换个后缀。
    """
    seen: dict[str, Hyperedge] = {}
    used_ids: set[str] = set()
    kept: list[Hyperedge] = []
    dupes: list[dict] = []
    for e in edges:
        sig = signature(e)
        if sig in seen:
            dupes.append({"kept": seen[sig].id, "dropped": e.id, "signature": sig})
            continue
        if e.id in used_ids:
            # 内容不同但 ID 撞了：换一个确定性的新 ID，不丢弃规则。
            e.id = f"{e.id}#{len(kept):04d}"
        used_ids.add(e.id)
        seen[sig] = e
        kept.append(e)
    return kept, dupes


def head_conflicts(edges: list[Hyperedge]) -> list[dict]:
    """按结论变量分组，只比较同一个变量的规则对。

    这一步先用 head 索引把候选对从 ``|E|^2`` 剪到桶内，再调用
    ``registry.values_conflict`` 做真正的语义比较。后者会跳过 ``uncertain``、
    不强行比较布尔值和分级字符串，并把 ``bp_target`` 拆成收缩压/舒张压分量。
    因此这里报出的才是“取值冲突”，不是“字符串不相等”。
    """
    by_head: dict[str, list[Hyperedge]] = defaultdict(list)
    for e in edges:
        by_head[e.head.var].append(e)

    out: list[dict] = []
    for var, group in by_head.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if not registry.values_conflict(var, a.head.value, b.head.value):
                    continue
                disjoint, why = tails_disjoint(a, b)
                # 老师初稿的冲突消解还包括“更具体的人群优先”。
                # 前件集合严格包含即视为更具体；这是集合包含，不需要 LLM。
                a_tail, b_tail = set(a.tail_vars), set(b.tail_vars)
                specificity = a_tail > b_tail or b_tail > a_tail

                # 时间性不同也要能消解。典型例子：高血压指南里“静脉溶栓前把 SBP 降到
                # <185”和“长期目标 <130/80”，两者结论变量都是 bp_target，取值不同，
                # 但根本不是同一个时间点的决策。以前只看人群互斥/优先级/前件包含，
                # 把这类规则误判成未消解冲突。
                temporality_differs = a.guard.temporality != b.guard.temporality
                resolved_by = (
                    "disjoint_population" if disjoint else
                    "different_temporality" if temporality_differs else
                    "priority" if a.guard.priority != b.guard.priority else
                    "specificity" if specificity else
                    "unresolved_equal_priority"
                )
                out.append(
                    {
                        "var": var,
                        "a": a.id,
                        "b": b.id,
                        "a_value": a.head.value,
                        "b_value": b.head.value,
                        "a_priority": a.guard.priority,
                        "b_priority": b.guard.priority,
                        "a_temporality": a.guard.temporality,
                        "b_temporality": b.guard.temporality,
                        "temporality_differs": temporality_differs,
                        "disjoint": disjoint,
                        "disjoint_reason": why,
                        "specificity_resolved": specificity,
                        "resolved_by": resolved_by,
                        "resolved": resolved_by != "unresolved_equal_priority",
                        "a_guideline": a.guideline,
                        "b_guideline": b.guideline,
                    }
                )
    return out


def tails_disjoint(a: Hyperedge, b: Hyperedge) -> tuple[bool, str]:
    """Cheap sufficient condition for an empty intersection of populations."""
    bmap = {(x.var, x.op): x for x in b.tail}
    for x in a.tail:
        for y in b.tail:
            if x.var != y.var:
                continue
            if x.op == "eq" and y.op == "eq":
                xv, yv = str(x.value).lower(), str(y.value).lower()
                if x.negated != y.negated and xv == yv:
                    return True, f"{x.var} asserted and negated"
                if not x.negated and not y.negated and xv != yv:
                    return True, f"{x.var} has exclusive values {x.value}/{y.value}"
            if x.op in {"gte", "gt"} and y.op in {"lte", "lt"}:
                try:
                    if float(x.value) > float(y.value):
                        return True, f"{x.var} numeric ranges do not overlap"
                except (TypeError, ValueError):
                    pass
    return False, ""


def build(
    recs_path: Path | None = None,
    edges_path: Path | None = None,
    fuse_llm: bool = False,
    postprocess: str = "deterministic",
    out_path: Path | None = None,
    nlp_workers: int = 6,
    nlp_limit: int | None = None,
) -> dict:
    edges, _variables = extract.load(edges_path)
    recs = parse_guidelines.load(recs_path)

    # 局部抽取 + 全局校验的结果，存在就合并进来。
    deep_edges: list[Hyperedge] = []
    deep_stats: dict = {}
    if config.DEEP_HYPEREDGES_JSON.exists():
        deep_edges, deep_stats = deep_extract.load()
    elif getattr(config, "CHUNK_MODE", "legacy") == "tree":
        # 绝不能静默按 0 条局部规则继续：那会生成一个「看起来正常、其实没吃到
        # tree 抽取结果」的图，而且 graph_id 还会变，极难排查。
        raise FileNotFoundError(
            f"tree 模式需要 {config.DEEP_HYPEREDGES_JSON}，但文件不存在。"
            "请先运行 python main.py extract --source deep --chunk-mode tree"
        )

    enrichment: dict = {}
    ontology_stats: dict = {}
    value_stats: dict = {}
    quote_stats: dict = {}
    nlp_stats: dict = {}
    generated_exits: list[Hyperedge] = []
    ledger = edits_mod.EditLedger(postprocess) if postprocess != "none" else None

    if postprocess == "deterministic":
        # 1) 先用确定性规则补前件、折叠决策名。
        #    注意：正则补全只对表格推荐规则做。局部/全局边的 text 是整段正文，
        #    用推荐表那套正则会补出大量噪音前件。
        snap = edits_mod.snapshot(list(edges) + list(deep_edges))
        enrichment = enrich.enrich([e for e in edges if e.origin == "guideline"])
        ontology_stats = ontology.apply(edges + deep_edges, tails=True)
        if ledger:
            ledger.diff("enrich+ontology", snap, edits_mod.snapshot(list(edges) + list(deep_edges)))

        # 2) 先加入人工接口层并去重。注意：去重可能让某条推荐失去唯一规则，
        #    所以 fallback 必须在去重之后再算，否则覆盖率会漏掉这 4 条。
        iface = linkage.interface_edges()
        combined = edges + deep_edges + iface
        snap = edits_mod.snapshot(combined)
        for e in combined:
            for atom in e.tail + [e.head]:
                atom.var, _ = registry.normalize_var(atom.var)
        if ledger:
            ledger.diff("variable_normalize", snap, edits_mod.snapshot(combined))
        combined, dupes = dedupe(combined)

        # 3) 模型完全没返回的推荐不能静默丢失，补成显式的人工复核节点。
        fallback_edges, fallback_unresolved = fallback.complete_missing(recs, combined)
        combined.extend(fallback_edges)

        # 4) 变量取值归一 + 引文修复；前者修 uncertain/bp_target 假冲突，后者修 I1。
        value_stats = registry.normalize_edge_values(combined)
        quote_stats = quote_repair.repair_edge_quotes(combined)

        # 归一化后可能又出现重复规则，再收一次。
        combined, dupes2 = dedupe(combined)
        dupes.extend(dupes2)

        # 5) 按老师 Algorithm 4 补齐高风险规则的安全出口。
        snap = edits_mod.snapshot(combined)
        _exits, generated_exits = safety.complete_safe_exits(combined)
        combined.extend(generated_exits)
        if ledger:
            ledger.diff("safety_exits", snap, edits_mod.snapshot(combined))

        # 7) 跨块融合：实体对齐 + 规则间关系发现。
        fusable = [e for e in combined if e.origin != "fallback"]
        fusion_client = None
        if fuse_llm:
            try:
                fusion_client = extract.LLMClient(workers=2)
                if not fusion_client.health().get("ok"):
                    print("  [fusion] 模型不可用，退回确定性融合", flush=True)
                    fusion_client = None
            except Exception as exc:  # noqa: BLE001
                print(f"  [fusion] 初始化模型客户端失败，退回确定性融合: {exc}", flush=True)
                fusion_client = None
        fused = fusion.fuse(
            fusable, client=fusion_client, use_llm=bool(fuse_llm and fusion_client),
        )
        fusion.save_links(fused["links"])
        conflicts = head_conflicts(combined)
        if ledger:
            edits_mod.conflict_edits(ledger, conflicts)
    else:
        # 对照组与 NLP 组共用这段「原始组装」：不做任何语义后处理，
        # 只保留人工接口层、精确去重和覆盖率兜底（fallback）。
        iface = linkage.interface_edges()
        combined = edges + deep_edges + iface
        combined, dupes = dedupe(combined)
        fallback_edges, fallback_unresolved = fallback.complete_missing(recs, combined)
        combined.extend(fallback_edges)
        if postprocess == "nlp":
            from . import nlp_post

            combined, nlp_stats = nlp_post.apply(
                combined, workers=nlp_workers, limit=nlp_limit, ledger=ledger,
            )
            # exit_edges 是 Hyperedge 对象，不能进 meta；只在内存里用于计数，
            # 序列化前从统计里摘掉。
            generated_exits = nlp_stats.pop("exit_edges", [])
            enrichment = nlp_stats.get("enrich", {})
            ontology_stats = nlp_stats.get("ontology", {})
            value_stats = nlp_stats.get("value", {})
            quote_stats = nlp_stats.get("quote", {})
            conflicts = nlp_stats.get("conflicts", [])
        else:
            conflicts = []
        fused = {"links": [], "stats": {"mode": postprocess, "links": 0}}

    # 6) 全局上下文补全：把每条规则放回它所属的章节，记录章节内位置。
    #    这一步纯确定性，不调用模型，也不改语义，两个变体都保留。
    context_stats = contextualize.contextualize(combined)
    contextualize.save_index(combined)

    # 8) 全局一致性校验：端点存在、引文可定位、不出现含否定的环。
    validation = validate_mod.validate(combined, fused["links"])
    validate_mod.save(validation)
    if not validation["pass"]:
        print(
            f"  [validation] 融合校验未完全通过："
            f"丢弃 {validation['links_rejected']} 条，"
            f"矛盾对 {validation['contradictory_count']}，"
            f"含否定的环 {validation['negation_cycle_count']}",
            flush=True,
        )

    adj, via = graph.build_dependency(combined)
    scc = graph.scc_stats(combined, adj, via)
    flow = graph.guideline_flow(combined)
    v_scc = graph.variable_scc(combined)

    var_table = [v.to_dict() for v in registry.build_variable_table(combined)]
    for v in var_table:
        if v["name"] in ontology.CANONICAL:
            v["domain"] = "shared"  # controlled decision vocabulary, not one guideline's property
    head_index: dict[str, int] = defaultdict(int)
    for e in combined:
        head_index[e.head.var] += 1

    payload = {
        "meta": {
            "graph_id": hashlib.sha256(
                (postprocess + "|" + "|".join(sorted(e.id for e in combined))).encode()
            ).hexdigest()[:16],
            # 记下本次 build 实际读了哪一路局部抽取结果，论文/复现时一眼可查。
            "deep_source": config.DEEP_HYPEREDGES_JSON.name,
            "chunk_mode": getattr(config, "CHUNK_MODE", "legacy"),
            # 后处理模式：none=不做语义后处理（对照组）；deterministic=原来的关键词/正则；
            # nlp=同一批步骤改由裁判模型完成。论文里对照的就是 none 和 nlp。
            "postprocess": postprocess,
            "postprocess_stats": nlp_stats,
            "edits": ledger.summary() if ledger else {},
            "extracted": len(edges),
            # 局部抽取 + 全局校验的规模
            "local_edges": sum(1 for e in deep_edges if e.origin == "local"),
            "global_edges": sum(1 for e in deep_edges if e.origin == "global_audit"),
            "deep_extraction": deep_stats,
            "fallback": len(fallback_edges),
            "fallback_unresolved": len(fallback_unresolved),
            "interface": len(iface),
            "total": len(combined),
            "duplicates_removed": len(dupes),
            "enrichment": enrichment,
            "ontology": ontology_stats,
            "value_normalization": value_stats,
            "quote_repair": quote_stats,
            "safe_exits_generated": len(generated_exits),
            "variables": len(var_table),
            "dependency_arcs": scc["arcs"],
            "scc": {k: v for k, v in scc.items() if k != "giant"},
            "giant_scc_ids": scc["giant"],
            "variable_scc": {k: v for k, v in v_scc.items() if k != "giant"},
            "variable_giant": v_scc["giant"],
            "guideline_flow": flow,
            "by_guideline": _count(combined, lambda e: e.guideline),
            "by_kind": _count(combined, lambda e: e.kind),
            "by_risk": _count(combined, lambda e: e.risk_level),
            "by_origin": _count(combined, lambda e: e.origin),
            "by_cor": _count(combined, lambda e: e.cor or "interface"),
            "tail_length_histogram": _hist([len(e.tail) for e in combined]),
            "head_index": dict(sorted(head_index.items(), key=lambda kv: -kv[1])[:40]),
            # 第六到第八阶段的结果：章节上下文、规则间关系、一致性校验。
            "contextualize": context_stats,
            "fusion": fused["stats"],
            "validation": validation,
        },
        "variables": var_table,
        "hyperedges": [e.to_dict() for e in combined],
        "duplicates": dupes[:200],
        "conflicts": conflicts,
        # 规则到规则的关系单独放一个字段，和“变量到变量”的超边区分开。
        "links": [l.to_dict() for l in fused["links"]],
    }
    dump_json(Path(out_path) if out_path else config.GRAPH_JSON, payload)
    return payload


def _count(edges: list[Hyperedge], fn) -> dict:
    out: dict[str, int] = defaultdict(int)
    for e in edges:
        out[str(fn(e))] += 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _hist(values: list[int]) -> dict:
    out: dict[str, int] = defaultdict(int)
    for v in values:
        out[str(v)] += 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def load_graph(path: Path | None = None) -> dict:
    path = path or config.GRAPH_JSON
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = build()
    print(json.dumps(data["meta"], ensure_ascii=False, indent=2))
