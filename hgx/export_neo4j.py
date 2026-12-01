# -*- coding: utf-8 -*-
"""第五阶段：生成“可以导入 Neo4j”的文件，但**不连接 Neo4j**。

本模块只写本地文件：

* ``out/neo4j/*.csv``：第一行是表头，可以直接给 ``LOAD CSV`` 使用；
* ``out/neo4j/import.cypher``：按顺序执行的一组 ``CREATE CONSTRAINT`` + ``MERGE``；
* ``out/neo4j/queries.cypher``：几个现成的展示查询；
* ``out/neo4j/counts.json``：各类节点和关系的数量。

图在 Neo4j 中采用如下结构（超边本身作为节点，前件/结论拆成二元关系）：

    (:Hyperedge)-[:TAIL {op,value,negated,quote}]->(:Variable)
    (:Hyperedge)-[:HEAD {value}]->(:Variable)
    (:Hyperedge)-[:DEPENDS_ON {via}]->(:Hyperedge)
    (:Hyperedge)-[:CONFLICTS_WITH {var}]->(:Hyperedge)
    (:Hyperedge)-[:EVIDENCED_BY]->(:Span)
    (:Hyperedge)-[:FROM]->(:Recommendation)
    (:Recommendation)-[:IN_SECTION]->(:Section)-[:PART_OF]->(:Guideline)

其中 ``DEPENDS_ON`` 让图出现环：它表示通过共享变量形成的规则依赖，
不是原本那张看起来无环的语法边表。

命令行用法：

    python main.py export              # 只生成文件
    python main.py export --upload     # 生成后自动上传
    python main.py upload              # 单独上传已有 CSV
    python -m hgx.export_neo4j         # 只生成文件

自动上传由 ``hgx.neo4j_upload`` 完成；手工导入仍然可用：

    copy out\\neo4j\\*.csv  <NEO4J_HOME>\\import\\
    cypher-shell -u neo4j -p <密码> -f out\\neo4j\\import.cypher

仅运行单元测试或 ``extract`` 阶段都不会在 Neo4j 里创建任何记录。
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from . import config, graph
from .schema import Hyperedge

csv.field_size_limit(10_000_000)


def _write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _esc(s) -> str:
    return "" if s is None else str(s)


def export(graph_data: dict | None = None, out_dir: Path | None = None) -> dict:
    data = graph_data or json.loads(config.GRAPH_JSON.read_text(encoding="utf-8"))
    out = out_dir or config.NEO4J_DIR
    out.mkdir(parents=True, exist_ok=True)
    edges = [Hyperedge.from_dict(d) for d in data["hyperedges"]]
    variables = data["variables"]
    recs = json.loads(config.RECOMMENDATIONS_JSON.read_text(encoding="utf-8"))["recommendations"]
    rec_by_id = {r["id"]: r for r in recs}
    adj, via = graph.build_dependency(edges)
    scc = graph.scc_stats(edges, adj, via)
    giant = set(scc["giant"])

    # ------------------------------ 第一部分：写出 6 类节点的 CSV 文件 ------------------------------
    by_guideline = defaultdict(int)
    for e in edges:
        by_guideline[e.guideline] += 1
    _write(
        out / "nodes_guidelines.csv",
        ["guidelineId", "short", "title", "hyperedges:int"],
        [
            [g, g, _title(g), by_guideline.get(g, 0)]
            for g in sorted({e.guideline for e in edges})
        ],
    )

    sections = {}
    for e in edges:
        sid = f"{e.guideline}::{e.section}"[:180]
        sections[sid] = [sid, e.section, e.guideline]
    _write(out / "nodes_sections.csv", ["sectionId", "title", "guidelineId"], list(sections.values()))

    _write(
        out / "nodes_variables.csv",
        ["varId", "name", "label", "vtype", "unit", "domain", "values", "description"],
        [
            [
                v["name"], v["name"], v.get("label", ""), v.get("vtype", ""),
                v.get("unit", ""), v.get("domain", ""),
                "|".join(str(x) for x in (v.get("values") or [])[:8]),
                (v.get("description") or "")[:180],
            ]
            for v in variables
        ],
    )

    _write(
        out / "nodes_hyperedges.csv",
        ["edgeId", "recommendationId", "guideline", "section", "cor", "loe", "kind",
         "risk", "origin", "priority:int", "temporality", "population", "rationale",
         "headVar", "headValue", "citation", "tailSize:int", "inGiant:boolean"],
        [
            [
                e.id, e.recommendation_id, e.guideline, e.section, e.cor, e.loe, e.kind,
                e.risk_level, e.origin, e.guard.priority, e.guard.temporality,
                e.population, e.rationale, e.head.var, _esc(e.head.value),
                e.citation, len(e.tail), str(e.id in giant).lower(),
            ]
            for e in edges
        ],
    )

    used_recs = sorted({
        e.recommendation_id for e in edges
        if e.origin in {"guideline", "fallback", "safety_exit"}
    })
    _write(
        out / "nodes_recommendations.csv",
        ["recId", "guideline", "section", "cor", "loe", "text"],
        [
            [
                rid,
                rec_by_id[rid]["guideline_short"],
                rec_by_id[rid]["section"],
                rec_by_id[rid]["cor"],
                rec_by_id[rid]["loe"],
                rec_by_id[rid]["text"][:900],
            ]
            for rid in used_recs
            if rid in rec_by_id
        ],
    )

    span_rows = []
    seen_span = set()
    for e in edges:
        for atom in list(e.tail) + [e.head]:
            if not atom.quote:
                continue
            key = (atom.quote[:120], e.source_file)
            if key in seen_span:
                continue
            seen_span.add(key)
            sid = f"S{len(span_rows):05d}"
            span_rows.append([sid, atom.quote[:300], e.source_file, e.source_line, e.guideline])
    _write(out / "nodes_spans.csv", ["spanId", "text", "sourceFile", "line:int", "guideline"], span_rows)

    # ---------------------------- 第二部分：写出 8 类关系的 CSV 文件 ----------------------------
    _write(
        out / "rel_head.csv",
        [":START_ID", ":END_ID", "value", ":TYPE"],
        [[e.id, e.head.var, _esc(e.head.value), "HEAD"] for e in edges],
    )

    tail_rows = []
    for e in edges:
        for atom in e.tail:
            tail_rows.append(
                [e.id, atom.var, atom.op, _esc(atom.value), str(bool(atom.negated)).lower(),
                 atom.quote[:180], "TAIL"]
            )
    _write(out / "rel_tail.csv", [":START_ID", ":END_ID", "op", "value", "negated", "quote", ":TYPE"], tail_rows)

    dep_rows = []
    for (u, v), vars_ in via.items():
        dep_rows.append([u, v, "|".join(sorted(vars_)[:6]), "DEPENDS_ON"])
    _write(out / "rel_depends.csv", [":START_ID", ":END_ID", "via", ":TYPE"], dep_rows)

    conflict_rows = []
    for c in data.get("conflicts", [])[:4000]:
        if c["disjoint"]:
            continue
        conflict_rows.append(
            [c["a"], c["b"], c["var"], str(c["resolved"]).lower(), c["a_priority"], c["b_priority"],
             "CONFLICTS_WITH"]
        )
    _write(
        out / "rel_conflicts.csv",
        [":START_ID", ":END_ID", "var", "resolved", "a_priority:int", "b_priority:int", ":TYPE"],
        conflict_rows,
    )

    _write(
        out / "rel_from.csv",
        [":START_ID", ":END_ID", ":TYPE"],
        [[e.id, e.recommendation_id, "FROM"] for e in edges
         if e.origin in {"guideline", "fallback", "safety_exit"}],
    )
    _write(
        out / "rel_section.csv",
        [":START_ID", ":END_ID", ":TYPE"],
        [[e.id, f"{e.guideline}::{e.section}"[:180], "IN_SECTION"] for e in edges],
    )
    _write(
        out / "rel_section_guideline.csv",
        [":START_ID", ":END_ID", ":TYPE"],
        [[f"{g}::{s}"[:180], g, "PART_OF"] for (g, s) in sorted({(e.guideline, e.section) for e in edges})],
    )

    ev_rows = []
    span_of = {}
    for i, row in enumerate(span_rows):
        span_of[(row[1][:120], row[2])] = row[0]
    for e in edges:
        for atom in list(e.tail) + [e.head]:
            sid = span_of.get((atom.quote[:120], e.source_file))
            if sid:
                # 同一超边可能多次引用同一个 span（不同变量/槽位），
                # 因此证据关系也要带上 var/quote，避免手工导入时被合并。
                ev_rows.append([e.id, sid, atom.var, atom.quote[:180], "EVIDENCED_BY"])
    _write(
        out / "rel_evidence.csv",
        [":START_ID", ":END_ID", "var", "quote", ":TYPE"],
        ev_rows,
    )

    (out / "import.cypher").write_text(_import_cypher(), encoding="utf-8")
    (out / "queries.cypher").write_text(_queries_cypher(), encoding="utf-8")

    counts = {
        "guidelines": len({e.guideline for e in edges}),
        "sections": len(sections),
        "variables": len(variables),
        "hyperedges": len(edges),
        "recommendations": len(used_recs),
        "spans": len(span_rows),
        "head_rel": len(edges),
        "tail_rel": len(tail_rows),
        "depends_on": len(dep_rows),
        "conflicts": len(conflict_rows),
    }
    (out / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return {"dir": str(out), "counts": counts}


def _title(g: str) -> str:
    return {
        "AF": "2023 ACC/AHA/ACCP/HRS Atrial Fibrillation Guideline",
        "HF": "2022 AHA/ACC/HFSA Heart Failure Guideline",
        "HTN": "2025 AHA/ACC High Blood Pressure Guideline",
        "CAD": "2023 Chronic Coronary Disease / 2025 Acute Coronary Syndromes",
    }.get(g, g)


def _import_cypher() -> str:
    return """// 可验证决策超图 -> Neo4j 导入脚本
// 注意：这个文件只是脚本，执行它之前不会有任何数据进入 Neo4j。
// 第 1 步：把本目录下所有 CSV 复制到 <NEO4J_HOME>/import/
// 第 2 步：在 Neo4j Browser 中运行本文件，或执行 cypher-shell -f import.cypher

// 先建立唯一约束，保证 id 不重复，后续 MERGE 才能安全地“存在则更新”。
CREATE CONSTRAINT hg_guideline IF NOT EXISTS FOR (n:Guideline) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_section IF NOT EXISTS FOR (n:Section) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_variable IF NOT EXISTS FOR (n:Variable) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_hyperedge IF NOT EXISTS FOR (n:Hyperedge) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_recommendation IF NOT EXISTS FOR (n:Recommendation) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_span IF NOT EXISTS FOR (n:Span) REQUIRE n.id IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///nodes_guidelines.csv' AS r
MERGE (g:Guideline {id: r.guidelineId})
SET g.short = r.short, g.title = r.title, g.hyperedges = toInteger(r.hyperedges);

LOAD CSV WITH HEADERS FROM 'file:///nodes_sections.csv' AS r
MERGE (s:Section {id: r.sectionId})
SET s.title = r.title, s.guideline = r.guidelineId;

LOAD CSV WITH HEADERS FROM 'file:///nodes_variables.csv' AS r
MERGE (v:Variable {id: r.varId})
SET v.name = r.name, v.label = r.label, v.vtype = r.vtype, v.unit = r.unit,
    v.domain = r.domain, v.values = r.values, v.description = r.description;

LOAD CSV WITH HEADERS FROM 'file:///nodes_hyperedges.csv' AS r
MERGE (h:Hyperedge {id: r.edgeId})
SET h.recommendationId = r.recommendationId, h.guideline = r.guideline,
    h.section = r.section, h.cor = r.cor, h.loe = r.loe, h.kind = r.kind,
    h.risk = r.risk, h.origin = r.origin, h.priority = toInteger(r.priority),
    h.temporality = r.temporality, h.population = r.population,
    h.rationale = r.rationale, h.headVar = r.headVar, h.headValue = r.headValue,
    h.citation = r.citation, h.tailSize = toInteger(r.tailSize),
    h.inGiant = toBoolean(r.inGiant);

LOAD CSV WITH HEADERS FROM 'file:///nodes_recommendations.csv' AS r
MERGE (n:Recommendation {id: r.recId})
SET n.guideline = r.guideline, n.section = r.section, n.cor = r.cor,
    n.loe = r.loe, n.text = r.text;

LOAD CSV WITH HEADERS FROM 'file:///nodes_spans.csv' AS r
MERGE (s:Span {id: r.spanId})
SET s.text = r.text, s.sourceFile = r.sourceFile, s.line = toInteger(r.line),
    s.guideline = r.guideline;

LOAD CSV WITH HEADERS FROM 'file:///rel_head.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (v:Variable {id: r[':END_ID']})
MERGE (h)-[e:HEAD]->(v) SET e.value = r.value;

LOAD CSV WITH HEADERS FROM 'file:///rel_tail.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (v:Variable {id: r[':END_ID']})
// 同一超边对同一变量可能有两个阈值原子（如 eGFR>=15 与 eGFR<=30），
// 不能只用 MERGE (h)-[:TAIL]->(v)，否则第二条会被合并掉。
MERGE (h)-[e:TAIL {op: r.op, value: r.value, negated: r.negated, quote: r.quote}]->(v);

LOAD CSV WITH HEADERS FROM 'file:///rel_depends.csv' AS r
MATCH (a:Hyperedge {id: r[':START_ID']}), (b:Hyperedge {id: r[':END_ID']})
MERGE (a)-[e:DEPENDS_ON]->(b) SET e.via = r.via;

LOAD CSV WITH HEADERS FROM 'file:///rel_conflicts.csv' AS r
MATCH (a:Hyperedge {id: r[':START_ID']}), (b:Hyperedge {id: r[':END_ID']})
MERGE (a)-[e:CONFLICTS_WITH]->(b)
SET e.var = r.var, e.resolved = r.resolved,
    e.a_priority = toInteger(r.a_priority), e.b_priority = toInteger(r.b_priority);

LOAD CSV WITH HEADERS FROM 'file:///rel_from.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (n:Recommendation {id: r[':END_ID']})
MERGE (h)-[:FROM]->(n);

LOAD CSV WITH HEADERS FROM 'file:///rel_section.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (s:Section {id: r[':END_ID']})
MERGE (h)-[:IN_SECTION]->(s);

LOAD CSV WITH HEADERS FROM 'file:///rel_section_guideline.csv' AS r
MATCH (s:Section {id: r[':START_ID']}), (g:Guideline {id: r[':END_ID']})
MERGE (s)-[:PART_OF]->(g);

LOAD CSV WITH HEADERS FROM 'file:///rel_evidence.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (s:Span {id: r[':END_ID']})
// 证据关系也带 var/quote，保留同一 span 支撑多个槽位的情况。
MERGE (h)-[e:EVIDENCED_BY {var: r.var, quote: r.quote}]->(s);
"""


def _queries_cypher() -> str:
    return """// ------------------------------ 常用展示查询 ------------------------------
// 查看某一指南下的整体超图（这里以 AF 为例）
MATCH p=(h:Hyperedge)-[:TAIL|HEAD]->(v:Variable)
WHERE h.guideline = 'AF'
RETURN p LIMIT 400;

// 查看形成环的规则依赖主干：规则 -> 规则
MATCH p=(a:Hyperedge)-[:DEPENDS_ON]->(b:Hyperedge)
RETURN p LIMIT 500;

// 查看最大强连通分量；inGiant 已在 data/hypergraph.json 中预先算好
MATCH p=(a:Hyperedge)-[:DEPENDS_ON]->(b:Hyperedge)
WHERE a.inGiant AND b.inGiant
RETURN p LIMIT 800;

// 被最多规则读取的变量：也就是规则库里的“共享临床状态”
MATCH (v:Variable)<-[:TAIL]-(h:Hyperedge)
RETURN v.name AS variable, count(h) AS rules
ORDER BY rules DESC LIMIT 25;

// 通过同一个变量发生的跨指南信息流
MATCH (p:Hyperedge)-[:HEAD]->(v:Variable)<-[:TAIL]-(c:Hyperedge)
WHERE p.guideline <> c.guideline
RETURN v.name AS variable, p.guideline AS producer, c.guideline AS consumer,
       count(*) AS links ORDER BY links DESC;

// 尚未消解的规则冲突
MATCH (a:Hyperedge)-[c:CONFLICTS_WITH]->(b:Hyperedge)
WHERE c.resolved = 'false'
RETURN a.id, b.id, c.var LIMIT 100;

// 查看某一条规则的完整证据链
MATCH (h:Hyperedge {id: 'AF-R030-0'})-[:EVIDENCED_BY]->(s:Span)
RETURN h.id, h.population, s.text, s.sourceFile, s.line;

// 查看 fallback 和自动安全出口的数量，统计时必须与抽取规则分开
MATCH (h:Hyperedge)
WHERE h.origin IN ['fallback', 'safety_exit']
RETURN h.origin, count(*) AS n ORDER BY h.origin;
"""


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(export(), ensure_ascii=False, indent=2))
