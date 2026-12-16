# -*- coding: utf-8 -*-
"""把 ``out/neo4j/`` 下的 CSV 自动写入运行中的 Neo4j。

前面的 ``export_neo4j`` 只生成文件；本模块才是真正的“上传”步骤。它使用
官方 ``neo4j`` Python 驱动，通过 Bolt 连接数据库，按 CSV 里的节点和关系
批量执行 ``MERGE``，因此可以重复运行而不会无限重复建点。

典型用法：

    python main.py upload
    python main.py upload --dry-run
    python main.py export --upload
    python main.py all --upload

连接信息从环境变量或 ``.env`` 读取，不要把密码写进源码：

    NEO4J_URI=bolt://127.0.0.1:7687
    NEO4J_USER=neo4j
    NEO4J_PASSWORD=...
    NEO4J_DATABASE=neo4j

安全提示：``--clear`` 默认关闭；它只删除本项目的 6 类节点
（Guideline/Section/Variable/Hyperedge/Recommendation/Span），不会清空整个数据库。
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from . import 配置 as config

csv.field_size_limit(10_000_000)

# (CSV 文件, 标签, id 列)
NODE_SPECS = [
    ("nodes_guidelines.csv", "Guideline", "guidelineId"),
    ("nodes_sections.csv", "Section", "sectionId"),
    ("nodes_variables.csv", "Variable", "varId"),
    ("nodes_hyperedges.csv", "Hyperedge", "edgeId"),
    ("nodes_recommendations.csv", "Recommendation", "recId"),
    ("nodes_spans.csv", "Span", "spanId"),
]

# (CSV 文件, 关系类型, 起点标签, 终点标签)
REL_SPECS = [
    ("rel_head.csv", "HEAD", "Hyperedge", "Variable"),
    ("rel_tail.csv", "TAIL", "Hyperedge", "Variable"),
    ("rel_depends.csv", "DEPENDS_ON", "Hyperedge", "Hyperedge"),
    ("rel_conflicts.csv", "CONFLICTS_WITH", "Hyperedge", "Hyperedge"),
    ("rel_from.csv", "FROM", "Hyperedge", "Recommendation"),
    ("rel_section.csv", "IN_SECTION", "Hyperedge", "Section"),
    ("rel_section_guideline.csv", "PART_OF", "Section", "Guideline"),
    ("rel_evidence.csv", "EVIDENCED_BY", "Hyperedge", "Span"),
]

CONSTRAINTS = [
    "CREATE CONSTRAINT hg_guideline IF NOT EXISTS FOR (n:Guideline) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT hg_section IF NOT EXISTS FOR (n:Section) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT hg_variable IF NOT EXISTS FOR (n:Variable) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT hg_hyperedge IF NOT EXISTS FOR (n:Hyperedge) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT hg_recommendation IF NOT EXISTS FOR (n:Recommendation) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT hg_span IF NOT EXISTS FOR (n:Span) REQUIRE n.id IS UNIQUE",
]


def _convert(value: str, annotation: str):
    """把 CSV 字符串按 Neo4j 类型标注转成 Python 值。"""
    if annotation == "int":
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return 0
    if annotation == "boolean":
        return str(value).strip().lower() in {"true", "1", "yes"}
    return value


def _split_header(header: str) -> tuple[str, str]:
    name, _, annotation = header.partition(":")
    return name, annotation


def read_nodes(path: Path, id_field: str) -> list[dict]:
    """读取一类节点 CSV，返回 ``[{"id": ..., "props": {...}}]``。"""
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            node_id = raw.get(id_field, "")
            if not node_id:
                continue
            props = {}
            for key, value in raw.items():
                if key == id_field:
                    continue
                name, annotation = _split_header(key)
                props[name] = _convert(value, annotation)
            rows.append({"id": node_id, "props": props})
    return rows


def read_rels(path: Path, rel_type: str) -> list[dict]:
    """读取一类关系 CSV，返回 ``[{"rid": ..., "start": ..., "end": ..., "props": {...}}]``。

    ``rid`` 是关系级稳定标识。Neo4j 的 ``MERGE (a)-[r:TAIL]->(b)`` 会忽略属性，
    同一对节点之间若有多条 TAIL（例如 eGFR>=15 和 eGFR<=30），后一条会覆盖前一条。
    加上 ``rid`` 后每条关系都能独立保留。
    """
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            start = raw.get(":START_ID", "")
            end = raw.get(":END_ID", "")
            if not start or not end:
                continue
            props = {}
            for key, value in raw.items():
                if key in {":START_ID", ":END_ID", ":TYPE"}:
                    continue
                name, annotation = _split_header(key)
                props[name] = _convert(value, annotation)
                if name in {"negated", "resolved"} and isinstance(props[name], str):
                    props[name] = props[name].strip().lower() == "true"
            signature = json.dumps(
                [rel_type, start, end, props],
                ensure_ascii=False, sort_keys=True, default=str,
            )
            rid = f"{rel_type}:{hashlib.sha256(signature.encode('utf-8')).hexdigest()[:24]}"
            rows.append({
                "rid": rid,
                "start": start,
                "end": end,
                "props": props,
            })
    return rows


def plan(source_dir: Path | None = None) -> dict:
    """只读扫描导入目录，返回将写入的节点/关系数量。"""
    src = source_dir or config.NEO4J_DIR
    nodes = {label: len(read_nodes(src / fname, id_field))
             for fname, label, id_field in NODE_SPECS}
    rels = {}
    for fname, rel_type, _sl, _el in REL_SPECS:
        rows = read_rels(src / fname, rel_type)
        # 完全相同的证据关系会被稳定 rid 合并，计划数量应按唯一 rid 统计。
        rels[rel_type] = len({row["rid"] for row in rows})
    return {"dir": str(src), "nodes": nodes, "relationships": rels}


def _write_nodes(tx, label: str, rows: list[dict]) -> None:
    # label 来自本文件里的常量白名单，不是用户输入。
    query = (
        f"UNWIND $rows AS row "
        f"MERGE (n:`{label}` {{id: row.id}}) "
        f"SET n += row.props"
    )
    tx.run(query, rows=rows).consume()


def _write_rels(tx, start_label: str, end_label: str, rel_type: str, rows: list[dict]) -> None:
    # 标签和关系类型同样来自常量白名单；参数只用于 id 和属性。
    # MERGE 必须带 rid，否则同一对节点的多条 TAIL/EVIDENCED_BY 会被合并。
    query = (
        f"UNWIND $rows AS row "
        f"MATCH (a:`{start_label}` {{id: row.start}}) "
        f"MATCH (b:`{end_label}` {{id: row.end}}) "
        f"MERGE (a)-[r:`{rel_type}` {{rid: row.rid}}]->(b) "
        f"SET r += row.props"
    )
    tx.run(query, rows=rows).consume()


def _count_database(session) -> dict:
    nodes = session.run(
        "MATCH (n) RETURN labels(n) AS labels, count(*) AS n ORDER BY n DESC"
    ).data()
    rels = session.run(
        "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY n DESC"
    ).data()
    return {
        "nodes": {",".join(row["labels"]): row["n"] for row in nodes},
        "relationships": {row["type"]: row["n"] for row in rels},
    }


def upload(
    *,
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    clear: bool = False,
    dry_run: bool = False,
    batch_size: int = 1000,
    source_dir: Path | None = None,
) -> dict:
    """连接 Neo4j 并导入 CSV；``dry_run=True`` 时只检查目录和连接。

    返回值包含计划数量、实际写入数量以及导入后的数据库计数，便于 CLI 和测试
    在不依赖真实数据库的情况下检查结果。
    """
    settings = config.neo4j_settings()
    uri = uri or settings["uri"]
    user = user or settings["user"]
    password = password if password is not None else settings["password"]
    database = database or settings["database"]

    if not password:
        raise ValueError(
            "缺少 Neo4j 密码。请设置环境变量 NEO4J_PASSWORD，或在 .env 中写 "
            "NEO4J_PASSWORD=...，也可以临时使用 --password。"
        )

    src = Path(source_dir or config.NEO4J_DIR)
    if not src.exists():
        raise FileNotFoundError(f"导入目录不存在：{src}。请先运行 python main.py export")

    planned = plan(src)
    try:
        from neo4j import GraphDatabase  # 延迟导入，未安装时给出清晰错误
    except ImportError as exc:
        raise RuntimeError("缺少 neo4j 驱动，请运行：py -3.12 -m pip install neo4j") from exc

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        if dry_run:
            return {
                "dry_run": True,
                "uri": uri,
                "database": database,
                "planned": planned,
                "connected": True,
            }

        with driver.session(database=database) as session:
            if clear:
                # 只清理本项目会创建的 6 类节点，避免误删同库的其他数据。
                session.run(
                    "MATCH (n) WHERE n:Guideline OR n:Section OR n:Variable "
                    "OR n:Hyperedge OR n:Recommendation OR n:Span "
                    "DETACH DELETE n"
                ).consume()
            for statement in CONSTRAINTS:
                session.run(statement).consume()

            for fname, label, id_field in NODE_SPECS:
                rows = read_nodes(src / fname, id_field)
                for i in range(0, len(rows), batch_size):
                    session.execute_write(_write_nodes, label, rows[i:i + batch_size])

            for fname, rel_type, start_label, end_label in REL_SPECS:
                rows = read_rels(src / fname, rel_type)
                for i in range(0, len(rows), batch_size):
                    session.execute_write(
                        _write_rels, start_label, end_label, rel_type,
                        rows[i:i + batch_size],
                    )

            actual = _count_database(session)

        return {
            "dry_run": False,
            "uri": uri,
            "database": database,
            "planned": planned,
            "actual": actual,
        }
    finally:
        driver.close()


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(upload(), ensure_ascii=False, indent=2))
