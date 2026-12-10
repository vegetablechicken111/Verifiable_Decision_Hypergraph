"""Export the graphs to plain CSV/XLSX-friendly files so they can be opened without code."""
import csv
from pathlib import Path

import networkx as nx
import pandas as pd

WORK = Path(r"C:\zhuangji\GRM\12月工作\work")
OUT = WORK / "exports"
OUT.mkdir(exist_ok=True)

BOOKS = [
    ("htn", "高血压"),
    ("af", "房颤"),
    ("hf", "心衰"),
    ("cad1", "冠心病2023"),
    ("cad2", "ACS2025"),
]

for key, cn in BOOKS:
    # LightRAG
    g = nx.read_graphml(WORK / f"kg2_{key}" / "graph_chunk_entity_relation.graphml")
    ent_rows, rel_rows = [], []
    for node, data in g.nodes(data=True):
        ent_rows.append({
            "实体": node,
            "类型": data.get("entity_type", ""),
            "描述": (data.get("description") or "").replace("<SEP>", " | ")[:500],
            "来源块": data.get("source_id", ""),
        })
    for u, v, data in g.edges(data=True):
        rel_rows.append({
            "头实体": u,
            "尾实体": v,
            "关系描述": (data.get("description") or "").replace("<SEP>", " | ")[:300],
            "关键词": data.get("keywords", ""),
            "来源块": data.get("source_id", ""),
        })
    pd.DataFrame(ent_rows).to_csv(OUT / f"lightrag_{key}_entities.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rel_rows).to_csv(OUT / f"lightrag_{key}_relations.csv", index=False, encoding="utf-8-sig")

    # GraphRAG
    gr = WORK / f"graphrag_{key}" / "output"
    e = pd.read_parquet(gr / "entities.parquet")
    r = pd.read_parquet(gr / "relationships.parquet")
    c = pd.read_parquet(gr / "community_reports.parquet")
    e[["title", "type", "description", "degree", "frequency"]].to_csv(
        OUT / f"graphrag_{key}_entities.csv", index=False, encoding="utf-8-sig")
    r[["source", "target", "description", "weight"]].to_csv(
        OUT / f"graphrag_{key}_relations.csv", index=False, encoding="utf-8-sig")
    cols = [x for x in ("community", "title", "summary", "full_content") if x in c.columns]
    c[cols].to_csv(OUT / f"graphrag_{key}_community_reports.csv", index=False, encoding="utf-8-sig")

    print(f"{cn:10s} LightRAG {g.number_of_nodes():5d} 实体 / {g.number_of_edges():5d} 关系"
          f"   GraphRAG {len(e):5d} 实体 / {len(r):5d} 关系")

print("\nexports ->", OUT)
