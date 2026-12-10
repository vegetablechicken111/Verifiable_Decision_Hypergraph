"""Final four-guideline comparison: VDH rules vs LightRAG vs GraphRAG."""
import collections
import json
from pathlib import Path

import networkx as nx
import pandas as pd

WORK = Path(r"C:\zhuangji\GRM\12月工作\work")
VDH = Path(r"C:\zhuangji\GRM\12月工作\VDH")

# (display label, key in VDH counters, LightRAG dir, GraphRAG dir)
BOOKS = [
    ("HTN 2025", "HTN", "kg2_htn", "graphrag_htn"),
    ("AF 2023", "AF", "kg2_af", "graphrag_af"),
    ("HF 2022", "HF", "kg2_hf", "graphrag_hf"),
    ("CAD 2023", "CAD23", "kg2_cad1", "graphrag_cad1"),
    ("ACS 2025", "ACS25", "kg2_cad2", "graphrag_cad2"),
]

rules = json.loads((VDH / "data" / "hypergraph.json").read_text(encoding="utf-8"))["hyperedges"]
recs = json.loads((VDH / "data" / "recommendations.json").read_text(encoding="utf-8"))["recommendations"]

rec_doc = {r["id"]: (r.get("document") or r.get("source_file") or "") for r in recs}
rec_book = {r["id"]: r["guideline_short"] for r in recs}


def doc_key(rid):
    src = rec_doc.get(rid, "")
    if "Chronic" in src:
        return "CAD23"
    if "Acute" in src:
        return "ACS25"
    return rec_book.get(rid, rid.split("-")[0])


rule_cov = collections.Counter()
for e in rules:
    if e.get("origin") == "guideline":
        rule_cov[doc_key(e["recommendation_id"])] += 1

doc_recs = collections.Counter(doc_key(r["id"]) for r in recs)

rows = []
for label, key, lr, gr in BOOKS:
    g = nx.read_graphml(WORK / lr / "graph_chunk_entity_relation.graphml")
    types = collections.Counter((x.get("entity_type") or "UNKNOWN").lower() for _, x in g.nodes(data=True))
    noise = sum(v for k, v in types.items() if k in ("person", "organization")) / g.number_of_nodes()
    ent = pd.read_parquet(WORK / gr / "output" / "entities.parquet")
    rel = pd.read_parquet(WORK / gr / "output" / "relationships.parquet")
    com = pd.read_parquet(WORK / gr / "output" / "communities.parquet")
    rows.append({
        "guideline": label,
        "vdh_rules": rule_cov[key],
        "vdh_recs": doc_recs[key],
        "lr_entities": g.number_of_nodes(),
        "lr_relations": g.number_of_edges(),
        "lr_noise": round(noise, 4),
        "gr_entities": len(ent),
        "gr_relations": len(rel),
        "gr_communities": len(com),
    })

df = pd.DataFrame(rows)
df["lr_rel_per_ent"] = (df.lr_relations / df.lr_entities).round(2)
df["gr_rel_per_ent"] = (df.gr_relations / df.gr_entities).round(2)
print(df.to_string(index=False))
print()
print("TOTAL: vdh rules", int(df.vdh_rules.sum()), "/", int(df.vdh_recs.sum()),
      "| LightRAG", int(df.lr_entities.sum()), "ent /", int(df.lr_relations.sum()), "rel",
      "| GraphRAG", int(df.gr_entities.sum()), "ent /", int(df.gr_relations.sum()), "rel /",
      int(df.gr_communities.sum()), "communities")
df.to_csv(WORK / "final_four_guideline_table.csv", index=False, encoding="utf-8-sig")
print("saved final_four_guideline_table.csv")
