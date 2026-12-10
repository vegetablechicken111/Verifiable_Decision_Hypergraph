"""Final four-guideline table, updated to the upstream VDH build 91ab50ac.

VDH numbers come from upstream out/invariants.json (build fe70a615c90d935a, 2026-12-04).
LightRAG / GraphRAG numbers are measured from the local graphs built on 2026-12-07.
CAD merges the 2023 chronic and 2025 ACS documents, matching upstream's by_guideline.
"""
import collections
import json
from pathlib import Path

import networkx as nx
import pandas as pd

WORK = Path(r"C:\zhuangji\GRM\12月工作\work")
UP = WORK / "upstream" / "out_invariants.json"

inv = json.loads(UP.read_text(encoding="utf-8"))
vdh = inv["coverage"]["by_guideline"]
VDH = {
    "HTN": {"cover": vdh["HTN"]["extracted"], "recs": vdh["HTN"]["total"]},
    "AF": {"cover": vdh["AF"]["extracted"], "recs": vdh["AF"]["total"]},
    "HF": {"cover": vdh["HF"]["extracted"], "recs": vdh["HF"]["total"]},
    "CAD": {"cover": vdh["CAD"]["extracted"], "recs": vdh["CAD"]["total"]},
}

# (row label, VDH key, list of LightRAG dirs, list of GraphRAG dirs)
ROWS = [
    ("HTN 2025", "HTN", ["kg2_htn"], ["graphrag_htn"]),
    ("AF 2023", "AF", ["kg2_af"], ["graphrag_af"]),
    ("HF 2022", "HF", ["kg2_hf"], ["graphrag_hf"]),
    ("CAD 2023 + ACS 2025", "CAD", ["kg2_cad1", "kg2_cad2"], ["graphrag_cad1", "graphrag_cad2"]),
]

rows = []
for label, key, lrs, grs in ROWS:
    lr_e = lr_r = 0
    noise_num = noise_den = 0
    for d in lrs:
        g = nx.read_graphml(WORK / d / "graph_chunk_entity_relation.graphml")
        lr_e += g.number_of_nodes()
        lr_r += g.number_of_edges()
        for _, data in g.nodes(data=True):
            t = (data.get("entity_type") or "UNKNOWN").lower()
            noise_den += 1
            noise_num += t in ("person", "organization")
    gr_e = gr_r = gr_c = 0
    for d in grs:
        out = WORK / d / "output"
        gr_e += len(pd.read_parquet(out / "entities.parquet"))
        gr_r += len(pd.read_parquet(out / "relationships.parquet"))
        gr_c += len(pd.read_parquet(out / "communities.parquet"))
    rows.append({
        "指南": label,
        "VDH 覆盖": f"{VDH[key]['cover']}/{VDH[key]['recs']}",
        "LightRAG 实体": lr_e,
        "LightRAG 关系": lr_r,
        "LightRAG 关系/实体": round(lr_r / lr_e, 2),
        "LightRAG 书目噪声": f"{noise_num / noise_den:.1%}",
        "GraphRAG 实体": gr_e,
        "GraphRAG 关系": gr_r,
        "GraphRAG 关系/实体": round(gr_r / gr_e, 2),
        "GraphRAG 社区": gr_c,
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
print()
print("VDH 总计: 超边", inv["size"]["hyperedges"], "| 变量", inv["size"]["variables"],
      "| 依赖弧", inv["size"]["dependency_arcs"], "| 平均前件", inv["size"]["mean_tail"],
      "| 覆盖", f"{inv['coverage']['extracted_covered']}/{inv['coverage']['recommendations']}")
print("LightRAG 合计:", int(df["LightRAG 实体"].sum()), "实体 /", int(df["LightRAG 关系"].sum()), "关系")
print("GraphRAG 合计:", int(df["GraphRAG 实体"].sum()), "实体 /", int(df["GraphRAG 关系"].sum()), "关系 /",
      int(df["GraphRAG 社区"].sum()), "社区")
df.to_csv(WORK / "final_table_v2.csv", index=False, encoding="utf-8-sig")
print("saved final_table_v2.csv")
