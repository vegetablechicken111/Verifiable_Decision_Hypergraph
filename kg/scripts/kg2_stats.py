"""Summarise the five unified LightRAG graphs (kg2_*)."""
import collections

import networkx as nx

WORK = r"C:\zhuangji\GRM\12月工作\work"
GRAPHS = ["kg2_htn", "kg2_af", "kg2_hf", "kg2_cad1", "kg2_cad2"]

print(f"{'graph':10s} {'entities':>9s} {'relations':>10s} {'rel/ent':>8s} {'noise':>7s}")
tot_e = tot_r = 0
for d in GRAPHS:
    g = nx.read_graphml(f"{WORK}\\{d}\\graph_chunk_entity_relation.graphml")
    types = collections.Counter((x.get("entity_type") or "UNKNOWN").lower() for _, x in g.nodes(data=True))
    n, e = g.number_of_nodes(), g.number_of_edges()
    noise = sum(v for k, v in types.items() if k in ("person", "organization"))
    tot_e += n
    tot_r += e
    print(f"{d:10s} {n:9d} {e:10d} {e / n:8.2f} {noise / n:7.1%}")
print(f"{'TOTAL':10s} {tot_e:9d} {tot_r:10d}")
