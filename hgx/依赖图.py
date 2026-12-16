# -*- coding: utf-8 -*-
"""规则级依赖图和强连通分量（SCC）算法。

规则集合从表面上看可能没有环，但语义上却可能是递归的：规则 A 写出
``hf_type``，规则 B 读取 ``hf_type``。这种依赖不会出现在显式的边列表里，
必须从“读变量 / 写变量”的关系中重建。

依赖弧的定义是：

    r -> r'  当且仅当  r 的结论变量出现在 r' 的前件中

如果多个规则落进同一个 SCC，就说明规则库里真的有递归。若这个环里没有否定
前件，最小不动点才有良好定义，正向链推理才能稳定求值。

注意：本模块实现的是内存图算法（Tarjan），和 Neo4j 无关。

命令行用法（间接调用）：

    python main.py build    # 计算 SCC 并写进 data/hypergraph.json
    python main.py verify   # 重新计算并展示 SCC 统计
"""
from __future__ import annotations

from collections import defaultdict


def build_dependency(edges) -> tuple[dict[str, list[str]], dict[tuple[str, str], set[str]]]:
    """Return (adjacency, via) where via[(r, r2)] is the set of shared variables."""
    producers: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        producers[e.head.var].append(e.id)

    adj: dict[str, list[str]] = {e.id: [] for e in edges}
    via: dict[tuple[str, str], set[str]] = defaultdict(set)
    for e in edges:
        for var in e.tail_vars:
            for pid in producers.get(var, ()):
                if pid == e.id:
                    continue
                if pid not in adj:
                    continue
                if e.id not in adj[pid]:
                    adj[pid].append(e.id)
                via[(pid, e.id)].add(var)
    return adj, via


def tarjan_scc(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Iterative Tarjan: safe for graphs deeper than the recursion limit."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    result: list[list[str]] = []
    counter = 0

    for root in nodes:
        if root in index:
            continue
        work: list[tuple[str, int]] = [(root, 0)]
        while work:
            v, pi = work[-1]
            if pi == 0:
                index[v] = low[v] = counter
                counter += 1
                stack.append(v)
                on_stack.add(v)
            descended = False
            neighbors = adj.get(v, [])
            for i in range(pi, len(neighbors)):
                w = neighbors[i]
                if w not in index:
                    work[-1] = (v, i + 1)
                    work.append((w, 0))
                    descended = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if descended:
                continue
            if low[v] == index[v]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                result.append(comp)
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
    return result


def condensation(
    comps: list[list[str]], adj: dict[str, list[str]]
) -> tuple[dict[str, int], dict[int, set[int]]]:
    """Map node -> component id and build the component DAG."""
    comp_of: dict[str, int] = {}
    for i, comp in enumerate(comps):
        for node in comp:
            comp_of[node] = i
    dag: dict[int, set[int]] = defaultdict(set)
    for u, nbrs in adj.items():
        for v in nbrs:
            cu, cv = comp_of.get(u), comp_of.get(v)
            if cu is not None and cv is not None and cu != cv:
                dag[cu].add(cv)
    return comp_of, dag


def topo_order(dag: dict[int, set[int]], n: int) -> list[int]:
    """Kahn topological order of the condensation DAG."""
    indeg = {i: 0 for i in range(n)}
    for u, outs in dag.items():
        for v in outs:
            indeg[v] = indeg.get(v, 0) + 1
    queue = [i for i in range(n) if indeg.get(i, 0) == 0]
    order: list[int] = []
    while queue:
        u = queue.pop(0)
        order.append(u)
        for v in dag.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) < n:  # should not happen after condensation
        order.extend(i for i in range(n) if i not in set(order))
    return order


def reachable(adj: dict[str, list[str]], start: str) -> set[str]:
    seen: set[str] = set()
    stack = [start]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        stack.extend(adj.get(v, ()))
    return seen


def ancestors(adj: dict[str, list[str]], targets: set[str]) -> set[str]:
    rev: dict[str, list[str]] = defaultdict(list)
    for u, nbrs in adj.items():
        for v in nbrs:
            rev[v].append(u)
    seen: set[str] = set()
    stack = list(targets)
    while stack:
        v = stack.pop()
        for p in rev.get(v, ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def scc_stats(edges, adj: dict[str, list[str]], via: dict) -> dict:
    nodes = [e.id for e in edges]
    comps = tarjan_scc(nodes, adj)
    comps_sorted = sorted(comps, key=len, reverse=True)
    non_trivial = [c for c in comps_sorted if len(c) > 1]
    giant = comps_sorted[0] if comps_sorted else []
    by_id = {e.id: e for e in edges}
    negation_free = all(
        not any(a.negated for a in by_id[n].tail) for n in giant if n in by_id
    )
    return {
        "nodes": len(nodes),
        "arcs": sum(len(v) for v in adj.values()),
        "components": len(comps),
        "non_trivial": len(non_trivial),
        "giant_size": len(giant),
        "giant_share": round(len(giant) / max(1, len(nodes)), 4),
        "largest_components": [len(c) for c in non_trivial[:10]],
        "in_cycle": sum(len(c) for c in non_trivial),
        "negation_free_in_giant": negation_free,
        "giant": giant,
    }


def variable_scc(edges) -> dict:
    """SCC of the *variable-level* semantics graph: u -> v iff some rule reads
    u and writes v.  This is where clinical recursion actually lives; the rule
    graph's SCC is a projection of it."""
    nodes = sorted({a.var for e in edges for a in e.tail} | {e.head.var for e in edges})
    adj: dict[str, list[str]] = {v: [] for v in nodes}
    for e in edges:
        for a in e.tail:
            v = e.head.var
            if a.var != v and v not in adj[a.var]:
                adj[a.var].append(v)
    comps = tarjan_scc(nodes, adj)
    comps_sorted = sorted(comps, key=len, reverse=True)
    non_trivial = [c for c in comps_sorted if len(c) > 1]
    giant = comps_sorted[0] if comps_sorted else []
    return {
        "variables": len(nodes),
        "arcs": sum(len(v) for v in adj.values()),
        "components": len(comps),
        "non_trivial": len(non_trivial),
        "in_cycle": sum(len(c) for c in non_trivial),
        "giant_size": len(giant),
        "giant_share": round(len(giant) / max(1, len(nodes)), 4),
        "largest": [len(c) for c in non_trivial[:8]],
        "giant": giant,
    }


def guideline_flow(edges) -> dict:
    """Cross-guideline variable flow, used for the module-level SCC check."""
    producers: dict[str, set[str]] = defaultdict(set)
    consumers: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        producers[e.head.var].add(e.guideline)
        for var in e.tail_vars:
            consumers[var].add(e.guideline)
    flow: dict[tuple[str, str], set[str]] = defaultdict(set)
    for var, prods in producers.items():
        for p in prods:
            for c in consumers.get(var, ()):
                if p != c:
                    flow[(p, c)].add(var)
    return {f"{p}->{c}": sorted(v) for (p, c), v in sorted(flow.items())}
