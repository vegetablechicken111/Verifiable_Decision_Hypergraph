# -*- coding: utf-8 -*-
"""把 HyperGraphRAG 的 graphml 转成 HyperGraphDB 超图并可视化。

为什么需要转换
--------------
HyperGraphRAG 官方产物是 networkx 的二部图：
* 实体节点：``role=entity``
* 超边节点：``role=hyperedge`` / 名称以 ``<hyperedge>`` 开头
* 边：超边节点 -> 实体节点

HyperGraphDB 原生超边是“一组顶点”，所以这里把二部图翻译回真正的超图：
* 顶点 = 实体
* 超边 = 某个 hyperedge 节点连接到的所有实体
* 超边 metadata = 知识片段原文、weight、source_id、所属指南

默认只可视化一本指南并做采样，避免浏览器被几万节点拖死。
只读取 kg/hypergraphrag 下的 graphml，不调用任何 LLM/embedding API，
不会影响你正在跑的 judge-eval 和基准推理。

用法示例
--------
    # 生成 HTN 的可视化文件（htn.hgdb + 可视化统计.json）
    python 可视化HyperGraphRAG.py --book htn

    # 生成并启动可视化服务（默认 8087）
    python 可视化HyperGraphRAG.py --book htn --draw

    # 看全量（节点很多，浏览器可能卡）
    python 可视化HyperGraphRAG.py --book htn --full --draw

    # 五本指南合成一张图（自动给顶点加 book 前缀）
    python 可视化HyperGraphRAG.py --book all --max-entities 2000 --max-hyperedges 800

依赖：hypergraph-db（已安装）、networkx。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hgx import 配置 as config  # noqa: E402
from hgx.超图库导入 import draw, save, save_hif  # noqa: E402

BOOKS = ("af", "htn", "hf", "cad1", "cad2")
DEFAULT_HGR_ROOT = ROOT / "kg" / "hypergraphrag"
DEFAULT_OUT_DIR = config.OUT_DIR / "HyperGraphRAG可视化"


def _clip(text: str, limit: int = 240) -> str:
    s = str(text or "").strip()
    return s if len(s) <= limit else s[:limit] + "…"


def _clean_name(name: str) -> str:
    """官方抽取的实体名常带引号，例如 ``"HYPERTENSION"``。"""
    s = str(name or "").strip()
    if len(s) >= 2 and s[0] in ('"', "'") and s[-1] == s[0]:
        s = s[1:-1].strip()
    return s or str(name)


def _clean_hyperedge_text(name: str) -> str:
    s = str(name or "").strip()
    if s.startswith("<hyperedge>"):
        s = s[len("<hyperedge>"):].strip()
    return _clean_name(s)


def _require_hyperdb():
    try:
        from hyperdb import HypergraphDB
    except ImportError as exc:  # pragma: no cover - 取决于运行环境
        raise RuntimeError(
            "没有安装 hypergraph-db。请先运行：python -m pip install hypergraph-db"
        ) from exc
    return HypergraphDB


def load_book(book: str, hgr_root: Path) -> tuple[dict, list[dict]]:
    import networkx as nx

    path = hgr_root / book / "graph_chunk_entity_relation.graphml"
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 HyperGraphRAG 图：{path}；先运行 python 构建HyperGraphRAG.py --books all"
        )
    g = nx.read_graphml(path)
    entities: dict[str, dict] = {}
    hyperedges: list[dict] = []

    for nid, attrs in g.nodes(data=True):
        role = str(attrs.get("role") or "")
        if role == "hyperedge" or str(nid).startswith("<hyperedge>"):
            neighbors = list(g.neighbors(nid))
            hyperedges.append({
                "name": _clean_hyperedge_text(nid),
                "weight": float(attrs.get("weight") or 0.0),
                "source_id": str(attrs.get("source_id") or ""),
                "neighbors": neighbors,
            })
        else:
            name = _clean_name(nid)
            entities[nid] = {
                "name": name,
                "entity_type": str(attrs.get("entity_type") or "UNKNOWN"),
                "description": _clip(attrs.get("description"), 160),
                "source_id": str(attrs.get("source_id") or ""),
            }
    return entities, hyperedges


def filter_graph(
    book: str,
    entities: dict,
    hyperedges: list[dict],
    *,
    max_entities: int,
    max_hyperedges: int,
    min_degree: int,
    min_hyperedge_size: int,
) -> tuple[dict, list[dict], dict]:
    raw_degree = Counter()
    for h in hyperedges:
        for nid in set(h["neighbors"]):
            raw_degree[nid] += 1

    candidates = [nid for nid, deg in raw_degree.items() if deg >= max(1, min_degree)]
    if max_entities > 0 and len(candidates) > max_entities:
        candidates = sorted(
            candidates,
            key=lambda nid: (-raw_degree[nid], entities.get(nid, {}).get("name", "")),
        )[:max_entities]
    keep = set(candidates)

    kept_hyperedges: list[dict] = []
    for h in hyperedges:
        members = sorted({_clean_name(nid) for nid in set(h["neighbors"]) if nid in keep})
        if len(members) < max(2, min_hyperedge_size):
            continue
        kept_hyperedges.append({
            "members": members,
            "text": _clip(h["name"], 240),
            "weight": h["weight"],
            "source_id": h["source_id"],
            "entity_count": len(members),
        })

    if max_hyperedges > 0 and len(kept_hyperedges) > max_hyperedges:
        kept_hyperedges = sorted(
            kept_hyperedges,
            key=lambda h: (-h["weight"], -h["entity_count"], h["text"]),
        )[:max_hyperedges]

    used_names = {name for h in kept_hyperedges for name in h["members"]}
    kept_entities = {}
    for nid, meta in entities.items():
        if _clean_name(nid) in used_names:
            kept_entities[_clean_name(nid)] = meta

    degree = Counter()
    for h in kept_hyperedges:
        for name in h["members"]:
            degree[name] += 1
    n = max(1, len(kept_hyperedges))
    hubs = [
        (name, cnt, round(cnt / n, 4))
        for name, cnt in degree.most_common()
        if cnt / n >= 0.5
    ]
    stats = {
        "book": book,
        "raw_entities": len(entities),
        "raw_hyperedges": len(hyperedges),
        "kept_entities": len(kept_entities),
        "kept_hyperedges": len(kept_hyperedges),
        "max_entities": max_entities,
        "max_hyperedges": max_hyperedges,
        "min_degree": min_degree,
        "min_hyperedge_size": min_hyperedge_size,
        "hub_entities": hubs[:20],
        "top_entities": [
            (name, cnt, round(cnt / n, 4)) for name, cnt in degree.most_common(15)
        ],
    }
    return kept_entities, kept_hyperedges, stats


def build_hgdb(
    books: list[str],
    graph_data: dict[str, tuple[dict, list[dict]]],
    *,
    prefix_book: bool,
) -> tuple[object, dict]:
    HypergraphDB = _require_hyperdb()
    hg = HypergraphDB()
    merged: dict[tuple[str, ...], dict] = {}
    entity_meta: dict[str, dict] = {}
    degree = Counter()

    for book in books:
        entities, hyperedges = graph_data[book]
        for name, meta in entities.items():
            vid = f"{book}:{name}" if prefix_book else name
            entity_meta[vid] = {
                "label": name,
                "book": book,
                "entity_type": meta.get("entity_type") or "UNKNOWN",
                "description": meta.get("description") or "",
                "source_id": meta.get("source_id") or "",
            }
        for h in hyperedges:
            members = [f"{book}:{m}" if prefix_book else m for m in h["members"]]
            key = tuple(sorted(set(members)))
            if len(key) < 2:
                continue
            for vid in key:
                degree[vid] += 1
            if key in merged:
                info = merged[key]
                info["merged"] += 1
                info["weight"] += h["weight"]
                continue
            merged[key] = {
                "merged": 1,
                "weight": h["weight"],
                "book": book,
                "text": h["text"],
                "source_id": h["source_id"],
                "entity_count": len(key),
            }

    used_v = sorted(set(degree) | {v for key in merged for v in key})
    for vid in used_v:
        meta = entity_meta.get(vid) or {}
        hg.add_v(vid, {
            "label": str(meta.get("label") or vid),
            "book": str(meta.get("book") or ""),
            # 注意：前端库按 entity_type 着色；不能用 "type" 字段。
            "entity_type": str(meta.get("entity_type") or "UNKNOWN"),
            "description": _clip(meta.get("description"), 160),
            "source_id": str(meta.get("source_id") or ""),
            "degree": degree.get(vid, 0),
        })

    for key, info in merged.items():
        hg.add_e(key, {
            "book": info["book"],
            "entity_count": info["entity_count"],
            "weight": round(info["weight"], 2),
            "merged": info["merged"],
            "text": info["text"],
            "source_id": info["source_id"],
        })

    n = max(1, len(merged))
    hub = [
        (vid, cnt, round(cnt / n, 4))
        for vid, cnt in degree.most_common()
        if cnt / n >= 0.5
    ]
    stats = {
        "mode": "hypergraphrag_entity_hyperedge",
        "books": books,
        "vertices": hg.num_v,
        "hyperedges": hg.num_e,
        "merged_hyperedges": sum(v["merged"] - 1 for v in merged.values()),
        "hub_entities": hub[:20],
        "top_entities": [
            (vid, cnt, round(cnt / n, 4)) for vid, cnt in degree.most_common(15)
        ],
    }
    return hg, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="把 HyperGraphRAG graphml 转成 HyperGraphDB 并可视化"
    )
    ap.add_argument("--book", default="htn", help="af/htn/hf/cad1/cad2/all，默认 htn")
    ap.add_argument("--hgr-root", default=str(DEFAULT_HGR_ROOT), help="HyperGraphRAG 产物根目录")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="输出目录")
    ap.add_argument("--max-entities", type=int, default=4000, help="每本书最多保留实体数，0=不限")
    ap.add_argument("--max-hyperedges", type=int, default=1200, help="每本书最多保留超边数，0=不限")
    ap.add_argument("--min-degree", type=int, default=1, help="实体至少出现在多少条超边中")
    ap.add_argument("--min-hyperedge-size", type=int, default=2, help="超边至少包含多少实体")
    ap.add_argument("--full", action="store_true", help="等价于 --max-entities 0 --max-hyperedges 0")
    ap.add_argument("--draw", action="store_true", help="生成后启动可视化服务")
    ap.add_argument("--port", type=int, default=8087, help="可视化端口，默认 8087")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    ap.add_argument("--hif", action="store_true", help="额外导出 HIF 交换格式")
    args = ap.parse_args(argv)

    raw = str(args.book or "htn").strip().lower()
    if raw in {"all", "全部", "*"}:
        books = list(BOOKS)
    else:
        books = [b.strip().lower() for b in raw.replace("，", ",").split(",") if b.strip()]
        unknown = [b for b in books if b not in BOOKS]
        if unknown:
            ap.error(f"未知 book：{unknown}；可选 {','.join(BOOKS)},all")
    if args.full:
        args.max_entities = 0
        args.max_hyperedges = 0

    hgr_root = Path(args.hgr_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    graph_data = {}
    per_book_stats = []
    for book in books:
        entities, hyperedges = load_book(book, hgr_root)
        kept_e, kept_h, stats = filter_graph(
            book, entities, hyperedges,
            max_entities=args.max_entities,
            max_hyperedges=args.max_hyperedges,
            min_degree=args.min_degree,
            min_hyperedge_size=args.min_hyperedge_size,
        )
        graph_data[book] = (kept_e, kept_h)
        per_book_stats.append(stats)
        print(
            f"[HyperGraphRAG] {book}: raw {len(entities)}实体/{len(hyperedges)}超边 → "
            f"kept {len(kept_e)}实体/{len(kept_h)}超边",
            flush=True,
        )

    hg, hg_stats = build_hgdb(books, graph_data, prefix_book=len(books) > 1)
    name = "全部" if len(books) > 1 else books[0]
    out_path = out_dir / f"{name}.hgdb"
    save(hg, out_path)
    stats_path = out_dir / f"{name}_可视化统计.json"
    report = {
        "source": str(hgr_root),
        "config": {
            "book": args.book,
            "max_entities": args.max_entities,
            "max_hyperedges": args.max_hyperedges,
            "min_degree": args.min_degree,
            "min_hyperedge_size": args.min_hyperedge_size,
        },
        "per_book": per_book_stats,
        "hgdb": hg_stats,
        "output": str(out_path),
    }
    stats_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.hif:
        hif_path = out_dir / f"{name}.hif.json"
        save_hif(hg, hif_path)
        print(f"[HyperGraphRAG] HIF 已导出：{hif_path}", flush=True)
    print(f"[HyperGraphRAG] HyperGraphDB 已保存：{out_path}", flush=True)
    print(f"[HyperGraphRAG] 统计已保存：{stats_path}", flush=True)
    print(
        f"[HyperGraphRAG] 顶点 {hg_stats['vertices']}，超边 {hg_stats['hyperedges']}，"
        f"合并 {hg_stats['merged_hyperedges']} 条同顶点集合超边",
        flush=True,
    )
    if hg_stats["hub_entities"]:
        print(
            "[HyperGraphRAG] 枢纽实体（≥50% 超边，前端会淡出）："
            + ", ".join(f"{n}({r:.0%})" for n, _, r in hg_stats["hub_entities"][:5]),
            flush=True,
        )

    if args.draw:
        draw(hg, port=args.port, open_browser=not args.no_browser, blocking=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
