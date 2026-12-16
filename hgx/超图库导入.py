# -*- coding: utf-8 -*-
"""把最终超图导入 Hypergraph-DB，并启动它的可视化界面。

为什么单独做一个 Hypergraph-DB 导出
-----------------------------------
Neo4j 是**属性图**，超边必须拆成“超边节点 + 若干二元关系”才能存进去，
看的时候看到的是一堆二部图，超边作为一个整体反而模糊了。

Hypergraph-DB 原生支持超边（``add_e(tuple, data)`` 就是“一组顶点构成一条超边”），
所以可以做到**变量是顶点、规则是超边**：一条规则在图上就是一条真正连接
多个变量的超边，而不是被拆成多条边。这更接近本项目的 VDH 表示。

两种投影模式
------------
**variable（默认，超图本义）**
    顶点 = 临床变量；超边 = 规则（前件变量集合 + 结论变量）。
    适合看“哪些变量被大量规则共享”“规则的多元前件长什么样”。

**rule（对偶/星型展开）**
    顶点 = 规则 ID；超边 = 变量（连接所有引用该变量的规则）。
    适合看“一个变量被哪些规则争夺”“同一结论下的规则簇”。
    规则很多时可用 ``--min-degree`` 只保留被足够多规则引用的变量。

数据模型上的一个约束
--------------------
Hypergraph-DB 用“顶点 ID 元组”唯一标识一条超边，而且**顺序无关**
（``('a','b','c')`` 与 ``('b','a','c')`` 是同一条）。所以：

* 超边键统一规范成 ``tuple(sorted(前件变量)) + (结论变量,)``；
* 两条签名完全相同的规则会合并成一条超边，它们的 ID 记在
  ``data["rule_ids"]`` 里，不会丢信息；
* 顶点必须先 ``add_v`` 再加超边，否则库会抛 ``AssertionError``。

命令行用法（主入口）：
    python main.py hgdb `
  --graph data/超图_智能体.json `
  --out out/智能体.hgdb `
  --draw --port 8080

    python main.py hgdb                 # 生成 out/hypergraph.hgdb 并打印统计
    python main.py hgdb --draw          # 生成后启动可视化（默认 8080 端口）
    python main.py hgdb --draw --port 9000 --no-browser
    python main.py hgdb --mode rule --min-degree 5
    python main.py hgdb --max-edges 300 --draw   # 大图先看一小部分
    python main.py hgdb --hif           # 同时导出 HIF 标准交换格式
"""
from __future__ import annotations

import socketserver
import threading
import urllib.request
import webbrowser
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

from . import 配置 as config

# 默认导出这些来源；兜底 是“转人工复核”的占位节点，默认排除。
DEFAULT_ORIGINS = ("guideline", "local", "global_audit", "interface",
                   "safety_exit", "agent")

# 变量名在这些情况下不可作为顶点 ID
_BAD_VARS = {"", "undefined", "none"}


def _require_hyperdb():
    """延迟导入 hyperdb；没安装时给出可执行的提示，而不是一串 traceback。"""
    try:
        from hyperdb import HypergraphDB  # noqa: PLC0415 - 可选依赖，延迟导入
        return HypergraphDB
    except ImportError as exc:  # pragma: no cover - 取决于运行环境
        raise RuntimeError(
            "没有安装 hypergraph-db。请先运行：\n"
            "    python -m pip install hypergraph-db\n"
            "文档：https://imoonlab.github.io/Hypergraph-DB/zh/"
        ) from exc


# --------------------------------------------------------------------------- #
# 公共小工具
# --------------------------------------------------------------------------- #
def _book_of(edge: dict) -> str:
    """从推荐编号判断规则属于哪本书，例如 ``AF-R001-0`` → ``AF``。"""
    rid = str(edge.get("recommendation_id") or "")
    if "-" in rid:
        return rid.split("-", 1)[0]
    return str(edge.get("guideline") or edge.get("guideline_short") or "UNK")


def _sample_evenly(edges: list[dict], k: int) -> list[dict]:
    """按指南分层等距采样，避免“前 N 条”全落在同一本书上。

    为什么必须分层：Hypergraph-DB 自带的可视化会把出现在 ≥50% 超边中的
    顶点判为枢纽并淡出，而前端会直接丢弃“淡出后只剩不到 2 个成员”的超边。
    原实现 ``edges[:300]`` 取的全是 AF 规则，``af_present`` 占到 56%，
    触发枢纽判定后画布几乎全空。全量 2454 条里它只占 10%，没有这个问题。

    采样后按原文档位置排序并打散书籍顺序，保证既覆盖四本指南，
    又不会因为某一类规则扎堆而再次造出枢纽。
    """
    if k >= len(edges):
        return list(edges)

    by_book: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, e in enumerate(edges):
        by_book[_book_of(e)].append((i, e))

    picked: list[tuple[int, dict]] = []
    for _book, items in sorted(by_book.items()):
        quota = max(1, round(k * len(items) / len(edges)))
        if quota >= len(items):
            chosen = items
        else:
            step = len(items) / quota
            chosen = [
                items[min(len(items) - 1, int(j * step))]
                for j in range(quota)
            ]
        picked.extend(chosen)

    # 配额取整后可能略有出入，按需要补齐或裁掉
    if len(picked) > k:
        picked = picked[:k]
    elif len(picked) < k:
        used = {id(x[1]) for x in picked}
        for i, e in enumerate(edges):
            if len(picked) >= k:
                break
            if id(e) not in used:
                picked.append((i, e))

    picked.sort(key=lambda x: x[0])
    return [e for _i, e in picked]


def _filter_edges(
    edges: list[dict],
    origins: tuple[str, ...] | None,
    max_edges: int | None,
) -> list[dict]:
    """按来源过滤，并可按指南分层限量。"""
    out = edges
    if origins:
        allowed = {o.strip() for o in origins if o.strip()}
        out = [e for e in out if str(e.get("origin") or "") in allowed]
    if max_edges and 0 < max_edges < len(out):
        out = _sample_evenly(out, max_edges)
    return out


def _var_names(edge: dict) -> tuple[str, ...]:
    """取一条规则涉及的全部变量（前件去重排序 + 结论）。"""
    tail = sorted({
        str(a.get("var") or "")
        for a in (edge.get("tail") or [])
        if str(a.get("var") or "") not in _BAD_VARS
    })
    head = str((edge.get("head") or {}).get("var") or "")
    if head in _BAD_VARS:
        return tuple(tail)
    return tuple(tail) + (head,)


def _edge_key(edge: dict) -> tuple[str, ...]:
    """超边的规范键：排序后的前件 + 结论。

    Hypergraph-DB 认为 ``('a','b')`` 和 ``('b','a')`` 是同一条超边，
    所以这里先排序保证两条语义相同的规则落到同一个键上。
    """
    return _var_names(edge)


def _clip(value, limit: int = 200) -> str:
    text = str(value or "")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _hub_risk(edges: list[dict]) -> list[tuple[str, int, float]]:
    """找出出现在 ≥50% 超边里的顶点。

    Hypergraph-DB 自带的可视化会把这些顶点判为“枢纽”并淡出，然后丢弃
    淡出后只剩不到 2 个成员的超边，画布会几乎全空。提前报出来，
    让用户知道该点“全部显示”还是该去掉 ``--max-edges``。
    """
    if not edges:
        return []
    counter: Counter = Counter()
    for e in edges:
        for name in _var_names(e):
            counter[name] += 1
    return [
        (name, n, round(n / len(edges), 4))
        for name, n in counter.most_common()
        if n / len(edges) >= 0.5
    ]


# --------------------------------------------------------------------------- #
# 模式一：变量为顶点，规则为超边
# --------------------------------------------------------------------------- #
def build_variable_mode(
    graph: dict,
    *,
    origins: tuple[str, ...] | None = DEFAULT_ORIGINS,
    max_edges: int | None = None,
) -> tuple[object, dict]:
    """变量为顶点、规则为超边。这是超图的本义。"""
    db_cls = _require_hyperdb()
    hg = db_cls()

    edges = _filter_edges(graph.get("hyperedges") or [], origins, max_edges)

    # 1) 先按规范键合并同签名规则
    merged: dict[tuple[str, ...], dict] = {}
    for e in edges:
        key = _edge_key(e)
        if not key:
            continue
        if key in merged:
            merged[key]["rule_ids"].append(str(e.get("id") or ""))
            merged[key]["origins"].add(str(e.get("origin") or ""))
            continue
        merged[key] = {
            "rule_ids": [str(e.get("id") or "")],
            "head": str((e.get("head") or {}).get("var") or ""),
            "kinds": {str(e.get("kind") or "")},
            "origins": {str(e.get("origin") or "")},
            "risks": {str(e.get("risk_level") or "")},
            "cor": str(e.get("cor") or ""),
            "loe": str(e.get("loe") or ""),
            "guard": e.get("guard") or {},
            "quote": _clip((e.get("head") or {}).get("quote"), 180),
            "rationale": _clip(e.get("rationale"), 180),
        }

    # 2) 统计变量角色，用来给顶点标度数
    var_meta = {str(v.get("name")): v for v in (graph.get("variables") or [])}
    as_tail: Counter = Counter()
    as_head: Counter = Counter()
    for key, info in merged.items():
        for name in key[:-1]:
            as_tail[name] += 1
        if info["head"]:
            as_head[info["head"]] += 1

    # 3) 先加顶点（Hypergraph-DB 要求超边的顶点必须已存在）
    used_vars = sorted(set(as_tail) | set(as_head))
    for name in used_vars:
        meta = var_meta.get(name) or {}
        hg.add_v(name, {
            "label": str(meta.get("label") or name),
            # 注意：这里**不能**用 "type" 字段。
            # G6 5.x 用 node.type 决定渲染哪种元素，一旦拿到 "boolean" 这种
            # 未注册的元素名，浏览器控制台就会刷
            # “The element boolean of node is not registered.”，
            # 画布直接空白。前端库 hypergraph-viz 自己约定的类型字段是
            # "entity_type"（默认 typeField="entity_type"），
            # 用它既避开 G6 的元素注册，又能让可视化按变量类型着色。
            "entity_type": str(meta.get("vtype") or "boolean"),
            "domain": str(meta.get("domain") or ""),
            "description": _clip(meta.get("description"), 160),
            "as_tail": as_tail.get(name, 0),
            "as_head": as_head.get(name, 0),
            "degree": as_tail.get(name, 0) + as_head.get(name, 0),
        })

    # 4) 再加超边
    for key, info in merged.items():
        if not key:
            continue
        hg.add_e(key, {
            "rule_ids": ",".join(info["rule_ids"][:12]),
            "rule_count": len(info["rule_ids"]),
            "head": info["head"],
            "kind": ",".join(sorted(k for k in info["kinds"] if k)),
            "origin": ",".join(sorted(o for o in info["origins"] if o)),
            "risk": ",".join(sorted(r for r in info["risks"] if r)),
            "cor": info["cor"],
            "loe": info["loe"],
            "priority": str((info.get("guard") or {}).get("priority", "")),
            "temporality": str((info.get("guard") or {}).get("temporality", "")),
            "quote": info["quote"],
            "rationale": info["rationale"],
        })

    stats = {
        "mode": "variable",
        "vertices": hg.num_v,
        "hyperedges": hg.num_e,
        "rules_selected": len(edges),
        "rules_merged": len(edges) - len(merged),
        "by_origin": dict(Counter(str(e.get("origin") or "") for e in edges)),
        "hub_variables": _hub_risk(edges),
        "top_variables": [
            (name, as_tail.get(name, 0) + as_head.get(name, 0))
            for name in sorted(
                set(as_tail) | set(as_head),
                key=lambda n: -(as_tail.get(n, 0) + as_head.get(n, 0)),
            )[:10]
        ],
    }
    return hg, stats


# --------------------------------------------------------------------------- #
# 模式二：规则为顶点，变量为超边
# --------------------------------------------------------------------------- #
def build_rule_mode(
    graph: dict,
    *,
    origins: tuple[str, ...] | None = DEFAULT_ORIGINS,
    max_edges: int | None = None,
    min_degree: int = 1,
) -> tuple[object, dict]:
    """规则为顶点、变量为超边（超图的对偶 / 星型展开）。

    一条超边 = “所有引用某个变量的规则”。这样能直接看出哪个变量被多少条
    规则争夺，以及同一变量下的规则簇有多大。

    ``min_degree`` 用来砍掉长尾变量。注意它同时作用于顶点：一条规则如果
    只连接到被砍掉的变量，就会变成孤立点，所以这里直接不添加这种规则。
    """
    db_cls = _require_hyperdb()
    hg = db_cls()

    edges = _filter_edges(graph.get("hyperedges") or [], origins, max_edges)
    by_id = {str(e.get("id") or ""): e for e in edges if e.get("id")}

    # 1) 先统计：变量 -> 引用它的规则集合，以及该变量当前件/结论的次数
    var_rules: dict[str, set[str]] = defaultdict(set)
    var_as_tail: Counter = Counter()
    var_as_head: Counter = Counter()
    for e in edges:
        rid = str(e.get("id") or "")
        if not rid:
            continue
        tails = {
            str(a.get("var") or "")
            for a in (e.get("tail") or [])
            if str(a.get("var") or "") not in _BAD_VARS
        }
        head = str((e.get("head") or {}).get("var") or "")
        for var in tails:
            var_rules[var].add(rid)
            var_as_tail[var] += 1
        if head and head not in _BAD_VARS:
            var_rules[head].add(rid)
            var_as_head[head] += 1

    # 2) 按度数筛变量，并只保留与这些变量相连的规则
    threshold = max(1, min_degree)
    kept_vars = {
        var: sorted(rids)
        for var, rids in var_rules.items()
        if len(rids) >= threshold
    }
    kept_rules: set[str] = set()
    for rids in kept_vars.values():
        kept_rules.update(rids)

    # 3) 顶点 = 保留下来的规则
    for rid in sorted(kept_rules):
        e = by_id.get(rid)
        if not e:
            continue
        head = e.get("head") or {}
        hg.add_v(rid, {
            "id": rid,
            "guideline": str(e.get("guideline") or ""),
            "section": _clip(e.get("section"), 80),
            "kind": str(e.get("kind") or ""),
            # 同样用 entity_type 而不是 type，理由见 variable 模式里的注释。
            "entity_type": str(e.get("kind") or "rule"),
            "origin": str(e.get("origin") or ""),
            "risk": str(e.get("risk_level") or ""),
            "cor": str(e.get("cor") or ""),
            "loe": str(e.get("loe") or ""),
            "head": str(head.get("var") or ""),
            "tail_count": len(e.get("tail") or []),
            "tail": ",".join(str(a.get("var")) for a in (e.get("tail") or [])),
            "recommendation_id": str(e.get("recommendation_id") or ""),
            "quote": _clip(head.get("quote"), 160),
        })

    # 4) 超边 = 变量
    for var in sorted(kept_vars):
        rids = kept_vars[var]
        hg.add_e(tuple(rids), {
            "variable": var,
            "rule_count": len(rids),
            "as_tail": var_as_tail.get(var, 0),
            "as_head": var_as_head.get(var, 0),
        })

    stats = {
        "mode": "rule",
        "vertices": hg.num_v,
        "hyperedges": hg.num_e,
        "rules_selected": len(edges),
        "hub_variables": [
            (var, len(rids), round(len(rids) / len(edges), 4))
            for var, rids in var_rules.items()
            if edges and len(rids) / len(edges) >= 0.5
        ],
        "variables_added": len(kept_vars),
        "variables_skipped_by_min_degree": len(var_rules) - len(kept_vars),
        "rules_dropped_isolated": len(by_id) - len(kept_rules),
        "min_degree": threshold,
        "by_origin": dict(Counter(str(e.get("origin") or "") for e in edges)),
        "top_variables": [
            (var, len(rids))
            for var, rids in sorted(var_rules.items(), key=lambda kv: -len(kv[1]))[:10]
        ],
    }
    return hg, stats


# --------------------------------------------------------------------------- #
# 落盘、HIF、统计
# --------------------------------------------------------------------------- #
def save(db, path: Path | None = None) -> Path:
    """把超图存成 ``.hgdb`` 文件，可下次直接 ``HypergraphDB(path)`` 打开。"""
    path = path or config.HGDB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    db.save(str(path))
    return path


def save_hif(db, path: Path | None = None) -> Path:
    """额外导出 HIF（Hypergraph Interchange Format）标准交换文件。"""
    path = path or (config.HGDB_PATH.parent / "hypergraph.hif.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    db.save_as_hif(str(path))
    return path


# --------------------------------------------------------------------------- #
# 可视化服务：把前端依赖本地化，避开 CDN 不可达导致画布空白
# --------------------------------------------------------------------------- #
# Hypergraph-DB 的页面依赖三个 unpkg 资源。国内网络下 g6.min.js（约 1.1 MB）
# 经常加载失败：React 面板能出来，但 G6 画布一片空白，看起来像“没有数据”。
# 这里把三个文件缓存到本地，模板改成相对路径，服务只读本地文件。
ASSET_SPECS: list[tuple[str, list[str]]] = [
    (
        "g6.min.js",
        [
            "https://unpkg.com/@antv/g6@5.0.49/dist/g6.min.js",
            "https://cdn.jsdelivr.net/npm/@antv/g6@5.0.49/dist/g6.min.js",
            "https://registry.npmmirror.com/@antv/g6/5.0.49/files/dist/g6.min.js",
        ],
    ),
    (
        "hypergraph-viz.explorer.global.js",
        [
            "https://unpkg.com/hypergraph-viz@0.2.0/dist/hypergraph-viz.explorer.global.js",
            "https://cdn.jsdelivr.net/npm/hypergraph-viz@0.2.0/dist/hypergraph-viz.explorer.global.js",
            "https://registry.npmmirror.com/hypergraph-viz/0.2.0/files/dist/hypergraph-viz.explorer.global.js",
        ],
    ),
    (
        "style.css",
        [
            "https://unpkg.com/hypergraph-viz@0.2.0/dist/style.css",
            "https://cdn.jsdelivr.net/npm/hypergraph-viz@0.2.0/dist/style.css",
            "https://registry.npmmirror.com/hypergraph-viz/0.2.0/files/dist/style.css",
        ],
    ),
    (
        "react.production.min.js",
        [
            "https://unpkg.com/react@18.3.1/umd/react.production.min.js",
            "https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js",
            "https://registry.npmmirror.com/react/18.3.1/files/umd/react.production.min.js",
        ],
    ),
    (
        "react-dom.production.min.js",
        [
            "https://unpkg.com/react-dom@18.3.1/umd/react-dom.production.min.js",
            "https://cdn.jsdelivr.net/npm/react-dom@18.3.1/umd/react-dom.production.min.js",
            "https://registry.npmmirror.com/react-dom/18.3.1/files/umd/react-dom.production.min.js",
        ],
    ),
]

# 模板里的 CDN 地址会被替换成 /assets/<文件名>
_CDN_REPLACEMENTS = {
    "https://unpkg.com/@antv/g6@5.0.49/dist/g6.min.js": "/assets/g6.min.js",
    "https://unpkg.com/hypergraph-viz@0.2.0/dist/hypergraph-viz.explorer.global.js":
        "/assets/hypergraph-viz.explorer.global.js",
    "https://unpkg.com/hypergraph-viz@0.2.0/dist/style.css": "/assets/style.css",
    "https://unpkg.com/react@18.3.1/umd/react.production.min.js":
        "/assets/react.production.min.js",
    "https://unpkg.com/react-dom@18.3.1/umd/react-dom.production.min.js":
        "/assets/react-dom.production.min.js",
}


def _download_first(urls: list[str], dest: Path) -> bool:
    """按顺序尝试多个镜像，成功一个就停。"""
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=25) as resp:
                data = resp.read()
            if len(data) > 1024:
                dest.write_bytes(data)
                return True
        except Exception:  # noqa: BLE001 - 单个镜像失败就换下一个
            continue
    return False


def ensure_assets(force: bool = False, quiet: bool = True) -> bool:
    """确保本地缓存了可视化所需的三个前端文件，并生成本地化模板。

    返回 ``True`` 表示本地资源齐备；``False`` 表示下载失败（此时调用方
    应回退到库自带的在线版本）。
    """
    asset_dir = config.HGDB_ASSET_DIR
    asset_dir.mkdir(parents=True, exist_ok=True)

    for name, urls in ASSET_SPECS:
        dest = asset_dir / name
        if dest.exists() and dest.stat().st_size > 1024 and not force:
            continue
        ok = _download_first(urls, dest)
        if not ok:
            return False
        if not quiet:
            print(f"  asset cached: {name} ({dest.stat().st_size // 1024} KB)", flush=True)

    template = asset_dir / "viewer.html"
    need_template = force or not template.exists()
    if not need_template:
        # 模板是早期版本生成的（还残留 CDN 地址）就重建，
        # 否则新增的 React 依赖不会被替换成本地路径。
        try:
            need_template = "unpkg.com" in template.read_text(encoding="utf-8")
        except OSError:
            need_template = True
    if need_template:
        try:
            from hyperdb import draw as _hd

            hd_file = str(getattr(_hd, "__file__", "") or "")
            if not hd_file:
                return False
            raw = (Path(hd_file).parent / "templates" / "hypergraph_viewer.html").read_text(
                encoding="utf-8"
            )
        except Exception:  # noqa: BLE001
            return False
        for cdn, local in _CDN_REPLACEMENTS.items():
            raw = raw.replace(cdn, local)
        template.write_text(raw, encoding="utf-8")
    return all((asset_dir / n).exists() for n, _ in ASSET_SPECS)


def _local_handler_class(db):
    """动态构造一个绑定到当前超图的 handler 类。

    在库自带的 ``HypergraphAPIHandler`` 上加两件事：

    1. ``/assets/*`` 静态资源路由——把前端文件从本地发出去，不依赖 CDN；
    2. 覆盖 ``_get_html_template``——返回把 CDN 地址换成本地路径的模板。
    """
    from hyperdb.draw import HypergraphAPIHandler

    class _Handler(HypergraphAPIHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(db, *args, **kwargs)

        def do_GET(self):  # noqa: N802 - 沿用 BaseHTTPRequestHandler 的命名
            path = urlparse(self.path).path
            if path.startswith("/assets/"):
                name = path.rsplit("/", 1)[-1]
                target = config.HGDB_ASSET_DIR / name
                if target.exists() and target.is_file():
                    body = target.read_bytes()
                    ctype = {
                        ".js": "application/javascript; charset=utf-8",
                        ".css": "text/css; charset=utf-8",
                    }.get(target.suffix, "application/octet-stream")
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "max-age=3600")
                    self.end_headers()
                    self.wfile.write(body)
                    return None
                self.send_response(404)
                self.end_headers()
                return None
            return super().do_GET()

        def _get_html_template(self) -> str:
            return (config.HGDB_ASSET_DIR / "viewer.html").read_text(encoding="utf-8")

    return _Handler


def serve(
    db, port: int = 8080, open_browser: bool = True
) -> tuple[socketserver.TCPServer, threading.Thread]:
    """用本地资源起一个可视化服务，返回 ``(server, thread)``。"""
    handler = _local_handler_class(db)
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    if open_browser:
        url = f"http://127.0.0.1:{port}"
        print(f"🚀 Hypergraph visualization server started: {url}")
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001 - 无图形界面时忽略
            pass
    return httpd, thread


def draw(
    db,
    port: int = 8080,
    open_browser: bool = True,
    blocking: bool = True,
    refresh_assets: bool = False,
) -> socketserver.TCPServer | None:
    """启动可视化服务。

    优先使用本地缓存的前端资源；缓存不完整或下载失败时回退到库自带的
    在线版本，保证任何网络环境下至少有一种能工作。

    ``blocking=True`` 时占住进程直到 Ctrl+C，这是命令行最直观的用法。
    """
    if ensure_assets(force=refresh_assets, quiet=False):
        httpd, thread = serve(db, port=port, open_browser=open_browser)
        print(f"📦 前端资源已本地化到 {config.HGDB_ASSET_DIR}")
        if not blocking:
            return httpd
        try:
            while thread.is_alive():
                thread.join(0.5)
        except KeyboardInterrupt:
            print("\n🛑 已停止可视化服务")
        finally:
            httpd.shutdown()
            httpd.server_close()
        return httpd

    print("⚠ 无法缓存前端资源，回退到 CDN 在线版本；若画布空白请检查 unpkg 是否可达")
    db.draw(port=port, open_browser=open_browser, blocking=blocking)
    return None


def describe(stats: dict) -> list[str]:
    """把统计信息整理成几行可直接打印的文本。"""
    lines = [
        f"模式          {stats.get('mode')}",
        f"顶点数        {stats.get('vertices', 0)}",
        f"超边数        {stats.get('hyperedges', 0)}",
        f"选中规则      {stats.get('rules_selected', 0)}",
    ]
    if stats.get("mode") == "variable":
        lines.append(f"同签名合并    {stats.get('rules_merged', 0)} 条")
    if stats.get("mode") == "rule":
        lines.append(f"变量超边      {stats.get('variables_added', 0)}")
        lines.append(f"低于度数跳过  {stats.get('variables_skipped_by_min_degree', 0)} 个变量")
        lines.append(f"孤立规则丢弃  {stats.get('rules_dropped_isolated', 0)} 条")
    by_origin = stats.get("by_origin") or {}
    if by_origin:
        lines.append(
            "来源分布      "
            + ", ".join(f"{k}={v}" for k, v in sorted(by_origin.items(), key=lambda kv: -kv[1]))
        )
    top = stats.get("top_variables") or []
    if top:
        label = "共享最多的变量" if stats.get("mode") == "variable" else "被最多规则引用的变量"
        lines.append(
            f"{label}  " + ", ".join(f"{name}({deg})" for name, deg in top)
        )
    hubs = stats.get("hub_variables") or []
    if hubs:
        lines.append(
            "⚠ 枢纽风险  "
            + ", ".join(
                f"{name}: {n}/{stats.get('rules_selected', 0)} ({rate:.1%})"
                for name, n, rate in hubs[:5]
            )
        )
        lines.append(
            "  可视化会把出现在 ≥50% 超边里的顶点判为枢纽并淡出，"
            "导致画布变空。请在右侧面板点“全部显示”，或去掉 --max-edges 导全量。"
        )
    return lines
