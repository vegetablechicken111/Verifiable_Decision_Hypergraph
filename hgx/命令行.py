# -*- coding: utf-8 -*-
"""命令行入口：``python main.py <命令> [参数]``。

本文件只做三件事：解析命令行参数、调用对应阶段的函数、把结果打印给用户。
真正的算法分别在 ``指南解析``、``extract``、``build``、``verify``、
``engine``、``export_neo4j``、``viz`` 和 ``report`` 中。

常用命令：

    python main.py doctor
    python main.py parse
    python main.py extract --workers 4 --limit 10
    python main.py build
    python main.py verify --minimality-limit 100
    python main.py export
    python main.py export --upload
    python main.py upload --dry-run
    python main.py run --patient data/patient.json --explain oac_recommended
    python main.py patient-template
    python main.py status
    python main.py all

``export`` 只生成本地文件；加 ``--upload`` 才会把文件通过 Bolt 写入 Neo4j。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import 构建 as build_mod
from . import (
    配置 as config, 推理引擎 as engine, 导出Neo4j as export_neo4j, 表格抽取 as extract, Neo4j导入 as neo4j_upload,
    指南解析, 患者 as patient_mod, 报告 as report, 不变量 as verify, 可视化 as viz,
)
from . import 校验 as validate_mod


def _say(msg: str) -> None:
    """立即打印一行输出；加 ``flush=True`` 是为了在长任务中实时看到进度。"""
    print(msg, flush=True)


def _do_upload(args) -> int:
    """执行 Neo4j 上传；失败时打印原因但不泄露密码。"""
    try:
        stats = neo4j_upload.upload(
            uri=getattr(args, "neo4j_uri", None),
            user=getattr(args, "neo4j_user", None),
            password=getattr(args, "neo4j_password", None),
            database=getattr(args, "neo4j_database", None),
            clear=getattr(args, "clear_neo4j", False),
            dry_run=getattr(args, "dry_run", False),
        )
    except Exception as exc:  # noqa: BLE001 - CLI 要把连接/导入错误完整告诉用户
        _say(f"neo4j upload failed: {exc}")
        return 2

    if stats.get("dry_run"):
        planned = stats["planned"]
        _say(f"neo4j connected: {stats['uri']} db={stats['database']} (dry-run, 未写入)")
        _say(f"planned nodes: {planned['nodes']}")
        _say(f"planned relationships: {planned['relationships']}")
    else:
        _say(f"neo4j uploaded: {stats['uri']} db={stats['database']}")
        _say(f"database nodes: {stats['actual']['nodes']}")
        _say(f"database relationships: {stats['actual']['relationships']}")
    return 0


def cmd_parse(args) -> int:
    """第一阶段：把指南 Markdown 解析成推荐记录，并写入 data/recommendations.json。"""
    recs = 指南解析.parse_all()
    path = 指南解析.save(recs)
    _say(f"parsed {len(recs)} recommendations -> {config.display_path(path)}")
    for g, n in 指南解析._count_by(recs, "guideline").items():
        _say(f"  {g:28s} {n}")
    return 0


def _select_book(recs, book: str | None):
    """按书/指南简称筛选推荐；不传就返回全部。"""
    if not book:
        return recs
    q = book.strip().lower()
    exact = [
        r for r in recs
        if q in {r.guideline_short.lower(), r.guideline.lower()}
    ]
    if exact:
        return exact
    return [
        r for r in recs
        if q in r.guideline.lower() or q in r.guideline_short.lower()
    ]


def cmd_extract(args) -> int:
    """第二阶段：调用本地大模型抽取知识。

    支持三种来源，用 ``--source`` 选择：

    * ``table``（默认，兼容旧行为）：只从推荐表格抽，660 条推荐 → 超边；
    * ``deep``：从 JSON 块级文本（局部）和 Markdown 章节文本（全局）两路
      并行抽取，覆盖表格之外的 83.5% 自然语言；
    * ``all``：三路都跑。

    ``--book AF`` 只抽某一本书；``--no-resume`` 忽略旧断点。
    ``--mock`` 不是单元测试里的假数据，而是“只允许读取磁盘缓存，绝不调用模型”。
    """
    source = getattr(args, "source", "table")
    all_recs = 指南解析.load()
    recs = _select_book(all_recs, args.book)

    if source in {"table", "all"} and not recs:
        books = sorted({r.guideline_short for r in all_recs})
        _say(f"no recommendations matched book={args.book!r}; available: {', '.join(books)}")
        return 2

    if not args.mock and source in {"deep", "all"}:
        from .双端模型 import DualEndpointClient

        client = DualEndpointClient(
            use_cache=not args.no_cache,
            mock=False,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            workers=args.workers,
        )
    else:
        client = extract.LLMClient(
            model=args.model,
            workers=args.workers,
            use_cache=not args.no_cache,
            mock=args.mock,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )
    if not args.mock:
        health = client.health()
        if not health.get("ok"):
            _say(f"LLM unreachable at {client.base_url}: {health.get('error')}")
            return 2
        _say(f"model: {client.model}  endpoint: {client.base_url}  workers: {client.workers}")

    if source in {"table", "all"}:
        rc = _extract_tables(args, recs, client)
        if rc:
            return rc
    if source in {"deep", "all"}:
        rc = _extract_deep(args, client)
        if rc:
            return rc
    return 0


def _extract_tables(args, recs, client) -> int:
    """表格路：把每条推荐编译成超边（原有流程）。"""
    _say(f"book: {args.book or 'ALL'}  recommendations: {len(recs)}")
    edges, summary = extract.extract_all(
        recs,
        client,
        limit=args.limit,
        resume=not args.no_resume,
        scope=args.book or "ALL",
        retry_errors=getattr(args, "retry_errors", False),
        max_tokens=args.max_tokens,
    )

    # 只抽一本书时：默认把这本书的新结果合并回全局文件，保留其他书。
    # 如果带了 --limit，这是调试数据，单独写一个文件，避免污染正式超边。
    save_path = None
    if args.book and args.limit:
        safe = "".join(ch if ch.isalnum() else "_" for ch in args.book)
        save_path = config.DATA_DIR / f"hyperedges_{safe}_limit{args.limit}.json"
        _say("debug extraction: 带 --limit，结果单独保存，不合并正式超边")
    elif args.book:
        try:
            existing, _ = extract.load()
        except FileNotFoundError:
            existing = []
        selected_shorts = {r.guideline_short for r in recs}
        kept = [e for e in existing if e.guideline not in selected_shorts]
        if kept:
            _say(
                f"merge: 保留其他指南 {len(kept)} 条，替换 {args.book} 的 {len(edges)} 条"
            )
        edges = kept + edges
        summary["edges"] = len(edges)
        summary["merged_existing"] = len(kept)
        summary["book_edges"] = len(edges) - len(kept)

    path = extract.save(edges, summary, save_path)
    _say(
        f"extracted {summary.get('book_edges', summary['edges'])} hyperedges from "
        f"{summary['recommendations']} recommendations in {summary['seconds']}s "
        f"-> {config.display_path(path)}"
    )
    if summary.get("merged_existing"):
        _say(f"global graph now has {summary['edges']} hyperedges "
             f"({summary['merged_existing']} kept from other books)")
    _say(
        f"checkpoint: {summary['checkpoint']}  "
        f"resumed {summary['resumed_batches']}/{summary['batches']} batches, "
        f"processed {summary['processed_batches']}"
    )
    if summary["error_count"]:
        _say(f"errors: {summary['error_count']}")
        for e in summary["errors"][:10]:
            _say(f"  {e}")
    pending = summary.get("pending_recommendations", 0)
    if pending:
        _say(
            f"仍有 {pending} 条推荐没抽出规则（已拆分重试过）；"
            f"可加 --retry-errors 只重跑这些批次"
        )
    return 0


def _extract_deep(args, client) -> int:
    """局部抽取 + 全局审计。

    章节树模式：小章节 = 局部块，大章节 = 全局审计块。
    所有局部块全局并行抽取，随后按大章节并行做全局审计（删错、去重、补漏）。

    切分方式由 ``--章节切分-mode`` 决定：

    * ``legacy``（默认）：按字数合并，产物写 ``data/local_units.json``；
    * ``章节树``：按章节树切，产物写 ``data/local_units_章节树.json`` 和
      ``data/hyperedges_deep_章节树.json``，旧文件一个字节都不动。
    """
    from . import 文本单元, 深度抽取

    # 三个开关都从「命令行 > 环境变量 > config 默认值」取值，然后写回 config，
    # 让 文本单元 / 章节树 / 章节切分 读到同一套设置（它们都通过 getattr(config, ...) 取值）。
    # apply_章节切分_mode 会同时把 DEEP_HYPEREDGES_JSON 切到 _章节树 文件——
    # 这样抽完就能直接 build，不会出现「抽了但 build 看不见」的断路。
    mode = config.apply_章节切分_mode(getattr(args, "章节切分_mode", None))
    source = getattr(args, "章节切分_source", None) or config.CHUNK_SOURCE
    section_source = getattr(args, "section_source", None) or config.SECTION_SOURCE
    if getattr(args, "merge_tiny", False):
        config.MERGE_TINY_GROUPS = True
    config.CHUNK_SOURCE = source
    config.SECTION_SOURCE = section_source

    章节树_mode = mode == "章节树"
    local_path = config.LOCAL_UNITS_TREE_JSON if 章节树_mode else config.LOCAL_UNITS_JSON
    global_path = config.GLOBAL_UNITS_TREE_JSON if 章节树_mode else config.GLOBAL_UNITS_JSON
    windows_path = config.GLOBAL_WINDOWS_TREE_JSON if 章节树_mode else None
    deep_path = config.DEEP_HYPEREDGES_JSON   # 已由 apply_章节切分_mode 指到正确文件

    _say(
        f"章节切分 mode: {mode}"
        + (f"  source: {source}  section: {section_source}" if 章节树_mode else "")
    )

    rebuild = getattr(args, "rebuild_units", False)
    # 单元文件记录了切分参数指纹，参数变了就自动重建。
    # 指纹里带 mode/source，所以 legacy ↔ 章节树 互切会自动重建，不会误用旧切片。
    stale = not 文本单元.units_are_current(local_path, mode, source)
    if rebuild or stale:
        if stale and not rebuild:
            _say("切分参数已变化，自动重建抽取单元 ...")
        else:
            _say("building units from document 章节树 ..." if 章节树_mode
                 else "building units from JSON blocks ...")
        local, glob, cstats = 文本单元.build_all(mode=mode, source=source)
        文本单元.save_units(
            local, glob, cstats,
            local_path=local_path, global_path=global_path, mode=mode, source=source,
        )
        _say(
            f"units: local {len(local)} ({cstats.get('local_chars', 0)} 字符) "
            f"-> {config.display_path(local_path)}"
        )
    else:
        local = 文本单元.load_units(local_path)
        _say(f"units: local {len(local)} (复用已有单元 {config.display_path(local_path)})")

    # 导出全局窗口，供 CPGPrompt / NICE2ASP 两个对照基线读取。
    # 这样三个项目的输入都覆盖全文，而不是只有本项目读全文、对照组只读表格推荐。
    win_path = 文本单元.save_windows(
        local, path=windows_path, mode=mode, source=source,
    )
    _say(f"windows: {win_path.name} 已更新（按大章节归组）" if 章节树_mode
         else f"windows: {win_path.name} 已更新")

    # 按书筛选
    if args.book:
        recs = _select_book(指南解析.load(), args.book)
        shorts = {r.guideline_short for r in recs}
        local = [u for u in local if u.guideline_short in shorts]
        _say(f"book filter {args.book}: local {len(local)}")

    group_count = len(文本单元.build_groups(local)) if 章节树_mode else \
        (len(local) + 7) // 8
    _say(
        f"deep audit: {len(local)} 个局部单元，归为 {group_count} 个全局审计块；"
        f"局部块全局并行抽取，随后按块并行全局审计"
    )

    edges, stats = 深度抽取.extract_with_audit(
        local,
        client,
        limit=args.limit,
        resume=not args.no_resume,
        workers=args.workers,
    )
    path = 深度抽取.save(edges, stats, path=deep_path)
    _say(f"build 将读取: {config.display_path(config.DEEP_HYPEREDGES_JSON)}")

    audit = stats.get("audit") or {}
    _say(
        f"  groups: {stats.get('groups', 0)} (续跑 {stats.get('resumed', 0)}, "
        f"错误 {stats.get('error_count', 0)})"
    )
    _say(
        f"  audit: 删错 {audit.get('wrong_dropped', 0)} 条, "
        f"去重 {audit.get('duplicates_dropped', 0)} 条, "
        f"补漏 {audit.get('missing_added', 0)} 条"
        f"（补漏被拒 {audit.get('missing_rejected', 0)}）, "
        f"校验失败 {audit.get('audit_failed', 0)} 组"
    )
    _say(
        f"  audit: 补前件 {audit.get('incomplete_added', 0)} 个原子"
        f"（被拒 {audit.get('incomplete_rejected', 0)}, "
        f"已存在跳过 {audit.get('incomplete_skipped_existing', 0)}）"
    )
    _say(
        f"deep edges total {len(edges)} -> {config.display_path(path)}  "
        f"({stats.get('seconds', 0)}s)"
    )
    return 0


def cmd_audit_切分审计(args) -> int:
    """只读自检：不调用模型，检查切分结构与引文是否会被打穿。

    在花钱重跑抽取之前先跑这个。三项检查的含义见 ``hgx/audit_切分审计.py`` 顶部。
    """
    from . import 切分审计

    mode = config.apply_章节切分_mode(getattr(args, "章节切分_mode", None))
    source = getattr(args, "章节切分_source", None) or config.CHUNK_SOURCE
    config.CHUNK_SOURCE = source
    result = 切分审计.report(
        mode=mode,
        source=source,
        limit_docs=getattr(args, "limit_docs", None),
        edges_path=None,
    )
    for line in 切分审计.format_report(result):
        _say(line)
    if getattr(args, "json_out", None):
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = json.loads(json.dumps(result, default=str))
        for d in (clean.get("structure") or {}).get("docs", []):
            d.pop("_章节树", None)
            d.pop("_章节切分s", None)
            d.pop("_oversized", None)
        path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        _say(f"-> {path}")
    return 0


def cmd_build(args) -> int:
    """第三阶段：把抽取出的超边、人工接口层、变量表和依赖图组装成最终超图。

    额外做三件事（见 hgx/上下文.py、hgx/fusion.py、hgx/validate.py）：
    全局上下文补全、跨块融合、全局一致性校验。加 ``--fuse-llm`` 才会用模型
    做章节级关系抽取，默认只跑零成本的确定性部分。

    ``--章节切分-mode 章节树`` 时读取 ``hyperedges_deep_章节树.json``；不带这个参数时
    读取旧文件。环境变量 ``HGX_CHUNK_MODE=章节树`` 等价。
    """
    mode = config.apply_章节切分_mode(getattr(args, "章节切分_mode", None))
    if mode == "legacy":
        # 防呆：刚抽完 章节树 却忘了带 --章节切分-mode 章节树，是这一段最容易踩的坑。
        # 现象是「图看起来完全没变」，而且没有任何报错——比直接失败更难查。
        章节树_path = config.DEEP_HYPEREDGES_TREE_JSON
        legacy_path = config.DEEP_HYPEREDGES_JSON
        if 章节树_path.exists() and (
            not legacy_path.exists()
            or 章节树_path.stat().st_mtime > legacy_path.stat().st_mtime
        ):
            _say(
                "警告：hyperedges_deep_章节树.json 比 hyperedges_deep.json 新。"
                "如果刚跑完 章节树 模式抽取，请改用 python main.py build --章节切分-mode 章节树"
            )
    if mode == "章节树" and not config.DEEP_HYPEREDGES_JSON.exists():
        _say(
            f"错误：章节树 模式需要 {config.display_path(config.DEEP_HYPEREDGES_JSON)}，"
            "但文件不存在。请先跑 python main.py extract --source deep --章节切分-mode 章节树"
        )
        return 1
    _say(f"读取局部抽取结果: {config.display_path(config.DEEP_HYPEREDGES_JSON)}")
    data = build_mod.build(
        fuse_llm=getattr(args, "fuse_llm", False),
        postprocess=getattr(args, "postprocess", "deterministic"),
        out_path=getattr(args, "out", None),
        nlp_workers=getattr(args, "nlp_workers", 6),
        nlp_limit=getattr(args, "nlp_limit", None),
        nlp_no_cache=getattr(args, "nlp_no_cache", False),
    )
    meta = data["meta"]
    _say(
        f"built graph {meta['graph_id']}: {meta['total']} hyperedges "
        f"({meta['extracted']} table + {meta.get('local_edges', 0)} local + "
        f"{meta.get('global_edges', 0)} global 抽取前 / "
        f"{meta['兜底']} 兜底 + {meta['interface']} interface + "
        f"{meta['safe_exits_generated']} safe-exit), "
        f"{meta['variables']} variables, {meta['dependency_arcs']} dependency arcs"
    )
    _say(
        f"  after dedupe by origin: {meta.get('by_origin', {})}"
    )
    qr = meta.get("引文对齐") or {}
    vn = meta.get("value_normalization") or {}
    _say(
        f"repairs: quote {qr.get('repaired', 0)}/{qr.get('checked', 0)} repaired, "
        f"values {vn.get('atoms_changed', 0)} changed, "
        f"postprocess={meta.get('postprocess', 'deterministic')}"
    )
    _say(
        f"SCC: {meta['scc']['components']} components, "
        f"giant {meta['scc']['giant_size']} ({meta['scc']['giant_share']:.1%}), "
        f"in cycles {meta['scc']['in_cycle']}"
    )

    # 第六到第八阶段：上下文补全、跨块融合、一致性校验。
    ctx = meta.get("上下文", {})
    if ctx:
        _say(
            f"context: {ctx.get('sections')} sections, "
            f"{ctx.get('rules')} rules placed, "
            f"largest section {ctx.get('largest_section')}"
        )
    fus = meta.get("fusion", {})
    if fus:
        by_rel = fus.get("by_rel") or {}
        rel_txt = ", ".join(f"{k}={v}" for k, v in list(by_rel.items())[:5])
        _say(
            f"fusion: {fus.get('total_links', 0)} links "
            f"(deterministic {fus.get('deterministic_links', 0)}, "
            f"llm {fus.get('llm_links', 0)}) {rel_txt}"
        )
        align = fus.get("entity_alignment") or {}
        if align.get("suspicious_count"):
            _say(
                f"  entity alignment: {align['suspicious_count']} 对变量名疑似指同一概念，"
                f"明细见 data/global_links.json 同级输出"
            )
    val = meta.get("validation", {})
    if val:
        _say(validate_mod.summary_line(val))

    return 0


def cmd_verify(args) -> int:
    """第四阶段：检查四条不变量和反事实必要性，结果写入 out/invariants.json。"""
    v = verify.verify(minimality_limit=args.minimality_limit)
    _say(verify.summary_line(v))
    _say(f"-> {config.display_path(config.INVARIANTS_JSON)}")
    return 0


def cmd_export(args) -> int:
    """第六阶段：生成 Neo4j 导入文件、离线 HTML 和 Markdown 报告。

    默认只写本地文件；加 ``--upload`` 后会在导出完成后自动连接 Neo4j 并导入。
    """
    data = build_mod.load_graph()
    neo = export_neo4j.export(data)
    html = viz.render(data)
    inv = (
        json.loads(config.INVARIANTS_JSON.read_text(encoding="utf-8"))
        if config.INVARIANTS_JSON.exists()
        else verify.verify(graph_data=data)
    )
    md = report.build_report(data, inv)
    _say(f"neo4j: {config.display_path(Path(neo['dir']))}  {neo['counts']}")
    _say(f"html : {config.display_path(html)}")
    _say(f"report: {config.display_path(md)}")
    if getattr(args, "upload", False):
        return _do_upload(args)
    return 0


def cmd_upload(args) -> int:
    """把已经生成的 ``out/neo4j/*.csv`` 上传到 Neo4j。"""
    if not config.NEO4J_DIR.exists():
        _say(f"no CSV directory: {config.display_path(config.NEO4J_DIR)}; run `python main.py export` first")
        return 2
    return _do_upload(args)


def cmd_hgdb(args) -> int:
    """把超图导入 Hypergraph-DB（原生超边）并可选启动可视化。

    和 Neo4j 的区别：Neo4j 是属性图，超边必须拆成“超边节点 + 二元关系”；
    Hypergraph-DB 原生支持超边，所以这里能直接用“变量是顶点、规则是超边”
    的方式存，超边在图上是完整的一条，而不是散成多条边。
    """
    from . import 超图库导入 as hgdb

    if getattr(args, "graph", None):
        import json
        from pathlib import Path as _Path

        data = json.loads(_Path(args.graph).read_text(encoding="utf-8"))
    else:
        data = build_mod.load_graph()
    # 默认排除 兜底 占位节点；显式传 --origins 时才完全按用户给的来。
    origins = (
        tuple(o.strip() for o in args.origins.split(",") if o.strip())
        if args.origins
        else hgdb.DEFAULT_ORIGINS
    )

    try:
        if args.mode == "rule":
            db, stats = hgdb.build_rule_mode(
                data,
                origins=origins,
                max_edges=args.max_edges,
                min_degree=args.min_degree,
            )
        else:
            db, stats = hgdb.build_variable_mode(
                data, origins=origins, max_edges=args.max_edges
            )
    except RuntimeError as exc:
        _say(str(exc))
        return 2

    _say(f"hypergraph-db: {args.mode} 模式")
    for line in hgdb.describe(stats):
        _say(f"  {line}")

    if args.no_save:
        _say("  --no-save：只在内存里建图，不写文件")
    else:
        path = hgdb.save(db, Path(args.out) if args.out else None)
        _say(f"  saved -> {config.display_path(path)}")
        if args.hif:
            hif = hgdb.save_hif(db)
            _say(f"  hif   -> {config.display_path(hif)}")

    if args.draw:
        _say(f"  draw  -> http://127.0.0.1:{args.port}  （Ctrl+C 退出）")
        try:
            hgdb.draw(
                db,
                port=args.port,
                open_browser=not args.no_browser,
                blocking=True,
                refresh_assets=getattr(args, "refresh_assets", False),
            )
        except KeyboardInterrupt:
            _say("  可视化服务已停止")
    return 0


def cmd_patient_template(args) -> int:
    """从当前超图生成患者 JSON 模板，方便外部病历/手工填写。"""
    data = build_mod.load_graph()
    edges = [build_mod.Hyperedge.from_dict(d) for d in data["hyperedges"]]
    template = patient_mod.make_template(edges)
    out = config.DATA_DIR / "patient_template.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    _say(f"patient template: {config.display_path(out)} ({len(template)} variables)")
    return 0


def cmd_run(args) -> int:
    """在患者事实上运行三值逻辑正向链推理，并可解释某个结论。"""
    data = build_mod.load_graph()
    edges = [build_mod.Hyperedge.from_dict(d) for d in data["hyperedges"]]
    if args.patient:
        patient, unrecognized = patient_mod.load_patient(args.patient)
    else:
        patient, unrecognized = patient_mod.normalize_patient(report.DEMO_PATIENT)
    if unrecognized:
        _say(f"unrecognized patient fields: {', '.join(unrecognized)}")
    cov = patient_mod.coverage(edges, patient)
    _say(
        f"patient facts: {cov['provided_variables']}/{cov['required_variables']} "
        f"required variables ({cov['coverage_rate']:.1%})"
    )
    if cov["missing"]:
        _say(
            "missing (top): "
            + ", ".join(f"{m['var']}({m['rules']})" for m in cov["missing"][:12])
        )
    result = engine.solve(edges, patient, max_iter=args.max_iter)

    _say("input:")
    _say(json.dumps(patient, ensure_ascii=False, indent=2))
    _say("")
    _say(f"fired {len(result.fired)} hyperedges -> {len(result.derivations)} conclusions")
    _say("")
    rows = sorted(result.derivations.values(), key=lambda d: (-d.depth, d.var))
    for d in rows[: args.top]:
        _say(f"  d{d.depth}  {d.var:42s} = {str(d.value)[:28]:28s}  [{d.rule}]")
    if result.conflicts:
        _say("")
        _say(f"conflicts ({len(result.conflicts)}):")
        for c in result.conflicts[:10]:
            _say(f"  {c['var']}: {c['old']} -> {c['new']} ({c['resolved_by']})")
    if result.blocked:
        _say("")
        _say(f"blocked by unknown values ({len(result.blocked)}):")
        for b in result.blocked[:8]:
            missing = ", ".join(d["var"] for d in b["detail"][:3])
            _say(f"  {b['rule']} -> {b['head_var']} needs {missing}")
    if args.explain:
        _say("")
        _say(json.dumps(result.explain(args.explain), ensure_ascii=False, indent=2))
    return 0


def cmd_status(args) -> int:
    """只读检查：列出各阶段产物是否存在、文件大小以及大模型缓存条目数。"""
    for label, path in [
        ("recommendations", config.RECOMMENDATIONS_JSON),
        ("hyperedges", config.HYPEREDGES_JSON),
        ("graph", config.GRAPH_JSON),
        ("invariants", config.INVARIANTS_JSON),
        ("report", config.REPORT_MD),
        ("html", config.HTML_PATH),
    ]:
        mark = "ok " if path.exists() else "-- "
        size = f"{path.stat().st_size:>9,} B" if path.exists() else ""
        _say(f"{mark}{label:16s} {size}  {config.display_path(path)}")
    cache = list(config.CACHE_DIR.glob("*/*.json")) if config.CACHE_DIR.exists() else []
    _say(f"    llm cache       {len(cache):>9,} entries")
    checkpoints = list(config.CHECKPOINT_DIR.glob("*.json")) if config.CHECKPOINT_DIR.exists() else []
    _say(f"    extract 断点    {len(checkpoints):>9,} files")
    return 0


def cmd_doctor(args) -> int:
    """环境自检：确认本地大模型接口可达、目标模型已加载、指南文件齐全。"""
    env = config.load_env()
    client = extract.LLMClient(workers=1, use_cache=False)
    health = client.health()
    _say(f"endpoint : {env['local_api_base']}")
    _say(f"model    : {env['local_api_model']}")
    _say(f"api key  : {'set' if env.get('local_api_key') else 'MISSING'}")
    _say(f"reachable: {health.get('ok')}")
    if health.get("ok"):
        ids = health.get("models") or []
        _say(f"served   : {len(ids)} models, loaded target present: {env['local_api_model'] in ids}")
    else:
        _say(f"error    : {health.get('error')}")
    _say(f"guideline files: {len(config.guideline_files())}")
    for f in config.guideline_files():
        _say(f"  {config.display_path(f)}")
    neo = config.neo4j_settings()
    _say(f"neo4j    : {neo['uri']} db={neo['database']} password={'set' if neo['password'] else 'MISSING'}")
    return 0 if health.get("ok") else 1


def cmd_all(args) -> int:
    """按顺序跑完整流水线：parse -> extract -> build -> verify -> export。

    如果传入 ``--upload``，``cmd_export`` 会在生成文件后继续上传 Neo4j。
    """
    t0 = time.time()
    cmd_parse(args)
    rc = cmd_extract(args)
    if rc:
        return rc
    cmd_build(args)
    cmd_verify(args)
    rc = cmd_export(args)
    if rc:
        return rc
    _say(f"done in {time.time() - t0:.0f}s")
    return 0


def cmd_judge_eval(args) -> int:
    """第七阶段（只读）：固定锚清单 + LLM 裁判的可比指标评测。

    参数整体透传给 ``hgx/judge_eval.py``，因为它自己有一套子命令
    （anchors / verify / plan / run / check / report）。
    """
    from . import 裁判评测 as judge_eval

    rest = list(getattr(args, "judge_args", None) or [])
    return judge_eval.main(rest or ["plan"])


def cmd_edit_eval(args) -> int:
    """只读：逐条评判编辑账本，写 out/edit_eval.json / .md。"""
    from . import 编辑评判 as eval_edits

    argv = ["--n", str(args.n), "--workers", str(args.workers),
            "--methods", *args.methods]
    if args.json:
        argv += ["--json", args.json]
    if args.md:
        argv += ["--md", args.md]
    return eval_edits.main(argv)


def _add_neo4j_args(sp, *, include_upload: bool) -> None:
    """给 export/all/upload 复用同一组 Neo4j 连接参数。"""
    if include_upload:
        sp.add_argument("--upload", action="store_true", help="生成文件后立即上传 Neo4j")
    sp.add_argument("--neo4j-uri", default=None, help="Bolt URI，默认读 NEO4J_URI")
    sp.add_argument("--neo4j-user", default=None, help="Neo4j 用户名，默认 neo4j")
    sp.add_argument("--neo4j-password", default=None,
                    help="Neo4j 密码；建议改用 NEO4J_PASSWORD，避免留在命令历史")
    sp.add_argument("--neo4j-database", default=None, help="数据库名，默认 neo4j")
    sp.add_argument("--clear-neo4j", action="store_true",
                    help="导入前删除本项目的 6 类节点，避免旧关系残留")
    sp.add_argument("--dry-run", action="store_true", help="只测试连接并统计待导入数量，不写库")


def main(argv: list[str] | None = None) -> int:
    """解析参数并分派到上面的 ``cmd_*`` 函数；不传命令时打印帮助。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    # judge-eval / edit-eval 有自己完整的子命令和 --help，直接整体转交，
    # 不要让外层 argparse 用 REMAINDER 抢参数（否则 `judge-eval --help` 会失效）。
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:1] == ["judge-eval"]:
        from . import 裁判评测 as judge_eval

        return judge_eval.main(raw[1:])
    if raw[:1] == ["edit-eval"]:
        from . import 编辑评判 as eval_edits

        return eval_edits.main(raw[1:])
    if raw[:1] in (["vdh-low"], ["推理低参与"]):
        from .推理模块 import 推理低参与 as vdh_low

        return vdh_low.main(raw[1:])
    if raw[:1] in (["疑难评测"], ["hard-eval"]):
        from .推理模块 import 疑难评测 as hard_eval

        return hard_eval.main(raw[1:])
    if raw[:1] in (["向量库"], ["vector-db"]):
        from .推理模块 import 向量库 as vector_db

        return vector_db._main(raw[1:])
    if raw[:1] in (["基准推理"], ["bench-infer"]):
        from .基准评测 import 推理入口 as bench_infer

        return bench_infer.main(raw[1:])
    if raw[:1] in (["基准评测"], ["bench-eval"]):
        from .基准评测 import 评测入口 as bench_eval

        return bench_eval.main(raw[1:])

    p = argparse.ArgumentParser(
        prog="hypergraph",
        description="把临床指南编译成可验证的决策超图；export 默认只生成文件，--upload 才写 Neo4j。",
        epilog=(
            "示例：\n"
            "  python main.py doctor\n"
            "  python main.py extract --book AF              # 只抽第一本书\n"
            "  python main.py extract --workers 4 --limit 10\n"
            "  python main.py export              # 只生成文件\n"
            "  python main.py export --upload     # 生成后自动上传 Neo4j\n"
            "  python main.py upload --dry-run    # 只检查连接和待导入数量\n"
            "  python main.py run --explain oac_recommended\n"
            "  python main.py patient-template    # 生成患者 JSON 模板\n"
            "\nNeo4j 密码请用 NEO4J_PASSWORD 环境变量或 .env，不要写进源码。\n"
            "单元测试：python -m unittest discover -s tests"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd")

    sp = sub.add_parser("parse", help="解析指南 Markdown，生成推荐记录 JSON")
    sp.set_defaults(func=cmd_parse)

    sp = sub.add_parser(
        "切分审计",
        help="只读自检：检查按章节树切分是否安全（不调用模型、不写抽取产物）",
    )
    sp.add_argument("--章节切分-mode", choices=["legacy", "章节树"], default=config.CHUNK_MODE,
                    help="要检查的切分方式，默认当前配置")
    sp.add_argument("--章节切分-source", choices=["auto", "json", "markdown"], default=config.CHUNK_SOURCE,
                    help="章节树 模式的输入源")
    sp.add_argument("--limit-docs", type=int, default=None, help="只检查前 N 本指南")
    sp.add_argument("--json-out", default=None, help="把完整结果另存为 JSON")
    sp.set_defaults(func=cmd_audit_切分审计)

    sp = sub.add_parser("extract", help="用本地大模型抽取知识（表格推荐 / 块级局部 + 全局校验 / 全部）")
    sp.add_argument("--source", choices=["table", "deep", "all"], default="table",
                    help="抽取来源：table=只抽推荐表格（旧行为）；deep=块级局部+全局审计；all=三路都跑")
    sp.add_argument("--章节切分-mode", choices=["legacy", "章节树"], default=config.CHUNK_MODE,
                    help="切分方式：legacy=按字数合并（默认，行为与旧版一致）；"
                         "章节树=按章节树切，产物写 *_章节树.json，不改旧文件")
    sp.add_argument("--章节切分-source", choices=["auto", "json", "markdown"], default=config.CHUNK_SOURCE,
                    help="章节树 模式的输入源：auto=JSON 优先、缺失时用 Markdown；json/markdown=强制一种")
    sp.add_argument("--section-source", choices=["legacy", "章节树"], default=config.SECTION_SOURCE,
                    help="section 字段来源：legacy=复刻旧行为（保证 A/B 只差切分）；章节树=真实章标题")
    sp.add_argument("--merge-tiny", action="store_true",
                    help="把章尾不足 3 个单元的窗口并进同一章的上一组（默认关闭）")
    sp.add_argument("--rebuild-units", action="store_true",
                    help="强制重建局部/全局抽取单元（改了切分逻辑时使用）")
    sp.add_argument("--book", "--guideline", dest="book", default=None,
                    help="只抽一本书：AF/HF/HTN/CAD，或目录名如 Atrial_Fibrillation")
    sp.add_argument("--limit", type=int, default=None, help="只处理前 N 个批次，用于调试")
    sp.add_argument("--workers", type=int, default=4, help="并发调用数，默认 4")
    sp.add_argument("--model", default=None, help="覆盖 .env 中的模型名")
    sp.add_argument("--max-tokens", type=int, default=extract.MAX_TOKENS, help="单次生成的最大 token 数")
    sp.add_argument("--reasoning-effort", default=None,
                    help="覆盖 .env：none|minimal|low|medium|high|max|xhigh")
    sp.add_argument("--no-cache", action="store_true", help="禁用大模型回答的磁盘缓存")
    sp.add_argument("--no-resume", action="store_true", help="忽略断点，从头开始抽（缓存仍可用）")
    sp.add_argument("--retry-errors", action="store_true",
                    help="只重跑“上次跑完但仍有推荐没抽出来”的批次，不影响其他批次")
    sp.add_argument("--mock", action="store_true", help="只读取缓存，绝不调用大模型；未命中则报错")
    sp.set_defaults(func=cmd_extract)

    sp = sub.add_parser("build", help="组装超图、依赖图、SCC，并做上下文补全/跨块融合/一致性校验")
    sp.add_argument("--章节切分-mode", choices=["legacy", "章节树"], default=config.CHUNK_MODE,
                    help="读哪一路局部抽取结果：章节树=hyperedges_deep_章节树.json；"
                         "legacy=hyperedges_deep.json（默认）")
    sp.add_argument("--fuse-llm", action="store_true",
                    help="额外用模型做章节级规则关系抽取（默认只跑确定性融合，不调模型）")
    sp.add_argument("--postprocess", choices=["deterministic", "none", "nlp"],
                    default="deterministic",
                    help="""后处理方式（三选一）：
  deterministic = 老的关键词/正则（占位方法）
  none          = 不做任何语义后处理（对照组）
  nlp           = 用 embedding+rerank+decision 做后处理（实验组）
例：python main.py build --postprocess nlp --out data/hypergraph.nlppost.json""")
    sp.add_argument("--out", default=None,
                    help="""输出图路径，默认 data/hypergraph.json。
做对照时三张图分开写，别互相覆盖：
  data/hypergraph.nopost.json
  data/hypergraph.det.json
  data/hypergraph.nlppost.json""")
    sp.add_argument("--nlp-workers", type=int, default=6,
                    help="nlp 后处理的并发数。只影响速度，不影响结果")
    sp.add_argument("--nlp-limit", type=int, default=None,
                    help="nlp 后处理每步最多判多少条，调试时用（如 40）；默认全量")
    sp.add_argument("--nlp-no-cache", action="store_true",
                    help="不用 data/nlp_cache，所有判定真实重跑（想强制重算时加这个）")
    sp.set_defaults(func=cmd_build)

    sp = sub.add_parser("verify", help="检查四条不变量和反事实必要性")
    sp.add_argument("--minimality-limit", type=int, default=None, help="反事实审计最多检查前 N 条规则")
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("export", help="生成 Neo4j CSV/Cypher、HTML 和报告；--upload 时自动写库")
    _add_neo4j_args(sp, include_upload=True)
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("hgdb", help="把超图导入 Hypergraph-DB（原生超边）并可视化")
    sp.add_argument("--mode", choices=["variable", "rule"], default="variable",
                    help="variable=变量为顶点、规则为超边（默认，超图本义）；"
                         "rule=规则为顶点、变量为超边（对偶视图）")
    sp.add_argument("--graph", default=None,
                    help="指定要可视化的超图 JSON，默认读构建产物；如 data/超图_智能体.json")
    sp.add_argument("--out", default=None, help=".hgdb 输出路径，默认 out/hypergraph.hgdb")
    sp.add_argument("--origins", default=None,
                    help="只导这些来源，逗号分隔，如 guideline,local,global_audit；"
                         "默认全部（不含 兜底 占位）")
    sp.add_argument("--max-edges", type=int, default=None,
                    help="最多导多少条超边，用于大图先看一小部分")
    sp.add_argument("--min-degree", type=int, default=1,
                    help="rule 模式下只保留被至少 N 条规则引用的变量，默认 1")
    sp.add_argument("--draw", action="store_true", help="生成后启动可视化服务")
    sp.add_argument("--port", type=int, default=8080, help="可视化端口，默认 8080")
    sp.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    sp.add_argument("--refresh-assets", action="store_true",
                    help="强制重新下载可视化前端资源（g6 / React / hypergraph-viz）到 out/hgdb_assets")
    sp.add_argument("--hif", action="store_true", help="同时导出 HIF 标准交换文件")
    sp.add_argument("--no-save", action="store_true", help="只建内存图并打印统计，不写文件")
    sp.set_defaults(func=cmd_hgdb)

    sp = sub.add_parser("upload", help="把 out/neo4j 下的 CSV 自动导入 Neo4j")
    _add_neo4j_args(sp, include_upload=False)
    sp.set_defaults(func=cmd_upload)

    sp = sub.add_parser("patient-template", help="生成患者事实 JSON 模板")
    sp.set_defaults(func=cmd_patient_template)

    sp = sub.add_parser("run", help="对患者事实运行正向链推理")
    sp.add_argument("--patient", default=None, help="患者事实 JSON 文件；不传则使用内置示例患者")
    sp.add_argument("--explain", default=None, help="解释某个推导出的变量名")
    sp.add_argument("--top", type=int, default=30, help="最多显示多少个结论，默认 30")
    sp.add_argument("--max-iter", type=int, default=60, help="正向链最大迭代轮数，默认 60")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("status", help="查看各阶段产物是否存在以及缓存条目数")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("doctor", help="检查本地大模型接口和输入指南文件")
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser(
        "judge-eval",
        help="可比指标评测（子命令：all/anchors/plan/run/report，见 judge-eval --help）",
    )
    sp.set_defaults(func=lambda a: 0)

    sp = sub.add_parser(
        "edit-eval",
        help="编辑级评判（参数见 edit-eval --help）",
    )
    sp.set_defaults(func=lambda a: 0)

    sp = sub.add_parser("all", help="依次执行 parse、extract、build、verify、export")
    sp.add_argument("--source", choices=["table", "deep", "all"], default="table",
                    help="透传给 extract：table=推荐表格；deep=块级局部+全局审计；all=三路")
    sp.add_argument("--章节切分-mode", choices=["legacy", "章节树"], default=config.CHUNK_MODE,
                    help="透传给 extract：legacy=按字数；章节树=按章节树")
    sp.add_argument("--章节切分-source", choices=["auto", "json", "markdown"], default=config.CHUNK_SOURCE,
                    help="透传给 extract：章节树 模式的输入源")
    sp.add_argument("--section-source", choices=["legacy", "章节树"], default=config.SECTION_SOURCE,
                    help="透传给 extract：section 字段来源")
    sp.add_argument("--merge-tiny", action="store_true",
                    help="透传给 extract：章尾小组并入上一组")
    sp.add_argument("--rebuild-units", action="store_true",
                    help="透传给 extract：强制重建局部/全局单元")
    sp.add_argument("--book", "--guideline", dest="book", default=None,
                    help="透传给 extract：只抽一本书")
    sp.add_argument("--limit", type=int, default=None, help="透传给 extract：只处理前 N 个批次")
    sp.add_argument("--workers", type=int, default=4, help="透传给 extract 的并发数")
    sp.add_argument("--model", default=None, help="透传给 extract 的模型名")
    sp.add_argument("--max-tokens", type=int, default=extract.MAX_TOKENS, help="透传给 extract 的最大 token 数")
    sp.add_argument("--reasoning-effort", default=None, help="透传给 extract 的推理强度")
    sp.add_argument("--no-cache", action="store_true", help="透传给 extract：禁用缓存")
    sp.add_argument("--no-resume", action="store_true", help="透传给 extract：忽略断点从头抽")
    sp.add_argument("--retry-errors", action="store_true",
                    help="透传给 extract：只重跑有残留错误的批次")
    sp.add_argument("--mock", action="store_true", help="透传给 extract：只读取缓存")
    sp.add_argument("--minimality-limit", type=int, default=None, help="透传给 verify 的反事实审计上限")
    sp.add_argument("--fuse-llm", action="store_true",
                    help="透传给 build：额外用模型做章节级规则关系抽取")
    _add_neo4j_args(sp, include_upload=True)
    sp.set_defaults(func=cmd_all)

    args = p.parse_args(argv)
    if not getattr(args, "func", None):
        p.print_help()
        return 1
    config.ensure_dirs()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
