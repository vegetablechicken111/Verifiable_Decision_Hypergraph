# -*- coding: utf-8 -*-
"""命令行入口：``python main.py <命令> [参数]``。

本文件只做三件事：解析命令行参数、调用对应阶段的函数、把结果打印给用户。
真正的算法分别在 ``parse_guidelines``、``extract``、``build``、``verify``、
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

from . import build as build_mod
from . import (
    config, engine, export_neo4j, extract, neo4j_upload,
    parse_guidelines, patient as patient_mod, report, verify, viz,
)
from . import validate as validate_mod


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
    recs = parse_guidelines.parse_all()
    path = parse_guidelines.save(recs)
    _say(f"parsed {len(recs)} recommendations -> {config.display_path(path)}")
    for g, n in parse_guidelines._count_by(recs, "guideline").items():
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
    all_recs = parse_guidelines.load()
    recs = _select_book(all_recs, args.book)

    if source in {"table", "all"} and not recs:
        books = sorted({r.guideline_short for r in all_recs})
        _say(f"no recommendations matched book={args.book!r}; available: {', '.join(books)}")
        return 2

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
    """局部抽取 + 全局校验的串行流水线。

    每 8 个局部单元为一组：组内 8 个并行抽，组后立刻用整组原文做一次审计，
    审计结论直接用来删错、去重、补漏。组与组之间串行。
    """
    from . import corpus, deep_extract

    rebuild = getattr(args, "rebuild_units", False)
    # 单元文件记录了切分参数指纹，参数变了就自动重建。
    stale = not corpus.units_are_current(config.LOCAL_UNITS_JSON)
    if rebuild or stale:
        if stale and not rebuild:
            _say("切分参数已变化，自动重建抽取单元 ...")
        else:
            _say("building units from JSON blocks ...")
        local, glob, cstats = corpus.build_all()
        corpus.save_units(local, glob, cstats)
        _say(f"units: local {len(local)} ({cstats.get('local_chars', 0)} 字符)")
    else:
        local = corpus.load_units(config.LOCAL_UNITS_JSON)
        _say(f"units: local {len(local)} (复用已有单元)")

    # 导出全局窗口，供 CPGPrompt / NICE2ASP 两个对照基线读取。
    # 这样三个项目的输入都覆盖全文，而不是只有本项目读全文、对照组只读表格推荐。
    win_path = corpus.save_windows(local)
    _say(f"windows: {win_path.name} 已更新（每 8 个局部单元一组）")

    # 按书筛选
    if args.book:
        recs = _select_book(parse_guidelines.load(), args.book)
        shorts = {r.guideline_short for r in recs}
        local = [u for u in local if u.guideline_short in shorts]
        _say(f"book filter {args.book}: local {len(local)}")

    group_size = 8
    group_count = (len(local) + group_size - 1) // group_size
    _say(
        f"deep audit: {len(local)} 个局部单元，每 {group_size} 个一组（共 {group_count} 组）；"
        f"组内并行抽取，组后全局校验"
    )

    edges, stats = deep_extract.extract_with_audit(
        local,
        client,
        group_size=group_size,
        limit=args.limit,
        resume=not args.no_resume,
        workers=args.workers,
    )
    path = deep_extract.save(edges, stats)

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
        f"deep edges total {len(edges)} -> {config.display_path(path)}  "
        f"({stats.get('seconds', 0)}s)"
    )
    return 0


def cmd_build(args) -> int:
    """第三阶段：把抽取出的超边、人工接口层、变量表和依赖图组装成最终超图。

    额外做三件事（见 hgx/contextualize.py、hgx/fusion.py、hgx/validate.py）：
    全局上下文补全、跨块融合、全局一致性校验。加 ``--fuse-llm`` 才会用模型
    做章节级关系抽取，默认只跑零成本的确定性部分。
    """
    data = build_mod.build(fuse_llm=getattr(args, "fuse_llm", False))
    meta = data["meta"]
    _say(
        f"built graph {meta['graph_id']}: {meta['total']} hyperedges "
        f"({meta['extracted']} table + {meta.get('local_edges', 0)} local + "
        f"{meta.get('global_edges', 0)} global 抽取前 / "
        f"{meta['fallback']} fallback + {meta['interface']} interface + "
        f"{meta['safe_exits_generated']} safe-exit), "
        f"{meta['variables']} variables, {meta['dependency_arcs']} dependency arcs"
    )
    _say(
        f"  after dedupe by origin: {meta.get('by_origin', {})}"
    )
    _say(
        f"repairs: quote {meta['quote_repair']['repaired']}/"
        f"{meta['quote_repair']['checked']} repaired, "
        f"values {meta['value_normalization']['atoms_changed']} changed"
    )
    _say(
        f"SCC: {meta['scc']['components']} components, "
        f"giant {meta['scc']['giant_size']} ({meta['scc']['giant_share']:.1%}), "
        f"in cycles {meta['scc']['in_cycle']}"
    )

    # 第六到第八阶段：上下文补全、跨块融合、一致性校验。
    ctx = meta.get("contextualize", {})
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

    sp = sub.add_parser("extract", help="用本地大模型抽取知识（表格推荐 / JSON局部+Markdown全局两路 / 全部）")
    sp.add_argument("--source", choices=["table", "deep", "all"], default="table",
                    help="抽取来源：table=只抽推荐表格（旧行为）；deep=JSON块级局部+Markdown章节全局，两路并行；all=三路都跑")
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
    sp.add_argument("--fuse-llm", action="store_true",
                    help="额外用模型做章节级规则关系抽取（默认只跑确定性融合，不调模型）")
    sp.set_defaults(func=cmd_build)

    sp = sub.add_parser("verify", help="检查四条不变量和反事实必要性")
    sp.add_argument("--minimality-limit", type=int, default=None, help="反事实审计最多检查前 N 条规则")
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("export", help="生成 Neo4j CSV/Cypher、HTML 和报告；--upload 时自动写库")
    _add_neo4j_args(sp, include_upload=True)
    sp.set_defaults(func=cmd_export)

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

    sp = sub.add_parser("all", help="依次执行 parse、extract、build、verify、export")
    sp.add_argument("--source", choices=["table", "deep", "all"], default="table",
                    help="透传给 extract：table=推荐表格；deep=两路并行；all=三路")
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
