# -*- coding: utf-8 -*-
"""切分自检：**不调用模型**，只回答三个问题。

1. **结构对不对**：每本书建出几章、切出几个局部块、块长分布如何、
   有没有块跨越了不同的父节点；
2. **窗口对不对**：8 块拼成的审计窗口有几个、有多少个跨章
   （旧行为实测 56% 跨章，树模式的目标是 0）；
3. **引文会不会被打穿**：拿现有的 ``hyperedges_deep.json``，看每个原子的
   ``quote`` 在新的局部块里还能不能找到——这一步在花钱重跑模型之前就能做。

为什么把它单独做成一个命令
--------------------------
切法一改，最贵的成本不是代码，而是「跑一遍模型要几十分钟」。所以先用零成本的
统计确认切法没问题，再去花钱。命令：

    python main.py audit-chunking
    python main.py audit-chunking --chunk-mode tree --chunk-source markdown
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import chunk as chunk_mod
from . import config, corpus, tree as tree_mod
from .quote_repair import best_window

# MinerU 会把参考文献角标写成 ``$^{1}$`` / ``^{2,3}`` / ``_{x}``。
# 这些标记在引文里常常被模型省略，所以比较之前先整体删掉，否则会全是假阳性。
_SUPERSCRIPT_RE = re.compile(r"\$?\^\{[^}]*\}?|\$?_\{[^}]*\}?|\$")


def _norm(s: str) -> str:
    """与 verify._norm 同口径的归一化，并额外去掉上下标记号和 LaTeX 命令。

    为什么多做这两步：MinerU 的推荐表里大量出现 ``\\sim``、``\\mathrm{y}``、
    ``CHA_2 DS _{2}`` 这类写法，旧引文往往把标记抄成了别的样子。不先抹掉它们，
    「引文找不到」里会混进大量假阳性，掩盖真正的跨块问题。
    """
    cleaned = _SUPERSCRIPT_RE.sub(" ", s or "")
    cleaned = re.sub(r"\\[a-zA-Z]+", " ", cleaned)
    cleaned = cleaned.replace("{", " ").replace("}", " ")
    return re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()


def _pct(values: list[int], q: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]


def doc_report(
    mode: str = "tree",
    source: str = "auto",
    limit_docs: int | None = None,
) -> dict:
    """逐文档统计树结构与局部块。"""
    from .parse_guidelines import GUIDELINE_META

    docs: list[dict] = []
    folders = sorted({p.parent.name for p in config.PARSED_DIR.glob("*/*")})
    if limit_docs:
        folders = folders[:limit_docs]

    for folder in folders:
        meta = GUIDELINE_META.get(folder, {"short": folder[:3].upper()})
        short = meta["short"]
        picked = corpus._pick_source_doc(config.PARSED_DIR / folder, source)
        for path, src in picked:
            try:
                t = tree_mod.from_source(path, folder, short)
            except Exception as exc:  # noqa: BLE001 - 自检要把坏文件也报出来
                docs.append({"doc": path.name, "error": str(exc)})
                continue
            chunks = chunk_mod.chunk_local(t)
            st = chunk_mod.check_local(t, chunks)
            chapters = t.chapters()
            numbered = [c for c in chapters if c.num]
            docs.append({
                "doc": path.stem,
                "source": src,
                "chapters": len(chapters),
                "numbered_chapters": len(numbered),
                "nodes": t.meta.get("numbered_nodes", 0),
                "blocks": t.meta.get("blocks", 0),
                "chars": t.meta.get("chars", 0),
                "skipped_tables": t.meta.get("skipped_tables", 0),
                "pruned_empty_nodes": t.meta.get("pruned_empty_nodes", 0),
                "reparented_nodes": t.meta.get("reparented_nodes", 0),
                "local_chunks": st["chunks"],
                "chars_p50": st["chars_p50"],
                "chars_p90": st["chars_p90"],
                "chars_max": st["chars_max"],
                "non_contiguous": st["non_contiguous_chunks"],
                "duplicated_blocks": st["duplicated_blocks"],
                "missing_blocks": st["missing_blocks"],
                "noise_blocks_excluded": st["noise_blocks_excluded"],
                "oversized_chunks": st["oversized_chunks"],
                "_oversized": st["oversized_examples"],
                "_tree": t,
                "_chunks": chunks,
            })
    return {"mode": mode, "source": source, "docs": docs}


def window_report(
    mode: str = "tree", source: str = "auto", limit_docs: int | None = None,
) -> dict:
    """统计 8 块窗口：数量、字符分布、跨章数。"""
    local, _glob, _stats = corpus.build_all(limit_docs=limit_docs, mode=mode, source=source)
    groups = corpus.build_groups(local)

    cross = 0
    chapter_of_group: dict[str, set[int]] = {}
    for idx, g in enumerate(groups):
        chapters = {str(u.meta.get("chapter") or "") for u in g.local_units if u.meta.get("chapter")}
        if len(chapters) > 1:
            cross += 1
        for ch in chapters:
            chapter_of_group.setdefault(ch, set()).add(idx)
    split = sum(1 for idxs in chapter_of_group.values() if len(idxs) > 1)

    sizes = [g.meta.get("char_count", len(g.text)) for g in groups]
    return {
        "mode": mode,
        "source": source,
        "units": len(local),
        "groups": len(groups),
        "cross_chapter_groups": cross,
        "cross_chapter_rate": round(cross / max(1, len(groups)), 4),
        # 「真正的硬指标」：有多少章被拆到了两个以上窗口里。
        "chapters": len(chapter_of_group),
        "split_chapters": split,
        "chars_p50": _pct(sizes, 0.5),
        "chars_p90": _pct(sizes, 0.9),
        "chars_max": max(sizes) if sizes else 0,
    }


def quote_regression(
    edges_path: Path | None = None,
    mode: str = "tree",
    source: str = "auto",
    limit_docs: int | None = None,
    max_examples: int = 20,
) -> dict:
    """引文回归：现有超边的 quote 还能不能落在某个新的局部块里。

    分成三档，因为「找不到」有三种完全不同的原因：

    * **verbatim**：归一化后能在同一个局部块里逐字找到——安全；
    * **repairable**：找不到，但 ``quote_repair.best_window`` 能在该块里定位到
      对应窗口（模型改写了措辞、省略了角标）——下游 ``quote_repair`` 会兜住；
    * **at_risk**：既不逐字、也修不回来——这类才是换切法真正打穿的原子。

    只报第三档的比率，才是诚实的「换切法会不会破坏 I1」。
    """
    path = Path(edges_path or config.DEEP_HYPEREDGES_JSON)
    if not path.exists():
        return {"error": f"没找到 {config.display_path(path)}，跳过引文回归"}

    data = json.loads(path.read_text(encoding="utf-8"))
    edges = data.get("hyperedges", [])

    # 每本书 → 该书的全部局部块（归一化后）
    by_book: dict[str, list[str]] = {}
    for folder in sorted({p.parent.name for p in config.PARSED_DIR.glob("*/*")}):
        from .parse_guidelines import GUIDELINE_META
        short = GUIDELINE_META.get(folder, {"short": folder[:3].upper()})["short"]
        for doc_path, src in corpus._pick_source_doc(config.PARSED_DIR / folder, source):
            t = tree_mod.from_source(doc_path, folder, short)
            for c in chunk_mod.chunk_local(t):
                by_book.setdefault(short, []).append(_norm(t.text_of(c.block_idx)))
    if limit_docs:
        keep = set(sorted(by_book)[:limit_docs])
        by_book = {k: v for k, v in by_book.items() if k in keep}

    checked = verbatim = repairable = at_risk = 0
    examples: list[dict] = []
    for e in edges:
        if e.get("origin") == "interface":
            continue
        book = str(e.get("guideline_short") or e.get("guideline") or "")
        pools = by_book.get(book) or []
        for atom in list(e.get("tail") or []) + [e.get("head") or {}]:
            quote = str(atom.get("quote") or "")
            if not quote:
                continue
            needle = _norm(quote)
            if not needle:
                continue
            checked += 1
            if any(needle in hay for hay in pools):
                verbatim += 1
                continue
            # 只在「前几个词能对上」的块里试修复，避免 4388 × 264 次全量模糊匹配。
            key = " ".join(needle.split()[:5])
            cand = [hay for hay in pools if key and key in hay]
            if any(best_window(hay, quote) is not None for hay in cand):
                repairable += 1
                continue
            at_risk += 1
            if len(examples) < max_examples:
                examples.append({
                    "rule": e.get("id"),
                    "var": atom.get("var"),
                    "quote": quote[:90],
                })
    return {
        "checked_slots": checked,
        "verbatim": verbatim,
        "repairable": repairable,
        "quote_at_risk": at_risk,
        "risk_rate": round(at_risk / max(1, checked), 4),
        "examples": examples,
    }


def report(
    mode: str = "tree",
    source: str = "auto",
    limit_docs: int | None = None,
    edges_path: Path | None = None,
) -> dict:
    """跑完全部三项检查，返回一份可以直接打印的汇总。"""
    struct = doc_report(mode, source, limit_docs)
    windows = window_report(mode, source, limit_docs)
    regression = quote_regression(edges_path, mode, source, limit_docs)
    return {"structure": struct, "windows": windows, "quotes": regression}


def format_report(result: dict) -> list[str]:
    """把 report() 的结果排版成若干行中文。"""
    lines: list[str] = []
    struct = result.get("structure") or {}
    docs = struct.get("docs") or []
    lines.append(f"== 结构（mode={struct.get('mode')} source={struct.get('source')}）==")
    lines.append(
        f"{'文档':34s} {'章':>3s} {'编号节点':>5s} {'块':>5s} {'局部块':>5s} "
        f"{'p50':>6s} {'p90':>6s} {'max':>6s} {'缺块':>4s} {'跨父':>4s}"
    )
    for d in docs:
        if d.get("error"):
            lines.append(f"{d['doc'][:34]:34s}  ERROR: {d['error']}")
            continue
        lines.append(
            f"{d['doc'][:34]:34s} {d['chapters']:>3d} {d['nodes']:>5d} {d['blocks']:>5d} "
            f"{d['local_chunks']:>5d} {d['chars_p50']:>6d} {d['chars_p90']:>6d} "
            f"{d['chars_max']:>6d} {d['missing_blocks']:>4d} {d['non_contiguous']:>4d}"
        )
        if d.get("oversized_chunks"):
            lines.append(
                f"    超上限块 {d['oversized_chunks']} 个（单个版面块本身过大，"
                f"不在句子中间硬切）：" +
                ", ".join(f"{x['chars']}字/{x['chapter'][:16]}" for x in
                          (d.get("_oversized") or []))
            )

    w = result.get("windows") or {}
    lines.append("")
    lines.append("== 审计窗口（每 8 个局部块一组）==")
    lines.append(
        f"局部块 {w.get('units')} → 窗口 {w.get('groups')}；"
        f"含多章的窗口 {w.get('cross_chapter_groups')} "
        f"({w.get('cross_chapter_rate', 0):.1%})；"
        f"被拆开的章 {w.get('split_chapters')}/{w.get('chapters')}；"
        f"字符 p50 {w.get('chars_p50')} / p90 {w.get('chars_p90')} / max {w.get('chars_max')}"
    )

    q = result.get("quotes") or {}
    lines.append("")
    lines.append("== 引文回归（现有超边的 quote 是否还能落在单个局部块里）==")
    if q.get("error"):
        lines.append(q["error"])
    else:
        lines.append(
            f"检查 {q.get('checked_slots')} 个槽位：逐字命中 {q.get('verbatim')}，"
            f"可修复 {q.get('repairable')}，"
            f"打穿（quote_at_risk）{q.get('quote_at_risk')} "
            f"({q.get('risk_rate', 0):.2%})"
        )
        for ex in q.get("examples") or []:
            lines.append(f"  - {ex['rule']}  {ex['var']}: {ex['quote']}")
        lines.append(
            "  说明：打穿项里有一部分引文本来就来自推荐表（表格按设计不进入局部块，"
            "由表格路单独处理），属于预期；重抽后引文按新块生成，不会继承这些偏差。"
        )
    return lines
