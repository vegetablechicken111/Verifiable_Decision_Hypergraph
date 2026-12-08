# -*- coding: utf-8 -*-
"""第三阶段：跨块知识融合（Cross-chunk Integration / Entity Resolution）。

为什么需要这一阶段
------------------
局部抽取一次只看 8 条推荐，所以它抽出来的是“一条一条彼此独立的规则”。
但临床上规则是连着的：A 的结论往往是 B 的前提，B 又可能是 A 的例外。
这些耦合信息在局部抽取里必然丢失，以前只能靠人工在 ``linkage.py`` 里
写 32 条跨指南接口规则来补。

这一阶段做两件事：

1. **实体对齐（Entity Resolution）**
   检查有没有“同一个临床概念被写成两个变量名”的情况。变量名归一已经在
   ``registry`` 里做过一轮，这里再做一次基于词元重叠的复查，只报告不自动合并，
   因为自动合并一旦出错会悄悄改变规则语义。

2. **跨块关系发现（Cross-chunk Integration）**
   * 确定性部分：规则 A 的结论变量出现在规则 B 的前件里，就建一条
     ``enables`` 链接。不调用模型，零成本。
   * 模型部分（可选开关）：把**同一章节**的规则放在一起给模型，让它指出
     ``exception`` / ``requires`` / ``conflicts`` 这类确定性规则发现不了的关系。
     每条关系都必须带原文引文，引文找不到就丢弃。

为什么按章节做全局抽取，而不是整本书
------------------------------------
整本书一次性给模型会有“中间内容被忽略”（lost in the middle）风险；
章节通常只有几条到十几条规则，既完整又不至于太长，是全局视角的合适粒度。

命令行用法：

    python main.py build                     # 只做确定性融合
    python main.py build --fuse-llm          # 额外用模型做章节级关系抽取
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import config, registry
from .extract import locate_quote
from .schema import LINK_TYPES, Hyperedge, RuleLink

SYSTEM = (
    "You identify relationships BETWEEN clinical guideline rules. "
    "Reply with JSON only, no prose."
)

PROMPT = """RULES FROM ONE SECTION OF A CLINICAL GUIDELINE

{rules}

TASK
Find relationships between these rules that are clearly supported by the rule text.
Do not invent relationships. If nothing is clearly related, return an empty list.

Allowed rel values:
- enables: the conclusion of one rule is a condition (tail) of another
- exception: one rule is an exception or exclusion of another
- requires: one rule requires the conclusion of another to be established first
- conflicts: two rules give opposite values for the same decision
- same_decision: two rules address the same clinical decision with different wording

Reply with exactly this JSON shape:
{{"links":[{{"from":"RULE_ID","to":"RULE_ID","rel":"enables","quote":"exact substring copied from one rule text","rationale":"short reason"}}]}}

Return at most {max_links} links. Omit anything you are not confident about.
"""


# --------------------------------------------------------------------------- #
# 实体对齐
# --------------------------------------------------------------------------- #
def _stem(token: str) -> str:
    """粗粒度词干化，只剥离常见英文后缀。

    为什么需要它：``oac_recommended`` 和 ``oac_recommendation`` 其实是
    同一个决策，但拆成词元后一个是 ``recommended``、一个是 ``recommendation``，
    直接算重叠会被判成“不相似”。剥掉 ``-ed`` / ``-ation`` 以后两者都变成
    ``recommend``，才能正确识别成同一概念。

    这里故意写得很保守：只处理几个高频后缀，而且要求剩余部分至少还有
    3 个字符，避免把 ``af``、``hf`` 这类短变量名误伤。
    """
    for suffix in ("ation", "ition", "ment", "ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def align_entities(edges: list[Hyperedge]) -> dict:
    """检查“同一概念、两个变量名”的可疑分裂。

    做法是把变量名拆成词元（用下划线分开的小词），再找词元高度重叠的变量对。
    比如 ``oac_recommended`` 和 ``oac_recommendation`` 会命中。
    这里**只报告，不合并**：合并是改动语义的操作，应该由人确认。
    """
    names = sorted({a.var for e in edges for a in e.tail} | {e.head.var for e in edges})

    # 倒排索引：词元 -> 出现了这个词元的变量名。只比较共享词元的变量，避免两两全比。
    by_token: dict[str, set[str]] = defaultdict(set)
    for name in names:
        for token in registry._tokens(name):
            by_token[token].add(name)

    suspicious: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for group in by_token.values():
        if len(group) < 2 or len(group) > 16:
            continue
        ordered = sorted(group)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                a, b = ordered[i], ordered[j]
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                # 用词干算重叠，这样 recommended / recommendation 才能对上。
                ta = {_stem(t) for t in registry._tokens(a)}
                tb = {_stem(t) for t in registry._tokens(b)}
                if not ta or not tb:
                    continue
                jaccard = len(ta & tb) / len(ta | tb)
                if jaccard >= 0.6:
                    suspicious.append({
                        "a": a,
                        "b": b,
                        "jaccard": round(jaccard, 3),
                    })

    suspicious.sort(key=lambda x: -x["jaccard"])
    return {
        "variables": len(names),
        "suspicious_count": len(suspicious),
        "suspicious_pairs": suspicious[:60],
    }


# --------------------------------------------------------------------------- #
# 确定性关系：结论变量出现在别的前件里
# --------------------------------------------------------------------------- #
def aligned_links(edges: list[Hyperedge]) -> list[RuleLink]:
    """规则 A 的结论变量出现在规则 B 的前件里，就建一条 ``enables`` 链接。

    这和 ``graph.build_dependency`` 里的依赖弧是同一份结构信息，区别在于
    这里保留了“经由哪个变量、引文是什么”，方便导出到 Neo4j 和写进校验报告。
    """
    # 倒排：变量名 -> 把它当前件的规则列表。
    consumers: dict[str, list[tuple[Hyperedge, object]]] = defaultdict(list)
    for edge in edges:
        for atom in edge.tail:
            consumers[atom.var].append((edge, atom))

    links: list[RuleLink] = []
    for edge in edges:
        for target, atom in consumers.get(edge.head.var, []):
            if target.id == edge.id:
                continue
            links.append(
                RuleLink(
                    src=edge.id,
                    dst=target.id,
                    rel="enables",
                    quote=getattr(atom, "quote", "") or edge.head.quote,
                    rationale=f"{edge.head.var} 出现在 {target.id} 的前件里",
                    origin="aligned",
                    meta={"via": edge.head.var},
                )
            )
    return links


# --------------------------------------------------------------------------- #
# 模型关系：按章节做全局上下文抽取
# --------------------------------------------------------------------------- #
def _format_rule(edge: Hyperedge) -> str:
    tail = ", ".join(a.text() for a in edge.tail)
    return (
        f"{edge.id} [COR {edge.cor or '-'}|LOE {edge.loe or '-'}]\n"
        f"  IF {tail}\n"
        f"  THEN {edge.head.text()}\n"
        f"  TEXT: {edge.text[:420]}"
    )


def _sections(edges: list[Hyperedge], max_section_size: int) -> list[list[Hyperedge]]:
    """按章节分组，再按大小切片，返回“一次模型调用看一组”的列表。"""
    buckets: dict[str, list[Hyperedge]] = defaultdict(list)
    for edge in edges:
        key = edge.meta.get("section_key") or f"{edge.guideline}::{(edge.section or '').strip()}"
        buckets[key].append(edge)

    chunks: list[list[Hyperedge]] = []
    for key in sorted(buckets):
        group = sorted(buckets[key], key=lambda e: (e.meta.get("order", 0), e.id))
        for i in range(0, len(group), max_section_size):
            chunks.append(group[i : i + max_section_size])
    return chunks


def llm_links(
    edges: list[Hyperedge],
    client,
    *,
    max_section_size: int = 10,
    max_sections: int | None = None,
    max_links: int = 8,
    quiet: bool = False,
) -> tuple[list[RuleLink], dict]:
    """按章节让模型指出规则间关系，返回 ``(链接列表, 统计)``。

    关键约束（也是防止模型编造的三道闸门）：

    1. ``from`` / ``to`` 必须是**本次给了模型的那几条规则**的编号，
       模型不能凭空指向一个不存在的规则；
    2. ``rel`` 必须在允许的枚举里；
    3. ``quote`` 必须能在两端规则的原文里真正找到（用和抽取阶段相同的
       引文定位函数）。找不到的链接直接丢弃并计数。

    只有同时过这三道闸门的链接才会进入结果。
    """
    stats = {
        "llm_sections": 0,
        "llm_links": 0,
        "llm_rejected_unknown_rule": 0,
        "llm_rejected_bad_rel": 0,
        "llm_rejected_no_quote": 0,
        "llm_failed": 0,
    }

    chunks = _sections(edges, max_section_size)
    if max_sections:
        chunks = chunks[:max_sections]

    by_id = {e.id: e for e in edges}
    links: list[RuleLink] = []
    seen: set[tuple[str, str, str]] = set()

    for chunk in chunks:
        if len(chunk) < 2:
            continue  # 单条规则谈不上“规则之间”，跳过省一次调用
        ids = {e.id for e in chunk}
        prompt = PROMPT.format(
            rules="\n\n".join(_format_rule(e) for e in chunk),
            max_links=max_links,
        )
        try:
            payload = client.chat_json(SYSTEM, prompt, max_tokens=2000, retries=1)
        except Exception:  # noqa: BLE001
            stats["llm_failed"] += 1
            continue
        stats["llm_sections"] += 1

        raw_links = payload.get("links") if isinstance(payload, dict) else payload
        if not isinstance(raw_links, list):
            continue

        for item in raw_links:
            if not isinstance(item, dict):
                continue
            src = str(item.get("from") or "").strip()
            dst = str(item.get("to") or "").strip()
            rel = str(item.get("rel") or "").strip().lower()

            # 闸门 1：两端都必须是我们给过模型的规则。
            if src not in ids or dst not in ids or src == dst:
                stats["llm_rejected_unknown_rule"] += 1
                continue
            # 闸门 2：关系类型必须合法。
            if rel not in LINK_TYPES:
                stats["llm_rejected_bad_rel"] += 1
                continue
            # 闸门 3：必须有能在原文里找到的引文。
            quote = str(item.get("quote") or "").strip()
            if not quote:
                stats["llm_rejected_no_quote"] += 1
                continue
            start, end = locate_quote(quote, by_id[src].text)
            if start < 0:
                start, end = locate_quote(quote, by_id[dst].text)
            if start < 0:
                stats["llm_rejected_no_quote"] += 1
                continue

            key = (src, dst, rel)
            if key in seen:
                continue
            seen.add(key)
            links.append(
                RuleLink(
                    src=src,
                    dst=dst,
                    rel=rel,
                    quote=quote,
                    rationale=str(item.get("rationale") or "")[:240],
                    origin="llm",
                    quote_start=start,
                    quote_end=end,
                    meta={"section_key": by_id[src].meta.get("section_key", "")},
                )
            )
            stats["llm_links"] += 1

    return links, stats


# --------------------------------------------------------------------------- #
# 总入口
# --------------------------------------------------------------------------- #
def fuse(
    edges: list[Hyperedge],
    client=None,
    *,
    use_llm: bool = False,
    max_section_size: int = 10,
    max_sections: int | None = None,
    quiet: bool = False,
) -> dict:
    """执行融合，返回 ``{"links": [...], "stats": {...}}``。

    ``use_llm=False`` 时只做零成本的确定性融合；打开后会多一轮章节级模型调用。
    """
    alignment = align_entities(edges)
    links = aligned_links(edges)

    stats = {
        "deterministic_links": len(links),
        "llm_links": 0,
        "llm_enabled": bool(use_llm),
        "entity_alignment": alignment,
    }

    if use_llm and client is not None:
        extra, lstats = llm_links(
            edges, client, max_section_size=max_section_size,
            max_sections=max_sections, quiet=quiet,
        )
        links.extend(extra)
        stats.update(lstats)

    # 最后按 (起点, 终点, 类型) 去重：确定性链接和模型链接可能重复。
    deduped: list[RuleLink] = []
    seen: set[tuple[str, str, str]] = set()
    for link in links:
        key = (link.src, link.dst, link.rel)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(link)

    stats["total_links"] = len(deduped)
    stats["by_rel"] = _count_by(deduped, lambda l: l.rel)
    stats["by_origin"] = _count_by(deduped, lambda l: l.origin)
    return {"links": deduped, "stats": stats}


def _count_by(items, fn) -> dict:
    out: dict[str, int] = defaultdict(int)
    for item in items:
        out[str(fn(item))] += 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def save_links(links: list[RuleLink], path: Path | None = None) -> Path:
    """把规则间关系写到 ``data/global_links.json``，便于单独检查。"""
    path = path or (config.DATA_DIR / "global_links.json")
    payload = {
        "count": len(links),
        "by_rel": _count_by(links, lambda l: l.rel),
        "by_origin": _count_by(links, lambda l: l.origin),
        "links": [l.to_dict() for l in links],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
