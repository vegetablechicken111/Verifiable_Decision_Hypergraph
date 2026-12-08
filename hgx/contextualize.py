# -*- coding: utf-8 -*-
"""第二阶段：全局上下文补全（Global Contextualization）。

要解决的问题
------------
第一阶段是“局部抽取”：按文档顺序每 8 条推荐切一批，一批一批交给大模型。
这样做的好处是每条推荐都能独立拿到精确的原文引文，坏处是抽完之后
每条规则都是一个孤立的超边，看不出“这几条其实在讲同一件事”、
“那条是这条的例外”。

本模块不调用大模型，纯粹用已经解析好的章节标题和文档顺序，把规则
放回它所属的章节里，并记录它在章节中的位置。后面“跨块融合”阶段
就是靠这份索引决定“哪些规则应该放在一起看”。

补充的字段（都写进 ``edge.meta``，不改动规则本身）
-------------------------------------------------
``section_key``    章节标识，形如 ``AF::4.1. Risk Stratification``
``section_index``  在本章节内是第几条（从 0 开始）
``section_size``   本章节一共几条规则
``prev_rule``      同章节的上一条规则 ID（没有就是空字符串）
``next_rule``      同章节的下一条规则 ID
``is_section_head`` 是否本章节第一条

为什么用“章节”而不是“整本书”
------------------------------
整本书有 170 多页、12 万行，一次性塞给模型必然出现“中间内容被忽略”。
章节通常只有几条到十几条推荐，正好是一个可以完整理解、又不至于淹没模型的
上下文窗口。这也是知识图谱工程里常用的“按语义块做全局补全”的粒度。

没有独立命令；它在 build 阶段被调用：

    python main.py build
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import config
from .schema import Hyperedge

# 章节名为空时的占位符。不能直接用空字符串当键，否则不同指南的空章节会混在一起。
NO_SECTION = "__no_section__"


def _section_key(edge: Hyperedge) -> str:
    """拼出章节标识：指南简称 + 章节标题。"""
    section = (edge.section or "").strip() or NO_SECTION
    guideline = (edge.guideline or "").strip() or "UNK"
    return f"{guideline}::{section}"


def contextualize(edges: list[Hyperedge]) -> dict:
    """就地给每条规则补充章节上下文，返回统计信息。

    分组键是 ``(指南, 章节)``。同一章节内按文档原始顺序（``meta["order"]``）
    排序，这样“上一条/下一条”才是阅读顺序上的相邻，而不是随机顺序。
    """
    # 先按章节把规则归堆。
    buckets: dict[str, list[Hyperedge]] = defaultdict(list)
    for edge in edges:
        buckets[_section_key(edge)].append(edge)

    stats = {
        "sections": len(buckets),
        "rules": 0,
        "empty_section_rules": 0,
        "single_rule_sections": 0,
        "largest_section": 0,
    }

    for key, group in buckets.items():
        # 用“文档顺序”排，缺失时退回 0，同时用 ID 保证顺序稳定。
        group.sort(key=lambda e: (e.meta.get("order", 0), e.id))
        size = len(group)
        if size == 1:
            stats["single_rule_sections"] += 1
        stats["largest_section"] = max(stats["largest_section"], size)

        for i, edge in enumerate(group):
            edge.meta["section_key"] = key
            edge.meta["section_index"] = i
            edge.meta["section_size"] = size
            edge.meta["prev_rule"] = group[i - 1].id if i > 0 else ""
            edge.meta["next_rule"] = group[i + 1].id if i + 1 < size else ""
            edge.meta["is_section_head"] = (i == 0)
            stats["rules"] += 1
            if key.endswith(NO_SECTION):
                stats["empty_section_rules"] += 1

    return stats


def build_index(edges: list[Hyperedge]) -> dict:
    """生成“章节 -> 规则列表”的索引，供查看和后续融合使用。"""
    index: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        key = edge.meta.get("section_key") or _section_key(edge)
        index[key].append(edge.id)
    return dict(sorted(index.items()))


def save_index(edges: list[Hyperedge], path: Path | None = None) -> Path:
    """把章节索引写到 ``data/context_index.json``，方便人工核对分组是否正确。"""
    path = path or (config.DATA_DIR / "context_index.json")
    index = build_index(edges)
    payload = {
        "section_count": len(index),
        "rule_count": sum(len(v) for v in index.values()),
        "sections": [
            {"section": key, "rules": rules, "size": len(rules)}
            for key, rules in index.items()
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
