# -*- coding: utf-8 -*-
"""后处理编辑账本：记录每一次改名、加条件、加出口、消解冲突。

为什么需要它
------------
整图指标（M1-M4）把“抽取器的错误”和“后处理的错误”混在一起算：
同一份抽取结果，只因为后处理不同，整条规则的忠实度就可能从 28% 掉到 20%。
这样既无法判断后处理有没有用，也无法定位是哪一步在帮倒忙。

账本把后处理拆成一条条可单独评判的编辑：
    {rule, action, field, before, after, evidence, source, label, p}
之后由 ``eval_edits.py`` 逐条判“这条编辑对不对”，得到编辑精确率、
有害编辑率和弃权率。整图指标只作为回归检查，不再承担主要结论。

两种写法
--------
* deterministic 后处理没有逐条日志，用 ``diff_edges`` 对前后快照做差分；
* NLP 后处理在动作发生处直接 ``ledger.add(...)``，能带上 decision 的标签与概率。
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from . import 配置 as config
from .模式定义 import Hyperedge


def _edge_state(e: Hyperedge) -> dict:
    return {
        "head": f"{e.head.var}={e.head.value}",
        "tail": sorted(f"{a.var}|{a.op}|{a.value}|{a.negated}" for a in e.tail),
        "exception": e.guard.exception or "",
        "origin": e.origin,
        "text": (e.text or "")[:400],
    }


def snapshot(edges: list[Hyperedge]) -> dict[str, dict]:
    return {e.id: _edge_state(e) for e in edges}


class EditLedger:
    """按方法写一个 JSONL；每条编辑一行，便于抽样复核。"""

    def __init__(self, method: str, path: Path | None = None, enabled: bool = True) -> None:
        self.method = method
        self.path = Path(path) if path else config.OUT_DIR / f"edits.{method}.jsonl"
        self.enabled = enabled
        self.rows: list[dict] = []
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")
        self.by_action: Counter = Counter()

    def add(self, *, rule: str, action: str, before="", after="", evidence: str = "",
            source: str = "heuristic", label: str = "", p: float | None = None,
            passage: str = "", extra: dict | None = None) -> None:
        if not self.enabled:
            return
        row = {
            "id": f"{self.method.upper()}-{len(self.rows) + 1:05d}",
            "method": self.method,
            "rule": rule,
            "action": action,
            "before": before,
            "after": after,
            "evidence": (evidence or "")[:400],
            "source": source,
            "label": label,
            "p": None if p is None else round(float(p), 4),
            "passage": (passage or "")[:2000],
            "extra": extra or {},
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.rows.append(row)
        self.by_action[action] += 1
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def diff(self, stage: str, before: dict, after: dict,
             source: str = "heuristic") -> None:
        """对两个快照做差分，把结构性变化记成编辑。"""
        for rid in sorted(set(before) | set(after)):
            b = before.get(rid)
            a = after.get(rid)
            if b is None and a is not None:
                self.add(rule=rid, action="add_edge", before="", after=a["head"],
                         source=source, passage=a.get("text") or "",
                         extra={"origin": a.get("origin")})
                continue
            if b is not None and a is None:
                self.add(rule=rid, action="remove_edge", before=b["head"], after="",
                         source=source, extra={"origin": b.get("origin")})
                continue
            if b == a:
                continue
            if b["head"] != a["head"]:
                self.add(rule=rid, action="rename_head", before=b["head"], after=a["head"],
                         source=source, passage=a.get("text") or b.get("text") or "",
                         extra={"stage": stage})
            added = [x for x in a["tail"] if x not in b["tail"]]
            removed = [x for x in b["tail"] if x not in a["tail"]]
            for x in added:
                self.add(rule=rid, action="add_condition", before="", after=x,
                         source=source, passage=a.get("text") or "",
                         extra={"stage": stage})
            for x in removed:
                self.add(rule=rid, action="remove_condition", before=x, after="",
                         source=source, passage=b.get("text") or "",
                         extra={"stage": stage})
            if b["exception"] != a["exception"]:
                self.add(rule=rid, action="set_exception", before=b["exception"],
                         after=a["exception"], source=source, passage=a.get("text") or "",
                         extra={"stage": stage})

    def summary(self) -> dict:
        return {"path": str(self.path), "total": len(self.rows),
                "by_action": dict(self.by_action)}


def conflict_edits(ledger: EditLedger, conflicts: list[dict], source: str = "heuristic") -> None:
    """冲突消解也记成编辑：resolved / resolved_by 是后处理做出的判断。"""
    for c in conflicts:
        ledger.add(
            rule=f"{c.get('a')}~{c.get('b')}",
            action="resolve_conflict",
            before=c.get("a_value"),
            after=c.get("b_value"),
            source=source,
            label=str(c.get("resolved_by") or ""),
            extra={
                "resolved": bool(c.get("resolved")),
                "relation": c.get("relation"),
                "contradiction": c.get("contradiction"),
            },
        )
