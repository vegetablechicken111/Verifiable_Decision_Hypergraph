# -*- coding: utf-8 -*-
"""超边级中间表示：tail / head / guard / provenance。

Agent 操作的对象是 HyperedgeIR，不是扁平规则字典。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Atom:
    var: str
    role: str = "condition"   # condition / action / exception / license
    op: str = "eq"
    value: object = True
    quote: str = ""
    section_path: list[str] = field(default_factory=list)
    status: str = "unverified"  # supported / contradicted / not_mentioned


@dataclass
class Guard:
    priority: str = ""
    temporality: str = ""
    exception: str = ""


@dataclass
class Provenance:
    atom_id: str
    quote: str
    section_path: list[str] = field(default_factory=list)
    offset: int = -1


@dataclass
class HyperedgeIR:
    edge_id: str
    source_id: str = ""
    guideline: str = ""
    tail: list[Atom] = field(default_factory=list)
    head: Atom = field(default_factory=lambda: Atom(var="", role="action"))
    guard: Guard = field(default_factory=Guard)
    provenance: list[Provenance] = field(default_factory=list)
    cross_refs: list[list[str]] = field(default_factory=list)
    risk: str = "low"
    source_text: str = ""
    exit_actions: list[Atom] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    conflict_checked: bool = False
    status: str = "unverified"

    def section_path(self) -> list[str]:
        return self.head.section_path or (self.tail[0].section_path if self.tail else [])
